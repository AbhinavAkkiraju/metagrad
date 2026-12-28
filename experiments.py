import jax
import jax.numpy as jnp
from adam_toy import Counter, f, metagrad_replay
from tiny_llm import N_SEQ, LLM_LR, load_text, make_llm_data, init_params, init_state_llm, adam_step_llm, per_sequence_loss

jax.config.update("jax_enable_x64", True)

NUM_STEPS = 50
K = 4 # replaay branching factor
JUNK_FRAC = 0.2 # fraction of the pool to corrupt
TOP = 100 # for precision among the top-ranked sequences

# target and test halves of the validation set

def phi_target(state, data):
    # this is what MGD optimizes (validation loss on the first half of data["val"])
    return jnp.mean(per_sequence_loss(state[0], data["val"][:32]))

def phi_test(state, data):
    # validation loss on second hald of data
    return jnp.mean(per_sequence_loss(state[0], data["val"][32:]))

def z_for(w):
    return {"lr": jnp.full((NUM_STEPS,), LLM_LR), "w": w}

def test_loss(state0, data, w):
    # train from scratch with data weights w and return test loss
    return float(f(z_for(w), adam_step_llm, phi_test, state0, data, NUM_STEPS))

def weight_metagrad(state0, data, w):
    # metagradient of target loss
    g = metagrad_replay(adam_step_llm, phi_target, z_for(w), state0, data, NUM_STEPS, K, Counter())
    return g["w"]

# following are the metrics ill use

def auroc(scores, is_junk):
    # prob that random junk sequence scores higher than random clean one (0.5 - no better than chance, 1.0 - perfect separation)
    junk, clean = scores[is_junk], scores[~is_junk]
    return float(jnp.mean(junk[:, None] > clean[None, :]))

def precision_at(scores, is_junk, top=TOP):
    # fraction of the top highest-scoring sequences that are junk
    order = jnp.argsort(-scores)
    return float(jnp.mean(is_junk[order[:top]]))

def corrupt_pool(data, vocab, key, frac=JUNK_FRAC):
    n_bad = round(frac * N_SEQ) # percent of corrupted sequences
    k_pick, k_shuf, k_rand = jax.random.split(key, 3)
    idx = jax.random.choice(k_pick, N_SEQ, (n_bad,), replace=False) # pick bad sequences randomly
    half = n_bad // 2
    shuf_idx, rand_idx = idx[:half], idx[half:] # shuffled vs replaced w random chars
    pool = data["pool"]
    shuf_keys = jax.random.split(k_shuf, half)
    shuffled = jnp.stack([jax.random.permutation(k, pool[i]) for k, i in zip(shuf_keys, shuf_idx)]) # shuffle order chars in each sequence
    # make sequences of completely random characters 
    rand_rows = jax.random.randint(k_rand, (n_bad - half, pool.shape[1]), 0, vocab)
    rand_rows = rand_rows.astype(pool.dtype)
    new_pool = pool.at[shuf_idx].set(shuffled).at[rand_idx].set(rand_rows) # build new pool with corruped data
    is_junk = jnp.zeros(N_SEQ, dtype=bool).at[idx].set(True)
    return {**data, "pool": new_pool}, is_junk

def experiment_1(state0, data, is_junk):
    w0 = jnp.zeros(N_SEQ)
    g = weight_metagrad(state0, data, w0)
    print(f"auroc: {auroc(g, is_junk)}, precision: {precision_at(g, is_junk)}")
    top20 = jnp.argsort(-g)[:20]
    rand20 = jax.random.choice(jax.random.PRNGKey(10), N_SEQ, (20,), replace=False)
    print(f"nothing removed: {test_loss(state0, data, w0)}")
    print(f"top-20 flagged removed: {test_loss(state0, data, w0.at[top20].set(-1.0))}"
          f"  ({int(is_junk[top20].sum())} of them junk)")
    print(f"20 random removed: {test_loss(state0, data, w0.at[rand20].set(-1.0))}")
    return g

def baselines(state0, data, is_junk, key):
    w0 = jnp.zeros(N_SEQ)
    n_bad = int(is_junk.sum()) # how many sequences are junk
    random_out = jax.random.choice(key, N_SEQ, (n_bad,), replace=False) # remove random sequences to remove
    return {
        "all data": test_loss(state0, data, w0), # train on all data
        "clean only": test_loss(state0, data, jnp.where(is_junk, -1.0, 0.0)), # train on junk sequences removed
        f"random 20% out": test_loss(state0, data, w0.at[random_out].set(-1.0)) # train on data w random sequences removed
    }

def experiment_2(state0, data, is_junk, g0, rounds=6, p=0.2):
    c = jnp.ones(N_SEQ)
    history = []
    for r in range(rounds):
        g = g0 if r == 0 else weight_metagrad(state0, data, c - 1.0) # get metagrad at current counts
        m = jax.random.bernoulli(jax.random.PRNGKey(100 + r), p, (N_SEQ,)) # getting random prob of sequences using bernoulli
        c = jnp.maximum(c - jnp.sign(g) * m, 0.0) # update, +1 for harmful and -1 for helpful (sequences not chosen during this round are unaffected)
        loss = test_loss(state0, data, c - 1.0) # train model w new counts and get loss
        junk_out = float(jnp.mean(c[is_junk] == 0)) # remove sequences w new counts of 0
        clean_out = float(jnp.mean(c[~is_junk] == 0)) # select clean sequences and remove them
        history.append((r, loss, junk_out, clean_out))
    return history

# run experiments

if __name__ == "__main__":
    data, vocab = make_llm_data(load_text(), jax.random.PRNGKey(0))
    state0 = init_state_llm(init_params(jax.random.PRNGKey(1), vocab))
    data, is_junk = corrupt_pool(data, vocab, jax.random.PRNGKey(2))
    print(f"corrupted {int(is_junk.sum())} of {N_SEQ} sequences")

    print("\nExperiment 1: one metagradient as a junk detector")
    g0 = experiment_1(state0, data, is_junk)

    print("\nBaselines")
    base = baselines(state0, data, is_junk, jax.random.PRNGKey(3))
    for name, loss in base.items():
        print(f"  {name:>14}: test loss {loss:.4f}")

    print("\nExperiment 2: metagradient descent on the data counts")
    history = experiment_2(state0, data, is_junk, g0)
    for r, loss, junk_out, clean_out in history:
        print(f"  round {r}: test loss {loss:.4f}   junk removed {junk_out:.0%}   clean removed {clean_out:.0%}")