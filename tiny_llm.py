import math
import jax
import jax.numpy as jnp
from adam_toy import Counter, f, metagrad_direct, metagrad_replay

jax.config.update("jax_enable_x64", True)

CTX = 64          # characters per training sequence
D_MODEL = 64      # width
N_HEADS = 4
N_LAYERS = 2
D_MLP = 4 * D_MODEL
N_SEQ = 512       # one data weight per sequence, this is the training pool
N_VAL = 64        # held-out sequences for phi
BATCH = 16

# Adam hyperparameters (fixed)
B1, B2 = 0.9, 0.999
EPS = 1e-8
EPS_ROOT = 1e-12
LLM_LR = 3e-3

def load_text(path="input.txt"):
    with open(path, encoding="utf-8") as fh:
        return fh.read()

def make_llm_data(text, key):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = jnp.array([stoi[c] for c in text], dtype=jnp.int32)
    split = int(0.9 * len(ids))
    train_ids, val_ids = ids[:split], ids[split:]
    k_pool, k_val, k_batch = jax.random.split(key, 3)
    pool_starts = jax.random.randint(k_pool, (N_SEQ,), 0, len(train_ids) - CTX - 1)
    val_starts = jax.random.randint(k_val, (N_VAL,), 0, len(val_ids) - CTX - 1)
    offsets = jnp.arange(CTX + 1)
    pool = train_ids[pool_starts[:, None] + offsets]
    val = val_ids[val_starts[:, None] + offsets]
    return {"pool": pool, "val": val, "key": k_batch}, len(chars)

def init_params(key, vocab):
    def dense(k, n_in, n_out):
        return jax.random.normal(k, (n_in, n_out)) / math.sqrt(n_in)

    keys = iter(jax.random.split(key, 2 + 4 * N_LAYERS + 1))
    params = {
        "tok_emb": 0.02 * jax.random.normal(next(keys), (vocab, D_MODEL)),
        "pos_emb": 0.02 * jax.random.normal(next(keys), (CTX, D_MODEL)),
        "layers": [],
        "ln_f": {"g": jnp.ones(D_MODEL), "b": jnp.zeros(D_MODEL)},
    }
    for _ in range(N_LAYERS):
        params["layers"].append({
            "ln1": {"g": jnp.ones(D_MODEL), "b": jnp.zeros(D_MODEL)},
            "qkv": dense(next(keys), D_MODEL, 3 * D_MODEL),
            "proj": dense(next(keys), D_MODEL, D_MODEL),
            "ln2": {"g": jnp.ones(D_MODEL), "b": jnp.zeros(D_MODEL)},
            "mlp_in": dense(next(keys), D_MODEL, D_MLP),
            "mlp_out": dense(next(keys), D_MLP, D_MODEL),
        })
    params["unembed"] = dense(next(keys), D_MODEL, vocab)
    return params

def layer_norm(x, p):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return p["g"] * (x - mu) / jnp.sqrt(var + 1e-5) + p["b"]

def attention(x, layer):
    B, L, D = x.shape
    hd = D // N_HEADS
    q, k, v = jnp.split(x @ layer["qkv"], 3, axis=-1)
    q, k, v = (a.reshape(B, L, N_HEADS, hd).transpose(0, 2, 1, 3) for a in (q, k, v))
    scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd)
    causal = jnp.tril(jnp.ones((L, L), dtype=bool))
    scores = jnp.where(causal, scores, -1e9)
    out = jax.nn.softmax(scores, axis=-1) @ v
    return out.transpose(0, 2, 1, 3).reshape(B, L, D) @ layer["proj"]

def forward(params, tokens):
    x = params["tok_emb"][tokens] + params["pos_emb"][: tokens.shape[1]]
    for layer in params["layers"]:
        x = x + attention(layer_norm(x, layer["ln1"]), layer)
        h = jax.nn.gelu(layer_norm(x, layer["ln2"]) @ layer["mlp_in"])
        x = x + h @ layer["mlp_out"]
    return layer_norm(x, params["ln_f"]) @ params["unembed"]

def count_params(params):
    return sum(x.size for x in jax.tree.leaves(params))

def per_sequence_loss(params, seqs):
    logits = forward(params, seqs[:, :-1]) # getting next possible character score at each position
    log_probs = jax.nn.log_softmax(logits, axis=-1) # turning into probs
    targets = seqs[:, 1:] # getting actual next characters
    target_log_probs = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0] # keep only the log prob for the probability of the actual next character
    return -target_log_probs.mean(axis=1) # loss

def batch_indices(data, t):
    step_key = jax.random.fold_in(data["key"], t) # key belongs to step t, for reproducibility
    return jax.random.choice(step_key, N_SEQ, (BATCH,), replace=False) # use unique key to pick sequence indices

def train_loss_llm(params, w, data, t):
    idx = batch_indices(data, t) # pick the sequecnes that we will train on
    sequences = data["pool"][idx] # fetch em
    losses = per_sequence_loss(params, sequences) # loss per sequence
    return jnp.mean(losses * (1.0 + w[idx])) # overall training loss

def init_state_llm(params):
    m0 = jax.tree.map(jnp.zeros_like, params)
    v0 = jax.tree.map(jnp.zeros_like, params)
    return (params, m0, v0)

def adam_step_llm(state, z, t, data):
    params, m, v = state
    g = jax.grad(train_loss_llm)(params, z["w"], data, t)
    m_new = jax.tree.map(lambda m_i, g_i: B1 * m_i + (1 - B1) * g_i, m, g) # update average of gradients
    v_new = jax.tree.map(lambda v_i, g_i: B2 * v_i + (1 - B2) * g_i**2, v, g) # update average of squared gradients
    c1 = 1 - B1 ** (t + 1) # bias correction agian, same with line below
    c2 = 1 - B2 ** (t + 1)
    # update weights and return
    params_new = jax.tree.map(lambda p_i, m_i, v_i: p_i - z["lr"][t] * (m_i / c1) / (jnp.sqrt(v_i / c2 + EPS_ROOT) + EPS), params, m_new, v_new)
    return (params_new, m_new, v_new)

def phi_llm(state, data):
    params, _, _ = state
    return jnp.mean(per_sequence_loss(params, data["val"]))

def base_z_llm(num_steps):
    return {"lr": jnp.full((num_steps,), LLM_LR), "w": jnp.zeros((N_SEQ,))}


# tests written by claude -r eviewed by me

def scaled_err(a, b):
    diff = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))
    scale = max(float(jnp.max(jnp.abs(y))) for y in jax.tree.leaves(b))
    return diff / max(scale, 1e-12)


def tree_dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def random_direction(key, z):
    leaves, treedef = jax.tree.flatten(z)
    keys = jax.random.split(key, len(leaves))
    draws = [jax.random.normal(kk, x.shape, dtype=x.dtype) for kk, x in zip(keys, leaves)]
    norm = jnp.sqrt(sum(jnp.sum(d ** 2) for d in draws))
    return jax.tree.unflatten(treedef, [d / norm for d in draws])


def test_shapes(state0, data, vocab):
    params = state0[0]
    print(f"  parameters: {count_params(params):,}   vocab: {vocab}")
    losses = per_sequence_loss(params, data["pool"][:3])
    assert losses.shape == (3,), losses.shape
    print(f"  untrained loss per char: {float(losses.mean()):.3f}  (ln vocab = {math.log(vocab):.3f})")
    idx = batch_indices(data, 7)
    assert idx.shape == (BATCH,) and len(set(idx.tolist())) == BATCH, "batch must be BATCH distinct indices"
    assert jnp.array_equal(idx, batch_indices(data, 7)), "batch for a step must be deterministic"
    print("shapes and batching: OK")


def test_training_works(state0, data, num_steps=200):
    z = base_z_llm(num_steps)
    before = phi_llm(state0, data)
    after = f(z, adam_step_llm, phi_llm, state0, data, num_steps)
    print(f"  val loss after {num_steps} steps: {float(before):.3f} -> {float(after):.3f}")
    assert after < before - 0.5, "the model should learn something in 200 steps"
    print("training works: OK")


def test_replay_matches_direct(state0, data, num_steps=20, tol=1e-10):
    z = base_z_llm(num_steps)
    g_direct = metagrad_direct(adam_step_llm, phi_llm, z, state0, data, num_steps)
    for k in (2, 4):
        c = Counter()
        g_rep = metagrad_replay(adam_step_llm, phi_llm, z, state0, data, num_steps, k, c)
        err = scaled_err(g_rep, g_direct)
        print(f"  T = {num_steps}, k = {k}: scaled err = {err:.1e}, peak states = {c.peak}")
        assert err < tol
    print("REPLAY matches direct AD on the transformer: OK")


def test_finite_differences_long(state0, data, num_steps=200, k=4, n_dirs=3, eps=1e-7, tol=1e-4):
    """At T = 200, check REPLAY against finite differences. A tiny eps is needed:
    see smoothness_demo for what happens with larger ones."""
    z = base_z_llm(num_steps)
    g = metagrad_replay(adam_step_llm, phi_llm, z, state0, data, num_steps, k, Counter())
    for i in range(n_dirs):
        v = random_direction(jax.random.PRNGKey(300 + i), z)
        zp = jax.tree.map(lambda a, b: a + eps * b, z, v)
        zm = jax.tree.map(lambda a, b: a - eps * b, z, v)
        fd = (f(zp, adam_step_llm, phi_llm, state0, data, num_steps)
              - f(zm, adam_step_llm, phi_llm, state0, data, num_steps)) / (2 * eps)
        pred = tree_dot(g, v)
        rel = abs(fd - pred) / max(abs(fd), abs(pred), 1e-12)
        print(f"  dir {i}: fd = {float(fd):+.6e}  pred = {float(pred):+.6e}  rel err = {float(rel):.1e}")
        assert rel < tol, "finite differences disagree at T = 200"
    print("finite differences at T = 200: OK")
    return g


def smoothness_demo(g, state0, data, num_steps=200):
    """Finite differences along one direction for several step sizes.
    Watch where they stop matching the metagradient: that's the metasmoothness"""
    z = base_z_llm(num_steps)
    v = random_direction(jax.random.PRNGKey(301), z)
    print(f"  metagradient along v: {float(tree_dot(g, v)):+.4e}")
    for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        zp = jax.tree.map(lambda a, b: a + eps * b, z, v)
        zm = jax.tree.map(lambda a, b: a - eps * b, z, v)
        fd = (f(zp, adam_step_llm, phi_llm, state0, data, num_steps)
              - f(zm, adam_step_llm, phi_llm, state0, data, num_steps)) / (2 * eps)
        print(f"  eps = {eps:.0e}: finite difference = {float(fd):+.4e}")


if __name__ == "__main__":
    data, vocab = make_llm_data(load_text(), jax.random.PRNGKey(0))
    state0 = init_state_llm(init_params(jax.random.PRNGKey(1), vocab))

    test_shapes(state0, data, vocab)
    test_training_works(state0, data)
    test_replay_matches_direct(state0, data)
    g = test_finite_differences_long(state0, data)
    smoothness_demo(g, state0, data)