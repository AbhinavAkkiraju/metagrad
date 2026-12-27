import math
from functools import partial
import jax
import jax.numpy as jnp
from models import N_TRAIN, DIM, T, make_data, train_loss, val_loss
from replay import Counter

jax.config.update("jax_enable_x64", True)

# these are the Adam hyperparameters (theyre fixed, not metaparameters)
B1, B2 = 0.9, 0.999
EPS = 1e-8
EPS_ROOT = 1e-12
ADAM_LR = 0.1 # base learning rate for z["lr"]

def init_state(theta0):
     # returning starting state (s_0) which starts with both Adam moments at 0
    m_0 = v_0 = jnp.zeros_like(theta0)
    return (theta0, m_0, v_0)

def base_z_adam():
    return {"lr": jnp.full((T,), ADAM_LR), "w": jnp.zeros((N_TRAIN,))}

def phi(state, data):
    # val loss of a state's theta
    theta, _, _ = state
    return val_loss(theta, data)

def adam_step(state, z, t, data):
    theta, m, v = state
    g = jax.grad(train_loss)(theta, z["w"], data["X_tr"], data["y_tr"])
    m_new = B1 * m + (1 - B1) * g
    v_new = B2 * v + (1 - B2) * g**2
    m_hat = m_new / (1 - B1**(t + 1)) # this is for bias correction
    v_hat = v_new / (1 - B2**(t + 1)) # this is also for bias correction
    theta_new = theta - z["lr"][t] * m_hat / (jnp.sqrt(v_hat + EPS_ROOT) + EPS) # update weights
    return (theta_new, m_new, v_new) # return new state

# same as the train function in models.py just made generic for any optimizer
@partial(jax.jit, static_argnames=("step", "num_steps"))
def train(step, z, state0, data, num_steps=T):
    def one_step(state, t):
        new_state = step(state, z, t, data)
        return new_state, None
    # jax.lax.scan handles looping through num_steps to call train_step at each time
    final_state, _ = jax.lax.scan(one_step, state0, jnp.arange(num_steps))
    return final_state

def f(z, step, phi, state0, data, num_steps=T):
    return phi(train(step, z, state0, data, num_steps), data)

def metagrad_direct(step, phi, z, state0, data, num_steps=T):
    return jax.grad(f)(z, step, phi, state0, data, num_steps)

@partial(jax.jit, static_argnames=("step",))
def step_jit(step, state, z, t, data):
    return step(state, z, t, data)

def do_step(step, state, z, t, data, counter):
    counter.steps += 1
    return step_jit(step, state, z, t, data)

@partial(jax.jit, static_argnames=("step",))
def backward_step(step, state_t, z, t, data, state_bar_next):
    step_fn = lambda state, z: step(state, z, t, data) # we don't want jax.vjp to calculate gradients for t and data
    _, vjp_fn = jax.vjp(step_fn, state_t, z)
    state_bar_t, z_bar_t = vjp_fn(state_bar_next)
    return state_bar_t, z_bar_t

def replay_reverse(step, state_start, t_start, n, z, data, k, counter):
    if n <= k:
        n_states = [state_start]
        old_state = state_start
        for i in range(n-1):
            next_state = do_step(step, old_state, z, i + t_start, data, counter)
            old_state = next_state
            n_states.append(next_state)
        counter.hold(n)
        for i in range(n - 1, -1, -1):
            yield (t_start + i, n_states[i])
        counter.release(n)
        return
    else:
        piece = math.ceil(n/k)
        pieces = [state_start]
        old_state = state_start
        starts = list(range(0, n, piece))
        last_start = starts[-1]
        for i in range(last_start):
            next_state = do_step(step, old_state, z, i + t_start, data, counter)
            old_state = next_state
            if (i+1) % piece == 0:
                pieces.append(next_state)
        counter.hold(len(pieces))
        for j in range(len(starts) - 1, -1, -1):
            length = min(piece, n - starts[j])
            yield from replay_reverse(step, pieces[j], t_start + starts[j], length, z, data, k, counter)
        counter.release(len(pieces))

def metagrad_replay(step, phi, z, state0, data, num_steps=T, k=2, counter=None):
    counter = counter if counter is not None else Counter()
    state = state0
    for t in range(num_steps): state = do_step(step, state, z, t, data, counter)
    state_bar = jax.grad(phi)(state, data)
    z_bar = jax.tree.map(jnp.zeros_like, z)
    for t, state_t in replay_reverse(step, state0, 0, num_steps, z, data, k, counter):
        state_bar, z_bar_t = backward_step(step, state_t, z, t, data, state_bar)
        z_bar = jax.tree.map(jnp.add, z_bar, z_bar_t)
    return z_bar

# claude generated tests that i reviewed 

def random_direction(key, z):
    leaves, treedef = jax.tree.flatten(z)
    keys = jax.random.split(key, len(leaves))
    draws = [jax.random.normal(kk, x.shape, dtype=x.dtype) for kk, x in zip(keys, leaves)]
    norm = jnp.sqrt(sum(jnp.sum(d ** 2) for d in draws))
    return jax.tree.unflatten(treedef, [d / norm for d in draws])


def tree_dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_training_works(z, state0, data):
    before = phi(state0, data)
    after = f(z, adam_step, phi, state0, data)
    print(f"  val loss: {float(before):.4f} -> {float(after):.4f}")
    assert after < 0.5 * before, "Adam is not reducing the loss"
    print("Adam trains: OK")


def test_finite_differences(z, state0, data, n_dirs=5, eps=1e-6, tol=1e-5):
    g = metagrad_direct(adam_step, phi, z, state0, data)
    for i in range(n_dirs):
        v = random_direction(jax.random.PRNGKey(200 + i), z)
        zp = jax.tree.map(lambda a, b: a + eps * b, z, v)
        zm = jax.tree.map(lambda a, b: a - eps * b, z, v)
        fd = (f(zp, adam_step, phi, state0, data) - f(zm, adam_step, phi, state0, data)) / (2 * eps)
        pred = tree_dot(g, v)
        rel = abs(fd - pred) / max(abs(fd), abs(pred), 1e-12)
        print(f"  dir {i}: fd = {float(fd):+.8e}  pred = {float(pred):+.8e}  rel err = {float(rel):.1e}")
        assert rel < tol
    print("direct AD matches finite differences: OK")


def scaled_err(a, b):
    """Largest entry-wise difference, relative to the largest entry anywhere in b."""
    diff = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))
    scale = max(float(jnp.max(jnp.abs(y))) for y in jax.tree.leaves(b))
    return diff / max(scale, 1e-12)


def test_replay_matches_direct(z, state0, data, tol=1e-10):
    for n in (1, 2, 5, 17, 20):
        g_direct = metagrad_direct(adam_step, phi, z, state0, data, num_steps=n)
        for k in (2, 3, 4, max(n, 2)):
            g_rep = metagrad_replay(adam_step, phi, z, state0, data, num_steps=n, k=k)
            err = scaled_err(g_rep, g_direct)
            assert err < tol, f"T={n}, k={k}: {err:.2e}"
        print(f"  T = {n:2d}: REPLAY matches direct AD for k = 2, 3, 4, T")
    print("REPLAY with Adam: OK")


if __name__ == "__main__":
    data = make_data(jax.random.PRNGKey(0))
    state0 = init_state(jnp.zeros((DIM,)))
    z = base_z_adam()

    test_training_works(z, state0, data)
    test_finite_differences(z, state0, data)
    test_replay_matches_direct(z, state0, data)