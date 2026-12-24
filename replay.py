import math
import jax
import jax.numpy as jnp
from models import N_TRAIN, DIM, T, BASE_LR, make_data, val_loss, base_z, train_step
from stepwise_ad import backward_step, metagrad_stepwise, max_rel_err, random_z

jax.config.update("jax_enable_x64", True)

step_jit = jax.jit(train_step)

# keeping track of training steps and how many states are held at once
class Counter:
    def __init__(self):
        self.steps = 0
        self.held = 0
        self.peak = 0
    def hold(self, n):
        self.held += n
        self.peak = max(self.peak, self.held)
    def release(self, n):
        self.held -= n

def do_step(theta, z, t, data, counter):
    counter.steps += 1
    return step_jit(theta, z, t, data)

def replay_reverse(theta_start, t_start, n, z, data, k, counter):
    if n <= k:
        n_states = [theta_start]
        old_state = theta_start
        for i in range(n-1):
            next_state = do_step(old_state, z, i + t_start, data, counter)
            old_state = next_state
            n_states.append(next_state)
        counter.hold(n)
        for i in range(n - 1, -1, -1):
            yield (t_start + i, n_states[i])
        counter.release(n)
        return
    else:
        piece = math.ceil(n/k)
        pieces = [theta_start]
        old_state = theta_start
        starts = list(range(0, n, piece))
        last_start = starts[-1]
        for i in range(last_start):
            next_state = do_step(old_state, z, i + t_start, data, counter)
            old_state = next_state
            if (i+1) % piece == 0:
                pieces.append(next_state)
        counter.hold(len(pieces))
        for j in range(len(starts) - 1, -1, -1):
            length = min(piece, n - starts[j])
            yield from replay_reverse(pieces[j], t_start + starts[j], length, z, data, k, counter)
        counter.release(len(pieces))

def metagrad_replay(z, theta0, data, num_steps=T, k=2, counter=None):
    counter = counter if counter is not None else Counter()
    theta = theta0
    # unlike metagrad_stepwise, we are only saving the weights at the end of training and nothing else
    for t in range(num_steps): theta = do_step(theta, z, t, data, counter)
    theta_bar = jax.grad(val_loss)(theta, data)
    z_bar = jax.tree.map(jnp.zeros_like, z) # starting metagradient total at 0
    for t, theta_t in replay_reverse(theta0, 0, num_steps, z, data, k, counter):
        theta_bar, z_bar_t = backward_step(theta_t, z, t, data, theta_bar)
        z_bar = jax.tree.map(jnp.add, z_bar, z_bar_t)
    return z_bar



# tests from claude

def long_z(num_steps):
    """base_z with enough learning rates for a longer run (for the cost test)."""
    return {"lr": jnp.full((num_steps,), BASE_LR), "w": jnp.zeros((N_TRAIN,))}


def test_reverse_order(z, theta0, data):
    """replay_reverse must yield every step, newest first, with states that are
    bit-identical to a plain forward run."""
    for n in (1, 2, 5, 8, 17, 20):
        ref = [theta0]
        for t in range(n - 1):
            ref.append(step_jit(ref[-1], z, t, data))
        for k in (2, 3, 4, n):
            if k < 2:
                continue
            out = list(replay_reverse(theta0, 0, n, z, data, k, Counter()))
            ts = [t for t, _ in out]
            assert ts == list(range(n - 1, -1, -1)), f"n={n}, k={k}: order {ts}"
            for t, th in out:
                assert bool(jnp.array_equal(th, ref[t])), f"n={n}, k={k}: state {t} differs"
    print("reverse order and bit-identical states: OK")


def test_matches_stepwise(z, theta0, data, label, tol=1e-10):
    for n in (1, 2, 5, 17, 20):
        g_step = metagrad_stepwise(z, theta0, data, num_steps=n)
        for k in (2, 3, 4, max(n, 2)):
            g_rep = metagrad_replay(z, theta0, data, num_steps=n, k=k)
            err = max_rel_err(g_rep, g_step)
            assert err < tol, f"{label}, T={n}, k={k}: {err:.2e}"
        print(f"  {label}, T = {n:2d}: matches step-wise for k = 2, 3, 4, T")
    print(f"REPLAY matches step-wise ({label}): OK")


def test_costs(theta0, data, num_steps=64):
    """Compare measured costs with the paper's O(k log_k T) states and
    O(T log_k T) steps. Bounds are loose; the printout is what to look at."""
    z = long_z(num_steps)
    print(f"  T = {num_steps}")
    for k in (2, 4, 8):
        c = Counter()
        metagrad_replay(z, theta0, data, num_steps=num_steps, k=k, counter=c)
        depth = math.ceil(math.log(num_steps, k))
        print(f"  k = {k}: steps = {c.steps:4d} (T log_k T = {num_steps * depth:4d}),"
              f"  peak states = {c.peak:3d} (k log_k T = {k * depth:3d})")
        assert c.steps <= num_steps * (depth + 2), "far more steps than expected"
        assert c.peak <= k * (depth + 1) + 2, "far more states held than expected"
        assert c.held == 0, "some states were never released"
    print("costs within bounds: OK")


if __name__ == "__main__":
    data = make_data(jax.random.PRNGKey(0))
    theta0 = jnp.zeros((DIM,))

    test_reverse_order(base_z(), theta0, data)
    test_matches_stepwise(base_z(), theta0, data, "base z")
    test_matches_stepwise(random_z(jax.random.PRNGKey(1)), theta0, data, "random z")
    test_costs(theta0, data)