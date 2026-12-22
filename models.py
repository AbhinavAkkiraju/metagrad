from functools import partial

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

N_TRAIN, N_VAL, DIM, T = 50, 50, 5, 20
BASE_LR = 0.05
NOISE_STD = 0.1

# building synthetic dataset
def make_data(key):
    k_w, k_xtr, k_ntr, k_xval, k_nval = jax.random.split(key, 5)

    # weights model needs to learn
    w_star = jax.random.normal(k_w, (DIM,))

    # training data
    X_tr = jax.random.normal(k_xtr, (N_TRAIN, DIM))
    y_tr = X_tr @ w_star + NOISE_STD * jax.random.normal(k_ntr, (N_TRAIN,))

    # validatino data
    X_val = jax.random.normal(k_xval, (N_VAL, DIM))
    y_val = X_val @ w_star + NOISE_STD * jax.random.normal(k_nval, (N_VAL,))

    return {"X_tr": X_tr, "y_tr": y_tr, "X_val": X_val, "y_val": y_val}


def per_example_loss(theta, X, y):
    y_hat = X @ theta
    squared_error = (y_hat - y) ** 2
    return squared_error

def train_loss(theta, w, X, y):
    losses = per_example_loss(theta, X, y)

    # w is vector of per-example data weight offsets
    weights = 1.0 + w

    weighted_training_loss = jnp.mean(losses * weights)
    return weighted_training_loss


def val_loss(theta, data):
    mean_squared_error = jnp.mean(per_example_loss(theta, data["X_val"], data["y_val"]))
    return mean_squared_error

# z is a dict that represents metaparameter(s)
# so z["lr"] is a vector of length T since one learning rate per training step
# and z["w"]  is a vector of length N_TRAIN since one weight per training example
def base_z():
    # z here represents vector of starting learning rate per training step and equal weighting for all training data examples
    return {"lr": jnp.full((T,), BASE_LR), "w": jnp.zeros((N_TRAIN,))}

def train_step(theta, z, t, data):
    # getting updated weights after one training step
    new_theta = theta - z["lr"][t] * jax.grad(train_loss)(theta, z["w"], data["X_tr"], data["y_tr"])
    return new_theta

@partial(jax.jit, static_argnames=("num_steps",))
def train(z, theta0, data, num_steps=T):
    # this function is for compatibility with jax.lax.scan
    def one_step(theta, t):
        new_theta = train_step(theta, z, t, data)
        return new_theta, None
    # jax.lax.scan handles looping through num_steps to call train_step at each time
    final_theta, _ = jax.lax.scan(one_step, theta0, jnp.arange(num_steps))
    return final_theta

# f(z) = phi(A(z)), train then score on validation
def f(z, theta0, data, num_steps=T):
    return val_loss(train(z, theta0, data, num_steps), data)

# direct ad for the whole run
def metagrad_direct(z, theta0, data, num_steps=T):
    return jax.grad(f)(z, theta0, data, num_steps)

# inner product of two pytrees with same structure
def tree_dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))

# THE FOLLOWING IS CLAUDE GENERATED FOR TESTING MY ABOVE IMPLEMENTATION

def random_direction(key, z):
    """A random unit-norm pytree shaped like z."""
    leaves, treedef = jax.tree.flatten(z)
    keys = jax.random.split(key, len(leaves))
    draws = [jax.random.normal(k, x.shape, dtype=x.dtype) for k, x in zip(keys, leaves)]
    norm = jnp.sqrt(sum(jnp.sum(d ** 2) for d in draws))
    return jax.tree.unflatten(treedef, [d / norm for d in draws])


def test_finite_differences(z, theta0, data, n_dirs=5, eps=1e-5, tol=1e-6):
    """<metagradient, v> should match [f(z + eps v) - f(z - eps v)] / (2 eps)."""
    g = metagrad_direct(z, theta0, data)
    for i in range(n_dirs):
        v = random_direction(jax.random.PRNGKey(100 + i), z)
        z_plus = jax.tree.map(lambda a, b: a + eps * b, z, v)
        z_minus = jax.tree.map(lambda a, b: a - eps * b, z, v)
        fd = (f(z_plus, theta0, data) - f(z_minus, theta0, data)) / (2 * eps)
        pred = tree_dot(g, v)
        rel_err = jnp.abs(fd - pred) / jnp.maximum(jnp.maximum(jnp.abs(fd), jnp.abs(pred)), 1e-12)
        print(f"  dir {i}: fd = {float(fd):+.10e}  pred = {float(pred):+.10e}  rel err = {float(rel_err):.2e}")
        assert rel_err < tol, f"direction {i}: rel err {float(rel_err):.2e} >= tol {tol:.0e}"
    print("finite differences: OK")


def test_hand_derivation(theta0, data):
    """T = 1. Derive on paper:
         (a) d phi / d lr_0
         (b) d phi / d w_i  for each i
    in terms of grad phi at theta_1 and per-example gradients at theta_0.
    Code your formulas here and compare with metagrad_direct(..., num_steps=1).

    With theta_1 = theta_0 - lr_0 * g,  g = (1/N) sum_i (1 + w_i) grad l_i(theta_0):
      (a) d phi / d lr_0 = -<grad phi(theta_1), g>
      (b) d phi / d w_i  = -(lr_0 / N) <grad phi(theta_1), grad l_i(theta_0)>
    theta_0 does not depend on z, so no Hessian terms appear.
    """
    z = base_z()
    lr0, w = z["lr"][0], z["w"]
    X, y = data["X_tr"], data["y_tr"]

    # per-example gradients at theta_0, shape (N_TRAIN, DIM)
    per_ex_grads = jax.vmap(jax.grad(lambda th, x, yi: per_example_loss(th, x[None], yi[None])[0]),
                            in_axes=(None, 0, 0))(theta0, X, y)
    g = jnp.mean((1.0 + w)[:, None] * per_ex_grads, axis=0)
    theta1 = theta0 - lr0 * g
    grad_phi = jax.grad(val_loss)(theta1, data)

    d_lr0 = -jnp.vdot(grad_phi, g)
    d_w = -(lr0 / N_TRAIN) * (per_ex_grads @ grad_phi)

    auto = metagrad_direct(z, theta0, data, num_steps=1)
    assert jnp.allclose(auto["lr"][0], d_lr0, rtol=1e-10, atol=1e-12), (auto["lr"][0], d_lr0)
    assert jnp.allclose(auto["lr"][1:], 0.0), "steps after t=0 should have zero metagradient"
    assert jnp.allclose(auto["w"], d_w, rtol=1e-10, atol=1e-12), jnp.max(jnp.abs(auto["w"] - d_w))
    print(f"  d phi/d lr_0: hand = {float(d_lr0):+.10e}  AD = {float(auto['lr'][0]):+.10e}")
    print(f"  d phi/d w:    max abs diff = {float(jnp.max(jnp.abs(auto['w'] - d_w))):.2e}")
    print("hand derivation: OK")



def test_determinism(z, theta0, data):
    """Two runs with the same z must give bit-identical weights."""
    a = train(z, theta0, data)
    b = train(z, theta0, data)
    assert bool(jnp.array_equal(a, b)), "training is not deterministic"
    print("determinism: OK")


if __name__ == "__main__":
    data = make_data(jax.random.PRNGKey(0))
    theta0 = jnp.zeros((DIM,))
    z = base_z()

    print("val loss before training:", val_loss(theta0, data))
    print("val loss after training: ", f(z, theta0, data))

    test_determinism(z, theta0, data)
    test_finite_differences(z, theta0, data)
    test_hand_derivation(theta0, data)