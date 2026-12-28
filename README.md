# metagrad

Implementing metagradients from scratch in JAX, based on [Optimizing ML Training with Metagradient Descent](https://arxiv.org/abs/2503.13751) (Engstrom, Ilyas et al., 2025).

A metagradient is the gradient of a trained model's validation loss with respect to the training setup itself (learning rates, how much each training example counts, etc.), taken through the whole training run. Memory becomes a huge bottleneck, so this repo includes the paper's REPLAY algorithm. The REPLAY algorithm rebuilds training states on the fly instead of storing them all.

All code in here was hand-written by me except for the Claude-written tests at the bottom of some of the files (I noted this using in-line comments)

## What's in here

- **Toy problem:** linear regression, used to check the metagradient three ways (direct autodiff, step-wise backprop, and REPLAY) against each other, finite differences, and a hand derivation.
- **Adam:** the same code running through a stateful optimizer.
- **Tiny LLM:** a small character-level transformer on TinyShakespeare, with REPLAY computing exact metagradients through its training.
- **Experiment:** corrupt some of the training data, then see whether the metagradient flags the bad examples, and whether metagradient descent on the data weights can clean the training set up.

## Running it

```bash
pip install jax
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python experiments.py
```

Each file also runs its own tests. Everything runs on CPU.
