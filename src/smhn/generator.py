"""MHN state space, transition rates and structured products with the generator Q.

Conventions (identical to the ``mhn`` package; checked in ``tests/test_generator.py``):

* a genotype is a binary vector x of length n; its state index is ``s = sum_j x_j 2^j``
  (event 0 is the least significant bit);
* column convention: ``Q[y, x]`` is the rate of x -> y, the columns of Q sum to 0 and dp/dt = Q p;
* event i (absent in x) occurs at rate ``lambda_i(x) = exp(theta_ii + sum_{j != i} theta_ij x_j)``.

Q is never built densely inside the likelihood. Its action on a batch of vectors uses the
Kronecker structure: transitions that add event i move mass from the half of the state space
with bit i = 0 to the half with bit i = 1, which is a reshape and a slice.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp


def state_bits(n: int) -> np.ndarray:
    """Binary matrix of shape (2^n, n); row s is the genotype with state index s."""
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.float64)


def state_index(X) -> np.ndarray:
    """State indices of the genotypes in the rows of a binary matrix X (N x n)."""
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[None, :]
    if not np.isin(X, (0, 1)).all():
        raise ValueError("genotypes must be coded 0/1")
    return (X.astype(np.int64) @ (1 << np.arange(X.shape[1], dtype=np.int64))).astype(np.int64)


def mhn_rates(log_theta):
    """Rates lambda_i(x) for all states, shape (2^n, n); zero where event i is already present.

    ``log_theta`` is the n x n progression matrix (for an oMHN pass ``log_theta[:-1]``).
    """
    log_theta = jnp.asarray(log_theta)
    n = log_theta.shape[0]
    if log_theta.shape != (n, n):
        raise ValueError(f"progression log_theta must be square, got {log_theta.shape}")
    bits = jnp.asarray(state_bits(n))
    diag = jnp.diag(log_theta)
    off = log_theta - jnp.diag(diag)
    L = diag[None, :] + bits @ off.T                      # L[x, i] = theta_ii + sum_{j != i} theta_ij x_j
    L = jnp.where(bits == 0, L, -jnp.inf)                 # exp(-inf) = 0 with a zero (not NaN) gradient
    return jnp.exp(L)


def q_offdiag_matvec(V, R):
    """Off-diagonal part of Q applied to a batch: ``sum_i shift_i(V * R[:, i])``.

    V has shape (..., 2^n); R = mhn_rates(log_theta) has shape (2^n, n). Mass at state x moves to
    x + e_i with weight R[x, i].
    """
    n = R.shape[1]
    lead = V.shape[:-1]
    out = jnp.zeros_like(V)
    for i in range(n):
        W = (V * R[:, i]).reshape(lead + (2 ** (n - 1 - i), 2, 2**i))   # axis -2 is bit i
        moved = jnp.stack([jnp.zeros_like(W[..., 0, :]), W[..., 0, :]], axis=-2)
        out = out + moved.reshape(V.shape)
    return out


def q_matvec(V, R):
    """Q applied to a batch of vectors V (..., 2^n): off-diagonal shifts minus the exit rates."""
    return q_offdiag_matvec(V, R) - V * R.sum(axis=1)


def dense_generator(log_theta) -> np.ndarray:
    """Dense Q (2^n x 2^n) for small n, built with the structured product (for checks and small exact work)."""
    R = mhn_rates(log_theta)
    n = R.shape[1]
    return np.asarray(q_matvec(jnp.eye(2**n), R)).T


def max_exit_rate(log_theta) -> float:
    """max_x sum_i lambda_i(x), used to bound the uniformization rate."""
    return float(np.asarray(mhn_rates(log_theta)).sum(axis=1).max())
