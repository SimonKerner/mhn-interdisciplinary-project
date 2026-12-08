"""Cross-sectional (stage-1) likelihood of a cMHN or oMHN in JAX.

The progression network is trained with the ``mhn`` package (``smhn.progression``). This module
re-implements the same penalized objective in JAX so that the joint fit (progression and survival
learned together, Schill's proposal) optimizes *exactly* the stage-1 objective plus the survival
log-likelihood. Then the joint fit at kappa = 0 equals the two-stage fit (acceptance test A2).

oMHN (Schill et al. 2024): ``log_theta`` has n + 1 rows; the last row ``omega`` holds the log effects
of the events on the observation (diagnosis) rate u(x) = exp(omega^T x), whose base rate is 1. The
distribution of genotypes at observation is

    p = diag(u) (diag(u) - Q)^{-1} e_0,

and a cMHN is the special case u = 1. ``U - Q`` is triangular in bitmask order, and its off-diagonal
part is nilpotent, so n Jacobi sweeps started from D^{-1} e_0 solve the system exactly.

The ``mhn`` objective (``mhn.training.penalties_omhn``) is ``-(score - lam * penalty)`` where the score
is the *mean* log-likelihood per tumour; the penalties are reproduced here verbatim (checked in
``tests/test_crosssection.py``).
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from .generator import mhn_rates, q_offdiag_matvec, state_bits, state_index

EPS_MHN = 1e-05   # smoothing constant of mhn's L1 and sym_sparse penalties


def split_log_theta(log_theta_full):
    """(progression theta n x n, omega or None) from a cMHN (n x n) or oMHN ((n+1) x n) matrix."""
    lt = jnp.asarray(log_theta_full)
    n = lt.shape[1]
    if lt.shape == (n, n):
        return lt, None
    if lt.shape == (n + 1, n):
        return lt[:-1], lt[-1]
    raise ValueError(f"log_theta must be n x n (cMHN) or (n+1) x n (oMHN), got {lt.shape}")


def state_distribution(log_theta_full):
    """P(genotype x at observation) for all 2^n states."""
    theta, omega = split_log_theta(log_theta_full)
    n = theta.shape[0]
    R = mhn_rates(theta)
    if omega is None:
        u = jnp.ones(2**n)
    else:
        u = jnp.exp(jnp.asarray(state_bits(n)) @ omega)
    D = u + R.sum(axis=1)
    e0 = jnp.zeros(2**n).at[0].set(1.0)
    y = e0 / D
    for _ in range(n):
        y = (e0 + q_offdiag_matvec(y, R)) / D
    return u * y


def state_counts(X) -> np.ndarray:
    """Counts of each of the 2^n states among the tumours in the rows of X."""
    X = np.asarray(X)
    return np.bincount(state_index(X), minlength=2 ** X.shape[1]).astype(np.float64)


def cs_loglik(log_theta_full, counts):
    """Sum of log P(x_k) over tumours, given state counts (length 2^n)."""
    p = state_distribution(log_theta_full)
    counts = jnp.asarray(counts)
    return jnp.sum(jnp.where(counts > 0, counts * jnp.log(jnp.where(counts > 0, p, 1.0)), 0.0))


def mhn_score(log_theta_full, counts):
    """Mean log-likelihood per tumour (the ``score`` of the ``mhn`` package)."""
    return cs_loglik(log_theta_full, counts) / jnp.sum(jnp.asarray(counts))


def _zero_diag(lt):
    n = lt.shape[1]
    return lt.at[jnp.arange(n), jnp.arange(n)].set(0.0)


def penalty_l1(log_theta_full, eps: float = EPS_MHN):
    """mhn's smoothed L1 penalty (base rates not penalized; the zeroed diagonal still adds sqrt(eps))."""
    return jnp.sum(jnp.sqrt(_zero_diag(jnp.asarray(log_theta_full)) ** 2 + eps))


def penalty_l2(log_theta_full):
    return jnp.sum(_zero_diag(jnp.asarray(log_theta_full)) ** 2)


def penalty_sym_sparse(log_theta_full, eps: float = EPS_MHN):
    """mhn's sparsity-and-soft-symmetry penalty for an oMHN ((n+1) x n)."""
    tc = _zero_diag(jnp.asarray(log_theta_full))
    t = tc[:-1]
    n = t.shape[0]
    s = jnp.sum(jnp.sqrt(t.T ** 2 + t ** 2 - t.T * t + eps))
    s = 0.5 * (s - n * np.sqrt(eps))
    return s + jnp.sum(jnp.sqrt(tc[-1] ** 2 + eps))


PENALTIES = {"L1": penalty_l1, "L2": penalty_l2, "SYM_SPARSE": penalty_sym_sparse}


def mhn_objective(log_theta_full, counts, lam: float, penalty: str = "L1"):
    """The objective minimized by ``mhn``'s optimizer: -(mean log-likelihood - lam * penalty)."""
    return -(mhn_score(log_theta_full, counts) - lam * PENALTIES[penalty](log_theta_full))
