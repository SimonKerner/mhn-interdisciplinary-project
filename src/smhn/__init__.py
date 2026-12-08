"""Survival Mutual Hazard Networks (sMHN).

Death is added to a Mutual Hazard Network as an absorbing event whose rate depends on the
genotype (Schill 2022, thesis ch. 6; slides of 28 May 2025). After diagnosis the genotype keeps
progressing at calendar speed ``kappa``. Survival follows from the matrix exponential of the
alive-state sub-generator

    A_k(t) = kappa * Q_theta - b_{s_k}(t) * exp(gamma^T z_k) * diag(mu),
    mu(x)  = exp(alpha + beta^T x),
    S(t | x, z) = 1^T exp(int A) e_x,     f(t | x, z) = b(t) exp(gamma^T z) mu^T exp(int A) e_x.

Importing the package switches JAX to 64-bit floats, which the likelihood needs.
"""
import jax

jax.config.update("jax_enable_x64", True)

from .generator import (  # noqa: E402
    dense_generator,
    mhn_rates,
    q_matvec,
    q_offdiag_matvec,
    state_bits,
    state_index,
)
from .crosssection import (  # noqa: E402
    cs_loglik,
    mhn_objective,
    mhn_score,
    state_distribution,
)
from .survival import Baseline, ParamLayout, SurvivalData, SurvivalEngine, SurvivalParams  # noqa: E402

__all__ = [
    "Baseline",
    "ParamLayout",
    "SurvivalData",
    "SurvivalEngine",
    "SurvivalParams",
    "cs_loglik",
    "dense_generator",
    "mhn_objective",
    "mhn_rates",
    "mhn_score",
    "q_matvec",
    "q_offdiag_matvec",
    "state_bits",
    "state_distribution",
    "state_index",
]
__version__ = "0.1.0"
