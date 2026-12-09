"""Stage 1: train the progression network with the ``mhn`` package (Vocht et al. 2026).

The survival model uses the oMHN's progression rows ``log_theta[:-1]``, never the cross-sectionally
equivalent cMHN: both give the same P(x at diagnosis), but different dynamics after diagnosis
(notes §8.2; check A1 in ``bridge_checks.py``).

``mhn``'s ``train`` rounds the result to two decimals by default; here ``round_result=False`` so that the
two-stage and joint fits optimize the same objective (acceptance test A2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crosssection import split_log_theta


@dataclass
class ProgressionFit:
    log_theta: np.ndarray            # (n+1) x n for an oMHN, n x n for a cMHN
    kind: str                        # "oMHN" or "cMHN"
    lam: float                       # penalty weight of mhn's objective
    penalty: str                     # "L1", "L2" or "SYM_SPARSE"
    n_samples: int
    event_names: tuple | None = None

    @property
    def theta(self) -> np.ndarray:
        """Progression rows (n x n) used for the dynamics after diagnosis."""
        return np.asarray(split_log_theta(self.log_theta)[0])

    @property
    def omega(self) -> np.ndarray | None:
        om = split_log_theta(self.log_theta)[1]
        return None if om is None else np.asarray(om)


def fit_progression(X, *, kind: str = "oMHN", lam: float | None = None, penalty: str = "L1",
                    lambda_vector=None, nfolds: int = 5, seed: int = 0, maxit: int = 5000,
                    reltol: float = 1e-7, polish: bool = True, event_names=None) -> ProgressionFit:
    """Train a cMHN or oMHN on the tumour genotypes in X (N x n, 0/1).

    lam    : penalty weight; if None and ``lambda_vector`` is given, it is chosen by ``nfolds``-fold
             cross-validation with mhn's one-standard-error rule; if both are None, mhn's default 1/N.
    polish : continue on the same objective to a tight tolerance (``polish_progression``).
    """
    from mhn.optimizers import cMHNOptimizer, oMHNOptimizer

    X = np.asarray(X).astype(np.int32)
    if kind == "oMHN":
        opt = oMHNOptimizer()
    elif kind == "cMHN":
        opt = cMHNOptimizer()
    else:
        raise ValueError("kind must be 'oMHN' or 'cMHN'")
    opt.load_data_matrix(X)
    opt.set_penalty(opt.Penalty[penalty])
    if lam is None and lambda_vector is not None:
        def cv():
            np.random.seed(seed)                              # the same folds on every attempt
            return opt.lambda_from_cv(lambda_vector=np.asarray(lambda_vector, dtype=float), nfolds=nfolds)
        lam = float(_retry_mhn(cv))
    elif lam is None:
        lam = 1.0 / X.shape[0]
    model = _retry_mhn(lambda: opt.train(lam=lam, maxit=maxit, reltol=reltol, round_result=False))
    lt = np.asarray(model.log_theta, dtype=float)
    if polish:
        lt = polish_progression(lt, X, lam, penalty)
    return ProgressionFit(lt, kind, float(lam), penalty, X.shape[0],
                          tuple(event_names) if event_names is not None else None)


def _retry_mhn(call, attempts: int = 3):
    """Run an ``mhn`` training call, retrying on its ZeroDivisionError.

    ``mhn`` 1.2.3's compiled likelihood depends on leftover heap contents: fits of the same data differ in
    the 6th digit between processes, and now and then a line-search iterate gives a sample probability of
    exactly 0, which ``restricted_gradient_and_score`` divides by (1 of 40 stage-1 fits at N = 2000 in a
    long-running worker; 4 of 5 METABRIC calibrations after the LUAD one; reproduced by filling freed heap
    blocks before a fit). The same fit succeeds in a fresh process, and a retry runs on different heap
    contents (implementation notes, finding 8).
    """
    for attempt in range(attempts):
        try:
            return call()
        except ZeroDivisionError:
            if attempt == attempts - 1:
                raise


def polish_progression(log_theta, X, lam: float, penalty: str = "L1", *, gtol: float = 1e-10,
                       maxiter: int = 5000) -> np.ndarray:
    """Continue minimizing mhn's own objective (re-implemented in JAX, identical value and gradient) to a
    tight tolerance.

    mhn's L-BFGS-B also stops on scipy's default relative ``ftol``, which leaves gradients of ~1e-4 at
    its solution. The joint fit would then move Theta for purely numerical reasons; after polishing, the
    two-stage and joint fits start from the same exact optimum (acceptance test A2).
    """
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    from .crosssection import mhn_objective, state_counts

    lt0 = np.asarray(log_theta, dtype=float)
    counts = jnp.asarray(state_counts(X))
    vg = jax.jit(jax.value_and_grad(lambda t: mhn_objective(t.reshape(lt0.shape), counts, lam, penalty)))

    def f(z):
        v, g = vg(jnp.asarray(z))
        return float(v), np.asarray(g, dtype=float)

    res = minimize(f, lt0.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": gtol, "ftol": 0.0, "maxcor": 30})
    return res.x.reshape(lt0.shape) if res.fun <= f(lt0.ravel())[0] else lt0
