"""Estimators: two-stage and joint fits, kappa profile likelihood and the boundary LR test.

Two-stage (primary): theta from stage 1 (``progression.fit_progression``) is held fixed and
(alpha, beta, gamma, log_b, kappa) maximize the survival log-likelihood.

Joint (Schill's proposal): the full progression network Theta and the survival parameters maximize

    N_cs * [ mean cross-sectional log-likelihood(Theta) - lam * penalty(Theta) ]  +  survival log-likelihood,

which is mhn's stage-1 objective (times the number of tumours) plus the survival part. At kappa = 0 the
survival part does not depend on Theta, so the joint fit equals the two-stage fit (test A2).

kappa is bounded to [0, kappa_max] and every fit with free kappa is started from several kappa values
(a joint fit once ran away to kappa = 7.1 in simulation, notes §25.2). kappa = 0 is reachable (no
log-parameterization), and the profile likelihood is evaluated on a grid that contains 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from .crosssection import PENALTIES, mhn_score, split_log_theta
from .survival import SurvivalEngine, SurvivalParams

KAPPA_GRID = (0.0, 0.05, 0.1, 0.25, 0.5)   # the grid of the IDP plan (per year)
EPS_L1 = 1e-5


@dataclass
class FitResult:
    params: SurvivalParams
    loglik: float                 # survival log-likelihood at the optimum (no penalty)
    objective: float              # minimized value: -(penalized total log-likelihood)
    converged: bool
    message: str
    n_iter: int
    log_theta: np.ndarray | None = None      # progression network used (two-stage) or learned (joint)
    cs_loglik: float | None = None           # joint fit: cross-sectional log-likelihood (sum)
    starts: list = field(default_factory=list)


def _coef_penalty(z, layout, lam: float, kind: str, penalize_gamma: bool):
    """Ridge (L2) or smoothed L1 on beta (and optionally gamma); value and gradient."""
    g = np.zeros_like(z)
    if lam <= 0:
        return 0.0, g
    idx = list(range(layout.s_beta.start, layout.s_beta.stop))
    if penalize_gamma:
        idx += list(range(layout.s_gamma.start, layout.s_gamma.stop))
    w = z[idx]
    if kind == "l2":
        g[idx] = 2 * lam * w
        return float(lam * np.sum(w**2)), g
    if kind == "l1":
        r = np.sqrt(w**2 + EPS_L1)
        g[idx] = lam * w / r
        return float(lam * np.sum(r)), g
    raise ValueError("penalty kind must be 'l2' or 'l1'")


class _Guarded:
    """Objective wrapper for L-BFGS-B.

    A trial step of the line search can land where rates are astronomically large (e.g. a corner of the
    box), where exp(tA) would need an unbounded number of uniformization terms and the engine refuses.
    There the wrapper returns a value far above the best evaluable point with a gradient pointing back to
    it, so the line search backtracks. Accepted iterates are always evaluated exactly.
    """

    def __init__(self, fun):
        self.fun = fun
        self.z_best = None
        self.f_best = None
        self.n_guarded = 0

    def __call__(self, z):
        try:
            f, g = self.fun(z)
            if np.isfinite(f) and np.all(np.isfinite(g)):
                if self.f_best is None or f < self.f_best:
                    self.z_best, self.f_best = np.array(z, dtype=float), float(f)
                return f, g
        except (FloatingPointError, OverflowError):
            pass
        if self.z_best is None:
            raise FloatingPointError("the objective cannot be evaluated at the starting point")
        self.n_guarded += 1
        diff = np.asarray(z, dtype=float) - self.z_best
        return self.f_best + 1e6 * (1.0 + diff @ diff), 2e6 * diff


def _lbfgsb(fun, z0, bounds, maxiter, gtol, ftol):
    return minimize(_Guarded(fun), z0, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"maxiter": maxiter, "maxfun": 3 * maxiter, "gtol": gtol, "ftol": ftol})


def fit_survival(engine: SurvivalEngine, theta, *, kappa: float | None = None, init: SurvivalParams | None = None,
                 kappa_max: float = 2.0, kappa_starts=(0.0, 0.1, 0.5), ridge: float = 0.0, ridge_kind: str = "l2",
                 penalize_gamma: bool = False, coef_bound: float = 10.0, maxiter: int = 2000,
                 gtol: float = 1e-5, ftol: float = 1e-10) -> FitResult:
    """Stage 2 of the two-stage fit: theta fixed; kappa fixed (if given) or free in [0, kappa_max]."""
    theta = np.asarray(theta, dtype=float)
    layout = engine.layout
    z_init = layout.pack(init if init is not None else SurvivalParams.initial(engine.data, engine.baseline))
    kb = (kappa, kappa) if kappa is not None else (0.0, kappa_max)
    bounds = layout.bounds(kappa=kb, coef=coef_bound)
    starts = [kappa] if kappa is not None else list(kappa_starts)

    def fun(z):
        val, gz, _ = engine.value_and_grad(theta, z)
        pv, pg = _coef_penalty(z, layout, ridge, ridge_kind, penalize_gamma)
        return -val + pv, -gz + pg

    best, log = None, []
    for k0 in starts:
        z0 = z_init.copy()
        z0[layout.i_kappa] = min(max(float(k0), kb[0]), kb[1])
        res = _lbfgsb(fun, z0, bounds, maxiter, gtol, ftol)
        log.append({"kappa_start": float(k0), "objective": float(res.fun), "kappa": float(res.x[layout.i_kappa]),
                    "converged": bool(res.success), "n_iter": int(res.nit), "n_eval": int(res.nfev)})
        if best is None or res.fun < best.fun:
            best = res
    params = layout.to_params(best.x)
    return FitResult(params, engine.loglik(theta, params), float(best.fun), bool(best.success), str(best.message),
                     int(best.nit), theta, None, log)


def fit_two_stage(engine: SurvivalEngine, log_theta_full, **kw) -> FitResult:
    """Two-stage fit with a stage-1 network (oMHN: its progression rows are used)."""
    theta = np.asarray(split_log_theta(log_theta_full)[0])
    res = fit_survival(engine, theta, **kw)
    res.log_theta = np.asarray(log_theta_full, dtype=float)
    return res


_cs_value_and_grad = {}


def _cs_vg(penalty: str):
    if penalty not in _cs_value_and_grad:
        pen = PENALTIES[penalty]

        def f(lt, counts, lam):
            n_cs = jnp.sum(counts)
            return n_cs * (mhn_score(lt, counts) - lam * pen(lt))
        _cs_value_and_grad[penalty] = jax.jit(jax.value_and_grad(f))
    return _cs_value_and_grad[penalty]


def joint_value_and_grad(engine: SurvivalEngine, log_theta_full, z_surv, cs_counts, *, lam: float,
                         penalty: str = "L1", ridge: float = 0.0, ridge_kind: str = "l2",
                         penalize_gamma: bool = False):
    """Penalized joint log-likelihood (to be maximized) and its gradients.

    Value: N_cs * (mean cs log-likelihood - lam * penalty(Theta)) + survival log-likelihood - coef penalty.
    Returns (value, gradient w.r.t. log_theta_full (same shape), gradient w.r.t. z_surv).
    """
    lt = np.asarray(log_theta_full, dtype=float)
    is_omhn = lt.shape[0] == lt.shape[1] + 1
    cs_val, cs_grad = _cs_vg(penalty)(jnp.asarray(lt), jnp.asarray(np.asarray(cs_counts, dtype=float)), lam)
    theta = lt[:-1] if is_omhn else lt
    s_val, s_gz, s_gth = engine.value_and_grad(theta, z_surv, grad_theta=True)
    g_lt = np.asarray(cs_grad).copy()
    if is_omhn:
        g_lt[:-1] += s_gth
    else:
        g_lt += s_gth
    pv, pg = _coef_penalty(np.asarray(z_surv, dtype=float), engine.layout, ridge, ridge_kind, penalize_gamma)
    return float(cs_val) + s_val - pv, g_lt, s_gz - pg


def fit_joint(engine: SurvivalEngine, log_theta_init, cs_counts, *, lam: float, penalty: str = "L1",
              surv_init: SurvivalParams | None = None, kappa: float | None = None, kappa_max: float = 2.0,
              kappa_starts=(0.0, 0.1, 0.5), ridge: float = 0.0, ridge_kind: str = "l2",
              penalize_gamma: bool = False, coef_bound: float = 10.0, maxiter: int = 3000,
              gtol: float = 1e-5, ftol: float = 1e-10) -> FitResult:
    """Joint fit of the progression network and the survival part.

    log_theta_init : stage-1 network (cMHN n x n or oMHN (n+1) x n), also the starting point.
    cs_counts      : state counts of the cross-sectional tumours (``crosssection.state_counts``); these can
                     be the survival cohort's own genotypes or a larger external cohort.
    lam, penalty   : as in stage 1 (``ProgressionFit.lam``, ``ProgressionFit.penalty``).
    """
    lt0 = np.asarray(log_theta_init, dtype=float)
    shape = lt0.shape
    n_lt = lt0.size
    is_omhn = shape[0] == shape[1] + 1
    counts_np = np.asarray(cs_counts, dtype=float)
    counts = jnp.asarray(counts_np)
    layout = engine.layout
    if surv_init is None:
        surv_init = fit_survival(engine, split_log_theta(lt0)[0], kappa=kappa, kappa_max=kappa_max,
                                 kappa_starts=kappa_starts, ridge=ridge, ridge_kind=ridge_kind,
                                 penalize_gamma=penalize_gamma, coef_bound=coef_bound).params
    z_surv0 = layout.pack(surv_init)
    kb = (kappa, kappa) if kappa is not None else (0.0, kappa_max)
    bounds = [(None, None)] * n_lt + layout.bounds(kappa=kb, coef=coef_bound)

    def fun(w):
        val, g_lt, g_z = joint_value_and_grad(engine, w[:n_lt].reshape(shape), w[n_lt:], counts_np, lam=lam,
                                              penalty=penalty, ridge=ridge, ridge_kind=ridge_kind,
                                              penalize_gamma=penalize_gamma)
        return -val, -np.r_[g_lt.ravel(), g_z]

    starts = [kappa] if kappa is not None else list(kappa_starts)
    best, log = None, []
    for k0 in starts:
        w0 = np.r_[lt0.ravel(), z_surv0]
        w0[n_lt + layout.i_kappa] = min(max(float(k0), kb[0]), kb[1])
        res = _lbfgsb(fun, w0, bounds, maxiter, gtol, ftol)
        log.append({"kappa_start": float(k0), "objective": float(res.fun),
                    "kappa": float(res.x[n_lt + layout.i_kappa]), "converged": bool(res.success),
                    "n_iter": int(res.nit), "n_eval": int(res.nfev), "message": str(res.message)})
        if best is None or res.fun < best.fun:
            best = res
    lt_hat = best.x[:n_lt].reshape(shape)
    params = layout.to_params(best.x[n_lt:])
    theta_hat = lt_hat[:-1] if is_omhn else lt_hat
    cs_ll = float(mhn_score(jnp.asarray(lt_hat), counts) * jnp.sum(counts))
    return FitResult(params, engine.loglik(theta_hat, params), float(best.fun), bool(best.success),
                     str(best.message), int(best.nit), lt_hat, cs_ll, log)


# --------------------------------------------------------------------------------------------------
# kappa: profile likelihood and the boundary likelihood-ratio test
# --------------------------------------------------------------------------------------------------
def profile_kappa(engine: SurvivalEngine, theta, grid=KAPPA_GRID, **kw) -> pd.DataFrame:
    """Profile log-likelihood of kappa (all other survival parameters re-fitted at every grid value).

    Uses warm starts along the grid. Extra keyword arguments go to ``fit_survival`` (e.g. ridge).
    """
    grid = np.sort(np.asarray(grid, dtype=float))
    rows, init = [], kw.pop("init", None)
    for k in grid:
        r = fit_survival(engine, theta, kappa=float(k), init=init, **kw)
        init = r.params
        rows.append({"kappa": float(k), "loglik": r.loglik, "objective": r.objective, "converged": r.converged})
    return pd.DataFrame(rows)


def kappa_lr_test(loglik_free: float, loglik_kappa0: float) -> dict:
    """LR test of kappa = 0 (on the boundary): the null distribution is 0.5 chi2_0 + 0.5 chi2_1."""
    lr = max(2.0 * (loglik_free - loglik_kappa0), 0.0)
    return {"lr": lr, "p_value": 0.5 * float(chi2.sf(lr, 1)) if lr > 0 else 1.0}


def kappa_score_test(engine: SurvivalEngine, theta, params: SurvivalParams, *, h: float = 1e-5) -> dict:
    """One-sided score test of kappa = 0 at the kappa = 0 fit ``params`` (no fit under the alternative).

    Efficient score U = sum_i u_i with u_i = dl_i/dkappa - I_ke I_ee^-1 dl_i/deta (patient i's score for kappa
    after projecting out the other parameters eta). Two variances:

    * robust (primary): V = sum_i u_i^2. Patients are independent, so this is the variance of U whatever the
      curvature; always > 0. ``p_value`` uses it.
    * observed: V_obs = I_kk - I_ke I_ee^-1 I_ek, the curvature of the profile log-likelihood at 0. In small
      cohorts it can be negative (the profile is convex at 0 and rises again at larger kappa: weak
      identification); ``p_value_obs`` is then NaN.

    Z = U / sqrt(V) is N(0, 1) under kappa = 0; p = P(N(0, 1) > Z), the p-value of the 50:50 chi2 mixture for
    Z^2 when Z > 0. The observed information comes from forward differences of the engine's exact gradient,
    the patients' scores from forward differences of their log-likelihood terms (step h; forward because
    kappa < 0 is not a model; the error O(h) is far below the Monte-Carlo error of any study).

    The test only looks at the direction in which a small kappa moves the likelihood: log hazard + kappa t
    sum_j q_j(x) (e^beta_j - 1), mostly the fading of the hazard ratios of fast events over time. The LR test
    also searches large kappa, where the model saturates (every patient acquires the fast events within
    months) and the alternative has another shape (implementation notes, finding 8). Cost: one gradient and
    one forward pass per parameter at kappa = 0, about as long as the kappa = 0 fit.
    """
    lay = engine.layout
    theta = np.asarray(theta, dtype=float)
    z0 = lay.pack(params)
    z0[lay.i_kappa] = 0.0
    k = lay.i_kappa
    eta = np.r_[0:k, k + 1:lay.size]

    def diff(f, i):
        zp = z0.copy()
        zp[i] += h
        return (f(zp) - f0[id(f)]) / h

    def grad(z):
        return engine.value_and_grad(theta, z)[1]

    def terms(z):
        return engine.loglik_terms(theta, z)

    f0 = {id(grad): grad(z0), id(terms): terms(z0)}
    g0 = f0[id(grad)]
    H = np.column_stack([diff(grad, i) for i in range(lay.size)])
    G = np.column_stack([diff(terms, i) for i in range(lay.size)])     # patients x parameters
    info = -0.5 * (H + H.T)
    I_ee = info[np.ix_(eta, eta)]
    I_ke = info[k, eta]
    A = np.linalg.solve(I_ee, I_ke)
    U = float(g0[k] - A @ g0[eta])                       # g_eta ~ 0 at the fit; the projection removes the rest
    u = G[:, k] - G[:, eta] @ A
    V = float(u @ u)
    V_obs = float(info[k, k] - I_ke @ A)
    z = U / np.sqrt(V) if V > 0 else float("nan")
    z_obs = U / np.sqrt(V_obs) if V_obs > 0 else float("nan")
    p = lambda x: float(norm.sf(x)) if np.isfinite(x) else float("nan")
    return {"score": U, "score_info": V, "score_info_obs": V_obs, "score_z": z, "score_z_obs": z_obs,
            "p_value": p(z), "p_value_obs": p(z_obs)}


def profile_interval(profile: pd.DataFrame, level: float = 0.95) -> tuple[float, float]:
    """Profile-likelihood interval for kappa from a profile on a grid (linear interpolation).

    The interval is {kappa : 2 (max loglik - loglik(kappa)) <= chi2_1 quantile}. If the profile is still
    inside the interval at the end of the grid, that end is returned (the interval is open there).
    """
    k = profile["kappa"].to_numpy()
    d = 2.0 * (profile["loglik"].max() - profile["loglik"].to_numpy())
    cut = chi2.ppf(level, 1)
    i_max = int(np.argmin(d))
    lo = k[0]
    for i in range(i_max, 0, -1):
        if d[i - 1] > cut:
            lo = k[i - 1] + (cut - d[i - 1]) / (d[i] - d[i - 1]) * (k[i] - k[i - 1])
            break
    hi = k[-1]
    for i in range(i_max, len(k) - 1):
        if d[i + 1] > cut:
            hi = k[i] + (cut - d[i]) / (d[i + 1] - d[i]) * (k[i + 1] - k[i])
            break
    return float(lo), float(hi)
