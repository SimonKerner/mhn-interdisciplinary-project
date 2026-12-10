"""Censored survival likelihood of the sMHN with exact JAX gradients.

Model (collapsed form of Schill's death-augmented MHN: one absorbing death state, 2^n + 1 states)
-------------------------------------------------------------------------------------------------
Patient k enters at diagnosis (t = 0, time in years) with genotype x_k, covariates z_k and baseline
stratum s_k (e.g. stage group). While alive, the genotype progresses at calendar speed kappa
(event i at rate kappa * lambda_i(x)), and death occurs at rate

    h_k(t, x) = b_{s_k}(t) * exp(gamma^T z_k) * mu(x),     mu(x) = exp(alpha + beta^T x),

with a piecewise-constant baseline b_s(t) = exp(log_b[s, m]) on the pieces (c_m, c_{m+1}] (the last
piece is open-ended; log_b[0, 0] = 0 is the reference, so alpha is the level of stratum 0, piece 0).
With the alive-state sub-generator A_k(t) = kappa Q_theta - b_{s_k}(t) exp(gamma^T z_k) diag(mu),

    S_k(t) = 1^T P_k(t) e_{x_k},   f_k(t) = b_{s_k}(t) exp(gamma^T z_k) mu^T P_k(t) e_{x_k},

where P_k(t) is the product of exp(dt A_k) over the pieces up to t. The log-likelihood is
sum_k [delta_k log f_k(t_k) + (1 - delta_k) log S_k(t_k)]. At kappa = 0 the model is a
piecewise-exponential proportional-hazards model (the "Cox limit"), which is how it is checked
against statsmodels and lifelines.

Numerics
--------
exp(h A) v is computed for all patients at once by uniformization on a time grid that contains every
baseline cut: with Lam >= max exit rate, P = I + A / Lam is non-negative and

    exp(h A) v = sum_{j=0}^{K} Poisson(j; Lam h) P^j v   (+ an omitted tail of mass P(N > K)).

The number of terms K is chosen for every evaluation from the largest Lam * dt of the grid so that the
omitted Poisson tail is below ``tail_tol`` (this replaces the fixed K = 150 of the first prototype,
which silently lost probability mass for long follow-up; notes §13, pitfall 4). Lam and the Poisson
weights are constants of the current parameter values: the exact result does not depend on Lam, so
autodiff through the truncated series gives the gradient of the likelihood. The Q-products use the
Kronecker structure (``generator.q_matvec``), so Q is never built densely. Reverse-mode memory is kept
in check by checkpointing every grid step and by evaluating patients in fixed-size chunks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from scipy.special import gammaln
from scipy.stats import poisson

from .generator import max_exit_rate, mhn_rates, q_matvec, state_bits, state_index

K_BUCKETS = (8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024)
TINY = 1e-300


# --------------------------------------------------------------------------------------------------
# data, baseline and parameters
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Baseline:
    """Piecewise-constant baseline of the death rate, optionally stratified.

    ``cuts`` are the left ends of the pieces and start at 0; piece m is (c_m, c_{m+1}], the last piece
    is (c_last, inf). An event exactly at a cut belongs to the piece that ends there, as in the usual
    (start, stop] split of survival data. ``cuts=(0.0,)`` is a constant baseline.

    ``shape`` says how the log baseline log b[s, m] (with log b[0, 0] = 0; alpha is the overall level) is
    parameterized:

    * ``"stratified"`` (default): a free value for every stratum and piece, n_strata * n_pieces - 1
      parameters (a stratified piecewise-exponential model);
    * ``"shared"``: log b[s, m] = eta_s + psi_m, stratum levels and one time shape shared by all strata,
      (n_strata - 1) + (n_pieces - 1) parameters, plus one parameter per entry of ``interactions``. An
      interaction (strata, pieces) adds a log-rate shift for those strata in those pieces, e.g.
      ``((0,), (0, 1))``: stratum 0 has its own level in pieces 0-1. For small cohorts, where a free value
      per stratum and piece has too few deaths (review of 9 Dec 2026, finding 3.4).
    """

    cuts: tuple = (0.0,)
    n_strata: int = 1
    shape: str = "stratified"
    interactions: tuple = ()

    def __post_init__(self):
        c = np.asarray(self.cuts, dtype=float)
        if c.ndim != 1 or len(c) == 0 or c[0] != 0.0 or np.any(np.diff(c) <= 0) or not np.all(np.isfinite(c)):
            raise ValueError("cuts must start at 0, be finite and increase strictly")
        if int(self.n_strata) < 1:
            raise ValueError("n_strata must be >= 1")
        object.__setattr__(self, "cuts", tuple(float(x) for x in c))
        object.__setattr__(self, "n_strata", int(self.n_strata))
        if self.shape not in ("stratified", "shared"):
            raise ValueError("shape must be 'stratified' or 'shared'")
        inter = tuple((tuple(sorted(int(s) for s in st)), tuple(sorted(int(m) for m in pc)))
                      for st, pc in self.interactions)
        if inter and self.shape != "shared":
            raise ValueError("interactions are only used with shape='shared' (the stratified shape has them all)")
        for st, pc in inter:
            if not st or not pc or min(st) < 0 or max(st) >= self.n_strata or min(pc) < 0 or max(pc) >= len(c):
                raise ValueError(f"interaction {st, pc} refers to strata or pieces that do not exist")
        object.__setattr__(self, "interactions", inter)
        D = self.design()
        full = np.column_stack([np.ones(D.shape[0]), D])
        if np.linalg.matrix_rank(full) < full.shape[1]:
            raise ValueError("baseline parameters are not identifiable (an interaction repeats a stratum level, "
                             "the time shape or another interaction)")

    @property
    def n_pieces(self) -> int:
        return len(self.cuts)

    def design(self) -> np.ndarray:
        """Matrix D with vec(log b) = D @ (free baseline parameters); rows in (stratum, piece) row-major order.

        The row of log b[0, 0] is 0 in every column (reference): a column that would be 1 there (an
        interaction containing stratum 0, piece 0) has the constant 1 subtracted, which alpha absorbs, so the
        model is unchanged and the parameter keeps its meaning (shift inside vs outside the interaction).
        """
        S, M = self.n_strata, len(self.cuts)
        if self.shape == "stratified":
            return np.eye(S * M)[:, 1:]
        s_of = np.repeat(np.arange(S), M)
        m_of = np.tile(np.arange(M), S)
        cols = [(s_of == s).astype(float) for s in range(1, S)]
        cols += [(m_of == m).astype(float) for m in range(1, M)]
        for st, pc in self.interactions:
            v = (np.isin(s_of, st) & np.isin(m_of, pc)).astype(float)
            cols.append(v - v[0])
        return np.column_stack(cols) if cols else np.zeros((S * M, 0))

    @property
    def n_params(self) -> int:
        return self.design().shape[1]

    def param_names(self) -> list:
        S, M = self.n_strata, len(self.cuts)
        if self.shape == "stratified":
            return [f"logb[{s},{m}]" for s in range(S) for m in range(M)][1:]
        return ([f"eta[{s}]" for s in range(1, S)] + [f"psi[{m}]" for m in range(1, M)]
                + [f"inter[{','.join(map(str, st))}|{','.join(map(str, pc))}]" for st, pc in self.interactions])

    def piece(self, t) -> np.ndarray:
        """Index of the piece (c_m, c_{m+1}] that contains t (t = 0 belongs to piece 0)."""
        t = np.asarray(t, dtype=float)
        return np.clip(np.searchsorted(np.asarray(self.cuts), t, side="left") - 1, 0, self.n_pieces - 1)


@dataclass
class SurvivalData:
    """Survival data: genotype at diagnosis, follow-up (years), event indicator, covariates, stratum."""

    X: np.ndarray
    time: np.ndarray
    event: np.ndarray
    Z: np.ndarray | None = None
    stratum: np.ndarray | None = None
    event_names: tuple | None = None
    covariate_names: tuple | None = None

    def __post_init__(self):
        self.X = np.asarray(self.X)
        if self.X.ndim != 2:
            raise ValueError("X must be an N x n binary matrix")
        N = self.X.shape[0]
        self.time = np.asarray(self.time, dtype=float).reshape(-1)
        self.event = np.asarray(self.event).reshape(-1).astype(np.int64)
        if self.Z is None:
            self.Z = np.zeros((N, 0))
        self.Z = np.asarray(self.Z, dtype=float).reshape(N, -1)
        if self.stratum is None:
            self.stratum = np.zeros(N, dtype=np.int64)
        self.stratum = np.asarray(self.stratum).reshape(-1).astype(np.int64)
        if not (len(self.time) == len(self.event) == len(self.stratum) == N):
            raise ValueError("X, time, event and stratum must have the same number of patients")
        if not np.all(np.isfinite(self.time)) or np.any(self.time <= 0):
            raise ValueError("follow-up times must be finite and > 0")
        if not np.isin(self.event, (0, 1)).all():
            raise ValueError("event must be coded 0/1")
        if np.any(self.stratum < 0):
            raise ValueError("strata must be coded 0, 1, ...")
        if not np.all(np.isfinite(self.Z)):
            raise ValueError("covariates must be finite (impute or drop missing values first)")
        self._state = state_index(self.X)

    @property
    def N(self) -> int:
        return self.X.shape[0]

    @property
    def n(self) -> int:
        return self.X.shape[1]

    @property
    def p(self) -> int:
        return self.Z.shape[1]

    @property
    def state(self) -> np.ndarray:
        return self._state

    def subset(self, idx) -> "SurvivalData":
        idx = np.asarray(idx)
        return SurvivalData(self.X[idx], self.time[idx], self.event[idx], self.Z[idx], self.stratum[idx],
                            self.event_names, self.covariate_names)


@dataclass
class SurvivalParams:
    """Parameters of the survival part. ``log_baseline[0, 0]`` is fixed at 0 (reference)."""

    alpha: float
    beta: np.ndarray
    gamma: np.ndarray
    log_baseline: np.ndarray
    kappa: float = 0.0

    def __post_init__(self):
        self.alpha = float(self.alpha)
        self.beta = np.asarray(self.beta, dtype=float).reshape(-1)
        self.gamma = np.asarray(self.gamma, dtype=float).reshape(-1)
        self.log_baseline = np.atleast_2d(np.asarray(self.log_baseline, dtype=float))
        self.kappa = float(self.kappa)
        if self.kappa < 0:
            raise ValueError("kappa must be >= 0")

    @classmethod
    def initial(cls, data: SurvivalData, baseline: Baseline, kappa: float = 0.0) -> "SurvivalParams":
        """Crude start: alpha = log(deaths / person-years), every effect 0, flat baseline."""
        rate = max(data.event.sum(), 1) / data.time.sum()
        return cls(math.log(rate), np.zeros(data.n), np.zeros(data.p),
                   np.zeros((baseline.n_strata, baseline.n_pieces)), kappa)

    def as_dict(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta.tolist(), "gamma": self.gamma.tolist(),
                "log_baseline": self.log_baseline.tolist(), "kappa": self.kappa}


class ParamLayout:
    """Flat parameter vector z = [alpha, beta (n), gamma (p), baseline parameters, kappa].

    The baseline parameters map to the full log-baseline matrix by vec(log b) = D @ z_b with D =
    ``baseline.design()``: all entries but log b[0, 0] for the stratified shape, stratum levels + shared
    time shape (+ interactions) for the shared shape. Gradients come back through D^T.
    """

    def __init__(self, n: int, p: int, baseline: Baseline):
        self.n, self.p = n, p
        self.n_strata, self.n_pieces = baseline.n_strata, baseline.n_pieces
        self.D = baseline.design()
        self.baseline_names = baseline.param_names()
        self.n_logb = self.D.shape[1]
        self.i_alpha = 0
        self.s_beta = slice(1, 1 + n)
        self.s_gamma = slice(1 + n, 1 + n + p)
        self.s_logb = slice(1 + n + p, 1 + n + p + self.n_logb)
        self.i_kappa = 1 + n + p + self.n_logb
        self.size = self.i_kappa + 1

    def pack(self, params: SurvivalParams) -> np.ndarray:
        lb = np.asarray(params.log_baseline, dtype=float)
        if lb.shape != (self.n_strata, self.n_pieces):
            raise ValueError(f"log_baseline must have shape {(self.n_strata, self.n_pieces)}, got {lb.shape}")
        if params.beta.shape != (self.n,) or params.gamma.shape != (self.p,):
            raise ValueError("beta / gamma have the wrong length")
        v = lb.reshape(-1)
        zb = np.linalg.lstsq(self.D, v, rcond=None)[0] if self.n_logb else np.zeros(0)
        if np.abs(self.D @ zb - v).max() > 1e-8 * (1.0 + np.abs(v).max()):
            raise ValueError("log_baseline cannot be written with this baseline shape "
                             "(log_baseline[0, 0] must be 0, and a shared shape needs eta_s + psi_m form)")
        return np.r_[params.alpha, params.beta, params.gamma, zb, params.kappa].astype(float)

    def unpack(self, z):
        """(alpha, beta, gamma, log_b (n_strata x n_pieces), kappa) as numpy arrays."""
        z = np.asarray(z, dtype=float)
        logb = (self.D @ z[self.s_logb]).reshape(self.n_strata, self.n_pieces)
        return z[self.i_alpha], z[self.s_beta], z[self.s_gamma], logb, z[self.i_kappa]

    def to_params(self, z) -> SurvivalParams:
        a, b, g, lb, k = self.unpack(z)
        return SurvivalParams(a, b, g, lb, max(float(k), 0.0))

    def pack_grad(self, g_alpha, g_beta, g_gamma, g_logb, g_kappa) -> np.ndarray:
        return np.r_[float(g_alpha), np.asarray(g_beta), np.asarray(g_gamma),
                     self.D.T @ np.asarray(g_logb).reshape(-1), float(g_kappa)].astype(float)

    def bounds(self, kappa=(0.0, 2.0), coef: float = 10.0, alpha=(-20.0, 10.0)) -> list:
        """Box constraints for L-BFGS-B: alpha (log death rate per year) in ``alpha``, every log hazard ratio
        and log baseline factor in [-coef, coef], kappa in the given interval."""
        return [tuple(alpha)] + [(-coef, coef)] * (self.size - 2) + [tuple(float(x) for x in kappa)]

    def names(self, event_names=None, covariate_names=None) -> list:
        ev = event_names or [f"x{j}" for j in range(self.n)]
        cv = covariate_names or [f"z{j}" for j in range(self.p)]
        return ["alpha"] + [f"beta[{e}]" for e in ev] + [f"gamma[{c}]" for c in cv] + self.baseline_names + ["kappa"]


# --------------------------------------------------------------------------------------------------
# the jitted core: one chunk of patients
# --------------------------------------------------------------------------------------------------
def _chunk_loglik(theta, alpha, beta, gamma, logb, kappa, state, stratum, Z, event, evt_piece, weight,
                  step_piece, Lam, Ws):
    """Weighted log-likelihood of one chunk and its per-patient terms.

    ``Ws`` is a tuple with one array per grid step m, of shape (Nc, K_m + 1): Poisson(j; Lam_m h_{m,k})
    for patient k and term j. Every step has its own number of terms K_m.
    """
    n = theta.shape[0]
    bits = jnp.asarray(state_bits(n))
    R = mhn_rates(theta)
    mu0 = jnp.exp(alpha + bits @ beta)
    c = jnp.exp(Z @ gamma)
    bpat = jnp.exp(logb)[stratum]                                  # (Nc, pieces)
    v = jax.nn.one_hot(state, 2**n, dtype=jnp.float64)

    def step(v, Wm, m, L):
        d = (bpat[:, m] * c)[:, None] * mu0[None, :]               # death rates of every state, per patient

        def propagate(v):
            def term(carry, w):
                u, acc = carry
                u = u + (kappa * q_matvec(u, R) - d * u) / L
                return (u, acc + w[:, None] * u), None

            (_, acc), _ = lax.scan(term, (v, Wm[:, 0:1] * v), Wm[:, 1:].T)
            return acc

        # skip the step when no patient of the chunk is still followed (weights are then [1, 0, ...])
        return lax.cond(jnp.any(Wm[:, 0] < 1.0), propagate, lambda v: v, v)

    step = jax.checkpoint(step)
    for m, Wm in enumerate(Ws):
        v = step(v, Wm, step_piece[m], Lam[m])
    surv = v.sum(axis=1)
    dens = bpat[jnp.arange(bpat.shape[0]), evt_piece] * c * (v @ mu0)
    val = jnp.where(event > 0, dens, surv)                         # select before the log: no NaN gradients
    ll = jnp.log(jnp.maximum(val, TINY))
    return jnp.sum(weight * ll), ll


_chunk_loglik_jit = jax.jit(_chunk_loglik)
_chunk_vg_surv = jax.jit(jax.value_and_grad(lambda *a: _chunk_loglik(*a)[0], argnums=(1, 2, 3, 4, 5)))
_chunk_vg_all = jax.jit(jax.value_and_grad(lambda *a: _chunk_loglik(*a)[0], argnums=(0, 1, 2, 3, 4, 5)))


# --------------------------------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------------------------------
@dataclass
class EngineStats:
    K: int = 0
    max_lam_dt: float = 0.0
    tail_bound: float = 0.0
    evaluations: int = 0
    history: list = field(default_factory=list)


class SurvivalEngine:
    """Evaluates the sMHN survival log-likelihood (and its gradient) for one data set.

    Parameters
    ----------
    data, baseline : the patients and the baseline specification.
    dt_max : longest grid step in years (the grid also contains every baseline cut). Longer steps need
             fewer matrix-vector products in total; every step gets its own number of terms.
    chunk_size : most patients per jitted evaluation. The patients are split into equal chunks of at most
                 this size (rounded up to a multiple of 8), so that little work goes to padding. Small
                 chunks keep the stored terms of the backward pass in cache: on an M1 Pro a gradient
                 costs 1.35 ms per patient row at 32-64 and 1.74 ms at 256 (n = 10, K = 80).
    tail_tol : bound on the omitted uniformization tail per grid step.
    """

    def __init__(self, data: SurvivalData, baseline: Baseline, *, dt_max: float = 5.0, chunk_size: int = 64,
                 tail_tol: float = 1e-13):
        if data.N == 0:
            raise ValueError("no patients")
        if data.stratum.max() >= baseline.n_strata:
            raise ValueError("a stratum index exceeds baseline.n_strata - 1")
        self.data, self.baseline = data, baseline
        self.layout = ParamLayout(data.n, data.p, baseline)
        self.tail_tol = float(tail_tol)
        tmax = float(data.time.max())
        n_reg = max(1, int(math.ceil(tmax / dt_max - 1e-12)))
        inner_cuts = [c for c in baseline.cuts[1:] if c < tmax]
        self.grid = np.unique(np.r_[np.linspace(0.0, tmax, n_reg + 1), inner_cuts])
        self.width = np.diff(self.grid)
        self.step_piece = baseline.piece(self.grid[1:]).astype(np.int32)
        self.event_piece = baseline.piece(data.time).astype(np.int32)
        self.H = np.clip(data.time[None, :] - self.grid[:-1, None], 0.0, self.width[:, None])   # (M, N)
        # strata present, for the uniformization bound
        self._strata_present = np.unique(data.stratum)
        # equal chunks of patients sorted by follow-up, so that chunks of short follow-up skip the late grid
        # steps; padding with zero-weight copies of the chunk's first patient. N = 391 with chunks of 256 would
        # compute 512 rows; equal chunks of at most 64 compute 7 x 56 = 392.
        n_chunks = int(math.ceil(data.N / chunk_size))
        size = int(math.ceil(data.N / n_chunks))
        self.chunk_size = min(int(chunk_size), 8 * int(math.ceil(size / 8)))
        order = np.argsort(data.time, kind="stable")
        self._chunks = []
        for start in range(0, data.N, self.chunk_size):
            idx = order[start:start + self.chunk_size]
            pad = self.chunk_size - len(idx)
            full = np.r_[idx, np.full(pad, idx[0])]
            w = np.r_[np.ones(len(idx)), np.zeros(pad)]
            self._chunks.append((idx, full, w))
        self.stats = EngineStats()
        self._K_prev = None

    # ---------------------------------------------------------------- uniformization constants
    def _uniformization(self, theta, alpha, beta, gamma, logb, kappa):
        d = self.data
        with np.errstate(over="ignore", invalid="ignore"):             # overflow -> inf -> refused below
            prog = kappa * max_exit_rate(theta) if kappa > 0 else 0.0
            mu0max = float(np.exp(alpha + np.clip(beta, 0, None).sum()))
            c = np.exp(d.Z @ gamma)
            cmax = np.zeros(self.baseline.n_strata)
            for s in self._strata_present:
                cmax[s] = c[d.stratum == s].max()
            b = np.exp(logb)
            dmax = (b[:, self.step_piece] * cmax[:, None]).max(axis=0)      # (M,)
            Lam = (prog + dmax * mu0max) * (1.0 + 1e-9) + 1e-12
        x = Lam * self.width                                                # Lam * dt of every grid step
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("uniformization rate is not finite; parameters out of range")
        Ks = []
        prev = self._K_prev or (None,) * len(x)
        for xm, kp in zip(x, prev):
            K = next((k for k in K_BUCKETS if poisson.sf(k, xm) <= self.tail_tol), None)
            if K is None:
                raise FloatingPointError(
                    f"Lam * dt = {xm:.1f} is too large for {K_BUCKETS[-1]} uniformization terms; "
                    "use a smaller dt_max or check the parameters (kappa, theta, beta)")
            # sticky: keep the previous (larger) K unless it is more than twice what is needed. More terms
            # are always accurate; this avoids recompiling when an optimizer moves K up and down.
            if kp is not None and K <= kp <= 2 * K:
                K = kp
            Ks.append(K)
        self._K_prev = tuple(Ks)
        self.stats.K, self.stats.max_lam_dt = max(Ks), float(x.max())
        self.stats.tail_bound = float(max(poisson.sf(K, xm) for K, xm in zip(Ks, x)))
        self.stats.history = Ks
        return Lam, tuple(Ks)

    @staticmethod
    def _weights(lam_m: float, h, K: int) -> np.ndarray:
        """Poisson(j; lam_m h_k) for j = 0..K, shape (len(h), K + 1)."""
        m = lam_m * np.asarray(h)
        j = np.arange(K + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            W = np.exp(j[None, :] * np.log(m)[:, None] - m[:, None] - gammaln(j + 1)[None, :])
        W[m == 0] = (j == 0).astype(float)
        return W

    def _chunk_args(self, chunk, Lam, Ks, gamma_dim):
        idx, full, w = chunk
        d = self.data
        Ws = tuple(jnp.asarray(self._weights(Lam[m], self.H[m, full], K)) for m, K in enumerate(Ks))
        return (jnp.asarray(d.state[full]), jnp.asarray(d.stratum[full]), jnp.asarray(d.Z[full].reshape(len(full), gamma_dim)),
                jnp.asarray(d.event[full]), jnp.asarray(self.event_piece[full]), jnp.asarray(w),
                jnp.asarray(self.step_piece), jnp.asarray(Lam), Ws)

    def _prepare(self, theta, params):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.data.n, self.data.n):
            raise ValueError(f"theta must be the n x n progression matrix ({self.data.n} x {self.data.n}); "
                             "for an oMHN pass log_theta[:-1]")
        if isinstance(params, SurvivalParams):
            z = self.layout.pack(params)
        else:
            z = np.asarray(params, dtype=float)
        a, b, g, lb, k = self.layout.unpack(z)
        if k < 0:
            raise ValueError("kappa must be >= 0")
        Lam, K = self._uniformization(theta, a, b, g, lb, k)
        self.stats.evaluations += 1
        return theta, (a, b, g, lb, k), Lam, K

    # ---------------------------------------------------------------- public API
    def loglik_terms(self, theta, params) -> np.ndarray:
        """Per-patient log-likelihood contributions (length N)."""
        theta, (a, b, g, lb, k), Lam, K = self._prepare(theta, params)
        out = np.empty(self.data.N)
        args0 = tuple(jnp.asarray(v) for v in (theta, a, b, g, lb, k))
        for chunk in self._chunks:
            _, ll = _chunk_loglik_jit(*args0, *self._chunk_args(chunk, Lam, K, len(g)))
            idx = chunk[0]
            out[idx] = np.asarray(ll)[: len(idx)]
        return out

    def loglik(self, theta, params) -> float:
        return float(self.loglik_terms(theta, params).sum())

    def value_and_grad(self, theta, params, *, grad_theta: bool = False):
        """Log-likelihood, its gradient w.r.t. the flat parameter vector, and (optionally) w.r.t. theta."""
        theta, (a, b, g, lb, k), Lam, K = self._prepare(theta, params)
        args0 = tuple(jnp.asarray(v) for v in (theta, a, b, g, lb, k))
        total = 0.0
        gz = np.zeros(self.layout.size)
        gth = np.zeros_like(theta) if grad_theta else None
        for chunk in self._chunks:
            args = args0 + self._chunk_args(chunk, Lam, K, len(g))
            if grad_theta:
                val, (g_th, g_a, g_b, g_g, g_lb, g_k) = _chunk_vg_all(*args)
                gth += np.asarray(g_th)
            else:
                val, (g_a, g_b, g_g, g_lb, g_k) = _chunk_vg_surv(*args)
            total += float(val)
            gz += self.layout.pack_grad(g_a, g_b, g_g, g_lb, g_k)
        return total, gz, gth


# --------------------------------------------------------------------------------------------------
# predictions
# --------------------------------------------------------------------------------------------------
def predict_survival(theta, params: SurvivalParams, X, times, baseline: Baseline, *, Z=None, stratum=None,
                     dt_max: float = 5.0, chunk_size: int = 64) -> np.ndarray:
    """S(t | x, z, stratum) for every patient (rows) and every time in ``times`` (columns)."""
    X = np.asarray(X)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    out = np.empty((X.shape[0], len(times)))
    for j, t in enumerate(times):
        if t <= 0:
            out[:, j] = 1.0
            continue
        d = SurvivalData(X, np.full(X.shape[0], t), np.zeros(X.shape[0], dtype=int), Z, stratum)
        eng = SurvivalEngine(d, baseline, dt_max=dt_max, chunk_size=chunk_size)
        out[:, j] = np.exp(eng.loglik_terms(theta, params))
    return out
