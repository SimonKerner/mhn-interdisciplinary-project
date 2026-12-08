"""A1: exact gradients of the joint objective (all of Theta incl. omega, alpha, beta, gamma, log b, kappa)
against central finite differences (Schill's "derivative of exp(tQ)", slide 15 / thesis eq. 6.10)."""
import numpy as np

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.crosssection import state_counts
from smhn.fit import joint_value_and_grad
from reference import random_model


def test_A1_joint_gradient_matches_finite_differences():
    n, N = 3, 25
    rng = np.random.default_rng(7)
    lt, alpha, beta = random_model(n, 7)
    lto = np.vstack([lt, rng.normal(0, 0.5, n)])
    X = rng.integers(0, 2, (N, n))
    d = SurvivalData(X, rng.uniform(0.1, 6, N), rng.integers(0, 2, N), rng.normal(0, 1, (N, 1)),
                     rng.integers(0, 2, N))
    bl = Baseline(cuts=(0.0, 1.0, 3.0), n_strata=2)
    eng = SurvivalEngine(d, bl, chunk_size=10)
    p = SurvivalParams(alpha, beta, [0.4], [[0.0, 0.3, -0.2], [0.5, 0.1, 0.2]], kappa=0.6)
    z = eng.layout.pack(p)
    counts = state_counts(rng.integers(0, 2, (60, n)))
    kw = dict(lam=0.02, penalty="L2", ridge=0.1)
    _, g_lt, g_z = joint_value_and_grad(eng, lto, z, counts, **kw)
    f = lambda L, Zv: joint_value_and_grad(eng, L, Zv, counts, **kw)[0]
    h = 1e-6
    fd_lt = np.zeros_like(lto)
    for idx in np.ndindex(lto.shape):
        e = np.zeros_like(lto)
        e[idx] = h
        fd_lt[idx] = (f(lto + e, z) - f(lto - e, z)) / (2 * h)
    fd_z = np.array([(f(lto, z + h * e) - f(lto, z - h * e)) / (2 * h) for e in np.eye(len(z))])
    scale = max(1.0, np.abs(g_z).max(), np.abs(g_lt).max())
    assert np.abs(g_lt - fd_lt).max() / scale < 1e-6
    assert np.abs(g_z - fd_z).max() / scale < 1e-6
