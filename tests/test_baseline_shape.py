"""Shared baseline shape log b[s, m] = eta_s + psi_m (+ interactions): design, identifiability, exact
gradients and the bridge to a Poisson GLM at kappa = 0 (review of 9 Dec 2026, finding 3.4)."""
import numpy as np
import pytest

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.fit import fit_survival
from test_bridge import _cohort, _split

LUAD_LIKE = Baseline((0.0, 0.5, 1.0, 2.0, 3.0), 4, shape="shared", interactions=(((0,), (0, 1)),))


def test_design_and_parameter_count():
    assert LUAD_LIKE.n_params == 3 + 4 + 1                       # the review's 8 instead of 19
    assert Baseline((0.0, 0.5, 1.0, 2.0, 3.0), 4).n_params == 19
    assert LUAD_LIKE.param_names()[-1] == "inter[0|0,1]"
    rng = np.random.default_rng(0)
    zb = rng.normal(0, 1, LUAD_LIKE.n_params)
    lb = (LUAD_LIKE.design() @ zb).reshape(4, 5)
    assert lb[0, 0] == 0.0
    eta, psi, inter = zb[:3], zb[3:7], zb[7]
    # differences between cells follow eta_s + psi_m + inter * 1[s = 0, m <= 1] (up to the constant alpha takes)
    full = np.r_[0.0, eta][:, None] + np.r_[0.0, psi][None, :]
    full[0, :2] += inter
    assert np.allclose(lb - lb[0, 0], full - full[0, 0])


def test_invalid_specifications_are_refused():
    with pytest.raises(ValueError, match="identifiable"):
        Baseline((0.0, 1.0, 2.0), 3, shape="shared", interactions=(((1,), (0, 1, 2)),))   # = eta_1
    with pytest.raises(ValueError, match="only used"):
        Baseline((0.0, 1.0), 2, interactions=(((0,), (0,)),))
    with pytest.raises(ValueError, match="do not exist"):
        Baseline((0.0, 1.0), 2, shape="shared", interactions=(((2,), (0,)),))
    with pytest.raises(ValueError, match="cannot be written"):                        # not eta_s + psi_m
        eng = SurvivalEngine(SurvivalData(np.zeros((4, 1), int), np.ones(4), np.ones(4, int), stratum=[0, 1, 0, 1]),
                             Baseline((0.0, 1.0), 2, shape="shared"))
        eng.layout.pack(SurvivalParams(0.0, [0.0], [], [[0.0, 0.5], [0.3, 1.2]]))


def test_shared_shape_gradient_matches_finite_differences():
    lt, d, _ = _cohort(N=300)
    bl = Baseline((0.0, 1.0, 3.0), 2, shape="shared", interactions=(((1,), (2,)),))
    eng = SurvivalEngine(d, bl)
    rng = np.random.default_rng(5)
    z = np.r_[np.log(0.12), rng.normal(0, 0.3, eng.layout.size - 2), 0.4]          # kappa = 0.4
    _, g, _ = eng.value_and_grad(lt, z)
    h = 1e-6
    fd = np.array([(eng.loglik(lt, z + h * e) - eng.loglik(lt, z - h * e)) / (2 * h) for e in np.eye(len(z))])
    assert np.abs(g - fd).max() / np.abs(fd).max() < 1e-6


def test_shared_shape_kappa0_equals_poisson_glm():
    import statsmodels.api as sm

    lt, d, _ = _cohort()
    bl = Baseline((0.0, 1.0, 3.0), 2, shape="shared", interactions=(((0,), (0,)),))   # contains cell (0, 0)
    sp = _split(d, bl)
    design = np.column_stack([np.ones(len(sp)), d.X[sp.k], d.Z[sp.k], (sp.s == 1).to_numpy(float),
                              (sp.m == 1).to_numpy(float), (sp.m == 2).to_numpy(float),
                              ((sp.s == 0) & (sp.m == 0)).to_numpy(float)])
    glm = sm.GLM(sp.d.to_numpy(), design, family=sm.families.Poisson(), offset=np.log(sp.expo.to_numpy())).fit(tol=1e-13)
    eta = design @ glm.params
    ll_ref = float((sp.d * eta - np.exp(eta) * sp.expo).sum())
    eng = SurvivalEngine(d, bl)
    fit = fit_survival(eng, lt, kappa=0.0, gtol=1e-9, ftol=1e-15)
    assert abs(fit.loglik - ll_ref) < 1e-8
    # same hazards in every cell, same covariate effects
    a, b_, g_, lb, _ = eng.layout.unpack(eng.layout.pack(fit.params))
    cell = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]])
    glm_lb = np.array([glm.params[0] + (s == 1) * glm.params[6] + (m == 1) * glm.params[7] + (m == 2) * glm.params[8]
                       + (s == 0 and m == 0) * glm.params[9] for s, m in cell])
    assert np.abs(a + lb[cell[:, 0], cell[:, 1]] - glm_lb).max() < 2e-5
    assert np.abs(np.r_[b_, g_] - glm.params[1:6]).max() < 2e-5
