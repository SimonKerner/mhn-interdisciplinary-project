"""A5: the collapsed 2^n + 1 state model equals Schill's expanded form, where death is MHN event n
(thesis eqs. 6.4-6.9; slides of 28 May 2025), whatever the effect of death on the genomic events."""
import numpy as np
import pytest
import scipy.linalg as sla

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from reference import build_Q_loops, mu_vector, random_model, schill_expanded


@pytest.mark.parametrize("out_effect", [-60.0, 0.0])
def test_A5_collapsed_equals_expanded(out_effect):
    n = 4
    lt, alpha, beta = random_model(n, 5)
    kappa, t = 0.9, 1.9
    x = np.array([0, 1, 1, 0])
    F_big, f_big = schill_expanded(lt, alpha, beta, kappa, x, t, out_effect)
    # collapsed form with dense expm: theory check (< 1e-12)
    A = kappa * build_Q_loops(lt) - np.diag(mu_vector(alpha, beta))
    p = sla.expm(t * A)[:, int(x @ (1 << np.arange(n)))]
    assert abs(F_big - (1 - p.sum())) < 1e-12
    assert abs(f_big - mu_vector(alpha, beta) @ p) < 1e-12
    # the engine (constant baseline, no covariates)
    p_ = SurvivalParams(alpha, beta, np.zeros(0), np.zeros((1, 1)), kappa)
    for delta, ref in ((0, np.log(1 - F_big)), (1, np.log(f_big))):
        d = SurvivalData(x[None, :], [t], [delta])
        assert abs(SurvivalEngine(d, Baseline()).loglik(lt, p_) - ref) < 1e-11
