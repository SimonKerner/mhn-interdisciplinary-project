"""A3: the uniformization engine against exact dense matrix exponentials, plus numerical safeguards."""
import math

import numpy as np
import pytest

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.survival import predict_survival
from reference import exact_loglik_terms, random_model


def _case(n=4, N=40, seed=1, kappa=0.7):
    rng = np.random.default_rng(seed)
    lt, alpha, beta = random_model(n, seed)
    X = rng.integers(0, 2, (N, n))
    Z = rng.normal(0, 1, (N, 2))
    st = rng.integers(0, 2, N)
    t = rng.uniform(0.05, 7.0, N)
    t[:4] = [1.0, 2.5, 4.0, 0.5]                     # events and censoring exactly at cuts and grid points
    ev = rng.integers(0, 2, N)
    bl = Baseline(cuts=(0.0, 1.0, 2.5, 4.0), n_strata=2)
    p = SurvivalParams(alpha, beta, np.array([0.3, -0.2]),
                       np.array([[0.0, 0.4, -0.3, 0.6], [0.2, 0.1, 0.5, -0.2]]), kappa=kappa)
    return lt, p, bl, SurvivalData(X, t, ev, Z, st)


@pytest.mark.parametrize("kappa", [0.0, 0.7])
def test_A3_engine_matches_exact_matrix_exponentials(kappa):
    lt, p, bl, d = _case(kappa=kappa)
    eng = SurvivalEngine(d, bl, dt_max=0.25, chunk_size=16)
    ll = eng.loglik_terms(lt, p)
    ref = exact_loglik_terms(lt, p, bl, d.X, d.time, d.event, d.Z, d.stratum)
    assert np.abs(ll - ref).max() < 1e-10
    assert eng.stats.tail_bound <= 1e-13


def test_large_rate_times_step_is_handled_adaptively():
    """Pitfall 4 of the first prototype: a fixed number of uniformization terms silently loses mass when
    rate x time is large. Here Lam * dt is ~100 and the result is still exact."""
    lt, p, bl, d = _case(kappa=40.0, N=12)
    eng = SurvivalEngine(d, bl, dt_max=1.0, chunk_size=12)
    ll = eng.loglik_terms(lt, p)
    assert eng.stats.max_lam_dt > 50 and eng.stats.K >= 96
    ref = exact_loglik_terms(lt, p, bl, d.X, d.time, d.event, d.Z, d.stratum)
    assert np.abs(ll - ref).max() < 1e-9


def test_too_large_rate_raises_instead_of_failing_silently():
    lt, p, bl, d = _case(kappa=2000.0, N=4)
    eng = SurvivalEngine(d, bl, dt_max=1.0)
    with pytest.raises(FloatingPointError):
        eng.loglik(lt, p)


def test_chunks_are_equal_and_cover_every_patient_once():
    # equal chunks of at most chunk_size, rounded up to a multiple of 8: N = 391 -> 7 x 56 rows, not 2 x 256
    for N, cs, expect in [(391, 64, 56), (391, 256, 200), (500, 64, 64), (30, 7, 7), (10, 64, 16)]:
        lt, p, bl, d = _case(N=N)
        eng = SurvivalEngine(d, bl, chunk_size=cs)
        assert eng.chunk_size == expect
        idx = np.concatenate([c[0] for c in eng._chunks])
        assert np.array_equal(np.sort(idx), np.arange(N))
        assert all(len(full) == expect and w.sum() == len(i) for i, full, w in eng._chunks)
        assert len(eng._chunks) * expect - N < 8 * len(eng._chunks)


def test_chunking_and_prediction_are_consistent():
    lt, p, bl, d = _case(N=30)
    a = SurvivalEngine(d, bl, chunk_size=7).loglik_terms(lt, p)
    b = SurvivalEngine(d, bl, chunk_size=64).loglik_terms(lt, p)
    assert np.abs(a - b).max() < 1e-13
    S = predict_survival(lt, p, d.X, [0.0, 1.0, 3.0, 6.0], bl, Z=d.Z, stratum=d.stratum)
    assert np.all(np.diff(S, axis=1) <= 1e-15) and S.min() >= 0 and np.all(S[:, 0] == 1)
    ref = exact_loglik_terms(lt, p, bl, d.X, np.full(d.N, 3.0), np.zeros(d.N, int), d.Z, d.stratum)
    assert np.abs(np.log(S[:, 2]) - ref).max() < 1e-10


def test_input_validation():
    lt, p, bl, d = _case(N=5)
    with pytest.raises(ValueError):
        SurvivalData(d.X, -d.time, d.event)
    with pytest.raises(ValueError):
        SurvivalEngine(d, Baseline(cuts=(0.0, 1.0), n_strata=1))      # stratum 1 out of range
    with pytest.raises(ValueError):
        SurvivalEngine(d, bl).loglik(np.vstack([lt, np.zeros(4)]), p)  # oMHN matrix: pass log_theta[:-1]
    with pytest.raises(ValueError):
        Baseline(cuts=(0.5, 1.0))
    assert math.isfinite(SurvivalEngine(d, bl).loglik(lt, p))
