"""Comparison models: Cox predictions stay attached to the right patients; risk = 1 - S(tau) keeps the strata
(review of 9 Dec 2026, findings 3.1 and 3.2)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from smhn.baselines import CoxModel, KaplanMeier
from smhn.metrics import uno_c


def _review_cohort(seed=1, N=600):
    """The review's check: 4 stage-like strata dominate prognosis, one binary covariate (log HR 0.3)."""
    rng = np.random.default_rng(seed)
    stage = rng.choice(4, N, p=[0.55, 0.23, 0.16, 0.06])
    x = rng.binomial(1, 0.3, N)
    rate = 0.08 * np.exp(np.array([0.0, 0.7, 1.2, 2.0])[stage] + 0.3 * x)
    T = rng.exponential(1 / rate)
    C = rng.uniform(0.5, 6.0, N)
    df = pd.DataFrame({"time": np.minimum(T, C), "event": (T <= C).astype(int), "x": x, "stage": stage})
    tr = rng.random(N) < 0.7
    return df[tr], df[~tr]


@pytest.mark.parametrize("strata", ["stage", None])
def test_cox_batch_prediction_matches_row_by_row(strata):
    train, test = _review_cohort()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CoxModel(strata=strata).fit(train)
    test = test.sample(frac=1.0, random_state=0)                       # shuffled, non-contiguous index
    test.index = test.index[::-1]                                      # labels unrelated to positions
    times = [1.0, 3.0]
    batch = m.predict_survival(test, times)
    rows = np.vstack([m.predict_survival(test.iloc[[i]], times) for i in range(len(test))])
    assert batch.shape == (len(test), 2)
    assert np.allclose(batch, rows, atol=1e-12)


def test_risk_at_tau_keeps_strata_and_ranks_patients():
    train, test = _review_cohort()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CoxModel(strata="stage").fit(train)
    tau = 3.0
    risk = m.predict_risk(test, tau)
    assert np.unique(np.round(risk, 10)).size == test.groupby(["stage", "x"]).ngroups   # stage is in the score
    c_tau = uno_c(train.time, train.event, test.time, test.event, risk, tau)
    ph = m.predict_partial_hazard(test)
    assert np.unique(np.round(ph, 10)).size == 2                       # the partial hazard drops the strata
    c_ph = uno_c(train.time, train.event, test.time, test.event, ph, tau)
    assert abs(c_tau - 0.631) < 0.002                                  # the review's value after the fix
    assert c_tau > c_ph + 0.05
    # the partial hazard is proportional to exp(beta x), row by row in input order
    beta = float(m.model.params_["x"])
    x = test.x.to_numpy()
    assert np.allclose(ph / ph[x == 0][0], np.exp(beta * x), rtol=1e-8)


def test_kaplan_meier_risk_is_constant():
    train, _ = _review_cohort()
    km = KaplanMeier().fit(train.time, train.event)
    r = km.predict_risk(5, 3.0)
    assert r.shape == (5,) and np.ptp(r) == 0 and 0 < r[0] < 1
