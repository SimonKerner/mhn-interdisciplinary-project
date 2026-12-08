"""Metrics against scikit-survival 0.28 (values computed with it on the stored case; scikit-survival needs
numpy 2 and cannot be installed next to mhn 1.2.3, hence frozen reference values)."""
from pathlib import Path

import numpy as np

from smhn.metrics import brier_score, integrated_brier_score, uno_c

CASE = np.load(Path(__file__).parent / "data" / "metrics_case.npz")
REF = {  # sksurv.metrics.concordance_index_ipcw / brier_score / integrated_brier_score
    "uno_c": {1.0: 0.5585040670984162, 3.0: 0.5633840881636935},
    "brier": [0.16210436555601124, 0.2280903644295228, 0.21962395201919183, 0.1654277994279371],
    "ibs": 0.20557268657772215,
}


def test_uno_c_matches_scikit_survival():
    c = CASE
    for tau, ref in REF["uno_c"].items():
        assert abs(uno_c(c["ttr"], c["etr"], c["tte"], c["ete"], c["risk"], tau) - ref) < 1e-12


def test_brier_and_ibs_match_scikit_survival():
    c = CASE
    for j, t in enumerate(c["times"]):
        assert abs(brier_score(c["ttr"], c["etr"], c["tte"], c["ete"], c["surv"][:, j], t) - REF["brier"][j]) < 1e-12
    ibs = integrated_brier_score(c["ttr"], c["etr"], c["tte"], c["ete"], c["surv"], c["times"])
    assert abs(ibs - REF["ibs"]) < 1e-12


def test_perfect_and_reversed_risk():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    e = np.ones(5, dtype=int)
    assert uno_c(t, e, t, e, -t, tau=10) == 1.0
    assert uno_c(t, e, t, e, t, tau=10) == 0.0
