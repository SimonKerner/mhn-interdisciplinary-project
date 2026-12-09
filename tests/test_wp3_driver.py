"""WP3 driver: the configured studies parse, and seeds pair studies that differ only in the fitted method."""
import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("wp3_simulation", ROOT / "scripts" / "wp3_simulation.py")
wp3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wp3)


def _scenarios():
    cfg = tomllib.loads((ROOT / "configs" / "simulation.toml").read_text())
    return {name: wp3.scenario_list(name, st) for name, st in cfg["study"].items()}


def test_method_studies_share_cohorts_with_null_and_coverage():
    sc = _scenarios()
    seed = lambda s, rep: wp3.replicate_seed(s["data_key"], rep)
    null = sc["null"][0]
    for other in (sc["oracle"][0], sc["constant_baseline"][0]):
        assert other["kappa"] == 0.0 and other["key"] != null["key"]
        assert [seed(other, r) for r in range(5)] == [seed(null, r) for r in range(5)]
    cov05 = next(s for s in sc["coverage"] if s["kappa"] == 0.5)
    orc05 = next(s for s in sc["oracle"] if s["kappa"] == 0.5)
    assert seed(cov05, 7) == seed(orc05, 7)
    # different data-generating settings never share seeds
    assert seed(sc["frailty"][0], 0) != seed(null, 0) and seed(null, 0) != seed(null, 1)
    keys = [s["key"] for v in sc.values() for s in v]
    assert len(keys) == len(set(keys))                   # resume keys stay unique per study


def test_subset_options_are_read():
    sc = _scenarios()
    assert sc["null"][0]["joint"] and sc["null"][0]["joint_reps"] == 50
    assert sc["coverage"][0]["profile_reps"] == 20 and sc["coverage"][0]["profile_grid"][0] == 0.0
    assert sc["power"][0]["joint_reps"] is None and sc["power_large"][0]["kappa_starts"] == [0.1]
