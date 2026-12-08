"""Phase 0 / WP1: cohort flow charts and candidate event frequencies, as input for gate G1.

Run: python scripts/phase0_cohorts.py [configs/cohorts.toml] [data/raw]
Writes results/phase0_cohorts.json and prints a summary. Nothing here is a decision: G1 freezes the
choices together with the supervisor.
"""
from __future__ import annotations

import json
import sys
import tomllib
import warnings
from pathlib import Path

from smhn.data import load_cohort
from smhn.metrics import censoring_km_curve


def median_followup(time, event) -> float:
    """Reverse Kaplan-Meier median follow-up (years)."""
    t, G = censoring_km_curve(time, event)
    below = G <= 0.5
    return float(t[below][0]) if below.any() else float("nan")


def main(cfg_path="configs/cohorts.toml", data_root="data/raw"):
    cfg = tomllib.loads(Path(cfg_path).read_text())
    out = {}
    for name in ("tcga_luad", "metabric_er_pos"):
        c_cfg = cfg[name]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = load_cohort(c_cfg, data_root, mutations_required=False)
        P = c.patients
        freq = c.event_frequencies()
        sel = c.select_events(c_cfg["min_event_frequency"], c_cfg["max_events"])
        res = {
            "endpoint": c.endpoint,
            "flow": c.flow,
            "patients": int(len(P)),
            "deaths": int(P.event.sum()),
            "median_followup_years": round(median_followup(P.time.to_numpy(), P.event.to_numpy()), 2),
            "stratum_counts": P[c_cfg["stratum"]].value_counts(dropna=False).to_dict(),
            "candidate_event_frequencies": {k: round(float(v), 4) for k, v in freq.items()},
            "events_selected_by_rule": sel,
            "warnings": [str(x.message) for x in w],
        }
        out[name] = res
        print(f"\n=== {name} ({c.endpoint})")
        for step, k in c.flow:
            print(f"  {k:5d}  {step}")
        print(f"  deaths {res['deaths']}, median follow-up {res['median_followup_years']} y")
        print(f"  strata {res['stratum_counts']}")
        print(f"  events (>= {c_cfg['min_event_frequency']:.0%}, max {c_cfg['max_events']}): {sel}")
        for msg in res["warnings"]:
            print(f"  WARNING: {msg}")
    Path("results").mkdir(exist_ok=True)
    Path("results/phase0_cohorts.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:3])
