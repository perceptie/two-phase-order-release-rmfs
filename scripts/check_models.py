#!/usr/bin/env python3
"""Check archived CPU policies and calibrated maps after make -C src/rmfs_release."""
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/rmfs_release"
# Resolve eval/preflight.py before the training module with the same name.
sys.path[:0] = [str(SRC / "eval"), str(SRC)]
from episode import CAL, active_banks, fg, load_model
from registry import FLEET, MAIN, PLANNERS, RES, RH, V4, WEIGHTS


def check_calibration():
    assert CAL.keys() == FLEET.keys() and CAL[MAIN] == fg.calibration()
    for planner in PLANNERS:
        pick, bank, alpha = CAL[MAIN]["resource_anchors"][planner]
        assert pick > 0 and bank > 0 and 0 < alpha <= 1, planner
    for layout, entry in CAL.items():
        assert entry["geometry"]["fleet"] == FLEET[layout], layout
        for planner in (*PLANNERS, RH):
            row = entry["balanced"][planner]
            rates = row["saturation_by_cap"]
            cap = row["global_cap"]
            assert cap == row["optimal_global_cap"] > 0, (layout, planner)
            assert math.isfinite(row["capacity"]) and (
                row["capacity"] == rates[str(cap)] == max(rates.values()) > 0
            ), (layout, planner)


@torch.inference_mode()
def check_policy(layout, planner, family, seed, parameters):
    model, graph, m = load_model(layout, planner, family, seed, "cpu")
    key = (layout, planner, family, seed)
    assert not model.training and sum(p.numel() for p in model.parameters()) == parameters, key
    assert all(t.device.type == "cpu" for t in (*model.state_dict().values(), *graph)), key
    assert all(torch.isfinite(p).all() for p in model.parameters()), key
    geo = CAL[layout]["geometry"]
    assert (m["nodes"], m["edge_count"], m["zones"]) == (
        geo["nodes"], geo["directed_edges"], geo["zones"]
    ), key
    assert active_banks(m).tolist() == geo["bank_nodes"], key
    # Synthetic inputs exercise only the policy, without generating orders or stepping a simulator.
    x = torch.zeros(1, geo["nodes"], fg.NODE_DIM + (4 if family == RES else 0))
    e = torch.zeros(1, geo["directed_edges"], fg.EDGE_DIM)
    mean, features = model(x, e, graph)
    actions = 2 * (geo["zones"] + geo["banks"]) if family == RES else geo["zones"] + len(graph[4])
    assert mean.shape == features.shape[:2] == (1, actions), key
    assert torch.isfinite(mean).all() and torch.isfinite(features).all(), key


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that checkpoint and calibration checks are enabled")
    check_calibration()
    rows = json.loads((ROOT / "data/locked/architecture_counts.json").read_bytes())
    counts = {(r["planner"], r["method"], r["model_seed"]): r["parameters"] for r in rows}
    expected = {(p, f, s) for p in PLANNERS for f in (RES, V4) for s in WEIGHTS[f]}
    assert len(rows) == len(counts) == 16 and counts.keys() == expected, "Checkpoint inventory mismatch"
    for (planner, family, seed), parameters in counts.items():
        for layout in FLEET:
            check_policy(layout, planner, family, seed, parameters)
    for family in (RES, V4):
        print(f"{family}: {len(PLANNERS) * len(WEIGHTS[family])} CPU checkpoints, {len(FLEET)} calibrated layouts each")


if __name__ == "__main__":
    main()
