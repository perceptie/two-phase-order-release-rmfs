#!/usr/bin/env python3
"""Regenerate publication figures (Figs. 1-12) from archived datasets into an output directory.

Usage:
    python3 scripts/build_all_figures.py                # writes to outputs/figures/
    RMFS_FIG_OUT=/tmp/figs python3 scripts/build_all_figures.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "figures" / "scripts"

FIGURE_SCRIPTS = [
    "fig1_problem_blender_trace.py",
    "fig2_architecture_pptx.py",
    "fig3_mechanistic_ablation.py",
    "fig4_lifelong_anatomy_sla.py",
    "fig5_resilience_plane.py",
    "fig6_five_topology_transfer.py",
    "fig7_rhcr_cross_planner.py",
    "fig8_fleet_mfd.py",
    "fig9_disruption_surface.py",
    "fig10_wave_and_scaling.py",
    "fig11_flexibility_frontier.py",
    "fig12_wcs_compute_budget.py",
]


def main() -> int:
    out_dir = Path(os.environ.get("RMFS_FIG_OUT", str(ROOT / "outputs" / "figures")))
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["RMFS_FIG_OUT"] = str(out_dir)

    for name in FIGURE_SCRIPTS:
        script = SCRIPTS_DIR / name
        print(f"Running {name} -> {out_dir}")
        subprocess.run([sys.executable, "-B", str(script)], env=env, check=True)
    print(f"All 12 figures generated cleanly in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
