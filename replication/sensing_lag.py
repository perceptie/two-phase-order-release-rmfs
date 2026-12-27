"""Verify the supplementary 160-trajectory completion-only sensing control (Section S8, Table S9).

Reads local sensing_lag.csv alongside the archived T3 run ledger (data/locked/per_run.csv.gz)
and checks normal-service parity, detection lag, spillover retention, and bank 0 deltas.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
F = "L2-StationDegradation"
N = "L2-HealthyCounterfactual"
AD = "AdaptiveDwell-PhaseCap"
TWO = "Elastic2-AdaptiveDwell"
STATIC = "PhaseCap"


def run(root: Path):
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    comp = pd.read_csv(DIR / "sensing_lag.csv")
    locked = pd.read_csv(root / "data/locked/per_run.csv.gz")
    t3 = locked[(locked.layout == "W-RMFS-6Z") & locked.suites.str.contains("T3") & locked.planner.isin(["PIBT", "TG-PIBT"])]
    assert len(comp) == 160 and set(comp["mode"]) == {"completion_only"}
    assert set(comp.method) == {AD, TWO} and set(comp.regime) == {F, N}

    # Verify bit-exact normal-service parity against locked archive SHA-256 digests
    for p in ("PIBT", "TG-PIBT"):
        for m in (AD, TWO):
            cn = comp[(comp.planner == p) & (comp.method == m) & (comp.regime == N)].set_index("seed").sort_index()
            ln = t3[(t3.planner == p) & (t3.method == m) & (t3.regime == N)].set_index("seed").sort_index()
            assert len(cn) == 20 and cn.index.equals(ln.index)
            assert (cn.raw_sha256 == ln.raw_sha256).all(), f"Normal SHA mismatch: {p} {m}"

    print("Completion-only sensing control (160 runs; 80/80 normal runs match locked raw_sha256)")
    for p in ("PIBT", "TG-PIBT"):
        print(f"\n{p}")
        st_f = t3[(t3.planner == p) & (t3.method == STATIC) & (t3.regime == F)].set_index("seed").sort_index()
        st_n = t3[(t3.planner == p) & (t3.method == STATIC) & (t3.regime == N)].set_index("seed").sort_index()
        ad_f = t3[(t3.planner == p) & (t3.method == AD) & (t3.regime == F)].set_index("seed").sort_index()
        ad_n = t3[(t3.planner == p) & (t3.method == AD) & (t3.regime == N)].set_index("seed").sort_index()
        tw_f = t3[(t3.planner == p) & (t3.method == TWO) & (t3.regime == F)].set_index("seed").sort_index()
        tw_n = t3[(t3.planner == p) & (t3.method == TWO) & (t3.regime == N)].set_index("seed").sort_index()

        ca_f = comp[(comp.planner == p) & (comp.method == AD) & (comp.regime == F)].set_index("seed").sort_index()
        ca_n = comp[(comp.planner == p) & (comp.method == AD) & (comp.regime == N)].set_index("seed").sort_index()
        ct_f = comp[(comp.planner == p) & (comp.method == TWO) & (comp.regime == F)].set_index("seed").sort_index()
        ct_n = comp[(comp.planner == p) & (comp.method == TWO) & (comp.regime == N)].set_index("seed").sort_index()

        st_spill = (st_f.healthy_o2d - st_n.healthy_o2d).mean()
        ad_spill = (ad_f.healthy_o2d - ad_n.healthy_o2d).mean()
        ca_spill = (ca_f.healthy_o2d - ca_n.healthy_o2d).mean()
        retain = 100.0 * (st_spill - ca_spill) / (st_spill - ad_spill)
        dspill = (ca_f.healthy_o2d - ca_n.healthy_o2d) - (ad_f.healthy_o2d - ad_n.healthy_o2d)
        dmean = ca_f.mean_o2d - ad_f.mean_o2d

        print(f"  Static                 mean={st_f.mean_o2d.mean():.2f} b0={st_f.bank0_o2d.mean():.2f} ot={st_f.healthy_o2d.mean():.2f} d0={(st_f.bank0_o2d-st_n.bank0_o2d).mean():.2f} spill={st_spill:.2f}")
        print(f"  Adaptive (comp-only)   mean={ca_f.mean_o2d.mean():.2f} b0={ca_f.bank0_o2d.mean():.2f} ot={ca_f.healthy_o2d.mean():.2f} d0={(ca_f.bank0_o2d-ca_n.bank0_o2d).mean():.2f} spill={ca_spill:.2f} cut_med={ca_f.first_cap_lt_base.median():.1f} min_med={ca_f.first_target_min.median():.1f} tight={int((ca_f.floor_tight==1).sum())}/20 slack={int((ca_f.floor_obs-ca_f.floor_min).sum())}")
        print(f"  Adaptive (exact-rem)   mean={ad_f.mean_o2d.mean():.2f} b0={ad_f.bank0_o2d.mean():.2f} ot={ad_f.healthy_o2d.mean():.2f} d0={(ad_f.bank0_o2d-ad_n.bank0_o2d).mean():.2f} spill={ad_spill:.2f}")
        print(f"  Two (comp-only)        mean={ct_f.mean_o2d.mean():.2f} b0={ct_f.bank0_o2d.mean():.2f} ot={ct_f.healthy_o2d.mean():.2f} d0={(ct_f.bank0_o2d-ct_n.bank0_o2d).mean():.2f} spill={(ct_f.healthy_o2d-ct_n.healthy_o2d).mean():.2f} reb={ct_f.rebind_pct.mean():.2f} cut_med={ct_f.first_cap_lt_base.median():.1f} min_med={ct_f.first_target_min.median():.1f}")
        print(f"  Two (exact-rem)        mean={tw_f.mean_o2d.mean():.2f} b0={tw_f.bank0_o2d.mean():.2f} ot={tw_f.healthy_o2d.mean():.2f} d0={(tw_f.bank0_o2d-tw_n.bank0_o2d).mean():.2f} spill={(tw_f.healthy_o2d-tw_n.healthy_o2d).mean():.2f} reb={tw_f.rebind_pct.mean():.2f}")
        print(f"  Spillover retention={retain:.2f}% | d_spill mean={dspill.mean():+.2f} max={dspill.max():+.2f} (seed {dspill.idxmax()}) | d_mean max={dmean.max():+.2f} (seed {dmean.idxmax()})")
        dd0 = (ct_f.bank0_o2d - ct_n.bank0_o2d) - (ca_f.bank0_o2d - ca_n.bank0_o2d)
        print(f"  Two vs Adaptive (comp-only) bank0 delta diff={dd0.mean():.2f}")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive", nargs="?", default=DIR, type=Path)
    run(cli.parse_args().archive)
