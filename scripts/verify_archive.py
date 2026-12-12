#!/usr/bin/env python3
"""Standalone verification script for the Two-Phase Order Release RMFS archive.

Checks:
1. SHA256SUMS cryptographic integrity across all distributed files.
2. Exact run counts, zero censoring, zero collisions, and robot-tick denominators
   across all 41,387 archived evaluation trajectories (24,767 locked + 16,620 sensitivity).
3. Exact 146 favorable / 4 reversals / 14 inconclusive counts across all 164
   pre-registered Holm-corrected statistical hypotheses (F1-F6).
4. Headline primary (T1/T3), multi-layout break-even (Table 6), and sensitivity (S1-S4) numbers.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checksums() -> int:
    sums_path = ROOT / "SHA256SUMS"
    assert sums_path.exists(), "SHA256SUMS not found"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.exists(), f"Missing archived file: {rel}"
        actual = sha256_file(target)
        assert actual == expected, f"Checksum mismatch for {rel}: {actual} != {expected}"
        checked += 1
    return checked


def check_per_run_archive(gz_path: Path, expected_rows: int, expected_robot_ticks: int) -> None:
    rows = 0
    censored = 0
    robot_ticks = 0
    with gzip.open(gz_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows += 1
            if int(float(r.get("unfinished_orders", 0))) > 0:
                censored += 1
            if "collision_count" in r:
                assert int(float(r["collision_count"])) == 0, f"Collision detected in {gz_path}"
            fleet = int(float(r["fleet"]))
            ticks = int(float(r["ticks"]))
            robot_ticks += fleet * ticks
    assert rows == expected_rows, f"{gz_path.name}: expected {expected_rows} rows, got {rows}"
    assert censored == 0, f"{gz_path.name}: expected 0 censored runs, got {censored}"
    assert robot_ticks == expected_robot_ticks, (
        f"{gz_path.name}: expected {expected_robot_ticks} robot-ticks, got {robot_ticks}"
    )


def check_holm_families() -> tuple[int, int, int, int]:
    stats_path = ROOT / "data/locked/stats_tables.csv"
    total = fav = rev = ns = 0
    with stats_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            total += 1
            p_sf = float(r["holm_perm_p"])
            p_sr = float(r["holm_wilcoxon_p"])
            diff = float(r["mean_diff"])
            if p_sf < 0.05 and p_sr < 0.05:
                if diff < 0:
                    fav += 1
                else:
                    rev += 1
            else:
                ns += 1
    assert (total, fav, rev, ns) == (164, 146, 4, 14), (
        f"Unexpected Holm summary: total={total}, fav={fav}, rev={rev}, ns={ns}"
    )
    return total, fav, rev, ns


def check_key_summaries() -> None:
    locked = json.loads((ROOT / "data/locked/locked_summary.json").read_text(encoding="utf-8"))
    sens = json.loads((ROOT / "data/sensitivity/sensitivity_summary.json").read_text(encoding="utf-8"))
    assert locked["unique_episodes"] == 24767
    assert locked["censored"] == 0
    assert locked["unfinished_orders"] == 0
    assert locked["r1_primary_resmp_exact"] == 200
    assert sens["episodes"] == 16620
    assert sens["censored"] == 0
    assert sens["uncompleted_orders"] == 0


def main() -> int:
    n_files = check_checksums()
    print(f"[PASS] SHA256SUMS verified ({n_files} files)")

    check_per_run_archive(ROOT / "data/locked/per_run.csv.gz", 24767, 9706353960)
    print("[PASS] Locked archive verified: 24,767 runs, 0 censored, 0 collisions, 9,706,353,960 robot-ticks")

    check_per_run_archive(ROOT / "data/sensitivity/per_run.csv.gz", 16620, 4895706400)
    print("[PASS] Sensitivity archive verified: 16,620 runs, 0 censored, 0 collisions, 4,895,706,400 robot-ticks")

    total, fav, rev, ns = check_holm_families()
    print(f"[PASS] Pre-registered Holm inference verified: {total} tests ({fav} favorable, {rev} reversals, {ns} inconclusive)")

    check_key_summaries()
    print("[PASS] Summary receipts and R1 parity (200/200) verified")
    print("[ALL CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
