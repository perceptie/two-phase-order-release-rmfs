#!/usr/bin/env python3
"""Standalone verification script for the Two-Phase Order Release RMFS archive.

Checks:
1. SHA256SUMS cryptographic integrity across all distributed files.
2. Exact run counts, full delivery, zero native assertion failures, and robot-tick denominators
   across all 41,387 archived evaluation trajectories (24,767 locked + 16,620 sensitivity).
3. Exact 146 favorable / 4 reversals / 14 inconclusive counts across all 164
   pre-registered Holm-corrected statistical hypotheses (F1-F6).
4. Locked and sensitivity summary receipts and light-load parity.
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
        required = {"orders", "delivered", "unfinished", "engine_assertion_failures", "fleet", "ticks"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{gz_path}: missing fields {sorted(missing)}")
        for r in reader:
            rows += 1
            if int(r["unfinished"]) != 0 or int(r["orders"]) != int(r["delivered"]):
                censored += 1
            if int(r["engine_assertion_failures"]) != 0:
                raise ValueError(f"Native assertion failure in {gz_path} at row {rows}")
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


def check_registry() -> None:
    """Check coverage by exact run key and compare the protocol without its display title."""
    calibration = ROOT / "data/calibration"
    protocol = json.loads((calibration / "statistical_families.json").read_bytes())
    protocol.pop("title")
    canonical = json.dumps(protocol, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == (
        "59c19fc2615627696f1c5cf111d09a26ca8c79d9d67f6d68c67d1bdc57d3a8e2"
    )
    with gzip.open(calibration / "registered_runs.csv.gz", "rt", newline="") as f:
        reader = csv.DictReader(f)
        keys = tuple(reader.fieldnames)
        assert len(keys) == 14 and "suites" in keys
        missing = {tuple(row[k] for k in keys) for row in reader}
    assert len(missing) == 41387
    for suite in ("locked", "sensitivity"):
        with gzip.open(ROOT / "data" / suite / "per_run.csv.gz", "rt", newline="") as f:
            for row in csv.DictReader(f):
                if suite == "sensitivity":
                    row["suites"] = row["suite"]
                key = tuple(row[k] for k in keys)
                if key not in missing:
                    raise ValueError(f"Duplicate or unregistered run: {key}")
                missing.remove(key)
    assert not missing, f"Missing {len(missing)} registered runs"


def check_parity() -> None:
    """Compare complete event digests across the two 6Z priority planners."""
    groups = {}
    with gzip.open(ROOT / "data/locked/per_run.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if (r["layout"] != "W-RMFS-6Z" or r["regime"] != "R1-Steady" or
                    r["planner"] not in ("PIBT", "TG-PIBT") or
                    r["method"] not in ("Imm+FlowTA", "FlowGate-ResMP")):
                continue
            group = groups.setdefault((r["planner"], r["seed"]), {})
            key = "reference" if r["method"] == "Imm+FlowTA" else r["model_seed"]
            assert key not in group and len(r["event_sha256"]) == len(r["stream_sha256"]) == 64
            group[key] = r["stream_sha256"], r["event_sha256"]
    for planner in ("PIBT", "TG-PIBT"):
        assert sum(p == planner for p, _ in groups) == 20
    for key, digests in groups.items():
        assert set(digests) == {"reference", "731", "1731", "2731", "3731", "4731"}, key
        assert len(set(digests.values())) == 1, key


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
    print("[PASS] Locked archive verified: 24,767 runs, 0 censored, 0 native assertion failures, 9,706,353,960 robot-ticks")

    check_per_run_archive(ROOT / "data/sensitivity/per_run.csv.gz", 16620, 4895706400)
    print("[PASS] Sensitivity archive verified: 16,620 runs, 0 censored, 0 native assertion failures, 4,895,706,400 robot-ticks")

    total, fav, rev, ns = check_holm_families()
    print(f"[PASS] Pre-registered Holm inference verified: {total} tests ({fav} favorable, {rev} reversals, {ns} inconclusive)")

    check_key_summaries()
    check_registry()
    print("[PASS] Family definitions and all 41,387 registered run identities matched")
    check_parity()
    print("[PASS] Summary receipts and R1 parity (200/200) verified")
    print("[ALL CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Verification requires assertions. Run without -O.")
    sys.exit(main())
