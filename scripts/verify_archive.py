#!/usr/bin/env python3
"""Standalone verification script for the Two-Phase Order Release RMFS archive.

Checks:
1. SHA256SUMS cryptographic integrity across all distributed files.
2. Exact run counts, full delivery, zero native assertion failures, and robot-tick denominators
   across all 41,387 archived evaluation trajectories (24,767 locked + 16,620 sensitivity).
3. Exact 146 favorable / 4 reversals / 14 inconclusive counts across all 164
   prespecified Holm-corrected statistical hypotheses (F1-F6).
4. Locked and sensitivity summary receipts, order histories and light-load parity.
5. Matched CPU runs against all fitted T3 slowdown and normal run identities.
"""
from __future__ import annotations

import ast
import csv
import struct
import zipfile
import gzip
import hashlib
import json
import math
import re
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


def event_payload(blob: bytes, r: dict) -> bytes:
    """Validate a released NPY v1 matrix and its four ledger digests without NumPy."""
    if not blob.startswith(b"\x93NUMPY\x01\x00"):
        raise ValueError("Unexpected NPY version")
    start = 10 + int.from_bytes(blob[8:10], "little")
    if start > 4096 or start > len(blob):
        raise ValueError("Invalid NPY header length")
    header = ast.literal_eval(blob[10:start].decode("ascii").strip())
    n = int(r["orders"])
    raw = blob[start:]
    if (header != {"descr":"<i4", "fortran_order":False, "shape":(n,12)}
            or n <= 0 or len(raw) != n*48):
        raise ValueError("Invalid order matrix")
    for name, left, right in (("raw",0,48), ("stream",0,24), ("event",24,44), ("destination",44,48)):
        data = raw if name == "raw" else b"".join(raw[i+left:i+right] for i in range(0,len(raw),48))
        if hashlib.sha256(data).hexdigest() != r[name+"_sha256"]:
            raise ValueError(f"Order digest mismatch for {name}")
    return raw


def check_events() -> None:
    """Bind the four-policy order subset to the original run records and service horizon."""
    planners = ("PIBT","TG-PIBT")
    regimes = ("L2-HealthyCounterfactual","L2-StationDegradation")
    methods = ("ZoneCap","PhaseCap","AdaptiveDwell-PhaseCap","Elastic2-AdaptiveDwell")
    expected = {(p,s,g,m) for p in planners for s in range(80000,80020)
                for g in regimes for m in methods}
    ledgers = {}
    with gzip.open(ROOT / "data/locked/per_run.csv.gz","rt",newline="") as f:
        for row in csv.DictReader(f):
            key = (row["planner"],int(row["seed"]),row["regime"],row["method"])
            if key in expected and row["layout"] == "W-RMFS-6Z":
                assert key not in ledgers and "T3" in row["suites"]
                ledgers[key] = row
    assert set(ledgers) == expected
    horizon, streams = {}, {}
    for planner in planners:
        with zipfile.ZipFile(ROOT / "data/events" / (planner+".npz")) as archive:
            names = archive.namelist()
            assert len(names) == len(set(names)) == 160
            for (p,s,g,m),row in ledgers.items():
                if p != planner:
                    continue
                stream = row["stream_sha256"]
                assert streams.setdefault(s,stream) == stream
                raw = event_payload(archive.read(f"{s}_{g}_{m}.npy"), row)
                if g == regimes[1] and m == methods[2]:
                    horizon[p,s] = max(x[9] for x in struct.iter_unpack("<12i",raw))
    assert len(horizon) == 40
    times = {k:0 for k in horizon}
    with gzip.open(ROOT / "data/events/signals.csv.gz","rt",newline="") as f:
        for r in csv.DictReader(f):
            key = (r["planner"],int(r["seed"]))
            assert times[key] == int(r["tick"])
            assert 4 <= float(r["dwell_seen"]) <= 16
            times[key] += 1
    assert times == horizon and sum(times.values()) == 58056
    assert sum(int(v["orders"]) for v in ledgers.values()) == 488496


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


def check_cpu_runs(rows, ledger) -> int:
    """Verify that CPU sensitivity spans the same fitted runs and paired inputs."""
    keys = ("planner", "method", "seed", "model_seed")
    seen, pairs = set(), {}
    for row in rows:
        pair = tuple(row[k] for k in keys)
        run = (*pair, row["regime"])
        if run in seen or run not in ledger:
            raise ValueError(f"Repeated or unknown CPU run {run}")
        seen.add(run)
        if (row["stream_sha256"], int(row["orders"])) != ledger[run]:
            raise ValueError(f"CPU input mismatch {run}")
        if not all(re.fullmatch("[0-9a-f]{64}", row[x+"_sha256"])
                   for x in ("stream", "raw", "early", "controls")):
            raise ValueError(f"Invalid CPU digest {run}")
        if not 0 < int(row["drain_tick"]) <= 12000 or not 0 <= float(row["rebind_pct"]) <= 100:
            raise ValueError(f"Invalid CPU horizon or rebinding {run}")
        for field in ("mean_o2d", "bank0_o2d", "healthy_o2d", "tardiness_600"):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid CPU measurement {field} {run}")
        item = (row["stream_sha256"], row["early_sha256"], row["controls_sha256"])
        if pairs.setdefault(pair, item) != item:
            raise ValueError(f"Different saved CPU prefixes {pair}")
    if not seen or seen != ledger.keys() or 2*len(pairs) != len(seen):
        raise ValueError("Incomplete CPU sensitivity archive")
    return len(pairs)


def check_cpu_archive() -> None:
    regimes = {"L2-HealthyCounterfactual", "L2-StationDegradation"}
    fitted = {"FlowGate-ResMP", "Elastic2-ResMP", "FlowGate-v4"}
    fields = ("planner", "method", "seed", "model_seed", "regime")
    ledger = {}
    with gzip.open(ROOT / "data/locked/per_run.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            if ("T3" in row["suites"].split("|") and row["regime"] in regimes
                    and row["method"] in fitted):
                key = tuple(row[k] for k in fields)
                assert key not in ledger
                ledger[key] = row["stream_sha256"], int(row["orders"])
    assert len(ledger) == 1040
    with gzip.open(ROOT / "data/diagnostics/cpu_t3.csv.gz", "rt", newline="") as f:
        assert check_cpu_runs(csv.DictReader(f), ledger) == 520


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
    print(f"[PASS] Prespecified Holm classifications verified: {total} tests ({fav} favorable, {rev} reversals, {ns} inconclusive)")

    check_key_summaries()
    check_registry()
    print("[PASS] Family definitions and all 41,387 registered run identities matched")
    check_events()
    print("[PASS] 320 order matrices, 488,496 records, 58,056 service observations")
    check_parity()
    print("[PASS] Summary receipts and R1 parity (200/200) verified")
    check_cpu_archive()
    print("[PASS] Matched 1,040 separate CPU runs and 520 early event and action pairs")
    print("[ALL CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Verification requires assertions. Run without -O.")
    sys.exit(main())
