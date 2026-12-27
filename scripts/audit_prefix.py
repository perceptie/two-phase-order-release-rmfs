"""Check L2 event prefixes and repeat the S2 normal-service baseline calculation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
RECEIPTS = DATA / "diagnostics/l2_prefix.csv.gz"
F, N = "L2-StationDegradation", "L2-HealthyCounterfactual"
START = 200
KEY = ["planner", "seed", "method", "model_seed", "fleet_n", "fault_dwell", "fault_end", "p_hot"]
SUMMARY = ["f_prefix_sha256", "n_prefix_sha256", "first_difference_tick"]
HASHES = ["stream_sha256", "event_sha256", "destination_sha256", "raw_sha256"]
LEARNED = {"FlowGate-ResMP": "ResMP", "Elastic2-ResMP": "ResMP2", "FlowGate-v4": "v4"}
RELEASED = {"ZoneCap", "PhaseCap", "AdaptiveDwell-PhaseCap", "Elastic2-AdaptiveDwell"}
# Integrity check for the sorted receipt rows joined to their two ledger records.
LINK_SHA256 = "702dc801655424ab4607779c4063399ad6bbeb72048887a29071398799a36633"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ledgers():
    frames = []
    for source, label, count in [("locked", "suites", 3185), ("sensitivity", "suite", 5740)]:
        columns = KEY + HASHES + [label, "regime", "layout", "fault_start", "fleet", "wave",
                                 "cap_mult", "orders", "healthy_o2d", "l2_healthy_contagion"]
        data = pd.read_csv(DATA / source / "per_run.csv.gz", usecols=columns)
        part = data[data.regime.str.startswith("L2-")].rename(columns={label: "family"})
        check(len(part) == 2 * count and set(part.regime) == {F, N}, f"Incomplete L2 {source}")
        frames.append(part.assign(source=source))
    data = pd.concat(frames, ignore_index=True)
    check(not data.drop(columns="l2_healthy_contagion").isna().any().any(), "Missing run field")
    check(data.fault_start.eq(START).all(), "Unexpected onset")
    check(data.method.isin(LEARNED).equals(data.model_seed.ne(0)), "Unknown fitted policy")
    for col in HASHES:
        check(data[col].str.fullmatch("[0-9a-f]{64}").all(), f"Invalid {col}")
    f, n = [data[data.regime == branch].set_index(KEY, verify_integrity=True).sort_index()
            for branch in (F, N)]
    shared = ["source", "family", "layout", "fault_start", "fleet", "wave", "cap_mult",
              "orders", "stream_sha256"]
    check(f[shared].equals(n[shared]), "Mismatched pair keys, settings or order streams")
    np.testing.assert_allclose(f.healthy_o2d - n.healthy_o2d, f.l2_healthy_contagion,
                               rtol=0, atol=1e-9, equal_nan=False)
    return f, n


def sha(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def verify_matrix(a, ledger):
    check(a.dtype == np.dtype("<i4") and a.shape == (ledger.orders, 12), "Invalid order matrix")
    for col, block in zip(HASHES, [a[:, :6], a[:, 6:11], a[:, 11], a]):
        check(sha(block) == getattr(ledger, col), f"{ledger.Index} mismatched {col}")
    check((a[:, 6:10] >= 0).all(), "Missing event in a completed run")


def prefix(a):
    early = (a[:, 6:10] >= 0) & (a[:, 6:10] < START)
    return np.column_stack((np.where(early, a[:, 6:10], -1),
                            np.where(early[:, 1], a[:, 10], -1),   # assigned robot
                            np.where(early[:, 0], a[:, 11], -1))).astype("<i4", copy=False)  # destination


def compare(f, n):
    check(np.array_equal(f[:, :6], n[:, :6]), "Different external orders or order sequence")
    x, y = prefix(f), prefix(n)
    row, field = np.nonzero(x != y)
    first = -1
    if len(row):
        # Robot and destination become observable at assignment and release, respectively.
        clock = np.array([0, 1, 2, 3, 1, 0])[field]
        times = np.concatenate((x[row, clock], y[row, clock]))
        first = int(times[times >= 0].min())
    return sha(x), sha(y), first


def from_npz(roots, f, n):
    """Pair files by name and independently verify both embedded run identities."""
    lookups = [{r.Index: r for r in table.itertuples()} for table in (f, n)]
    rows = {}
    for root in roots:
        check(root.is_dir(), "Missing raw directory")
        files = list(root.rglob("*L2-*.npz"))
        faults = sorted(p for p in files if F in p.name)
        normals = {p for p in files if N in p.name}
        check(faults and {p.with_name(p.name.replace(F, N)) for p in faults} == normals,
              "Missing or unpaired episode files")
        for path in faults:
            matrices = []
            for branch, lookup in zip((F, N), lookups):
                with np.load(path.with_name(path.name.replace(F, branch)), allow_pickle=False) as z:
                    rec, a = json.loads(str(z["receipt"])), z["raw"]
                key = tuple(rec[c] for c in KEY)
                run = lookup[key]
                check(rec["regime"] == branch and rec["layout"] == run.layout
                      and rec["fault_start"] == START and rec["wave"] == run.wave
                      and rec["cap_mult"] == run.cap_mult, f"Different settings at {key}")
                verify_matrix(a, run)
                if branch == F:
                    pair = key
                else:
                    check(key == pair, f"Different pair keys at {pair}")
                matrices.append(a)
            check(pair not in rows, f"Repeated episode pair at {pair}")
            rows[pair] = compare(*matrices)
    check(rows.keys() == lookups[0].keys(), "Episode coverage differs from ledgers")
    return pd.DataFrame([rows[k] for k in f.index], index=f.index, columns=SUMMARY)


def check_released(f, n, receipts):
    """The two public NPZ files contain a subset of T3 with complete order matrices."""
    planners = ["PIBT", "TG-PIBT"]
    paths = [DATA / "events" / (p + ".npz") for p in planners]
    if not any(p.exists() for p in paths):
        print("Public event files absent. No independent prefix reconstruction from that subset.")
        return
    t3 = f.family.str.contains(r"(?:^|\|)T3(?:\||$)")
    subset = f[t3 & f.index.get_level_values("method").isin(RELEASED)]
    check(len(subset) == 160, "Unexpected public T3 coverage")
    normal = {r.Index: r for r in n.loc[subset.index].itertuples()}
    seen = 0
    for planner, path in zip(planners, paths):
        with np.load(path, allow_pickle=False) as z:
            for run in subset.loc[[planner]].itertuples():
                key = run.Index
                _, seed, method = key[:3]
                x, y = (z[f"{seed}_{branch}_{method}"] for branch in (F, N))
                verify_matrix(x, run)
                verify_matrix(y, normal[key])
                check(compare(x, y) == tuple(receipts.loc[key]), f"Public prefix mismatch at {key}")
                seen += 1
    check(seen == len(subset), "Incomplete public T3 check")
    print(f"Independently reconstructed {seen} T3 pairs from public event files.")


def verify_receipts(f, n, table):
    check(list(table.columns) == SUMMARY and f.index.equals(table.index), "Receipt coverage mismatch")
    for col in SUMMARY[:2]:
        check(table[col].str.fullmatch("[0-9a-f]{64}", na=False).all(), f"Invalid {col}")
    tick = table.first_difference_tick
    check(pd.api.types.is_integer_dtype(tick) and tick.between(-1, START - 1).all(),
          "Invalid first difference tick")
    check(tick.eq(-1).equals(table.f_prefix_sha256.eq(table.n_prefix_sha256)),
          "Digest equality contradicts first difference tick")
    # Commit to the run identities and full ledger hashes as well as the two prefix summaries.
    linked = pd.concat([f[["source", "family", "layout", "orders"] + HASHES],
                        n[HASHES].add_prefix("n_"), table], axis=1)
    digest = hashlib.sha256(linked.to_csv(lineterminator="\n").encode("utf-8")).hexdigest()
    print("Ledger/receipt SHA-256", digest)
    check(digest == LINK_SHA256, "Ledger/receipt integrity failure")


def summarize(f, table):
    d = f[["source", "family"]].join(table).reset_index()
    d["policy"] = d.method.map(LEARNED).fillna("non-learning")
    d["diff"] = d.first_difference_tick.ge(0)
    t3 = d[d.family.str.contains(r"(?:^|\|)T3(?:\||$)")]
    print("Pairs with different prefixes / all pairs")
    for name, part in [("locked", d[d.source == "locked"]), ("sensitivity", d[d.source == "sensitivity"]),
                       ("T3", t3), *[(f"T3 {p}", s) for p, s in t3.groupby("planner")], ("all", d)]:
        counts = []
        for label in ["non-learning", *LEARNED.values()]:
            subset = part.loc[part.policy == label, "diff"]
            counts.append(f"{label} {subset.sum()}/{len(subset)}" if len(subset) else f"{label} n/a")
        learned = part.loc[part.method.isin(LEARNED), "diff"]
        print(f"{name:<14}", "  ".join(counts), f" learned {learned.sum()}/{len(learned)}",
              f" total {part['diff'].sum()}/{len(part)}")


def sensitivity(f, n, show_cells):
    s = f.loc[f.family == "S2", ["healthy_o2d", "stream_sha256"]].copy()
    s["normal"] = n.loc[s.index, "healthy_o2d"]
    s["event"] = n.loc[s.index, "event_sha256"]
    s = s.reset_index()
    unit = ["planner", "method", "model_seed", "seed"]
    group = s.groupby(unit)
    check(len(group) == 260 and group.size().eq(12).all() and
          group.stream_sha256.nunique().eq(1).all(), "Unbalanced S2 repeated normals")
    variants = group.event.nunique()
    fitted = variants[variants.index.get_level_values("method").isin(LEARNED)]
    check(len(fitted) == 200, "Unexpected number of fitted S2 groups")
    print(f"S2 fitted groups with multiple normal event hashes {fitted.gt(1).sum()}/{len(fitted)}"
          f" (maximum distinct hashes {fitted.max()})")
    s["paired"] = s.healthy_o2d - s.normal
    s["mean_normal"] = s.healthy_o2d - group.normal.transform("mean")
    s["factor"] = s.fault_dwell / 4
    s["duration"] = s.fault_end - START
    cell = ["planner", "method", "factor", "duration"]
    check(set(s.factor) == {2, 3, 4, 6} and set(s.duration) == {250, 500, 1000}
          and not s.duplicated(unit + cell[2:]).any(), "Invalid S2 severity grid")
    # Average fits within a seed, then take the unweighted average across seeds.
    by_seed = s.groupby(cell + ["seed"])[["paired", "mean_normal"]].mean()
    cells = by_seed.groupby(cell).mean()
    check(len(cells) == 120 and by_seed.groupby(cell).size().eq(10).all(), "Incomplete S2 surface")
    cells["change"] = cells.mean_normal - cells.paired
    changed = (np.sign(cells.paired) != np.sign(cells.mean_normal)).sum()
    print(f"S2 sign changes {changed}/{len(cells)}, negative cells "
          f"{(cells.paired < 0).sum()} paired and {(cells.mean_normal < 0).sum()} mean-normal")
    worst = cells.change.abs().idxmax()
    print(f"Largest absolute change {abs(cells.loc[worst, 'change']):.6f} ticks at {worst}"
          f" ({cells.loc[worst, 'paired']:.6f} to {cells.loc[worst, 'mean_normal']:.6f})")
    selected = cells.loc[[("TG-PIBT", m, 6, 1000) for m in ["FlowGate-ResMP", "Elastic2-ResMP"]]]
    print((cells if show_cells else selected).to_string(float_format=lambda x: f"{x:.6f}"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-root", type=Path, nargs="+", action="extend", metavar="DIR",
                     help="reconstruct all pairs from one parent directory or both episode directories")
    cli.add_argument("--write-rebuilt", type=Path, metavar="FILE.csv.gz",
                     help="save a new gzip copy of the full reconstruction (requires --raw-root)")
    cli.add_argument("--show-cells", action="store_true", help="print all 120 S2 cells")
    args = cli.parse_args()
    if args.write_rebuilt and not args.raw_root:
        cli.error("--write-rebuilt requires --raw-root")
    f, n = ledgers()
    rebuilt = from_npz(args.raw_root, f, n) if args.raw_root else None
    if RECEIPTS.exists() or rebuilt is None:
        table = pd.read_csv(RECEIPTS).set_index(KEY, verify_integrity=True).sort_index()
        if rebuilt is not None:
            pd.testing.assert_frame_equal(table, rebuilt, check_exact=True)
            print(f"All {len(table)} reconstructed pairs match the receipt file.")
    else:
        table = rebuilt
        print(f"Reconstructed {len(table)} pairs without a pre-existing receipt file.")
    verify_receipts(f, n, table)
    check_released(f, n, table)
    summarize(f, table)
    sensitivity(f, n, args.show_cells)
    if args.write_rebuilt:
        with args.write_rebuilt.open("xb") as out, gzip.GzipFile(filename="", mode="wb",
                                                               fileobj=out, mtime=0) as gz:
            gz.write(rebuilt.to_csv(lineterminator="\n").encode("utf-8"))


if __name__ == "__main__":
    main()
