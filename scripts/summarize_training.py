"""Reconstruct ResMP update counts from episode scores and validation curves.

Use --episodes for the compact public rows, or supply the source model
directory with the original episodes.csv files. Neither mode loads weights.
"""
import argparse
import csv
import gzip
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PLANNERS = ("PIBT", "TG-PIBT")
SEEDS = (731, 1731, 2731, 3731, 4731)
REGIMES = ("R1-Steady", "R2-SingleSurge", "R3-HotspotShift",
           "R4-RotatingWaves", "R5-CorrelatedCorridor", "R6-HeteroSurge")
UPDATES = range(1, 121)
VALIDATIONS = range(0, 121, 10)
SIBLINGS = 6


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def selection(folder, planner):
    curve = read_csv(folder / "curve.csv")
    require([int(x["update"]) for x in curve] == list(range(121)), folder)
    val = defaultdict(dict)
    for r in read_csv(folder / "selection.csv"):
        u, key = int(r["update"]), (r["regime"], int(r["seed"]))
        require(r["planner"] == planner and not int(r["unfinished"])
                and key not in val[u], (folder, u, key))
        val[u][key] = float(r["mean"])
    require(set(val) == set(VALIDATIONS), folder)
    for u, row in enumerate(curve):
        require(row["planner"] == planner and bool(row["validation_mean_o2d"])
                == (u in VALIDATIONS), (folder, u))
        if u in VALIDATIONS:
            require(set(val[u]) == {(r, s) for r in REGIMES for s in range(10000, 10004)}
                    and abs(statistics.mean(val[u].values())
                            - float(row["validation_mean_o2d"])) < 1e-9, (folder, u))
    best = min(VALIDATIONS, key=lambda u: float(curve[u]["validation_mean_o2d"]))
    return curve, best


def generate(folder, planner, seed, curve, best, episodes):
    groups = defaultdict(list)
    for row in episodes:
        total, size, mean = int(row["area"]), int(row["orders"]), float(row["mean"])
        score = -(mean + .15*float(row["p95"]) + .10*float(row["clearance"]) + float(row["penalty"]))
        require(size > 0 and abs(total / size - mean) < 1e-10 and
                abs(float(row["score"]) - score) < 1e-10 and float(row["penalty"]) == 0 and
                int(row["active_cap"]) >= 0 and int(row["active_bank_plus_price"]) >= 0,
                (folder, row["update"], row["regime"], row["sibling"]))
        groups[row["regime"], int(row["update"])].append(row)
    require(set(groups) == {(r, u) for r in REGIMES for u in UPDATES}, folder)
    counts, decisions, results = defaultdict(int), defaultdict(int), []
    for i, regime in enumerate(REGIMES):
        streams, sds = set(), []
        accepted = active = steps = to_best = 0
        for u in UPDATES:
            rows = groups[regime, u]
            key = (folder, regime, u)
            require(sorted(int(r["sibling"]) for r in rows) == list(range(SIBLINGS))
                    and {int(r["group"]) for r in rows} == {(u-1)*len(REGIMES)+i}
                    and len({(r["seed"], r["stream_sha256"]) for r in rows}) == 1, key)
            streams.add(rows[0]["stream_sha256"])
            sd = statistics.pstdev(float(r["score"]) for r in rows)
            sds.append(sd)
            used = int(sd >= 1e-6)
            require({int(r["used"]) for r in rows} == {used}, key)
            accepted += used
            counts[u] += used
            for r in rows:
                ticks = int(r["ticks"])
                require(int(r["unfinished"]) == 0 and ticks > 0 and ticks % 20 == 0, key)
                active += int(r["active_cap"]) + int(r["active_bank_plus_price"]) > 0
                steps += used * (ticks // 20)
                decisions[u] += used * (ticks // 20)
                to_best += used * (u <= best)
        results.append(dict(planner=planner, init_seed=seed, regime=regime,
            sampled_groups=len(sds), distinct_streams=len(streams),
            sampled_episodes=len(sds)*SIBLINGS, included_groups=accepted,
            included_episodes=accepted*SIBLINGS, active_episodes=active,
            included_decisions=steps, min_score_sd=format(min(sds), ".9g"),
            max_score_sd=format(max(sds), ".9g"), best_update=best,
            included_episodes_to_best=to_best, validation_episodes=len(VALIDATIONS)*4))
    for u in UPDATES:
        require(counts[u] == int(curve[u]["used_groups"]) and
                decisions[u] == int(curve[u]["steps"])-int(curve[u-1]["steps"]), (folder, u))
    return results


def check(rows, folder, curve, best):
    require(sorted(r["regime"] for r in rows) == sorted(REGIMES), folder)
    for r in rows:
        lo, hi = float(r["min_score_sd"]), float(r["max_score_sd"])
        n, k = int(r["sampled_groups"]), int(r["included_groups"])
        require(n == len(UPDATES) and 0 <= k <= n and 0 < int(r["distinct_streams"]) <= n
                and n*SIBLINGS == int(r["sampled_episodes"])
                and k*SIBLINGS == int(r["included_episodes"])
                and 0 <= int(r["active_episodes"]) <= n*SIBLINGS
                and 0 <= lo <= hi and math.isfinite(hi)
                and (lo >= 1e-6) == (k == n) and (hi < 1e-6) == (k == 0)
                and int(r["best_update"]) == best
                and int(r["validation_episodes"]) == len(VALIDATIONS)*4, (folder, r["regime"]))
    require(sum(int(r["included_groups"]) for r in rows) ==
            sum(int(c["used_groups"]) for c in curve[1:]), folder)
    require(sum(int(r["included_decisions"]) for r in rows) == int(curve[-1]["steps"]), folder)
    require(sum(int(r["included_episodes_to_best"]) for r in rows) ==
            SIBLINGS*sum(int(c["used_groups"]) for c in curve[1:best+1]), folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--check", type=Path, metavar="CSV")
    parser.add_argument("--episodes", type=Path, metavar="CSV.GZ",
                        help="recompute group use from the public episode rows")
    args = parser.parse_args()
    compact = defaultdict(list)
    if args.episodes:
        with gzip.open(args.episodes, "rt", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                compact[r["planner"], int(r["init_seed"])].append(r)
        require(set(compact) == {(p, s) for p in PLANNERS for s in SEEDS}, args.episodes)
    rows = read_csv(args.check) if args.check else []
    if args.check:
        require(len(rows) == len(SEEDS)*len(PLANNERS)*len(REGIMES), args.check)
    for planner in PLANNERS:
        for seed in SEEDS:
            folder = args.models / planner / f"s{seed}"
            curve, best = selection(folder, planner)
            if args.check:
                fit = [r for r in rows if r["planner"] == planner and int(r["init_seed"]) == seed]
                check(fit, folder, curve, best)
            if args.episodes or not args.check:
                episodes = compact[planner, seed] if args.episodes else read_csv(folder / "episodes.csv")
                actual = generate(folder, planner, seed, curve, best, episodes)
                if args.check:
                    require(fit == [{k: str(v) for k, v in r.items()} for r in actual], folder)
                else:
                    rows.extend(actual)
    if args.check:
        if args.episodes:
            print("Recomputed score dispersion and use for", sum(map(len, compact.values())), "episodes.")
        print("Aggregate counts and checkpoint selection agree with all ten public fits.")
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
