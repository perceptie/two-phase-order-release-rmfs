"""Rebuild the prespecified contrasts with no simulator or model dependencies.
The analysis starts from the hypotheses, the register and the two run ledgers.
Saved test rows and saved differences serve only as cross-checks at the end.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import bootstrap, wilcoxon

F = "L2-StationDegradation"
N = "L2-HealthyCounterfactual"
FITS = [731, 1731, 2731, 3731, 4731]
MODEL_SEEDS = {"FlowGate-ResMP": FITS, "Elastic2-ResMP": FITS, "FlowGate-v4": FITS[:3]}
GROUP = {"l2_bank0_net_delay": "bank0_o2d", "l2_healthy_contagion": "healthy_o2d"}
MEAN = {"mean_o2d", "l1_o2d", "l2_global_o2d"}


def input_frames(data):
    registry = pd.read_csv(data / "calibration/registered_runs.csv.gz")
    ids = list(registry.columns)
    bench = pd.read_csv(data / "locked/per_run.csv.gz")
    other = pd.read_csv(data / "sensitivity/per_run.csv.gz").rename(columns={"suite": "suites"})
    seen = pd.concat([bench[ids], other[ids]], ignore_index=True)
    assert not registry.duplicated().any() and not seen.duplicated().any()
    for part in (bench, other):
        assert part.unfinished.eq(0).all() and part.orders.eq(part.delivered).all()
    def canonical(df):
        return df.sort_values(ids).reset_index(drop=True)
    pd.testing.assert_frame_equal(canonical(registry), canonical(seen), check_exact=True)
    print("Unique run keys", len(seen), "benchmark", len(bench), "sensitivity", len(other))

    bench["suite"] = bench.suites.str.split("|", regex=False)
    rows = bench.explode("suite")
    keys = ["suite", "layout", "planner", "method"]
    assert not rows.duplicated(keys + ["regime", "seed", "model_seed"]).any()
    return {k: group for k, group in rows.groupby(keys, sort=False)}


def sample(groups, h, policy):
    seeds = h["seeds"].split("..")
    ids = list(range(int(seeds[0]), int(seeds[1]) + 1))
    assert len(ids) == h["n"]
    fitted = MODEL_SEEDS.get(policy, [0])
    candidates = groups[h["suite"], h["layout"], h["planner"], policy]
    candidates = candidates[candidates.seed.isin(ids)]
    assert sorted(candidates.model_seed.unique()) == fitted
    lookup = ["seed", "model_seed"]
    scene, metric = h["scene_or_pool"], h["metric"]
    assert metric in MEAN or metric in GROUP
    history = candidates[candidates.regime == scene]
    if scene == "R1-R6":
        history = candidates[candidates.regime.str.match(r"^R[1-6]-")]
        by_fit = history.groupby(lookup)
        assert by_fit.regime.nunique().eq(6).all()
        values = by_fit.mean_o2d.sum() / 6
    elif metric in GROUP:
        baseline = candidates[candidates.regime == N]
        assert scene == F
        f, n = (part.set_index(lookup).sort_index() for part in (history, baseline))
        assert f.stream_sha256.equals(n.stream_sha256)
        values = f[GROUP[metric]] - n[GROUP[metric]]
    else:
        values = history.set_index(lookup).mean_o2d
    matrix = values.unstack().loc[ids, fitted].to_numpy()
    assert matrix.shape == (len(ids), len(fitted)) and np.isfinite(matrix).all()
    paired = history.groupby(["regime", "seed"]).stream_sha256
    assert paired.nunique().eq(1).all()
    # Exploding suite memberships retains the original benchmark row index.
    used = set(history.index)
    if metric in GROUP:
        used.update(baseline.index)
    return ids, matrix.mean(axis=1), paired.first(), used


def exact_flip(d):
    # For the absolute sum the two sign vectors s and -s are equivalent.
    # Keep one sign fixed and enumerate the others in small batches.
    distance = abs(d.sum()) - 16 * np.finfo(d.dtype).eps * np.abs(d).sum()
    count = 1 << (len(d) - 1)
    bits = np.arange(len(d))
    exceed = 0
    for i in range(0, count, 8192):
        pattern = np.arange(i, min(i + 8192, count))[:, None]
        signed = np.where((pattern >> bits) & 1, d, -d)
        exceed += (np.abs(signed.sum(axis=1)) >= distance).sum()
    return exceed / count


def summary(d):
    if np.ptp(d) == 0:
        low = high = d[0]
    else:
        low, high = bootstrap((d,), np.mean, method="BCa", confidence_level=.95,
                              n_resamples=10_000, rng=np.random.default_rng(20261212)).confidence_interval
    wp = (wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto").pvalue
          if np.any(d) else 1.)
    return {"n": len(d), "mean_diff": d.mean(), "median_diff": np.median(d),
            "wins": (d < 0).sum(), "ties": (d == 0).sum(), "losses": (d > 0).sum(),
            "bca_low": low, "bca_high": high, "permutation_p": exact_flip(d), "wilcoxon_p": wp}


def adjust(p):
    ordered = p.sort_values()
    m = len(p)
    return (ordered * np.arange(m, 0, -1)).cummax().clip(upper=1).reindex(p.index)


def compare(computed, file, keys):
    saved = pd.read_csv(file)
    def indexed(t):
        return t.set_index(keys, verify_integrity=True).sort_index()
    left, right = indexed(computed), indexed(saved)
    assert left.index.equals(right.index)
    for field in left:
        np.testing.assert_allclose(left[field], right[field], rtol=1e-10, atol=1e-12, err_msg=field)
    print("Matched", len(left), file.name, "rows")


def run(root):
    data = root / "data"
    groups = input_frames(data)
    families = json.loads((data / "calibration/statistical_families.json").read_text())["families"]
    pairs, rows = [], []
    coverage = {}
    for name, family in families.items():
        assert family["holm_scope"] == "within_family_id"
        coverage[name] = set()
        for h in family["hypotheses"]:
            ids, a, stream_a, used_a = sample(groups, h, h["candidate"])
            ids_b, b, stream_b, used_b = sample(groups, h, h["baseline"])
            coverage[name].update(used_a, used_b)
            assert ids == ids_b and stream_a.equals(stream_b)
            delta = a - b
            for s, x, y, d in zip(ids, a, b, delta, strict=True):
                pairs.append((name, h["id"], s, x, y, d))
            rows.append(dict(family_id=name, id=h["id"], **summary(delta)))
    print("Distinct benchmark rows by family", {name: len(coverage[name]) for name in sorted(coverage)})
    print("Distinct benchmark rows in any contrast", len(set().union(*coverage.values())))
    columns = ["family_id", "id", "test_seed", "candidate_value", "baseline_value", "delta"]
    compare(pd.DataFrame(pairs, columns=columns), data / "locked/paired_differences.csv", columns[:3])
    tests = pd.DataFrame(rows)
    by_family = tests.groupby("family_id")
    tests["holm_perm_p"] = by_family.permutation_p.transform(adjust)
    tests["holm_wilcoxon_p"] = by_family.wilcoxon_p.transform(adjust)
    compare(tests, data / "locked/stats_tables.csv", ["family_id", "id"])
    passed = (tests.holm_perm_p < .05) & (tests.holm_wilcoxon_p < .05)
    favorable = passed & (tests.mean_diff < 0)
    reverse = passed & (tests.mean_diff > 0)
    assert (favorable | reverse).equals(passed)
    counts = pd.DataFrame({"favorable": favorable, "reverse": reverse, "undecided": ~passed})
    report = counts.groupby(tests.family_id).sum()
    report.loc["Total"] = counts.sum()
    print(report.to_string())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    run(parser.parse_args().archive)
