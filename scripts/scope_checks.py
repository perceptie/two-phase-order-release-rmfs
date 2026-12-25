"""Post hoc checks on timing, ranking and the choice of controller.

The price point below is a counterexample to extending a four-rule result
to other controllers. It is outside the plotted fee range.
"""
import numpy as np
import pandas as pd
from paired_decisions import ROOT, OUT, FAULT, AD
from order_phases import verified_orders
from penalty_regions import coefficients, thresholds, margins


def arrival_window():
    histories = {key: value for key, value in verified_orders()
                 if key[2] == "F" and key[3] in ("Static", "Adaptive")}
    rows = []
    for (planner, seed, _, method), (home, _, t, _, lag) in histories.items():
        if method != "Static":
            continue
        assigned, _, other, _, new = histories[planner, seed, "F", "Adaptive"]
        np.testing.assert_array_equal(home, assigned)
        np.testing.assert_array_equal(t[:, 0], other[:, 0])
        window = (200 <= t[:, 0]) & (t[:, 0] < 700)
        for name, group in (("0", home == 0), ("others", home != 0)):
            v = (new-lag)[window & group]
            assert len(v)
            rows.append(dict(planner=planner, seed=seed, group=name,
                             orders=len(v), delta=v.mean(), faster=int((v < 0).sum())))
    out = pd.DataFrame(rows).sort_values(["planner", "seed", "group"])
    assert len(out) == 80 and not out.duplicated(["planner", "seed", "group"]).any()
    print(out.groupby(["planner", "group"]).agg(total=("orders", "sum"),
          delta=("delta", "mean"), fewer_ticks=("delta", lambda x: (x < 0).sum())))
    return out


def scan_order():
    runs = pd.read_csv(ROOT/"data/locked/per_run.csv.gz")
    subset = runs[(runs.layout == "W-RMFS-6Z") & (runs.regime == FAULT)]
    def observations(method, suite):
        part = subset[(subset.method == method) & subset.suites.str.contains(suite)]
        return part.set_index(["planner", "seed"], verify_integrity=True).sort_index()
    ranked = observations("AdaptiveDwell-ranked", "T2")
    usual = observations(AD[0], "T3").loc[ranked.index]
    assert len(usual) == 30 and ranked.stream_sha256.equals(usual.stream_sha256)
    effects = pd.DataFrame(dict(same_events=ranked.event_sha256 == usual.event_sha256,
                                delta=ranked.bank0_o2d-usual.bank0_o2d))
    print(effects.groupby("planner").agg(identical=("same_events", "sum"),
          delta=("delta", "mean"), fewer_ticks=("delta", lambda x: (x < 0).sum())))
    return effects.reset_index()


def paired_deadlines(data):
    """Keep the same seed indices in the two deadline calculations of Table S8."""
    rng = np.random.default_rng(20261213)
    rows = []
    part = data[(data.suite == "S3") & data.method.isin(AD) & (data.regime == FAULT)]
    for (planner, hot), g in part.groupby(["planner", "p_hot"], sort=True):
        idx = rng.integers(10, size=(10000, 10))
        ok = []
        for deadline in [600, 450]:
            sample = coefficients(g, deadline)
            mean = sample.mean(axis=0, keepdims=True)
            if hot == .85 and deadline == 600:
                _, lower = margins(mean)
                line = lower[0, 1]
                print(planner, "All fee lower bound, intercept and slope", line)
                assert line[0] > 400 and line[1] >= 0
            ok.append(np.isfinite(thresholds(sample[idx].mean(axis=1))[0]))
        a, b = ok
        rows.append(dict(planner=planner, hot=hot, only_600=(a & ~b).sum(),
                         only_450=(~a & b).sum(), both=(a & b).sum(), neither=(~a & ~b).sum()))
    table = pd.DataFrame(rows)
    print(table[table.hot == .85].to_string(index=False))
    return table


def controller_example(data):
    # Hold service, demand and valuation fixed, but add two fitted rules.
    x = data[(data.suite == "S3") & (data.regime == FAULT) &
             (data.p_hot == .85) & (data.planner == "PIBT")]
    names = AD+["FlowGate-ResMP", "Elastic2-ResMP"]
    counts = x.groupby(["seed","method"]).size().unstack()[names]
    assert (counts.to_numpy() == np.array([1,1,1,1,5,5])).all() and len(counts)==10
    assert x.groupby("seed").stream_sha256.nunique().eq(1).all()
    z = x.groupby(["method", "seed"])[["mean_o2d","tardiness_450","rebind_pct"]].mean()
    z["cost"] = z.mean_o2d + 5.5*z.tardiness_450 + 1360*z.rebind_pct/100
    totals = z.groupby(level=0).mean().loc[names]
    c = z.cost.unstack("method")[names]
    def best(table):
        ordered = np.sort(table.to_numpy(),axis=1)
        assert np.all(ordered[:, 0] < ordered[:, 1])
        return table.idxmin(axis=1).value_counts().reindex(names, fill_value=0)
    totals["wins"] = best(c)
    totals["leave_one_out_wins"] = best((c.sum()-c)/(len(c)-1))
    print(totals.round(5).to_string())
    return totals.reset_index()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    arrival_window().to_csv(OUT/"arrival_window.csv", index=False)
    scan_order().to_csv(OUT/"scan_order.csv", index=False)
    source = pd.read_csv(ROOT/"data/sensitivity/per_run.csv.gz")
    paired_deadlines(source).to_csv(OUT/"paired_deadlines.csv", index=False)
    controller_example(source).to_csv(OUT/"controller_example.csv", index=False)
