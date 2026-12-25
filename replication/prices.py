"""Reconstruct S3 repricing, Table S6 to Table S8 and the shorter deadline.
All fees are measured in ticks per reassignment. No parameter changes a trip.
"""
from pathlib import Path
import argparse
from itertools import combinations
import pandas as pd
import numpy as np

POLICIES = ["AdaptiveDwell-PhaseCap", "Elastic2-AdaptiveDwell", "Elastic3-AdaptiveDwell",
            "ElasticAll-AdaptiveDwell", "FlowGate-ResMP", "Elastic2-ResMP"]
NAMES = ["Fixed", "Two", "Three", "All", "ResMP", "ResMP2"]
SLOW, NORMAL, WAVE = "L2-StationDegradation", "L2-HealthyCounterfactual", "L1-ContinuousWaves"


def envelope(intercept, slope, end):
    """Partition the nonnegative axis at all intersections. Adjacent winners tie."""
    x = {0., end}
    for i, j in combinations(range(len(intercept)), 2):
        if slope[i] != slope[j]:
            cross = (intercept[i] - intercept[j]) / (slope[j] - slope[i])
            if 0 < cross < end:
                x.add(cross)
    reached = []
    cuts = sorted(x)
    for left, right in zip(cuts, cuts[1:]):
        cost = intercept + slope * (left + (right-left)/2)
        i = np.argmin(cost)
        assert (cost == cost[i]).sum() == 1
        if not reached or reached[-1][1] != NAMES[i]:
            reached.append((round(float(left), 6), NAMES[i]))
    return reached


def limits(v, r):
    """Return the coefficients U, L3 and LAll for either time or tardiness."""
    assert np.all((r[..., 0] == 0) & (r[..., 1] > 0))
    assert np.all(r[..., 2:] > r[..., 1:2])
    k = [0, 2, 3]
    return (v[..., k] - v[..., 1:2]) / (r[..., 1:2] - r[..., k])


def entry(v, r, tardy):
    """Intersect three strict affine inequalities with the nonnegative half line."""
    a, b = limits(v, r), limits(tardy, r)
    def margins(x):
        return np.column_stack((x[:, 0], x[:, 0]-x[:, 1], x[:, 0]-x[:, 2]))
    c, m = margins(a), margins(b)
    cut = np.divide(-c, m, out=np.zeros_like(c), where=m!=0)
    lo = np.maximum(0., np.max(np.where(m>0, cut, -np.inf), axis=1))
    hi = np.min(np.where(m<0, cut, np.inf), axis=1)
    empty = (lo>=hi) | ((m==0) & (c<=0)).any(axis=1)
    valid = ~empty
    lo[empty] = np.inf
    # Find an interior point and check the original four costs for each surviving interval.
    gamma = np.where(np.isfinite(hi[valid]), (lo[valid]+hi[valid])/2, lo[valid]+1.)
    base = v[valid] + gamma[:, None] * tardy[valid]
    u = limits(base, r[valid])
    rho = (u[:,0] + np.maximum(0., u[:,1:].max(axis=1))) / 2
    cost = base + rho[:,None] * r[valid]
    assert (rho>=0).all() and (cost[:,1:2] < cost[:,[0,2,3]]).all()
    return lo, ((~empty) & np.isfinite(hi)), empty


def run(root):
    raw = pd.read_csv(root / "data/sensitivity/per_run.csv.gz")
    raw = raw[raw.suite=="S3"].copy()
    raw["fraction"] = raw.rebounds / raw.orders
    assert set(raw.method) == set(POLICIES)
    print("Table S6. Each pair gives the left endpoint and the cheapest rule to its right.")
    inputs = {}
    for regime in (WAVE, SLOW, NORMAL):
        for key, g in raw[raw.regime==regime].groupby(["planner","p_hot"], sort=True):
            assert g.groupby("seed").stream_sha256.nunique().eq(1).all()
            assert not g.duplicated(["seed","method","model_seed"]).any()
            assert g.groupby(["seed","method"]).size().unstack()[POLICIES].eq(
                [1,1,1,1,5,5], axis=1).all().all()
            group = g.groupby(["seed","method"])
            def get(c):
                a = group[c].mean().unstack()[POLICIES].to_numpy()
                assert a.shape==(10,6) and np.isfinite(a).all()
                return a
            mats = tuple(get(c) for c in ["mean_o2d", "fraction", "tardiness_600", "tardiness_450"])
            inputs[regime,key] = mats
            v, r, t, _ = (m.mean(0) for m in mats)
            if regime != NORMAL:
                print(regime[:2],*key,envelope(v[:4],r[:4],400))
            if regime == SLOW and key[1] == .65:
                for n in [4,6]:
                    print(" Fixed fee 400, premium up to 100",key[0],n,envelope(v[:n]+400*r[:n], t[:n],100))
    print("Before the shift, 0.40, PIBT, fee 180")
    def cost(mode):
        a,b,_,_ = inputs[mode,("PIBT",.4)]
        return (a+180*b).mean(0)
    x, y = cost(NORMAL),cost(SLOW)
    for n in [4,6]:
        print(n, envelope(x[:n], y[:n]-x[:n], 1))

    rng_w = np.random.default_rng(20261212)
    rng_p = np.random.default_rng(20261213)
    for (mode,key), arrays in inputs.items():
        if mode != SLOW:
            continue
        v,r,t,d = [z[:,:4] for z in arrays]
        draw = rng_w.integers(0,10,size=(10000,10))
        def point_and_draws(m):
            return np.vstack([m.mean(0), m[draw].mean(1)])
        a = limits(point_and_draws(v),point_and_draws(r))
        width = np.maximum(0,np.minimum(400,a[:,0])-np.maximum(0,a[:,1:].max(1)))
        print("S7", *key, "LAll, U, width", np.round([a[0,2],a[0,0],width[0]],6),
              "percentiles",np.quantile(width[1:],[.025,.975]), "positive",int((width[1:]>0).sum()))
        draw = rng_p.integers(0,10,size=(10000,10))
        start,bounded,empty = entry(*map(point_and_draws,[v,r,t]))
        point = start[0]
        tie = None
        if 0<point<np.inf:
            tie = round(float(limits((v+point*t).mean(0),r.mean(0))[0]),6)
        ci = np.quantile(start[1:],[.025,.975],method="inverted_cdf")
        print("S8",*key,"entry",round(point,6),"contact",tie,"percentiles",ci,
              "empty",int(empty[1:].sum()),"bounded",int(bounded[1:].sum()))
        if key[1]==.85:
            short,_,never = entry(*map(point_and_draws,[v,r,d]))
            print(" Deadline 450 entry", short[0],"empty",int(never[1:].sum()),
                  "only 600",int((never & ~empty)[1:].sum()),"only 450",int((empty & ~never)[1:].sum()))
            print(" U, L3, LAll at zero and their slopes for 450",
                  limits(v.mean(0),r.mean(0)),limits(d.mean(0),r.mean(0)))
    v,r,_,t = inputs[SLOW,("PIBT",.85)]
    a=v+1360*r+5.5*t
    for label,z in [("point",a.mean(0,keepdims=True)),("shifts",a),("leave one out",(a.sum(0)-a)/9)]:
        print("Fee 1360, premium 5.5, deadline 450",label,"strict ResMP2 wins",
              int((z[:,5]<z[:,:5].min(1)).sum()),"of",len(z))
        if len(z)==1:
            print(" Costs",np.round(z[0],6))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    run(p.parse_args().archive)
