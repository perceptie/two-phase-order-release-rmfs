"""Two post hoc checks on scope: available controllers and numerical inference."""
import numpy as np
import pandas as pd
from paired_decisions import AD, ROOT, FAULT, HEALTHY, OUT

GRAPH=["FlowGate-ResMP","Elastic2-ResMP"]
LEARNED=GRAPH+["FlowGate-v4"]


def envelope(names,a,b,stop):
    """Lower envelope of affine costs on [0,stop] or the positive ray."""
    pts={0.,stop}
    for i in range(len(names)):
        for j in range(i):
            if b[i]==b[j]:
                continue
            x=(a[i]-a[j])/(b[j]-b[i])
            if 0<x<stop:
                pts.add(x)
    cuts=sorted(pts)
    pieces=[]
    for lo,hi in zip(cuts,cuts[1:]):
        x=(lo+hi)/2 if np.isfinite(hi) else lo+1
        costs=a+x*b
        k=int(np.argmin(costs))
        assert np.count_nonzero(costs==costs[k])==1
        if pieces and pieces[-1][0]==k:
            pieces[-1][2]=hi
        else:
            if pieces:
                at_switch=a+lo*b
                for j in (k,pieces[-1][0]):
                    np.testing.assert_allclose(at_switch[j],at_switch.min(),atol=1e-8,rtol=1e-12)
            pieces.append([k,lo,hi])
    return [(names[k],lo,hi) for k,lo,hi in pieces]


def options():
    frame=pd.read_csv(ROOT/"data/sensitivity/per_run.csv.gz")
    data=frame[(frame.suite=="S3") & frame.regime.isin([HEALTHY,FAULT])]
    rows=[]
    for planner,hot,fee in [("PIBT",.40,180.),("PIBT",.65,400.),("TG-PIBT",.65,400.)]:
        g=data[(data.planner==planner)&(data.p_hot==hot)]
        assert g.seed.nunique()==10 and g.groupby("seed").stream_sha256.nunique().eq(1).all()
        counts=g.groupby(["regime","seed","method"]).size().unstack()
        assert counts.shape==(20,6) and counts[AD].eq(1).all().all() and counts[GRAPH].eq(5).all().all()
        cols=["mean_o2d","tardiness_600","rebind_pct"]
        by_seed=g.groupby(["regime","seed","method"])[cols].mean()
        f=by_seed.groupby(["regime","method"]).mean()
        f["cost"]=f.mean_o2d+fee*f.rebind_pct/100.
        for rules in (AD,AD+GRAPH):
            n=f.loc[HEALTHY].loc[rules]
            h=f.loc[FAULT].loc[rules]
            if hot==.40:
                axis,end,intercept,slope="probability",1.,n.cost,h.cost-n.cost
            else:
                axis,end,intercept,slope="premium",np.inf,h.cost,h.tardiness_600
            for name,lo,hi in envelope(rules,intercept.to_numpy(),slope.to_numpy(),end):
                rows.append(dict(planner=planner,hot=hot,fee=fee,axis=axis,rules=len(rules),winner=name,
                                 left=lo,right=hi,intercept=intercept[name],slope=slope[name]))
    return pd.DataFrame(rows)


def sensitivity(cpu):
    """Substitute the single-stream implementation for all three fitted policies.
    No tests are refitted. Each sign refers to a mean paired difference only.
    """
    locked=ROOT/"data/locked"
    data=pd.read_csv(locked/"per_run.csv.gz")
    d=data[data.suites.str.contains("T3") & data.regime.isin([FAULT,HEALTHY])].copy()
    key=["planner","method","seed","model_seed","regime"]
    metrics=["mean_o2d","healthy_o2d","bank0_o2d"]
    assert not d.duplicated(key).any() and not cpu.duplicated(key).any()
    fitted=d[d.method.isin(LEARNED)].set_index(key).sort_index()
    c=cpu.set_index(key).sort_index()
    assert len(c)==1040 and c.index.equals(fitted.index)
    assert fitted.stream_sha256.equals(c.stream_sha256) and fitted.orders.equals(c.orders)
    assert np.isfinite(c[metrics]).all().all() and c.drain_tick.le(12000).all()
    pairs=cpu.groupby(key[:-1])
    assert pairs.ngroups==520 and pairs.regime.nunique().eq(2).all()
    for field in ("early_sha256","controls_sha256"):
        print(field,"mismatching pairs",int(pairs[field].nunique().gt(1).sum()),"of",pairs.ngroups)
    modified=d.set_index(key)
    modified.loc[c.index,metrics]=c[metrics].to_numpy()
    def aggregate(x):
        means=x.groupby(["planner","method","seed","regime"])[metrics].mean()
        f=means.xs(FAULT,level="regime")
        n=means.xs(HEALTHY,level="regime")
        return pd.DataFrame({"l2_global_o2d":f.mean_o2d,
                 "l2_healthy_contagion":f.healthy_o2d-n.healthy_o2d,
                 "l2_bank0_net_delay":f.bank0_o2d-n.bank0_o2d})
    base,alt=aggregate(d),aggregate(modified)
    tests=pd.read_csv(locked/"stats_tables.csv")
    subset=tests[(tests.suite=="T3") & tests.metric.str.startswith("l2_") &
                 (tests.candidate.isin(LEARNED)|tests.baseline.isin(LEARNED))]
    runs=[]
    for t in subset.itertuples():
        def effect(a):
            values=a.loc[t.planner,t.metric]
            diff=values.loc[t.candidate]-values.loc[t.baseline]
            assert len(diff)==20 and diff.notna().all()
            return diff.mean()
        ref,new=effect(base),effect(alt)
        np.testing.assert_allclose(ref,t.mean_diff,rtol=0,atol=1e-9)
        runs.append(dict(id=t.id,planner=t.planner,candidate=t.candidate,baseline=t.baseline,
                         metric=t.metric,original=ref,cpu=new,shift=new-ref,
                         same_sign=np.sign(ref)==np.sign(new)))
    return pd.DataFrame(runs)


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    lines=options()
    lines.to_csv(OUT/"expanded_menu.csv",index=False)
    print(lines.round(6).to_string(index=False))
    runs=sensitivity(pd.read_csv(ROOT/"data/diagnostics/cpu_t3.csv.gz"))
    runs.to_csv(OUT/"cpu_contrasts.csv",index=False)
    print(runs.round(5).to_string(index=False))
    print("Sign agreement",int(runs.same_sign.sum()),"of",len(runs),
          "largest shift",float(runs["shift"].abs().max()))


if __name__=="__main__":
    run()
