"""Order-time integrals, menu comparisons and implementation checks beyond the test families."""
from paired_decisions import AD, FAULT, HEALTHY, ROOT, OUT
import numpy as np
import pandas as pd

WAVE="L1-ContinuousWaves"
KEY=["layout","planner","regime","seed","method","model_seed","fleet_n","fault_dwell",
     "fault_start","fault_end","p_hot","wave","cap_mult"]
BASE="W-RMFS-6Z"


def drain(data):
    waves=data[data.regime==WAVE]
    w=pd.read_csv(ROOT/"data/locked/phase_windows_per_run.csv")
    w=w[w.regime==WAVE].copy()
    assert (w.end-w.start==300).all() and not w.duplicated(KEY+["start"]).any()
    assert set(w.start)==set(range(0,1800,300))
    assert len(w)==len(waves)*6
    totals=300*w.groupby(KEY)[["pending","pre_pick","loaded"]].sum()
    a=waves.set_index(KEY).join(totals,validate="1:1").reset_index()
    cols=["pending","pre_pick","loaded"]
    a["after"]=a.mean_o2d*a.orders-a[cols].sum(axis=1)
    delay=(a.drain_tick-a.demand_end).clip(lower=0)
    assert (a.demand_end==1800).all() and a[cols].notna().all().all()
    for c in cols+["after"]:
        np.testing.assert_allclose(a[c],np.rint(a[c]),rtol=0,atol=1e-6)
        a[c]=np.rint(a[c])
    assert (delay<=a.after).all() and (a.after<=delay*a.orders).all()
    traces=pd.read_csv(ROOT/"data/diagnostics/l1_phase_occupancy.csv")
    sums=traces.loc[traces.tick>=1800].groupby(KEY).backlog.sum()
    assert len(sums)==10
    np.testing.assert_array_equal(sums.values,a.set_index(KEY).loc[sums.index,"after"].values)
    fields=cols+["after"]
    a[fields]=a[fields].div(a.orders,axis=0)
    print("Checked",len(a),"wave runs,",len(w),"windows and",len(sums),"tick traces")
    m=a[a.suites.str.contains("T2") & (a.layout==BASE)]
    results=[]
    for planner,x in m.groupby("planner"):
        g,h=[x[x.method==name].set_index("seed").sort_index()
             for name in ["PickCap-Only","PhaseCap-ranked"]]
        assert len(g)==15 and g.stream_sha256.equals(h.stream_sha256)
        diff=g[fields]-h[fields]
        np.testing.assert_allclose(diff.sum(axis=1),g.mean_o2d-h.mean_o2d,rtol=0,atol=1e-9)
        avg=diff.mean()
        results.append(dict(planner=planner,**avg.to_dict(),saving=avg.sum(),share=avg.after/avg.sum()))
    print(pd.DataFrame(results).round(5).to_string(index=False))
    return a[KEY+["orders","mean_o2d"]+fields]


def menu(data):
    """All fifteen policies in the main disruption study, without a tardiness premium."""
    x=data[(data.regime==FAULT)&data.suites.str.contains("T3")]
    assert x.groupby("seed").stream_sha256.nunique().eq(1).all()
    records=[]
    for planner,g in x.groupby("planner"):
        means=g.groupby(["method","seed"])[["mean_o2d","rebind_pct","bank0_o2d","healthy_o2d"]].mean()
        assert len(means)==15*20 and (means.groupby(level=0).size()==20).all()
        table=means.groupby(level=0).mean()
        w,r=table.mean_o2d.to_numpy(),table.rebind_pct.to_numpy()/100
        cuts=sorted({0.,400.}|{q for i in range(len(w)) for j in range(i)
                        if r[j]!=r[i] and 0<(q:=(w[i]-w[j])/(r[j]-r[i]))<400})
        for lower,upper in zip(cuts,cuts[1:]):
            costs=w+r*(lower+upper)/2
            best=costs.argmin()
            assert (costs==costs[best]).sum()==1
            name=table.index[best]
            if records and records[-1]["planner"]==planner and records[-1]["method"]==name:
                records[-1]["upper"]=upper
            else:
                records.append(dict(planner=planner,lower=lower,upper=upper,method=name,
                                    **table.iloc[best].to_dict()))
    return pd.DataFrame(records)


def checks(data):
    x=data[data.suites.str.contains("T1|T3") & data.method.isin(["PhaseCap",AD[0]])]
    a=x.pivot(index=["planner","seed","regime"],columns="method",values="raw_sha256")
    assert a.notna().all().all()
    for group in ["R","L1",HEALTHY]:
        sel=a[a.index.get_level_values("regime").str.startswith(group)]
        print(group,len(sel),"matched static/adaptive pairs,",sum(sel.iloc[:,0]==sel.iloc[:,1]),"identical")
    x=data[(data.regime=="R5-CorrelatedCorridor") & data.suites.str.contains("T2")]
    for p,y in x.groupby("planner"):
        a,b=[y[y.method==m].set_index("seed").sort_index() for m in ("BankCap-Only","PhaseCap-ranked")]
        assert a.stream_sha256.equals(b.stream_sha256) and len(a)==15
        print(p,"R5, identical event matrices",sum(a.raw_sha256==b.raw_sha256),"of 15")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(ROOT/"data/locked/per_run.csv.gz")
    drain(d).to_csv(OUT/"drain.csv",index=False)
    table=menu(d)
    table.to_csv(OUT/"menu.csv",index=False)
    print(table.round(4).to_string(index=False))
    checks(d)
