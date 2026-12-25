"""Additional policy comparisons, pricing examples, workload and audit coverage.
No policy is re-fitted and no trajectory is re-simulated. The optional input
directory contains data/. No new hypotheses are added to the six test families.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

N,F,W="L2-HealthyCounterfactual","L2-StationDegradation","L1-ContinuousWaves"
AD,TWO,THREE,ALL=("AdaptiveDwell-PhaseCap","Elastic2-AdaptiveDwell",
                  "Elastic3-AdaptiveDwell","ElasticAll-AdaptiveDwell")
FOUR=[AD,TWO,THREE,ALL]
JSQ="JSQ-Bind"
BASE="W-RMFS-6Z"
KEY="layout planner regime seed method model_seed fleet_n fault_dwell fault_start fault_end p_hot wave cap_mult".split()


def audit(root,locked,sensitivity):
    print("Additional checks of the recorded evaluations")
    all_checks=[]
    for suite,table in (("locked",locked),("sensitivity",sensitivity)):
        x=pd.read_csv(root/"data"/suite/"audit_receipts.csv")
        assert not x.duplicated(KEY).any()
        assert not table.duplicated(KEY).any()
        labels=(["suites"] if suite=="locked" else ["suite"])+["ticks","fleet"]
        merged=x.merge(table[KEY+labels],on=KEY,validate="one_to_one",how="left",indicator=True)
        assert merged._merge.eq("both").all()
        assert ((merged.physics_ticks>=0)&(merged.physics_ticks<=merged.ticks)).all()
        assert merged.robot_ticks.eq(merged.physics_ticks*merged.fleet).all()
        all_checks.append(merged)
        if suite=="locked":
            print(" T3 physical robot-ticks",int(merged.loc[merged.suites.str.contains("T3"),"robot_ticks"].sum()))
    a=pd.concat(all_checks,ignore_index=True)
    x=a.groupby("planner").robot_ticks.sum()
    print(" Physical robot-ticks",x.to_dict(),"RHCR-PP percent",round(100*x["RHCR-PP"]/x.sum(),6))
    p=pd.read_csv(root/"data/locked/paired_differences.csv",float_precision="round_trip")
    groups={}
    for name,g in p.groupby("id"):
        seq=tuple(zip(g.test_seed,g.delta))
        groups.setdefault(seq,[]).append(name)
    print(" Distinct ordered seed/difference vectors",len(groups),"reused",sorted(v for v in groups.values() if len(v)>1))


def windows(root,locked):
    """Deduct the six intervals' areas from total time, after matching run keys."""
    win=pd.read_csv(root/"data/locked/phase_windows_per_run.csv")
    win=win[win.regime==W].copy()
    assert not win.duplicated(KEY+["start"]).any()
    assert set(win.start)==set(range(0,1800,300)) and win.end.sub(win.start).eq(300).all()
    win["area"]=(win.pending+win.pre_pick+win.loaded)*300
    np.testing.assert_allclose(win.area,win.area.round(),atol=1e-7,rtol=0)
    win["area"]=win.area.round().astype("int64")
    sums=win.groupby(KEY).area.agg(["size","sum"])
    runs=locked[locked.regime==W].set_index(KEY,verify_integrity=True)
    assert len(runs)==len(sums) and sums["size"].eq(6).all()
    tab=runs.join(sums,how="inner",validate="1:1").reset_index()
    assert len(tab)==len(runs) and tab.demand_end.eq(1800).all()
    accumulated=tab.mean_o2d*tab.orders
    np.testing.assert_allclose(accumulated,np.rint(accumulated),rtol=0,atol=1e-7)
    tail=accumulated.round().astype("int64")-tab["sum"]
    duration=(tab.drain_tick-tab.demand_end).clip(lower=0)
    assert (duration<=tail).all() and (tail<=duration*tab.orders).all()
    tab["tail_per_order"]=tail/tab.orders
    print("Continuous waves, runs and windows",len(tab),len(win))
    select=tab[tab.suites.str.contains("T2")&tab.layout.eq(BASE)]
    for planner,g in select.groupby("planner"):
        x,y=[g[g.method==r].set_index("seed",verify_integrity=True).sort_index()
             for r in ("PickCap-Only","PhaseCap-ranked")]
        assert len(x)==15 and x.stream_sha256.equals(y.stream_sha256)
        saving=(x.mean_o2d-y.mean_o2d).mean()
        a,b=x.tail_per_order.mean(),y.tail_per_order.mean()
        print(" ",planner,"overall saving and tails per arrival, tail share (%)",
              np.round([saving,a,b,(a-b)*100/saving],6).tolist())


def envelope(intercept,slope,end):
    """Return successive winners on open intervals. Boundaries may be ties."""
    points={0.,float(end)}
    for i,j in combinations(intercept.index,2):
        if slope[i]!=slope[j]:
            value=(intercept[j]-intercept[i])/(slope[i]-slope[j])
            if 0<value<end:
                points.add(value)
    pts=sorted(points)
    winners=[]
    for low,high in zip(pts,pts[1:]):
        cost=intercept+(low+high)/2*slope
        winner=cost.idxmin()
        assert cost.eq(cost.min()).sum()==1
        if not winners or winner!=winners[-1][-1]:
            winners.append((round(float(low),7),winner))
    return winners


def service_region(times,rate,service,winners):
    """Certify a continuous joint fee and service range on the observed shifts.

    Holding the menu fixed, tightening the target only removes competitors.
    Keep the chosen rule feasible at the strict end, then compare it with
    all rivals eligible at the loose end. Every cost difference is affine
    in the fee, so its two endpoint values suffice for the entire range.
    """
    rows=[]
    for drop in [None,*times.index]:
        use=times.index if drop is None else times.index.drop(drop)
        elapsed=times.loc[use].mean()
        fraction=rate.loc[use].mean()
        demand=service.loc[use]
        measures=(0*demand.mean(),demand.mean(),demand.max())
        for winner,metric in zip(winners,measures,strict=True):
            assert metric[winner]<76
            competing=metric[(metric<86)&(metric.index!=winner)].index
            margin=np.inf
            for fee in (60,150):
                cost=elapsed+fee*fraction
                if len(competing):
                    margin=min(margin,float(cost[competing].min()-cost[winner]))
            assert margin>0
            rows.append((winner,metric[winner],len(competing),margin))
    results=pd.DataFrame(rows,columns=["winner","maximum_required","rivals","margin"])
    print("  Joint check. Fees from 60 to 150, bank 0 target from 76 to 86, both inclusive.")
    print("  Each row covers all shifts and every omission of one shift.")
    for winner,g in results.groupby("winner",sort=False):
        print(" ",winner,len(g),"sets. Maximum service statistic for the constraint",
              "unconstrained" if winner==winners[0] else round(float(g.maximum_required.max()),6),
              "largest eligible rival count",
              int(g.rivals.max()),"smallest margin",
              round(float(g.margin.min()),6) if g.rivals.max() else "sole feasible choice")


def menu(locked):
    """15 policies. Collapse fits inside a shift. A shift is the sampling unit."""
    t3=locked[locked.suites.str.contains("T3")]
    assert set(t3.regime)=={W,N,F}
    data=t3[t3.regime.isin([N,F])].copy()
    data["rate"]=data.rebounds/data.orders
    np.testing.assert_allclose(data.rate*100,data.rebind_pct,atol=1e-10,rtol=0)
    for planner,g in data.groupby("planner"):
        print("T3",planner)
        assert set(g.regime)=={F,N} and g.layout.eq(BASE).all()
        assert g.groupby("seed").stream_sha256.nunique().eq(1).all()
        assert g.groupby(["seed","method","model_seed"]).size().eq(2).all()
        t=g.groupby(["regime","seed","method"])[["mean_o2d","rate","bank0_o2d","healthy_o2d"]].mean()
        assert len(t)==2*20*15 and t.groupby(level=[0,1]).size().eq(15).all()
        z=t.loc[F]
        normal=t.loc[N]
        assert z.index.equals(normal.index)
        delta=(z.bank0_o2d-normal.bank0_o2d).unstack()
        print("  Changes in bank 0 extra delay, JSQ vs CONWIP and Two vs Adaptive",
              np.round([(delta[JSQ]-delta["CONWIP"]).mean(),(delta[TWO]-delta[AD]).mean()],7).tolist())
        a=z.groupby("method").mean()
        b=normal.groupby("method").mean()
        print("  Slowdown, fee 0 to 400",envelope(a.mean_o2d,a.rate,400))
        cost_a=a.mean_o2d+100*a.rate
        cost_b=b.mean_o2d+100*b.rate
        print("  Fee 100, slowdown probability 0 to 1",envelope(cost_b,cost_a-cost_b,1))
        changes=z.xs(TWO,level="method")-z.xs(JSQ,level="method")
        print("  Two minus JSQ means",changes.mean().round(7).to_dict())
        print("  Shifts on which Two is better, by column",(changes<0).sum().to_dict())
        print("  Two cheaper than JSQ at 100",sum(changes.mean_o2d+100*changes.rate<0))
        times=z.mean_o2d.unstack()
        rate=z.rate.unstack()
        service=z.bank0_o2d.unstack()
        costs=times+100*rate
        def select(ids):
            m=costs.loc[ids].mean()
            h=service.loc[ids]
            out=[]
            for sub in (m,m[h.mean()<80],m[h.max()<80]):
                if len(sub):
                    assert (sub==sub.min()).sum()==1
                    out.append(sub.idxmin())
                else:
                    out.append("None")
            return tuple(out)
        winners=select(times.index)
        print("  Unrestricted, group average <80, each shift <80",winners)
        print("  For each eligible choice, cost and bank 0 mean/max",
              {w:np.round([costs[w].mean(),service[w].mean(),service[w].max()],6).tolist()
               for w in winners if w!="None"})
        print("  Choices on leaving out one shift",dict(Counter(
            select(times.index.drop(s)) for s in times.index)))
        if planner=="TG-PIBT":
            service_region(times,rate,service,winners)
            # Only the three methods with fitted parameters have nonzero model seeds.
            fits=set(g.loc[g.model_seed>0,"method"])
            plain=times.columns.difference(fits)
            assert len(plain)==12 and len(fits)==3
            eligible=service[plain].mean()<80
            best=costs[plain].mean()[eligible].idxmin()
            print("  Without fitted policies, at 100 and a mean target of 80",
                  best,round(float(costs[best].mean()),6))
            for name in dict.fromkeys([*winners,TWO]):
                print(" ",name,"cost, bank 0 mean and worst shift",
                      np.round([costs[name].mean(),service[name].mean(),service[name].max()],6).tolist())
        print("  Lowest cross-shift mean in bank 0",round(float(service.mean().min()),6))


def per_shift(sens):
    """Distinguish per-stream and ten-stream lowest costs for the four rules."""
    x=sens[(sens.suite=="S3")&(sens.regime==F)&sens.method.isin(FOUR)].copy()
    x["rate"]=x.rebounds/x.orders
    for key,g in x.groupby(["planner","p_hot"]):
        assert g.groupby("seed").stream_sha256.nunique().eq(1).all()
        d,r=[g.pivot(index="seed",columns="method",values=col)[FOUR] for col in ("mean_o2d","rate")]
        assert d.shape==r.shape==(10,4) and d.notna().all().all()
        records={}
        def interval(v,u):
            lower=0.
            upper=float("inf")
            for rule in (AD,THREE,ALL):
                slope=u[rule]-u[TWO]
                diff=v[TWO]-v[rule]
                if slope>0: lower=max(lower,diff/slope)
                elif slope<0: upper=min(upper,diff/slope)
                elif diff>=0: return None
            return np.round([lower,upper],6).tolist() if lower<upper else None
        for seed in d.index:
            region=interval(d.loc[seed],r.loc[seed])
            if region is not None: records[seed]=region
        print("S3",key,"positive intervals by shift",len(records),"of",len(d),
              "interval for means",interval(d.mean(),r.mean()))
        if key==("PIBT",.65):
            print("  Individual intervals",records)
            cost=d+320*r
            print("  Cost at 320 in Fixed, Two, Three, All order")
            print("  90206",cost.loc[90206].round(6).tolist(),"across shifts",cost.mean().round(6).tolist())
            print("  Numbers of lowest costs at 320",cost.idxmin(axis=1).value_counts().to_dict())


def run(root):
    a,b=[pd.read_csv(root/"data"/p/"per_run.csv.gz") for p in ("locked","sensitivity")]
    audit(root,a,b)
    windows(root,a)
    menu(a)
    per_shift(b)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    run(parser.parse_args().root)
