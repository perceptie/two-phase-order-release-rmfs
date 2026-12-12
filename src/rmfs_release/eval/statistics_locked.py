"""The 164 fixed comparisons, with independent paired test seeds as the sampling units."""
import itertools
import json
from collections import Counter
import numpy as np
import pandas as pd
import scipy
from scipy.stats import bootstrap, wilcoxon

from registry import (SHORT, WAVE, FAULT, HEALTH, RANKED, IMM, ZONE, V4, RES, E2RES, WEIGHTS)
from preflight import OUT, store
from preflight import BASE,ROOT
from hashlib import sha256
ADD=ROOT/BASE/"calibration/statistical_families.json"

FIXED = 20261212
KEY = ["suite","layout","planner","regime","method","model_seed","seed"]
BASIC = ["mean_o2d","p95_o2d","max_o2d","throughput","peak_backlog","bank0_o2d","healthy_o2d",
         "p99_o2d",*[f"{prefix}_{v}" for prefix in ("otdr","tardiness") for v in (300,450,600)],
         *[f"robot_{v}_ratio" for v in ("move","wait","service","idle")],"station_util_mean","station_util_bank0",
         "rebind_pct","bank0_rebind_pct","rebounds","bank0_rebounds","orders","bank0_orders"]


def infer(deltas):
    d=np.asarray(deltas,dtype=float)
    assert len(d)>1 and np.isfinite(d).all()
    n=len(d)
    obs=abs(d.sum())
    threshold=obs-16*np.finfo(float).eps*abs(d).sum()
    reps=2**n
    hits=0
    powers=np.arange(n,dtype=np.uint32)
    # Count in blocks to avoid materializing 2**20 by 20 doubles.
    for lo_mask in range(0,reps,16384):
        masks=np.arange(lo_mask,min(reps,lo_mask+16384),dtype=np.uint32)[:,None]
        signs=2*((masks>>powers)&1).astype(np.int8)-1
        hits+=int(np.count_nonzero(np.abs((signs*d).sum(axis=1))>=threshold))
    perm=hits/reps
    wp=1. if np.all(d==0) else float(wilcoxon(d,alternative="two-sided",zero_method="wilcox",method="auto").pvalue)
    degenerate=bool(np.all(d==d[0]))
    if degenerate:
        indices=np.random.default_rng(FIXED).integers(0,n,size=(10000,n))
        draws=d[indices].mean(axis=1)
        assert np.all(draws==draws[0])
        lo=hi=float(d[0])
    else:
        ci=bootstrap((d,),np.mean,vectorized=True,n_resamples=10000,method="BCa",confidence_level=.95,
                     random_state=np.random.default_rng(FIXED)).confidence_interval
        lo,hi=float(ci.low),float(ci.high)
        assert np.isfinite([lo,hi]).all()
    return dict(n=n,mean_diff=float(d.mean()),median_diff=float(np.median(d)),wins=int((d<0).sum()),
                ties=int((d==0).sum()),losses=int((d>0).sum()),bca_low=lo,bca_high=hi,
                ci_point_mass=degenerate,bca_acceleration_defined=not degenerate,bootstrap_reps=10000,
                wilcoxon_p=wp,permutation_p=perm,sign_flip_reps=reps)


def holm(rows,key,out):
    groups={}
    for row in rows:groups.setdefault(row["family_id"],[]).append(row)
    for group in groups.values():
        prev=0.
        for row in group:row[out]=None
        observed=[r for r in group if r[key] is not None]
        for i,row in enumerate(sorted(observed,key=lambda r:r[key])):
            prev=max(prev,min(1.,(len(group)-i)*row[key]))
            row[out]=prev


def seed_frames(lower_bound=False):
    source = OUT/"per_run.csv"
    raw=pd.read_csv(source if source.exists() else OUT/"per_run.csv.gz")
    if lower_bound:
        for c in pd.read_csv(OUT/"censoring.csv").itertuples():
            unique=(raw.layout==c.layout)&(raw.planner==c.planner)&(raw.regime==c.regime)&(raw.seed==c.seed)&(raw.method==c.method)&(raw.model_seed==c.model_seed)
            assert unique.sum()==1 and raw.loc[unique,"mean_o2d"].isna().all()
            raw.loc[unique,"mean_o2d"]=c.mean_o2d_lower_bound
    raw["rebind_pct"]=100*raw.rebounds/raw.orders
    raw["bank0_rebind_pct"]=100*raw.bank0_rebounds/raw.bank0_orders
    raw["suite"]=raw.suites.str.split("|",regex=False)
    single=raw.explode("suite").copy()
    short=single[single.regime.isin(SHORT)]
    pooled_keys=[k for k in KEY if k!="regime"]
    sizes=short.groupby(pooled_keys,observed=True).regime.nunique()
    six=short.merge(sizes[sizes==6].rename("count").reset_index(),on=pooled_keys)
    pooled=(six.groupby(pooled_keys,observed=True)[BASIC].sum(min_count=6)/6).reset_index()
    pooled["regime"]="R1-R6"
    ext=pd.concat([single[KEY+BASIC],pooled[KEY+BASIC]],ignore_index=True)
    fault=ext[ext.regime==FAULT].set_index(pooled_keys)
    healthy=ext[ext.regime==HEALTH].set_index(pooled_keys)
    assert fault.index.sort_values().equals(healthy.index.sort_values())
    net=(fault[["bank0_o2d","healthy_o2d"]]-healthy[["bank0_o2d","healthy_o2d"]]).rename(
        columns={"bank0_o2d":"l2_bank0_net_delay","healthy_o2d":"l2_healthy_contagion"}).reset_index()
    net["regime"]=FAULT
    return raw,ext.merge(net,on=KEY,how="left",validate="one_to_one")


def describe(a):
    if not np.isfinite(a).all():
        return dict(mean=None,sd=None,minimum=None,maximum=None)
    means=np.asarray(a).mean(axis=0)
    return dict(mean=float(means.mean()),sd=float(np.std(means,ddof=1)) if len(means)>1 else None,
                minimum=float(means.min()),maximum=float(means.max()))


def matrix(frame,method,metric,seeds):
    m=frame.loc[frame.method==method].pivot(index="seed",columns="model_seed",values=metric).loc[seeds]
    assert list(m.columns)==list(WEIGHTS.get(method,(0,)))
    return m.to_numpy()


def test_all(ext):
    groups=json.loads(ADD.read_bytes())["families"]
    tests=[];pairs=[]
    bound_frame=None
    for family,group in groups.items():
        for h in group["hypotheses"]:
            lo,hi=map(int,h["seeds"].split(".."))
            seeds=list(range(lo,hi+1))
            metric={"l1_o2d":"mean_o2d","l2_global_o2d":"mean_o2d"}.get(h["metric"],h["metric"])
            f=ext[(ext.suite==h["suite"])&(ext.layout==h["layout"])&(ext.planner==h["planner"])
                  &(ext.regime==h["scene_or_pool"])]
            a,b=[matrix(f,h[key],metric,seeds) for key in ("candidate","baseline")]
            x,y=a.mean(axis=1),b.mean(axis=1)
            row=dict(family_id=family,**h)
            finite=np.isfinite(x-y)
            row.update(complete_pairs=int(finite.sum()),estimable=bool(finite.all()))
            if finite.all():
                row.update(infer(x-y))
            else:
                d=(x-y)[finite]
                row.update(n=len(seeds),mean_diff=None,median_diff=None,wins=int((d<0).sum()),
                     ties=int((d==0).sum()),losses=int((d>0).sum()),bca_low=None,bca_high=None,
                     ci_point_mass=None,bca_acceleration_defined=None,bootstrap_reps=0,wilcoxon_p=None,
                     permutation_p=None,sign_flip_reps=0)
                if metric=="mean_o2d" and np.isfinite(y).all():
                    if bound_frame is None:_,bound_frame=seed_frames(lower_bound=True)
                    bf=bound_frame[(bound_frame.suite==h["suite"])&(bound_frame.layout==h["layout"])&
                                   (bound_frame.planner==h["planner"])&(bound_frame.regime==h["scene_or_pool"])]
                    lb=matrix(bf,h["candidate"],metric,seeds).mean(axis=1)-y
                    assert np.isfinite(lb).all()
                    row["descriptive_mean_delta_lower_bound"]=float(lb.mean())
                    row["missing_seed_delta_lower_bounds"]={str(s):float(q) for s,q,ok in zip(seeds,lb,finite) if not ok}
            for side,data in (("candidate",a),("baseline",b)):
                for field,v in describe(data).items():row[side+"_"+field]=v
            tests.append(row)
            def observed(value):
                return float(value) if np.isfinite(value) else None
            pairs.extend(dict(id=h["id"],family_id=family,test_seed=s,candidate_value=observed(v),
                              baseline_value=observed(w),delta=observed(v-w)) for s,v,w in zip(seeds,x,y))
    holm(tests,"wilcoxon_p","holm_wilcoxon_p");holm(tests,"permutation_p","holm_perm_p")
    for row in tests:
        row["significant_improvement_both"]=row["estimable"] and row["mean_diff"]<0 and max(row["holm_wilcoxon_p"],row["holm_perm_p"])<.05
    return tests,pairs


def main():
    from collect import csvout
    raw,ext=seed_frames()
    from economics import add_switching_price
    raw=add_switching_price(raw,["layout","planner","regime","seed","model_seed"])
    raw.to_csv(OUT/"per_run.csv",index=False)
    tests,pairs=test_all(ext)
    metrics=BASIC+["l2_bank0_net_delay","l2_healthy_contagion"]
    g=["suite","layout","planner","regime","method"]
    groups=ext.groupby(g+["model_seed"],observed=True)
    trained=groups[metrics].mean().where(groups[metrics].count().eq(groups.size(),axis=0))
    trained["test_seeds"]=groups.seed.nunique()
    trained["complete_o2d_test_seeds"]=groups.mean_o2d.count()
    trains=trained.reset_index()
    trains[trains.model_seed!=0].to_csv(OUT/"per_training_seed_summary.csv",index=False)
    checkpoints=trains.groupby(g,observed=True)
    sums=checkpoints[metrics].mean().where(checkpoints[metrics].count().eq(checkpoints.size(),axis=0)).reset_index()
    for col in metrics:
        seedstats=checkpoints[col].agg(["std","min","max"]).where(checkpoints[col].count().eq(checkpoints.size()),axis=0).reset_index()
        sums=sums.merge(seedstats.rename(columns={s:col+"_"+s for s in ("std","min","max")}),on=g)
    sums=sums.merge(trains.groupby(g,as_index=False).agg(test_seeds=("test_seeds","first"),
                     checkpoints=("model_seed","nunique")),on=g)
    sums=add_switching_price(sums,[v for v in g if v!="method"])
    sums[sums.regime.isin((WAVE,FAULT,HEALTH)) & sums.method.isin((E2RES,"Elastic2-AdaptiveDwell"))][g+["mean_o2d","rebind_pct","rho_sw_star"]].to_csv(OUT/"economic_break_even.csv",index=False)
    sums.to_csv(OUT/"suite_tables.csv",index=False)
    sums[g+[c for c in BASIC if c.startswith(("otdr_","tardiness_"))]].to_csv(OUT/"otdr_sla_summary.csv",index=False)
    sums[g+[c for c in BASIC if c.startswith(("robot_","station_util_"))]].to_csv(OUT/"utilization_summary.csv",index=False)
    mech=[]
    for (layout,planner,regime),p in ext[ext.suite=="T2"].groupby(["layout","planner","regime"],observed=True):
        for metric in ["mean_o2d","p95_o2d"]+(["l2_healthy_contagion","l2_bank0_net_delay"] if regime==FAULT else []):
            table=p.pivot(index="seed",columns="method",values=metric)
            i,pick,bank,both=map(lambda m:table[m].to_numpy(),(IMM,RANKED[1],RANKED[2],RANKED[3]))
            deltas={"pick_at_bank_off":pick-i,"pick_at_bank_on":both-bank,
                    "bank_at_pick_off":bank-i,"bank_at_pick_on":both-pick,
                    "pick_marginal":((pick-i)+(both-bank))/2,"bank_marginal":((bank-i)+(both-pick))/2,
                    "interaction":both-pick-bank+i}
            for effect,d in deltas.items():
                mech.append(dict(layout=layout,planner=planner,regime=regime,metric=metric,effect=effect,
                                 imm=float(i.mean()) if np.isfinite(i).all() else None,pick_only=float(pick.mean()) if np.isfinite(pick).all() else None,bank_only=float(bank.mean()) if np.isfinite(bank).all() else None,
                                 both=float(both.mean()) if np.isfinite(both).all() else None,**(infer(d) if np.isfinite(d).all() else {"n":len(d),"estimable":False})))
    csvout("mechanistic_effects.csv",mech)
    csvout("stats_tables.csv",tests);csvout("paired_differences.csv",pairs)
    windows=pd.read_csv(OUT/"phase_windows_per_run.csv")
    windows.groupby(["layout","planner","method","model_seed","start","end"],as_index=False)[
        ["pending","pre_pick","loaded"]].mean().to_csv(OUT/"phase_windows_per_checkpoint.csv",index=False)
    plan=raw[raw.plan_wall_ns.notna()].copy()
    def timing_suite(label):
        names=label.split("|")
        return next(s for s in ("T6-cadence","T6","T5","T4","T3","T1","T2") if s in names)
    plan["timing_suite"]=plan.suites.map(timing_suite)
    plan["scope"]=np.where(plan.planner=="RHCR-PP","RHCR rolling-horizon planner","outer PIBT plan calls")
    grouped=plan.groupby(["timing_suite","layout","planner","scope","method"],as_index=False).agg(
        runs=("ticks","count"),ticks=("ticks","sum"),wall_ns=("plan_wall_ns","sum"),cpu_ns=("plan_cpu_ns","sum"),
        motion_wall_ns=("motion_wall_ns","sum"),motion_cpu_ns=("motion_cpu_ns","sum"))
    grouped["plan_wall_ms_tick"]=grouped.wall_ns/grouped.ticks/1e6
    grouped["plan_cpu_ms_tick"]=grouped.cpu_ns/grouped.ticks/1e6
    grouped.to_csv(OUT/"planning_times.csv",index=False)
    store(OUT/"stats_summary.json",dict(addendum_sha256=sha256(ADD.read_bytes()).hexdigest(),
          scipy=scipy.__version__,numpy=np.__version__,fixed_seed=FIXED,holm="within full family, independently per test; unavailable hypotheses are nonrejectable and count toward family size",
          censoring="Missing full-cohort O2D propagates through checkpoint, scene, and test-seed averages. No dropping, imputation, complete-case tests, or extended reruns.",
          point_mass_convention="All-constant bootstrap samples have the singleton empirical interval, flagged separately.",
          formal_hypotheses=tests,paired_differences=pairs,mechanistic_effects=mech,
          sections=dict(suite_tables="suite_tables.csv",training_seeds="per_training_seed_summary.csv",
                        planning="planning_times.csv",latency="latency.csv",phase_windows="phase_windows_per_checkpoint.csv")))

if __name__=="__main__":main()
