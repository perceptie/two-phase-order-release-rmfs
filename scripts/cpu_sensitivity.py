"""Post hoc CPU check of all fitted policies on the T3 matched slowdown streams.

Build the optional replay library first. No CUDA, cached actions or retraining.
Each service branch evaluates its own feedback throughout the run.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import platform

import numpy as np
import pandas as pd
import torch
from replay_scene import ROOT, MAIN, Run, initialize, destinations
from registry import FAULT, HEALTH, PLANNERS, WEIGHTS, V4, RES, E2RES
from episode import active_banks, load_model
from metrics import measures


OUT = ROOT/"outputs/cpu"
KEY = ["planner","method","seed","model_seed"]
POLICIES = (RES,E2RES,V4)
MEASURES = ["mean_o2d","bank0_o2d","healthy_o2d","rebind_pct","tardiness_600"]


def digest(data):
    return sha256(data.tobytes(order="C")).hexdigest()


@lru_cache(maxsize=1)
def get_model(planner, family, seed):
    model,graph,_=load_model(MAIN,planner,family,seed,"cpu")
    return model,graph


def early_events(raw):
    """Rows fixed by arrival stream. An event at tick 200 is outside the prefix."""
    t=raw[:,6:10]
    prefix=np.where((t>=0)&(t<200),t,-1)
    assigned=np.where(prefix[:,1]>=0,raw[:,10],-1)
    bound=np.where(prefix[:,0]>=0,raw[:,11],-1)
    return np.column_stack([prefix,assigned,bound]).astype("<i4")


@torch.inference_mode()
def evaluate(run):
    model,graph=get_model(run.planner,V4 if run.method==V4 else RES,run.model_seed)
    orders,end,env,sim=initialize(run)
    first=[]
    with sim:
        for t in range(0,12000,20):
            x,e=(torch.from_numpy(np.asarray(a[None],dtype=np.float32)) for a in env.obs)
            mean=model(x,e,graph)[0][0].numpy()
            action=1/(1+np.exp(-np.clip(mean,-30,30)))
            assert np.isfinite(action).all()
            if t<200:
                first.append(action.copy())
            caps,prices=env.controls(action[:env.z],action[env.z:])
            sim.target_epoch(caps,prices,20,260,.55,24.,True)
            tick=t+20
            if tick>=end and sim.state("clock")[2]==len(orders):
                break
            env.tick=tick
            env.features()
        raw=np.column_stack([orders,sim.state("events"),destinations(sim)]).astype("<i4")
        service=measures(raw,active_banks(sim.map)[0],sim.map["cell_node"],end,tick)
        done=service["unfinished"]==0
        if not done:
            raise RuntimeError(f"CPU check censored at {tick}: {run}")
        return {**{k:getattr(run,k) for k in KEY},"regime":run.regime,
                "stream_sha256":digest(raw[:,:6]),"raw_sha256":digest(raw),
                "early_sha256":digest(early_events(raw)),
                "controls_sha256":digest(np.asarray(first,dtype="<f4")),
                "orders":len(orders),"drain_tick":service["drain_tick"],
                **{k:service[k] for k in MEASURES}}


def archive():
    d=pd.read_csv(ROOT/"data/locked/per_run.csv.gz")
    mask=(d.suites.str.contains("T3") & d.regime.isin([FAULT,HEALTH]) & d.method.isin(POLICIES))
    d=d.loc[mask].copy()
    assert len(d)==1040 and not d.duplicated(KEY+["regime"]).any()
    return d


def compute(test=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    print(platform.system(),platform.machine(),platform.python_version(),"numpy",np.__version__,
          "pandas",pd.__version__,"torch",torch.__version__,flush=True)
    data=archive().set_index(KEY+["regime"])
    rows=[]
    for planner in PLANNERS:
        for method in POLICIES:
            for ms in (WEIGHTS[method][:1] if test else WEIGHTS[method]):
                for seed in (range(80000,80001) if test else range(80000,80020)):
                    for regime in (HEALTH,FAULT):
                        row=evaluate(Run(MAIN,planner,regime,seed,method,ms))
                        key=tuple(row[k] for k in KEY+["regime"])
                        assert data.loc[key,"stream_sha256"]==row["stream_sha256"]
                        rows.append(row)
                print(planner,method,ms,len(rows),"completed",flush=True)
    check=pd.DataFrame(rows)
    if not test:
        assert len(check)==len(data)
        check.to_csv(OUT/"per_run.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return check


def summarize(d, test=False):
    ledger=archive()
    ordered=KEY+["regime"]
    assert not d.duplicated(ordered).any()
    check=d.merge(ledger,on=ordered,validate="1:1",suffixes=("_cpu","_orig"))
    assert len(check)==len(d) and (test or len(d)==len(ledger))
    for column in ("stream_sha256","orders"):
        assert (check[column+"_cpu"]==check[column+"_orig"]).all()
    assert check.drain_tick_cpu.le(12000).all()
    grouped=d.groupby(KEY)
    assert grouped.regime.nunique().eq(2).all() and grouped.stream_sha256.nunique().eq(1).all()
    for field in ("early_sha256","controls_sha256"):
        diff=grouped[field].nunique().gt(1)
        print(field,int(diff.sum()),"differences among",len(diff),"pairs")
        if diff.any():
            print(diff[diff].to_string())
    metrics=[k+s for k in MEASURES for s in ("_orig","_cpu")]
    by_branch=check.set_index(ordered)[metrics]
    delta=by_branch.xs(FAULT,level="regime")-by_branch.xs(HEALTH,level="regime")
    by_seed=delta.groupby(["planner","method","seed"]).mean()
    result=by_seed.groupby(["planner","method"]).mean()
    print(result.round(5).to_string())
    if not test:
        result.to_csv(OUT/"increments.csv")
        by_seed.to_csv(OUT/"increments_by_seed.csv")
        check.groupby(["planner","method","regime"])[metrics].mean().to_csv(OUT/"levels.csv")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true",help="one model and stream per setting")
    mode.add_argument("--saved", action="store_true",help="summarize supplied CPU runs")
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(ROOT/"data/diagnostics/cpu_t3.csv.gz") if args.saved else compute(args.smoke)
    summarize(d,args.smoke)
