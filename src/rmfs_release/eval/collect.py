"""Independently recompute per-order checksums and measurements from all episode archives."""
from collections import defaultdict,Counter
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
from registry import design, Run, RH, MAIN, KIVA, SHORT, FAULT, HEALTH, IMM, WAVE
from preflight import OUT, store
from episode import wh, active_banks
from common import digest
from audit import audit_modes,check_destinations
from evaluate import event_file,identifier


def csvout(name,rows):
    if not rows:
        if name=="censoring.csv":
            (OUT/name).write_text("layout,planner,regime,seed,method,model_seed,unfinished,cutoff,mean_o2d_lower_bound\n")
        return
    keys=dict.fromkeys(k for r in rows for k in r)
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(rows)


def main():
    jobs=design()
    assert len(list((OUT/"episodes").rglob("*.npz")))==len(jobs)
    rows=[]; receipts=[]; passes=Counter(); expected=Counter()
    parity=[];streams={};events={}; baselines={}
    windows=[]; unfinished=[]; native_fail=[]
    for run,labels in jobs.items():
        path=event_file(run)
        with np.load(path,allow_pickle=False) as archive:
            raw=archive["raw"]
            row=json.loads(str(archive["receipt"]))
            nodes=wh.map_info(run.layout)["cell_node"]
            assert np.array_equal(archive["primary_bank"],nodes[raw[:,2]])
            assert np.array_equal(archive["committed_bank"],np.where(raw[:,6]>=0,nodes[raw[:,11]],-1))
        assert all(row[k]==v for k,v in asdict(run).items()) and sorted(labels)==sorted(row.pop("suites"))
        assert raw.dtype==np.dtype("<i4") and raw.shape==(row["orders"],12)
        assert np.array_equal(raw[:,0],np.arange(len(raw)))
        assert digest(raw)==row["raw_sha256"] and digest(raw[:,:6])==row["stream_sha256"]
        assert digest(raw[:,6:11])==row["event_sha256"] and digest(raw[:,11])==row["destination_sha256"]
        key=run.layout,run.planner,run.regime,run.seed
        assert streams.setdefault(key,row["stream_sha256"])==row["stream_sha256"]
        if run.regime==SHORT[0]:
            events[run]=row["event_sha256"]
            if run.method==IMM:baselines[key]=row["event_sha256"]
        delivered=raw[:,9]>=0
        assert int((~delivered).sum())==row["unfinished"] and int(delivered.sum())==row["delivered"]
        end=row["demand_end"]
        times=np.column_stack([raw[:,3],raw[:,6:10]])
        assert np.all(np.diff(times[delivered],axis=1)>=0)
        if row["unfinished"]:
            censored=~delivered
            earliest=np.where(delivered,raw[:,9],row["ticks"])-raw[:,3]
            unfinished.append(dict(**asdict(run),unfinished=row["unfinished"],cutoff=row["ticks"],
                              orders=len(raw),delivered=int(delivered.sum()),latest_delivery=int(raw[:,9].max()),
                              pending=int(((raw[:,6]<0)&censored).sum()),released_unassigned=int(((raw[:,6]>=0)&(raw[:,7]<0)&censored).sum()),
                              assigned_unpicked=int(((raw[:,7]>=0)&(raw[:,8]<0)&censored).sum()),
                              loaded=int(((raw[:,8]>=0)&censored).sum()),mean_o2d_lower_bound=float(earliest.mean())))
        if row["engine_assertion_failures"]:native_fail.append(asdict(run))
        m=wh.map_info(run.layout);bad=m["cell_node"][raw[:,2]]==active_banks(m)[0]
        rebounds=raw[:,2]!=raw[:,11]
        assert int(rebounds.sum())==row["rebounds"] and int((rebounds&bad).sum())==row["bank0_rebounds"]
        assert int(bad.sum())==row["bank0_orders"]
        if run.method.startswith("Elastic") or run.method=="JSQ-Bind":check_destinations(raw[:,:6],raw[:,11],m,run.method.startswith("ElasticAll"),run.method.startswith("Elastic3"))
        else: assert not rebounds.any()
        lag=raw[:,9]-raw[:,3]
        def equal(name,target):
            assert np.isclose(row[name],target,rtol=1e-12,atol=1e-12),(run,name,row[name],target)
        if delivered.all():
            equal("mean_o2d",sum(map(int,lag))/len(lag))
            equal("p95_o2d",np.quantile(lag,.95))
            equal("p99_o2d",np.quantile(lag,.99))
            for limit in (300,450,600):
                equal(f"otdr_{limit}",np.mean(lag<=limit))
                equal(f"tardiness_{limit}",np.maximum(0,lag-limit).mean())
            equal("max_o2d",lag.max())
            equal("bank0_o2d",lag[bad].mean());equal("healthy_o2d",lag[~bad].mean())
            equal("drain_tick",raw[:,9].max())
        equal("throughput",np.count_nonzero((raw[:,9]>=200)&(raw[:,9]<end))/(end-200))
        ticks=np.zeros(row["ticks"]+1,dtype=int)
        np.add.at(ticks,raw[:,3],1);np.add.at(ticks,raw[delivered,9],-1)
        equal("peak_backlog",ticks.cumsum().max())
        for lo,hi,pending,prepick,loaded in row.pop("windows"):
            def occupation(start,stop):
                a=np.maximum(lo,np.where(start<0,hi,start)); b=np.minimum(hi,np.where(stop<0,hi,stop))
                return np.maximum(0,b-a).sum()/(hi-lo)
            actual=[occupation(times[:,a],times[:,b]) for a,b in [(0,1),(1,3),(3,4)]]
            assert np.allclose(actual,[pending,prepick,loaded],atol=1e-12,rtol=1e-12)
            if run.regime==WAVE:
                windows.append(dict(**asdict(run),start=lo,end=hi,pending=pending,pre_pick=prepick,loaded=loaded))
        physics,binding=audit_modes(run)
        audit=row.pop("audit")
        if physics or binding:
            assert audit["physics_ticks"]==row["ticks"]*physics
            assert audit["robot_ticks"]==row["ticks"]*row["fleet"]*physics
            assert audit["binding_ticks"]==row["ticks"]*binding
            if binding:assert audit["release_observations"]==int((raw[:,6]>=0).sum())
            if binding:assert audit["observed_rebinds"]==row["rebounds"]
            if run.regime==SHORT[5] and physics:assert audit["heavy_odd_robot_ticks"]>0
            receipts.append(dict(**asdict(run),**audit))
            passes.update(audit)
            if physics:
                expected[(run.layout,run.planner)]+=1
        else:assert not audit
        rows.append(dict(suites="|".join(labels),**row))
    for (layout,planner,scene,seed),sha in streams.items():
        if scene==FAULT:
            assert streams[(layout,planner,HEALTH,seed)]==sha
    for run,sha in events.items():
        ref=baselines[run.layout,run.planner,run.regime,run.seed]
        parity.append(dict(**asdict(run),event_sha256=sha,imm_sha256=ref,exact=sha==ref))
    assert expected==Counter((r.layout,r.planner) for r in jobs if audit_modes(r)[0])
    assert sum(r["binding_ticks"]>0 for r in receipts)==sum(audit_modes(r)[1] for r in jobs)
    indexed={tuple(row[k] for k in ("layout","planner","regime","method","seed","model_seed")):row for row in rows}
    for row in rows:
        for col in ("l2_bank0_net_delay","l2_healthy_contagion"):
            row[col]=None
        if row["regime"]==FAULT:
            ref=indexed[row["layout"],row["planner"],HEALTH,row["method"],row["seed"],row["model_seed"]]
            for col,b in [("l2_bank0_net_delay","bank0_o2d"),("l2_healthy_contagion","healthy_o2d")]:
                if row[b] is not None and ref[b] is not None: row[col]=row[b]-ref[b]
    csvout("per_run.csv",rows); csvout("audit_receipts.csv",receipts);csvout("censoring.csv",unfinished)
    csvout("r1_event_parity.csv",parity);csvout("phase_windows_per_run.csv",windows)
    store(OUT/"audit_summary.json",dict(unique_completed=len(rows),registry_entries=len(jobs),
          unique_stream_keys=len(streams),fault_healthy_pairs=sum(k[2]==FAULT for k in streams),
          stream_parity_passed=True,phase_windows_recomputed=len(windows),
          verified_per_order_archives=len(rows),unfinished_runs=unfinished,native_assertion_failures=native_fail,
          physics_episodes=sum(expected.values()),physics_by_layout_planner={"|".join(k):v for k,v in expected.items()},
          binding_episodes=sum(r["binding_ticks"]>0 for r in receipts),audited_totals=dict(passes),
          r1_event_comparisons=len(parity),r1_event_mismatches=sum(not r["exact"] for r in parity),
          forbidden_stream_keys_in_receipts=0,full_drain=not unfinished,independent_physics_passed=True))

if __name__=="__main__":main()
