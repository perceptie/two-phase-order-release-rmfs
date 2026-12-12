"""Validate run counts and model selection before sealing Stage 2."""
import csv
from itertools import product
import json
import numpy as np
import torch
from common import INIT_SEEDS,PLANNERS,OUT,SHARED,wh
from seal import sha,seal

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def main():
    cal=rows(SHARED/"calibration_raw.csv")
    assert len(cal)==360 and len({(r["layout"],r["planner"],r["cap"],r["seed"]) for r in cal})==360
    checks=json.loads((OUT/"gate_preflight.json").read_text())
    assert checks["passed"] and len(checks["rows"])==40 and all(r["exact"] for r in checks["rows"])
    causal=json.loads((OUT/"causal_check.json").read_text())
    assert causal["passed"] and len(causal["rows"])==2
    replays=rows(OUT/"replay_check.csv")
    assert len(replays)==12 and all(r["exact"]=="True" and int(r["vertex_collisions"])+int(r["edge_swaps"])==0 for r in replays)
    all_rows=[]
    def verify(row,base,planner,seed,phase):
        path=base/row["raw_archive"]
        with np.load(path,allow_pickle=False) as a:
            raw=a["raw"]
            import hashlib
            assert hashlib.sha256(raw.tobytes()).hexdigest()==row["raw_sha256"]
            assert np.array_equal(raw[:,0],np.arange(len(raw))) and (raw[:,9]>=0).all()
            assert np.isclose((raw[:,9]-raw[:,3]).mean(),float(row["mean_o2d"]))
        data=dict(row)
        data.update(model_seed=seed,planner=planner,phase=phase,archive=str(path.relative_to(OUT)),
                    l2_bank0_net_delay=None,l2_healthy_contagion=None,rho_sw_star=None)
        if phase=="balanced_calibration":
            data["delivered_steady"]=data["delivered"]
            data["delivered"]=data["full_delivered"]
        all_rows.append(data)
    for row in cal:verify(row,OUT,row["planner"],0,"balanced_calibration")
    post_r1=[]
    summary=[]
    for planner,seed in product(PLANNERS,INIT_SEEDS):
        d=OUT/"models"/planner/f"s{seed}"
        tune,train,curve=[rows(d/file) for file in ("selection.csv","episodes.csv","curve.csv")]
        assert len(train)==4320 and len(curve)==121 and len(tune)==312
        assert not any(int(r["unfinished"]) for r in train+tune)
        assert all(0<=int(r["seed"])<10000 for r in train)
        assert all({(r["regime"],int(r["seed"])) for r in tune if int(r["update"])==u}==
                   set(product(wh.REGIMES,range(10000,10004))) for u in range(0,121,10))
        for phase,records in (("training",train),("validation",tune)):
            for r in records:
                r.update(layout="W-RMFS-6Z",method="FlowGate-ResMP")
                verify(r,d/"order_archives",planner,seed,phase)
        scores=[(float(r["validation_mean_o2d"]),int(r["update"])) for r in curve if r["validation_mean_o2d"]]
        best=torch.load(d/"best.pt",map_location="cpu",weights_only=True)
        assert (best["score"],best["update"])==min(scores)
        assert torch.load(d/"last.pt",map_location="cpu",weights_only=True)["update"]==120
        for r in tune:
            if int(r["update"])!=best["update"] or r["regime"]!=wh.REGIMES[0]:continue
            import hashlib
            with np.load(d/"order_archives"/r["raw_archive"]) as archive:
                event_sha=hashlib.sha256(np.ascontiguousarray(archive["raw"][:,6:11]).tobytes()).hexdigest()
            ref=next(v for v in checks["rows"] if v["planner"]==planner and v["init_seed"]==seed and v["seed"]==int(r["seed"]))
            assert r["stream_sha256"]==ref["stream_sha256"]
            post_r1.append(dict(planner=planner,model_seed=seed,stream_seed=int(r["seed"]),
                                selected_update=best["update"],event_sha256=event_sha,imm_sha256=ref["reference_sha256"],
                                exact=event_sha==ref["reference_sha256"]))
        summary.append(dict(planner=planner,seed=seed,best_update=best["update"],score=best["score"],
                            training_episodes=len(train),validation_episodes=len(tune),sha256=sha(d/"best.pt")))
    assert len(post_r1)==40
    with (OUT/"r1_selected_event_parity.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=post_r1[0]);writer.writeheader();writer.writerows(post_r1)
    import pandas as pd
    df=pd.DataFrame(all_rows)
    df.loc[df.phase=="balanced_calibration","method"]="CONWIP"
    df.loc[df.phase=="balanced_calibration","regime"]="balanced"
    df.to_csv(OUT/"per_run.csv",index=False)
    keys=["phase","layout","planner","method","regime","model_seed","cap"]
    metrics=["mean_o2d","p95_o2d","p99_o2d","max_o2d","throughput","peak_backlog","bank0_o2d","healthy_o2d",
             "rebind_pct","bank0_rebind_pct","l2_bank0_net_delay","l2_healthy_contagion","rho_sw_star",
             "station_util_mean","station_util_bank0",*[f"robot_{c}_ratio" for c in ("idle","move","wait","service")],
             *[f"{c}_{v}" for c in ("otdr","tardiness") for v in (300,450,600)]]
    df[metrics]=df[metrics].apply(pd.to_numeric)
    cohort=df.groupby(keys,dropna=False,observed=True)
    cohort[metrics].mean().join(cohort.size().rename("episodes")).to_csv(OUT/"suite_tables.csv")
    info=dict(models=summary,calibration_runs=len(cal),training_episodes=sum(r["training_episodes"] for r in summary),
              validation_episodes=sum(r["validation_episodes"] for r in summary),r1_preflight_pairs=40,
              r1_selected_exact=sum(r["exact"] for r in post_r1),r1_selected_pairs=40,causal_pairs=2,replay_pairs=len(replays),audited_v3_robot_ticks=160*sum(int(r["ticks"]) for r in replays))
    info["audited_reference_plus_v3_robot_ticks"]=2*info["audited_v3_robot_ticks"]
    (OUT/"training_summary.json").write_text(json.dumps(info,indent=2)+"\n")
    lines=["# Calibration and policy training summary","",
           f'{len(cal)} balanced calibration runs covered five layouts. Ten learners completed 120 updates each. The six sibling rollouts in each training group shared an order stream.',
           "",f'{info["training_episodes"]:,} training episodes and {info["validation_episodes"]:,} validation episodes drained. Forty initial R1 comparisons and {info["r1_selected_exact"]}/40 selected-model R1 comparisons matched the immediate-release reference. Both causal checks passed. Twelve paired replays matched event and robot digests, with {info["audited_v3_robot_ticks"]:,} v3 robot-ticks and zero vertex collisions or swaps.',"",
           "| Planner | Initial seed | Selected update | Validation O2D (ticks) |","|---|---:|---:|---:|"]
    lines.extend(f'| {r["planner"]} | {r["seed"]} | {r["best_update"]} | {r["score"]:.3f} |' for r in summary)
    (OUT/"TRAINING_REPORT.md").write_text("\n".join(lines)+"\n")
    seal(OUT,"manifest_stage2.json")
if __name__=="__main__":main()

