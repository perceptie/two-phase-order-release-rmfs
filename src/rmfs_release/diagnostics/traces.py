"""Replay archived policy actions and reconstruct counterfactual, occupancy, and tail evidence."""
from dataclasses import asdict
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np
CODE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(CODE/"eval"),str(CODE)]
from registry import Run,MAIN,PLANNERS,LONG,WAVE,FAULT,HEALTH,ZONE,DWELL,E2DW,RES,E2RES
from episode import initialize, CAL,active_banks
from common import resource_obs,alpha,destinations,digest
from evaluate import event_file,identifier
from preflight import OUT as LOCKED
from seal import seal
OUT=LOCKED.parent/"diagnostics"
def key(run):
    return asdict(run)
def effective(nominal,seen):
    # Exact positive std::lround on the float32 product in phase.inc.
    factor=np.minimum(np.float32(1),np.float32(4)/np.maximum(np.float32(4),seen))
    return np.maximum(4,np.floor((np.asarray(nominal,np.float32)*factor).astype(float)+.5)).astype(int)

def actions(rows,run,t,env,action,pk,price):
    z=env.z;b=len(env.banks)
    seen=resource_obs(env.sim)[env.banks,2]
    projected_pick=.4+1.6*action[:z]
    projected_bank=.55+.7*action[z:z+b]
    for j,node in enumerate(env.priced):
        bank=j>=z;i=j-z if bank else j
        rows.append(dict(**key(run),tick=t,resource="bank" if bank else "pickup",resource_index=i,
                         macro_node=int(node),price_gate=env.price_gate,projection="live" if env.price_gate>0 else "neutral",
                         bank_pressure=env.bank_pressure,head_action=float(action[j]),m_pick=float(projected_pick[i]) if not bank else None,
                         m_bank=float(projected_bank[i]) if bank else None,
                         nominal_bank=int(env.nominal[i]) if bank else None,pick_cap=None if bank else int(pk[i]),
                         bank_anchor=float(env.bank_anchor[i]) if bank else None,
                         effective_cap=int(effective(env.nominal[i],seen[i])) if bank else None,
                         effective_anchor=int(effective(env.bank_anchor[i],seen[i])) if bank else None,
                         anchor_envelope_low=int(effective(np.rint(.55*env.bank_anchor[i]),seen[i])) if bank else None,
                         anchor_envelope_high=int(effective(np.rint(1.25*env.bank_anchor[i]),seen[i])) if bank else None,
                         price=float(price[node])))

def sample(run,t,sim,env):
    _,arr,deliv=sim.state("clock")
    res=sim.resources(alpha(run.planner))
    pre=int(res["bank_pre"].sum());loaded=int(res["bank_loaded"].sum())
    busy=int(np.count_nonzero(sim.state("robots")[:,2]>=0))
    pend=int(arr-deliv)-pre-loaded
    assert pend>=0 and res["global_active"]==pre+loaded
    out=dict(**key(run),tick=t,cumulative_arrivals=int(arr),cumulative_deliveries=int(deliv),
             backlog=int(arr-deliv),pending=pend,pre_pick=pre,assigned_unpicked=busy-loaded,
             released_unassigned=pre+loaded-busy,loaded=loaded,loaded_bank0=int(res["bank_loaded"][0]),
             loaded_healthy=loaded-int(res["bank_loaded"][0]))
    if run.regime!=WAVE:
        b0=res["bank_nodes"][0]
        seen=resource_obs(sim)[b0,2]
        nominal=int(env.nominal[0]) if hasattr(env,"nominal") else CAL[MAIN]["resource_anchors"][run.planner][1] if run.method in (DWELL,E2DW) else None
        out.update(dwell_seen_bank0=float(seen),nominal_bank0=nominal,cap_eff_bank0=None if nominal is None else int(effective(nominal,seen)))
    return out

def bins(run,raw,sim):
    mask0=sim.map["cell_node"][raw[:,2]]==active_banks(sim.map)[0]
    for t in range(0,1200,50):
        for label,group in (("bank0",mask0),("healthy5",~mask0)):
            r=raw[group&(raw[:,3]>=t)&(raw[:,3]<t+50)]
            
            lag=r[:,9]-r[:,3]
            yield dict(**key(run),bin_start=t,bin_end=t+50,origin_group=label,orders=len(r),
                       delivered=int((r[:,9]>=0).sum()),sum_o2d=int(lag.sum()) if (r[:,9]>=0).all() else None,mean_o2d=float(lag.mean()) if len(r) and (r[:,9]>=0).all() else None)

def csvout(name,rows):
    p=OUT/name
    with p.with_suffix(".tmp").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    p.with_suffix(".tmp").replace(p)

def replay(run,trace,forensic):
    with np.load(event_file(run),allow_pickle=False) as archive:
        ref=json.loads(str(archive["receipt"]))
        actions_log=archive["actions"]
    orders,end,env,sim=initialize(run)
    stop=ref["ticks"]
    series=[];bins_out=[];control=[];tail=[]
    with sim:
        t=0
        changes=Counter()
        prev=sim.state("robots")[:,0].copy()
        while t<=stop:
            if env and t<stop and t%20==0:
                env.tick=t
                if t:env.features()
                action=actions_log[t//20]
                caps,prices=env.controls(action[:env.z],action[env.z:])
                if trace and run.regime==WAVE and run.method in (RES,E2RES):
                    actions(control,run,t,env,action,caps,prices)
            if trace:
                series.append(sample(run,t,sim,env))
            if forensic and t>=stop-300:
                robots=sim.state("robots")
                cells=robots[:,0]
                if t>stop-300:
                    for i in np.flatnonzero(cells!=prev):changes[int(i)]+=1
                prev=cells.copy()
                if t%20==0:
                    res=sim.resources(alpha(run.planner))
                    tail.append(dict(tick=t,global_active=res["global_active"],pick_wip=res["pick_wip"].tolist(),
                                     bank_loaded=res["bank_loaded"].tolist(),bank_pre=res["bank_pre"].tolist(),
                                     delivered=int(sim.state("clock")[2])))
            if t==stop:break
            block=1 if trace or (forensic and t>=stop-300) else min(20,stop-t)
            if env: sim.target_epoch(caps,prices,block,260,.55,24.,True)
            else: sim.run(block,*sim.controller)
            t+=block
        raw=np.column_stack((orders,sim.state("events"),destinations(sim))).astype("<i4")
        assert digest(raw)==ref["raw_sha256"],run
        if trace and run.regime in (FAULT,HEALTH):bins_out=list(bins(run,raw,sim))
        forensic_summary={}
        if forensic:
            robots=sim.state("robots"); details=[]
            res=sim.resources(alpha(run.planner))
            nodes=sim.map["cell_node"]; banks=res["bank_nodes"]
            observed=resource_obs(sim)[banks,2]
            for row in raw[raw[:,9]<0]:
                robot=int(row[10])
                phase="waiting_release" if row[6]<0 else "waiting_assignment" if row[7]<0 else "travel_or_pick_service" if row[8]<0 else "travel_or_drop_service"
                zone=int(row[5]); bank=int(nodes[row[2]]); bank_idx=int(np.searchsorted(banks,bank))
                context=dict(zone=zone,primary_bank=bank,committed_bank=int(nodes[row[11]]) if row[6]>=0 else None,
                             zone_pick_wip=int(res["pick_wip"][zone]),primary_bank_loaded=int(res["bank_loaded"][bank_idx]),
                             primary_bank_pre=int(res["bank_pre"][bank_idx]),service_dwell_seen=float(observed[bank_idx]))
                if env is not None and hasattr(env,"nominal"):
                    context.update(last_issued_pick_cap=int(caps[zone]),
                                   primary_bank_effective_cap=int(effective(env.nominal[bank_idx],observed[bank_idx])))
                if run.method in ("CONWIP","JSQ-Bind"):
                    context["global_cap"]=CAL[run.layout]["balanced"][run.planner]["global_cap"]
                    context["global_active"]=int(res["global_active"])
                details.append(dict(**context,order=int(row[0]),arrival=int(row[3]),phase=phase,assigned_robot=robot,
                                position=int(robots[robot,0]) if robot>=0 else None,
                                goal=int(robots[robot,3]) if robot>=0 else None,
                                robot_move_ticks_last300=changes[robot] if robot>=0 else None,
                                lower_bound_o2d=int(t-row[3])))
            assert len(details)==ref["unfinished"]
            phases=Counter(i["phase"] for i in details)
            assigned={i["assigned_robot"]:i["robot_move_ticks_last300"] for i in details if i["assigned_robot"]>=0}
            forensic_summary=dict(tail_ticks=300,tail_deliveries=tail[-1]["delivered"]-tail[0]["delivered"],
                                  unfinished=len(details),waiting_release=phases["waiting_release"],
                                  waiting_assignment=phases["waiting_assignment"],
                                  assigned_unpicked=phases["travel_or_pick_service"],loaded=phases["travel_or_drop_service"],
                                  assigned_robots_immobile_last300=sum(v==0 for v in assigned.values()),
                                  assigned_robots_moved_last300=sum(v>0 for v in assigned.values()))
            path=OUT/"censoring"/(identifier(run)+".json")
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(dict(run=asdict(run),cutoff=t,raw_sha256=digest(raw),tail=tail,
                                           summary=forensic_summary,outstanding=details),indent=1)+"\n")
    return series,bins_out,control,dict(**asdict(run),raw_sha256=ref["raw_sha256"],ticks=stop,
                                        censored=ref["unfinished"],traced=trace),forensic_summary

def main():
    OUT.mkdir(exist_ok=True)
    trace={Run(MAIN,p,r,80000,m,731 if m in (RES,E2RES) else 0)
           for p in PLANNERS for r in LONG for m in (ZONE,DWELL,E2DW,RES,E2RES)}
    cens=set()
    for file in (LOCKED/"censoring.csv",LOCKED.parent/"sensitivity/censored_orders.csv"):
        with file.open() as f:
            for row in csv.DictReader(f):
                kwargs={}
                for k,field in Run.__dataclass_fields__.items():
                    if k in row:kwargs[k]=field.type(row[k])
                cens.add(Run(**kwargs))
    results=[];ls=[];ts=[];ba=[];ac=[];forensics=[]
    for run in sorted(trace|cens):
        series,bins_,controls,record,details=replay(run,run in trace,run in cens)
        (ls if run.regime==WAVE else ts).extend(series)
        ba.extend(bins_);ac.extend(controls);results.append(record)
        if details:forensics.append(dict(**asdict(run),**details,detail_file="censoring/"+identifier(run)+".json"))
    for name,entries in (("l2_tick_timeseries",ts),("l2_arrival_bins",ba),("l1_phase_occupancy",ls),
                         ("l1_live_caps_vs_anchor",ac),("replay_receipts",results)):
        csvout(name+".csv",entries)
    if forensics:csvout("forensic_index.csv",forensics)
    (OUT/"DIAGNOSTICS_V3_REPORT.md").write_text(
        f"# TR-E diagnostic replays\n\n{len(trace)} locked 6Z trajectories on seed 80000 cover both planners and all three lifelong regimes. "
        f"All {len(results)} reconstructed raw order archives matched their official SHA-256. " +
        (f"Each of the {len(cens)} censored trajectories has an outstanding-order census and a final 300-tick motion and workload reconstruction.\n" if cens else "All official trajectories cleared before cutoff.\n"))
    if forensics:
        with (OUT/"DIAGNOSTICS_V3_REPORT.md").open("a") as out:
            out.write(f'\n{sum(r["tail_deliveries"]==0 for r in forensics)} censored runs recorded no delivery in the last 300 ticks. The final outstanding orders included {sum(r["waiting_release"] for r in forensics)} awaiting release, {sum(r["waiting_assignment"] for r in forensics)} awaiting assignment, {sum(r["assigned_unpicked"] for r in forensics)} assigned before pickup and {sum(r["loaded"] for r in forensics)} loaded. Full scope, robot movement and available release-cap observations are indexed in [forensic_index.csv](forensic_index.csv).\n')
    seal(OUT,"manifest_diagnostics.json")
if __name__=="__main__":main()


