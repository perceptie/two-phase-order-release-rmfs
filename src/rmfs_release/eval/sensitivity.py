"""Aggregate complete registered sensitivity replications, retaining missing cohort metrics."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from registry import design,FAULT,HEALTH,DWELL,E2DW,RES,E2RES
from preflight import OUT as LOCKED
from evaluate import event_file,measures
from episode import wh,active_banks
from common import digest
from statistics_locked import BASIC
from seal import seal

OUT=LOCKED.parent/"sensitivity"
PARAM=["fleet_n","fault_dwell","fault_start","fault_end","p_hot","wave","cap_mult"]
DIM=["suite","layout","planner","regime","method",*PARAM]
PAIRED=["layout","planner","method","model_seed","seed",*PARAM]
FILES={"S1":"s1_fleet_mfd","S2":"s2_disruption_surface","S3":"s3_flexibility_concentration",
       "S4a":"s4a_wave_vs_waveless","S4b":"s4b_12z_scaling"}
def collect():
    rows=[]; cens=[]; streams={}; audits=[]
    from audit import audit_modes
    for run,labels in design(True).items():
        with np.load(event_file(run),allow_pickle=False) as archive:
            raw=archive["raw"]; row=json.loads(str(archive["receipt"]))
            assert digest(raw)==row["raw_sha256"] and digest(raw[:,:6])==row["stream_sha256"]
            assert all(row[k]==v for k,v in asdict(run).items()) and row["suites"]==list(labels)
            m=wh.map_info(run.layout)
            assert np.array_equal(archive["primary_bank"],m["cell_node"][raw[:,2]])
            assert np.array_equal(archive["committed_bank"],np.where(raw[:,6]>=0,m["cell_node"][raw[:,11]],-1))
        regime=HEALTH if run.regime==FAULT else run.regime
        streamkey=(run.layout,run.planner,regime,run.seed,run.p_hot)
        assert streams.setdefault(streamkey,row["stream_sha256"])==row["stream_sha256"]
        check=measures(raw,active_banks(m)[0],m["cell_node"],row["demand_end"],row["ticks"])
        assert all(row[k]==v for k,v in check.items())
        if row["unfinished"]:
            undone=raw[:,9]<0
            for i in np.flatnonzero(undone):
                r=raw[i]
                cens.append(dict(**asdict(run),order_id=int(i),arrival=int(r[3]),release=int(r[6]),assign=int(r[7]),
                                 picked=int(r[8]),robot=int(r[10]),primary_station=int(r[2]),committed_station=int(r[11]),
                                 cutoff=row["ticks"],o2d_lower_bound=int(row["ticks"]-r[3])))
        phys,bind=audit_modes(run)
        audit=row["audit"]
        if phys or bind:
            assert audit["physics_ticks"]==row["ticks"]*phys and audit["binding_ticks"]==row["ticks"]*bind
            assert audit["robot_ticks"]==row["ticks"]*row["fleet"]*phys
            if bind:assert audit["release_observations"]==row["orders"]-int((raw[:,6]<0).sum())
            audits.append(dict(**asdict(run),**audit))
        for key in ("audit","windows","suites"):row.pop(key)
        rows.append(dict(suite=labels[0],**row))
    pd.DataFrame(audits).to_csv(OUT/"audit_receipts.csv",index=False)
    df=pd.DataFrame(rows)
    for src,dst in (("bank0_o2d","l2_bank0_net_delay"),("healthy_o2d","l2_healthy_contagion")):
        h=df.loc[df.regime==HEALTH,PAIRED+[src]].rename(columns={src:"healthy_ref"})
        merged=df.merge(h,on=PAIRED,how="left",validate="many_to_one")
        df[dst]=np.where(df.regime==FAULT,df[src]-merged.healthy_ref,np.nan)
    from economics import add_switching_price
    df=add_switching_price(df,[v for v in DIM if v!="method"]+["seed","model_seed"])
    df.to_csv(OUT/"per_run.csv",index=False)
    pd.DataFrame(cens,columns=list(asdict(next(iter(design(True)))))+["order_id","arrival","release","assign","picked","robot",
        "primary_station","committed_station","cutoff","o2d_lower_bound"]).to_csv(OUT/"censored_orders.csv",index=False)
    return df

def frontier(tbl):
    dims=[v for v in DIM if v!="method"]
    from itertools import combinations
    from registry import E3,EALL
    items=[]
    for key,cells in tbl.groupby(dims,dropna=False,observed=True):
        values=cells.set_index("method")
        for family,methods,fixed,alt in [
            ("AdaptiveDwell",(DWELL,E2DW,E3,EALL),DWELL,E2DW),("ResMP",(RES,E2RES),RES,E2RES),
            ("all_methods",(DWELL,E2DW,E3,EALL,RES,E2RES),None,None)]:
            lines={m:(float(values.at[m,"mean_o2d"]),float(values.at[m,"rebind_pct"])/100) for m in methods}
            points=set(map(float,range(0,401,10)))
            exact=set()
            for a,b in combinations(methods,2):
                ia,sa=lines[a];ib,sb=lines[b]
                if sa!=sb:
                    crossing=(ia-ib)/(sb-sa)
                    if 0<=crossing<=400:
                        points.add(crossing);exact.add(crossing)
            threshold=None
            if fixed and lines[alt][1]>0:
                threshold=(lines[fixed][0]-lines[alt][0])/lines[alt][1]
            complete=all(np.isfinite(x) for line in lines.values() for x in line)
            for rho in sorted(points):
                cost={m:delay+rho*rate for m,(delay,rate) in lines.items()}
                low=min(cost.values()) if complete else np.nan
                for m,(delay,rate) in lines.items():
                    items.append(dict(**dict(zip(dims,key)),family=family,method=m,
                                  k={DWELL:"1",RES:"1",E2DW:"2",E2RES:"2",E3:"3",EALL:"all"}[m],
                                  rho=rho,mean_o2d=delay,rebind_rate=rate,composite_cost=cost[m],
                                  minimum_cost=low,on_frontier=bool(np.isclose(cost[m],low,rtol=1e-12,atol=1e-12)) if complete else None,
                                  exact_pairwise_crossing=rho in exact,rho_sw_star=threshold))
    return pd.DataFrame(items)

def main():
    raw=collect()
    metrics=BASIC+["l2_bank0_net_delay","l2_healthy_contagion"]
    def summary(frame,keys):
        gb=frame.groupby(keys,as_index=True,observed=True)
        return gb[metrics].mean().where(gb[metrics].count().eq(gb.size(),axis=0)).reset_index()
    seeds=summary(raw,DIM+["seed"])
    tables=summary(seeds,DIM)
    sample=raw.groupby(DIM,as_index=False).agg(episodes=("ticks","size"),seeds=("seed","nunique"),
                       checkpoints=("model_seed","nunique"),censored=("unfinished",lambda a:int((a>0).sum())))
    tables=tables.merge(sample,on=DIM,validate="one_to_one")
    assert (tables.seeds==10).all()
    from economics import add_switching_price
    tables=add_switching_price(tables,[v for v in DIM if v!="method"])
    tables.to_csv(OUT/"suite_tables.csv",index=False)
    for suite,name in FILES.items():
        tables[tables.suite==suite].to_csv(OUT/(name+".csv"),index=False)
    s3=frontier(tables[tables.suite=="S3"])
    s3.to_csv(OUT/"s3_economic_frontier.csv",index=False)
    info=dict(episodes=len(raw),counts=raw.suite.value_counts().to_dict(),censored=int((raw.unfinished>0).sum()),
              uncompleted_orders=int(raw.unfinished.sum()),native_verified_robot_ticks=int((raw.ticks*raw.fleet).sum()),
              independently_audited_robot_ticks=int(pd.read_csv(OUT/"audit_receipts.csv").robot_ticks.sum()))
    (OUT/"sensitivity_summary.json").write_text(json.dumps(info,indent=2)+"\n")
    lines=["# TR-E sensitivity results","",f'{len(raw):,} registered episodes across S1–S4 produced {len(tables):,} managerial cells. Each cell represents ten independent streams. {info["censored"]} episodes were censored.',"",
           "| Suite | Episodes | Managerial cells | Minimum–maximum cell mean O2D, ticks |","|---|---:|---:|---:|"]
    for key,value in info["counts"].items():
        t=tables[tables.suite==key]
        lines.append(f"| {key} | {value} | {len(t)} | {t.mean_o2d.min():.2f}–{t.mean_o2d.max():.2f} |")
    from registry import WAVE,PLANNERS,BATCH,SHORT
    headlines=[]
    def record(suite,planner,scenario,metric,low,high):
        headlines.append(dict(suite=suite,planner=planner,scenario=scenario,metric=metric,
                              first=float(low) if np.isfinite(low) else None,
                              second=float(high) if np.isfinite(high) else None,
                              difference=float(high-low) if np.isfinite(high-low) else None))
    for planner in PLANNERS:
        t=tables[tables.planner==planner]
        for suite,reg,method,field,v0,v1,metric,desc,cond in [
            ("S1",WAVE,DWELL,"fleet_n",80,240,"throughput","AdaptiveDwell L1 N 80 to 240",t.suite=="S1"),
            ("S2",FAULT,DWELL,"fault_dwell",8,24,"l2_bank0_net_delay","AdaptiveDwell 500-tick fault dwell 8 to 24",t.fault_end==700),
            ("S4a",WAVE,BATCH,"wave",60,300,"mean_o2d","L1 wave interval 60 to 300",t.suite=="S4a"),
            ("S4b",WAVE,DWELL,"cap_mult",.75,2.,"mean_o2d","12Z L1 bank multiplier 0.75 to 2.0",t.suite=="S4b")]:
            cells=t[cond&(t.suite==suite)&(t.regime==reg)&(t.method==method)].set_index(field)
            record(suite,planner,desc,metric,cells.loc[v0,metric],cells.loc[v1,metric])
        cells=t[(t.suite=="S3")&(t.p_hot==.85)&(t.regime==FAULT)].set_index("method")
        record("S3",planner,"L2 p_hot 0.85 fixed to k=2","mean_o2d",cells.loc[DWELL,"mean_o2d"],cells.loc[E2DW,"mean_o2d"])
    info["headline_comparisons"]=headlines
    (OUT/"sensitivity_summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    lines+=["","## Matched managerial scenarios","","| Planner | Scenario | Metric | First | Second | Change |","|---|---|---|---:|---:|---:|"]
    for r in headlines:
        vals=["unavailable" if r[v] is None else f"{r[v]:.3f}" for v in ("first","second","difference")]
        lines.append("| "+" | ".join([r["planner"],r["scenario"],r["metric"],*vals])+" |")
    (OUT/"SENSITIVITY_TRE_REPORT.md").write_text("\n".join(lines)+"\n")
    seal(OUT,"manifest_sensitivity.json")
if __name__=="__main__":main()

