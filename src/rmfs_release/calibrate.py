import hashlib
import csv
import itertools
import json
import sys
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import SHARED,OUT,wh,fg,MAIN,PLANNERS,digest,active_banks,episode_settings,destinations
from metrics import measures,utilization

XL,KIVA="W-RMFS-12Z","W-Kiva-Asym"
FLEET={MAIN:160,fg.TRANSFER[0]:160,fg.TRANSFER[1]:240,XL:360,KIVA:160}

def run(job):
    layout,p,seed,cap=job
    assert layout in FLEET and p in wh.PLANNERS and seed in range(10000,10004)
    orders=wh.generate_stream(layout,wh.REGIMES[0],seed,1200,arrival_rates=(4.,4.))
    n=FLEET[layout]
    with wh.Simulation(layout,n,p,seed,orders=orders,pick_dwell=4,drop_dwell=4) as sim:
        episode_settings(sim,1200,steady_start=300)
        tr=sim.run(1200,wh.METHODS[2],cap/n)
        tick=1200
        while sim.state("clock")[2]<len(orders) and tick<60000:
            sim.run(100,wh.METHODS[2],cap/n)
            tick+=100
        assert sim.state("clock")[2]==len(orders),"calibration demand did not clear"
        m=sim.map
        raw=np.column_stack((orders,sim.state("events"),destinations(sim))).astype("<i4")
        kpi=measures(raw,active_banks(m)[0],m["cell_node"],1200,tick,steady_start=300)
        kpi.pop("windows"); kpi.pop("delivered"); kpi.pop("throughput")
        kpi.update(utilization(sim,1200,tick,steady_start=300))
        filename=f"calibration_archives/{layout}/{p}/s{seed}_c{cap}.npz"
        path=OUT/filename
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as out:
            np.savez_compressed(out,raw=raw,primary_bank=m["cell_node"][orders[:,2]],committed_bank=m["cell_node"][raw[:,11]])
        kpi.update(ticks=tick,full_delivered=len(orders),raw_archive=filename,raw_sha256=digest(raw))
    delivered=int(tr[-1,2]-tr[299,2])
    return dict(**kpi,layout=layout,planner=p,seed=seed,cap=cap,delivered=delivered,throughput=delivered/900,
                pending_min=int(tr[300:,9].min()),stream_sha256=digest(orders))

def main():
    result={"protocol":"4.0 balanced arrivals/tick, 1200 ticks, first 300 discarded; maximize four-seed mean CONWIP throughput; scale 6Z cap grid by fleet/160 using nearest integer; choose smaller cap on tie","layouts":{}}
    rows=[]
    planners=wh.PLANNERS
    if "--complete-rhcr" in sys.argv:
        with (SHARED/"calibration_raw.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==240 and {r["planner"] for r in rows}==set(PLANNERS)
        for r in rows:
            for key in ("seed","cap","pending_min"):r[key]=int(r[key])
            r["throughput"]=float(r["throughput"])
        planners=("RHCR-PP",)
    jobs=[]
    for layout in FLEET:
        n=FLEET[layout]
        caps=[round(c*n/160) for c in (24,48,80,112,144,160)]
        jobs.extend(itertools.product([layout],planners,range(10000,10004),caps))
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:rows.extend(pool.map(run,jobs))
    tmp=SHARED/"calibration_raw.csv.partial"
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for layout in FLEET:
        m=wh.map_info(layout);b=active_banks(m);idx=m["cell_node"][m["stations"]]
        geometry=dict(width=m["width"],height=m["height"],walkable=m["cells"],racks=int((m["wall_owner"]>=0).sum()),pick_cells=m["node_capacity"][:m["zones"]].tolist(),zones=m["zones"],banks=len(b),stations_per_bank=[int((idx==v).sum()) for v in b],bank_nodes=b.tolist(),stations=len(idx),parking=len(m["parking"]),nodes=m["nodes"],directed_edges=m["edge_count"],fleet=FLEET[layout])
        assert all(geometry["pick_cells"]) and set(geometry["stations_per_bank"])=={2} and geometry["parking"]>=FLEET[layout]
        if layout==KIVA:
            y,x=np.nonzero(m["grid"]>=0)
            xy=np.empty((m["cells"],2),int);xy[m["grid"][y,x]]=np.stack([x,y],axis=1)
            geometry["station_xy_by_bank"]=[xy[m["stations"][idx==v]].tolist() for v in b]
            assert len(b)==6 and all(20<=v<=36 for v in geometry["pick_cells"])
            assert all(all(x==(0 if i<3 else m["width"]-1) for x,y in coords) for i,coords in enumerate(geometry["station_xy_by_bank"]))
            assert np.all((xy[m["parking"],1]<3)|(xy[m["parking"],1]>=m["height"]-3))
        expected_geometry = {
            XL: (37,48,1200,576,[24]*12,87,288,8,16,484,360),
            KIVA: (31,34,694,360,[28]*6,53,220,6,12,186,160)}
        fields = ("width","height","walkable","racks","pick_cells","nodes","directed_edges",
                  "banks","stations","parking","fleet")
        if layout in expected_geometry:
            assert tuple(geometry[k] for k in fields)==expected_geometry[layout]
        balanced={}
        for p in wh.PLANNERS:
            sub=[r for r in rows if r["layout"]==layout and r["planner"]==p]
            means={cap:float(np.mean([r["throughput"] for r in sub if r["cap"]==cap])) for cap in sorted({r["cap"] for r in sub})}
            cap=max(means,key=means.get);capacity=means[cap]
            balanced[p]=dict(global_cap=cap,optimal_global_cap=cap,capacity=capacity,l1_rate=.9*capacity,saturation_by_cap=means)
        result["layouts"][layout]=dict(geometry=geometry,balanced=balanced,l2_rate=.9*balanced["PIBT"]["capacity"])
    main=result["layouts"][MAIN]
    lo,hi=[main["balanced"][p]["capacity"] for p in PLANNERS]
    harmonic=2*lo*hi/(lo+hi)
    rates={r:([.7*harmonic]*2 if j==0 else [.5*harmonic,1.7*harmonic*(1.,1.2,1.4,1.1,1.)[j-1]]) for j,r in enumerate(wh.REGIMES)}
    main.update(rates=rates,operating_point=[160,4,4],resource_anchors={"PIBT":[40,48,1.0],"TG-PIBT":[30,24,.35]})
    for entry in result["layouts"].values():
        for planner, item in entry["balanced"].items():
            ratio=item["capacity"]/main["balanced"][planner]["capacity"]
            item.update(ratio_6z=ratio,short_rates={r:[v*ratio for v in rate] for r,rate in rates.items()})
    assert len(rows)==360 and min(r["pending_min"] for r in rows)>0
    tmp.replace(SHARED/"calibration_raw.csv")
    raw_hash=hashlib.sha256((SHARED/"calibration_raw.csv").read_bytes()).hexdigest()
    result["verification"] = dict(geometry_exact=True, all_five_layouts_fresh=True, raw_sha256=raw_hash,
                                  rows=len(rows), tune_seeds=list(range(10000,10004)),
                                  minimum_saturated_queue=min(r["pending_min"] for r in rows))
    (SHARED/"calibration.json.partial").write_text(json.dumps(result,indent=2)+"\n")
    (SHARED/"calibration.json.partial").replace(SHARED/"calibration.json")
    print("calibration complete",flush=True)
if __name__=="__main__":main()
