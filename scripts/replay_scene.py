"""Reconstruct the two snapshots in Fig. 1 from identified six-zone T3 runs."""
from pathlib import Path
import hashlib
import csv
import gzip
import json
import sys
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = ROOT/"src/rmfs_release"
os.environ["RMFS_REPLAY"] = "1"
if not (src/"libwarehouse_replay.so").exists():
    sys.exit("Build the optional replay library first with make -C src/rmfs_release replay")
sys.path[:0] = [str(src/"eval"),str(src)]
from registry import Run, MAIN, FAULT, DWELL, ZONE
from episode import initialize
from common import destinations


def snapshot(run, tick=700):
    key=f"{run.seed}_{run.regime}_{run.method}"
    with np.load(ROOT/"data/events"/(run.planner+".npz"),allow_pickle=False) as folder:
        target=folder[key]
    with gzip.open(ROOT/"data/locked/per_run.csv.gz","rt") as rows:
        row,=[r for r in csv.DictReader(rows) if r["layout"]==run.layout and
              r["planner"]==run.planner and r["regime"]==run.regime and
              r["seed"]==str(run.seed) and r["method"]==run.method]
    assert hashlib.sha256(target.tobytes()).hexdigest()==row["raw_sha256"]
    orders,end,env,sim=initialize(run)
    np.testing.assert_array_equal(orders,target[:,:6])
    with sim:
        m=sim.map
        for _ in range(tick):
            sim.step(*sim.controller)
        state=sim.state("robots")
        assert sim.state("clock")[0]==tick and len(set(state[:,0]))==sim.fleet
        for _ in range(tick,int(row["ticks"])):
            sim.step(*sim.controller)
        raw=np.column_stack((orders,sim.state("events"),destinations(sim))).astype("<i4")
    np.testing.assert_array_equal(raw,target)
    bank0=np.min(m["cell_node"][m["stations"]])
    coords={int(pos):(x,y) for y,line in enumerate(m["grid"]) for x,pos in enumerate(line) if pos>=0}
    markers=[]
    for robot,(pos,_,order,goal,home) in enumerate(state):
        x,y=coords[pos]
        loaded=bool(order>=0 and raw[order,8]<=tick)
        slow=bool(order>=0 and m["cell_node"][raw[order,11]]==bank0)
        markers.append(dict(id=robot,x=x,y=y,assigned=bool(order>=0),loaded=loaded,bank0=slow))
    print(run.method,"all",len(raw),"orders match:",row["raw_sha256"],
          "loaded for bank 0",sum(v["loaded"] and v["bank0"] for v in markers))
    return dict(method=run.method,tick=tick,seed=run.seed,planner=run.planner,
                sha256=row["raw_sha256"],robots=markers)


if __name__=="__main__":
    out=ROOT/"outputs/figures"
    out.mkdir(exist_ok=True,parents=True)
    result=[snapshot(Run(MAIN,"PIBT",FAULT,80000,method)) for method in (ZONE,DWELL)]
    (out/"scene.json").write_text(json.dumps(result,indent=1)+"\n")
