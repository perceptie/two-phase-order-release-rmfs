"""Export the observed service signal from forty independently checked replays."""
import pandas as pd
import numpy as np
from replay_scene import ROOT, Run, MAIN, FAULT, DWELL, initialize, destinations
from common import active_banks, resource_obs
from order_phases import PLANNERS


def signals():
    rows=[]
    for planner in PLANNERS:
        with np.load(ROOT/"data/events"/(planner+".npz"),allow_pickle=False) as dst:
            for seed in range(80000,80020):
                run=Run(MAIN,planner,FAULT,seed,DWELL)
                target=dst[f"{seed}_{FAULT}_{DWELL}"]
                orders,_,_,sim=initialize(run)
                with sim:
                    b0=active_banks(sim.map)[0]
                    for tick in range(int(target[:,9].max())):
                        # Sample before the scan. This query updates the same observation
                        # as the native scan. Compare every resulting event to the archive.
                        value=resource_obs(sim)[b0,2]
                        rows.append((planner,seed,tick,float(value)))
                        sim.step(*sim.controller)
                    raw=np.column_stack((orders,sim.state("events"),destinations(sim))).astype("<i4")
                np.testing.assert_array_equal(raw,target,err_msg=str(run))
        print(planner,"20 paths reproduce all recorded events",flush=True)
    return pd.DataFrame(rows,columns=["planner","seed","tick","dwell_seen"])


if __name__=="__main__":
    out=ROOT/"outputs/decisions"
    out.mkdir(exist_ok=True,parents=True)
    f=signals()
    f.to_csv(out/"signals.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    ref=pd.read_csv(ROOT/"data/events/signals.csv.gz",float_precision="round_trip")
    pd.testing.assert_frame_equal(f,ref,check_exact=True)
    print(len(f),"observations match the released service signals")
