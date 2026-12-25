"""Optional serial replay of the 320 archived T3 event matrices (CPU)."""
import numpy as np
from replay_scene import ROOT, MAIN, Run, initialize, destinations
from order_phases import PLANNERS, verified_orders, REGIMES, RULES

def check():
    count = sum(1 for _ in verified_orders())
    matched = 0
    for planner in PLANNERS:
        with np.load(ROOT/"data/events"/(planner+".npz"),allow_pickle=False) as pack:
            for seed in range(80000,80020):
                for regime in REGIMES:
                    for method in RULES:
                        key=f"{seed}_{regime}_{method}"
                        target=pack[key]
                        run=Run(MAIN,planner,regime,seed,method)
                        orders,end,env,sim=initialize(run)
                        with sim:
                            steps=max(end,int(target[:,9].max()))
                            sim.run(steps,*sim.controller)
                            raw=np.column_stack((orders,sim.state("events"),destinations(sim))).astype("<i4")
                        np.testing.assert_array_equal(raw,target,err_msg=str(run))
                        matched+=1
                print(planner,seed,matched,"of",count,"match",flush=True)
    assert matched==count


if __name__=="__main__":
    check()
