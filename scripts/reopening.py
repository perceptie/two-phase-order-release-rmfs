"""Check the commitment bound on a fixed path with a measured effective limit."""
import pandas as pd
import numpy as np
from order_phases import ROOT, verified_orders


def trace():
    key=("PIBT",80000,"F","Adaptive")
    home,dest,t,dt,lag = next(v for k,v in verified_orders() if k==key)
    assert (home==dest).all()
    f = t[dest==0]
    all_data = pd.read_csv(ROOT/"data/diagnostics/l2_tick_timeseries.csv")
    data = all_data[(all_data.seed==80000) & (all_data.planner=="PIBT") &
                    (all_data.method=="AdaptiveDwell-PhaseCap") &
                    (all_data.regime=="L2-StationDegradation")].sort_values("tick")
    ticks=data.tick.to_numpy()
    assert np.array_equal(ticks,np.arange(len(data)))
    def count(v):
        return np.bincount(v,minlength=len(ticks))[:len(ticks)]
    arrivals,releases,assigned,pickups,deliveries = map(count,f.T)
    done=np.cumsum(deliveries)
    # Before the release scan t. A delivery at t has already removed its order.
    inherited=np.cumsum(releases)-releases-done
    loaded=np.cumsum(pickups)-done
    assert np.array_equal(loaded,data.loaded_bank0)
    cap=data.cap_eff_bank0.to_numpy()
    u=np.flatnonzero(cap<cap[0])[0]
    resume=np.flatnonzero((ticks>=u)&(releases>0))[0]
    cut=slice(u,resume+1)
    assert np.all(cap[cut]==cap[u])
    required=max(0,int(inherited[u]-cap[u])+1)
    assert done[resume]-done[u]>=required and inherited[resume]<cap[resume]
    assert np.all(inherited[u:resume]>=cap[u])
    # Alpha=1. At the end of a scan a unit-weight admission can fill the cap.
    envelope=np.maximum(inherited[u]-(done[cut]-done[u]),cap[u])
    assert np.all(inherited[cut]+releases[cut]<=envelope)
    out = pd.DataFrame(dict(tick=ticks,arrivals=arrivals,releases=releases,completions=deliveries,
                            before=inherited,after=inherited+releases,loaded=loaded,limit=cap))
    print("Observed cut",u,"inherited",inherited[u],"loaded",loaded[u],"new limit",cap[u])
    print("Min completions",required,"actual",done[resume]-done[u],"first release",resume)
    print("Max loaded up to first release",loaded[cut].max(),"first at",u+loaded[cut].argmax())
    print("Orders for bank 0 arriving while closed",arrivals[u:resume].sum())
    print(out.loc[[200,201,232,resume-1,resume,699,700]].to_string(index=False))
    return out


if __name__=="__main__":
    out=ROOT/"outputs/decisions"
    out.mkdir(exist_ok=True,parents=True)
    trace().to_csv(out/"reopening.csv",index=False)
