"""Post hoc paired order accounting in the standard six-zone slowdown experiment."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULES = {"ZoneCap":"Zone","PhaseCap":"Static","AdaptiveDwell-PhaseCap":"Adaptive",
         "Elastic2-AdaptiveDwell":"Pair"}
REGIMES = {"L2-HealthyCounterfactual":"N", "L2-StationDegradation":"F"}
PLANNERS = ["PIBT", "TG-PIBT"]
PHASES = ["Q","U","I","L"]


def digest(a):
    return sha256(a.tobytes(order="C")).hexdigest()


def verified_orders():
    """Validate the archived little-endian int32 matrices against the run ledger."""
    df = pd.read_csv(ROOT/"data/locked/per_run.csv.gz")
    rows = df.loc[(df.layout=="W-RMFS-6Z") & df.planner.isin(PLANNERS) &
                  df.regime.isin(REGIMES) & df.method.isin(RULES) & (df.model_seed==0)]
    assert len(rows)==320 and rows.suites.str.contains("T3").all()
    layout = json.loads((ROOT/"figures/src/map_6z_geom.json").read_text())
    stations = {i:c["node"] for i,c in enumerate(c for c in layout["cells"] if c["kind"]!="rack")
                if c["kind"]=="station"}
    nodes = sorted(set(stations.values()))
    assert len(nodes)==6 and len(stations)==12
    ids = np.full(max(stations)+1,-1,dtype=int)
    for key,value in stations.items():
        ids[key] = nodes.index(value)
    streams = {}
    for planner in PLANNERS:
        with np.load(ROOT/"data/events"/(planner+".npz"), allow_pickle=False) as pack:
            used = set()
            for r in rows[rows.planner==planner].itertuples():
                key = f"{r.seed}_{r.regime}_{r.method}"
                a = pack[key]
                assert key not in used and a.shape==(r.orders,12) and a.dtype=="<i4"
                used.add(key)
                for x,h in [(a,r.raw_sha256),(a[:,:6],r.stream_sha256),
                            (a[:,6:11],r.event_sha256),(a[:,11],r.destination_sha256)]:
                    assert digest(x)==h, (planner,key,h)
                assert np.array_equal(np.arange(len(a)),a[:,0])
                assert np.array_equal(streams.setdefault(r.seed,a[:,:6]),a[:,:6])
                home, dest = ids[a[:,2]],ids[a[:,11]]
                assert home.min()>=0 and dest.min()>=0
                assert sum(home!=dest)==r.rebounds and sum(home==0)==r.bank0_orders
                t = a[:,[3,6,7,8,9]].astype(np.int64)
                durations = np.diff(t,axis=1)
                lag = t[:,-1]-t[:,0]
                assert durations.min()>=0 and np.array_equal(durations.sum(axis=1),lag)
                assert np.allclose([lag.mean(),lag[home==0].mean(),lag[home!=0].mean()],
                                   [r.mean_o2d,r.bank0_o2d,r.healthy_o2d],rtol=0,atol=1e-9)
                yield (planner,r.seed,REGIMES[r.regime],RULES[r.method]),(home,dest,t,durations,lag)
            assert len(used)==160 and used==set(pack.files)
    assert set(streams)==set(range(80000,80020))


def account():
    events = dict(verified_orders())
    phases, pairs, recovery = [], [], []
    for (planner,seed,regime,policy),(home,dest,t,durations,lag) in events.items():
        meta = dict(planner=planner,seed=seed,regime=regime,policy=policy)
        for group,mask in [("Bank 0",home==0),("Other",home!=0)]:
            summary = dict(zip(PHASES,durations[mask].mean(axis=0)))
            phases.append(dict(**meta,group=group,n=mask.sum(),**summary,
                               W=lag[mask].mean(),robot=(t[mask,4]-t[mask,2]).mean(),
                               late=(lag[mask]>450).mean(),moved=(home[mask]!=dest[mask]).sum()))
            prev = {"Static":"Zone","Adaptive":"Static","Pair":"Adaptive"}.get(policy)
            if prev:
                lag0 = events[planner,seed,regime,prev][-1]
                delta = (lag-lag0)[mask]
                # Split the change by the observed receiving bank under the new
                # rule. The denominator in both terms is the *whole* cohort.
                stay = (dest==home)[mask]
                assert delta[stay].sum()+delta[~stay].sum()==delta.sum()
                pairs.append(dict(**meta,group=group,base=prev,n=len(delta),
                                  n_stay=stay.sum(),n_moved=(~stay).sum(),
                                  saved_stay=-delta[stay].sum()/len(delta),
                                  saved_moved=-delta[~stay].sum()/len(delta),
                                  faster=(delta<0).sum(),same=(delta==0).sum(),slower=(delta>0).sum(),
                                  change=delta.mean(),fraction_slower=(delta>0).mean(),
                                  mean_loss=np.maximum(delta,0).mean(),
                                  mean_gain=np.maximum(-delta,0).mean()))
        # Half-open event intervals. The tick-700 snapshot is after assignment,
        # before the first movement step with restored service.
        at0 = (dest==0)
        occ = np.array([np.sum(at0 & (t[:,j]<=700) & (t[:,4]>700)) for j in (1,2,3)])
        occupied = (np.minimum(t[:,4],700)-np.maximum(t[:,2],200)).clip(min=0)
        on_robot = (t[:,2]<=700) & (t[:,4]>700)
        recovery.append(dict(**meta,R700=occ[0],F700=occ[1],L700=occ[2],
                             other_F700=(on_robot & ~at0).sum(),
                             idle700=160-on_robot.sum(),
                             assigned_during=occupied[at0].sum()/500))
    return [pd.DataFrame(items) for items in (phases,pairs,recovery)]


def main():
    phases,pairs,recovery = account()
    out = ROOT/"outputs/decisions"
    out.mkdir(parents=True,exist_ok=True)
    for name,df in zip(("phase_means","matched_orders","commitments"),(phases,pairs,recovery)):
        df.to_csv(out/(name+".csv"),index=False)
    print("Verified",len(recovery),"runs and",phases.n.sum(),"order records")
    keys = ["planner","policy","group"]
    print(phases[phases.regime=="F"].groupby(keys)[PHASES+["W","robot","late"]].mean().round(3).to_string())
    groups = pairs[pairs.regime=="F"].groupby(keys)
    print(groups[["n","faster","same","slower"]].sum().join(groups[["fraction_slower","mean_loss","mean_gain"]].mean()).round(4).to_string())
    print(recovery[recovery.regime=="F"].groupby(keys[:2])[["R700","F700","L700","assigned_during"]].mean().round(3))
    print("Net savings by observed destination under the two-bank rule")
    split=pairs[(pairs.regime=="F") & (pairs.policy=="Pair")].groupby(["planner","group"])
    by_dest=split[["n_stay","n_moved"]].sum().join(split[["saved_stay","saved_moved","change"]].mean())
    np.testing.assert_allclose(by_dest.saved_stay+by_dest.saved_moved,-by_dest.change,atol=1e-12)
    print(by_dest.round(4).to_string())
    print("Equality under normal service")
    for planner in PLANNERS:
        f = pairs[(pairs.regime=="N") & (pairs.planner==planner) & (pairs.policy=="Adaptive")]
        print(planner,int(f.same.sum()),"of",int(f.n.sum()),"delivery times coincide")


if __name__=="__main__":
    main()
