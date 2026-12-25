"""Replay the two recorded ResMP action prefixes on both service branches."""
import numpy as np
import pandas as pd
from replay_scene import initialize, Run, MAIN, destinations
from registry import FAULT, HEALTH, RES
from audit_prefix import DATA, RECEIPTS, sha, prefix


def simulate(regime,actions):
    run=Run(MAIN,"PIBT",regime,80003,RES,1731)
    orders,_,env,sim=initialize(run)
    inputs=[]
    with sim:
        for j,a in enumerate(actions):
            inputs.append(tuple(x.copy() for x in env.obs))
            caps,prices=env.controls(a[:env.z],a[env.z:])
            sim.target_epoch(caps,prices,20,260,.55,24.,True)
            env.tick=(j+1)*20
            if env.tick<200:
                env.features()
        raw=np.column_stack([orders,sim.state("events"),destinations(sim)]).astype("<i4")
    return sha(orders),inputs,prefix(raw)


def check():
    def selected(d):
        return d[(d.seed==80003)&(d.model_seed==1731)&(d.method==RES)&(d.planner=="PIBT")]
    stream=selected(pd.read_csv(DATA/"locked/per_run.csv.gz"))
    stream=stream[stream.regime.isin([FAULT,HEALTH])]
    row=selected(pd.read_csv(RECEIPTS))
    assert len(row)==1 and len(stream)==2 and stream.stream_sha256.nunique()==1
    ref=row.iloc[0]
    states=[]
    prefixes=[]
    with np.load(DATA/"diagnostics/action_example.npz",allow_pickle=False) as f:
        print("Largest coordinate difference",float(np.max(abs(f[FAULT]-f[HEALTH]))))
        for source,target in [(FAULT,ref.f_prefix_sha256),(HEALTH,ref.n_prefix_sha256)]:
            acts=f[source]
            assert acts.shape==(10,24) and np.isfinite(acts).all()
            for regime in (FAULT,HEALTH):
                ext,inputs,events=simulate(regime,acts)
                assert ext==stream.stream_sha256.iloc[0], 'arrival stream'
                assert sha(events)==target, (source,regime,sha(events),target)
                states.append(inputs)
                if regime==source:
                    prefixes.append(events)
                    print(source,events[[220,233]].tolist())
    for record in states[1:]:
        for x,y in zip(record,states[0]):
            for a,b in zip(x,y):
                np.testing.assert_array_equal(a,b)
    ids=np.flatnonzero((prefixes[0]!=prefixes[1]).any(axis=1))
    assert len(ids)>0 and ref.first_difference_tick==180
    print("Different event histories before tick 200 on orders",ids.tolist())
    print("All ten policy inputs coincide. Each action sequence produces its archived event prefix on both branches.")


if __name__=="__main__":
    check()
