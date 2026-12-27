"""Tuning-only admission, geometry, stream, trajectory and native accounting checks."""
import json
import sys
from pathlib import Path
from common import MAIN, active_banks, destinations, telemetry, wh
from demand import lifelong
from release import CONWIP, WLC, WAVE_BATCH, JSQ, E3, configure_release
import numpy as np

def main():
    m=wh.map_info(MAIN)
    nodes=m["cell_node"]
    banks=active_banks(m)
    seed=10002
    orders,end=lifelong(MAIN,False,seed,.7,.65,125)
    for wave,prob in [(True,.65),(False,.32)]:
        a,_=lifelong(MAIN,wave,seed,2.,None,60)
        b,_=lifelong(MAIN,wave,seed,2.,prob,60)
        c,_=lifelong(MAIN,wave,seed,2.,.85,60)
        assert np.array_equal(a,b) and not np.array_equal(a,c)
    # Deliberately present a burst split across FIFO zone queues to create contention.
    orders[:40,3]=0
    orders[:,2]=m["stations"][0]
    checks=[]
    for n in (80,120,160,200,240):
        for method in (CONWIP,JSQ,WLC,WAVE_BATCH,E3):
            with wh.Simulation(MAIN,n,"PIBT",seed,orders=orders,pick_dwell=4,drop_dwell=4) as sim:
                native,param=configure_release(sim,method,end,9,4,4,1.,wave=60,
                                  fault_dwell=12,fault_start=17,fault_end=88,steady_start=10)
                previous=sim.state("robots")[:,0].copy()
                assert len(set(previous))==n and not np.isin(previous,m["stations"]).any()
                committed=np.full(len(orders),-1)
                steady_served=full_served=0
                fault_witness=healthy_witness=0
                for t in range(4000):
                    before=sim.state("events")
                    robots=sim.state("robots")
                    anchored=sim.state("dwell_rem")
                    sim.step(native,param)
                    pos=sim.state("robots")[:,0]
                    edges=set(zip(previous,pos))
                    assert len(set(pos))==n and all(x==y or (y,x) not in edges for x,y in edges)
                    previous=pos.copy()
                    after=sim.state("events")
                    dest=destinations(sim)
                    assert np.all(dest[committed>=0]==committed[committed>=0])
                    released=np.flatnonzero(after[:,0]==t)
                    committed[released]=dest[released]
                    if len(released) and method in (WLC,WAVE_BATCH):
                        assert t%(10 if method==WLC else 60)==0
                    if method in (JSQ,CONWIP):
                        active=np.count_nonzero((after[:,0]>=0)&(before[:,3]<0))
                        assert active<=9
                        if len(released):
                            assert released.tolist()==np.flatnonzero((before[:,0]<0)&(orders[:,3]<=t))[:len(released)].tolist()
                    if method==JSQ and len(released):
                        open_=(before[:,0]>=0)&(before[:,3]<0)
                        old=np.where(committed>=0,committed,orders[:,2])
                        loads={node:int(np.sum(open_&(nodes[old]==node))) for node in banks}
                        for k in released:
                            primary=nodes[orders[k,2]]
                            neighbor=banks[1]
                            choice=neighbor if loads[neighbor]<loads[primary] else primary
                            assert nodes[dest[k]]==choice
                            loads[choice]+=1
                    if method==WLC and len(released):
                        pre=(before[:,0]>=0)&(before[:,2]<0)
                        load=(before[:,2]>=0)&(before[:,3]<0)
                        for k in released:
                            assert np.count_nonzero(pre&(orders[:,5]==orders[k,5]))<4
                            mask=nodes[dest]==nodes[dest[k]]
                            assert np.sum(load&mask)+.5*np.sum(pre&mask)<4
                            pre[k]=True
                    r=sim.state("robots"); rem=sim.state("dwell_rem")
                    entered=(anchored==0)&(rem>0)&(r[:,2]>=0)&(nodes[pos]==banks[0])
                    if entered.any():
                        assert np.all(rem[entered]==(12 if 17<=t<88 else 4))
                        fault_witness+=int(entered.sum())*(17<=t<88)
                        healthy_witness+=int(entered.sum())*(not 17<=t<88)
                    ids=robots[:,2]
                    mask=(anchored>0)&(ids>=0)&(before[ids,2]>=0)
                    full_served+=int(mask.sum())
                    if 10<=t<end: steady_served+=int(mask.sum())
                    if t+1>=end and (after[:,3]>=0).all(): break
                else: raise AssertionError("tune smoke did not drain")
                counters=telemetry(sim)
                assert counters[0,:4].sum()==n*(t+1) and counters[1,:4].sum()==n*(end-10)
                assert counters[:,4].tolist()==[full_served,steady_served]
                assert np.all(counters[:,5]<=counters[:,4])
                assert fault_witness>0 and healthy_witness>0
                changed=nodes[dest]!=nodes[orders[:,2]]
                assert bool(changed.any())==(method in (JSQ,E3))
                if method==JSQ: assert np.all(nodes[dest[changed]]==banks[1])
                if method==E3:
                    assert set(nodes[dest[changed]])==set(banks[1:3])
                checks.append(dict(method=method,fleet=n,ticks=t+1,robot_ticks=n*(t+1),
                                   rebounds=int(changed.sum()),fault_witness=fault_witness))
    report=dict(checks=checks,collision_count=0,telemetry_identities=len(checks)*2,
                audited_robot_ticks=sum(r["robot_ticks"] for r in checks))
    print(json.dumps(report))
if __name__=="__main__": main()

