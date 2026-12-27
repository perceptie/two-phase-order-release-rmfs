"""Run the same twelve allowed tune cases against the original and official engines."""
import csv
import hashlib
import importlib.util
import json
import os
from unittest.mock import patch
import numpy as np
import torch
from common import HERE, MAIN, OUT, SHARED, PLANNERS, digest, fg, wh
from model import checkpoint_policy, topology
from ppo import RolloutActor

METHODS = ("Imm","ZoneCap","PhaseCap","AdaptiveDwell-PhaseCap","FlowGate-v4-s731","Elastic2-AdaptiveDwell")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def reference_wrapper():
    path = HERE / "warehouse.py"
    lib = SHARED / "binaries/reference_linux/libwarehouse_round3.so"
    assert sha(lib)=="a9a27cdacfaad7c0ac9a7402c21d5e1144084ccb529d49f106b733dfdc5d1b25"
    handle=wh.C.CDLL(str(lib))
    spec = importlib.util.spec_from_file_location("round3_reference_warehouse",path)
    mod = importlib.util.module_from_spec(spec)
    with patch.object(wh.C,"CDLL",return_value=handle):
        spec.loader.exec_module(mod)
    for name, types in (("mp_config",[mod.P,mod.I,mod.IP,mod.IP,mod.I,mod.F]),
                        ("r3_elastic",[mod.P,mod.I]),("r3_dest",[mod.P,mod.IP])):
        getattr(mod.lib,name).argtypes = types
    return mod

def simulate(module, method, planner, regime, seed, actor):
    with patch.object(fg,"wh",module):
        orders, end = fg.stream("tune",MAIN,regime,seed)
        if method == "FlowGate-v4-s731":
            env = fg.Episode("tune",MAIN,regime,seed,planner,fg.Config(psi_max=8.))
            sim = env.sim
        else:
            sim = module.Simulation(MAIN,160,planner,seed,regime,orders=orders,pick_dwell=4,drop_dwell=4)
    cp, cb, alpha = (40,48,1.) if planner=="PIBT" else (30,24,.35)
    chain = hashlib.sha256()
    with sim:
        m = sim.map
        if method in ("AdaptiveDwell-PhaseCap","Elastic2-AdaptiveDwell"):
            pk = np.full(m["zones"],cp,np.int32)
            bk = np.full(m["nodes"],cb,np.int32)
            module.check(module.lib.mp_config(sim.handle,6,pk.ctypes.data_as(module.IP),
                         bk.ctypes.data_as(module.IP),1000000,alpha))
        if method == "PhaseCap":
            module.check(module.lib.v2_config(sim.handle,1,cp,cb,alpha,.35,1.))
        if method == "Elastic2-AdaptiveDwell":
            module.check(module.lib.r3_elastic(sim.handle,2))
        grid = m["grid"]
        y,x = np.where(grid>=0)
        coords = np.empty((m["cells"],2),np.int32)
        coords[grid[y,x]] = np.column_stack((x,y))
        prev = sim.state("robots")[:,0].copy()
        committed = np.zeros(len(orders),bool)
        prevdrop = orders[:,2].copy()
        dest = np.empty(len(orders),np.int32)
        moved = np.full(m["cells"],-1,np.int32)
        for t in range(12000):
            if method == "FlowGate-v4-s731":
                if t%20==0:
                    env.tick=t
                    x,e=env.features()
                    mu=actor.means(np.repeat(x[None],6,0),np.repeat(e[None],6,0))[0]
                    a=1/(1+np.exp(-np.clip(mu,-30,30)))
                    cap,price=env.controls(a[:env.z],a[env.z:])
                sim.target_epoch(cap,price,1,260,.55,24.,True)
            else:
                sim.step("ZoneCap+FlowTA" if method=="ZoneCap" else "Imm+FlowTA",
                         (60 if planner=="PIBT" else 64) if method=="ZoneCap" else 1.)
            robots = sim.state("robots")
            cur = robots[:,0]
            assert (cur>=0).all() and (cur<m["cells"]).all()
            assert (np.abs(coords[cur]-coords[prev]).sum(1)<=1).all()
            assert len(np.unique(cur))==len(cur)
            moved.fill(-1)
            moved[prev] = cur
            assert not ((cur!=prev)&(moved[cur]==prev)).any()
            prev = cur.copy()
            ev = sim.state("events")
            module.check(module.lib.r3_dest(sim.handle,dest.ctypes.data_as(module.IP)))
            released = ev[:,0]>=0
            assert np.array_equal(dest[committed],prevdrop[committed])
            assert np.array_equal(dest[~released],orders[~released,2])
            committed, prevdrop = released,dest.copy()
            for value in (robots,sim.state("dwell_rem"),dest,ev):
                chain.update(value.tobytes())
            if t+1>=end and sim.state("clock")[2]==len(orders):
                break
        assert (ev[:,3]>=0).all()
        return dict(stream_sha256=digest(orders),event_sha256=digest(ev),robot_trace_sha256=chain.hexdigest(),
                    destination_sha256=digest(dest),rebound=int((dest!=orders[:,2]).sum()),
                    ticks=t+1,orders=len(orders),unfinished=0,vertex_collisions=0,edge_swaps=0)

def main():
    assert torch.cuda.device_count()==1
    reference = reference_wrapper()
    rows=[]
    for planner in PLANNERS:
        weight = HERE.parents[1] / "models/flowgate_v4_baseline" / "full_s731" / planner / "best.pt"
        assert sha(weight)=={"PIBT":"a9d8c3273513f507d0af19772b4dcd0f040dd39dc30d3d16072934c375f86478",
                             "TG-PIBT":"5c3e37dae8cdba6e85e23ce4102387b4881add6518ded1417a4044a2ea5fa1ed"}[planner]
        ck = torch.load(weight,weights_only=True,map_location="cpu")
        assert fg.Config(**ck["config"])==fg.Config(psi_max=8.)
        m=wh.map_info(MAIN)
        actor=RolloutActor(checkpoint_policy(ck).cuda(),topology(m,"cuda"),m)
        for i,method in enumerate(METHODS):
            seed=10000+i%4
            regime=wh.REGIMES[i if i!=5 else 4]
            old=simulate(reference,method,planner,regime,seed,actor)
            new=simulate(wh,method,planner,regime,seed,actor)
            if old!=new:
                raise AssertionError((planner,method,old,new))
            rows.append(dict(planner=planner,method=method,regime=regime,seed=seed,**new,
                reference_event_sha256=old["event_sha256"],reference_robot_trace_sha256=old["robot_trace_sha256"],
                weight_sha256=sha(weight) if method==METHODS[4] else "",exact=True))
    with (OUT/"replay_check.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("Twelve reference/official replay pairs matched.",flush=True)

if __name__=="__main__":
    main()
