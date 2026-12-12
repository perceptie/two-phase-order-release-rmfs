"""One transaction per registered episode: raw events and its receipt are committed together."""
import ctypes as C
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np

from episode import initialize, actor, wh, active_banks, V4, RES
from common import destinations, digest, telemetry
from audit import Auditor, audit_modes, check_destinations
from registry import (require_run, FLEET, RH, FAULT, WAVE, MAIN, KIVA, XL, SHORT, ZONE, NAIVE,
                      E2DW, E2RES, EALL)
from preflight import OUT

def identifier(run):
    extra=""
    if run.seed>=90000:
        extra=f"__N{run.fleet_n}_D{run.fault_dwell}_T{run.fault_start}-{run.fault_end}_P{run.p_hot}_W{run.wave}_M{run.cap_mult}"
    return f"{run.layout}__{run.planner}__{run.regime}__{run.seed}__{run.method}__{run.model_seed}{extra}"

def event_file(run):
    return (OUT.parent/"sensitivity" if run.seed>=90000 else OUT) / "episodes" / run.layout / run.planner / (identifier(run)+".npz")


from metrics import measures,utilization

def evaluate(run):
    labels = require_run(run)
    path = event_file(run)
    if path.exists():
        raise RuntimeError(f"Duplicate run refused: {run}")
    orders,end,env,sim = initialize(run)
    m = sim.map
    physics,binding = audit_modes(run)
    wall = time.monotonic()
    with sim:
        actions=[]
        policy = actor(run.layout,run.planner,V4 if run.method==V4 else RES,run.model_seed) if env else None
        audit = Auditor(sim,orders,run,physics,binding) if physics or binding else None
        block = 1 if audit else 20 if env else 100
        native,param=sim.controller
        profiled = run.planner!=RH and run.seed<90000
        timers = C.CDLL(None)
        timers.eval_begin(int(profiled))
        for t in range(0,8000 if run.planner == RH else 12000,block):
            if env:
                if t%20==0:
                    action = policy(*env.obs)
                    actions.append(action.copy())
                    caps,prices = env.controls(action[:env.z],action[env.z:])
                sim.target_epoch(caps,prices,block,260,.55,24.,True)
            elif block==1:
                sim.step(native,param)
            else:
                sim.run(block,native,param)
            tick=t+block
            if audit:
                audit.tick(t)
            if tick>=end and sim.state("clock")[2]==len(orders):
                break
            if env and tick%20==0:
                env.tick=tick
                env.features()
        counters = (C.c_uint64*5)()
        timers.eval_timers(counters)
        assert counters[4] == (tick if profiled else 0), (run, tick, list(counters))
        detail = (C.c_longlong*4)()
        wh.check(wh.lib.v2_rh_detail(sim.handle,detail))
        events = sim.state("events")
        drops = destinations(sim)
        if run.method in (NAIVE,E2DW,E2RES,EALL,"Elastic3-AdaptiveDwell","JSQ-Bind"):
            check_destinations(orders,drops,m,run.method==EALL,run.method=="Elastic3-AdaptiveDwell")
        else:
            assert np.array_equal(drops,orders[:,2])
        raw = np.column_stack((orders,events,drops)).astype("<i4",copy=False)
        receipt = audit.receipt() if audit else {}
        if binding:
            assert receipt["release_observations"] == int((events[:,0]>=0).sum())
        if physics and run.regime==SHORT[-1]:
            assert receipt["heavy_odd_robot_ticks"] > 0
        util=utilization(sim,end,tick)
        result = dict(**util,**asdict(run),suites=list(labels),fleet=sim.fleet,ticks=tick,
                      demand_end=end,stream_sha256=digest(orders),event_sha256=digest(events),
                      destination_sha256=digest(drops),raw_sha256=digest(raw),audit=receipt,
                      wall_s=time.monotonic()-wall,engine_assertion_failures=0,
                      motion_wall_ns=counters[0],motion_cpu_ns=counters[1],
                      plan_wall_ns=detail[2] if run.planner==RH else counters[2] if profiled else None,
                      plan_cpu_ns=detail[3] if run.planner==RH else counters[3] if profiled else None,
                      **measures(raw,active_banks(m)[0],m["cell_node"],end,tick))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as out:
        np.savez_compressed(out, raw=raw,actions=np.asarray(actions,np.float32), primary_bank=m["cell_node"][orders[:,2]],committed_bank=np.where(raw[:,6]>=0,m["cell_node"][drops],-1), receipt=json.dumps(result,separators=(",",":"),allow_nan=False))
    os.replace(tmp,path)
    return str(path.relative_to(OUT.parent))
