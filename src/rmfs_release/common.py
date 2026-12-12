from pathlib import Path
import sys
import os
import ctypes as C
import numpy as np
import hashlib
import warehouse as wh
import env as fg

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[2] / "data"
OUT = SHARED / os.environ.get("RMFS_TRAINING_DIR","training")
MAIN = fg.MAIN
PLANNERS = wh.PLANNERS[:2]
INIT_SEEDS = (731, 1731, 2731, 3731, 4731)
THETA_BANK = 1.10

def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

wh.lib.mp_config.argtypes=[wh.P,wh.I,wh.IP,wh.IP,wh.I,wh.F]
wh.lib.mp_obs.argtypes=[wh.P,wh.FP]
wh.lib.mp_bypasses.argtypes=[wh.P]
wh.lib.mp_bypasses.restype=C.c_longlong
INF=1000000
def configure(sim, mode, pick, bank, alpha, total=INF):
    pk=np.ascontiguousarray(np.broadcast_to(pick,(sim.map["zones"],)),dtype=np.int32)
    bk=np.ascontiguousarray(np.broadcast_to(bank,(sim.map["nodes"],)),dtype=np.int32)
    wh.check(wh.lib.mp_config(sim.handle,mode,pk.ctypes.data_as(wh.IP),bk.ctypes.data_as(wh.IP),total,alpha))
def resource_obs(sim):
    x=np.empty((sim.map["nodes"],4),np.float32)
    wh.check(wh.lib.mp_obs(sim.handle,x.ctypes.data_as(wh.FP)))
    return x
def active_banks(m):
    return np.unique(m["cell_node"][m["stations"]])
def alpha(planner):
    return .35 if planner=="TG-PIBT" else 1.

wh.lib.r3_elastic.argtypes=[wh.P,wh.I]
wh.lib.r3_dest.argtypes=[wh.P,wh.IP]
def destinations(sim):
    out=np.empty(len(sim.orders),np.int32)
    wh.check(wh.lib.r3_dest(sim.handle,out.ctypes.data_as(wh.IP)))
    return out

wh.lib.tre_config.argtypes = [wh.P] + [wh.I]*6
wh.lib.tre_telemetry.argtypes = [wh.P,C.POINTER(C.c_longlong)]
def episode_settings(sim, end, review=1, fault_dwell=-1, fault_start=200, fault_end=700, steady_start=200):
    wh.check(wh.lib.tre_config(sim.handle,review,steady_start,end,fault_dwell,fault_start,fault_end))

def telemetry(sim):
    counts=(C.c_longlong*12)()
    wh.check(wh.lib.tre_telemetry(sim.handle,counts))
    return np.array(counts).reshape(2,6)
