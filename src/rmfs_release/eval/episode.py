"""Stage 3 streams, frozen policies, and native controller selection."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from registry import (MAIN, XL, KIVA, FLEET, RH, SHORT, WAVE, LONG, RANKED, DWELL, GEO, NAIVE,
                      E2DW, E2RES, EALL, ZONE, DUAL, PHASE, V4, RES, require_run)
from preflight import ROOT, BASE
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import wh, fg, active_banks, configure, INF

CAL = json.loads((ROOT / BASE / "calibration.json").read_bytes())["layouts"]
wh.lib.v2_rh_detail.argtypes = [wh.P, C.POINTER(C.c_longlong)]

def seed_guard(run):
    require_run(run)
    def check(layout, seed):
        if (layout, seed) != (run.layout, run.seed):
            raise ValueError(("unregistered demand", layout, seed, run))
    return patch.object(wh, "check_stage2_seed", check)


@lru_cache(maxsize=16)
def _stream(layout, planner, reg, seed, p_hot=None):
    source = "PIBT" if planner == RH else planner
    base = CAL[MAIN]
    entry = CAL.get(layout, base)
    if reg in SHORT:
        rates = entry["balanced"][source]["short_rates"] if layout == XL else base["rates"]
        orders = wh.generate_stream(layout,reg,seed,600,arrival_rates=rates[reg])
        end = 600 if reg == SHORT[0] else 450
        return orders[orders[:,3] < end], end
    assert reg in LONG
    if layout == MAIN:
        rate = .9 * base["balanced"][source if reg == WAVE else "PIBT"]["capacity"]
    else:
        rate = entry["balanced"][source]["l1_rate"] if reg == WAVE else entry["l2_rate"]
    from demand import lifelong
    return lifelong(layout, reg==WAVE, seed, rate, p_hot)


def initialize(run):
    with seed_guard(run):
        orders, end = _stream(run.layout,run.planner,run.regime,run.seed,None if run.p_hot<0 else run.p_hot)
        kw = (run.layout, (run.fleet_n or FLEET[run.layout]), run.planner, run.seed, run.regime)
        env = None
        if run.model_seed:
            episode = fg.Episode
            if run.method != V4:
                from policy import MultiEpisode
                episode = MultiEpisode
            with patch.object(fg, "stream", return_value=(orders,end)):
                env = episode("locked",run.layout,run.regime,run.seed,run.planner,
                              fg.Config(psi_max=8.), (run.fleet_n or FLEET[run.layout]))
            sim = env.sim
        else:
            sim = wh.Simulation(*kw,orders=orders,pick_dwell=4,drop_dwell=4)
    m = sim.map
    source = "PIBT" if run.planner == RH else run.planner
    pick, bank, alpha = CAL[MAIN]["resource_anchors"][source]
    origin = 64 if source == "TG-PIBT" else 60
    method = run.method
    if method in RANKED:
        mode = RANKED.index(method) + 1
        configure(sim, mode, origin if mode == 1 else INF if mode == 3 else pick,
                  INF if mode in (1,2) else bank, alpha)
    if method in (GEO, DWELL, E2DW, EALL):
        if method == GEO:
            bank = round(bank*m["zones"]/len(active_banks(m)))
            pick = np.maximum(4,np.rint(pick*m["node_capacity"][:m["zones"]]/24)).astype(np.int32)
        configure(sim,6,pick,round(bank*run.cap_mult),alpha)
    if method in (PHASE, DUAL):
        # Both frozen PrimalDual+PhaseCap configurations use 40/48/1/.35/1.
        if method == DUAL:
            pick,bank,alpha = 40,48,1.
        wh.check(wh.lib.v2_config(sim.handle, 4 if method == DUAL else 1,pick,bank,alpha,.35,1.))
    elastic = {NAIVE:1, E2DW:2, E2RES:2, EALL:3}.get(method)
    if elastic:
        wh.check(wh.lib.r3_elastic(sim.handle, elastic))
    from release import configure_release
    from registry import FAULT
    sim.controller=configure_release(sim,method,end,CAL[run.layout]["balanced"][run.planner]["global_cap"],
                                     pick,bank,alpha,wave=run.wave,
                                     fault_dwell=run.fault_dwell if run.regime==FAULT else -1,
                                     fault_start=run.fault_start,fault_end=run.fault_end)
    return orders, end, env, sim


def load_model(layout, planner, family, seed, device):
    import torch
    from model import topology, checkpoint_policy
    from policy import MultiPolicy, graph_for
    source = "PIBT" if planner == RH else planner
    if family == V4:
        path = ROOT / f"models/flowgate_v4_baseline/full_s{seed}/{source}/best.pt"
    else:
        path = ROOT / BASE / f"models/flowgate_resmp/{source}/s{seed}/best.pt"
    ck = torch.load(path,weights_only=True,map_location="cpu")
    m = wh.map_info(layout)
    if family == V4:
        assert ck["version"] == 4 and fg.Config(**ck["config"]) == fg.Config(psi_max=8.)
        model = checkpoint_policy(ck)
        graph = topology(m,device)
    else:
        assert (ck["version"],ck["planner"],ck["seed"]) == ("resmp-v3-tre",source,seed)
        model = MultiPolicy()
        model.load_state_dict(ck["model"])
        graph = graph_for(m,device)
    return model.to(device).eval(), graph, m


def actor(layout, planner, family, seed):
    key = (layout, planner, family, seed)
    if key != getattr(actor, "key", None):
        import gc
        import torch
        actor.action = None
        gc.collect()
        torch.cuda.empty_cache()
        actor.action = build_actor(*key)
        actor.key = key
    return actor.action


def build_actor(layout, planner, family, seed):
    import torch
    import ppo
    model,graph,m = load_model(layout, planner, family, seed, "cuda")
    with patch.object(ppo,"NODE_DIM", fg.NODE_DIM + (0 if family == V4 else 4)):
        policy = ppo.RolloutActor(model,graph,m)
    def action(x,e):
        mean = policy.means(np.repeat(x[None],6,axis=0),np.repeat(e[None],6,axis=0))[0]
        return 1/(1+np.exp(-np.clip(mean,-30,30)))
    return action
