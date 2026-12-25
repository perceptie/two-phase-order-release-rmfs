"""Paired 6Z L2 tune stream with a service-entry witness independent of dwell_seen."""
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np
from common import MAIN, OUT, active_banks, destinations, digest, fg, resource_obs, wh
from policy import MultiEpisode

def l2_tune(seed):
    if seed not in range(10000, 10004):
        raise ValueError("invalid L2 tune seed")
    # Retain the verified L2 generator's domain separation from the L1 RNG.
    rng = np.random.default_rng(seed + 7_000_000)
    m = wh.map_info(MAIN)
    picks = [np.flatnonzero(m["cell_node"] == z) for z in range(m["zones"])]
    stations = m["stations"]
    ids = m["cell_node"][stations]
    banks = [stations[ids == v] for v in np.unique(ids)]
    rate = .9 * fg.calibration()["balanced"]["PIBT"]["capacity"]
    rows = []
    for t in range(1200):
        wave = t // 300
        for _ in range(rng.poisson(rate)):
            z = int(rng.integers(len(picks)))
            target = stations
            if rng.random() < .32:
                z = (wave + int(rng.integers(2))) % len(picks)
                target = banks[wave % len(banks)]
            rows.append((len(rows), rng.choice(picks[z]), rng.choice(target), t, 0, z))
    return np.asarray(rows, np.int32).reshape(-1,6)

def readings(env):
    s = env.sim
    x, e = s.observe()
    px, pe = env.features()
    values = dict(nodes=x, edges=e, policy_nodes=px, policy_edges=pe, short_arrivals=s.short_arrivals(),
                  causal_demand=s.causal_demand(), resource_obs=resource_obs(s), destinations=destinations(s),
                  bank_pressure=env.bank_pressure, price_gate=env.price_gate, price=env.price)
    values.update({k:s.state(k) for k in ("events","robots","clock","dwell_rem")})
    values.update({"resource_"+k:v for k,v in s.resources(env.alpha).items()})
    return values

def paired(planner):
    seed = 10000
    orders = l2_tune(seed)
    with patch.object(fg, "stream", return_value=(orders,1200)):
        healthy, degraded = [MultiEpisode("tune",MAIN,"L2-StationDegradation",seed,planner) for _ in range(2)]
    bank = active_banks(degraded.sim.map)[0]
    signatures = [sha256(), sha256()]
    with healthy.sim, degraded.sim:
        for t in range(701):
            if t == 200:
                degraded.sim.set_station_dwell(0,16)
            healthy.tick = degraded.tick = t
            pair = [readings(env) for env in (healthy,degraded)]
            hr, dr = pair
            robots = dr["robots"]
            on_drop = (robots[:,2] >= 0) & (robots[:,0] == robots[:,3]) & (
                degraded.sim.map["cell_node"][robots[:,0]] == bank)
            entries = np.flatnonzero(on_drop & (dr["dwell_rem"] == 16))
            if len(entries):
                assert t > 200 and np.array_equal(hr["robots"],dr["robots"])
                assert (hr["dwell_rem"][entries] == 4).all()
                assert hr["resource_obs"][bank,2] == 4 and dr["resource_obs"][bank,2] == 16
                assert signatures[0].digest() == signatures[1].digest()
                return dict(planner=planner,seed=seed,layout=MAIN,regime="L2-StationDegradation",
                    stream_sha256=digest(orders),orders=len(orders),fault_activated_tick=200,
                    ticks_identical_before_first_service=t,first_degraded_service_tick=t,
                    witness_robot_ids=entries.tolist(),healthy_dwell_seen=4,degraded_dwell_seen=16,
                    fields=sorted(hr),healthy_prefix_sha256=signatures[0].hexdigest(),
                    degraded_prefix_sha256=signatures[1].hexdigest())
            for name, a in hr.items():
                b = dr[name]
                aa, bb = [np.ascontiguousarray(v).tobytes() for v in (a,b)]
                assert aa == bb,(planner,t,name)
                for s, data in zip(signatures,(aa,bb)):
                    s.update(data)
            for env in (healthy,degraded):
                if t % 20 == 0:
                    b = len(env.banks)
                    # Deterministic neutral residual cap heads and the initial price head.
                    env.audit_caps, env.price = env.controls(np.full(env.z,.375),
                        np.r_[np.full(b,.45/.70), np.full(env.z+b,1/(1+np.exp(2.2)))])
                env.sim.target_epoch(env.audit_caps,env.price,1,260,.55,24.,True)
    raise AssertionError("no degraded service entry")

if __name__ == "__main__":
    import torch
    from common import PLANNERS
    rows = [paired(p) for p in PLANNERS]
    (OUT/"causal_check.json").write_text(json.dumps(dict(passed=True,rows=rows),indent=2)+"\n")
    print([(r["planner"],r["first_degraded_service_tick"]) for r in rows],flush=True)
