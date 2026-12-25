"""Check the actual five initializations per planner before admitting a training wave."""
import json
import os
import numpy as np
import torch
from common import OUT, MAIN, PLANNERS, INIT_SEEDS, THETA_BANK, digest, wh, fg
from policy import MultiEpisode, MultiPolicy, graph_for, base

def main():
    assert torch.cuda.device_count() == 1
    base.NODE_DIM = fg.NODE_DIM + 4
    mapping = wh.map_info(MAIN)
    rows = []
    for planner in PLANNERS:
        for initial in INIT_SEEDS:
            torch.manual_seed(initial)
            net = MultiPolicy().eval()
            path = OUT / "models" / planner / f"s{initial}" / "init.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                previous = torch.load(path, map_location="cpu", weights_only=True)["model"]
                assert all(torch.equal(v, previous[k]) for k, v in net.state_dict().items())
            else:
                torch.save(dict(model=net.state_dict(), planner=planner, seed=initial,
                                version="resmp-v3-tre", update=0), path)
            net.load_state_dict(torch.load(path, weights_only=True)["model"])
            actor = base.RolloutActor(net.cuda(), graph_for(mapping,"cuda"), mapping)
            for seed in range(10000, 10004):
                env = MultiEpisode("tune", MAIN, wh.REGIMES[0], seed, planner)
                active = 0
                maximum = 0.
                with env.sim, wh.Simulation(MAIN,160,planner,seed,orders=env.orders,pick_dwell=4,drop_dwell=4) as ref:
                    for tick in range(0,env.limit,20):
                        x, e = env.obs
                        mu = actor.means(np.repeat(x[None],6,0),np.repeat(e[None],6,0))[0]
                        u = 1 / (1 + np.exp(-np.clip(mu,-30,30)))
                        active += int(env.price_gate > 0)
                        maximum = max(maximum, env.bank_pressure)
                        _, _, done = env.step(u[:env.z],u[env.z:])
                        ref.run(20,"Imm+FlowTA",1.)
                        if done and ref.state("clock")[2] == len(env.orders):
                            break
                    actual, expected = env.sim.state("events"), ref.state("events")
                    assert (actual[:,3] >= 0).all() and (expected[:,3] >= 0).all()
                    rows.append(dict(planner=planner,init_seed=initial,seed=seed,regime=wh.REGIMES[0],
                                     decisions=env.decisions,active_decisions=active,max_bank_pressure=maximum,
                                     stream_sha256=digest(env.orders),model_sha256=digest(actual),
                                     reference_sha256=digest(expected),exact=bool(np.array_equal(actual,expected))))
    passed = len(rows)==40 and all(r["exact"] and r["active_decisions"]==0 for r in rows)
    (OUT/"gate_preflight.json").write_text(json.dumps(dict(theta_bank=THETA_BANK,ramp_width=.25,passed=passed,
        rows=rows,max_bank_pressure=max(r["max_bank_pressure"] for r in rows)),indent=2)+"\n")
    if not passed:
        raise RuntimeError("fixed light-load preflight failed")
    print("Gate passed for all 40 model/stream pairs.",flush=True)

if __name__ == "__main__":
    main()
