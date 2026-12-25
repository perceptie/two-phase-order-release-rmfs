"""Full-episode, six-sibling group-relative PPO on identical procedural streams."""
import csv
import hashlib
import math
import os
from pathlib import Path
import multiprocessing as mp
import traceback

import numpy as np
import torch
from torch import nn
import warehouse as wh
from env import MAIN, EPOCH, Episode, NODE_DIM, EDGE_DIM
from model import PolicyV4

G = 6
GAMMA = .995
KL_LIMIT = .02
ENTROPY_COEF = .002
V4_KL = .015
V4_ENTROPY = .001


def record(path, row):
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def episode_result(env, regime):
    events = env.sim.state("events")
    open_orders = events[:, 3] < 0
    # At the hard limit include accrued waiting for every censored order.
    delivery = np.where(open_orders, env.tick, events[:, 3])
    lag = delivery - env.orders[:, 3]
    if lag.sum() != env.area:
        raise AssertionError("observed and censored O2D must equal backlog area")
    mean, p95 = float(lag.mean()), float(np.percentile(lag, 95))
    clearance = 0 if regime == wh.REGIMES[0] else int(delivery.max()) - env.end
    penalty = env.limit * float(open_orders.mean())
    return dict(orders=len(lag), ticks=env.tick, unfinished=int(open_orders.sum()),
                area=env.area, mean=mean, p95=p95, clearance=clearance, penalty=penalty,
                score=-(mean + .15*p95 + .10*clearance + penalty))


def simulator(conn, planner, config, sibling):
    env = None
    serial=0
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                break
            if cmd == "reset":
                if env is not None:
                    env.close()
                split, regime, seed = arg
                env = Episode(split, MAIN, regime, seed, planner, config)
                serial+=1
                from common import episode_settings
                episode_settings(env.sim,env.end)
                digest = hashlib.sha256(env.orders.tobytes()).hexdigest()
                conn.send((env.obs, digest))
            else:
                track = cmd == "masked_step"
                obs, reward, done = env.step(arg[:env.z], arg[env.z:], record_activity=track)
                result=episode_result(env,regime) if done else None
                if done:
                    from metrics import measures,utilization
                    from common import destinations,active_banks
                    sim=env.sim
                    raw=np.column_stack((env.orders,sim.state("events"),destinations(sim))).astype("<i4",copy=False)
                    m=sim.map
                    name=f"{split}/worker_{sibling}/episode_{serial:04d}.npz"
                    path=Path(os.environ["RMFS_TRAINING_ARCHIVES"])/name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open("xb") as out:
                        np.savez_compressed(out,raw=raw,primary_bank=m["cell_node"][raw[:,2]],
                                            committed_bank=m["cell_node"][raw[:,11]])
                    kpi=measures(raw,active_banks(m)[0],m["cell_node"],env.end,env.tick)
                    kpi.pop("windows")
                    result.update(kpi,**utilization(sim,env.end,env.tick),raw_archive=name,
                                  raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
                conn.send((obs, reward, result,
                           env.last_active if track else None))
    except Exception:
        conn.send(traceback.format_exc())
    finally:
        if env is not None:
            env.close()
        conn.close()


class Workers:
    def __init__(self, planner, cfg):
        self.pipes, self.procs = [], []
        ctx = mp.get_context("fork")
        for sibling in range(G):
            pipe, child = ctx.Pipe()
            proc = ctx.Process(target=simulator, args=(child, planner, cfg,sibling), daemon=True)
            proc.start()
            child.close()
            self.pipes.append(pipe)
            self.procs.append(proc)

    def call(self, ids, cmd, args):
        for i, arg in zip(ids, args, strict=True):
            self.pipes[i].send((cmd, arg))
        replies = [self.pipes[i].recv() for i in ids]
        for reply in replies:
            if isinstance(reply, str):
                raise RuntimeError(reply)
        return replies

    def close(self):
        for proc, pipe in zip(self.procs, self.pipes):
            if proc.is_alive():
                try:
                    pipe.send(("close", None))
                except (BrokenPipeError, EOFError):
                    pass
        for proc in self.procs:
            proc.join()


class RolloutActor:
    """Fixed six-row CUDA graph reuses the live model parameter storage after Adam updates."""
    @torch.no_grad()
    def __init__(self, model, graph, mapping):
        self.model = model
        self.graph = graph
        self.x = torch.zeros((G, mapping["nodes"], NODE_DIM), device="cuda")
        self.e = torch.zeros((G, mapping["edge_count"], EDGE_DIM), device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                model(self.x, self.e, graph)
        torch.cuda.current_stream().wait_stream(side)
        self.capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.capture):
            self.capture_outputs(model,self.x,self.e,graph)

    def capture_outputs(self,model,x,e,graph):
        self.mu = model(x,e,graph)[0]

    @torch.no_grad()
    def means(self, x, e):
        self.replay(x,e)
        return self.mu.cpu().numpy()

    def replay(self,x,e):
        self.x.copy_(torch.from_numpy(x))
        self.e.copy_(torch.from_numpy(e))
        self.capture.replay()


def antithetic_noise(rng):
    positive = rng.standard_normal((G//2,2,65), dtype=np.float32)
    return np.stack((positive,-positive),axis=1).reshape(G,2,65)


class GSDEActor(RolloutActor):
    def __init__(self,model,graph,mapping):
        self.noise = torch.zeros(G,2,65,device="cuda")
        super().__init__(model,graph,mapping)

    def capture_outputs(self,model,x,e,graph):
        self.mu, h = model(x,e,graph)
        dist = model.marginal(self.mu,h,len(graph[3]))
        raw = model.explore(self.mu,h,self.noise,len(graph[3]))
        self.sampled = torch.stack((raw,dist.log_prob(raw),self.mu,dist.scale))

    @torch.no_grad()
    def samples(self,x,e):
        self.replay(x,e)
        return self.sampled.cpu().numpy()


def relative(x, axis=0):
    return (x - x.mean(axis=axis)) / (x.std(axis=axis) + 1e-4)


def advantages(reward, live, scores, episode_weight=.5):
    # Terminal siblings stay in the time-aligned baseline with zero future work.
    # Padding has no policy action and is never included in the optimizer.
    future = np.zeros_like(reward)
    tail = np.zeros(G)
    for t in reversed(range(len(reward))):
        tail = reward[t] + GAMMA*tail
        future[t] = tail
    step = (
        (future - future.mean(axis=1, keepdims=True)) /
        (future.std(axis=1, keepdims=True) + 1e-4))
    return (episode_weight*relative(scores) + (1-episode_weight)*step)[live]


def rollout(workers, actor, jobs, rng=None, mask_archive=None, group_id=None):
    ids = np.arange(G)
    states, digests = zip(*workers.call(ids, "reset", jobs))
    if rng is not None and (len(set(jobs)) != 1 or len(set(digests)) != 1):
        raise AssertionError("sibling demand mismatch")
    states = list(states)
    results = [None]*G
    gsde = isinstance(actor, GSDEActor) and rng is not None
    fields = [[] for _ in range(7 if gsde else 4)]
    rewards, masks = [], []
    activity = []
    if gsde:
        actor.noise.copy_(torch.from_numpy(antithetic_noise(rng)))
    elif rng is not None:
        std = actor.model.log_std.detach().clamp(-2.2,.4).exp().cpu().numpy()
        z = len(actor.graph[3])
        sd = np.r_[np.repeat(std[0], z), np.repeat(std[1], len(actor.graph[4]))]
    while len(ids):
        x, e = (np.stack(col) for col in zip(*states))
        if gsde:
            raw, old, mean, scale = actor.samples(x,e)
            for history, val in zip(fields,(x,e,raw,old,mean,scale)):
                history.append(val[ids])
        elif rng is not None:
            mean = actor.means(x,e)
            eps = rng.standard_normal(mean.shape, dtype=np.float32)
            raw = mean + eps*sd
            old = -.5*((raw-mean)/sd)**2 - np.log(sd) - .5*math.log(2*math.pi)
            for history, val in zip(fields, (x,e,raw,old)):
                history.append(val[ids])
        else:
            raw = actor.means(x,e)
        action = 1 / (1 + np.exp(-np.clip(raw[ids], -30, 30)))
        replies = workers.call(ids, "masked_step" if gsde else "step", action)
        reward = np.zeros(G)
        live = np.zeros(G, dtype=bool)
        live[ids] = True
        if gsde:
            active = np.stack([reply[3] for reply in replies])
            fields[-1].append(active)
            padded = np.zeros_like(raw,dtype=bool)
            padded[ids] = active
            activity.append(padded)
        for i, (obs, r, row, _) in zip(ids, replies):
            states[i] = obs
            reward[i] = r
            if row is not None:
                results[i] = row
        rewards.append(reward)
        masks.append(live)
        ids = np.flatnonzero([v is None for v in results])
    data = None
    if rng is not None:
        live, r = np.stack(masks), np.stack(rewards)
        if gsde:
            active = np.stack(activity)
            with mask_archive.open(f"group_{group_id:04}.npy","w") as entry:
                np.save(entry,np.packbits(active,axis=-1),allow_pickle=False)
            z = len(actor.graph[3])
            for i,row in enumerate(results):
                row["active_cap"] = int(active[:,i,:z].sum())
                row["active_price"] = int(active[:,i,z:].sum())
        if any(row["unfinished"] for row in results):
            raise RuntimeError("training stream did not drain")
        scores = np.array([row["score"] for row in results])
        if scores.std() >= 1e-6:
            a = advantages(r, live, scores,.8 if gsde else .5)
            data = [np.concatenate(h) for h in fields] + [a.astype(np.float32)]
    return results, digests, data


def validate(workers, actor, planner, update, out):
    means = []
    for seed in range(10000, 10004):
        jobs = [("tune", regime, seed) for regime in wh.REGIMES]
        rows, hashes, _ = rollout(workers, actor, jobs)
        for (_, regime, seed), row, digest in zip(jobs, rows, hashes):
            if row["unfinished"]:
                raise RuntimeError("selection stream did not drain")
            record(out/"selection.csv", dict(update=update, planner=planner, regime=regime,
                        seed=seed, stream_sha256=digest, **row))
            means.append(row["mean"])
    return float(np.mean(means))


def masked_terms(dist, raw, old_logp, old_mean, old_sd, active, advantage):
    count = active.sum()
    denom = count.clamp_min(1)
    log_ratio = torch.where(active,dist.log_prob(raw)-old_logp,0.)
    ratio = log_ratio.exp()
    a = advantage.unsqueeze(-1)
    surrogate = torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)
    # KL(old || new) for each fixed-input marginal, before clipping.
    kl = (dist.scale/old_sd).log() + (
        old_sd.square() + (old_mean-dist.loc).square())/(2*dist.scale.square()) - .5
    def masked_mean(term):
        return torch.where(active,term,0.).sum()/denom
    loss = -masked_mean(surrogate) - V4_ENTROPY*masked_mean(dist.entropy())
    return loss, masked_mean(kl), masked_mean(((ratio-1).abs()>.2).float()), count


def optimize(model, graph, opt, batches, args, lr):
    if not batches:
        return [0., 0., 0.], 0
    columns = [torch.from_numpy(np.concatenate(a)).to("cuda") for a in zip(*batches)]
    x,e,raw,old = columns[:4]
    adv = columns[-1]
    v4 = isinstance(model,PolicyV4)
    if v4:
        old_mean,old_sd,mask = columns[4:7]
    else:
        adv = ((adv - adv.mean())/(adv.std(unbiased=False)+1e-5)).clamp(-5,5)
    opt.param_groups[0]["lr"] = lr
    metrics = []
    sizes = [len(batch[-1]) for batch in batches]
    offsets = np.cumsum([0] + sizes[:-1])
    chunks = min(min(sizes), math.ceil(len(adv) / args.batch))
    for _ in range(args.epochs):
        epoch = []
        # Every minibatch contains data from every non-degenerate regime.
        strata = [(torch.randperm(n, device="cuda") + int(start)).tensor_split(chunks)
                  for n, start in zip(sizes, offsets)]
        for subsets in zip(*strata):
            ix = torch.cat(subsets)
            mu, auxiliary = model(x[ix],e[ix],graph)
            if v4:
                dist = model.marginal(mu,auxiliary,len(graph[3]))
                loss,kl,clip,count = masked_terms(dist,raw[ix],old[ix],old_mean[ix],old_sd[ix],mask[ix],adv[ix])
                if count.item() == 0:
                    continue
            else:
                dist = model.distribution(mu,len(graph[3]))
                dim_delta = dist.log_prob(raw[ix]) - old[ix]
                ratio = dim_delta.exp()
                adv_col = adv[ix].unsqueeze(-1)
                objective = torch.minimum(ratio*adv_col, ratio.clamp(.8,1.2)*adv_col).mean()
                loss = -objective - ENTROPY_COEF*dist.entropy().mean()
                kl = (dim_delta.expm1() - dim_delta).mean()
                clip = ((ratio-1).abs()>.2).float().mean()
                count = loss.new_ones(())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            opt.step()
            epoch.append(torch.stack((loss.detach(), kl.detach(),clip.detach(),count)))
        metrics.extend(epoch)
        if not epoch:
            break
        values = torch.stack(epoch)
        if ((values[:,1]*values[:,3]).sum()/values[:,3].sum()).item() > (V4_KL if v4 else KL_LIMIT):
            break
    if not metrics:
        return [0.,0.,0.],len(adv)
    values = torch.stack(metrics)
    return (values[:,:3]*values[:,3:]).sum(0).div(values[:,3].sum()).tolist(), len(adv)
