"""Decision-epoch state, admission/pricing projection and split-scoped streams."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import warehouse as wh

SEED_CONFIG = Path(__file__).resolve().parents[2] / "data/calibration/calibration.json"
MAIN = "W-RMFS-6Z"
TRANSFER = ("W-RMFS-Narrow", "W-RMFS-8Z")
EPOCH = 20
NODE_DIM = len(wh.NODE_FEATURES) + 3 + 4 + len(wh.CAUSAL_DEMAND_FEATURES) + 6
EDGE_DIM = len(wh.EDGE_FEATURES)


@dataclass(frozen=True)
class Config:
    use_pipeline: bool = True
    use_stall_fb: bool = True
    use_pricing: bool = True
    use_liveness: bool = True
    pricing_only: bool = False
    guard: int = 260
    psi_max: float = 6.0
    age_weight: float = .55
    class_penalty: float = 24.
    use_class_freeing: bool = True


@lru_cache
def calibration():
    return json.loads(SEED_CONFIG.read_text())["layouts"][MAIN]


def train_stream(layout, regime, seed):
    """Randomize rate, shock boundaries and hotspot coordinates before simulation."""
    if seed not in range(10000) or layout != MAIN or regime not in wh.REGIMES:
        raise ValueError("invalid training stream")
    rng = np.random.default_rng(seed)
    m = wh.map_info(layout)
    zcount = m["zones"]
    picks = [np.flatnonzero(m["cell_node"] == z) for z in range(zcount)]
    stations = m["stations"]
    banks = m["cell_node"][stations]
    perm = rng.permutation(zcount)
    rid = wh.REGIMES.index(regime)
    start = int(rng.integers(100, 141))
    end = int(rng.integers(415, 486)) if rid else 600
    breaks = np.array([rng.uniform(.27,.39), rng.uniform(.61,.73)])
    rates = np.array(calibration()["rates"][regime]) * rng.uniform(.85,1.15,2)
    # R5 keeps adjacent zones and a common station bank under spatial augmentation.
    cols = zcount // 2
    left = int(rng.integers(2))*cols + int(rng.integers(cols-1))
    bank = stations[banks == rng.choice(np.unique(banks))]
    rows = []
    for t in range(end):
        shock = rid != 0 and t >= start
        phase = (t-start)/(end-start)
        for _ in range(rng.poisson(rates[int(shock)])):
            z = int(rng.integers(zcount))
            focus = shock and rng.random() < .85
            if focus:
                if rid == 1:
                    z = perm[0]
                elif rid in (2,5):
                    z = perm[np.searchsorted(breaks, phase)]
                elif rid == 3:
                    z = (perm[0] + int(8*phase) + int(rng.random() < .2)) % zcount
                else:
                    z = left + int(rng.integers(2))
            heavy = rid == 5 and rng.random() < (.48 if shock else .2)
            rows.append((len(rows),rng.choice(picks[z]),rng.choice(bank if focus and rid==4 else stations),
                         t,int(heavy),z))
    return np.asarray(rows, dtype=np.int32).reshape(-1,6), end


def stream(split, layout, regime, seed):
    if split == "train" and 0 <= seed < 10000 and layout == MAIN:
        return train_stream(layout,regime,seed)
    if split != "tune" or seed not in range(10000,10004) or layout != MAIN or regime not in wh.REGIMES:
        raise ValueError(f"invalid training or validation stream: {split} {layout} {regime} {seed}")
    end = 600 if regime == wh.REGIMES[0] else 450
    orders = wh.generate_stream(layout,regime,seed,600,arrival_rates=calibration()["rates"][regime])
    return orders[orders[:,3] < end], end


class Episode:
    def __init__(self, split, layout, regime, seed, planner, cfg=Config(), fleet=160):
        self.orders, self.end = stream(split,layout,regime,seed)
        self.sim = wh.Simulation(layout,fleet,planner,seed,regime,orders=self.orders,pick_dwell=4,drop_dwell=4)
        m = self.sim.map
        self.cap = m["node_capacity"].astype(np.float32)
        self.types = np.eye(3,dtype=np.float32)[m["node_type"]]
        self.z = m["zones"]
        self.priced = np.flatnonzero(np.isin(m["node_type"], (0, 2)))
        self.upper = np.floor(3.5*self.cap[:self.z]).astype(np.int32)
        self.cfg, self.fleet = cfg, fleet
        self.limit = 6000
        self.tick = self.delivered = self.area = self.decisions = 0
        self.price = np.zeros(m["nodes"],dtype=np.float32)
        self.cap_sum = self.price_sum = self.scarcity_sum = 0.
        self.features()

    def features(self):
        x,e = self.sim.observe()
        z,k = self.z,self.cap
        self.pending = x[:z,9].copy()
        self.wip = x[:z,20].copy()
        unfinished = float(x[:z,9].sum() + x[:z,20].sum())
        # Prices are observable-load gated: without appreciable local demand
        # or unfinished work the native dispatch/guide costs remain exact.
        pressure = np.max((x[:z,9]+x[:z,20])/k[:z])
        self.price_gate = np.clip((pressure-2.)/.5,0.,1.)
        self.max_age = float(x[:z,12].max())
        self.scarcity = float(np.mean((x[:z,16]>0)&(x[:z,17]>0)&(x[:z,18]==0)))
        g = [self.fleet/k.sum(), unfinished/self.fleet, x[:z,9].sum()/self.fleet,
             x[:,19].sum()/self.fleet]
        # These are causal observations from the current physical tick.
        rates = self.sim.short_arrivals()
        rate_sum = .001 + rates.sum()
        pipeline = x[:,3:6].sum(axis=1)
        contrasts = np.column_stack((x[:,9] / (1 + x[:,9].sum()),
                                     x[:,20] / (1 + x[:,20].sum()),
                                     rates / rate_sum, x[:,10] / rate_sum,
                                     x[:,0] - x[:z,0].mean(),
                                     pipeline / (1 + pipeline.sum())))
        if not self.cfg.use_pipeline:
            contrasts[:,5] = 0
        x[:,3:10] /= k[:,None]
        x[:,11:13] /= 180
        x[:,13:15] /= k[:,None]
        x[:,15:17] = np.log1p(x[:,15:17])
        x[:,17:21] /= k[:,None]
        x[:,22] /= 4
        if not self.cfg.use_pipeline:
            x[:,3:9] = 0
        if not self.cfg.use_stall_fb:
            x[:,1:3] = x[:,21:23] = 0
            e[:,2] = 0
        e[:,:2] /= e[:,3:4]
        e[:,3] /= max(1.,e[:,3].max())
        context = np.broadcast_to(np.asarray(g,np.float32),(len(x),len(g)))
        self.obs = (np.concatenate((x,self.types,context,self.sim.causal_demand(),contrasts),axis=1),e)
        return self.obs

    def controls(self, cap_action, price_action):
        cfg = self.cfg
        if cap_action.shape != (self.z,) or price_action.shape != self.priced.shape:
            raise ValueError("incorrect compact action dimensions")
        caps = np.rint(4 + cap_action*(self.upper-4)).astype(np.int32)
        if cfg.pricing_only:
            caps.fill(2**30)
        price = np.zeros_like(self.price)
        if cfg.use_pricing:
            price[self.priced] = price_action * (cfg.psi_max * self.price_gate)
        return caps, price

    def activity_mask(self, caps):
        cap_mask = (self.pending > 0) | (self.wip + self.pending >= .75*caps)
        price_mask = np.full(self.priced.shape,self.price_gate > 0 and self.cfg.use_pricing)
        return np.concatenate((cap_mask & (not self.cfg.pricing_only),price_mask))

    def step(self, cap_action, price_action, record_activity=False):
        cfg = self.cfg
        caps, price = self.controls(cap_action,price_action)
        if record_activity:
            self.last_active = self.activity_mask(caps)
        guard = cfg.guard if cfg.use_liveness else 10**9
        trace = self.sim.target_epoch(caps,price,EPOCH,guard,cfg.age_weight,cfg.class_penalty,
                                      cfg.use_class_freeing and cfg.use_pipeline)
        area = int(trace[:,0].sum())
        new = int(trace[-1,2])-self.delivered
        self.delivered += new
        self.tick += len(trace)
        self.area += area
        self.price = price
        self.cap_sum += float(caps.mean())
        self.price_sum += float(price[self.priced].mean())
        self.scarcity_sum += self.scarcity
        self.decisions += 1
        obs = self.features()
        remaining = int(trace[-1,1])-self.delivered
        drained = self.tick >= self.end and remaining == 0
        done = drained or self.tick >= self.limit
        reward = -area/(EPOCH*self.fleet) + .025*new/EPOCH
        if done and not drained:
            reward -= 40*remaining/self.fleet
        return obs, float(reward), done

    def close(self):
        self.sim.close()
