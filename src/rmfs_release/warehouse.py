"""Python/NumPy interface to the C++17 lifelong RMFS warehouse simulator."""
from __future__ import annotations
import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
import numpy as np

MAPS = ("W-Medium", "W-Narrow", "W-Asym", "W-Large-8Z", "W-XL-12Z",
        "W-RMFS-6Z", "W-RMFS-Narrow", "W-RMFS-8Z", "W-RMFS-12Z", "W-Kiva-Asym")
PLANNERS = ("PIBT", "TG-PIBT", "RHCR-PP")
REGIMES = ("R1-Steady", "R2-SingleSurge", "R3-HotspotShift", "R4-RotatingWaves",
           "R5-CorrelatedCorridor", "R6-HeteroSurge")
METHODS = ("Imm+Greedy", "Imm+FlowTA", "CONWIP+FlowTA", "ZoneCap+FlowTA",
           "DAD-theta+FlowTA", "Backpressure+FlowTA", "External+FlowTA")
NODE_FEATURES = ("rho", "stall", "opposing", "incoming_1_10", "incoming_11_25", "incoming_26_50",
                 "freeing_1_10", "freeing_11_25", "freeing_26_50", "pending", "arrival_momentum",
                 "pending_mean_age", "pending_max_age", "active", "idle_nearby", "light_demand_supply",
                 "heavy_demand_supply", "light_idle_nearby", "heavy_idle_nearby", "physical_committed", "wip",
                 "anchored_fraction", "mean_remaining_service")
EDGE_FEATURES = ("forward_flow", "reverse_flow", "opposing", "capacity")
CAUSAL_DEMAND_FEATURES = ("bank_pending_demand", "bank_active_demand", "heavy_wip_share",
                          "heavy_pending_share", "other_zones_pending", "other_zones_wip",
                          "other_busy_zones_fraction", "idle_fleet_fraction", "idle_heavy_fraction")
TRACE = ("tick", "arrived", "delivered", "attempts", "stalls", "zone_physical_committed",
         "zone_stalls", "zone_attempts", "active", "pending")
SERVICE_TRACE = TRACE + ("zone_robots", "zone_anchored", "zone_committed_after")
ORDER_COLUMNS = ("id", "pickup", "dropoff", "arrival", "class", "zone")
EVENT_COLUMNS = ("release", "assignment", "pickup", "delivery", "robot")

I, F, D, P = C.c_int, C.c_float, C.c_double, C.c_void_p
IP, FP, DP = C.POINTER(I), C.POINTER(F), C.POINTER(D)
_dll = "libwarehouse_replay.so" if os.getenv("RMFS_REPLAY") == "1" else "libwarehouse_rmfs.so"
lib = C.CDLL(str(Path(__file__).resolve().with_name(_dll)))
for _name, _args, _ret in [
    ("wh_error", [], C.c_char_p), ("wh_map", [I, I, IP, I], I),
    ("wh_create", [I, I, I, I, I, IP, I], P), ("wh_destroy", [P], None),
    ("wh_step", [P, I, D, IP, FP], I), ("wh_obs", [P, I, FP, I], I),
    ("wh_state", [P, I, IP, I], I), ("wh_run", [P, I, D, I, I, DP], I),
    ("wh_create_v2", [I, I, I, I, I, IP, I, I, I], P),
    ("wh_run_v2", [P, I, D, I, I, DP], I),
    ("wh_run_zones", [P, I, D, I, I, DP], I),
    ("wh_target_epoch", [P, IP, FP, I, F, F, I, IP], I),
    ("wh_target_epoch_opts", [P, IP, FP, I, F, F, I, I, IP], I),
    ("v2_resources", [P, IP, I], I), ("v2_dwell", [P, I, I], I),
    ("v2_config", [P, I, I, I, F, F, F], I),
]:
    _fn = getattr(lib, _name)
    _fn.argtypes, _fn.restype = _args, _ret


def check(value):
    if value == -1:
        raise RuntimeError(lib.wh_error().decode())
    return value


@lru_cache(maxsize=len(MAPS))
def map_info(layout="W-Medium"):
    idx = MAPS.index(layout)
    def read(key):
        size = check(lib.wh_map(idx, key, None, 0))
        a = np.empty(size, dtype=np.int32)
        check(lib.wh_map(idx, key, a.ctypes.data_as(IP), size))
        a.setflags(write=False)
        return a
    width, height, count, zones, nodes, edges = map(int, read(0))
    grid, cell_node, wall_owner = read(1).reshape(height, width), read(2), read(8).reshape(height, width)
    macro_grid = wall_owner.copy()
    macro_grid[grid>=0] = cell_node[grid[grid>=0]]
    macro_grid.setflags(write=False)
    return dict(width=width, height=height, cells=count, zones=zones, nodes=nodes, edge_count=edges,
                grid=grid, macro_grid=macro_grid, cell_node=cell_node, node_type=read(3),
                node_capacity=read(4), parking=read(5), stations=read(6), edges=read(7).reshape(-1, 4),
                wall_owner=wall_owner)


def regime_end(regime, horizon):
    """First tick following the last external demand shock. Steady has no such event."""
    return None if regime == REGIMES[0] else (3 * horizon + 3) // 4


def check_stage2_seed(layout, seed):
    if not isinstance(seed, (int, np.integer)) or not (0 <= seed <= 10003):
        raise ValueError("seed outside training and validation allowlist")
    if seed < 10000 and layout != "W-RMFS-6Z":
        raise ValueError("training is restricted to 6Z")


def generate_stream(layout, regime, seed, horizon=600, demand_scale=1.0, saturated=False,
                    arrival_rates=None):
    """Independent of fleet, planner, release rule and controller RNG. Poisson arrivals per tick."""
    check_stage2_seed(layout, seed)
    m = map_info(layout)
    rid = REGIMES.index(regime)
    if horizon < 1 or not np.isfinite(demand_scale) or demand_scale < 0:
        raise ValueError("invalid horizon or arrival scale")
    if arrival_rates is not None:
        if len(arrival_rates) != 2 or not all(np.isfinite(a) and a >= 0 for a in arrival_rates):
            raise ValueError("arrival_rates requires nonnegative background and surge rates")
    rng = np.random.Generator(np.random.PCG64(seed))
    picks = [np.flatnonzero(m["cell_node"] == z) for z in range(m["zones"])]
    station = m["stations"]
    banks = m["cell_node"][station]
    coupled = station[banks == banks[0]]
    nz = m["zones"]
    result = []
    for t in range(horizon):
        phase = t / horizon
        shock = 0.2 <= phase < 0.75 and rid != 0
        rate = (0.8 if rid == 0 else 0.55) if not shock else (2.4 if rid != 5 else 1.85)
        if arrival_rates is not None: rate = arrival_rates[int(shock)]
        count = int(rng.poisson(rate * demand_scale)) if not saturated else 4
        for _ in range(count):
            z = int(rng.integers(nz))
            focus = shock and rng.random() < 0.85
            if focus:
                progress = (phase - 0.2) / 0.55
                if rid == 1: z = 0
                if rid in (2, 5): z = (0, nz-1, nz//2)[min(2, int(3*progress))]
                if rid == 3: z = (int(8*progress) + int(rng.random() < 0.2)) % nz
                if rid == 4: z = int(rng.integers(2))
            if saturated: z = 0
            heavy = rid == 5 and rng.random() < (0.48 if shock else 0.2)
            drop = rng.choice(coupled if focus and rid == 4 else station)
            result.append((len(result), rng.choice(picks[z]), drop, t, int(heavy), z))
    return np.array(result, dtype=np.int32).reshape(-1, 6)


class Simulation:
    def __init__(self, layout="W-Medium", fleet=100, planner="PIBT", seed=0, regime="R3-HotspotShift",
                 horizon=600, orders=None, heterogeneous=None, demand_scale=1.0,
                 pick_dwell=0, drop_dwell=0):
        check_stage2_seed(layout, seed)
        self.layout, self.fleet, self.map = layout, fleet, map_info(layout)
        if orders is None:
            orders = generate_stream(layout, regime, seed, horizon, demand_scale)
        raw = np.asarray(orders)
        if raw.ndim != 2 or raw.shape[1] != 6 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("orders must be an integer [K,6] matrix")
        if raw.size and (raw.min() < 0 or raw.max() > np.iinfo(np.int32).max):
            raise ValueError("order values out of range")
        self.orders = np.array(raw, dtype=np.int32, order="C", copy=True)
        self.orders.setflags(write=False)
        if heterogeneous is None:
            heterogeneous = regime == REGIMES[5]
        for dwell in (pick_dwell, drop_dwell):
            if not isinstance(dwell, (int, np.integer)) or not 0 <= dwell <= np.iinfo(np.int32).max:
                raise ValueError("service dwell must be a nonnegative int32")
        self._ptr = lib.wh_create_v2(MAPS.index(layout), fleet, PLANNERS.index(planner), seed,
                                     heterogeneous, self.orders.ctypes.data_as(IP), len(self.orders),
                                     pick_dwell, drop_dwell)
        if not self._ptr:
            raise ValueError(lib.wh_error().decode())

    def close(self):
        if getattr(self, "_ptr", None):
            lib.wh_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    @property
    def handle(self):
        if not self._ptr:
            raise RuntimeError("simulation is closed")
        return self._ptr

    def step(self, method="Imm+FlowTA", param=1.0, quotas=None, prices=None):
        mode = METHODS.index(method)
        qptr = pptr = None
        if quotas is not None:
            a = np.asarray(quotas)
            if a.shape != (self.map["zones"],) or not np.issubdtype(a.dtype, np.integer) or np.any(a < 0) or np.any(a > 2**31-1):
                raise ValueError("one nonnegative integer quota per storage zone required")
            q = np.ascontiguousarray(a, dtype=np.int32)
            qptr = q.ctypes.data_as(IP)
        if mode == 6 and qptr is None:
            raise ValueError("external controller requires quotas")
        if prices is not None:
            p = np.ascontiguousarray(prices, dtype=np.float32)
            if p.shape != (self.map["nodes"],):
                raise ValueError("one price per macro node required")
            pptr = p.ctypes.data_as(FP)
        return check(lib.wh_step(self.handle, mode, param, qptr, pptr))

    def target_epoch(self, target_wip, prices, ticks=5, age_guard_W=0, age_weight=.55,
                     class_penalty=24., use_freeing=True):
        """Hold spatial targets for ticks steps. Returns [Q_before, arrived_after, delivered_after]."""
        cap = np.asarray(target_wip)
        if (cap.shape != (self.map["zones"],) or not np.issubdtype(cap.dtype, np.integer)
                or (cap < 0).any() or (cap > 2**31-1).any()):
            raise ValueError("one nonnegative int32 target per zone required")
        for value, lo, hi in ((ticks, 1, 1000), (age_guard_W, 0, 2**31-1)):
            if not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
                raise ValueError("invalid epoch length or age guard")
        cap = np.ascontiguousarray(cap, dtype=np.int32)
        psi = np.ascontiguousarray(prices, dtype=np.float32)
        if psi.shape != (self.map["nodes"],):
            raise ValueError("one shadow price per node required")
        trace = np.empty((ticks, 3), dtype=np.int32)
        check(lib.wh_target_epoch_opts(self.handle, cap.ctypes.data_as(IP), psi.ctypes.data_as(FP),
                                       age_guard_W, age_weight, class_penalty, bool(use_freeing),
                                       ticks, trace.ctypes.data_as(IP)))
        return trace

    def resources(self, alpha=1.0):
        """Snapshot after ingest at current tick. Pipeline counts distinct physical robots."""
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0,1]")
        m = self.map
        raw = np.empty(1 + 4*m["nodes"], np.int32)
        check(lib.v2_resources(self.handle, raw.ctypes.data_as(IP), raw.size))
        pick, pre, loaded, pipe = raw[1:].reshape(4, m["nodes"])
        banks = np.unique(m["cell_node"][m["stations"]])
        return dict(global_active=int(raw[0]), pick_wip=pick[:m["zones"]], bank_nodes=banks,
                    bank_pre=pre[banks], bank_loaded=loaded[banks], bank_wip=loaded[banks]+alpha*pre[banks],
                    phys_pipe_zone=pipe[:m["zones"]], phys_pipe_bank=pipe[banks])

    def set_station_dwell(self, bank_id, ticks):
        """Set the service duration sampled at entry. -1 restores the default."""
        banks = np.unique(self.map["cell_node"][self.map["stations"]])
        if not isinstance(bank_id, (int,np.integer)) or not 0 <= bank_id < len(banks):
            raise ValueError("invalid station bank")
        if not isinstance(ticks, (int,np.integer)) or not -1 <= ticks < 2**31:
            raise ValueError("invalid station dwell")
        check(lib.v2_dwell(self.handle, int(banks[bank_id]), int(ticks)))

    def causal_demand(self):
        """Normalized current demand and idle fleet, without advancing physical time."""
        values = np.empty((self.map["nodes"], len(CAUSAL_DEMAND_FEATURES)), np.float32)
        check(lib.wh_obs(self.handle, 4, values.ctypes.data_as(FP), values.size))
        return values

    def short_arrivals(self):
        rates = np.empty(self.map["nodes"], np.float32)
        check(lib.wh_obs(self.handle, 3, rates.ctypes.data_as(FP), rates.size))
        return rates

    def observe(self):
        arrays = []
        for key, shape in enumerate([(self.map["nodes"], len(NODE_FEATURES)),
                                     (self.map["edge_count"], len(EDGE_FEATURES))]):
            a = np.empty(shape, np.float32)
            check(lib.wh_obs(self.handle, 2 if key == 0 else 1, a.ctypes.data_as(FP), a.size))
            arrays.append(a)
        return tuple(arrays)

    def state(self, name):
        fields = ("events", "robots", "clock", "dwell_rem")
        key = fields.index(name)
        shape = ((len(self.orders), 5), (self.fleet, 5), (3,), (self.fleet,))[key]
        a = np.empty(shape, np.int32)
        check(lib.wh_state(self.handle, key, a.ctypes.data_as(IP), a.size))
        return a

    def run(self, ticks, method="Imm+FlowTA", param=1.0, zone=0, service_trace=False):
        if service_trace == "zones":
            width, fn = len(SERVICE_TRACE) + 2*self.map["zones"], lib.wh_run_zones
        else:
            fields, fn = (SERVICE_TRACE, lib.wh_run_v2) if service_trace else (TRACE, lib.wh_run)
            width = len(fields)
        a = np.empty((ticks, width), np.float64)
        check(fn(self.handle, METHODS.index(method), param, ticks, zone, a.ctypes.data_as(DP)))
        return a

