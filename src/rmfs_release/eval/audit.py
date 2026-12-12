"""Independent tick-boundary checks with no access to planner internals."""
import numpy as np
from registry import MAIN, XL, KIVA, RH, SHORT, FAULT, RES, E2DW, E2RES
from episode import active_banks
from common import destinations


def audit_modes(run):
    first = {MAIN:80000, XL:80100, KIVA:80200}
    physics = run.planner == RH or (
        run.method == RES and run.model_seed == 731 and
        ((run.layout in (KIVA, XL) and run.regime == FAULT and run.seed == first[run.layout])
         or (run.layout == MAIN and run.regime == SHORT[5] and run.seed == 70000)))
    binding = (run.regime == FAULT and run.seed == first.get(run.layout)
               and (run.method,run.model_seed) in ((E2DW,0),(E2RES,731)))
    if run.method in ("Elastic3-AdaptiveDwell","JSQ-Bind") and run.seed in (80000,90200) and run.regime==FAULT:
        binding=True
    transfer=(run.layout in ("W-RMFS-Narrow","W-RMFS-8Z") and run.seed==70100 and run.regime==SHORT[-1] and run.method==RES and run.model_seed==731)
    management=(
        (run.seed==90000 and run.fleet_n in (80,240) and run.regime==FAULT and run.method==E2RES and run.model_seed==731)
        or (run.seed==90100 and run.fault_dwell==24 and run.fault_end==1200 and run.regime==FAULT and run.method=="AdaptiveDwell-PhaseCap")
        or (run.seed==90200 and run.p_hot==.85 and run.regime==FAULT and run.method=="Elastic3-AdaptiveDwell")
        or (run.seed==90300 and run.wave==300 and run.regime==SHORT[-1] and run.method=="Wave-Batch")
        or (run.seed==90300 and run.layout==XL and run.cap_mult in (.75,2.) and run.regime==SHORT[-1] and run.method=="AdaptiveDwell-PhaseCap")
    )
    if management and run.method in (E2RES,"Elastic3-AdaptiveDwell"):binding=True
    return physics or transfer or management, binding


def check_destinations(orders, drops, mapping, all_banks=False, three=False):
    nodes = mapping["cell_node"]
    stations = mapping["stations"]
    bank_nodes = active_banks(mapping)
    origin = nodes[orders[:,2]]
    final = nodes[drops]
    changed = orders[:,2] != drops
    assert np.array_equal(changed,origin != final)
    if changed.any():
        if three:
            # Independently recover walkable centroids, shortest paths and the two nearest banks.
            from collections import deque
            grid=mapping["grid"]
            y,x=np.where(grid>=0)
            ids=grid[y,x]
            centers={}
            for bank in bank_nodes:
                coords=np.argwhere(np.isin(grid,stations[nodes[stations]==bank])).mean(axis=0)
                cost=(y-coords[0])**2+(x-coords[1])**2
                c=ids[cost==cost.min()].min()
                centers[bank]=tuple(np.argwhere(grid==c)[0])
            for bank in np.unique(origin[changed]):
                start=centers[bank]
                dist={start:0}; queue=deque([start])
                while queue:
                    yy,xx=queue.popleft()
                    for y1,x1 in ((yy-1,xx),(yy+1,xx),(yy,xx-1),(yy,xx+1)):
                        if 0<=y1<grid.shape[0] and 0<=x1<grid.shape[1] and grid[y1,x1]>=0 and (y1,x1) not in dist:
                            dist[y1,x1]=dist[yy,xx]+1
                            queue.append((y1,x1))
                closest=sorted((dist[coord],b) for b,coord in centers.items() if b!=bank)[:2]
                assert np.isin(final[changed&(origin==bank)],[b for _,b in closest]).all()
        elif not all_banks:
            neighbor = {3:[1,2,1],6:[1,2,1,4,5,4],8:[1,2,3,2,5,6,7,6]}[len(bank_nodes)]
            backup = bank_nodes[np.asarray(neighbor)[np.searchsorted(bank_nodes,origin[changed])]]
            assert np.array_equal(backup,final[changed])
        for bank in np.unique(final[changed]):
            bank_stations = stations[nodes[stations] == bank]
            mask = changed & (final == bank)
            assert np.array_equal(drops[mask], bank_stations[orders[mask,0] % len(bank_stations)])
    return changed


class Auditor:
    def __init__(self, sim, orders, run, physics, binding):
        self.sim, self.orders, self.run = sim,orders,run
        self.physics, self.binding = physics,binding
        m = sim.map
        y,x = np.where(m["grid"] >= 0)
        self.xy = np.empty((m["cells"],2),np.int32)
        self.xy[m["grid"][y,x]] = np.column_stack((x,y))
        self.transitions = np.full(m["cells"],-1,np.int32)
        self.prev = sim.state("robots")
        self.rem = sim.state("dwell_rem")
        self.bank0 = active_banks(m)[0]
        self.held = self.heavy = self.short = self.long = self.bound = self.rebound = self.ticks = 0
        self.drop = orders[:,2].copy()
        self.committed = np.zeros(len(orders),bool)

    def tick(self,t):
        assert self.ticks == t
        self.ticks += 1
        if self.binding:
            dest = destinations(self.sim)
            release = self.sim.state("events")[:,0]
            now = release >= 0
            new = now & ~self.committed
            assert np.all(now[self.committed])
            assert np.array_equal(dest[self.committed],self.drop[self.committed])
            assert np.array_equal(dest[~now],self.orders[~now,2])
            if new.any():
                assert (release[new] == t).all()
                changed = check_destinations(self.orders[new],dest[new],self.sim.map,three=self.run.method=="Elastic3-AdaptiveDwell")
                self.rebound += int(changed.sum())
                self.bound += int(new.sum())
            self.committed, self.drop = now, dest
        if not self.physics:
            return
        cur, rem = self.sim.state("robots"), self.sim.state("dwell_rem")
        p,q = self.prev[:,0],cur[:,0]
        assert np.all((q >= 0) & (q < len(self.xy)))
        assert np.all(np.abs(self.xy[p]-self.xy[q]).sum(1) <= 1)
        assert len(np.unique(q)) == len(q)
        self.transitions.fill(-1)
        self.transitions[p] = q
        assert not np.any((p != q) & (self.transitions[q] == p))
        anchored = self.rem > 0
        heavy = (self.prev[:,1] == 1) & (t % 2 == 1)
        assert np.all(q[anchored|heavy] == p[anchored|heavy])
        assert np.all(p[anchored] == self.prev[anchored,3])
        assert np.all(self.prev[anchored,2] >= 0)
        assert np.all(rem[anchored] == self.rem[anchored]-1)
        new = ~anchored & (rem > 0)
        if new.any():
            oid = cur[new,2]
            assert np.all(oid >= 0) and np.all(q[new] == cur[new,3])
            drops = self.drop[oid]
            drop_service = q[new] == drops
            assert np.all(drop_service | (q[new] == self.orders[oid,1]))
            degraded = (drop_service & (self.run.regime == FAULT) & (self.run.fault_start <= t < self.run.fault_end)
                        & (self.sim.map["cell_node"][drops] == self.bank0))
            just_assigned = (~drop_service & (self.prev[new,2] < 0) & (p[new] == q[new]))
            expected = np.where(degraded,self.run.fault_dwell,4) - just_assigned
            assert np.array_equal(rem[new],expected), (self.run,t,rem[new],expected)
            self.long += int(degraded.sum())
            self.short += int(new.sum()-degraded.sum())
        self.held += int(anchored.sum())
        self.heavy += int(heavy.sum())
        self.prev,self.rem = cur,rem

    def receipt(self):
        return dict(physics_ticks=self.ticks if self.physics else 0,
                    robot_ticks=self.ticks*self.sim.fleet if self.physics else 0,
                    dwell_robot_ticks=self.held, heavy_odd_robot_ticks=self.heavy,
                    service4=self.short,service_fault=self.long,service16=self.long if self.run.fault_dwell==16 else 0,binding_ticks=self.ticks if self.binding else 0,
                    release_observations=self.bound,observed_rebinds=self.rebound)
