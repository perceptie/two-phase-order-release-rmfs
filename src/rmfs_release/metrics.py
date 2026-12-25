import numpy as np
from common import telemetry, active_banks

def measures(raw,bank0,nodes,end,tick,steady_start=200):
    arrival,release,pick,delivery = raw[:,3],raw[:,6],raw[:,8],raw[:,9]
    ok = delivery >= 0
    times = np.column_stack((arrival,raw[:,6:10]))
    assert np.all(np.diff(times[ok],axis=1)>=0)
    lag = delivery-arrival
    origin_bad = nodes[raw[:,2]] == bank0
    rebound = raw[:,2] != raw[:,11]
    def metric(mask, quantile=None):
        if not mask.any() or not ok[mask].all():
            return None
        return float(np.mean(lag[mask]) if quantile is None else np.percentile(lag[mask],quantile))
    windows = []
    for lo in range(0,end,300):
        hi = min(end,lo+300)
        def count(start,stop):
            a = np.clip(np.where(start<0,hi,start),lo,hi)
            b = np.clip(np.where(stop<0,hi,stop),lo,hi)
            return float((b-a).sum()/(hi-lo))
        windows.append([lo,hi,count(arrival,release),count(release,pick),count(pick,delivery)])
    peak = np.cumsum(np.bincount(arrival,minlength=tick+1)-np.bincount(delivery[ok],minlength=tick+1)).max()
    all_orders = np.ones(len(ok),bool)
    sla={}
    for deadline in (300,450,600):
        unknown=(~ok)&(tick-arrival<deadline)
        sla[f"otdr_{deadline}"]=None if unknown.any() else float(np.mean(ok&(lag<=deadline)))
        sla[f"tardiness_{deadline}"]=float(np.maximum(0,lag-deadline).mean()) if ok.all() else None
    return dict(**sla,p99_o2d=metric(all_orders,99),rebind_pct=float(100*rebound.mean()),
                bank0_rebind_pct=float(100*rebound[origin_bad].mean()) if origin_bad.any() else None,orders=len(raw),delivered=int(ok.sum()),unfinished=int((~ok).sum()),mean_o2d=metric(all_orders),
                p95_o2d=metric(all_orders,95),max_o2d=metric(all_orders,100),peak_backlog=int(peak),
                throughput=float(((delivery>=steady_start)&(delivery<end)).sum()/(end-steady_start)),
                bank0_o2d=metric(origin_bad),healthy_o2d=metric(~origin_bad),bank0_orders=int(origin_bad.sum()),
                rebounds=int(rebound.sum()),bank0_rebounds=int(rebound[origin_bad].sum()),
                drain_tick=int(delivery.max()) if ok.all() else None, windows=windows)


def utilization(sim,end,tick,steady_start=200):
    m=sim.map
    counts=telemetry(sim)
    names=("robot_move_ticks","robot_wait_ticks","robot_service_ticks","robot_idle_ticks",
           "station_busy_ticks_all","station_busy_ticks_bank0")
    assert counts[0,:4].sum()==sim.fleet*tick
    assert counts[1,:4].sum()==sim.fleet*(end-steady_start)
    station_nodes=m["cell_node"][m["stations"]]
    bank0=active_banks(m)[0]
    util={}
    for k,name in enumerate(names):
        util[name]=int(counts[0,k])
        util["steady_"+name]=int(counts[1,k])
        if k<4: util[name.replace("_ticks","_ratio")]=float(counts[1,k]/(sim.fleet*(end-steady_start)))
    util["station_util_mean"]=float(counts[1,4]/((end-steady_start)*len(station_nodes)))
    util["station_util_bank0"]=float(counts[1,5]/((end-steady_start)*np.count_nonzero(station_nodes==bank0)))
    assert 0<=util["station_util_bank0"]<=1 and 0<=util["station_util_mean"]<=1
    return util
