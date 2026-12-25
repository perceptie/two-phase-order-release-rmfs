"""Sharp conditional lower bound on unreleased orders at a fixed bank.

The relaxation retains the observed arrivals, pickups, deliveries and limits.
The comparison changes only the release counts, without recomputing motion.
"""
import json
import numpy as np
import pandas as pd
from order_phases import ROOT, verified_orders


def curve(times, cap, weight):
    """Return the release-maximizing path for the relaxed count process."""
    ticks=np.arange(len(cap))
    arr,rel,_,pck,dlv=[np.bincount(v,minlength=len(ticks)+1)[:-1] for v in times.T]
    B=(arr-dlv).cumsum()
    L=(pck-dlv).cumsum()
    R=(rel-dlv).cumsum()
    Q=B-R
    # Pickups stamped t precede the scan and must use earlier releases.
    assert np.all(times[:,1]<times[:,3])
    assert (R-rel>=L).all() and (Q>=0).all() and (L>=0).all()
    assert Q.sum()==(times[:,1]-times[:,0]).sum()
    # Integer numerator over 20. The last admitted order must pass a strict test.
    a=round(20*weight)
    assert weight in {1.,.35} and a in {7,20}
    C=L+(20*np.maximum(cap-L,0)+a-1)//a
    assert ((rel==0) | (20*L+a*(R-1-L)<20*cap)).all()
    q=0
    bound=np.empty_like(Q)
    for t in ticks:
        q=min(q+arr[t], max(0,B[t]-C[t]))
        bound[t]=q
    relaxed=B-bound
    x=np.diff(relaxed,prepend=0)+dlv
    assert (bound<=Q).all() and (x>=0).all()
    assert ((x==0) | (20*L+a*(relaxed-1-L)<20*cap)).all()
    assert (x<=np.r_[0,bound[:-1]]+arr).all()
    assert (relaxed-x>=L).all()
    return pd.DataFrame(dict(tick=ticks,arr=arr,release=rel,pick=pck,done=dlv,B=B,R=R,L=L,
                             Q=Q,limit=cap,bound=bound,relaxed_release=x))


def caps(signals, planner, seed, nominal):
    signal=signals.loc[planner,seed]
    assert np.array_equal(signal.tick,np.arange(len(signal)))
    duration=signal.dwell_seen.to_numpy(dtype=np.float32)
    factor=np.minimum(np.float32(1),np.float32(4)/np.maximum(np.float32(4),duration))
    return np.floor((np.float32(nominal)*factor).astype(float)+.5).astype(int).clip(min=4)


def first_conflict(times, limits, weight):
    """Attempt the reverse substitution on the common, observed time interval.

    Pickups at t need orders already released by t-1. If even the largest
    cumulative release count fails, the recorded pickup path is impossible.
    """
    horizon=min(len(limits),times[:,4].max())
    A,J,D=[np.cumsum(np.bincount(v,minlength=horizon)[:horizon])
           for v in times[:,[0,3,4]].T]
    a=round(20*weight)
    assert a in (7,20) and a/20==weight
    released=0
    for t in range(horizon):
        if J[t]>released:
            prior=J[t-1] if t else 0
            return dict(checked=t+1, conflict=t, available=released-prior, pickups=J[t]-prior)
        loaded=J[t]-D[t]
        slots=(20*max(limits[t]-loaded,0)+a-1)//a
        released=min(A[t],max(released,J[t]+slots))
    return dict(checked=horizon,conflict=-1,available=None,pickups=None)


def evaluate():
    signals=pd.read_csv(ROOT/"data/events/signals.csv.gz",float_precision="round_trip")
    assert not signals.duplicated(["planner","seed","tick"]).any()
    signals=signals.set_index(["planner","seed"]).sort_index()
    nominal=json.loads((ROOT/"data/calibration/calibration.json").read_text())
    params=nominal["layouts"]["W-RMFS-6Z"]["resource_anchors"]
    rows=[]
    for (p,seed,f,method),(home,dest,t,_,_) in verified_orders():
        if method not in {"Adaptive","Static"}:
            continue
        assert (home==dest).all()
        pickup_limit,k,weight=params[p]
        T=t[:,4].max()
        limit=np.full(T,k)
        if method=="Adaptive" and f=="F":
            limit=caps(signals,p,seed,k)
            assert len(limit)==T
        z=curve(t[home==0],limit,weight)
        out=dict(planner=p,seed=seed,regime=f,method=method,n=(home==0).sum(),
                 observed=z.Q.sum(),minimum=z.bound.sum(),slack=(z.Q-z.bound).sum(),
                 equal=(z.Q==z.bound).sum(),ticks=T)
        if method=="Static" and f=="F":
            reverse=first_conflict(t[home==0],caps(signals,p,seed,k),weight)
            out.update({"reverse_"+key:v for key,v in reverse.items()})
        if method=="Adaptive" and f=="F":
            # Holding service fixed, returning to the nominal limit can only
            # expand the feasible set. This comparison does not reroute robots.
            assert np.all(limit<=k)
            nominal_path=curve(t[home==0],np.full(T,k),weight)
            assert (nominal_path.bound<=z.bound).all()
            out["nominal_minimum"]=nominal_path.bound.sum()
            u=np.flatnonzero(limit<k)[0]
            h=z.R-z.release
            i=np.flatnonzero((z.tick>=u) & (z.release>0))[0]
            a=z.loc[u:i]
            d=a.done.cumsum()-a.done.iloc[0]
            y=a.pick.cumsum()-a.pick.iloc[0]
            K=a.limit.cummax()
            # The inherited stock decays as deliveries occur. Use the maximum
            # ceiling so far even for paths on which the threshold rises again.
            env=np.maximum(h[u]-d,np.ceil(K/weight))
            assert (a.R<=env).all()
            if out["slack"]>0:
                with np.load(ROOT/"data/events"/(p+".npz"),allow_pickle=False) as archive:
                    full=archive[f"{seed}_L2-StationDegradation_AdaptiveDwell-PhaseCap"]
                # Inspect the one period in the forty disrupted paths with slack.
                tick,=z.tick[z.Q!=z.bound]
                waiting=np.flatnonzero((home==0)&(t[:,0]<=tick)&(t[:,1]>tick))
                order,=waiting
                zone=full[order,5]
                in_zone=(full[:,5]==zone)
                pre=np.sum(in_zone & (t[:,1]<tick) & (t[:,3]>tick))
                earlier=np.flatnonzero(in_zone & (t[:,1]==tick))
                assert (earlier<order).all() and pre+len(earlier)==pickup_limit
                out.update(gap_tick=tick,gap_order=order,gap_zone=zone,gap_initial=pre,
                           gap_other_releases=len(earlier),gap_released=t[order,1])
            H=weight*h[u]+(1-weight)*z.L[u]
            before=H+(1-weight)*y-d
            np.testing.assert_allclose(before,weight*h.loc[u:i]+(1-weight)*a.L,rtol=0,atol=1e-10)
            scaled=round(20*weight)*h.loc[u:i]+(20-round(20*weight))*a.L
            open_ticks=a.tick[scaled<20*a.limit]
            assert len(open_ticks) and open_ticks.iloc[0]<=i
            out.update(cut=u,cap=limit[u],inherited=h[u],loaded=z.L[u],first=i,
                       first_feasible=open_ticks.iloc[0],constant=(limit[u:i+1]==limit[u]).all(),
                       completions=d.iloc[-1],picks=y.iloc[-1],max_loaded=a.L.max(),
                       arrivals=z.arr.iloc[u:i].sum(),closed=i-u,
                       pre_reopen=z.Q.iloc[u:i].sum(),floor_pre=z.bound.iloc[u:i].sum())
        rows.append(out)
    f=pd.DataFrame(rows)
    assert len(f)==160
    return f


def decompose(paths):
    """Record exactly how much each term contributes on matched slowdown runs."""
    groups=paths.loc[paths.regime=="F"].set_index(["planner","seed","method"]).sort_index()
    static,adaptive=[groups.xs(m,level="method") for m in ("Static","Adaptive")]
    assert len(static)==40 and static.n.equals(adaptive.n)
    nominal=adaptive.nominal_minimum.astype("int64")
    changes=pd.DataFrame(dict(orders=adaptive.n,
                       observed=adaptive.observed-static.observed,
                       threshold=adaptive.minimum-nominal,
                       path=nominal-static.minimum,
                       residual=adaptive.slack-static.slack))
    assert (changes.threshold>=0).all()
    np.testing.assert_array_equal(changes.observed,
                                  changes.threshold+changes.path+changes.residual)
    for c in ("observed","threshold","path","residual"):
        changes[c+"_per_order"]=changes[c]/changes.orders
    return changes.reset_index()


if __name__=="__main__":
    out=ROOT/"outputs/decisions"
    out.mkdir(exist_ok=True,parents=True)
    f=evaluate()
    f.to_csv(out/"queue_floor.csv",index=False)
    reverse=f.loc[f.reverse_checked.notna(),["planner","seed","reverse_checked","reverse_conflict",
                                              "reverse_available","reverse_pickups"]]
    assert len(reverse)==40
    print("Infeasible reversed substitutions",sum(reverse.reverse_conflict>=0),"of",len(reverse))
    print(reverse[reverse.seed==80000].to_string(index=False))
    decomp=decompose(f)
    decomp.to_csv(out/"waiting_components.csv",index=False)
    print("Adaptive minus Static at bank 0, ticks per order")
    print(decomp.groupby("planner")[[c for c in decomp if c.endswith("_per_order")]]
          .agg(["mean","min","max"]).round(6).to_string())
    f["mean_wait"]=f.observed/f.n
    f["mean_min"]=f.minimum/f.n
    f["mean_slack"]=f.slack/f.n
    print(f.groupby(["planner","regime","method"])[["mean_wait","mean_min","mean_slack"]].mean().round(5))
    for planner,q in f[f.cut.notna()].groupby("planner"):
        print(planner,"runs",len(q),"first feasible re-openings",sum(q["first"]==q.first_feasible),
              "constant limit",sum(q.constant),"exact paths",sum(q.observed==q.minimum),
              "observed order ticks",q.observed.sum(),"slack",q.slack.sum())
        print(q[["cut","inherited","closed","completions","arrivals","mean_slack"]].agg(
              ["min","median","max","mean"]).round(4).to_string())
        print("Equal-weighted order time bound share",q.mean_min.mean()/q.mean_wait.mean())
