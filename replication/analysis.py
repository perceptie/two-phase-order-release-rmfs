"""Reproduce the article's additional post hoc analyses from archived runs.
No simulation, learned policy inference, parameter fitting or model selection.
Run with Python 3.12, NumPy 1.26.4, pandas 2.2.3 and assertions enabled.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

F = "L2-StationDegradation"
N = "L2-HealthyCounterfactual"
AD = "AdaptiveDwell-PhaseCap"
TWO = "Elastic2-AdaptiveDwell"
STATIC = "PhaseCap"
LEARN = "FlowGate-ResMP"
LEARN2 = "Elastic2-ResMP"
RULES = [AD,TWO,"Elastic3-AdaptiveDwell","ElasticAll-AdaptiveDwell"]
PLANNERS = ("PIBT","TG-PIBT")
DIR = Path(__file__).resolve().parent

def digest(x):
    return sha256(x.tobytes(order="C")).hexdigest()

def station_map(root):
    mesh = json.loads((root/"figures/src/map_6z_geom.json").read_text())
    walk = [c for c in mesh["cells"] if c["kind"]!="rack"]
    stations = [(i,c) for i,c in enumerate(walk) if c["kind"]=="station"]
    nodes = sorted({c["node"] for _,c in stations})
    out = np.full(len(walk),-1)
    for i,c in stations:
        out[i] = nodes.index(c["node"])
    assert len(nodes)==6 and len(stations)==12
    assert len({c["y"] for i,c in stations})==2
    for i,c in stations:
        assert (out[i]//3 == 0)==(c["y"]==min(z["y"] for _,z in stations))
    return out

def load_inputs(root):
    data = root/"data"
    locked,sens = [pd.read_csv(data/name/"per_run.csv.gz") for name in ["locked","sensitivity"]]
    assert (len(locked),len(sens))==(24767,16620)
    for part in (locked,sens):
        assert (part.delivered==part.orders).all() and part.unfinished.eq(0).all()
    executed,tail = (sum(int((v(d)*d.fleet).sum()) for d in (locked,sens))
                     for v in (lambda d:d.ticks,lambda d:d.ticks-d.drain_tick))
    print("Executed robot-ticks, through clearance, block tails",executed,executed-tail,tail)
    return locked,sens,station_map(root)

def phase_records(root,locked,banks):
    rows = locked[(locked.layout=="W-RMFS-6Z") & locked.suites.str.contains("T3") &
                  locked.planner.isin(PLANNERS) & locked.regime.isin([F,N]) &
                  locked.method.isin([STATIC,AD,TWO,"ZoneCap"])]
    events = {}
    for planner in PLANNERS:
        with np.load(root/"data/events"/(planner+".npz"), allow_pickle=False) as pack:
            for rec in rows[rows.planner==planner].itertuples():
                a = pack[f"{rec.seed}_{rec.regime}_{rec.method}"]
                assert a.shape==(rec.orders,12) and digest(a)==rec.raw_sha256
                assert digest(a[:,:6])==rec.stream_sha256
                assert digest(a[:,6:11])==rec.event_sha256 and digest(a[:,11])==rec.destination_sha256
                home = banks[a[:,2]]
                dest = banks[a[:,11]]
                assert min(home)>=0 and min(dest)>=0 and sum(home!=dest)==rec.rebounds
                assert np.all(np.diff(a[:,[3,6,7,8,9]],axis=1)>=0)
                events[planner,rec.seed,rec.regime,rec.method]=(a,home,dest)
    assert len(events)==320 and sum(len(v[0]) for v in events.values())==488496
    return events

def local_service(events):
    print("\nTwo minus Adaptive by primary bank, ticks per order. Negative means faster.")
    for planner in PLANNERS:
        for window in [False,True]:
            rows,nrows = [],[]
            for seed in range(80000,80020):
                a,home,_=events[planner,seed,F,AD]
                b,_,dest=events[planner,seed,F,TWO]
                assert np.array_equal(a[:,:6],b[:,:6])
                assert np.all((dest==home)|(dest==np.array([1,2,1,4,5,4])[home]))
                include=(a[:,3]>=200)&(a[:,3]<700) if window else np.ones(len(a),bool)
                masks=[include&(home==j) for j in range(6)]+[include&(home>0)]
                assert all(m.any() for m in masks)
                rows.append([(b[m,9]-a[m,9]).mean() for m in masks])
                nrows.append([m.sum() for m in masks])
            delta = np.array(rows)
            worst = np.unravel_index(delta[:,1:6].argmax(),(20,5))
            print(planner,"[200,700)" if window else "whole shift")
            print("  Bank 0 through 5 and pooled 1 to 5. Orders",np.sum(nrows,axis=0).tolist())
            print("  Mean differences",delta.mean(0).round(8).tolist())
            print("  Streams improved",(delta<0).sum(0).tolist())
            print("  Streams with any loss in banks 1 to 5",np.sum((delta[:,1:6]>0).any(axis=1)))
            print("  Largest single-bank increase at a normal bank",80000+worst[0],worst[1]+1,
                  nrows[worst[0]][worst[1]+1],round(delta[worst[0],worst[1]+1],6))

def cohorts(events):
    """Full shifts and the smaller sample defined by arrival time, never by completion time."""
    print("\nPrimary-bank cohorts. Two minus Adaptive, equal shifts, negative is faster.")
    for p in PLANNERS:
        before = []
        rows = []
        timing,adjustments=[],[]
        late,stable=0,0
        global_peaks=[]
        full_shift,exposure=[],[]
        shorter,later,both=0,0,0
        for seed in range(80000,80020):
            a, home, _ = events[p,seed,F,AD]
            t, _, dest = events[p,seed,F,TWO]
            n = events[p,seed,N,AD][0]
            u = events[p,seed,N,TWO][0]
            assert np.array_equal(a[:,0],np.arange(len(a)))
            for x in (t,n,u):
                assert np.array_equal(x[:,:6],a[:,:6])
            moved = (home==0) & (dest!=home)
            assert np.all(dest[moved]==1)
            pending = lambda x: ((home==0)&(x[:,3]<=200)&(x[:,9]>200)).sum()
            before.append([moved.sum(), (moved & (t[:,6]<200)).sum(), pending(a), pending(t)])
            diff = t[:,9] - a[:,9]
            healthy = u[:,9] - n[:,9]
            # Bank 0 and its complement retain their original destinations as labels.
            # Use all arrivals in a shift, subtract normal service on the same stream.
            primary_elsewhere=home>0
            full_shift.append([v[primary_elsewhere].mean() for v in (diff,healthy,diff-healthy)])
            occupancy=np.bincount(t[:,6],minlength=t[:,9].max()+1)-np.bincount(t[:,9])
            admitted=occupancy.cumsum()
            exposure.append((admitted.max(),np.sum(admitted>144)))
            window = (a[:,3]>=200) & (a[:,3]<700)
            other = window & (home>0)
            next_bank = window & (home==1)
            remaining = window & (home>1)
            assert (other == (next_bank | remaining)).all()
            changes = [diff[window & (home==i)].mean() for i in range(1,6)]
            static=events[p,seed,F,STATIC][0]
            freed=(home==0)&((a[:,9]-a[:,7])<(static[:,9]-static[:,7]))
            slower=(home==0)&(a[:,9]>static[:,9])
            shorter+=int(freed.sum())
            later+=int(slower.sum())
            both+=int((freed&slower).sum())
            delayed=(home==0)&(a[:,6]>static[:,6])
            late+=int(delayed.sum())
            stable+=int(np.sum(delayed&(a[:,7]<=static[:,7])))
            count=np.bincount(a[:,6],minlength=a[:,9].max()+1)-np.bincount(a[:,9])
            active=count.cumsum()
            global_peaks.append(active.max())
            if p=="PIBT" and seed==80006:
                print(" PIBT 80006, released and unfinished at 1176",active[1176])
            group=home>1
            periods=[a[:,3]<200,window,a[:,3]>=700]
            times=[diff[group & y].sum()/group.sum() for y in periods]
            np.testing.assert_allclose(sum(times),diff[group].mean(),atol=1e-11,rtol=0)
            timing.append(times)
            adjustments.append([np.sum(next_bank&(dest==2)),(t[next_bank,6]-a[next_bank,6]).mean(),
                                (diff[next_bank]-healthy[next_bank]).mean(),
                                (diff[remaining]-(t[remaining,7]-a[remaining,7])).mean()])
            rows.append([next_bank.sum(), remaining.sum(), diff[next_bank].mean(),
                         diff[remaining].mean(), diff[other].mean(), healthy[other].mean(),
                         diff[next_bank].sum()/other.sum(), diff[remaining].sum()/other.sum(),
                         np.mean(changes), diff[home>1].mean(), all(d>0 for d in changes[1:])])
        x = np.array(rows)
        totals = np.array(before)
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x[:,4], x[:,6]+x[:,7], rtol=1e-13, atol=1e-13)
        print(p, "bank 0 transfers, released before 200",totals[:,:2].sum(0).tolist(),
              "mean backlog at 200 before scan",totals[:,2:].mean(0).tolist())
        shifted=np.asarray(full_shift)
        print(" Full-shift change in banks 1-5, F, N, F minus N",
              shifted.mean(0).round(7).tolist(),"shifts with positive changes",
              (shifted>0).sum(0).tolist(),"range of F minus N",
              np.round([shifted[:,2].min(),shifted[:,2].max()],7).tolist())
        outstanding=np.asarray(exposure)
        print(" Two outstanding releases compared with the global benchmark of 144,",
              "peak",outstanding[:,0].max(),"shifts above",sum(outstanding[:,1]>0),
              "ticks above",outstanding[:,1].sum())
        print(" Bank 0, Adaptive vs Static. Less robot time, later delivery, both",shorter,later,both)
        print(" Window orders for 1 and 2-5",x[:,:2].sum(0).astype(int).tolist())
        print(" Window changes for 1, 2-5, 1-5, normal 1-5",x[:,2:6].mean(0).round(6).tolist())
        print(" Contributions to 1-5, equal-bank 1-5 change, whole shift 2-5",
              x[:,6:10].mean(0).round(6).tolist())
        print(" Shifts with loss for pooled 2-5, all four separately, gain for pooled 1-5",
              sum(x[:,3]>0),int(x[:,10].sum()),sum(x[:,4]<0))
        print(" Window change in the slowdown increment, 1-5",round((x[:,4]-x[:,5]).mean(),6))
        print(" Banks 2-5 contributions per full-shift order in those banks, by arrival window",
              np.mean(timing,axis=0).round(7).tolist(),"post-window gains",int(sum(np.array(timing)[:,2]<0)))
        print(" Window bank 1 transfers to 2, release change, extra-delay change, banks 2-5 robot time",
              np.mean(adjustments,axis=0).round(7).tolist())
        print(" Adaptive vs Static. Bank 0 later releases and those assigned no later",late,stable)
        print(" Adaptive min/max peak outstanding releases",min(global_peaks),max(global_peaks))


def fleet_window(a,home):
    """Proposition 1 with the start shifted to tick 200. Right endpoint is 700."""
    ts=np.arange(200,700)
    def counts(mask,col,shift=0):
        return np.searchsorted(np.sort(a[mask,col]),ts+shift,side="right")
    f,other=home==0,home!=0
    # Before the scan at tick s, assigned orders started by s-1.
    Af,Df,Sf = counts(f,3),counts(f,9),counts(f,7,-1)
    Qf_Uf = Af-Sf
    M = np.r_[0,2*(1+np.arange(1,500)//16)]
    assert np.all(Df-Df[0]<=M)
    m = np.maximum(0,Af-Df[0]-M-Qf_Uf)
    assert np.all(m<=counts(f,7)-Df)
    Ah,Dh,Sh = counts(other,3),counts(other,9),counts(other,7)
    i0 = counts(other,7,-1)[0]-Dh[0]
    assert (a[other,9]-a[other,7]).min()>=8
    n = 160-m
    u = i0+np.r_[0,np.cumsum(n[:-1])]//8
    bound = np.maximum(0,Ah-Dh[0]-u-n)
    actual = Ah-Sh
    assert np.all((Dh-Dh[0]<=u)&(actual>=bound))
    return int(bound.sum()), int(actual.sum())

def history_checks(root,events):
    signals=pd.read_csv(root/"data/events/signals.csv.gz").set_index(["planner","seed"]).sort_index()
    assert len(signals)==58056
    print("\nProposition 1 over [200,700), then Theorem 3 through clearance")
    tests=[]
    for planner in PLANNERS:
        base,weight=(48,20) if planner=="PIBT" else (24,7)
        early=0
        pieces, shortages, open_scans, bank_gaps = [], [], [], []
        for rule in ["ZoneCap",STATIC,AD]:
            group = []
            for seed in range(80000,80020):
                a,home,dest=events[planner,seed,F,rule]
                assert np.array_equal(home,dest)
                tests.append(fleet_window(a,home))
                if rule=="ZoneCap":
                    continue
                tt=a[home==0]
                length=a[:,9].max()
                limit=np.full(length,base)
                if rule==AD:
                    sig=signals.loc[planner,seed]["dwell_seen"].to_numpy(dtype=np.float32)
                    assert len(sig)==length
                    ratio = np.minimum(np.float32(1),np.float32(4)/np.maximum(np.float32(4),sig))
                    limit=np.maximum(4,np.floor((np.float32(base)*ratio).astype(float)+.5)).astype(int)
                    first=np.where(sig>4)[0][0]
                    alt=events[planner,seed,F,STATIC][0]
                    assert np.array_equal(a[:,:6],alt[:,:6])
                    differ=a[:,6]!=alt[:,6]
                    change=np.minimum(a[differ,6],alt[differ,6]).min()
                    assert change>=first
                    early+=int(change-first<4)
                A,E,J,D=[np.bincount(tt[:,k],minlength=length+1).cumsum()[:length]
                         for k in (3,6,8,9)]
                L=J-D
                C=L+(20*np.maximum(0,limit-L)+weight-1)//weight
                # Equivalent prefix maximum of cumulative releases, with inherited admissions retained.
                best=np.maximum.accumulate(np.minimum(A,D+C))
                q=A-best
                # Pathwise equality is equivalent to no scan ending with demand and slack.
                slack=(A>E) & (20*L+weight*(E-J)<20*limit)
                assert bool(slack.any()) == bool((E!=best).any())
                if weight==20:
                    np.testing.assert_array_equal(best, np.maximum.accumulate(np.minimum(A,D+limit)))
                if rule==AD:
                    open_scans.extend((seed,int(t)) for t in np.where(slack)[0])
                    # Equation (S6), one row per stream. All sums concern bank 0.
                    def under_nominal(Ev):
                        totals = [np.bincount(Ev[:,k],minlength=Ev[:,9].max()+1).cumsum()
                                  for k in (3,8,9)]
                        arrivals,picked,done = totals
                        loaded=picked-done
                        caps=loaded+(20*np.maximum(0,base-loaded)+weight-1)//weight
                        emax=np.maximum.accumulate(np.minimum(arrivals,done+caps))
                        assert (np.r_[0,emax[:-1]]>=picked).all()
                        return (arrivals-emax).sum()
                    stat=alt[home==0]
                    m1,m2,m3=q.sum(),under_nominal(tt),under_nominal(stat)
                    va,vs=(tt[:,6]-tt[:,3]).sum(),(stat[:,6]-stat[:,3]).sum()
                    assert m1>=m2 and va>=m1 and vs>=m3
                    terms=np.array([m1-m2,m2-m3,(va-m1)-(vs-m3)])
                    assert terms.sum()==va-vs
                    pieces.append(terms/len(tt))
                    # Up to the first violated pickup, use the same wall-clock limits.
                    arrivals,picked,done=[np.bincount(stat[:,k],minlength=length+1).cumsum()[:length]
                                          for k in (3,8,9)]
                    loaded=picked-done
                    cap=loaded+(20*np.maximum(0,limit-loaded)+weight-1)//weight
                    possible=np.maximum.accumulate(np.minimum(arrivals,done+cap))
                    supplied=np.r_[0,possible[:-1]]
                    failed=np.flatnonzero(supplied<picked)
                    if len(failed):
                        i=failed[0]
                        shortages.append((seed,int(i),int(picked[i]),int(supplied[i])))
                    # Non-slowed banks stay at their nominal limits.
                    residuals=[va-m1]
                    for b in range(1,6):
                        col=a[home==b]
                        residuals.append((col[:,6]-col[:,3]).sum()-under_nominal(col))
                    assert min(residuals)>=0
                    bank_gaps.append(residuals)
                assert np.all(best>=E) and np.all(np.r_[0,best[:-1]]>=J)
                assert np.all(np.diff(np.r_[0,best])>=0)
                assert np.all((np.diff(np.r_[0,best])==0)|(20*L+weight*(best-J-1)<20*limit))
                assert (A-E).sum()==(tt[:,6]-tt[:,3]).sum()
                wrong=np.maximum(0,A-D-C)
                gap=wrong-q
                assert np.min(gap)>=0
                group.append([(A-E).sum(),q.sum(),int((E==best).all()),(gap>0).sum(),gap.sum()])
                if rule==AD and planner=="PIBT" and seed==80000:
                    t=201
                    print("  At 201. B, L, R, K, C, instantaneous excess, conditional q, observed Q",
                          A[t]-D[t],L[t],E[t]-D[t],limit[t],C[t],wrong[t],q[t],A[t]-E[t])
            if group:
                print(" ",planner,rule,"observed, bound, tight runs, excess ticks, excess area",
                      np.sum(group,axis=0).tolist())
        print(" ",planner,"first release difference before four ticks elapsed",early)
        print("  Bank 0 limit, service path, residual in (S6)",np.mean(pieces,axis=0).round(6))
        print("  Reverse substitutions short of pickups, first example",len(shortages),shortages[0])
        print("  Bank 0 scans with pending orders and slack",open_scans)
        print("  Pre-release gaps to separate bank minima",np.sum(bank_gaps,axis=0).tolist())
    print(" Fleet waiting bound. Runs, positive bounds, min and max observed area",len(tests),
          sum(t[0]>0 for t in tests), min(t[1] for t in tests),max(t[1] for t in tests))

def compare_settings(root,locked):
    cpu=pd.read_csv(root/"data/diagnostics/cpu_t3.csv.gz")
    assert len(cpu)==1040
    print("\nCommon ranking. Additional comparisons outside F2")
    for layout in ("W-RMFS-6Z","W-Kiva-Asym"):
        for p in PLANNERS:
            local=locked[(locked.planner==p)&(locked.layout==layout)&locked.suites.str.contains("T2")]
            def lookup(rule,mode=F):
                x=local[(local.method==rule)&(local.regime==mode)]
                return x.set_index("seed",verify_integrity=True).sort_index()
            both,bank,fb=[lookup(name) for name in ("PhaseCap-ranked","BankCap-Only","AdaptiveDwell-ranked")]
            assert len(both)==15 and both.stream_sha256.equals(bank.stream_sha256)
            assert fb.stream_sha256.equals(both.stream_sha256)
            print(layout,p,"Both minus Bank. Overall difference, equal histories",
                  round((both.mean_o2d-bank.mean_o2d).mean(),6),sum(both.event_sha256==bank.event_sha256))
            print("  Feedback minus Both. Diff in spillover, bank 0, whole mean, losses, late-450 excess and losses",
                  round((fb.l2_healthy_contagion-both.l2_healthy_contagion).mean(),6),
                  round((fb.bank0_o2d-both.bank0_o2d).mean(),6),
                  round((fb.mean_o2d-both.mean_o2d).mean(),6),sum(fb.mean_o2d>both.mean_o2d),
                  round((fb.tardiness_450-both.tardiness_450).mean(),6),sum(fb.tardiness_450>both.tardiness_450))
    print("\nComplete policies. T3, 6Z slowdown")
    for p in PLANNERS:
        d=locked[locked.suites.str.contains("T3") & (locked.regime==F) & (locked.planner==p)]
        assert d.layout.eq("W-RMFS-6Z").all() and d.groupby("seed").stream_sha256.nunique().eq(1).all()
        assert len(d.method.unique())==15 and len(d.seed.unique())==20
        cols=["mean_o2d","bank0_o2d","healthy_o2d","tardiness_450","rebind_pct"]
        stream=d.groupby(["method","seed"])[cols].mean()
        avg=stream.groupby(level=0).mean()
        print(p,"ticks per arrival, bank 0, others, mean tardiness at 450, reassignment %")
        print(avg.loc[[STATIC,AD,"PrimalDual+PhaseCap",TWO,LEARN2,"JSQ-Bind",RULES[-1]]].round(6).to_string())
        for other in ("PrimalDual+PhaseCap",STATIC):
            values=stream.loc[AD]-stream.loc[other]
            z=values.mean()
            print(" Adaptive minus",other,"wins",sum(values.mean_o2d<0),"bank 0 losses",
                  sum(values.bank0_o2d>0),"tardy losses",sum(values.tardiness_450>0),
                  "tardiness crossover",round(-z.mean_o2d/z.tardiness_450,6))
        quote=stream.mean_o2d+stream.rebind_pct
        per_fit=d[d.method==LEARN2].pivot(index="seed", columns="model_seed", values="mean_o2d")
        per_fit+=d[d.method==LEARN2].pivot(index="seed",columns="model_seed",values="rebind_pct")
        print(" ResMP2 minus Two at 100, by fit",per_fit.sub(quote.loc[TWO],axis=0).mean().round(6).to_dict())
        diff=stream.loc[LEARN2]-stream.loc[TWO]
        print(" Shifts faster with fewer transfers, ResMP2 vs Two",sum((diff.mean_o2d<0)&(diff.rebind_pct<0)))
        if p=="TG-PIBT":
            print(" Fee crossings for policies with different access")
            jsq="JSQ-Bind"
            for a,b in [(TWO,jsq),(RULES[-1],TWO),(TWO,AD),(RULES[-1],jsq),(jsq,AD)]:
                x=avg.loc[a]-avg.loc[b]
                print("  ",a,"vs",b,round(-100*x.mean_o2d/x.rebind_pct,6))
            for cand,ref in [(TWO,AD),(jsq,"CONWIP")]:
                z=d[d.method.isin([cand,ref])].pivot(index="seed",columns="method",values="bank0_o2d")
                normal=locked[(locked.planner==p)&(locked.regime==N)&locked.suites.str.contains("T3")]
                v=normal[normal.method.isin([cand,ref])].pivot(index="seed",columns="method",values="bank0_o2d")
                assert v.shape==z.shape==(20,2) and v.index.equals(z.index)
                print("  Change in the bank 0 increment",cand,"vs",ref,round(((z-v)[cand]-(z-v)[ref]).mean(),6))
        fit=d[d.method==LEARN2].pivot(index="seed",columns="model_seed",values="bank0_o2d")
        assert fit.shape==(20,5) and fit.notna().all().all()
        print(" ResMP2 failures of strict under 80 by fit",(fit>=80).sum(axis=0).to_dict(),
              "at least one fit",int((fit>=80).any(axis=1).sum()))
        if p=="TG-PIBT":
            misses=(stream.bank0_o2d>=80).groupby(level=0).sum()
            base=avg.mean_o2d+avg.rebind_pct
            for tag,sel in (("unrestricted",base.index),("average",avg[avg.bank0_o2d<80].index),
                            ("every stream",misses[misses==0].index)):
                winner=base[sel].idxmin()
                print("  At fee 100",tag,"eligible",len(sel),"cheapest",winner,
                       round(base[winner],6),"misses",misses[winner])
            print("  Misses Two, ResMP2",misses[TWO],misses[LEARN2])
            replay=cpu[(cpu.method==LEARN2)&(cpu.regime==F)&(cpu.planner==p)]
            cpufit=replay.pivot(index="seed",columns="model_seed",values="bank0_o2d")
            fitted=d[d.method==LEARN2].set_index(["seed","model_seed"]).sort_index()
            assert fitted.stream_sha256.equals(replay.set_index(["seed","model_seed"]).sort_index().stream_sha256)
            assert cpufit.shape==(20,5) and cpufit.notna().all().all()
            print("  Separate CPU evaluation. Misses by fit",(cpufit>=80).sum(axis=0).to_dict())

def resampling(sens):
    print("\nFee and penalty examples. Sorted paired indices as in Table S8")
    # Only the 4 rules of one controller, all on identical requests within each setting.
    d=sens[(sens.suite=="S3")&sens.method.isin(RULES)&sens.regime.isin([N,F])]
    rng=np.random.default_rng(20261213)
    for (p,hot),g in d.groupby(["planner","p_hot"],sort=True):
        assert g.groupby("seed").stream_sha256.nunique().eq(1).all()
        draw=rng.integers(0,10,(10000,10))
        if p!="PIBT" or hot not in (.4,.65):
            continue
        def costs(mode,fee,premium):
            x=g[g.regime==mode].copy()
            x["cost"]=x.mean_o2d+fee*x.rebind_pct/100+premium*x.tardiness_600
            mat=x.pivot(index="seed",columns="method",values="cost")[RULES].to_numpy()
            assert mat.shape==(10,4) and np.isfinite(mat).all()
            return mat
        if hot==.4:
            a,b=[costs(mode,180,0) for mode in [N,F]]
            saving=np.stack([a[:,0]-a[:,1],b[:,0]-b[:,1]],axis=1)
            def crossing(m):
                assert (m[...,0]<0).all() and (m[...,1]>0).all()
                return -m[...,0]/(m[...,1]-m[...,0])
            cross=crossing(saving[draw].mean(1))
            print(" Fee 180, no premium. Pairwise switch, Fixed and Two",
                  round(crossing(saving.mean(0)),7),np.quantile(cross,[.025,.975]))
            continue
        c=costs(F,400,2)
        boots=c[draw].mean(1)
        omitted=(c.sum(0)-c)/9
        selected=omitted.argmin(axis=1)
        assert ((omitted==omitted.min(axis=1,keepdims=True)).sum(axis=1)==1).all()
        held=c[np.arange(len(c)),selected]
        assert ((c==c.min(axis=1,keepdims=True)).sum(axis=1)==1).all()
        print(" Fee 400, premium 2. Winners on the nine retained shifts",
              [(RULES[k],int(n)) for k,n in enumerate(np.bincount(selected,minlength=4))])
        print("  Wins on the omitted shift",int(sum(held==c.min(axis=1))),
              "of",len(held),"mean cost",round(float(held.mean()),6))
        for label,x in (("all",c.mean(0,keepdims=True)),("one at a time",c),
                        ("leave one out",omitted),("resampled",boots)):
            win=x[:,1]<x[:,[0,2,3]].min(axis=1)
            vs_all=x[:,3]-x[:,1]
            best=x[:,[0,2,3]].min(axis=1)-x[:,1]
            print(" Fee 400, premium 2,",label,"strict wins",int(win.sum()),len(win),
                  "range of All minus Two",np.round([vs_all.min(),vs_all.max()],5))
            if label=="resampled":
                print("  2.5% and 97.5% All minus Two",np.quantile(vs_all,[.025,.975]),
                      "best alternative minus Two",np.quantile(best,[.025,.975]))
    x=sens[(sens.suite=="S3")&(sens.regime==F)&(sens.p_hot==.85)&(sens.planner=="PIBT")].copy()
    x["cost"]=x.mean_o2d+5.5*x.tardiness_450+1360*x.rebind_pct/100
    for f in sorted(x[x.model_seed>0].model_seed.unique()):
        a=x[(x.model_seed==0)|(x.model_seed==f)]
        assert a.groupby("method").size().eq(10).all() and len(a)==60
        print(" Deadline 450, fee 1360, premium 5.5. Fit, winner",f,
              a.groupby("method").cost.mean().idxmin())

def unpack(data,kind):
    hashes,starts,blocks=[data[kind+"_"+k] for k in ["key","start","data"]]
    return {a.decode(): blocks[:,b:c].T for a,b,c in zip(hashes,starts,starts[1:])}

def cross_side(root,sens,banks,streams):
    cells=json.loads((root/"figures/src/map_6z_geom.json").read_text())["cells"]
    y=np.array([c["y"] for c in cells if c["kind"]!="rack"])
    assert y.min()==0 and y.max()==33 and np.array_equal(y[banks>=0] >= 17,banks[banks>=0]>=3)
    policies=RULES+[LEARN,LEARN2]
    data=sens[(sens.suite=="S3")&(sens.regime==F)&(sens.planner=="PIBT")&
              (sens.p_hot==.65)&sens.method.isin(policies)]
    assert len(data)==140 and data.groupby("seed").stream_sha256.nunique().eq(1).all()
    rows=[]
    with np.load(DIR/"sides.npz",allow_pickle=False) as dst:
        assert len(dst)==len(data)
        for r in data.sort_values(["seed","method","model_seed"]).itertuples():
            source=streams[r.stream_sha256]
            ends=dst[f"s{r.seed}_{policies.index(r.method)}_{r.model_seed}"]
            assert digest(source)==r.stream_sha256 and digest(ends)==r.destination_sha256
            assert len(source)==len(ends)==r.orders
            origin,dest=banks[source[:,2]],banks[ends]
            assert origin.min()>=0 and dest.min()>=0 and (origin!=dest).sum()==r.rebounds
            crosses=origin//3!=dest//3
            count=crosses.sum()
            outgoing=(crosses&(origin<3)).sum()
            if r.method!=RULES[-1]:
                assert count==0
            base=r.mean_o2d+300*r.rebounds/r.orders
            opposite=(y[source[:,1]]>=17)!=(y[ends]>=17)
            rows.append([r.seed,r.method,r.model_seed,r.orders,count,outgoing,count/r.orders,base,
                         base+50*count/r.orders,base+50*opposite.mean(),int((crosses&~opposite).sum())])
    t=pd.DataFrame(rows,columns=["seed","policy","fit","orders","cross","outgoing","share","cost300",
                                "plus50","endpoints","different_bank_side_same_pickup_side"])
    print("\nCross-side surcharge at fee 300, no tardiness premium, PIBT, concentration 0.65")
    print(t[t.fit==0].groupby("policy")[["orders","cross","outgoing"]].sum().loc[RULES])
    group=t.groupby(["seed","policy"])[["share","cost300","plus50"]].mean()
    avg=group.groupby("policy").mean().loc[policies]
    print(avg.to_string(float_format=lambda x:f"{x:.7f}"))
    assert (avg.share.iloc[:3]==0).all() and avg.share.iloc[3]>0
    print(" Crossover of Two and All",round((avg.cost300.iloc[1]-avg.cost300.iloc[3])/avg.share.iloc[3],7))
    assert avg.drop(RULES[-1]).cost300.idxmin()==LEARN
    print(" Crossover of ResMP and All",round((avg.cost300.loc[LEARN]-avg.cost300.loc[RULES[-1]])/avg.share.loc[RULES[-1]],7))
    for f in sorted(set(t.fit)-{0}):
        series=t[t.fit.isin([0,f])].groupby("policy").plus50.mean()
        assert series.size==6
        print("  Surcharge 50, fit",f,"winner",series.idxmin(),round(series.min(),6))
    matrix=group.plus50.unstack()
    loo=(matrix.sum()-matrix)/9
    print("  Winners after omitting one shift",loo.idxmin(axis=1).value_counts().to_dict())
    print("  Four rules at surcharge 50, individual winners",matrix[RULES].idxmin(axis=1).value_counts().to_dict(),
          "omit one",loo[RULES].idxmin(axis=1).value_counts().to_dict())
    print("  All moves to opposite bank side ending on pickup side",
          t.loc[t.policy==RULES[-1],"different_bank_side_same_pickup_side"].sum())
    print("  Alternative charge based on pickup and unloading endpoints, four rules",
          t[t.fit==0].groupby("policy").endpoints.mean().loc[RULES].round(7).to_list())
    for hot,x in sens[(sens.suite=="S3")&(sens.regime==F)&(sens.planner=="PIBT")&
                       (sens.method==AD)].groupby("p_hot"):
        where=[]
        for row in x.itertuples():
            a=streams[row.stream_sha256]
            assert digest(a)==row.stream_sha256 and len(a)==row.orders
            z=banks[a[:,2]]
            assert z.min()>=0
            where.append((z<3).mean())
        assert len(where)==10
        print(" Original share of side 0-2 at concentration",hot,round(np.mean(where),8))

def precision(root,locked,sens,banks,streams,prefixes):
    print("\nPre-scan pressure in the TG-PIBT ResMP example")
    r=sens[(sens.suite=="S1")&(sens.seed==90007)&(sens.model_seed==2731)&
           (sens.fleet_n==120)&(sens.method==LEARN)&(sens.planner=="TG-PIBT")&
           sens.regime.isin([N,F])]
    assert set(r.regime)=={N,F} and len(r)==2 and r.stream_sha256.nunique()==1
    receipts=pd.read_csv(root/"data/diagnostics/l2_prefix.csv.gz")
    row,=receipts[(receipts.seed==90007)&(receipts.planner=="TG-PIBT")&
        (receipts.model_seed==2731)&(receipts.fleet_n==120)&(receipts.method==LEARN)].itertuples()
    assert row.f_prefix_sha256==row.n_prefix_sha256
    source=streams[r.stream_sha256.iloc[0]]
    assert digest(source)==r.stream_sha256.iloc[0]
    block=prefixes[row.f_prefix_sha256]
    trace=np.full((len(source),6),-1,dtype="<i4")
    trace[block[:,0]]=block[:,1:]
    assert digest(trace)==row.f_prefix_sha256
    arr=source[:,3]
    rel,_,pick,done=trace[:,:4].T
    home=banks[source[:,2]]
    assert (home>=0).all()
    assert np.all(source[rel>=0,2]==trace[rel>=0,5])
    def stocks(t):
        unfinished=(arr<=t)&((done<0)|(done>t))
        loaded=(pick>=0)&(pick<=t)
        admitted=(rel>=0)&(rel<t)
        group=lambda mask:np.bincount(home[mask&unfinished],minlength=6)
        out=np.bincount(source[unfinished,5],minlength=6)
        return out,group(loaded),group(admitted&~loaded),group(~admitted)
    z,l,p,q=stocks(140)
    print(" Zone stock, loaded, pre-pickup and pending by bank",z,l,p,q)
    # Compare (L + 7P/20 + Q)/24 with 11/10 using integer scaling.
    exact=np.max(20*l+7*p+20*q)
    assert exact==528 and max(z)<=48
    f=np.float32
    ratio=float(np.max((l.astype(f)+f(.35)*p.astype(f)+q.astype(f))/f(24)))
    pressure=(ratio-1.10)/.25
    assert pressure>0
    print(" Maximum exact bank pressure",exact,"/ 480. Computed ratio and pressure",ratio,pressure)
    z,l,p,q=stocks(141)
    print(" At tick 141",z,l,p,q)
    assert z.max()<=72 and (l+p+q).max()<=256
    print(" Order ID, arrival, release")
    print(np.column_stack([source[152:155,0],arr[152:155],rel[152:155]]))
    assert ((arr==141)&(rel>141)).any()
    # Planning times are sums of wall times, divided by executed ticks.
    timing=pd.read_csv(root/"data/locked/planning_times.csv")
    x,=timing[(timing.timing_suite=="T4") & (timing.layout=="W-RMFS-12Z")&
              (timing.planner=="TG-PIBT") & (timing.method==LEARN)].itertuples()
    print("\nPlan calls, motion function (ms per executed tick)",
          round(x.wall_ns/x.ticks/1e6,6),round(x.motion_wall_ns/x.ticks/1e6,6))
    for rule,planner,cond in (("Elastic2-Naive","PIBT",F),(RULES[-1],"TG-PIBT","L1-ContinuousWaves")):
        part=locked[locked.suites.str.contains("T3")&(locked.planner==planner)&
                    (locked.method==rule)&(locked.regime==cond)]
        assert len(part)==20
        print(rule,planner,cond,"orders late at 450, total, expected tardiness",
              round((part.orders*(1-part.otdr_450)).sum()),int(part.orders.sum()),part.tardiness_450.mean())

def run(root):
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    locked,sens,banks = load_inputs(root)
    events=phase_records(root,locked,banks)
    local_service(events)
    cohorts(events)
    history_checks(root,events)
    compare_settings(root,locked)
    resampling(sens)
    with np.load(root/"data/diagnostics/early_events.npz",allow_pickle=False) as data:
        streams=unpack(data,"streams")
        prefixes=unpack(data,"events")
    cross_side(root,sens,banks,streams)
    precision(root,locked,sens,banks,streams,prefixes)

if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("archive",nargs="?",default=DIR,type=Path)
    run(cli.parse_args().archive)
