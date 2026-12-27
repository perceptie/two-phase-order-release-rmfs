"""Post hoc cost regions from paired S3 replays. All rules are held fixed."""
import numpy as np
import pandas as pd
from paired_decisions import AD, ROOT, FAULT, HEALTHY, OUT, matrix


def coefficients(block, deadline=600):
    assert block.groupby("seed").stream_sha256.nunique().eq(1).all()
    w,t,r = [matrix(block,AD,c) for c in ("mean_o2d",f"tardiness_{deadline}","rebind_pct")]
    assert w.shape==t.shape==r.shape==(10,4)
    return np.stack([w,t,r/100],axis=2)


def margins(sample):
    """sample[draw, policy, quantity]. Report intercepts and slopes in gamma."""
    a,r = sample[:,:,:2],sample[:,:,2]
    assert (r[:,0]==0).all() and (r[:,1]>0).all() and (r[:,2:]>r[:,1,None]).all()
    upper = (a[:,0]-a[:,1])/r[:,1,None]
    lower = (a[:,1,None,:]-a[:,2:,:])/(r[:,2:]-r[:,1,None])[:,:,None]
    return upper,lower


def thresholds(sample):
    """Intersect U>0, U>L3, U>LA over nonnegative gamma. Endpoints may tie."""
    u,l = margins(sample)
    constraints = np.concatenate([u[:,None,:],u[:,None,:]-l],axis=1)
    d,s = constraints[:,:,0],constraints[:,:,1]
    x = np.divide(-d,s,out=np.zeros_like(s),where=s!=0)
    bound = np.where(s>0,x,-np.inf)
    left = np.maximum(0,bound.max(axis=1))
    right = np.where(s<0,x,np.inf).min(axis=1)
    valid = (left<right)&~np.any((s==0)&(d<=0),axis=1)
    critical = np.where(valid,left,np.inf)
    active = np.where((left==0)&(d>0).all(axis=1),"none",
                      np.array(["zero","three","all"])[bound.argmax(axis=1)])
    price = u[:,0]+left*u[:,1]
    return critical, right, active, price


def regions(data,reps=10000,deadline=600):
    rng = np.random.default_rng(20261213)
    results, examples = [], []
    sel = data[(data.suite=="S3")&data.method.isin(AD)&data.regime.isin((HEALTHY,FAULT))]
    for (planner,hot),x in sel.groupby(["planner","p_hot"],sort=True):
        assert x.groupby("seed").stream_sha256.nunique().eq(1).all()
        a = coefficients(x[x.regime==FAULT],deadline)
        b = coefficients(x[x.regime==HEALTHY],deadline)
        ids = np.vstack([np.arange(10),rng.integers(10,size=(reps,10))])
        means = a[ids].mean(axis=1)
        u,l = margins(means)
        critical,right,active,price = thresholds(means)
        lo,hi = np.quantile(critical[1:],[.025,.975],method="inverted_cdf")
        for prob in [0,1]:
            for rule,(delay,late,moved) in zip(AD,(a if prob else b).mean(0)):
                examples.append(dict(planner=planner,hot=hot,fault=prob,method=rule,
                                     W=delay,T=late,r=moved))
        if np.isfinite(critical[0]):
            vals = means[0]@np.array([1.,critical[0],price[0]])
            assert np.isclose(vals[0],vals[1]) and vals.min()>=vals[0]-1e-8
            if active[0] in ("three","all"):
                assert np.isclose(vals[2 if active[0]=="three" else 3],vals[1])
            elif active[0]=="zero":
                assert np.isclose(price[0],0.)
        # Check a feasible interior point using the direct costs in every
        # nonempty draw. A short interval may end well before entry + 0.01.
        good=np.isfinite(critical)
        upper=right[good]
        entry=critical[good]
        g=np.where(np.isfinite(upper),(entry+upper)/2,entry+1)
        lin=np.stack([np.ones_like(g),g],axis=1)
        high=(lin*u[good]).sum(axis=1)
        low=(lin[:,None,:]*l[good]).sum(axis=2).max(axis=1).clip(min=0)
        assert (high>low).all()
        costs=(means[good]*np.column_stack([np.ones_like(g),g,(low+high)/2])[:,None,:]).sum(axis=2)
        assert (costs[:,1]<costs[:,[0,2,3]].min(axis=1)).all()
        up2 = u[0]@np.array([1.,2.])
        low2 = max(l[0]@np.array([1.,2.]))
        results.append(dict(planner=planner,hot=hot,u=u[0,0],u_slope=u[0,1],
                            l3=l[0,0,0],l3_slope=l[0,0,1],la=l[0,1,0],la_slope=l[0,1,1],
                            inf_gamma=critical[0],sup_gamma=right[0] if good[0] else np.nan,binding=active[0] if good[0] else "empty",
                            rho_at_entry=price[0] if good[0] and active[0]!="none" else np.nan,
                            p025=lo,p975=hi,empty=int(np.isinf(critical[1:]).sum()),
                            bounded=int(np.sum(good[1:] & np.isfinite(right[1:]))),
                            low_at_two=low2,high_at_two=up2))
    return pd.DataFrame(results),pd.DataFrame(examples)


def fixed_price(d,price=400.):
    """Check the vertical section of each cost diagram at a fixed fee."""
    rows=[]
    x=d[(d.suite=="S3") & (d.regime==FAULT) & d.method.isin(AD)]
    for (planner,hot),g in x.groupby(["planner","p_hot"]):
        a=coefficients(g)
        w,t,r=a.mean(0).T
        b=w+price*r
        diff=b-b[1]
        slope=t-t[1]
        lo=max([0.]+[-d/s for d,s in zip(diff,slope) if s>0])
        hi=min([np.inf]+[-d/s for d,s in zip(diff,slope) if s<0])
        others=[0,2,3]
        valid=lo<hi and all(s!=0 or d>0 for s,d in zip(slope[others],diff[others]))
        costs=a@np.array([1.,2.,price])
        mean=costs.mean(0)
        margin=mean[others].min()-mean[1]
        if valid:
            test=(lo+hi)/2 if np.isfinite(hi) else lo+1
            assert np.all((b+t*test)[others]>(b+t*test)[1])
            for gamma in ([lo] if lo>0 else [])+([hi] if np.isfinite(hi) else []):
                assert abs((b+t*gamma)[others].min()-(b+t*gamma)[1])<1e-9
        rows.append(dict(planner=planner,hot=hot,price=price,exists=valid,
                         lo=lo if valid else np.nan,hi=hi if valid else np.nan,
                         zero=bool((diff[others]>0).all()),margin_at_two=margin,
                         wins_at_two=sum(costs[:,1]<costs[:,others].min(axis=1))))
    return pd.DataFrame(rows)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    raw=pd.read_csv(ROOT/"data/sensitivity/per_run.csv.gz")
    regions_df,lines = regions(raw)
    # Reprice exactly the same shifts at a tighter contractual deadline.
    tight, tight_lines = regions(raw, deadline=450)
    np.testing.assert_array_equal(lines[["W","r"]],tight_lines[["W","r"]])
    assert (tight_lines["T"]>=lines["T"]).all()
    tight.to_csv(OUT/"penalty_regions_450.csv",index=False)
    tight_lines.to_csv(OUT/"cost_coefficients_450.csv",index=False)
    print("Tardiness beyond 450 ticks")
    print(tight.round(5).to_string(index=False))
    print("Tardiness beyond 600 ticks")
    section=fixed_price(raw)
    section.to_csv(OUT/"fixed_price.csv",index=False)
    print(section.round(5).to_string(index=False))
    regions_df.to_csv(OUT/"penalty_regions.csv",index=False)
    lines.to_csv(OUT/"cost_coefficients.csv",index=False)
    print(regions_df.round(5).to_string(index=False))
