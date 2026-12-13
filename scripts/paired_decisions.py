"""Post hoc diagnostics for the paper. No simulation, training or model selection."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AD = ['AdaptiveDwell-PhaseCap','Elastic2-AdaptiveDwell',
      'Elastic3-AdaptiveDwell','ElasticAll-AdaptiveDwell']
FAULT = 'L2-StationDegradation'
HEALTHY = 'L2-HealthyCounterfactual'
OUT = ROOT/'outputs'/'decisions'


def matrix(d, names, col):
    x = d.pivot(index='seed', columns='method', values=col)[names]
    assert not x.isna().any().any()
    return x.to_numpy(float)


def contrast(d):
    """Compare the two affected cohorts on exactly the same fault streams."""
    rows = []
    for planner, x in d.groupby('planner'):
        for before, after in [('ZoneCap',AD[0]),('PhaseCap',AD[0]),
                              (AD[0],AD[1]),(AD[1],AD[-1])]:
            a,b = [x[x.method==m].set_index('seed').sort_index() for m in (before,after)]
            assert len(a)==len(b)==20 and a.index.equals(b.index)
            assert a.stream_sha256.equals(b.stream_sha256)
            share = a.bank0_orders/a.orders
            h = (1-share)*(a.healthy_o2d-b.healthy_o2d)
            f = share*(a.bank0_o2d-b.bank0_o2d)
            total = a.mean_o2d-b.mean_o2d
            np.testing.assert_allclose(f+h,total,rtol=0,atol=1e-9)
            rows.append(dict(planner=planner, base=before, alternative=after,
                            disrupted=f.mean(), other=h.mean(), saving=total.mean(),
                            better_disrupted=int((f>0).sum()), better_other=int((h>0).sum()),
                            both=int(((f>0)&(h>0)).sum()), better_total=int((total>0).sum())))
    return pd.DataFrame(rows)


def frontier(data, rep=10000):
    """Exact four-policy intervals on [0,400]. Resample matched seeds as blocks."""
    rng = np.random.default_rng(20261212)
    rows = []
    for (planner,hot),x in data.groupby(['planner','p_hot'],sort=True):
        assert x.groupby('seed').stream_sha256.nunique().eq(1).all()
        cost = matrix(x,AD,'mean_o2d')
        rate = matrix(x,AD,'rebind_pct')/100.
        assert cost.shape == (10,4)
        idx = np.vstack([np.arange(10), rng.integers(10,size=(rep,10))])
        c,r = cost[idx].mean(axis=1),rate[idx].mean(axis=1)
        # k=2 must strictly beat every other policy. Intersect the half-lines.
        lo,hi = np.zeros(rep+1), np.full(rep+1,400.)
        for j in [0,2,3]:
            delta = r[:,1]-r[:,j]
            gap = c[:,j]-c[:,1]
            q = np.divide(gap,delta,out=np.zeros_like(gap),where=delta!=0)
            lo = np.where(delta<0,np.maximum(lo,q),lo)
            hi = np.where(delta>0,np.minimum(hi,q),hi)
            hi[(delta==0)&(gap<=0)] = -np.inf
        width = np.maximum(0,hi-lo)
        assert np.all((r[:,1]>0)&(r[:,3]>r[:,1]))
        L=(c[:,1]-c[:,3])/(r[:,3]-r[:,1])
        U=(c[:,0]-c[:,1])/r[:,1]
        cross=(c[:,0]-c[:,3])/r[:,3]
        rows.append(dict(planner=planner,hot=hot,L=L[0],U=U[0],all_fixed=cross[0],
                         lower=lo[0] if width[0]>0 else np.nan,
                         upper=hi[0] if width[0]>0 else np.nan,width=width[0],
                         positive_draws=int((width[1:]>0).sum()),
                         width_p025=np.quantile(width[1:],.025),
                         width_p975=np.quantile(width[1:],.975)))
    return pd.DataFrame(rows)


def matched_savings(data):
    """AD, then AD2. Separate fault-specific gains from ordinary rerouting."""
    rows=[]
    q=data[data.suites.str.contains('T3') & data.method.isin(AD[:2]) &
           data.regime.isin((HEALTHY,FAULT))]
    for planner,x in q.groupby('planner'):
        assert x.groupby('seed').stream_sha256.nunique().eq(1).all()
        for metric in ('bank0_o2d','healthy_o2d'):
            gains=[]
            for regime in (FAULT,HEALTHY):
                a=matrix(x[x.regime==regime],AD[:2],metric)
                assert a.shape==(20,2)
                gains.append(a[:,0]-a[:,1])
            fault,normal=gains
            rows.append(dict(planner=planner,cohort=metric,fault=fault.mean(),
                             normal=normal.mean(),increment=(fault-normal).mean(),
                             wins_in_fault=int((fault>0).sum())))
    return pd.DataFrame(rows)


def price_examples(data,locked):
    """Price each fixed routing rule, including a deadline sensitivity check."""
    rows=[]
    for hot,price,gamma in [(.40,180,0),(.85,180,0),(.65,400,0),(.65,400,2)]:
        x=data[(data.suite=='S3')&(data.planner=='PIBT')&(data.p_hot==hot)&
               data.method.isin(AD)&data.regime.isin((FAULT,HEALTHY))]
        assert x.groupby('seed').stream_sha256.nunique().eq(1).all()
        assert len(x)==80 and x.seed.nunique()==10
        for regime,g in x.groupby('regime'):
            raw=matrix(g,AD,'mean_o2d')+gamma*matrix(g,AD,'tardiness_600')
            delay,rate=raw.mean(0),matrix(g,AD,'rebind_pct').mean(0)/100
            cost=delay+price*rate
            assert rate[0]==0<rate[1]<rate[2] and rate[1]<rate[3]
            rows.append(dict(hot=hot,regime=regime,price=price,gamma=gamma,
                             fixed=cost[0],two=cost[1],three=cost[2],all_cost=cost[3],
                             winner=AD[cost.argmin()],all_fixed=(delay[0]-delay[3])/rate[3],
                             lower=max((delay[1]-delay[i])/(rate[i]-rate[1]) for i in (2,3)),
                             upper=(delay[0]-delay[1])/rate[1]))
    y=locked[(locked.planner=='TG-PIBT')&locked.suites.str.contains('T3')&
             (locked.regime==FAULT)]
    assert y.groupby('seed').stream_sha256.nunique().eq(1).all()
    z=y.groupby(['method','seed'])[['mean_o2d','rebind_pct','bank0_o2d']].mean()
    assert z.shape==(15*20,3)
    costs=z.groupby(level=0).mean()
    costs['cost_at_100']=costs.mean_o2d+costs.rebind_pct
    # Report sample compliance both across streams and separately in every stream.
    bank=z.bank0_o2d.unstack()
    assert bank.shape==(15,20) and bank.notna().all().all()
    costs['streams_below_80']=bank.lt(80).sum(axis=1)
    costs['max_bank0_mean']=bank.max(axis=1)
    costs['mean_below_80']=costs.bank0_o2d.lt(80)
    costs['all_below_80']=costs.max_bank0_mean.lt(80)
    return pd.DataFrame(rows),costs.sort_values('cost_at_100').reset_index()


def sensitivity_checks(data):
    """Check stream directions, policy switches and a two-scenario planning example."""
    subset=data[(data.suite=='S3') & data.method.isin(AD) & data.regime.isin([HEALTHY,FAULT])]
    rows=[]
    for (p,h),g in subset.groupby(['planner','p_hot']):
        assert len(g)==80 and g.groupby('seed').stream_sha256.nunique().eq(1).all()
        for regime,x in g.groupby('regime'):
            a=matrix(x,AD,'mean_o2d')
            b=matrix(x,AD,'rebind_pct')/100
            c,r=a.mean(0),b.mean(0)
            bank=matrix(x,AD,'bank0_o2d')
            other=matrix(x,AD,'healthy_o2d')
            both=(bank[:,0]>bank[:,1]) & (other[:,0]>other[:,1])
            cuts=sorted({0,400}|{v for i in range(4) for j in range(i) if r[i]!=r[j]
                        and 0<(v:=(c[i]-c[j])/(r[j]-r[i]))<400})
            switches=[]
            last=None
            for l,u in zip(cuts,cuts[1:]):
                winner=np.argmin(c+r*(l+u)/2)
                if winner!=last:
                    switches.append(f"{l:.2f} {['Fixed','Two','Three','All'][winner]}")
                    last=winner
            for i,name in enumerate(AD):
                penalized=a+400*b+2*matrix(x,AD,'tardiness_600')
                rows.append(dict(planner=p,hot=h,replay=regime,method=name,
                    cost180=c[i]+180*r[i],cost183=c[i]+183*r[i],
                    penalty_wins=int((penalized.argmin(axis=1)==i).sum()),
                    both_better_with_two=int(both.sum()),switches=' | '.join(switches)))
    table=pd.DataFrame(rows)
    example=table[(table.planner=='PIBT')&(table.hot==.40)]
    v=example.pivot(index='replay',columns='method',values='cost180').loc[[HEALTHY,FAULT],AD]
    normal,fault=v.to_numpy()
    premium=normal[1]-normal[0]
    saving=fault[0]-fault[1]
    q=premium/(premium+saving)
    mix=(1-q)*normal+q*fault
    assert 0<q<1 and np.isclose(mix[0],mix[1]) and min(mix[2:])>mix[0]
    assert normal.argmin()==0 and fault.argmin()==1
    print('Fault probability at indifference:',q,'costs (fixed, two, three, all):',mix)
    return table


def main():
    d = pd.read_csv(ROOT/'data/locked/per_run.csv.gz')
    s = pd.read_csv(ROOT/'data/sensitivity/per_run.csv.gz')
    a = contrast(d[(d.regime==FAULT)&d.suites.str.contains('T3')])
    b = frontier(s[(s.suite=='S3')&(s.regime==FAULT)&s.method.isin(AD)])
    OUT.mkdir(exist_ok=True, parents=True)
    c=matched_savings(d)
    e,g=price_examples(s,d)
    for df,name in [(a,'cohort_savings'),(b,'price_intervals'),(c,'normal_vs_fault'),
                    (e,'price_examples'),(g,'policy_menu'),(sensitivity_checks(s),'replay_checks')]:
        df.to_csv(OUT/(name+'.csv'),index=False)
        print(df.round(3).to_string(index=False))


if __name__=='__main__':
    main()
