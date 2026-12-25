"""Regenerate table bodies, in print order, from the released per-run records."""
import json
from paired_decisions import ROOT, AD, FAULT, HEALTHY, frontier
import numpy as np
import pandas as pd

out=ROOT/'outputs/tables'
out.mkdir(parents=True,exist_ok=True)
def write(name,rows,every=None,gap=None):
    tex=[]
    for i,row in enumerate(rows):
        if every and i and i%every==0:
            tex.append('\\midrule\n')
        elif gap and every and i%every==gap:
            tex.append('\\addlinespace[3pt]\n')
        tex.append(' & '.join(row)+r' \\'+'\n')
    (out/(name+'.tex')).write_text(''.join(tex))
    print(name,len(rows),"rows")

d=pd.read_csv(ROOT/'data/locked/per_run.csv.gz')
s=pd.read_csv(ROOT/'data/sensitivity/per_run.csv.gz')
P=['PIBT','TG-PIBT']
W='L1-ContinuousWaves'
# Verify every calibration point before selecting the four-stream maximum.
cal=ROOT/'data/calibration'
raw=pd.read_csv(cal/'calibration_raw.csv')
assert len(raw)==360 and not raw.duplicated(['layout','planner','cap','seed']).any()
np.testing.assert_allclose(raw.throughput,raw.delivered/900,rtol=0,atol=1e-12)
layouts=json.loads((cal/'calibration.json').read_text())['layouts']
cal_rows=[]
for name,label in [('W-RMFS-6Z','6Z'),('W-RMFS-Narrow','Narrow'),('W-RMFS-8Z','8Z'),
                   ('W-RMFS-12Z','12Z'),('W-Kiva-Asym','Kiva')]:
    g=layouts[name]['geometry']
    rates=[]
    caps=[]
    for p in P+['RHCR-PP']:
        z=raw[(raw.layout==name)&(raw.planner==p)]
        assert set(z.seed)==set(range(10000,10004))
        means=z.groupby('cap',sort=True).throughput.mean()
        assert len(means)==6 and len(z)==24
        params=layouts[name]['balanced'][p]
        np.testing.assert_allclose(means,[params['saturation_by_cap'][str(c)] for c in means.index],
                                   rtol=0,atol=1e-12)
        assert means.idxmax()==params['optimal_global_cap']==params['global_cap']
        np.testing.assert_allclose(means.max(),params['capacity'],rtol=0,atol=1e-12)
        rates.append(f'{means.max():.4f}')
        caps.append(means.idxmax())
    assert len(set(caps))==1
    cal_rows.append([label,fr"${g['width']}\times{g['height']}$",f"{g['walkable']:,}",
                     f"{g['zones']}/{g['banks']}/{g['stations']}",str(g['fleet']),str(caps[0]),*rates])
write('capacity',cal_rows)

# Common-rank comparisons use 15 matched streams. The immediate baseline
# has no release screen. Origin holds pickup-zone work through delivery.
rules=['Imm+FlowTA','OriginCap-ranked','PickCap-Only','BankCap-Only',
       'PhaseCap-ranked','AdaptiveDwell-ranked']
gate=[]
for layout,label in [('W-RMFS-6Z','6Z'),('W-Kiva-Asym','Kiva')]:
    x=d[d.suites.str.contains('T2') & (d.layout==layout)]
    for regime in (['Short',W,FAULT] if label=='6Z' else [W,FAULT]):
        for p in P:
            y=x[x.planner==p]
            if regime=='Short':
                y=y[y.regime.str.startswith('R')]
                assert y.regime.nunique()==6
                assert (y.groupby(['seed','method']).size()==6).all()
                assert (y.groupby(['regime','seed']).stream_sha256.nunique()==1).all()
                q=y.groupby(['seed','method']).mean_o2d.mean().unstack()
            else:
                a=y[y.regime==regime]
                assert (a.groupby('seed').stream_sha256.nunique()==1).all()
                if regime==W:
                    q=a.pivot(index='seed',columns='method',values='mean_o2d')
                else:
                    key=['seed','method']
                    z=a.set_index(key).sort_index()
                    b=y[y.regime==HEALTHY].set_index(key).sort_index()
                    assert z.stream_sha256.equals(b.stream_sha256)
                    extra=z.healthy_o2d-b.healthy_o2d
                    np.testing.assert_allclose(extra,z.l2_healthy_contagion,rtol=0,atol=1e-9)
                    q=extra.unstack()
            assert q.shape==(15,len(rules)) and not q.isna().any().any()
            gate.append([label,{'Short':'Short',W:'Waves',FAULT:'Slowdown'}[regime],p,
                         *[f'{v:,.2f}' for v in q[rules].mean()]])
write("gates",gate)

names={'Imm+FlowTA':'Immediate','Wave-Batch':'Wave','CONWIP':'CONWIP','ZoneCap':'ZoneCap',
       'WLC-Norm':'WLC','PhaseCap':'Static',AD[0]:'Adaptive','PrimalDual+PhaseCap':'PrimalDual',
       'FlowGate-v4':'FlowGate','FlowGate-ResMP':'ResMP','JSQ-Bind':'JSQ','Elastic2-Naive':'Naive',
       AD[1]:'Two','Elastic2-ResMP':'ResMP2',AD[3]:'All'}
q=d[d.suites.str.contains('T1|T3')].copy()
assert q.layout.nunique()==1 and len(q[q.suites.str.contains("T3")].method.unique())==len(names)
q.loc[q.regime.str.startswith('R'),'regime']='Short'
cols=['mean_o2d','p95_o2d','p99_o2d','otdr_450','tardiness_450','bank0_o2d','healthy_o2d','rebind_pct']
keys=['planner','method','regime']
g=q.groupby(keys+['seed'])[cols].mean()
assert (g.groupby(level=[0,1,2]).size()==20).all()
t=g.groupby(keys).mean()
rows=[]
service=[]
for p in P:
    for m,abbr in names.items():
        wave,fault=t.loc[p,m,W],t.loc[p,m,FAULT]
        short=f"{t.loc[(p,m,'Short'),'mean_o2d']:.1f}" if (p,m,'Short') in t.index else '---'
        planner=p if m=='Imm+FlowTA' else ''
        def percent(frac):
            return r'$>99.9$' if .9995<=frac<1. else f'{frac*100:.1f}'
        row=[planner,abbr,short,f'{wave.mean_o2d:,.1f}',percent(wave.otdr_450),
             f'{fault.mean_o2d:.1f}',f'{fault.bank0_o2d:.1f}',f'{fault.healthy_o2d:.1f}',
             percent(fault.otdr_450),f'{fault.rebind_pct:.1f}']
        if m not in ['FlowGate-v4','Elastic2-Naive','Wave-Batch']:
            rows.append(row)
        extra=[planner,abbr,short]
        for a in [wave,fault]:
            extra.extend(f'{v:,.1f}' for v in [a.mean_o2d,a.p95_o2d,a.p99_o2d,a.tardiness_450])
        service.append(extra)
write('delivery',rows,12,8)
write('service',service,15,10)

stats=pd.read_csv(ROOT/'data/locked/stats_tables.csv')
sig=(stats.holm_wilcoxon_p<.05)&(stats.holm_perm_p<.05)
stats["better"]=sig & (stats.mean_diff<0)
stats["worse"]=sig & (stats.mean_diff>0)
stats["unresolved"]=~sig
chosen=stats[stats.worse]
assert len(chosen)==4
abbrev={**names,'GeoBank-AdaptiveDwell-PhaseCap':'Geo-AD'}
labels={'W-RMFS-6Z':'6Z','W-RMFS-12Z':'12Z','W-RMFS-Narrow':'Narrow'}
write('reversals',[[labels[r.layout],r.planner,'Waves' if r.metric=='l1_o2d' else 'Short',
                   abbrev[r.candidate],abbrev[r.baseline],str(r.n),f'{r.mean_diff:.2f}',
                   f'$[{r.bca_low:.2f}, {r.bca_high:.2f}]$'] for r in chosen.itertuples()])
families=[]
for i,(name,f) in enumerate(stats.groupby('family_id')):
    descr=['Short demand on 6Z','Common ranking','Waves and slowdown on 6Z',
           'Narrow, 8Z and 12Z','Kiva','Rolling horizon on 6Z'][i]
    counts=f[['better','worse','unresolved']].sum()
    assert sum(counts)==len(f)
    families.append([name,descr,' or '.join(str(u) for u in sorted(f.n.unique())),str(len(f)),*map(str,counts)])
write('families',families)

from order_phases import account
phase,pairs,_=account()
order_rows=[]
for p in P:
    for k,(policy,change) in enumerate([('Static',r'ZoneCap $\to$ Static'),
                               ('Adaptive',r'Static $\to$ Adaptive'),('Pair',r'Adaptive $\to$ Two')]):
        for group in ('Bank 0','Other'):
            r=pairs[(pairs.regime=='F')&(pairs.planner==p)&(pairs.policy==policy)&(pairs.group==group)]
            assert len(r)==20
            counts=r[['faster','same','slower']].sum()
            assert counts.sum()==r.n.sum()
            order_rows.append([p if k==0 and group=='Bank 0' else '',
                         change if group=='Bank 0' else '',group,str((r.change<0).sum()),
                         *[f'{v:,}' for v in counts],f'{r.mean_gain.mean():.2f}',f'{r.mean_loss.mean():.2f}'])
write("matched",order_rows,6)

from penalty_regions import regions
reg,lines=regions(s)
def fmt(v,n):
    return r'$+\infty$' if np.isinf(v) else '---' if np.isnan(v) else '0' if v==0 else f'{v:.{n}f}'
write('premiums',[[a.planner,f'{a.hot:.2f}',fmt(a.inf_gamma,3),fmt(a.rho_at_entry,2),
                   fmt(a.p025,3),fmt(a.p975,3),f'{a.empty:,}',f'{a.bounded:,}'] for a in reg.itertuples()],4)

cross=[]
for layout,label in [('W-RMFS-6Z','6Z'),('W-RMFS-12Z','12Z'),('W-Kiva-Asym','Kiva')]:
    for p in P:
        row=[label,p]
        for regime in [W,FAULT]:
            z=d[(d.layout==layout)&(d.planner==p)&(d.regime==regime)]
            k=z.groupby(['method','seed'])[['mean_o2d','rebind_pct']].mean()
            f=k.loc['FlowGate-ResMP']
            b=k.loc['Elastic2-ResMP']
            assert len(f)==len(b)==20 and f.index.equals(b.index)
            gain=(f.mean_o2d-b.mean_o2d).mean()
            rate=b.rebind_pct.mean()
            row.extend([f'{gain:.2f}',f'{rate:.2f}',f'{100*gain/rate:.2f}'])
        cross.append(row)
write('contracts',cross,2)

envelope=[]
s=s[(s.suite=='S3') & s.method.isin(AD)]
for reg in [W,FAULT]:
    for (p,h),g in s[s.regime==reg].groupby(['planner','p_hot']):
        q=g.groupby('method')[['mean_o2d','rebind_pct']].mean().loc[AD]
        c,r=q.mean_o2d.values,q.rebind_pct.values/100
        cuts=sorted({0,400}|{v for i in range(4) for j in range(i)
                    if r[i]!=r[j] and 0<(v:=(c[i]-c[j])/(r[j]-r[i]))<400})
        tags=['1','2','3','All']
        seq=[]
        for a,b in zip(cuts,cuts[1:]):
            t=tags[np.argmin(c+r*(a+b)/2)]
            if not seq:seq.append(t)
            elif t!=seq[-1]:seq.extend([f'{a:.2f}',t])
        envelope.append([reg[:2],p,f'{h:.2f}',r' \(\to\) '.join(seq[::2]),', '.join(seq[1::2])])
write('envelope',envelope,4)
w=frontier(s[s.regime==FAULT])
write('width',[[x.planner,f'{x.hot:.2f}',f'{x.L:.2f}',f'{x.U:.2f}',f'{x.width:.2f}',
        f'{x.width_p025:.2f}',f'{x.width_p975:.2f}',f'{x.positive_draws:,}'] for x in w.itertuples()],4)
