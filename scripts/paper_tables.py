"""Regenerate table bodies, in print order, from the released per-run records."""
import json
from paired_decisions import ROOT, AD, FAULT, frontier
import numpy as np
import pandas as pd

out=ROOT/'outputs/tables'
out.mkdir(parents=True,exist_ok=True)
def write(name, rows):
    (out/(name+'.tex')).write_text(''.join(' & '.join(row)+r' \\'+'\n' for row in rows))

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
names={'Imm+FlowTA':'Immediate','Wave-Batch':'Wave','CONWIP':'CONWIP','ZoneCap':'ZoneCap',
'WLC-Norm':'WLC','PhaseCap':'PhaseCap',AD[0]:'AdaptiveDwell','PrimalDual+PhaseCap':'PrimalDual',
'FlowGate-v4':'FlowGate-v4','FlowGate-ResMP':'ResMP','JSQ-Bind':'JSQ','Elastic2-Naive':'Naive',
AD[1]:'AD2','Elastic2-ResMP':'ResMP2',AD[3]:'AD-All'}
q=d[d.suites.str.split('|',regex=False).apply(lambda x:'T1' in x or 'T3' in x)].copy()
q.loc[q.regime.str.startswith('R'),'regime']='Short'
cols=['mean_o2d','p95_o2d','p99_o2d','otdr_450','tardiness_450','bank0_o2d','healthy_o2d','rebind_pct']
keys=['planner','method','regime']
t=q.groupby(keys+['seed'])[cols].mean().groupby(keys).mean()
rows=[]
service=[]
for p in P:
    for m,abbr in names.items():
        wave,fault=t.loc[p,m,W],t.loc[p,m,FAULT]
        short=f"{t.loc[(p,m,'Short'),'mean_o2d']:.1f}" if (p,m,'Short') in t.index else '---'
        row=[p,abbr,short,f'{wave.mean_o2d:.1f}',f'{wave.otdr_450*100:.1f}',
             f'{fault.mean_o2d:.1f}',f'{fault.bank0_o2d:.1f}',f'{fault.healthy_o2d:.1f}',f'{fault.otdr_450*100:.1f}']
        if m not in ['FlowGate-v4','Elastic2-Naive','JSQ-Bind','Wave-Batch']:rows.append(row)
        extra=[p,abbr,short]
        for a in [wave,fault]:
            extra.extend(f'{v:.1f}' for v in [a.mean_o2d,a.p95_o2d,a.p99_o2d,a.tardiness_450])
        service.append(extra)
write('delivery',rows)
write('service',service)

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
write('contracts',cross)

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
write('envelope',envelope)
w=frontier(s[s.regime==FAULT])
write('width',[[x.planner,f'{x.hot:.2f}',f'{x.L:.2f}',f'{x.U:.2f}',f'{x.width:.2f}',
        f'{x.width_p025:.2f}',f'{x.width_p975:.2f}',str(x.positive_draws)] for x in w.itertuples()])
