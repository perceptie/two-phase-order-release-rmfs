"""Rebuild the statistical figures from the released CSV files. See STYLE_GUIDE.md."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('RMFS_FIG_OUT',ROOT/'outputs/figures')).resolve()
OUT.mkdir(exist_ok=True,parents=True)
ink,blue,green,red,grey,purple,gold='#182F41','#245481','#00776D','#B44722','#627180','#734487','#D19536'
light='#D5DFE4'
font='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'DejaVu Serif'
mpl.rcParams.update({'font.family':font,'font.size':9,'font.weight':'normal','axes.labelsize':9,
 'axes.titleweight':'bold','axes.titlesize':10,'axes.titlepad':7,'xtick.labelsize':8.5,
 'ytick.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grey,
 'axes.linewidth':.55,'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.width':.5,'ytick.major.width':.5,
 'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,
 'legend.frameon':False,'legend.fontsize':8.5,'hatch.linewidth':.46,'lines.linewidth':1.35,'lines.markersize':4,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'warehouse','mathtext.fontset':'stix'})
P=['PIBT','TG-PIBT','RHCR-PP']
LAY=['W-RMFS-6Z','W-RMFS-Narrow','W-RMFS-8Z','W-RMFS-12Z','W-Kiva-Asym']
LN=['6Z','Narrow','8Z','12Z','Kiva']
AD='AdaptiveDwell-PhaseCap'
E2='Elastic2-AdaptiveDwell'
ALL='ElasticAll-AdaptiveDwell'
RES='FlowGate-ResMP'
ER='Elastic2-ResMP'
Z='ZoneCap'
C='CONWIP'
F='L2-StationDegradation'
H='L2-HealthyCounterfactual'
W='L1-ContinuousWaves'
styles={C:(grey,'s','--'),Z:(blue,'o','-'),AD:(green,'D','-'),E2:(red,'^','--'),RES:(purple,'v',':'),ER:(red,'^','-.'),ALL:(gold,'P','-')}
names={C:C,Z:Z,AD:'AdaptiveDwell',E2:'AD2',RES:'ResMP',ER:'ResMP2',ALL:'AD-All'}
def read(s,cat='locked'):
    return pd.read_csv(ROOT/'data'/cat/(s+'.csv'))
stats=read('stats_tables')
def grid(a,axis='y'):
    a.set_axisbelow(True)
    a.grid(axis=axis,color=light,linewidth=.48)
def save(f,n):
    f.savefig(OUT/(n+'.pdf'),dpi=600,metadata={'CreationDate':None,'Creator':'RMFS'})
    f.savefig(OUT/(n+'.svg'),dpi=450,metadata={'Date':None})
    f.savefig(OUT/(n+'.png'),dpi=300)
    with Image.open(OUT/(n+'.png')) as im:
        im.convert('L').save(OUT/(n+'-grey.png'))
    plt.close(f)
def key(f,ms,y=1,loc=.5):
    f.legend(handles=[Line2D([],[],color=styles[m][0],marker=styles[m][1],mfc='white' if m==ER else styles[m][0],ls='--' if m==AD and len(ms)==2 else styles[m][2],label=names[m]) for m in ms],
             loc='upper center',ncol=len(ms),bbox_to_anchor=(loc,y),columnspacing=1.65,borderaxespad=.1)
def label(a,t):
    a.set_title(t,loc='left')
def incident():
    t=read('l2_tick_timeseries','diagnostics')
    d=read('l2_arrival_bins','diagnostics')
    f=plt.figure(figsize=(6.3,3.48))
    ax=f.add_axes([.005,.15,.415,.765])
    ax.imshow(Image.open(ROOT/'figures/src/warehouse.png'))
    ax.axis('off')
    label(ax,'a   Six pickup zones')
    ax.annotate('Bank 0',xy=(285,1450),xytext=(70,1820),color=red,weight='bold',
                arrowprops={'arrowstyle':'->','lw':.85,'color':red})
    f.text(.20,.064,'Two unloading cells per bank',ha='center',fontsize=8.5)
    a,b=[f.add_axes([.52,y,.46,.272]) for y in [.593,.146]]
    for ax in (a,b):
        ax.axvspan(200,700,color='#FCEDE6',zorder=-3)
        ax.axvline(700,color=red,ls=':',lw=.95)
        ax.set_xlim(0,1200)
        ax.set_xticks([0,200,400,700,900,1200])
        grid(ax)
    for m in [Z,AD]:
        x=t[(t.planner==P[0])&(t.method==m)&(t.regime==F)].sort_values('tick')
        q=d[(d.planner==P[0])&(d.method==m)&(d.origin_group=='healthy5')].pivot(index='bin_start',columns='regime',values='mean_o2d')
        color,mark,_=styles[m]
        a.plot(x.tick,x.loaded_bank0,color=color,ls='-' if m==Z else '--',lw=1.1)
        b.plot(q.index+25,q[F]-q[H],color=color,marker=mark,ms=3,ls='-' if m==Z else '--')
    label(a,'b   Loaded robots bound for bank 0')
    label(b,'c   Extra delay at other banks (ticks)')
    a.set_xlabel('Simulation tick',labelpad=1.5)
    b.set_xlabel('Arrival bin (midpoint in ticks)',labelpad=2)
    a.set_ylim(bottom=0)
    b.axhline(0,c=grey,lw=.55)
    key(f,[Z,AD],1,.74)
    save(f,'fig01')

def point(a,x,y,col,marker):
    a.errorbar(x.mean_diff,y,xerr=[[x.mean_diff-x.bca_low],[x.bca_high-x.mean_diff]],
               color=col,fmt=marker,ms=3.8,capsize=2,lw=1.05,markeredgewidth=.8)
def gates():
    f=plt.figure(figsize=(6.3,4.05))
    blocks=[('a   Add a pickup limit to a bank limit',.774,.105,['6z_short_bank'],['6Z   Short shocks'],(-52,3)),
            ('b   Add a bank limit to a pickup limit',.468,.160,['6z_l1_pick','kiva_l1_pick'],['6Z   Waves','Kiva   Waves'],(-1050,60)),
            ('c   Change the rule during a slowdown',.111,.219,['6z_l2_pick','kiva_l2_pick','6z_l2_dwell','kiva_l2_dwell'],
            ['6Z   Add bank limit','Kiva   Add bank limit','6Z   Adapt bank limit','Kiva   Adapt bank limit'],(-290,14))]
    for title,y,h,ids,labels,xlim in blocks:
        a=f.add_axes([.27,y,.69,h])
        a.set_xlim(xlim)
        a.axvline(0,color=grey,ls='--',lw=.8)
        a.set_ylim(len(ids)-.5,-.5)
        a.set_yticks(range(len(ids)),labels)
        a.tick_params(axis='y',length=0,pad=6)
        a.spines['left'].set_visible(False)
        grid(a,'x')
        for j,id_ in enumerate(ids):
            for k,p in enumerate(['PIBT','TG']):
                x=stats[stats.id=='F2_'+p+'_'+id_].iloc[0]
                point(a,x,j+(k-.5)*.34,[blue,red][k],['o','^'][k])
        label(a,title)
    f.text(.61,.008,'Change in delivery time (a, b) or extra delay at other banks (c), ticks',ha='center',fontsize=8.5)
    f.legend(handles=[Line2D([],[],marker=m,color=c,ls='',label=p) for p,c,m in zip(P,[blue,red],['o','^'])],
      loc='upper right',ncol=2,borderaxespad=.1,columnspacing=.65,handletextpad=.12)
    save(f,'fig03')

def cohorts():
    d=read('suite_tables')
    d=d[(d.suite=='T3')&(d.regime==F)]
    f,axes=plt.subplots(1,2,figsize=(6.3,3.77))
    f.subplots_adjust(left=.225,right=.985,top=.90,bottom=.122,wspace=.14)
    ms=[C,Z,'PhaseCap',AD,E2,ALL,RES,ER]
    for k,(a,col,title) in enumerate(zip(axes,['l2_healthy_contagion','l2_bank0_net_delay'],['a   Other five banks','b   Bank 0'])):
        label(a,title)
        a.set_xlim(-13,315)
        a.set_ylim(16.8,-.8)
        a.set_xticks([0,100,200,300])
        a.set_yticks([i+j for i in [0,9] for j in range(len(ms))],
                     [names.get(m,m) for m in ms]*2 if k==0 else [])
        a.tick_params(axis='y',length=0,pad=4)
        a.spines['left'].set_visible(False)
        a.axhline(8,color=light,lw=.7)
        a.axvline(0,color=grey,lw=.7)
        grid(a,'x')
        for n,p in enumerate(P[:2]):
            x=d[d.planner==p].set_index('method')
            for j,m in enumerate(ms):
                y=n*9+j
                v=x.loc[m,col]
                color,mark,_=styles.get(m,(grey,'o','-'))
                a.plot([0,v],[y,y],lw=.82,color=color,alpha=.65)
                a.plot(v,y,marker=mark,color=color,mfc='white' if m==ER else color,ls='',ms=4)
                a.annotate(f'{v:.1f}',(v,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
    for y,p in zip([.71,.31],P):
        f.text(.022,y,p,rotation=90,ha='center',va='center',weight='bold')
    f.text(.59,.016,'Mean delivery time with slowdown minus matched normal service (ticks)',ha='center',fontsize=8.5)
    save(f,'fig04')

def stock():
    d=read('phase_windows_per_run')
    d=d[(d.layout==LAY[0])&(d.regime==W)&d.seed.between(80000,80019)]
    f,axes=plt.subplots(2,4,figsize=(6.3,3.23),sharey='row')
    f.subplots_adjust(left=.12,right=.987,wspace=.13,hspace=.33,bottom=.155,top=.812)
    colors=['#95B4CB',green,'#B3532B']
    for i,p in enumerate(P[:2]):
        for j,m in enumerate([C,Z,AD,E2]):
            a=axes[i,j]
            z=d[(d.method==m)&(d.planner==p)]
            assert len(z)==120
            r=z.groupby('start')[['pending','pre_pick','loaded']].mean()
            floor=np.zeros(6)
            for col,c in zip(r,colors):
                a.bar(np.arange(1,7),r[col],width=.78,bottom=floor,color=c,edgecolor='white',linewidth=.25,hatch='////' if col=='loaded' else None)
                floor+=r[col].values
            a.set_xticks(range(1,7))
            a.set_ylim(0,[1190,2180][i])
            a.text(6,floor[-1]+[31,50][i],f'{floor[-1]:.0f}',ha='center',fontsize=8)
            if not i:a.set_title(names[m],fontsize=9.3)
            if not j:a.set_ylabel(p+'  (orders)',weight='bold')
            grid(a)
    f.legend(handles=[Patch(fc=c,label=l,hatch='////' if l=='Loaded' else None,edgecolor='white') for c,l in zip(colors,['Pending release','Released, before pickup','Loaded'])],
             loc='upper center',ncol=3,borderaxespad=.1)
    f.text(.55,.025,'Successive 300-tick arrival windows',ha='center')
    save(f,'fig05')

def transfer():
    f=plt.figure(figsize=(6.3,3.75))
    for row,(metric,title,xlim,ys,y,h) in enumerate([
        ('mean_o2d','a   Short shocks   /   delivery time',(-27,16),[0,1,2,3],.69,.185),
        ('l1_o2d','b   Continuous waves   /   delivery time',(-940,60),[0,3,4],.399,.14),
        ('l2_healthy_contagion','c   Slowdown   /   extra delay at other banks',(-340,30),[0,3,4],.112,.14)]):
        f.text(.018,y+h+.026,title,weight='bold',fontsize=9.7)
        for i,p in enumerate(P):
            a=f.add_axes([.131+.297*i,y,.255,h])
            a.set_ylim(len(ys)-.5,-.5)
            a.set_xlim(xlim)
            a.set_yticks(range(len(ys)),[LN[j] for j in ys] if i==0 else [])
            a.tick_params(axis='y',length=0,pad=5)
            a.spines['left'].set_visible(False)
            a.axvline(0,color=grey,lw=.8,ls='--')
            if row==0:f.text(.258+i*.297,.961,p,weight='bold',ha='center',fontsize=10)
            if row==0:a.set_xticks([-20,-10,0,10])
            if row==1:a.set_xticks([-800,-400,0])
            if row==2:a.set_xticks([-300,-200,-100,0])
            grid(a,'x')
            for k,j in enumerate(ys):
                q=stats[(stats.layout==LAY[j])&(stats.planner==p)&(stats.metric==metric)&(stats.candidate==RES)&(stats.baseline==Z)]
                if row==0:q=q[q.scene_or_pool=='R1-R6']
                if len(q):
                    assert len(q)==1
                    x=q.iloc[0]
                    if row==1:
                        a.plot([x.bca_low,x.bca_high],[k,k],color=blue,lw=1.25)
                        a.plot(x.mean_diff,k,'|',color=ink,ms=5,mew=.85)
                    else:
                        point(a,x,k,red if x.mean_diff>0 else blue,'D' if x.mean_diff>0 else 'o')
                else:
                    a.text(.5,k,'N/A',transform=a.get_yaxis_transform(),ha='center',va='center',color=grey,fontsize=8)
    f.text(.55,.012,'ResMP minus ZoneCap (ticks)',ha='center')
    save(f,'fig06')
def segments(cost,rate):
    """Intersect the affines once, coalescing adjacent intervals with the same winner."""
    cuts={0.,400.}
    for u in range(4):
        for v in range(u):
            if rate[u]!=rate[v]:
                q=(cost[u]-cost[v])/(rate[v]-rate[u])
                if 0<q<400:cuts.add(q)
    edges=sorted(cuts)
    ans=[]
    for a,b in zip(edges,edges[1:]):
        k=np.argmin(cost+rate*((a+b)/2))
        if ans and k==ans[-1][2]:ans[-1]=(ans[-1][0],b,k)
        else:ans.append((a,b,k))
    return ans

def prices():
    s=read('s3_flexibility_concentration','sensitivity')
    s=s[s.regime==F]
    f=plt.figure(figsize=(6.3,3.93))
    ms=[AD,E2,'Elastic3-AdaptiveDwell',ALL]
    cols=[blue,green,purple,red]
    fills=[ink,'#B4DED3',purple,red]
    tags=['Fixed','Two','Three','All']
    ls=['--','-',':','-.']
    f.legend(handles=[Line2D([],[],c=c,ls=l,label=t) for c,l,t in zip(cols,ls,tags)],loc='upper center',ncol=4,borderaxespad=.1)
    for i,(p,hot) in enumerate(zip(P,[.40,.85])):
        l=.105+.49*i
        a=f.add_axes([l,.573,.382,.274])
        b=f.add_axes([l,.111,.382,.281])
        label(a,('a   PIBT, hot probability 0.40','b   PIBT, hot probability 0.85')[i])
        b.set_title(('c   PIBT','d   TG-PIBT')[i],loc='left',pad=12)
        if i==1:b.annotate('All',xy=(5.25,-.18),xytext=(130,-.69),ha='center',va='center',fontsize=8,
                           arrowprops={'arrowstyle':'-','color':ink,'lw':.7,'shrinkB':1,'connectionstyle':'angle,angleA=180,angleB=90'})
        for ax in (a,b):
            ax.set_xticks([0,100,200,300,400])
            ax.set_xlim(0,400)
        grid(a)
        if i==0:a.set_ylabel('Cost (tick equivalents)')
        b.set_ylim(3.55,-.55)
        b.set_yticks(range(4),['0.20','0.40','0.65','0.85'])
        b.tick_params(axis='y',length=0)
        if i==0:b.set_ylabel('Hot probability')
        for j,h in enumerate([.20,.40,.65,.85]):
            z=s[(s.planner==p)&(s.p_hot==h)].set_index('method').loc[ms]
            c,r=z.mean_o2d.values,z.rebind_pct.values/100
            for x1,x2,k in segments(c,r):
                b.barh(j,x2-x1,left=x1,height=.72,color=fills[k],edgecolor='white',linewidth=.55)
                if x2-x1>=20:
                    tag=tags[k] if x2-x1>=43 else tags[k][0]
                    b.text((x1+x2)/2,j,tag,color=ink if k==1 else 'white',fontsize=8,ha='center',va='center')
        z=s[(s.planner==P[0])&(s.p_hot==hot)].set_index('method').loc[ms]
        c,r=z.mean_o2d.values,z.rebind_pct.values/100
        x=np.linspace(0,400,1601)
        y=c[:,None]+r[:,None]*x
        for k in range(4):
            a.plot(x,y[k],color=cols[k],ls=ls[k],lw=1.05)
        for x1,x2,k in segments(c,r):
            xx=np.array([x1,x2])
            a.plot(xx,c[k]+r[k]*xx,color=cols[k],lw=2.6)
            if x1>0:a.plot(x1,c[k]+r[k]*x1,'o',ms=4,mfc='white',mec=ink,zorder=7)
    f.text(.54,.012,'Reassignment price (delay ticks per switched order)',ha='center')
    save(f,'fig07')

def fleet():
    z=read('s1_fleet_mfd','sensitivity')
    ms=[C,Z,AD,ER]
    f,axes=plt.subplots(2,2,figsize=(6.3,3.42),sharey='row')
    f.subplots_adjust(left=.105,right=.985,bottom=.15,top=.815,hspace=.35,wspace=.12)
    key(f,ms)
    for j,p in enumerate(P[:2]):
        for i,y in enumerate(['throughput','mean_o2d']):
            a=axes[i,j]
            if not i:label(a,p)
            for m in ms:
                x=z[(z.regime==W)&(z.planner==p)&(z.method==m)].sort_values('fleet_n')
                col,mk,ls=styles[m]
                a.plot(x.fleet_n,x[y],color=col,ls=ls,marker=mk,mfc='white' if m==ER else col)
            a.set_xticks([80,120,160,200,240])
            if not j:a.set_ylabel(['Orders per tick','Delivery time (ticks)'][i])
            grid(a)
    f.text(.54,.025,'Robots in service',ha='center')
    save(f,'figS2')

def severity():
    z=read('s2_disruption_surface','sensitivity')
    z=z[z.regime==F]
    f,axes=plt.subplots(2,5,figsize=(6.3,2.91),sharex=True,sharey=True)
    f.subplots_adjust(left=.1,right=.99,top=.89,bottom=.26,wspace=.105,hspace=.20)
    cm=LinearSegmentedColormap.from_list('net',['#F5F8F9','#ADCDCD','#497D91','#113751'])
    cm.set_under('#F5DAC8')
    top=np.ceil(z.l2_healthy_contagion.max()/50)*50
    ratios=[]
    for i,p in enumerate(P[:2]):
        for j,m in enumerate([C,Z,AD,RES,ER]):
            a=axes[i,j]
            v=z[(z.planner==p)&(z.method==m)].pivot(index='fault_dwell',columns='fault_end',values='l2_healthy_contagion').values
            assert v.shape==(4,3)
            im=a.pcolormesh(np.arange(4)-.5,np.arange(5)-.5,v,cmap=cm,vmin=0,vmax=top,
                            shading='flat',edgecolors='none',rasterized=False)
            a.set_ylim(3.5,-.5)
            for (u,k),value in np.ndenumerate(v):
                rgb=np.array(cm(im.norm(value))[:3])
                lum=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)@np.array([.2126,.7152,.0722])
                ratios.append(max(1.05/(.05+lum),(.05+lum)/.05))
                a.text(k,u,format(value,'.0f') if abs(value)>=10 else format(value,'.1f'),va='center',ha='center',color='black' if lum>.179 else 'white',fontsize=7.7)
            a.set_xticks([0,1,2],['250','500','1k'])
            a.set_yticks(range(4),['2×','3×','4×','6×'])
            a.tick_params(length=0)
            if not i:a.set_title('AD' if m==AD else names[m],fontsize=9)
            if not j:a.set_ylabel(p,weight='bold')
            for sp in a.spines.values():sp.set_visible(False)
    print('Heatmap minimum cell contrast',min(ratios))
    f.text(.54,.135,'Slowdown duration (ticks)',ha='center',fontsize=8.5)
    f.text(.016,.044,'Extra delay at other banks (ticks)',fontsize=8.5)
    bar=f.colorbar(im,cax=f.add_axes([.37,.084,.595,.028]),orientation='horizontal',extend='min')
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor('face')
    f.text(.317,.085,'< 0',fontsize=8.2)
    save(f,'figS3')

def tuning():
    f,axes=plt.subplots(2,2,figsize=(6.3,3.43))
    f.subplots_adjust(left=.14,right=.98,bottom=.16,top=.81,hspace=.35,wspace=.22)
    a=read('s4a_wave_vs_waveless','sensitivity')
    b=read('s4b_12z_scaling','sensitivity')
    for j,(z,x,t) in enumerate([(a[a.method=='Wave-Batch'],'wave','6Z   Wave release'),(b,'cap_mult','12Z   Bank limit')]):
        for i,p in enumerate(P[:2]):
            ax=axes[i,j]
            if not i:label(ax,t)
            if not j:ax.set_ylabel(p,weight='bold')
            q=z[z.planner==p]
            for n,(r,c,m,l) in enumerate([(q.regime.str.startswith('R'),blue,'o','-'),(q.regime==W,red,'^','--')]):
                v=q[r].groupby(x).mean_o2d.mean()
                ax.plot(v.index,v,color=c,marker=m,ls=l,label=['Short shocks','Continuous waves'][n])
                ax.plot(v.idxmin(),v.min(),marker='o',mfc='none',mec=c,ms=8,ls='')
                if j==0:
                    ref=a[(a.planner==p)&(a.method==AD)]
                    sel=ref.regime.str.startswith('R') if n==0 else ref.regime==W
                    ax.axhline(ref[sel].mean_o2d.mean(),color=c,lw=.8,ls=':')
            if not i and not j:
                ax.annotate('Both round to 577.6',xy=(120,577.56),xytext=(87,842),fontsize=8,
                            arrowprops={'arrowstyle':'-','lw':.65,'color':ink,'shrinkB':5})
            ax.set_xticks(v.index)
            ax.margins(x=.065,y=.16)
            if i:ax.set_xlabel(['Release interval (ticks)','Bank threshold multiplier'][j])
            grid(ax)
    f.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,borderaxespad=.1)
    f.text(.019,.49,'Mean delivery time (ticks)',rotation=90,ha='center',va='center')
    save(f,'figS4')

def timing():
    z=read('latency')
    q=read('planning_times')
    f,axes=plt.subplots(1,3,figsize=(6.3,3.03),sharey=True)
    f.subplots_adjust(left=.174,right=.984,top=.795,bottom=.19,wspace=.135)
    for j,a in enumerate(axes):
        label(a,['a   CPU','b   GPU','c   Planner'][j])
        a.set_yticks(range(10),[l+'  '+p for l in LN for p in ['P','TG']])
        a.tick_params(axis='y',length=0)
        a.set_ylim(9.6,-.6)
        for i,layout in enumerate(LAY):
            for n,p in enumerate(P[:2]):
                y=i*2+n
                if j<2:
                    x=z[(z.layout==layout)&(z.planner==p)&(z.device==['cpu','cuda'][j])].iloc[0]
                    offset=.19 if j==1 else 0
                    a.plot([x.median_ms,x.p95_ms],[y-offset,y+offset],color=grey,lw=1)
                    a.plot(x.median_ms,y-offset,'o',color=blue,ms=4)
                    a.plot(x.p95_ms,y+offset,'^',color=red,ms=4)
                else:
                    x=q[(q.layout==layout)&(q.planner==p)&(q.method==RES)&(q.timing_suite!='T1')].iloc[0]
                    a.plot(x.plan_wall_ms_tick,y,'s',color=green)
            if i:a.axhline(i*2-1.5,color=light,lw=.6)
        grid(a,'x')
        a.set_xlim((0,3.6) if j<2 else (0,.85))
        a.set_xlabel('ms per inference' if j<2 else 'ms per tick')
    f.legend(handles=[Line2D([],[],c=c,marker=m,ls='',label=t) for c,m,t in zip([blue,red,green],['o','^','s'],['Median','95th percentile','Mean planning time'])],loc='upper center',ncol=3,borderaxespad=.1)
    save(f,'figS5')

if __name__=='__main__':
    for func in (incident,gates,cohorts,stock,transfer,prices,fleet,severity,tuning,timing):
        func()
