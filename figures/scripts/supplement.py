"""Supplementary figures, with explicit workload and timing denominators."""
from theme import *

LAY=["W-RMFS-6Z","W-RMFS-Narrow","W-RMFS-8Z","W-RMFS-12Z",KIVA]
LABELS=["6Z","Narrow","8Z","12Z","Kiva"]


def stock():
    frame=read("phase_windows_per_run")
    data=frame[(frame.layout==BASE)&frame.seed.between(80000,80019)&(frame.regime==WAVE)]
    costs=derived("drain")
    z=costs[(costs.layout==BASE)&costs.seed.between(80000,80019)]
    names=["CONWIP","ZoneCap",AD[0],AD[1]]
    stages=["pending","pre_pick","loaded"]
    colors=[PHASE_COLORS[k] for k in (0,2,3)]
    c=Canvas(249)
    c.legend([Patch(facecolor=col,label=s) for col,s in zip(colors,["Pending","Released, awaiting pickup","Loaded"])]
             +[Line2D([],[],marker="D",color=ORANGE,ls="",ms=4.5,label="After cutoff (ticks/order)")],7)
    for i,(m,label) in enumerate(zip(names,["CONWIP","ZoneCap","Adaptive","Two"])):
        x=45+104.2*i
        c.title(x+44,26,label)
        for j,p in enumerate(PLANNERS):
            y=38+107*j
            r=data[(data.planner==p)&(data.method==m)]
            assert len(r)==120 and r.seed.nunique()==20
            q=r.groupby("start")[stages].mean()
            assert np.array_equal(q.index,np.arange(0,1800,300))
            ax=c.ax(x,y,91,62,"y")
            ticks=np.arange(1,7)
            bottom=np.zeros(6)
            for color,phase in zip(colors,stages):
                ax.bar(ticks,q[phase],bottom=bottom,width=.76,color=color)
                bottom+=q[phase].to_numpy()
            lim=1200 if not j else 1800
            assert max(bottom)<lim
            ax.set(xticks=ticks,xlim=(.45,6.55),ylim=(0,lim),yticks=np.linspace(0,lim,4))
            ax.tick_params(axis="x",length=0)
            if i:
                ax.set_yticklabels([])
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y",length=0)
            else:
                c.lab(6,y+35,p+" · orders",8.3,pc[j],True,"center",rotation=90)
            d=c.ax(x+4,y+80,83,8)
            d.set(xlim=(0,900),ylim=(0,1),xticks=[0,450,900],yticks=[])
            d.spines[["left","bottom"]].set_visible(False)
            d.tick_params(axis="x",length=0,pad=0)
            zz=z[(z.planner==p)&(z.method==m)]
            assert len(zz)==20
            mtime=zz.after.mean()
            assert 0<=mtime<=900
            d.axhline(.55,lw=1.35,color=HAIR)
            d.plot([0,450,900],[.55]*3,marker="|",ms=4,ls="",color=GRAY)
            d.plot(mtime,.55,marker="D",ms=4.5,color=ORANGE,clip_on=False)
    c.save("figS1")


def transfer():
    t=read("stats_tables")
    metrics=["mean_o2d","l1_o2d","l2_healthy_contagion"]
    z=t[(t.baseline=="ZoneCap")&(t.candidate==RES)&t.metric.isin(metrics)]
    assert len(z)==25
    c=Canvas(201)
    c.legend([point(p,j) for j,p in enumerate(PLANNERS+["RHCR-PP"])],7)
    panels=[("Short",(-24,13),[-20,-10,0,10]),("Waves",(-890,40),[-800,-400,0]),
            ("Difference in spillover",(-304,19),[-280,-140,0])]
    drawn=0
    for k,(title,xlim,xt) in enumerate(panels):
        x=47+k*137
        c.title(x+58,24,title)
        c.letter(x-11,24,"abc"[k])
        ax=c.ax(x,36,119,134)
        ax.set(xlim=xlim,xticks=xt,yticks=range(6),ylim=(5.52,-.52),
               yticklabels=LABELS+["6Z (R5)"] if not k else [""]*6)
        ax.tick_params(axis="y",length=0,pad=5)
        ax.axvline(0,color=GRAY,lw=.77)
        ax.spines["left"].set_visible(False)
        for i,layout in enumerate(LAY+[BASE]):
            v=z[(z.layout==layout)&(z.metric==metrics[k])]
            r5=(v.planner=="RHCR-PP") & (v.metric==metrics[0]) & (v.layout==BASE)
            v=v[r5 if i==5 else ~r5]
            if i<5:
                ax.axhline(i+.5,lw=.42,color=GRID)
            if v.empty:
                ax.text(np.mean(xlim),i,"—",color=GRAY,ha="center",va="center")
            for r in v.itertuples():
                j=(PLANNERS+["RHCR-PP"]).index(r.planner)
                assert xlim[0]<r.bca_low<r.bca_high<xlim[1]
                dot_range(ax,r.mean_diff,i+(j-(len(v)-1)/2)*.265 if len(v)>1 else i,
                          r.bca_low,r.bca_high,j)
                drawn+=1
    assert drawn==25
    c.lab(231,193,"ResMP minus ZoneCap (ticks)",ha="center")
    c.save("figS2")


def fleet():
    z=read("s1_fleet_mfd","sensitivity")
    m=z[(z.layout==BASE)&(z.regime==WAVE)]
    c=Canvas(204)
    lines=[("CONWIP","CONWIP",GRAY,"s",":"),("ZoneCap","ZoneCap",ORANGE,"^","-."),
           (AD[0],"Adaptive",BLUE,"o","--"),(RES2,"ResMP2",TEAL,"D","-")]
    c.legend([Line2D([],[],label=label,color=co,ls=ls,ms=4.05,marker=mk,
                    mfc=WHITE if i<3 else co,mew=.9) for i,(_,label,co,mk,ls) in enumerate(lines)],7)
    for j,p in enumerate(PLANNERS):
        x=39+220*j
        c.title(x+89,24,p)
        for k,metric in enumerate(["throughput","mean_o2d"]):
            y=35+k*72
            a=c.ax(x,y,183,63,"y")
            c.letter(x-37,y-11 if not k else y-1,"abcd"[j+2*k])
            a.set(xticks=[80,120,160,200,240],xlim=(73,247),
                  yticks=[.6,.8,1,1.2,1.4] if not k else [200,600,1000,1400],
                  ylim=(.50,1.52) if not k else (65,1660))
            if not k:
                a.set_xticklabels([])
            a.axvline(160,lw=.65,color=GRAY,ls=(0,(2,3)))
            for i,(name,_,co,mk,ls) in enumerate(lines):
                q=m[(m.planner==p)&(m.method==name)].sort_values("fleet_n")
                assert len(q)==5 and q.fleet_n.nunique()==5
                assert q[metric].between(*a.get_ylim()).all()
                a.plot(q.fleet_n,q[metric],color=co,ls=ls,marker=mk,ms=4.35-i*.27,
                       mfc=WHITE if i<3 else co,mew=.86,lw=1.18)
            if not j:
                a.set_ylabel(["Orders/tick","Time (ticks)"][k])
    c.lab(229,197,"Robots",ha="center")
    c.save("figS3")


def luminance(rgb):
    return sum(a*(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)
               for a,v in zip((.2126,.7152,.0722),rgb))


def severity():
    d=read("s2_disruption_surface","sensitivity")
    z=d[d.regime==FAULT].copy()
    z["duration"]=z.fault_end-z.fault_start
    z["factor"]=z.fault_dwell//4
    c=Canvas(216)
    # A symmetric cube-root transformation retains the zero and the sign.
    cmap=LinearSegmentedColormap.from_list("effect",["#0E5480","#F7FAFB","#A22C16"],N=1024)
    transform=lambda v:(1+np.cbrt(v/560))/2
    audit=[]
    for k,name in enumerate(["CONWIP","ZoneCap",AD[0],RES,RES2]):
        left=36+k*84
        c.title(left+38,8,["CONWIP","ZoneCap","Adaptive","ResMP","ResMP2"][k])
        for j,p in enumerate(PLANNERS):
            y=19+78*j
            x=z[(z.planner==p)&(z.method==name)]
            t=x.pivot(index="factor",columns="duration",values="l2_healthy_contagion")
            assert list(t.index)==[2,3,4,6] and list(t)==[250,500,1000]
            assert t.notna().all().all() and abs(t.to_numpy()).max()<=560
            ax=c.ax(left,y,77,68)
            ax.set(xlim=(0,3),ylim=(4,0),yticks=np.arange(4)+.5,xticks=np.arange(3)+.5,
                   yticklabels=[str(u)+"×" for u in t.index] if k==0 else ["" for _ in range(4)],
                   xticklabels=t.columns if j else [""]*3)
            if not k:
                c.lab(6,y+34,p,8.8,pc[j],True,"center",rotation=90)
            ax.tick_params(length=0)
            ax.spines[["left","bottom"]].set_visible(False)
            for (r,s),value in np.ndenumerate(t.to_numpy()):
                bg=cmap(transform(value))[:3]
                lum=luminance(bg)
                fg=WHITE if lum<.179 else "#000000"
                ratio=max((lum+.05)/.05,1.05/(lum+.05))
                assert ratio>=4.5
                audit.append(dict(planner=p,method=name,dwell=t.index[r],duration=t.columns[s],
                                  ticks=value,background=matplotlib.colors.to_hex(bg),text=fg,contrast=ratio))
                ax.add_patch(Rectangle((s,r),1,1,facecolor=bg,ec=WHITE,lw=.85))
                ax.text(s+.5,r+.5,(f"{value:+.1f}" if abs(value)<100 else f"{value:+.0f}").replace("-","−"),
                        color=fg,ha="center",va="center",fontsize=8.15)
    checks=pd.DataFrame(audit)
    assert len(checks)==120 and (checks.ticks<0).sum()==16
    checks.to_csv(OUT/"figS4_contrast.csv",index=False)
    c.lab(238,184,"Slowdown duration (ticks)",ha="center")
    a=c.ax(145,195,224,6)
    for k in range(200):
        a.add_patch(Rectangle((k,0),1.02,1,facecolor=cmap((k+.5)/200),ec="none",lw=0))
    a.set(xlim=(0,200),ylim=(0,1),yticks=[])
    a.spines[["left","bottom"]].set_visible(False)
    tick=[-560,-160,-20,0,20,160,560]
    a.set_xticks(200*transform(np.array(tick)),[str(x).replace("-","−") for x in tick])
    a.tick_params(pad=1.5,length=1.6)
    c.lab(134,198,"Spillover (ticks)",ha="right")
    c.save("figS4")


def tuning():
    frame=[read(s,"sensitivity") for s in ("s4a_wave_vs_waveless","s4b_12z_scaling")]
    c=Canvas(218)
    handles=[Line2D([],[],color=k,ls=s,marker=m,label=t,ms=4.25,mfc=k if not i else WHITE)
             for i,(k,s,m,t) in enumerate([(BLUE,"-","o","Short"),(ORANGE,"--","^","Waves")])]
    handles.append(Line2D([],[],color=GRAY,ls=":",label="Continuous release"))
    c.legend(handles,7)
    for i,(d,par,levels) in enumerate(zip(frame,["wave","cap_mult"],
                                        [[60,120,180,300],np.arange(.75,2.01,.25)])):
        x=38+i*220
        for j,p in enumerate(PLANNERS):
            y=36+j*86
            c.letter(x-36,y-12,"abcd"[2*j+i])
            c.title(x+92,y-12,("6Z" if not i else "12Z")+"  ·  "+p)
            ax=c.ax(x,y,182,62,"y")
            ax.set(xticks=levels,xlim=(48,314) if not i else (.69,2.07),
                   yticks=[300,500,700,900,1100] if not i else [400,460,520,580],
                   ylim=(220,1170) if not i else (385,629))
            if not j:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(["Batch interval (ticks)","Bank limit multiplier"][i])
            if not i:
                ax.set_ylabel("Time (ticks)")
            # Keep all titles outside the plotting area.
            for h,(co,mk,sty) in enumerate([(BLUE,"o","-"),(ORANGE,"^","--")]):
                q=d[(d.planner==p) & d.regime.str.startswith("L1" if h else "R")]
                s=q[q.method==("Wave-Batch" if not i else AD[0])].groupby(par).mean_o2d
                assert (s.size()==(1 if h else 6)).all()
                data=s.mean()
                np.testing.assert_array_equal(data.index,levels)
                assert data.between(*ax.get_ylim()).all()
                if i==0:
                    ref=q[q.method==AD[0]].mean_o2d.mean()
                    ax.axhline(ref,color=co,ls=":",lw=.9)
                    # Reference glyphs are outside the batch-interval scale.
                    # They have no sampled x coordinate.
                    ax.plot(1.025 if not h else 1.055,ref,ls="none",marker=mk,ms=4.6 if h else 3.8,
                            transform=ax.get_yaxis_transform(),mec=co,mew=.9,mfc=WHITE if h else co,
                            zorder=4,clip_on=False)
                ax.plot(levels,data,color=co,ls=sty,marker=mk,ms=6.0 if h else 3.9,
                        mfc="none" if h else co,mew=1.,lw=1.2)
    c.save("figS5")


def timing():
    latency=read("latency")
    plan=read("planning_times")
    c=Canvas(203)
    c.legend([Line2D([],[],marker=mk,color=co,ls="",label=lab,ms=4.6,
                     mfc=WHITE if i else co,mew=.9) for i,(mk,co,lab) in enumerate(
                [("o",BLUE,"Median"),("^",ORANGE,"95th percentile"),("s",PURPLE,"Mean")])],8)
    for i,device in enumerate(["cpu","cuda","plan"]):
        x=72+131*i
        c.letter(x-12,25,"abc"[i])
        c.title(x+53,25,["CPU inference","GPU inference","Motion planning"][i])
        a=c.ax(x,37,109,133,"x")
        a.set(ylim=(9.45,-.45),yticks=np.arange(10),yticklabels=(["P","TG"]*5 if not i else [""]*10),
              xlim=(1.9,3.28) if i<2 else (.12,.8),
              xticks=[2,2.4,2.8,3.2] if i<2 else [.2,.4,.6,.8],
              xlabel="ms/update" if i<2 else "ms/tick")
        a.tick_params(axis="y",length=0,pad=4)
        a.spines["left"].set_visible(False)
        for j,l in enumerate(LAY):
            if j<4:
                a.axhline(j*2+1.5,color=HAIR,lw=.48)
            if i==0:
                a.text(1.03,j*2+.5,LABELS[j],va="center",fontsize=8.6,weight="bold")
            for h,p in enumerate(PLANNERS):
                y=j*2+h
                if i<2:
                    r,=latency[(latency.layout==l)&(latency.planner==p)&(latency.device==device)].itertuples()
                    assert 1.9<r.median_ms<=r.p95_ms<3.28 and r.passes==200
                    a.plot(r.median_ms,y-.18,marker="o",ms=3.9,color=BLUE)
                    a.plot(r.p95_ms,y+.18,marker="^",ms=4.05,color=ORANGE,mfc=WHITE,mew=.98)
                else:
                    suite="T3" if not j else "T5" if j==4 else "T4"
                    r,=plan[(plan.timing_suite==suite)&(plan.layout==l)&(plan.planner==p)&
                            (plan.method==RES)].itertuples()
                    assert np.isclose(r.plan_wall_ms_tick,r.wall_ns/r.ticks/1e6,atol=1e-11,rtol=0)
                    assert .12<r.plan_wall_ms_tick<.8
                    a.plot(r.plan_wall_ms_tick,y,marker="s",ms=4.0,color=PURPLE,mfc=WHITE,mew=1.)
    c.save("figS6")
