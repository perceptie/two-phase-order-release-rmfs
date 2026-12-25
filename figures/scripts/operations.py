"""Operational comparisons for the main article."""
from theme import *


def snapshots():
    from order_phases import verified_orders
    panel=Canvas(170)
    scene=json.loads((SRC/"scene.json").read_text())
    t=read("l2_tick_timeseries","diagnostics")
    t=t[(t.seed==80000) & (t.planner=="PIBT") & (t.regime==FAULT) & (t.tick<=700)]
    selected={k:v for k,v in verified_orders() if k[:3]==("PIBT",80000,"F") and k[3] in ["Zone","Adaptive"]}
    ax=panel.ax(316,39,117,101,"y")
    ax.axvspan(200,700,color=shade(ORANGE,.065),zorder=-1)
    ax.set(xlim=(0,710),ylim=(0,82),xticks=[0,200,450,700],yticks=range(0,81,20),xlabel="Tick")
    panel.letter(295,8,"c")
    panel.title(379,8,"Loaded for bank 0")
    for j,(run,lbl,name,image,col) in enumerate(zip(scene,["Zone","Adaptive"],["ZoneCap","Adaptive"],
                                                    ["zone","adaptive"],[ORANGE,BLUE])):
        x=j*147.7
        a=panel.ax(x,16,147.5,152)
        a.imshow(plt.imread(SRC/(image+".png")),interpolation="none")
        a.set_axis_off()
        panel.letter(x+1.5,8,"ab"[j])
        panel.title(x+75,8,name)
        _,dest,times,_,_=selected[("PIBT",80000,"F",lbl)]
        y=times[dest==0]
        load=(np.bincount(y[:,3],minlength=701)[:701]-np.bincount(y[:,4],minlength=701)[:701]).cumsum()
        ref=t[t.method==run["method"]].sort_values("tick")
        np.testing.assert_array_equal(ref.loaded_bank0,load)
        assert load[-1]==sum(r["loaded"] and r["bank0"] for r in run["robots"])
        ax.step(np.arange(701),load,where="post",lw=1.15,color=col,ls="-" if j==0 else (0,(3,1.2)))
        ax.plot(700,load[-1],"o",ms=3.9,mec=WHITE,mew=.5,color=col,clip_on=False)
        ax.annotate(str(load[-1]),(700,load[-1]),xytext=(4,0),textcoords="offset points",
                    va="center",fontsize=9.25,weight="bold",color=col,annotation_clip=False)
    panel.legend([Line2D([],[],color=ORANGE,label="ZoneCap"),Line2D([],[],color=BLUE,ls="--",
                  label="Adaptive")],24,374,columnspacing=1.0,handlelength=1.42)
    panel.save("fig01")


def opening():
    x=derived("reopening")
    f=derived("queue_floor").dropna(subset=["cut"])
    r=f[(f.planner=="PIBT") & (f.seed==80000)].iloc[0]
    u,v=int(r.cut),int(r["first"])
    q=x[x.tick.between(155,496)]
    c=Canvas(153)
    c.letter(1.5,8,"a")
    c.title(155,8,"Bank 0 commitments")
    c.letter(297,8,"b")
    c.title(384,8,"Release pause")
    a=c.ax(33,39,241,83,"y")
    a.axvspan(u,v,facecolor=shade(ORANGE,.085),zorder=-.2)
    a.set(xlim=(155,496),ylim=(-4,52),yticks=[0,12,24,36,48],xticks=[u,300,400,v],
          ylabel="Orders",xlabel="Tick")
    for t in [u,v]:
        a.axvline(t,color=GRAY,lw=.68,ls=":",zorder=1)
    for col,co,lw,ls,name in [("before",BLUE,2.5,"-","Committed"),("loaded",ORANGE,1.05,"-","Loaded"),
                               ("limit",INK,1.05,(0,(4,2.2)),"Limit")]:
        # Intermittent open markers identify the thinner line during overlap.
        extra=dict(marker="o",ms=3.2,mew=.82,mfc=WHITE,mec=co,markevery=(12,39)) if col=="loaded" else {}
        a.step(q.tick,q[col],where="post",color=co,lw=lw,ls=ls,label=name,**extra)
    a.scatter(q.tick[q.releases>0],[-1.3]*sum(q.releases>0),marker="|",s=12,color=TEAL,lw=1)
    a.plot(v,q.loc[q.tick==v,"before"].iloc[0],marker="D",mfc=WHITE,mec=BLUE,ms=4.6,mew=.92,zorder=5)
    hs=a.get_legend_handles_labels()[0]+[Line2D([],[],marker="|",color=TEAL,ls="",label="Release")]
    c.legend(hs,24,149,columnspacing=1.1,handlelength=1.5)
    b=c.ax(344,31,102,91,"x")
    b.set(ylim=(-.5,1.75),yticks=[0,1],yticklabels=PLANNERS[::-1],xlim=(145,375),
          xticks=[160,220,280,340],xlabel="Ticks")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y",length=0,pad=5)
    for j,p in enumerate(PLANNERS):
        dt=f[f.planner==p].closed.values
        assert len(dt)==20
        y=1-j
        # Deterministic symmetric stacking in screen coordinates. Never move a data value.
        placed=[]
        for v0 in sorted(dt):
            for h in [0,.115,-.115,.23,-.23,.345,-.345,.46,-.46]:
                if all(((v0-v1)*102/230)**2+((h-h1)*91/2.25)**2>4.25**2 for v1,h1 in placed):
                    placed.append((v0,h))
                    break
            else:
                raise RuntimeError("not enough vertical space for the points")
        b.scatter([p[0] for p in placed],[y+p[1] for p in placed],s=13.5,marker=markers[j],
                  facecolors=pc[j] if not j else WHITE,edgecolors=pc[j],lw=.74,zorder=3)
        med=np.median(dt)
        b.plot([med,med],[y-.365,y+.365],color=INK,lw=1.3,zorder=2)
        b.text(med,y+.58,f"{med:g}",ha="center",clip_on=False,
               va="center",fontsize=8.15,weight="bold",color=INK)
    c.save("fig04")


def gates():
    data=read("stats_tables")
    x=data[data.family_id=="F2"]
    assert len(x)==14
    c=Canvas(120)
    c.legend([point(p,j) for j,p in enumerate(PLANNERS)],7)
    specs=[("short_bank","Pickup","Short",(-50,3),[-50,-25,0]),
           ("l1_pick","Bank","Waves",(-1050,55),[-1000,-500,0]),
           ("l2_pick","Bank","Slowdown",(-270,14),[-250,-125,0]),
           ("l2_dwell","Feedback","Slowdown",(-64,3),[-60,-30,0])]
    for i,(key,test,reg,lim,ticks) in enumerate(specs):
        left=33+i*108
        c.letter(left-18,23,"abcd"[i])
        c.title(left+42,23,reg+" · "+test)
        a=c.ax(left,35,88,50)
        a.set(xlim=lim,xticks=ticks,ylim=(-.51,1.51),yticks=[1,0],
              yticklabels=["6Z","Kiva"] if i==0 else ["",""])
        a.axvline(0,color=GRAY,lw=.85)
        a.tick_params(axis="y",length=0,pad=6)
        a.spines["left"].set_visible(False)
        for y,layout in zip([1,0],[BASE,KIVA]):
            z=x[(x.layout==layout)&x.id.str.endswith("_"+key)]
            if not len(z):
                assert i==0 and not y
                a.text(np.mean(lim),y,"—",ha="center",va="center",color=GRAY)
                continue
            for j,p in enumerate(PLANNERS):
                r,=z[z.planner==p].itertuples()
                dot_range(a,r.mean_diff,y+.15-.30*j,r.bca_low,r.bca_high,j)
    c.lab(128,111,"Change in mean time (ticks)",ha="center")
    c.lab(345,111,"Change in spillover (ticks)",ha="center")
    c.save("fig05")


def phases():
    q=derived("phase_means")
    m=derived("matched_orders")
    c=Canvas(221)
    c.letter(1,8,"a")
    c.title(174,8,"Time from arrival to delivery")
    c.letter(293,8,"b")
    c.title(380,8,"Matched orders")
    c.legend([Patch(facecolor=k,label=n) for k,n in zip(PHASE_COLORS,PHASES)],24,174,
             handlelength=1.4,columnspacing=1.35)
    for text in c.fig.legends[0].get_texts():
        text.set_style("italic")
    shades=[TEAL,"#D5DFE6",ORANGE]
    c.legend([Patch(facecolor=k,edgecolor=WHITE,hatch="////" if h==2 else None,label=n)
              for h,(k,n) in enumerate(zip(shades,["Faster","Tied","Slower"]))],24,380,
             handlelength=1.15,columnspacing=.95)
    rows=4
    a=c.ax(86,34,191,157,"x")
    b=c.ax(319,34,127,157,"x")
    a.set(xlim=(0,342),xticks=[0,100,200,300],xlabel="Ticks")
    b.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Share of orders (%)")
    for ax in [a,b]:
        ax.set(ylim=(rows*3.8-.85,-.79),yticks=[])
        ax.spines["left"].set_visible(False)
        for j in range(1,4):
            ax.axhline(j*3.8-.9,color=HAIR,lw=.47)
    for j,p in enumerate(PLANNERS):
        for i,group in enumerate(GROUPS):
            base=(j*2+i)*3.8
            a.text(-151,base+.49,p,ha="left",va="center",fontsize=8.2,weight="bold",color=pc[j])
            a.text(-151,base+1.53,group,ha="left",va="center",fontsize=8.35)
            for k,(name,short) in enumerate(zip(["Static","Adaptive","Pair"],["Static","Adaptive","Two"])):
                r=q[(q.regime=="F") & (q.planner==p)&(q.group==group)&(q.policy==name)]
                assert len(r)==20
                vec=r[PHASES].mean()
                a.text(-8,base+k,short,ha="right",va="center",fontsize=8)
                left=0.
                for amount,color in zip(vec,PHASE_COLORS):
                    a.barh(base+k,amount,left=left,height=.76,color=color)
                    left+=amount
                if k:
                    z=m[(m.regime=="F")&(m.planner==p)&(m.group==group)&(m.policy==name)]
                    x=z[["faster","same","slower"]].sum()
                    assert len(z)==20 and x.sum()==z.n.sum()
                    y=base+.22+1.55*(k-1)
                    b.text(-3,y,["S→A","A→2"][k-1],ha="right",va="center",fontsize=8.05)
                    start=0
                    for l,(size,color) in enumerate(zip(100*x/x.sum(),shades)):
                        b.barh(y,size,left=start,height=1.05,color=color,edgecolor=WHITE,lw=0,
                               hatch="////" if l==2 else None)
                        start+=size
    c.save("fig06")


def groups():
    x=derived("phase_means")
    x=x[(x.regime=="F")& x.policy.isin(["Static","Adaptive","Pair"])]
    c=Canvas(232)
    c.title(134,8,"Static to Adaptive")
    c.title(351,8,"Adaptive to Two")
    for j,p in enumerate(PLANNERS):
        for i,(base,alt) in enumerate([("Static","Adaptive"),("Adaptive","Pair")]):
            b=x[(x.planner==p)&(x.policy==base)].pivot(index="seed",columns="group",values="n")[GROUPS]
            y=x[x.planner==p].pivot(index="seed",columns=["policy","group"],values="W")
            v=(y[base][GROUPS]-y[alt][GROUPS])*b.div(b.sum(axis=1),axis=0)
            assert len(v)==20
            dx,dy=v.to_numpy().T
            means=derived("cohort_savings")
            pair=means[(means.planner==p)&(means.base==(STAT,AD[0])[i])]
            assert len(pair)==1 and np.isclose(v.sum(axis=1).mean(),pair.saving.iloc[0],rtol=0,atol=1e-9)
            L,T=50+217*i,21+100*j
            c.letter(L-31,T+2,"abcd"[j*2+i])
            a=c.ax(L,T,178,77)
            if i:
                xr,yr=(-3,64),(-3,56)
                xt,yt=[0,20,40,60],[0,15,30,45]
            elif not j:
                xr,yr=(-9.5,1),(-4,76)
                xt,yt=[-9,-6,-3,0],[0,20,40,60]
            else:
                xr,yr=(-9.5,1),(-3,13)
                xt,yt=[-9,-6,-3,0],[0,4,8,12]
            assert dx.min()>xr[0] and dx.max()<xr[1] and dy.min()>yr[0] and dy.max()<yr[1],(p,base,dx.min(),dx.max(),dy.min(),dy.max())
            a.set(xlim=xr,ylim=yr,xticks=xt,yticks=yt)
            a.spines[["bottom","left"]].set_visible(False)
            a.tick_params(length=0)
            a.axhline(0,color=GRAY,lw=.65);a.axvline(0,color=GRAY,lw=.65)
            if not i:
                a.plot(xr,[-x0 for x0 in xr],color=GRAY,lw=.82,ls=(0,(4,2)))
            a.scatter(dx,dy,color=pc[j],marker=markers[j],s=22,alpha=.73,linewidths=.48,
                      edgecolors=WHITE,zorder=3)
            a.plot(dx.mean(),dy.mean(),marker="D",mec=INK,mfc=WHITE,ms=5.5,mew=1,zorder=5)
            a.text(.09 if i else .03,.91,p,transform=a.transAxes,va="top",ha="left",weight="bold",color=pc[j])
    c.lab(5,112,"Other banks (ticks saved per warehouse order)",ha="center",rotation=90)
    c.lab(237,223,"Bank 0 (ticks saved per warehouse order)",ha="center")
    c.save("fig07")
