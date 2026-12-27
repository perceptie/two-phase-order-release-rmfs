"""Analytic line segments and convex regions from the cost coefficients."""
from theme import *

def inputs(planner,h):
    x=derived("cost_coefficients")
    f=x[(x.planner==planner)&(x.fault==1)&(x.hot==h)]
    a=f.set_index("method").loc[AD,["W","r","T"]].to_numpy()
    assert a.shape==(4,3)
    return a


def segments(a,upper=400):
    w,r,t=a.T
    cuts=sorted({0.,float(upper)}|{u for i in range(4) for j in range(i)
                               if r[j]!=r[i] and 0<(u:=(w[j]-w[i])/(r[i]-r[j]))<upper})
    sol=[]
    for left,right in zip(cuts,cuts[1:]):
        k=(w+(left+right)/2*r).argmin()
        if sol and sol[-1][0]==k:
            sol[-1][2]=right
        else:
            sol.append([k,left,right])
    for k,x,y in sol:
        for u in [x,y]:
            cost=w+r*u
            assert cost[k]-cost.min()<1e-8
    return sol


def prices():
    c=Canvas(217)
    from matplotlib.legend_handler import HandlerTuple
    patterns=[None,"///","oo","..."]
    handles=[(Line2D([],[],color=v,ls=s,lw=1.5),
              Patch(facecolor=v,edgecolor=WHITE,hatch=patterns[i],lw=.35))
             for i,(s,v) in enumerate(zip(RULE_STYLES,RULE_COLORS))]
    c.fig.legend(handles,RULE_NAMES,ncols=4,loc="center",bbox_to_anchor=(.5,1-7/c.h),
                 handler_map={tuple:HandlerTuple(ndivide=None,pad=.33)},handlelength=4.55,
                 borderpad=0,columnspacing=1.6)
    for j,(p,h) in enumerate(zip(PLANNERS,[.40,.85])):
        x=39+223*j
        c.letter(x-37,24,"ab"[j])
        c.title(x+90,24,"PIBT  ·  Hotspot "+f"{h:.2f}")
        a=c.ax(x,36,180,73,"y")
        a.set(xlim=(0,400),xticks=[0,100,200,300,400])
        a.set(ylim=(70,376) if not j else (160,600),
              yticks=[100,180,260,340] if not j else [200,320,440,560])
        if not j:
            a.set_ylabel("Cost (ticks/order)")
        stats=inputs("PIBT",h)
        for (w,r,t),co,sty in zip(stats,RULE_COLORS,RULE_STYLES):
            a.plot([0,400],[w,w+400*r],lw=.98,ls=sty,color=co)
        for k,l,u in segments(stats):
            v=np.array([l,u])
            w,r,t=stats[k]
            a.plot(v,w+v*r,color=RULE_COLORS[k],lw=2.6,solid_capstyle="butt",zorder=4)
            # The winning stretches retain their own identifiers in monochrome.
            loc = ({3:76,1:196,0:332} if not j else {3:150,0:373})[k]
            assert l < loc < u
            a.annotate(RULE_NAMES[k],(loc,w+loc*r),xytext=(0,-8 if not j else -10),
                       va="center",ha="center",textcoords="offset points",fontsize=8.1,
                       color=INK,weight="bold",zorder=5,
                       bbox=dict(facecolor=WHITE,edgecolor="none",pad=.40))
            if u<400:
                a.plot(u,w+u*r,marker="o",ms=4.85,mfc=WHITE,mec=INK,mew=.87,zorder=5)
        c.letter(x-37,132,"cd"[j])
        c.title(x+90,132,p)
        b=c.ax(x,142,180,45)
        probs=[.20,.40,.65,.85]
        b.set(yticks=range(4),yticklabels=[f"{q:.2f}" for q in probs],
              ylim=(3.58,-.58),xlim=(0,400),xticks=[0,100,200,300,400])
        if not j:
            b.set_ylabel("Hotspot")
        b.tick_params(axis="y",length=0)
        b.spines["left"].set_visible(False)
        for y,q in enumerate(probs):
            for k,l,u in segments(inputs(p,q)):
                b.barh(y,u-l,height=.82,left=l,color=RULE_COLORS[k],lw=.5,edgecolor=WHITE,
                       hatch=patterns[k])
    c.lab(233,210,"Fee (ticks per reassignment)",ha="center")
    c.save("fig08")


def halfplane(vertices,normal):
    """Convex clipping against the exact pairwise cost inequality."""
    result=[]
    for start,end in zip(vertices,vertices[1:]+vertices[:1]):
        y0=normal @ np.r_[1.,start]
        y1=normal @ np.r_[1.,end]
        if y0<=0:
            result.append(start)
        if (y0<0<y1) or (y1<0<y0):
            result.append(start+y0/(y0-y1)*(end-start))
    return result


def regions():
    plt.rcParams.update({"mathtext.fontset":"custom", "mathtext.it":family+":italic",
                         "mathtext.rm":family, "mathtext.bf":family+":bold"})
    c=Canvas(158)
    xl,yl=820,9
    z=derived("penalty_regions")
    for j,p in enumerate(PLANNERS):
        a=inputs(p,.65)
        left=27+223*j
        c.letter(left-25,7,"ab"[j])
        c.title(left+96,7,p)
        ax=c.ax(left,18,194,111)
        ax.set(xlim=(0,xl),ylim=(0,yl),xticks=np.arange(0,801,200),yticks=np.arange(0,10,2))
        if j==0:
            ax.set_ylabel(r"Tardiness premium, $\gamma$",parse_math=True)
        area=0.
        for i,line in enumerate(a):
            pts=[np.array(u,dtype=float) for u in [[0,0],[xl,0],[xl,yl],[0,yl]]]
            for k,other in enumerate(a):
                if k!=i:
                    pts=halfplane(pts,line-other)
            if not pts:
                assert i==2
                continue
            x,y=np.array(pts).T
            area+=.5*abs(x@np.roll(y,1)-np.roll(x,1)@y)
            for v in pts:
                costs=a@np.r_[1.,v]
                assert costs[i]-costs.min()<1e-9
            col=RULE_COLORS[i]
            ax.add_patch(Polygon(pts,closed=True,facecolor=shade(col,[.18,.38,.15,.19][i]),
                                 edgecolor="none",lw=0))
            for A,B in zip(pts,pts[1:]+pts[:1]):
                if any(A[i]==B[i] and A[i] in [0,(xl,yl)[i]] for i in [0,1]):
                    continue
                ax.plot([A[0],B[0]],[A[1],B[1]],lw=.93,color=INK)
        assert abs(area-xl*yl)<1e-7
        ax.axvline(400,color=GRAY,lw=.8,ls=(0,(3.4,2.5)))
        row,=z[(z.planner==p)&(z.hot==.65)].itertuples()
        ax.plot(row.rho_at_entry,row.inf_gamma,"o",color=INK,mfc=WHITE,mew=1,ms=5)
        for k,x,y in [(0,675,2.2),(1,538 if not j else 450,6.8 if not j else 8.32),(3,165,4.6)]:
            assert (a@np.array([1,x,y])).argmin()==k
            ax.text(x,y,RULE_NAMES[k],weight="bold",color=INK,fontsize=9,va="center",ha="center")
    c.lab(233,151,r"Fee, $\rho$ (ticks per reassignment)",ha="center",parse_math=True)
    c.save("fig09")
