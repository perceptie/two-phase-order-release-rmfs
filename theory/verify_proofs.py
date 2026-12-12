#!/usr/bin/env python3
"""Check the local obligations in PROOFS_DOSSIER.md. Requires sympy and z3-solver."""
from fractions import Fraction
from math import ceil, floor
from struct import pack, unpack
import platform

import sympy as sp
import z3


def exact_identities():
    a, p, l, x, tp, tl, s, d, travel, pre, buf = sp.symbols("a p l x tp tl s d travel pre buf")
    theta, relief, spill, tard, gamma, r, cost, priority = sp.symbols("theta relief spill tard gamma r cost priority")
    f0, f1, h0, h1, t0, t1, base, alt, all_, ra = sp.symbols("f0 f1 h0 h1 t0 t1 base alt all_ ra")
    gain = theta * relief - (1-theta) * spill + gamma * tard
    threshold = gain/r
    ids = {
        "S01 phase weighting": l+a*p - (a*(l+p)+(1-a)*l),
        "S02 release increment": l+a*(p+1)-(l+a*p)-a,
        "S03 promotion increment": (l+1)+a*(p-1)-(l+a*p)-(1-a),
        "S04 delivery decrement": (l-1)+a*p-(l+a*p)+1,
        "S05 balanced occupation": x*(a*tp+tl)/(x*(tp+tl))-(a*tp+tl)/(tp+tl),
        "S06 apron-buffer inversion": (s/d*(travel+d+a*pre+buf*d/s)-s/d*(travel+d+a*pre))-buf,
        "S07 elapsed plus remaining": (x+1-s)+(d-1)-(x-s+d),
        "S08 EWMA error contraction": (3*x+d)/4-d-sp.Rational(3,4)*(x-d),
        "S09 net-flow conservation": (f0-x)+(f1+x)-(f0+f1),
        "S10 cohort decomposition": theta*(f0-f1)+(1-theta)*(h0-h1)+gamma*(t0-t1)
            - gain.subs({relief:f0-f1,spill:h1-h0,tard:t0-t1}),
        "S11 break-even substitution": (gain-r*cost).subs(cost,threshold),
        "S12 cost gap factorization": gain-cost*r-r*(threshold-cost),
        "S13 relief sensitivity": sp.diff(threshold,relief)-theta/r,
        "S14 spill sensitivity": sp.diff(threshold,spill)+(1-theta)/r,
        "S15 SLA price sensitivity": sp.diff(threshold,gamma)-tard/r,
        "S16 reassignment sensitivity": sp.diff(threshold,r)+gain/r**2,
        "S17 relative priority slope": sp.diff((theta*relief-priority*(1-theta)*spill+gamma*tard)/r,priority)+(1-theta)*spill/r,
        "S18 fixed versus two": base-(alt+cost*r)-r*((base-alt)/r-cost),
        "S19 all versus two": all_+cost*ra-(alt+cost*r)-(ra-r)*(cost-(alt-all_)/(ra-r)),
        "S20 share sensitivity": sp.diff(threshold,theta)-(relief+spill)/r,
    }
    for name, expr in ids.items():
        if sp.cancel(expr) != 0:
            raise AssertionError((name,expr))
        print("PASS",name)
    return len(ids)


def solver_obligations():
    count = 0

    def prove(name, hypotheses, conclusion):
        nonlocal count
        solver = z3.Solver()
        solver.add(*hypotheses)
        if solver.check() != z3.sat:
            raise AssertionError((name, "premises"))
        solver.add(z3.Not(conclusion))
        if solver.check() != z3.unsat:
            raise AssertionError((name, solver.sexpr()))
        print("PASS", name)
        count += 1

    pos = lambda x: z3.If(x > 0, x, 0)
    B,A,D,M,Q,U,F,N,C,R,H = z3.Ints("B A D M Q U F N C R H")
    prove("Z01 fault backlog and assignments",
          [Q>=0,U>=0,F>=0,D<=M,B+A-D==Q+U+F],
          z3.And(Q+U+F>=pos(B+A-M),F>=pos(pos(B+A-M)-Q-U)))
    prove("Z02 global-cap residual", [F<=R,H>=0,H+R<=C,F<=N], z3.And(F<=C,F<=N,H<=C-R))
    f1,f2,h1,h2,c1,c2=z3.Ints("f1 f2 h1 h2 c1 c2")
    prove("Z03 origin-cap summation step", [f1+h1<=c1,f2+h2<=c2,h1>=0,h2>=0],
          z3.And(f1+f2<=c1+c2,h1<=c1-f1))
    ell,i0,I,dh=z3.Ints("ell i0 I dh")
    prove("Z04 integral robot-time packing",[ell>=1,I>=0,(dh-i0)*ell<=I],dh<=i0+I/ell)
    busy=z3.Int("busy")
    prove("Z05 healthy waiting integrand",[Q==B+A-D-busy,Q>=0,D<=M,busy<=N-F],Q>=pos(B+A-M-N+F))
    a,p,l,k,h,z=z3.Reals("a p l k h z")
    cone=[a>0,a<=1,p>=0,l>=0]
    prove("Z06 weighted guard",[ *cone,l+a*p<k],a*(l+p)<k)
    prove("Z07 pure pre-pick ceiling", [a>0,k>0,a*(h-1)<k,k<=a*h,z3.Or(p<=h-1,p>=h)],(a*p<k)==(p<h))
    tp,tl=z3.Reals("tp tl")
    prove("Z08 balanced ratio bounds",[a>0,a<=1,tp>=0,tl>=0,tp+tl>0],z3.And(a*(tp+tl)<=a*tp+tl,a*tp+tl<=tp+tl))
    prove("Z09 commitment barrier",cone+[l+p>=h,a*h>=k],l+a*p>=k)
    j,m=z3.Ints("j m")
    prove("Z10 integer post-release bound",[j<m],j+1<=m)
    prove("Z11 pickup conserves commitments",[p>=1,l>=0],(p-1)+(l+1)==p+l)
    n,p0,n1,p1=z3.Ints("n p0 n1 p1")
    prove("Z12 progress rank from last arrival",[0<=p0,p0<=n,n<=m,0<=p1,p1<=n1,n1<=n,
          z3.Or(n1<n,z3.And(n1==n,p1<p0))],n1*(m+1)+p1<n*(m+1)+p0)
    prove("Z13 empty-system eligibility",[C>0,c1>0,c2>=4],z3.And(0<C,0<c1,0<c2))
    e,obs=z3.Reals("e obs")
    prove("Z14 EWMA cannot exceed both samples",[e>=0,obs>=0],(3*e+obs)/4<=z3.If(e>=obs,e,obs))
    mult=z3.RealVal("0.55")+z3.RealVal("0.70")*z
    prove("Z15 live residual envelope",[z>=0,z<=1],z3.And(mult>=z3.RealVal("0.55"),mult<=z3.RealVal("1.25")))
    la,lb,ma,mb,y,xa,xb=z3.Reals("la lb ma mb y xa xb")
    flow=[ma>0,mb>0,xa==la-y,xb==lb+y,xa>=0,xb>=0,xa<=ma,xb<=mb]
    prove("Z16 transfer corridor",flow,z3.And(y>=la-ma,y<=mb-lb))
    prove("Z17 lower endpoint iff primary saturated",flow,(y==la-ma)==(xa==ma))
    sa,sb,lam=z3.Reals("sa sb lam")
    prove("Z18 ideal-fluid drift",[sa>=0,sb>=0,ma>0,mb>0,lam>=0,lam<ma+mb],
          (ma+mb)*(lam*z3.If(sa<sb,sa,sb)-ma*sa-mb*sb)<=-(ma+mb-lam)*(ma*sa+mb*sb))
    prove("Z19 positive-orthant norm",[sa>=0,sb>=0],(sa+sb)**2>=sa**2+sb**2)
    rho,r,ra,g,ga,b,lo,hi=z3.Reals("rho r ra g ga b lo hi")
    cd=z3.Real("cd")
    prove("Z20 strict break-even equivalence",[cd>0,r>0,g==r*b],(cd*(g-r*rho)>0)==(rho<b))
    prove("Z21 zero reassignment",[r==0],g-r*rho==g)
    relief,spill,theta=z3.Reals("relief spill theta")
    prove("Z22 spillover loss",[theta>0,theta<1,(1-theta)*spill>theta*relief],theta*relief-(1-theta)*spill<0)
    wlo,whi=z3.Reals("wlo whi")
    prove("Z23 priority tightening",[r>0,theta>0,theta<1,spill>0,whi>wlo],(whi-wlo)*(1-theta)*spill/r>0)
    band=[r>0,ra>r,ra<=1,g==r*hi,ga==(ra-r)*lo]
    prove("Z24 strict dominance band",band,z3.And(g-r*rho>0,(ra-r)*rho-ga>0)==z3.And(lo<rho,rho<hi))
    prove("Z25 boundary ties",band,z3.And(g-r*hi==0,(ra-r)*lo-ga==0))
    prove("Z26 equal-slope comparison",[ra==r],((ra-r)*rho-ga>0)==(ga<0))
    prove("Z27 reverse slope",[ra<r,ga==(ra-r)*lo],((ra-r)*rho-ga>0)==(rho<lo))
    prove("Z28 nonempty feasible band",[hi>0,hi>lo],z3.And((hi+z3.If(lo>0,lo,0))/2>=0,
          (hi+z3.If(lo>0,lo,0))/2>lo,(hi+z3.If(lo>0,lo,0))/2<hi))
    prove("Z29 necessary positive band width",[rho>=0,rho<hi,rho>lo],z3.And(hi>0,hi>lo))
    prove("Z30 feasible zero price",band+[lo<0,hi>0],z3.And(g>0,-ga>0))
    # Fixed priority on the late portion of the order loss, with ordinary waiting billed separately.
    base_delay, late0, lateh, gamma, unit = z3.Reals("base_delay late0 lateh gamma unit")
    def priority_gain(v):
        return base_delay+gamma*unit*(theta*late0-v*(1-theta)*lateh)
    prove("Z31 convex SLA priority slope",[gamma>0,unit>0,r>0,lateh>0,theta>0,theta<1,whi>wlo],
          priority_gain(whi)/r < priority_gain(wlo)/r)
    return count


def f32(x):
    return unpack("=f",pack("=f",x))[0]


def machine_boundaries():
    states = 0
    for alpha in (Fraction(1),Fraction(7,20)):
        weight = f32(alpha)
        for k in range(4,513):
            h = ceil(k/alpha)
            # A boundary shell suffices: holding either component fixed, the guard is monotone.
            for p in range(h+1):
                l = h-p
                # Both intermediates are exact in binary64 on this finite domain.
                if min(f32(l+f32(weight*p)),f32(l+weight*p)) < k:
                    raise AssertionError((alpha,k,l,p))
            if f32(weight*(h-1)) >= k:
                raise AssertionError((alpha,k,"missing attainable pure-pre state"))
            states += h+2
    # C++ positive lround after binary32 dwell scaling, Python rint ties to even at epoch projection.
    cases = [(4,16,4),(24,16,6),(30,16,8),(256,16,64),(48,4,48),(48,2,48)]
    for b,d,expected in cases:
        val = f32(b*min(1., f32(4/max(4,d))))
        if max(4,floor(val+0.5)) != expected:
            raise AssertionError((b,d,val,expected))
    print(f"PASS F01 barrier and predecessor: {states} state/cap/weight cases, 1018 cap/weight pairs")
    print(f"PASS F02 dwell rounding: {len(cases)} cases")
    return states,len(cases)


def native_examples():
    """Exercise actual C++ entry points on a small common demand stream. No model checkpoints."""
    import sys
    from pathlib import Path
    import numpy as np
    from contextlib import ExitStack

    root = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(root / "src/rmfs_release"))
    from common import MAIN, active_banks, configure, episode_settings, resource_obs, wh

    mapping = wh.map_info(MAIN)
    nodes = mapping["cell_node"]
    bank0 = active_banks(mapping)[0]
    stations = mapping["stations"]
    target = stations[nodes[stations] == bank0][0]
    # Equal-origin contention distinguishes shared CONWIP slots from per-origin slots.
    orders = np.array([[i,np.flatnonzero(nodes == i%2)[i//2],target,i//16,0,i%2]
                       for i in range(24)],dtype=np.int32)
    for planner, alpha in (("PIBT",1.),("TG-PIBT",.35)):
        def create():
            return wh.Simulation(MAIN,80,planner,10002,orders=orders,pick_dwell=4,drop_dwell=4)

        for method in ("CONWIP+FlowTA","ZoneCap+FlowTA"):
            with create() as sim:
                sim.step(method,4/80 if method.startswith("CONWIP") else 4.)
                released = sim.state("events")[:,0] == 0
                expected_ids = np.arange(4 if method.startswith("CONWIP") else 8)
                if not np.array_equal(np.flatnonzero(released),expected_ids):
                    raise AssertionError((method,planner,released))
                print("PASS native",planner,method,len(expected_ids),"releases at tick 0")

        with ExitStack() as stack:
            normal,slow = [stack.enter_context(create()) for _ in range(2)]
            for sim,dwell in ((normal,-1),(slow,16)):
                configure(sim,9,8,12,alpha)
                episode_settings(sim,300,1,dwell,0,299,0)
            for tick in range(300):
                snapshots = []
                for sim in (normal,slow):
                    snapshots.append((*sim.observe(),sim.state("events"),sim.state("robots"),
                                      sim.state("dwell_rem"),resource_obs(sim),sim.causal_demand()))
                left,right = snapshots
                if not all(np.array_equal(x,y) for x,y in zip(left,right)):
                    robots = right[3]
                    rem0,rem1=left[4],right[4]
                    entered=(rem1==16) & (rem0==4) & (robots[:,2]>=0) & (nodes[robots[:,0]]==bank0)
                    if not (entered.any() and left[5][bank0,2]==4 and right[5][bank0,2]==16):
                        raise AssertionError(("pre-entry divergence",planner,tick))
                    print("PASS native",planner,"equal observable prefix until first unequal service entry at",tick)
                    break
                for sim in (normal,slow):
                    sim.step("Imm+FlowTA")
            else:
                raise AssertionError(("no service witness",planner))



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="also check native v3 cap and dwell traces (requires NumPy and the built v3 library)")
    args = parser.parse_args()
    print("Python",platform.python_version(),"SymPy",sp.__version__,"Z3",z3.get_version_string())
    ns = exact_identities()
    nz = solver_obligations()
    nf,nc = machine_boundaries()
    if args.native:
        native_examples()
    print(f"TOTAL SymPy {ns}/{ns}, Z3 {nz}/{nz}, binary32 {nf+nc}/{nf+nc} ({nf} guard + {nc} dwell)")

