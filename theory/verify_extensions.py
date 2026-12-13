"""Arithmetic and induction steps for the conditional waiting and pricing results."""
from verify_proofs import f32
import z3 as z


def loaded_shells():
    """Check strict admission at every fixed loaded count below the threshold."""
    cases=0
    for a in (7,20):
        weight=f32(a/20)
        for k in range(4,513):
            for l in range(k):
                p=(20*(k-l)+a-1)//a
                for before in (p-1,p):
                    exact=20*l+a*before<20*k
                    split=f32(l+f32(weight*before))<k
                    fused=f32(l+weight*before)<k
                    if not (exact==split==fused==(before==p-1)):
                        raise AssertionError((a,k,l,before))
                cases+=1
    print("Fixed loaded counts:",cases,"triples,",2*cases,"guard states, both evaluations")


def check(label,assumptions,claim):
    s=z.Solver()
    s.add(*assumptions)
    if s.check()!=z.sat:
        raise AssertionError(("empty premises",label))
    s.add(z.Not(claim))
    if s.check()!=z.unsat:
        raise AssertionError((label,s.sexpr()))
    print("PASS",label)


def induction():
    q,q0,a,b,l,c,r=z.Ints("q q0 a b l c r")
    hi=lambda i,j:z.If(i>=j,i,j)
    lo=lambda i,j:z.If(i<=j,i,j)
    pos=lambda x:hi(x,0)
    old=b-q-a
    old_relaxed=b-q0-a
    # q and q0 are the post-scan queues at the previous tick. At the new
    # scan, q+a is the queue before any releases, and b is the backlog.
    premises=[q>=q0,q0>=0,a>=0,l>=0,c>=l,old>=l]
    actual=premises+[r>=0,r<=q+a,z.Or(r==0,old+r<=c)]
    floor=lo(q0+a,pos(b-c))
    greedy=q0+a-floor
    check("queue induction",actual,q+a-r>=floor)
    check("relaxed feasibility",premises,z.And(greedy>=0,greedy<=q0+a,
          old_relaxed>=l,z.Or(greedy==0,old_relaxed+greedy<=c)))
    check("no unused room when relaxed queue is positive",premises,
          z.Implies(floor>0,old_relaxed+greedy>=c))
    check("greedy queue update",premises,greedy==lo(q0+a,pos(c-old_relaxed)))
    x,d,h,u=z.Ints("x d h u")
    check("decaying inherited stock",
          [d>=0,x<=hi(u,h),x-d>=0,r>=0,z.Or(r==0,z.And(x-d+r<=c,c<=h))],
          x-d+r<=hi(u-d,h))
    # m is 20 alpha. C is the last count reachable from below the gate.
    for m in (7,20):
        k,p=z.Ints("k p")
        cap=l+(20*pos(k-l)+m-1)/m
        check("strict gate with numerator "+str(m),[k>0,l>=0,p>=0],
              (20*l+m*p<20*k)==(l+p+1<=cap))
        check("uniform cap with numerator "+str(m),[k>0,l>=0,l<k],
              cap<=(20*k+m-1)/m)
    # Intersections in price space, for an arbitrary fixed tardiness penalty.
    u,v,w,rho=z.Reals("U L3 LA rho")
    bottom=hi(0,hi(v,w))
    wins=lambda p:z.And(p>=0,p<u,p>v,p>w)
    check("strict-price necessity",[wins(rho)],u>bottom)
    check("strict-price sufficiency",[u>bottom],wins((bottom+u)/2))


if __name__=="__main__":
    loaded_shells()
    induction()
