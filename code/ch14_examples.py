"""Chapter 14 verification: two-stage recourse, chance constraint, robust counterparts, CVaR, SAA."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import linprog
from sto_tools import *
c=np.array([4,5.]);q=np.array([9,12.]);v=np.array([2,3.]);a=np.array([1,2.]);cap=300
D=np.array([[60,40],[100,80],[140,120.]]);P=np.array([.3,.4,.3])
x,rp,cs=two_stage(c,q,v,a,cap,D,P);ws,wv,wx=wait_and_see(c,q,v,a,cap,D,P);xm,_,_=two_stage(c,q,v,a,cap,[P@D],[1.0]);eev=P@np.array([total_cost(xm,d,c,q,v) for d in D])
print("Ex14.1 RP x=%s cost %.1f | WS %.1f | EEV %.1f (plan %s) | EVPI %.1f VSS %.1f"%(x.round(0),rp,ws,eev,xm.round(0),rp-ws,eev-rp))
brute=min((float(P@np.array([total_cost((i,j),d,c,q,v) for d in D])),(i,j)) for i in range(201) for j in range(201) if i+2*j<=cap);print("       brute force over the integer grid:",brute)
cc=np.array([40,30.]);ab=np.array([3,2.]);A2=[np.array([1,1.]),np.array([1,0.])];b2=[45,35]
for al in (.9,.95):
    rhs=120-norm.ppf(al)*12;r=linprog(-cc,A_ub=[ab,*A2],b_ub=[rhs,*b2],bounds=[(0,None)]*2,method="highs");print("Ex14.2 alpha=%.2f labour limit %.2f plan %s profit %.1f"%(al,rhs,r.x.round(2),-r.fun))
ah=np.array([.6,.5]);xb,zb=robust_box(cc,ab,ah,120,A2,b2);xg,zg=robust_budget(cc,ab,ah,120,1,A2,b2);xe,ze=robust_ellipsoid(cc,ab,np.diag(ah),1.5,120,A2,b2,x0=[20,10])
print("Ex14.3 box %s %.1f | budget(1) %s %.1f | ellipsoid %s %.1f"%(xb.round(2),zb,xg.round(2),zg,xe.round(2),ze))
for lam in (0,1.):
    xc,oc,csc=two_stage(c,q,v,a,cap,D,P,cvar_alpha=.7,lam=lam);print("Ex14.5 lambda=%g plan %s E[cost] %.1f CVaR0.7 %.1f"%(lam,xc.round(0),oc,cvar(csc,P,.7)))
