import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, itertools, random, sympy as sp
from fractions import Fraction
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from ilp_tools import *
import generate_ch7_figures as G
R={}
def fm(x): return str(int(round(x))) if abs(x-round(x))<1e-9 else f"{x:.4g}"
def bb_table(log):
    L=["| Node | Parent | Branch | LP solution | LP value | Outcome |","|---|---|---|---|---|---|"]
    for l in log:
        L.append(f"| {l['id']} | {l['parent'] or '–'} | {l['branch']} | "+("—" if l['x'] is None else "("+", ".join(fm(v) for v in l['x'])+")")+" | "+("—" if l['z'] is None else fm(l['z']))+f" | {l['status']} |")
    return "\n".join(L)
def kn_table(log,idx):
    L=["| # | Partial decision | Value so far | Room left | Upper bound | Outcome |","|---|---|---|---|---|---|"]
    for k,(lab,val,room,ub,st) in enumerate(log,1): L.append(f"| {k} | {lab.replace('root','–')} | {fm(val)} | {fm(room)} | {fm(ub)} | {st} |")
    return "\n".join(L)
# ---- 7.1
best,log=branch_and_bound([8,5],[[1,1],[9,5]],[6,45]); R['EX71']=bb_table(log); G.lattice(); G.bb_tree(log,"fig07_bb_tree.png","Example 7.1 branch-and-bound tree")
# ---- 7.2 knapsack
v=[28,35,20,29,39]; w=[4,12,6,3,14]; b,lg,idx=knapsack_bb(v,w,18); R['EX72']=kn_table(lg,idx); R['EX72_ORDER']=", ".join(f"item {i+1} (v/w = {v[i]/w[i]:.2f})" for i in idx); R['EX72_BEST']=f"items {sorted(b[1])}, value {b[0]}"
# ---- 7.3 capital budgeting
npv=[14,11,9,8,6,5]; cost=[6,5,4,3,2,2]; plans=[]
for s in itertools.product([0,1],repeat=6):
    if sum(c*x for c,x in zip(cost,s))>14 or s[0]+s[1]>1 or s[2]>s[0] or sum(s)>4: continue
    plans.append((sum(a*x for a,x in zip(npv,s)),sum(a*x for a,x in zip(cost,s)),s))
plans.sort(reverse=True); R['EX73']="\n".join(["| Rank | Projects chosen | Cost | NPV |","|---|---|---|---|"]+[f"| {k} | {{{', '.join('P'+str(i+1) for i,x in enumerate(s) if x)}}} | {c} | **{z}** |" for k,(z,c,s) in enumerate(plans[:5],1)]); R['EX73_N']=len(plans)
# ---- 7.4 facility location
f=[20,25,18]; cij=np.array([[10,14,22,30],[24,12,11,16],[28,25,9,12]]); G.facility_gap()
sub=[]
for k in range(1,4):
    for S in itertools.combinations(range(3),k):
        sub.append((sum(f[i] for i in S)+sum(min(cij[i,j] for i in S) for j in range(4)),S,sum(f[i] for i in S)))
sub.sort(); R['EX74']="\n".join(["| Open sites | Fixed cost | Assignment cost | Total |","|---|---|---|---|"]+[f"| {{{', '.join(str(i+1) for i in S)}}} | {fx} | {t-fx} | {'**'+str(t)+'**' if k==0 else t} |" for k,(t,S,fx) in enumerate(sub)])
# ---- 7.5 gomory
def xspace(A,bv,cuts,names=("x1","x2")):
    x=sp.symbols(names); subs={}
    for i in range(len(A)): subs[sp.Symbol(f"s{i+1}")]=bv[i]-sum(A[i][j]*x[j] for j in range(2))
    res=[]
    for k,(co,f0) in enumerate(cuts,1):
        expr=sp.expand(sum(vv*sp.Symbol(nm).subs(subs) for nm,vv in co.items())-f0); subs[sp.Symbol(f"g{k}")]=expr; res.append(expr)
    return res
def gom_md(c,A,bv):
    out,t,cuts=gomory(c,A,bv,["x1","x2"]); xs=xspace(A,bv,cuts); parts=[]
    for k,(d,txt) in enumerate(out):
        parts.append(("**LP relaxation — simplex**" if k==0 else "**"+d+"**\n\n"+f"In the original variables this cut reads: ${'`'}{sp.latex(sp.nsimplify(-xs[k-1]))}\\le{sp.latex(sp.nsimplify(-xs[k-1].subs({sp.Symbol('x1'):0,sp.Symbol('x2'):0})))}{'`'}$"+"  \n*(derived by substituting the slack definitions)*" if False else "**"+d+"**")+"\n\n"+txt)
    return out,t,cuts,xs
out,t,cuts,xs=gom_md([2,3],[[5,1],[3,5]],[12,25])
def cutlines(xs):
    L=[]
    for k,g in enumerate(xs,1):
        a1=-g.coeff(sp.Symbol('x1')); a2=-g.coeff(sp.Symbol('x2')); rhs=g.subs({sp.Symbol('x1'):0,sp.Symbol('x2'):0}); L.append((int(a1),int(a2),int(rhs)))
    return L
cl=cutlines(xs); R['EX75']="\n\n".join(("**"+d.replace("**","")+"**\n\n" if k>0 else "**LP relaxation (simplex)**\n\n")+txt for k,(d,txt) in enumerate(out)); R['EX75_CUTS']="\n".join(f"* Cut {k}: ${'`'}{a}x_1+{b_}x_2\\le{r}{'`'}$" for k,(a,b_,r) in enumerate(cl,1))
G.gomory_fig([[5,1],[3,5]],[12,25],[2,3],cl,(1.5909,4.0455),(0,5),"fig07_gomory_cut.png","Example 7.5: two Gomory cuts reach the integer optimum",4)
# ---- 7.6 TSP
P=[(10,0),(6,3),(1,18),(20,1),(8,18),(7,3)]; D=np.array([[round(((a[0]-b_[0])**2+(a[1]-b_[1])**2)**.5) for b_ in P] for a in P]); R['EX76_D']="\n".join(["| |"+"".join(f" {j+1} |" for j in range(6)),"|---|"+"---|"*6]+[f"| **{i+1}** | "+" | ".join(str(D[i,j]) if i!=j else "–" for j in range(6))+" |" for i in range(6)])
tours=[]
for p in itertools.permutations(range(1,6)):
    if p[0]<p[-1]: tt=(0,)+p+(0,); tours.append((int(sum(D[tt[i],tt[i+1]] for i in range(6))),list(tt)))
tours.sort(); opt=tours[0]
nn=[0]
while len(nn)<6: nn.append(min((j for j in range(6) if j not in nn),key=lambda j:D[nn[-1],j]))
nn.append(0); nnl=int(sum(D[nn[i],nn[i+1]] for i in range(6)))
def two_opt(t):
    t=list(t); log=[]; imp=True
    while imp:
        imp=False
        for i in range(1,len(t)-2):
            for j in range(i+1,len(t)-1):
                old=D[t[i-1],t[i]]+D[t[j],t[j+1]]; new=D[t[i-1],t[j]]+D[t[i],t[j+1]]
                if new<old: t[i:j+1]=reversed(t[i:j+1]); log.append((i,j,int(old),int(new),list(t),int(sum(D[t[k],t[k+1]] for k in range(len(t)-1))))); imp=True; break
            if imp: break
    return t,log
t2,l2=two_opt(nn); R['EX76_NN']=" → ".join(str(x+1) for x in nn); R['EX76_NNL']=nnl; R['EX76_OPT']=" → ".join(str(x+1) for x in opt[1]); R['EX76_OPTL']=opt[0]
R['EX76_2OPT']="\n".join(f"{k}. Reverse the segment between positions {i+1} and {j+1}: replace edges of length {o} by edges of length {n_} → tour {' → '.join(str(x+1) for x in tt)} of length **{L_}**." for k,(i,j,o,n_,tt,L_) in enumerate(l2,1)) or "No improving 2-opt move."
R['EX76_2OPT_L']=l2[-1][5] if l2 else nnl
# MTZ check & assignment relaxation
nc=6; idxm={(i,j):k for k,(i,j) in enumerate([(i,j) for i in range(nc) for j in range(nc) if i!=j])}; nx_=len(idxm); nv=nx_+nc; c=[D[i,j] for (i,j) in idxm]+[0]*nc; Aeq=[];beq=[];Aub=[];bub=[]
for i in range(nc): r_=np.zeros(nv); [r_.__setitem__(idxm[(i,j)],1) for j in range(nc) if j!=i]; Aeq.append(r_); beq.append(1)
for j in range(nc): r_=np.zeros(nv); [r_.__setitem__(idxm[(i,j)],1) for i in range(nc) if i!=j]; Aeq.append(r_); beq.append(1)
for i in range(1,nc):
    for j in range(1,nc):
        if i!=j: r_=np.zeros(nv); r_[nx_+i]=1; r_[nx_+j]=-1; r_[idxm[(i,j)]]=nc-1; Aub.append(r_); bub.append(nc-2)
lb=[0]*nx_+[0]+[1]*(nc-1); ub=[1]*nx_+[0]+[nc-1]*(nc-1)
rm=milp(np.array(c,float),constraints=[LinearConstraint(np.array(Aub),-np.inf,np.array(bub)),LinearConstraint(np.array(Aeq),np.array(beq),np.array(beq))],integrality=[1]*nx_+[0]*nc,bounds=Bounds(lb,ub)); R['EX76_MTZ']=int(round(rm.fun))
ra=linprog(c[:nx_],A_eq=[r_[:nx_] for r_ in Aeq],b_eq=beq,bounds=[(0,1)]*nx_,method='highs'); R['EX76_ASSIGN']=int(round(ra.fun))
sol=[(i,j) for (i,j),k in idxm.items() if ra.x[k]>.5]; R['EX76_ASSIGN_ARCS']=", ".join(f"{i+1}→{j+1}" for i,j in sorted(sol))
G.tsp(P,D,opt,(nnl,nn),"fig07_tsp.png","Example 7.6: six cities",two=(t2,f"After 2-opt: {R['EX76_2OPT_L']}",G.PURPLE))
# ---- 7.7 cutting stock with column generation
Lr=100; wd=[45,36,31,14]; dem=[20,30,25,15]
allp=[p for p in itertools.product(*[range(Lr//x+1) for x in wd]) if 0<sum(a*b_ for a,b_ in zip(p,wd))<=Lr]
maxp=[p for p in allp if all(sum(a*b_ for a,b_ in zip(tuple(p[k]+(1 if k==j else 0) for k in range(4)),wd))>Lr for j in range(4))]
R['EX77_PAT']="\n".join(["| Pattern | "+" | ".join(f"{x} cm" for x in wd)+" | Used | Waste |","|---|---|---|---|---|---|---|"]+[f"| {k+1} | "+" | ".join(str(a) for a in p)+f" | {sum(a*b_ for a,b_ in zip(p,wd))} | {Lr-sum(a*b_ for a,b_ in zip(p,wd))} |" for k,p in enumerate(maxp)])
cols=[(2,0,0,0),(0,2,0,0),(0,0,3,0),(0,0,0,7)]; cg=[]
for it in range(1,12):
    Pm=np.array(cols).T; r=linprog(np.ones(len(cols)),A_ub=-Pm,b_ub=-np.array(dem),method='highs'); y=-r.ineqlin.marginals
    cand=max(allp,key=lambda p:(sum(a*b_ for a,b_ in zip(p,y)),-sum(p))); val=sum(a*b_ for a,b_ in zip(cand,y))
    cg.append((it,len(cols),r.fun,y.round(4).tolist(),cand,val))
    if val<=1+1e-9: break
    cols.append(cand)
R['EX77_CG']="\n".join(["| Iter | Columns in master | LP value | Dual prices $`y`$ | Best new pattern | Reduced-cost test (value of pattern vs 1) |","|---|---|---|---|---|---|"]+[f"| {it} | {nc_} | {z:.4f} | {y} | {p} | {v:.4f} {'> 1 → add' if v>1+1e-9 else '≤ 1 → STOP'} |" for it,nc_,z,y,p,v in cg])
rlp=linprog(np.ones(len(maxp)),A_ub=-np.array(maxp).T,b_ub=-np.array(dem),method='highs'); R['EX77_LP']=f"{rlp.fun:.4f}"
ri=milp(np.ones(len(maxp)),constraints=LinearConstraint(-np.array(maxp).T,-np.inf,-np.array(dem)),integrality=np.ones(len(maxp)),bounds=Bounds(0,np.inf)); solc=[(maxp[k],int(round(vv))) for k,vv in enumerate(ri.x) if vv>.5]; R['EX77_ILP']=int(round(ri.fun)); R['EX77_SOL']="; ".join(f"pattern {p} × {k}" for p,k in solc)
G.cutting(maxp,solc,wd,Lr,"fig07_cutting_stock.png")
# ---- practice
bst,lgp=branch_and_bound([5,4],[[1,1],[10,6]],[5,45]); R['P71']=bb_table(lgp); R['P71_BEST']=f"x = {[int(round(v)) for v in bst[0]]}, Z = {bst[1]:g}"; G.bb_tree(lgp,"fig_p7_1.png","P7.1 branch-and-bound tree")
bb2,l2k,idx2=knapsack_bb([10,40,30,50],[5,4,6,3],10); R['P72']=kn_table(l2k,idx2); R['P72_ORDER']=", ".join(f"item {i+1} (v/w = {[10,40,30,50][i]/[5,4,6,3][i]:.2f})" for i in idx2); R['P72_BEST']=f"items {sorted(bb2[1])}, value {bb2[0]}"
cover={1:[1,2],2:[2,3,4],3:[1,4,5],4:[3,5,6],5:[2,6],6:[4,5,6]}; Ac=np.zeros((6,6))
for i,T in cover.items():
    for j in T: Ac[j-1,i-1]=1
rl=linprog(np.ones(6),A_ub=-Ac,b_ub=-np.ones(6),bounds=[(0,1)]*6,method='highs'); R['P74_LP']=f"{rl.fun:.4g}"; R['P74_LPX']=rl.x.round(3).tolist()
G.setcover(Ac,[0,1,3],"fig_p7_4.png")
out5,t5,cuts5,xs5=gom_md([7,5],[[4,1],[4,5]],[10,29]); cl5=cutlines(xs5); R['P75']="\n\n".join(("**"+d.replace("**","")+"**\n\n" if k>0 else "**LP relaxation (simplex)**\n\n")+txt for k,(d,txt) in enumerate(out5)); R['P75_CUT']=f"{cl5[0][0]}x_1+{cl5[0][1]}x_2\\le{cl5[0][2]}"
G.gomory_fig([[4,1],[4,5]],[10,29],[7,5],cl5,(1.3125,4.75),(1,5),"fig_p7_5.png","P7.5: one Gomory cut",3)
# P7.6 5-city TSP
random.seed(21)
while True:
    Q=[(random.randint(0,20),random.randint(0,20)) for _ in range(5)]; D5=np.array([[round(((a[0]-b_[0])**2+(a[1]-b_[1])**2)**.5) for b_ in Q] for a in Q])
    tr=[]
    for p in itertools.permutations(range(1,5)):
        if p[0]<p[-1]: tt=(0,)+p+(0,); tr.append((int(sum(D5[tt[i],tt[i+1]] for i in range(5))),list(tt)))
    tr.sort(); n5=[0]
    while len(n5)<5: n5.append(min((j for j in range(5) if j not in n5),key=lambda j:D5[n5[-1],j]))
    n5.append(0); l5=int(sum(D5[n5[i],n5[i+1]] for i in range(5)))
    if tr[1][0]>tr[0][0] and l5>tr[0][0]*1.08 and len(set(D5[np.triu_indices(5,1)]))>=9: break
R['P76_D']="\n".join(["| |"+"".join(f" {j+1} |" for j in range(5)),"|---|"+"---|"*5]+[f"| **{i+1}** | "+" | ".join(str(D5[i,j]) if i!=j else "–" for j in range(5))+" |" for i in range(5)])
R['P76_TOURS']="\n".join(f"| {k} | {' → '.join(str(x+1) for x in t)} | {L_} |" for k,(L_,t) in enumerate(tr,1))
R['P76_NN']=" → ".join(str(x+1) for x in n5); R['P76_NNL']=l5; R['P76_OPT']=" → ".join(str(x+1) for x in tr[0][1]); R['P76_OPTL']=tr[0][0]; R['P76_GAP']=f"{100*(l5-tr[0][0])/tr[0][0]:.1f}"
# assignment relaxation
idx5={(i,j):k for k,(i,j) in enumerate([(i,j) for i in range(5) for j in range(5) if i!=j])}; c5=[D5[i,j] for (i,j) in idx5]; A5=[]
for i in range(5): r_=np.zeros(len(idx5)); [r_.__setitem__(idx5[(i,j)],1) for j in range(5) if j!=i]; A5.append(r_)
for j in range(5): r_=np.zeros(len(idx5)); [r_.__setitem__(idx5[(i,j)],1) for i in range(5) if i!=j]; A5.append(r_)
ra5=linprog(c5,A_eq=A5,b_eq=[1]*10,bounds=[(0,1)]*len(idx5),method='highs'); R['P76_LB']=int(round(ra5.fun)); R['P76_LBARCS']=", ".join(f"{i+1}→{j+1}" for (i,j),k in sorted(idx5.items()) if ra5.x[k]>.5)
G.tsp(Q,D5,tr[0],(l5,n5),"fig_p7_6.png","P7.6: five cities")
G.experiment()
tpl=open('/home/claude/new/ch7_template.md').read()
for k,v in R.items(): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl))
open('/home/claude/wiki/Ch07-Integer-Programming.md','w').write(tpl)
for k in ['EX72_ORDER','EX72_BEST','EX73_N','EX75_CUTS','EX76_NN','EX76_NNL','EX76_OPT','EX76_OPTL','EX76_2OPT','EX76_2OPT_L','EX76_MTZ','EX76_ASSIGN','EX76_ASSIGN_ARCS','EX77_LP','EX77_ILP','EX77_SOL','P72_ORDER','P72_BEST','P74_LP','P74_LPX','P75_CUT','P76_NN','P76_NNL','P76_OPT','P76_OPTL','P76_GAP','P76_LB','P76_LBARCS']: print(k,":",R[k])
print(R['EX77_CG']); print(R['EX74']); print(R['EX73'])
