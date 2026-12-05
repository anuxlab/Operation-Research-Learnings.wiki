import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from transport import *
from assignment import *
from scipy.optimize import linear_sum_assignment, linprog
OUT='/home/claude/wiki/images/'
def fm(x): return str(int(x)) if abs(x-round(x))<1e-9 else f"{x:g}"
def render_alloc(cost, X, basic=None, u=None, v=None, title=""):
    m,n=len(cost),len(cost[0]); basic=set(basic) if basic is not None else {(i,j) for i in range(m) for j in range(n) if X[i][j]>0}
    h="| |"+"".join(f" D{j+1} |" for j in range(n))+("" if v is None else "")+(" $`u_i`$ |" if u is not None else "")
    L=[("**"+title+"**" if title else ""),"",h,"|---|"+"---|"*n+("---|" if u is not None else "")]
    for i in range(m):
        cells=[]
        for j in range(n):
            if (i,j) in basic: cells.append(f"**{int(X[i][j])}** @{fm(cost[i][j])}")
            else: cells.append(f"· @{fm(cost[i][j])}")
        L.append(f"| **S{i+1}** | "+" | ".join(cells)+" |"+(f" {fm(u[i])} |" if u is not None else ""))
    if v is not None: L.append("| $`v_j`$ | "+" | ".join(fm(x) for x in v)+" |"+(" |" if u is not None else ""))
    return "\n".join(L)
def render_modi(cost, steps):
    out=[]
    for s in steps:
        m,n=len(cost),len(cost[0]); X=s['X']; out.append(render_alloc(cost,X,s['basic'],s['u'],s['v'],f"Iteration {s['it']} — allocation @ unit cost, total cost = {fm(s['z'])}"+(f"  (zero-valued basic cells added for degeneracy: {[ (a+1,b+1) for a,b in s['added']]})" if s['added'] else "")))
        rows=[]; rows.append("| $`d_{ij}=c_{ij}-u_i-v_j`$ |"+"".join(f" D{j+1} |" for j in range(n))); rows.append("|---|"+"---|"*n)
        for i in range(m): rows.append(f"| S{i+1} | "+" | ".join(("–" if (i,j) in s['basic'] else fm(s['d'][(i,j)])) for j in range(n))+" |")
        out.append("\n".join(rows))
        if s.get('opt'): out.append("*All $`d_{ij}\\ge0`$ → **optimal**.*")
        else:
            cyc=s['cycle']; sg=["+","−"]; out.append(f"*Most negative $`d`$: cell {(s['enter'][0]+1,s['enter'][1]+1)} = {fm(s['d'][s['enter']])} → enters. Loop: "+" → ".join(f"({a+1},{b+1}){sg[k%2]}" for k,(a,b) in enumerate(cyc))+f". θ = min of the “−” cells = {fm(s['theta'])}; cell {(s['leave'][0]+1,s['leave'][1]+1)} leaves.*")
    return "\n\n".join(out)
def render_vam(log,m,n):
    out=[]
    for k,s in enumerate(log,1):
        rp=", ".join(f"R{i}:{fm(v)}" for i,v in s['rp'].items()); cp=", ".join(f"C{j}:{fm(v)}" for j,v in s['cp'].items())
        out.append(f"{k}. Row penalties {rp}; column penalties {cp}. Largest: **{s['pick']}** → allocate **{s['q']}** to cell {s['cell']}.")
    return "\n".join(out)
def mat(Cm,zeros=True,rows_cov=(),cols_cov=()):
    n=len(Cm); L=["| |"+"".join(f" M{j+1} |" for j in range(n)),"|---|"+"---|"*n]
    for i in range(n): L.append(f"| **J{i+1}** | "+" | ".join(("**0**" if abs(Cm[i][j])<1e-9 else fm(Cm[i][j])) for j in range(n))+" |")
    return "\n".join(L)
def render_hung(log):
    out=[]
    for e in log:
        k=e[0]
        if k=="convert": out.append("**Convert maximisation to minimisation:** replace each profit $`p_{ij}`$ by $`\\max p-p_{ij}`$.\n\n"+mat(e[1].tolist()))
        elif k=="start": out.append("**Step 0 — cost matrix**\n\n"+mat(e[1].tolist()))
        elif k=="row": out.append("**Step 1 — subtract each row's minimum**\n\n"+mat(e[1].tolist()))
        elif k=="col": out.append("**Step 2 — subtract each column's minimum**\n\n"+mat(e[1].tolist()))
        elif k=="cover":
            rc,cc,kk=e[2],e[3],e[4]; out.append(f"**Cover all zeros with the minimum number of lines:** rows {[r+1 for r in rc]}, columns {[c+1 for c in cc]} → **{kk} line(s)**"+(" = n → an assignment of zeros exists." if kk==len(e[1]) else f" < n={len(e[1])} → adjust."))
        elif k=="adjust": out.append(f"**Adjust:** smallest uncovered entry δ = {fm(e[2])}; subtract it from uncovered cells, add it to doubly-covered cells.\n\n"+mat(e[1].tolist()))
    return "\n\n".join(out)
def fig_hung(log,fname,title,sol=None):
    mats=[(e[0],e[1]) for e in log if e[0] in("start","row","col","adjust","convert")]; names={"convert":"converted","start":"cost matrix","row":"row-reduced","col":"column-reduced","adjust":"after adjustment"}
    fig,axs=plt.subplots(1,len(mats),figsize=(3.3*len(mats),3.4)); axs=np.atleast_1d(axs)
    for ax,(k,M) in zip(axs,mats):
        M=np.array(M); n=len(M); ax.imshow(M==0,cmap="Greens",vmin=0,vmax=1.6)
        for i in range(n):
            for j in range(n): ax.text(j,i,fm(M[i,j]),ha="center",va="center",fontsize=9,weight="bold" if M[i,j]==0 else None)
        ax.set_xticks(range(n)); ax.set_xticklabels([f"M{j+1}" for j in range(n)]); ax.set_yticks(range(n)); ax.set_yticklabels([f"J{i+1}" for i in range(n)]); ax.set_title(names[k],fontsize=9); ax.grid(False)
    if sol:
        for (i,j) in sol: axs[-1].add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec="#dc2626",lw=3))
    fig.suptitle(title); plt.savefig(OUT+fname,bbox_inches="tight",facecolor="white"); plt.close()
def cost_of(C,a): return sum(C[i][j] for i,j in a)
R={}
# Ex 5.1-5.3 main
cost=[[8,6,10,9],[9,12,13,7],[14,9,16,5]]; S=[70,50,40]; D=[30,50,40,40]
X,b=nwc(S,D); R['NWC']=render_alloc(cost,X,b,title=f"North-West Corner allocation — cost {fm(total(cost,X))}")
X2,b2,l2=least_cost(cost,S,D); R['LCM']=render_alloc(cost,X2,b2,title=f"Least-Cost allocation — cost {fm(total(cost,X2))}")
R['LCMLOG']="\n".join(f"{k}. Smallest remaining cost {fm(c)} at cell ({i+1},{j+1}) → allocate **{q}**." for k,(i,j,c,q) in enumerate(l2,1))
X3,b3,l3=vam(cost,S,D); R['VAMSTEPS']=render_vam(l3,3,4); R['VAM']=render_alloc(cost,X3,b3,title=f"VAM allocation — cost {fm(total(cost,X3))}")
Xo,st=modi(cost,X,b); R['MODI_NWC']=render_modi(cost,st)
Xv,sv=modi(cost,X3,b3); R['MODI_VAM']=render_modi(cost,sv)
# unbalanced
c4=[[6,8,4,0],[7,11,5,0],[4,9,3,0]]; S4=[60,70,50]; D4=[50,60,40,30]
Xu,bu,lu=vam(c4,S4,D4); R['UNB_VAMSTEPS']=render_vam(lu,3,4); R['UNB_VAM']=render_alloc(c4,Xu,bu,title=f"VAM allocation — cost {fm(total(c4,Xu))}")
Xuo,su=modi(c4,Xu,bu); R['UNB_MODI']=render_modi(c4,su)
Xn,bn=nwc(S4,D4); Xno,sn=modi(c4,Xn,bn); R['DEG_MODI']=render_modi(c4,sn)
# bounded
from assignment import bounded_simplex
R['BOUNDED']="\n".join(bounded_simplex([[1,1,1,1,0],[2,0,1,0,1]],[10,12],[4,3,5,0,0],[4,5,6,None,None],["x1","x2","x3","s1","s2"]))
R['BOUNDED2']="\n".join(bounded_simplex([[2,3,1,1,0],[1,1,2,0,1]],[9,8],[5,4,3,0,0],[3,2,4,None,None],["x1","x2","x3","s1","s2"]))
r=linprog([-5,-4,-3],A_ub=[[2,3,1],[1,1,2]],b_ub=[9,8],bounds=[(0,3),(0,2),(0,4)],method='highs'); R['BOUNDED2_CHECK']=f"{r.x.round(4).tolist()} Z={-r.fun:.4f}"
# hungarian ex5.7
C1=[[30,22,26,35],[29,17,27,25],[8,7,28,18],[25,16,12,10]]; a,log=hungarian(C1); R['HUNG']=render_hung(log); R['HUNG_COST']=cost_of(C1,a)
# maximisation
P=[[16,10,14,11],[14,11,15,15],[15,15,13,12],[13,12,14,15]]; a,log=hungarian(P,maximise=True); R['HUNG_MAX']=render_hung(log); R['HUNG_MAX_A']=str([(i+1,j+1) for i,j in a])
# practice P5.1
pc=[[10,12,9,14],[11,8,13,6],[7,10,12,9]]; pS=[35,45,20]; pD=[25,30,20,25]
Xp,bp=nwc(pS,pD); R['P51_NWC']=render_alloc(pc,Xp,bp,title=f"NWC — cost {fm(total(pc,Xp))}")
Xp2,bp2,lp2=least_cost(pc,pS,pD); R['P51_LCM']=render_alloc(pc,Xp2,bp2,title=f"Least cost — cost {fm(total(pc,Xp2))}"); R['P51_LCMLOG']="\n".join(f"{k}. Smallest remaining cost {fm(c)} at ({i+1},{j+1}) → allocate **{q}**." for k,(i,j,c,q) in enumerate(lp2,1))
Xp3,bp3,lp3=vam(pc,pS,pD); R['P51_VAMSTEPS']=render_vam(lp3,3,4); R['P51_VAM']=render_alloc(pc,Xp3,bp3,title=f"VAM — cost {fm(total(pc,Xp3))}")
Xpo,sp_=modi(pc,Xp,bp); R['P51_MODI']=render_modi(pc,sp_)
# P5.4
C4=[[6,5,30,18],[33,6,36,9],[19,38,8,28],[30,19,7,23]]; a,log=hungarian(C4); R['P54']=render_hung(log); R['P54_A']=str([(i+1,j+1) for i,j in a]); R['P54_COST']=cost_of(C4,a); fig_hung(log,"fig_p5_4.png","P5.4 Hungarian steps",a)
# P5.6 unbalanced assignment
C6=[[9,11,14,11],[6,15,13,13],[12,13,6,8],[0,0,0,0]]; a,log=hungarian(C6); R['P56']=render_hung(log); R['P56_A']=str([(i+1,j+1) for i,j in a]); R['P56_COST']=cost_of(C6,a); fig_hung(log,"fig_p5_6.png","P5.6 unbalanced assignment (row 4 = dummy worker)",a)
# P5.7 prohibited
Bg=99; C7=[[14,5,8,7],[2,12,6,5],[7,8,3,9],[2,4,6,10]]; C7p=[[14,Bg,8,7],[2,12,6,5],[7,8,3,9],[Bg,4,6,10]]
a0,_=hungarian(C7); a,log=hungarian(C7p); R['P57']=render_hung(log); R['P57_A']=str([(i+1,j+1) for i,j in a]); R['P57_COST']=cost_of(C7p,a); R['P57_A0']=str([(i+1,j+1) for i,j in a0]); R['P57_C0']=cost_of(C7,a0); fig_hung(log,"fig_p5_7.png","P5.7 with prohibited cells (M=99)",a)
rr,cc=linear_sum_assignment(np.array(C7p)); R['P57_CHECK']=int(np.array(C7p)[rr,cc].sum())
tpl=open('/home/claude/new/ch5_template.md').read()
for k,v in R.items(): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; left=re.findall(r"\{\{(\w+)\}\}",tpl); print("unfilled:",left)
open('/home/claude/wiki/Ch05-Transportation-Assignment.md','w').write(tpl)
for k in ['HUNG_COST','HUNG_MAX_A','P54_A','P54_COST','P56_A','P56_COST','P57_A','P57_COST','P57_A0','P57_C0','P57_CHECK','BOUNDED2_CHECK']: print(k,R[k])
print(R['BOUNDED2'])
