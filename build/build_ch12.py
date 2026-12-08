import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, itertools, math, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from scipy.optimize import linprog, brentq
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
OUT='/home/claude/wiki/images/'
def save(n): plt.savefig(OUT+n,bbox_inches="tight",facecolor="white"); plt.close()
R={}
def fm(x,d=2): 
    return str(int(round(x))) if abs(x-round(x))<1e-9 else f"{x:.{d}f}"
def table(cols,rows,first="Alternative"): return "\n".join(["| "+first+" | "+" | ".join(cols)+" |","|---|"+"---|"*len(cols)]+["| "+r[0]+" | "+" | ".join(str(x) for x in r[1:])+" |" for r in rows])
# ---------- 12.1 uncertainty
alts=["Expand","Moderate","Small","Outsource"]; states=["Weak","Fair","Good","Boom"]; P=np.array([[-40,20,80,140],[-10,30,60,90],[10,25,40,50],[15,20,25,30.]]); pr=np.array([.2,.3,.3,.2])
mx=P.max(axis=1); mn=P.min(axis=1); alpha=.6; hur=alpha*mx+(1-alpha)*mn; lap=P.mean(axis=1); reg=P.max(axis=0)-P; mxr=reg.max(axis=1)
R['EX121_CRIT']=table(["Row max (maximax)","Row min (maximin)","Hurwicz α=0.6","Laplace mean","Max regret (Savage)"],[(a,fm(mx[i]),fm(mn[i]),fm(hur[i]),fm(lap[i],2),fm(mxr[i])) for i,a in enumerate(alts)])
R['EX121_REG']=table(states+["Max regret"],[(a,*[fm(x) for x in reg[i]],f"**{fm(mxr[i])}**" if mxr[i]==mxr.min() else fm(mxr[i])) for i,a in enumerate(alts)])
R['EX121_WIN']=dict(maximax=alts[mx.argmax()],maximin=alts[mn.argmax()],hurwicz=alts[hur.argmax()],laplace=alts[lap.argmax()],savage=alts[mxr.argmin()])
for k,v in R['EX121_WIN'].items(): R['EX121_W_'+k]=v
fig,ax=plt.subplots(1,5,figsize=(15,3.2),sharey=False); data=[("Maximax",mx,True),("Maximin (Wald)",mn,True),("Hurwicz α=0.6",hur,True),("Laplace",lap,True),("Minimax regret",mxr,False)]
for a_,(t,v,mxm) in zip(ax,data):
    best=v.argmax() if mxm else v.argmin(); a_.bar(range(4),v,color=[GREEN if i==best else BLUE for i in range(4)]); a_.set_xticks(range(4)); a_.set_xticklabels([x[:4] for x in alts]); a_.set_title(t,fontsize=10)
fig.suptitle("Example 12.1: the criteria disagree (green = chosen)"); save("fig12_criteria.png")
# ---------- 12.2 risk
emv=P@pr; eol=(reg@pr); evwpi=(P.max(axis=0)*pr).sum(); evpi=evwpi-emv.max()
R['EX122_TAB']=table(["EMV","EOL"],[(a,fm(emv[i],2),fm(eol[i],2)) for i,a in enumerate(alts)]); R['EX122_EVWPI']=fm(evwpi); R['EX122_EVPI']=fm(evpi); R['EX122_BEST']=alts[emv.argmax()]
def emv_p(pw):  # P(Weak)=pw, others in proportion .3:.3:.2
    rest=np.array([.3,.3,.2])/.8*(1-pw); w=np.concatenate([[pw],rest]); return P@w
be=brentq(lambda p:emv_p(p)[0]-emv_p(p)[1],0,1); be2=brentq(lambda p:emv_p(p)[1]-emv_p(p)[3],0,1) if emv_p(0)[1]>emv_p(0)[3] and emv_p(1)[1]<emv_p(1)[3] else None
R['EX122_BE']=f"{be:.3f}"; R['EX122_BE2']=f"{be2:.3f}" if be2 else "n/a"
ps=np.linspace(0,1,100); fig,ax=plt.subplots(figsize=(7,3.8))
for i,a in enumerate(alts): ax.plot(ps,[emv_p(p)[i] for p in ps],label=a,color=[RED,BLUE,GREEN,ORANGE][i])
ax.axvline(.2,color=GREY,ls="--"); ax.axvline(be,color="k",ls=":"); ax.set_xlabel("P(weak demand) (other states keep their relative weights)"); ax.set_ylabel("EMV"); ax.legend(fontsize=8); ax.set_title("Example 12.2: sensitivity of the best decision"); save("fig12_emv_sens.png")
# ---------- 12.3 utility
Rt=60; U=lambda x:1-np.exp(-x/Rt); EU=U(P)@pr; CE=-Rt*np.log(1-EU)
R['EX123_TAB']=table(["EMV","Expected utility","Certainty equivalent"],[(a,fm(emv[i],2),f"{EU[i]:.4f}",fm(CE[i],2)) for i,a in enumerate(alts)]); R['EX123_BEST']=alts[CE.argmax()]; R['EX123_CE']=fm(CE.max(),2)
xs=np.linspace(-50,150,200); fig,ax=plt.subplots(figsize=(6.4,3.6)); ax.plot(xs,U(xs),color=BLUE,label="U(x)=1−e^(−x/60) (risk averse)"); ax.plot(xs,(xs+50)/200*(U(150)-U(-50))+U(-50),color=GREY,ls="--",label="risk neutral (linear)"); ax.set_xlabel("profit x"); ax.set_ylabel("utility"); ax.legend(fontsize=8); ax.set_title("Example 12.3: concave utility = risk aversion"); save("fig12_utility.png")
# ---------- 12.4 tree with Bayes
pS=.4; win=120; loss=-50; cost=8; pp_S=.8; pp_F=.3; pPos=pp_S*pS+pp_F*(1-pS); pS_pos=pp_S*pS/pPos; pS_neg=(1-pp_S)*pS/(1-pPos)
emv_pos=pS_pos*win+(1-pS_pos)*loss; emv_neg=pS_neg*win+(1-pS_neg)*loss; emv0=pS*win+(1-pS)*loss; ev_res=pPos*max(emv_pos,0)+(1-pPos)*max(emv_neg,0); evsi=ev_res-max(emv0,0); evpi=pS*win-max(emv0,0)
R.update(EX124_PPOS=fm(pPos,3),EX124_PSP=fm(pS_pos,4),EX124_PSN=fm(pS_neg,4),EX124_E0=fm(emv0,2),EX124_EPOS=fm(emv_pos,2),EX124_ENEG=fm(emv_neg,2),EX124_EVRES=fm(ev_res,2),EX124_NET=fm(ev_res-cost,2),EX124_EVSI=fm(evsi,2),EX124_EVPI=fm(evpi,2),EX124_PNEG=fm(1-pPos,3))
def draw_tree(fname,title,pS,win,loss,cost,pPos,pS_pos,pS_neg,emv_pos,emv_neg,emv0,ev_res,units="₹ lakh"):
    fig,ax=plt.subplots(figsize=(11,5.6)); ax.axis("off"); ax.set_xlim(0,11); ax.set_ylim(0,6)
    def dec(x,y,t): ax.add_patch(Rectangle((x-.18,y-.18),.36,.36,fc="#fde68a",ec="k")); ax.text(x,y+.38,t,ha="center",fontsize=8)
    def ch(x,y,t): ax.add_patch(Circle((x,y),.2,fc="#bfdbfe",ec="k")); ax.text(x,y+.4,t,ha="center",fontsize=8)
    def ln(a,b,t="",off=.12): ax.plot([a[0],b[0]],[a[1],b[1]],color="k",lw=1); ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+off,t,ha="center",fontsize=7.5,color=PURPLE)
    D0=(1,3); dec(*D0,"D0: research?")
    # no research branch
    D1=(3.2,1.1); dec(*D1,f"launch? EMV={emv0:.1f}"); ln(D0,D1,"no research",-.25)
    C1=(5.2,.6); ch(*C1,""); ln(D1,C1,"launch"); ax.text(7,.9,f"success {pS:.2f}: {win}",fontsize=8); ax.text(7,.35,f"failure {1-pS:.2f}: {loss}",fontsize=8); ln(C1,(6.9,.95)); ln(C1,(6.9,.4)); ax.text(3.2,.35,"don't launch: 0",fontsize=8); ln(D1,(3.2,.5))
    # research
    CR=(3,4.2); ch(*CR,f"survey (cost {cost})"); ln(D0,CR,"research",.12)
    Dp=(6,5.1); dec(*Dp,f"+ (p={pPos:.2f}): launch EMV={emv_pos:.1f}"); ln(CR,Dp,f"positive {pPos:.2f}")
    Dn=(6,3.1); dec(*Dn,f"− (p={1-pPos:.2f}): launch EMV={emv_neg:.1f}"); ln(CR,Dn,f"negative {1-pPos:.2f}")
    ax.text(8.2,5.1,f"P(success|+) = {pS_pos:.3f} → launch",fontsize=8.5); ax.text(8.2,3.1,f"P(success|−) = {pS_neg:.3f} → don't launch (0)",fontsize=8.5)
    ax.text(3,2.35,f"EV(research) = {pPos:.2f}×{max(emv_pos,0):.1f} + {1-pPos:.2f}×0 − {cost} = {ev_res-cost:.1f}\n(vs. {max(emv0,0):.1f} without research)",fontsize=9,ha="center",bbox=dict(fc="#dcfce7",ec="k"))
    ax.set_title(title); save(fname)
draw_tree("fig12_tree.png","Example 12.4: decision tree (squares = decisions, circles = chance)",pS,win,loss,cost,pPos,pS_pos,pS_neg,emv_pos,emv_neg,emv0,ev_res)
# ---------- 12.5 saddle
A5=np.array([[3,5,4,6],[2,1,3,2],[1,4,2,3.]]); R['EX125_M']=table(["B1","B2","B3","B4","Row min"],[(f"A{i+1}",*[fm(x) for x in A5[i]],f"**{fm(A5[i].min())}**" if A5[i].min()==A5.min(axis=1).max() else fm(A5[i].min())) for i in range(3)],first="")+"\n| **Col max** | "+" | ".join(f"**{fm(x)}**" if x==A5.max(axis=0).min() else fm(x) for x in A5.max(axis=0))+" | |"
R['EX125_MAXMIN']=fm(A5.min(axis=1).max()); R['EX125_MINMAX']=fm(A5.max(axis=0).min())
# ---------- 12.6 2x2 + dominance
A6=np.array([[4,1],[2,3.]]); a,b,c,d=A6.ravel(); den=a+d-b-c; p1=(d-c)/den; q1=(d-b)/den; v=(a*d-b*c)/den; R.update(EX126_DEN=fm(den),EX126_P1=fm(p1,4),EX126_Q1=fm(q1,4),EX126_V=fm(v,4))
R['EX126_PAYA']=f"{p1*a+(1-p1)*c:.3f}, {p1*b+(1-p1)*d:.3f}"; R['EX126_PAYB']=f"{q1*a+(1-q1)*b:.3f}, {q1*c+(1-q1)*d:.3f}"
# ---------- 12.7 graphical 2xn
M7=np.array([[3,1,6,4],[2,5,1,3.]]); n=M7.shape[1]
r=linprog([0,0,-1],A_ub=[[-(M7[0,j]-M7[1,j]),0,1] for j in range(n)],b_ub=[M7[1,j] for j in range(n)],bounds=[(0,1),(0,0),(None,None)],method='highs'); p7=r.x[0]; v7=r.x[2]
R['EX127_LINES']=table(["Expected payoff to A when B plays this column"],[(f"B{j+1}",f"{M7[1,j]:g} + {M7[0,j]-M7[1,j]:+g}·p") for j in range(n)],first="B's column")
R['EX127_P']=fm(p7,4); R['EX127_V']=fm(v7,4)
ps=np.linspace(0,1,200); fig,ax=plt.subplots(figsize=(7,4.2)); env=np.min([M7[0,j]*ps+M7[1,j]*(1-ps) for j in range(n)],axis=0)
for j in range(n): ax.plot(ps,M7[0,j]*ps+M7[1,j]*(1-ps),label=f"B{j+1}",lw=1.4)
ax.plot(ps,env,color="k",lw=3,label="lower envelope"); ax.scatter([p7],[v7],color=RED,s=110,zorder=5); ax.annotate(f"p*={p7:.1f}, v={v7:.1f}",(p7,v7),(p7+.08,v7-.9),arrowprops=dict(arrowstyle="->")); ax.set_xlabel("p = probability A plays A1"); ax.set_ylabel("expected payoff to A"); ax.legend(fontsize=8); ax.set_title("Example 12.7: graphical solution of a 2×4 game"); save("fig12_graphical.png")
# ---------- 12.8 LP game
A8=np.array([[3,-1,2],[-2,4,1],[0,1,-3.]]); k=4; B8=A8+k; r=linprog(np.ones(3),A_ub=-B8.T,b_ub=-np.ones(3),method='highs'); v8=1/r.fun; p8=r.x*v8; q8=-r.ineqlin.marginals*v8
R['EX128_X']=", ".join(f"{x:.4f}" for x in r.x); R['EX128_SUM']=fm(r.fun,4); R['EX128_V']=fm(v8-k,4); R['EX128_P']=", ".join(f"{x:.3f}" for x in p8); R['EX128_Q']=", ".join(f"{x:.3f}" for x in q8); R['EX128_VS']=fm(v8,4)
R['EX128_MAXMIN']=fm(A8.min(axis=1).max()); R['EX128_MINMAX']=fm(A8.max(axis=0).min())
R['EX128_PAY']=", ".join(f"{x:.3f}" for x in p8@A8); R['EX128_PAYB']=", ".join(f"{x:.3f}" for x in A8@q8)
fig,ax=plt.subplots(1,2,figsize=(9,3.4)); ax[0].bar(["A1","A2","A3"],p8,color=BLUE); ax[0].set_title("Optimal mix of player A"); ax[1].bar(["B1","B2","B3"],q8,color=ORANGE); ax[1].set_title("Optimal mix of player B"); fig.suptitle(f"Example 12.8: LP solution, game value = {v8-k:.1f}"); save("fig12_game_lp.png")
# prisoner's dilemma Nash enumeration
PD=np.array([[(-1,-1),(-3,0)],[(0,-3),(-2,-2)]],dtype=object); nash=[]
for i in range(2):
    for j in range(2):
        a_best=all(PD[i][j][0]>=PD[ii][j][0] for ii in range(2)); b_best=all(PD[i][j][1]>=PD[i][jj][1] for jj in range(2))
        if a_best and b_best: nash.append((i,j))
R['PD_NASH']=str(nash)
# ---------- practice
alt3=["A1","A2","A3"]; P1=np.array([[80,50,20,-20],[60,45,30,10],[40,40,35,31.]]); mx=P1.max(axis=1); mn=P1.min(axis=1); a4=.4; hu=a4*mx+(1-a4)*mn; la=P1.mean(axis=1); rg=P1.max(axis=0)-P1; mr=rg.max(axis=1)
R['P121_TAB']=table(["Max","Min","Hurwicz (α=0.4)","Laplace","Max regret"],[(alt3[i],fm(mx[i]),fm(mn[i]),fm(hu[i]),fm(la[i],2),fm(mr[i])) for i in range(3)])
R['P121_REG']=table(["S1","S2","S3","S4","Max"],[(alt3[i],*[fm(x) for x in rg[i]],fm(mr[i])) for i in range(3)])
R['P121_W']=f"maximax → {alt3[mx.argmax()]}; maximin → {alt3[mn.argmax()]}; Hurwicz → {alt3[hu.argmax()]}; Laplace → {alt3[la.argmax()]}; minimax regret → {alt3[mr.argmin()]}"
pr2=np.array([.1,.3,.4,.2]); em2=P1@pr2; eo2=rg@pr2; evw=(P1.max(axis=0)*pr2).sum()
R['P122_TAB']=table(["EMV","EOL"],[(alt3[i],fm(em2[i],2),fm(eo2[i],2)) for i in range(3)]); R['P122_EVW']=fm(evw,2); R['P122_EVPI']=fm(evw-em2.max(),2); R['P122_BEST']=alt3[em2.argmax()]
# P12.3 oil
po=.3; ov=500; dv=-100; tc=20; l_o=.9; l_d=.2; pp=l_o*po+l_d*(1-po); po_p=l_o*po/pp; po_n=(1-l_o)*po/(1-pp); e0=po*ov+(1-po)*dv; ep=po_p*ov+(1-po_p)*dv; en=po_n*ov+(1-po_n)*dv; evt=pp*max(ep,0)+(1-pp)*max(en,0)
R.update(P123_PP=fm(pp,3),P123_POP=fm(po_p,4),P123_PON=fm(po_n,4),P123_E0=fm(e0,1),P123_EP=fm(ep,2),P123_EN=fm(en,2),P123_EV=fm(evt,2),P123_NET=fm(evt-tc,2),P123_EVSI=fm(evt-e0,2),P123_EVPI=fm(po*ov-e0,2),P123_PN=fm(1-pp,3))
draw_tree("fig_p12_3.png","P12.3 oil-exploration tree (₹ lakh)",po,ov,dv,tc,pp,po_p,po_n,ep,en,e0,evt)
# P12.4 dominance
M4=np.array([[3,6,2,7],[4,5,3,4],[2,3,1,5],[1,4,0,2.]]); R['P124_M']=table(["B1","B2","B3","B4","Row min"],[(f"A{i+1}",*[fm(x) for x in M4[i]],fm(M4[i].min())) for i in range(4)],first="")+"\n| **Col max** | "+" | ".join(fm(x) for x in M4.max(axis=0))+" | |"
R['P124_MAXMIN']=fm(M4.min(axis=1).max()); R['P124_MINMAX']=fm(M4.max(axis=0).min())
# P12.5 2x2
A5b=np.array([[5,2],[3,6.]]); a,b,c,d=A5b.ravel(); den=a+d-b-c; R.update(P125_DEN=fm(den),P125_P1=fm((d-c)/den,4),P125_Q1=fm((d-b)/den,4),P125_V=fm((a*d-b*c)/den,4))
# P12.6 mx2 graphical
M6=np.array([[2,5],[6,1],[3,3.]]); qs=np.linspace(0,1,200); fig,ax=plt.subplots(figsize=(6.4,3.8)); env=np.max([M6[i,0]*qs+M6[i,1]*(1-qs) for i in range(3)],axis=0)
for i in range(3): ax.plot(qs,M6[i,0]*qs+M6[i,1]*(1-qs),label=f"A{i+1}")
ax.plot(qs,env,color="k",lw=3,label="upper envelope"); ax.scatter([.5],[3.5],color=RED,s=100,zorder=5); ax.set_xlabel("q = probability B plays B1"); ax.set_ylabel("expected payoff to A"); ax.legend(fontsize=8); ax.set_title("P12.6 graphical solution (m×2 game)"); save("fig_p12_6.png")
# P12.7 LP 3x3
A7=np.array([[2,-1,0],[-1,1,2],[0,2,-2.]]); k7=3; B7=A7+k7; r=linprog(np.ones(3),A_ub=-B7.T,b_ub=-np.ones(3),method='highs'); v7_=1/r.fun; p7_=r.x*v7_; q7_=-r.ineqlin.marginals*v7_
R['P127_X']=", ".join(f"{x:.4f}" for x in r.x); R['P127_SUM']=fm(r.fun,4); R['P127_VS']=fm(v7_,4); R['P127_V']=fm(v7_-k7,4); R['P127_P']=", ".join(f"{x:.4f}" for x in p7_); R['P127_Q']=", ".join(f"{x:.4f}" for x in q7_); R['P127_MAXMIN']=fm(A7.min(axis=1).max()); R['P127_MINMAX']=fm(A7.max(axis=0).min()); R['P127_PAY']=", ".join(f"{x:.4f}" for x in p7_@A7); R['P127_PAYB']=", ".join(f"{x:.4f}" for x in A7@q7_)
# P12.9 fictitious play
def fp(A,T,seed=0):
    m,n=A.shape; cr=np.zeros(m); cc=np.zeros(n); i=0; j=0; out={}; cr[0]+=1; cc[0]+=1
    for t in range(2,T+1):
        i=int(np.argmax(A@cc)); j=int(np.argmin(cr@A)); cr[i]+=1; cc[j]+=1
        if t in (10,100,1000,10000,100000): lo=(cr/cr.sum()@A).min(); hi=(A@(cc/cc.sum())).max(); out[t]=(lo,hi,cr/cr.sum(),cc/cc.sum())
    return out
res=fp(A8,100000); R['P129_TAB']="\n".join(["| Rounds $`T`$ | Lower bound $`\\underline v_T`$ | Upper bound $`\\overline v_T`$ | Gap | Empirical mix of A |","|---|---|---|---|---|"]+[f"| {t:,} | {lo:.4f} | {hi:.4f} | {hi-lo:.4f} | ({', '.join(f'{x:.3f}' for x in pa)}) |" for t,(lo,hi,pa,qb) in res.items()])
ts=sorted(res); fig,ax=plt.subplots(figsize=(6.4,3.6)); ax.semilogx(ts,[res[t][0] for t in ts],"o-",color=BLUE,label="lower bound"); ax.semilogx(ts,[res[t][1] for t in ts],"s-",color=RED,label="upper bound"); ax.axhline(v8-k,color="k",ls="--",label="game value 1"); ax.set_xlabel("rounds T"); ax.legend(); ax.set_title("P12.9 fictitious play converges slowly"); save("fig_p12_9.png")
tpl=open('/home/claude/new/ch12_template.md').read()
for kk,vv in R.items():
    if isinstance(vv,(str,int,float)): tpl=tpl.replace("{{"+kk+"}}",str(vv))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl)); open('/home/claude/wiki/Ch12-Decision-and-Game-Theory.md','w').write(tpl)
for kk,vv in R.items():
    if isinstance(vv,(str,int,float)) and len(str(vv))<130 and not kk.endswith(('TAB','_M','CRIT','REG','LINES')): print(kk,":",vv)
print(R['EX121_CRIT']); print(R['EX122_TAB']); print(R['EX123_TAB']); print(R['P129_TAB']); print(R['P121_TAB'])
