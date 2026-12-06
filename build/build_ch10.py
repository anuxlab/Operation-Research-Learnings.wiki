import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, math, itertools, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize, brentq
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
OUT='/home/claude/wiki/images/'
def save(n): plt.savefig(OUT+n,bbox_inches="tight",facecolor="white"); plt.close()
R={}
Lz=lambda z: norm.pdf(z)-z*(1-norm.cdf(z))
# ---------- 10.1 EOQ
D=12000; S=500; h=20; Q=np.sqrt(2*D*S/h); TC=np.sqrt(2*D*S*h); R['EX101']=dict(Q=Q,TC=TC,N=D/Q,T=Q/D*365,T0=1000)
R['EX101_Q']=f"{Q:.2f}"; R['EX101_TC']=f"{TC:,.1f}"; R['EX101_N']=f"{D/Q:.2f}"; R['EX101_DAYS']=f"{365*Q/D:.1f}"
tc=lambda q:D*S/q+h*q/2; R['EX101_1000']=f"{tc(1000):,.0f}"; R['EX101_PCT']=f"{100*(tc(1000)/TC-1):.2f}"; R['EX101_RATIO']=f"{0.5*(1000/Q+Q/1000):.4f}"; R['EX101_500']=f"{tc(500):,.0f}"; R['EX101_PCT500']=f"{100*(tc(500)/TC-1):.2f}"
qs=np.linspace(200,2000,400); fig,ax=plt.subplots(1,2,figsize=(10,3.8)); ax[0].plot(qs,D*S/qs,color=BLUE,label="ordering D·S/Q"); ax[0].plot(qs,h*qs/2,color=GREEN,label="holding h·Q/2"); ax[0].plot(qs,tc(qs),color=RED,lw=2.4,label="total"); ax[0].scatter([Q],[TC],color=RED,zorder=4); ax[0].set_ylim(0,40000); ax[0].set_xlabel("order quantity Q"); ax[0].legend(fontsize=8); ax[0].set_title("EOQ cost curves (Example 10.1)")
r=np.linspace(.3,3,200); ax[1].plot(r,.5*(r+1/r),color=PURPLE); ax[1].set_xlabel("Q / Q*"); ax[1].set_ylabel("TC / TC*"); ax[1].set_ylim(.95,1.9); ax[1].axvspan(.8,1.25,color=GREEN,alpha=.15); ax[1].set_title("Robustness: ±20–25 % in Q costs < 3 %"); save("fig10_eoq_curves.png")
# ---------- 10.2 discounts
brk=[(0,500,100),(500,1000,96),(1000,10**9,92)]; i_=0.2; cand=[]
for lo,hi,p in brk:
    hh=i_*p; q=math.sqrt(2*D*S/hh); qq=min(max(q,lo),hi-1 if hi<10**9 else q) if lo>0 or hi<10**9 else min(q,hi-1)
    if q<lo: qq=lo
    elif q>=hi: qq=hi-1
    else: qq=q
    tcq=p*D+D*S/qq+hh*qq/2; cand.append((p,hh,q,qq,tcq,lo<=q<hi))
R['EX102']="\n".join(["| Unit price $`p`$ | Quantity range | $`h=0.2p`$ | EOQ$`_p`$ | EOQ in range? | Candidate $`Q`$ | Total annual cost |","|---|---|---|---|---|---|---|"]+[f"| {p} | {'< 500' if lo==0 else ('500–999' if lo==500 else '≥ 1000')} | {hh:g} | {q:.1f} | {'yes' if ok else 'no'} | {qq:.1f} | {tcq:,.0f} |" for (lo,hi,p),(p_,hh,q,qq,tcq,ok) in zip(brk,cand)])
bestc=min(cand,key=lambda c:c[4]); R['EX102_BEST']=f"price {bestc[0]}, Q = {bestc[3]:.0f}, cost {bestc[4]:,.0f}"
# brute force
bf=min(((p*D+D*S/q+i_*p*q/2),q,p) for q in range(1,3001) for (lo,hi,p) in brk if lo<=q<hi); R['EX102_BF']=f"Q = {bf[1]}, price {bf[2]}, cost {bf[0]:,.0f}"
qq=np.arange(100,2000); 
def tcd(q): 
    p=[p for lo,hi,p in brk if lo<=q<hi][0]; return p*D+D*S/q+i_*p*q/2
fig,ax=plt.subplots(figsize=(7,3.8)); ax.plot(qq,[tcd(q) for q in qq],color=RED); ax.scatter([bestc[3]],[bestc[4]],s=100,color=GREEN,zorder=4); [ax.axvline(b,color=GREY,ls=":") for b in (500,1000)]; ax.set_ylim(1.1e6,1.25e6); ax.set_xlabel("order quantity Q"); ax.set_ylabel("total annual cost"); ax.set_title("Example 10.2: all-units discount — the optimum sits at a price break"); save("fig10_discount.png")
# ---------- 10.3 EPQ
Pp=36000; S3=800; Qe=math.sqrt(2*D*S3/(h*(1-D/Pp))); TCe=math.sqrt(2*D*S3*h*(1-D/Pp)); Imax=Qe*(1-D/Pp); R['EX103']=dict(Q=Qe,TC=TCe,I=Imax)
R['EX103_Q']=f"{Qe:.1f}"; R['EX103_TC']=f"{TCe:,.1f}"; R['EX103_I']=f"{Imax:.1f}"; R['EX103_TP']=f"{Qe/Pp*365:.1f}"; R['EX103_T']=f"{Qe/D*365:.1f}"; R['EX103_EOQ']=f"{math.sqrt(2*D*S3/h):.1f}"; R['EX103_EOQTC']=f"{math.sqrt(2*D*S3*h):,.1f}"
t=np.linspace(0,2.2,500); fig,ax=plt.subplots(figsize=(7.2,3.6)); T_cycle=Qe/D; tp=Qe/Pp; inv=[]
for x in t:
    c=x%T_cycle; inv.append(c*(Pp-D) if c<tp else Imax-(c-tp)*D)
ax.plot(t*12,[v for v in inv],color=BLUE); ax.set_xlabel("time (months)"); ax.set_ylabel("inventory"); ax.set_title("Example 10.3: EPQ sawtooth — stock builds at rate P−D during production"); save("fig10_epq.png")
# ---------- 10.4 backorders
b=60; Qb=math.sqrt(2*D*S/h*(h+b)/b); Bb=Qb*h/(h+b); Ib=Qb-Bb; TCb=math.sqrt(2*D*S*h*b/(h+b))
f=lambda x:D*S/x[0]+h*(x[0]-x[1])**2/(2*x[0])+b*x[1]**2/(2*x[0]); r=minimize(f,[800,100]); R['EX104']=dict(Q=Qb,B=Bb,I=Ib,TC=TCb)
R['EX104_Q']=f"{Qb:.1f}"; R['EX104_B']=f"{Bb:.1f}"; R['EX104_I']=f"{Ib:.1f}"; R['EX104_TC']=f"{TCb:,.1f}"; R['EX104_NUM']=f"Q = {r.x[0]:.1f}, B = {r.x[1]:.1f}, cost = {r.fun:,.1f}"
# ---------- 10.5 (Q,R)
Dy=13000; mu_w=250; sg_w=60; L=2; Sq=500; Q5=math.sqrt(2*Dy*Sq/h); muL=mu_w*L; sgL=sg_w*math.sqrt(L); z95=norm.ppf(.95); SS=z95*sgL; Rp=muL+SS; nR=sgL*Lz(z95); fill=1-nR/Q5
zf=brentq(lambda z:1-sgL*Lz(z)/Q5-.99,0,4); SSf=zf*sgL
R['EX105']=dict(Q=Q5,muL=muL,sgL=sgL,z=z95,SS=SS,R=Rp,n=nR,fill=fill,zf=zf)
for k,v in dict(Q=f"{Q5:.1f}",SGL=f"{sgL:.2f}",Z=f"{z95:.3f}",SS=f"{SS:.1f}",RP=f"{Rp:.1f}",LZ=f"{Lz(z95):.5f}",NR=f"{nR:.3f}",FILL=f"{100*fill:.2f}",ZF=f"{zf:.3f}",SSF=f"{SSf:.1f}",RF=f"{muL+SSf:.1f}",HOLD=f"{h*SS:,.0f}",HOLDF=f"{h*SSf:,.0f}").items(): R['EX105_'+k]=v
def simulate(Rr,Q,weeks=400000,seed=1):
    """Weekly review (R,Q): serve demand, then receive arrivals, then order if inventory position <= R. Orders arrive L weeks later (after that week's demand)."""
    rng=np.random.default_rng(seed); dem=np.maximum(rng.normal(mu_w,sg_w,weeks),0); onhand=Rr+Q/2; inc=[0.0]*L; backlog=0.0; served=0.0; demand_tot=0.0
    for t in range(weeks):
        d=dem[t]; demand_tot+=d
        if d<=onhand: onhand-=d; served+=d
        else: served+=onhand; backlog+=d-onhand; onhand=0
        onhand+=inc.pop(0); inc.append(0.0)
        if backlog>0 and onhand>0: x=min(backlog,onhand); backlog-=x; onhand-=x
        ip=onhand-backlog+sum(inc)
        if ip<=Rr: inc[-1]+=math.ceil((Rr-ip)/Q+1e-12)*Q
    return served/demand_tot

def sim_daily(Rr,Q,weeks=30000,seed=1,step=7):
    rng=np.random.default_rng(seed); n=weeks*step; dem=np.maximum(rng.normal(mu_w/step,sg_w/math.sqrt(step),n),0); Ld=L*step
    onhand=Rr+Q/2; inc=[0.0]*Ld; backlog=0.0; served=0.0; tot=0.0; arrivals=0; so=0
    for t in range(n):
        d=dem[t]; tot+=d
        if d<=onhand: onhand-=d; served+=d
        else: served+=onhand; backlog+=d-onhand; onhand=0
        arr=inc.pop(0); inc.append(0.0)
        if arr>0: arrivals+=1; so+=(backlog>0); onhand+=arr
        if backlog>0 and onhand>0: x=min(backlog,onhand); backlog-=x; onhand-=x
        ip=onhand-backlog+sum(inc)
        if ip<=Rr: inc[-1]+=math.ceil((Rr-ip)/Q+1e-12)*Q
    return served/tot, 1-so/arrivals

fr=simulate(Rp,Q5); R['EX105_SIMFILL']=f"{100*fr:.2f}"; fr2=simulate(muL+SSf,Q5); R['EX105_SIMFILL2']=f"{100*fr2:.2f}"; d1=sim_daily(Rp,Q5); d2=sim_daily(muL+SSf,Q5); R['EX105_DFILL']=f"{100*d1[0]:.2f}"; R['EX105_DCYC']=f"{100*d1[1]:.1f}"; R['EX105_DFILL2']=f"{100*d2[0]:.2f}"; R['EX105_DCYC2']=f"{100*d2[1]:.1f}"; R['EX105_CYC2']=f"{100*norm.cdf(zf):.1f}"
# sample path figure
rng=np.random.default_rng(4); dem=np.maximum(rng.normal(mu_w,sg_w,60),0); onhand=Rp+Q5/2; inc=[0.0]*L; hist=[]; backlog=0
for t in range(60):
    d=dem[t]
    if d<=onhand: onhand-=d
    else: backlog+=d-onhand; onhand=0
    onhand+=inc.pop(0); inc.append(0.0)
    if backlog>0 and onhand>0: x=min(backlog,onhand); backlog-=x; onhand-=x
    ip=onhand-backlog+sum(inc)
    if ip<=Rp: inc[-1]+=math.ceil((Rp-ip)/Q5+1e-12)*Q5
    hist.append((onhand-backlog,ip))
fig,ax=plt.subplots(figsize=(8,3.8)); ax.plot([x[0] for x in hist],color=BLUE,label="net inventory (on hand − backorders)"); ax.plot([x[1] for x in hist],color=ORANGE,alpha=.7,label="inventory position"); ax.axhline(Rp,color=RED,ls="--",label=f"reorder point R = {Rp:.0f}"); ax.axhline(0,color="k",lw=.8); ax.legend(fontsize=8); ax.set_xlabel("week"); ax.set_title("Example 10.5: a simulated (Q,R) system"); save("fig10_qr.png")
# ---------- 10.6 newsvendor
c_=40; p_=100; v_=10; Cu=p_-c_; Co=c_-v_; CR=Cu/(Cu+Co); mu=200; sg=40; zq=norm.ppf(CR); Qn=mu+zq*sg
def prof(q): 
    z=(q-mu)/sg; es=mu-sg*(Lz(z)); # expected sales = mu - sg*L(z)... expected lost sales = sg L(z)
    el=sg*Lz(z); sales=mu-el; left=q-sales; return p_*sales+v_*left-c_*q
R['EX106']=dict(CR=CR,z=zq,Q=Qn)
R['EX106_CR']=f"{CR:.4f}"; R['EX106_Z']=f"{zq:.4f}"; R['EX106_Q']=f"{Qn:.2f}"; R['EX106_PROF']=f"{prof(Qn):,.1f}"; R['EX106_P200']=f"{prof(200):,.1f}"
rng=np.random.default_rng(6); Dm=np.maximum(rng.normal(mu,sg,2000000),0); simp=lambda q:(p_*np.minimum(Dm,q)+v_*np.maximum(q-Dm,0)-c_*q).mean(); R['EX106_SIM']=f"{simp(Qn):,.1f}"; R['EX106_SIMBEST']=f"{max(range(180,260),key=simp)}"
qs=np.arange(150,280); fig,ax=plt.subplots(1,2,figsize=(10,3.6)); xs=np.linspace(100,300,300); ax[0].plot(xs,norm.pdf(xs,mu,sg),color=BLUE); ax[0].fill_between(xs[xs<=Qn],norm.pdf(xs[xs<=Qn],mu,sg),color="#bfdbfe"); ax[0].axvline(Qn,color=RED); ax[0].text(Qn+3,.002,f"Q* = {Qn:.0f}\nP(D ≤ Q*) = {CR:.3f}",fontsize=8); ax[0].set_title("Critical fractile")
ax[1].plot(qs,[prof(q) for q in qs],color=GREEN); ax[1].scatter([Qn],[prof(Qn)],color=RED,zorder=3); ax[1].set_xlabel("order quantity Q"); ax[1].set_ylabel("expected profit"); ax[1].set_title("Expected profit is flat near the optimum"); save("fig10_newsvendor.png")
# discrete newsvendor
dd=[10,11,12,13,14,15]; pr=[.1,.15,.25,.25,.15,.1]; c2=40; p2=70; v2=25  # unit cost 40, price 70, salvage 25
cum=np.cumsum(pr); Cu2=p2-c2; Co2=c2-v2; CR2=Cu2/(Cu2+Co2)
rowsN=["| Order $`Q`$ | "+" | ".join(f"D={d}" for d in dd)+" | Expected profit |","|---|"+"---|"*6+"---|"]; ep={}
for q in dd:
    vals=[p2*min(d,q)+v2*max(q-d,0)-c2*q for d in dd]; ep[q]=sum(w*v for w,v in zip(pr,vals)); rowsN.append(f"| {q} | "+" | ".join(str(v) for v in vals)+f" | **{ep[q]:.2f}** |")
R['EX106_DISC']="\n".join(rowsN); R['EX106_DCR']=f"{CR2:.3f}"; R['EX106_DQ']=min(q for q,cc in zip(dd,cum) if cc>=CR2-1e-12); R['EX106_DBEST']=max(ep,key=ep.get)
R['EX106_CUM']=", ".join(f"F({d})={c:.2f}" for d,c in zip(dd,cum))
# ---------- 10.7 multi-item
Di=np.array([5000,3000,8000.]); Si=np.array([100,150,80.]); ci=np.array([20,50,10.]); hi_=0.2*ci
Q0=np.sqrt(2*Di*Si/hi_); inv0=(ci*Q0/2).sum(); B=0.7*inv0
def Qlam(l): return np.sqrt(2*Di*Si/(hi_+l*ci))
lam=brentq(lambda l:(ci*Qlam(l)/2).sum()-B,0,100); Q1=Qlam(lam)
cost=lambda Q:(Di*Si/Q+hi_*Q/2).sum()
rr=minimize(lambda Q:cost(Q),Q0*.8,constraints=[{"type":"ineq","fun":lambda Q:B-(ci*Q/2).sum()}],bounds=[(1,None)]*3)
R['EX107_Q0']=", ".join(f"{x:.1f}" for x in Q0); R['EX107_INV0']=f"{inv0:,.0f}"; R['EX107_B']=f"{B:,.0f}"; R['EX107_LAM']=f"{lam:.4f}"; R['EX107_Q1']=", ".join(f"{x:.1f}" for x in Q1); R['EX107_INV1']=f"{(ci*Q1/2).sum():,.1f}"; R['EX107_C0']=f"{cost(Q0):,.1f}"; R['EX107_C1']=f"{cost(Q1):,.1f}"; R['EX107_NUM']=", ".join(f"{x:.1f}" for x in rr.x)+f" → cost {rr.fun:,.1f}"
fig,ax=plt.subplots(figsize=(6.4,3.6)); w=.35; ax.bar(np.arange(3)-w/2,Q0,w,color=BLUE,label="unconstrained EOQ"); ax.bar(np.arange(3)+w/2,Q1,w,color=ORANGE,label="budget-constrained"); ax.set_xticks(range(3)); ax.set_xticklabels(["item 1","item 2","item 3"]); ax.legend(); ax.set_ylabel("order quantity"); ax.set_title("Example 10.7: a 30 % budget cut shrinks every lot"); save("fig10_multiitem.png")
# ---------- 10.8 pooling
n=4; mu8=100; sg8=30; L8=4; z=norm.ppf(.95); ss_dec=n*z*sg8*math.sqrt(L8); ss_cen=z*sg8*math.sqrt(n)*math.sqrt(L8); R['EX108_DEC']=f"{ss_dec:.1f}"; R['EX108_CEN']=f"{ss_cen:.1f}"; R['EX108_ONE']=f"{z*sg8*math.sqrt(L8):.1f}"; R['EX108_RED']=f"{100*(1-ss_cen/ss_dec):.1f}"
rows=["| Correlation $`\\rho`$ | $`\\sigma_{\\text{pooled}}=\\sigma\\sqrt{n+n(n-1)\\rho}`$ | Centralised safety stock | Saving vs decentralised |","|---|---|---|---|"]; rhos=[0,.25,.5,.75,1]; ssc=[]
for rho in rhos:
    sp=sg8*math.sqrt(n+n*(n-1)*rho); s_=z*sp*math.sqrt(L8); ssc.append(s_); rows.append(f"| {rho} | {sp:.2f} | {s_:.1f} | {100*(1-s_/ss_dec):.1f} % |")
R['EX108_TAB']="\n".join(rows)
rng=np.random.default_rng(8); M=400000; d=rng.normal(mu8,sg8,(M,n)); Ltd=(rng.normal(mu8,sg8,(M,n,L8))).sum(axis=2)  # each location LT demand
q95=np.quantile(Ltd.sum(axis=1),.95)-n*mu8*L8; R['EX108_SIM']=f"{q95:.1f}"; R['EX108_SIM1']=f"{np.quantile(Ltd[:,0],.95)-mu8*L8:.1f}"
fig,ax=plt.subplots(1,2,figsize=(10,3.6)); ax[0].bar(["4 separate\nwarehouses","1 central\nwarehouse"],[ss_dec,ss_cen],color=[RED,GREEN]); [ax[0].text(i,v+4,f"{v:.0f}",ha="center") for i,v in enumerate([ss_dec,ss_cen])]; ax[0].set_ylabel("total safety stock"); ax[0].set_title("Risk pooling (independent demands)")
ax[1].plot(rhos,ssc,"o-",color=BLUE); ax[1].axhline(ss_dec,color=RED,ls="--",label="decentralised"); ax[1].set_xlabel("demand correlation ρ"); ax[1].set_ylabel("centralised safety stock"); ax[1].legend(); ax[1].set_title("Pooling benefit vanishes as ρ → 1"); save("fig10_pooling.png")
# ---------- 10.9 ABC
items=[("SKU-04",40000,0.5),("SKU-01",12000,25),("SKU-07",5000,2),("SKU-02",3000,30),("SKU-09",1500,4),("SKU-05",150,100),("SKU-10",10000,0.4),("SKU-03",6000,5),("SKU-08",800,10),("SKU-06",2400,5)]
val=sorted([(n_,u*c,u,c) for n_,u,c in items],key=lambda t:-t[1]); tot=sum(v[1] for v in val); cumv=0; rows=["| Rank | Item | Annual usage | Unit cost | Annual value | % of total | Cumulative % | Class |","|---|---|---|---|---|---|---|---|"]; cl=[]
for k,(n_,v,u,c) in enumerate(val,1):
    cumv+=v; pc=100*cumv/tot; cls="A" if pc<=80 else ("B" if pc<=95 else "C"); cl.append(cls); rows.append(f"| {k} | {n_} | {u:,} | {c:g} | {v:,.0f} | {100*v/tot:.1f} | {pc:.1f} | **{cls}** |")
R['ABC']="\n".join(rows); R['ABC_TOT']=f"{tot:,.0f}"
fig,ax=plt.subplots(figsize=(7.4,3.8)); xs=range(1,11); ax.bar(xs,[100*v[1]/tot for v in val],color=[{"A":RED,"B":ORANGE,"C":GREEN}[c] for c in cl]); ax2=ax.twinx(); ax2.plot(xs,np.cumsum([100*v[1]/tot for v in val]),"o-",color="k"); ax2.set_ylim(0,105); ax.set_xticks(list(xs)); ax.set_xticklabels([v[0][-2:] for v in val]); ax.set_ylabel("% of annual value"); ax2.set_ylabel("cumulative %"); ax2.grid(False); ax.set_title("Example 10.9: ABC Pareto chart (A red, B orange, C green)"); save("fig10_abc.png")
# kanban
Dk=40; Lk=0.5; alpha=.1; Ck=10; kan=Dk*Lk*(1+alpha)/Ck; R['KAN_RAW']=f"{kan:.2f}"; R['KAN']=math.ceil(kan)
# ---------- bullwhip experiment
def bullwhip(stages,Lt,p,T=60000,seed=0,z=1.645):
    rng=np.random.default_rng(seed); d=rng.normal(100,10,T); demand=d; out=[]
    for s in range(stages):
        order=np.zeros(T); S_prev=None; q=np.zeros(T)
        for t in range(p+1,T):
            win=demand[t-p:t]; mu=win.mean(); sg=win.std(ddof=1); S=(Lt+1)*mu+z*sg*math.sqrt(Lt+1)
            q[t]=max(S-(S_prev if S_prev is not None else S)+demand[t-1],0); S_prev=S
        demand=q; out.append(q[p+1:].var()/d[p+1:].var())
    return out
rows=["| Lead time $`L`$ | Stage 1 (retailer) | Stage 2 | Stage 3 | Stage 4 (factory) | Stage 1 with $`z=0`$ (no safety stock) | Theory $`1+\\frac{2\\ell}{p}+\\frac{2\\ell^2}{p^2}`$, $`\\ell=L+1`$ |","|---|---|---|---|---|---|---|"]; bw={}
for Lt in (1,2,3):
    o=bullwhip(4,Lt,5,T=30000,seed=Lt); bw[Lt]=o; lb=1+2*(Lt+1)/5+2*(Lt+1)**2/25; z0=bullwhip(1,Lt,5,T=30000,seed=Lt,z=0.0)[0]; rows.append(f"| {Lt} | "+" | ".join(f"{x:.2f}" for x in o)+f" | {z0:.2f} | {lb:.2f} |")
R['BW']="\n".join(rows)
fig,ax=plt.subplots(figsize=(6.6,3.8))
for Lt,c in zip((1,2,3),(BLUE,ORANGE,RED)): ax.plot(range(1,5),bw[Lt],"o-",color=c,label=f"L = {Lt}")
ax.set_xlabel("supply-chain stage (1 = retailer)"); ax.set_ylabel("Var(orders) / Var(demand)"); ax.legend(); ax.set_title("P10.9 bullwhip effect: variance amplification"); save("fig_p10_9.png")
# practice
Dp=9000; Sp=75; hp=3.6; Qp=math.sqrt(2*Dp*Sp/hp); R['P101_Q']=f"{Qp:.1f}"; R['P101_TC']=f"{math.sqrt(2*Dp*Sp*hp):,.1f}"; R['P101_N']=f"{Dp/Qp:.2f}"; R['P101_T']=f"{Qp/Dp*365:.1f}"; R['P101_L']=f"{Dp/365*10:.1f}"
R['P101_Q400']=f"{Dp*Sp/400+hp*400/2:,.1f}"; R['P101_PCT']=f"{100*((Dp*Sp/400+hp*400/2)/math.sqrt(2*Dp*Sp*hp)-1):.2f}"
# P10.2 discount
brk2=[(0,200,25),(200,500,24),(500,10**9,23)]; D2=9000; S2=75; i2=0.15; best=None; rowsd=["| Price | Range | $`h=0.15p`$ | EOQ | Feasible? | Candidate $`Q`$ | Total cost |","|---|---|---|---|---|---|---|"]; cands=[]
for lo,hi,pp in brk2:
    hh=i2*pp; q=math.sqrt(2*D2*S2/hh); qq=q if lo<=q<hi else (lo if q<lo else hi-1); tcq=pp*D2+D2*S2/qq+hh*qq/2; cands.append((tcq,qq,pp)); rowsd.append(f"| {pp} | {'<200' if lo==0 else ('200–499' if lo==200 else '≥500')} | {hh:.2f} | {q:.1f} | {'yes' if lo<=q<hi else 'no'} | {qq:.1f} | {tcq:,.0f} |")
R['P102']="\n".join(rowsd); b2=min(cands); R['P102_BEST']=f"price {b2[2]}, Q = {b2[1]:.0f}, cost {b2[0]:,.0f}"
# P10.3 EPQ
D3=6000; P3=20000; S3_=400; h3=2.4; Q3=math.sqrt(2*D3*S3_/(h3*(1-D3/P3))); R['P103_Q']=f"{Q3:.1f}"; R['P103_TC']=f"{math.sqrt(2*D3*S3_*h3*(1-D3/P3)):,.1f}"; R['P103_I']=f"{Q3*(1-D3/P3):.1f}"; R['P103_EOQ']=f"{math.sqrt(2*D3*S3_/h3):.1f}"; R['P103_EOQTC']=f"{math.sqrt(2*D3*S3_*h3):,.1f}"; R['P103_RUN']=f"{Q3/P3*365:.1f}"
# P10.4 (Q,R)
mu4=80; sg4=25; L4=3; D4=80*52; S4=120; h4=6; Q4=math.sqrt(2*D4*S4/h4); sgL4=sg4*math.sqrt(L4); muL4=mu4*L4
z975=norm.ppf(.975); R['P104_Q']=f"{Q4:.1f}"; R['P104_SGL']=f"{sgL4:.2f}"; R['P104_MUL']=muL4; R['P104_Z']=f"{z975:.3f}"; R['P104_SS']=f"{z975*sgL4:.1f}"; R['P104_R']=f"{muL4+z975*sgL4:.1f}"; R['P104_NR']=f"{sgL4*Lz(z975):.3f}"; R['P104_FILL']=f"{100*(1-sgL4*Lz(z975)/Q4):.3f}"
zf4=brentq(lambda z:1-sgL4*Lz(z)/Q4-.995,-1,4); R['P104_ZF']=f"{zf4:.3f}"; R['P104_RF']=f"{muL4+zf4*sgL4:.1f}"; R['P104_LZ']=f"{Lz(z975):.5f}"; R['P104_D']=D4
# P10.5 newsvendor with different numbers: bakery
dd5=[20,25,30,35,40,45]; pr5=[.05,.2,.3,.25,.15,.05]; c5,p5,v5=3,8,1; cum5=np.cumsum(pr5); CR5=(p5-c5)/(p5-v5); rowsN=["| Order $`Q`$ | "+" | ".join(f"D={d}" for d in dd5)+" | Expected profit |","|---|"+"---|"*6+"---|"]; ep5={}
for q in dd5:
    vals=[p5*min(d,q)+v5*max(q-d,0)-c5*q for d in dd5]; ep5[q]=sum(w*v for w,v in zip(pr5,vals)); rowsN.append(f"| {q} | "+" | ".join(str(v) for v in vals)+f" | **{ep5[q]:.2f}** |")
R['P105_TAB']="\n".join(rowsN); R['P105_CR']=f"{CR5:.4f}"; R['P105_CUM']=", ".join(f"F({d})={c:.2f}" for d,c in zip(dd5,cum5)); R['P105_Q']=min(q for q,cc in zip(dd5,cum5) if cc>=CR5-1e-12); R['P105_BEST']=max(ep5,key=ep5.get); R['P105_EP']=f"{max(ep5.values()):.2f}"
fig,ax=plt.subplots(figsize=(6,3.4)); ax.bar([str(q) for q in dd5],[ep5[q] for q in dd5],color=[GREEN if q==max(ep5,key=ep5.get) else BLUE for q in dd5]); ax.set_xlabel("order quantity"); ax.set_ylabel("expected profit"); ax.set_title("P10.5 expected profit by order size"); save("fig_p10_5.png")
# P10.6 ABC (different data)
it6=[("A4",18000,1),("A1",1200,100),("A7",1200,5),("A2",3000,20),("A10",400,5),("A5",600,20),("A3",5000,5),("A8",10000,.5),("A9",600,5),("A6",4500,2)]
val6=sorted([(n_,u*c,u,c) for n_,u,c in it6],key=lambda t:-t[1]); tot6=sum(v[1] for v in val6); cum=0; rows=["| Rank | Item | Annual value | % | Cumulative % | Class |","|---|---|---|---|---|---|"]; cl6=[]
for k,(n_,v,u,c) in enumerate(val6,1):
    prev=100*cum/tot6; cum+=v; pc=100*cum/tot6; cls="A" if pc<=80 else ("B" if pc<=95 else "C"); cl6.append(cls); rows.append(f"| {k} | {n_} | {v:,.0f} | {100*v/tot6:.1f} | {pc:.1f} | **{cls}** |")
R['P106']="\n".join(rows); R['P106_TOT']=f"{tot6:,.0f}"
fig,ax=plt.subplots(figsize=(6.6,3.6)); ax.bar(range(1,11),[100*v[1]/tot6 for v in val6],color=[{"A":RED,"B":ORANGE,"C":GREEN}[c] for c in cl6]); ax2=ax.twinx(); ax2.plot(range(1,11),np.cumsum([100*v[1]/tot6 for v in val6]),"o-",color="k"); ax2.set_ylim(0,105); ax2.grid(False); ax.set_title("P10.6 Pareto chart"); save("fig_p10_6.png")
# P10.7 multi-item (2 items, closed lambda)
Dm=np.array([4000,10000.]); Sm=np.array([60,50.]); cm=np.array([30,12.]); hm=.25*cm; Qm0=np.sqrt(2*Dm*Sm/hm); inv0m=(cm*Qm0/2).sum(); Bm=3000
lamm=brentq(lambda l:(cm*np.sqrt(2*Dm*Sm/(hm+l*cm))/2).sum()-Bm,0,100); Qm1=np.sqrt(2*Dm*Sm/(hm+lamm*cm))
R['P107_Q0']=", ".join(f"{x:.1f}" for x in Qm0); R['P107_INV0']=f"{inv0m:,.1f}"; R['P107_LAM']=f"{lamm:.4f}"; R['P107_Q1']=", ".join(f"{x:.1f}" for x in Qm1); R['P107_INV1']=f"{(cm*Qm1/2).sum():,.1f}"; R['P107_C0']=f"{(Dm*Sm/Qm0+hm*Qm0/2).sum():,.1f}"; R['P107_C1']=f"{(Dm*Sm/Qm1+hm*Qm1/2).sum():,.1f}"
tpl=open('/home/claude/new/ch10_template.md').read()
for k,v in R.items():
    if isinstance(v,(str,int,float)): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl)); open('/home/claude/wiki/Ch10-Inventory-and-Supply-Chain.md','w').write(tpl)
for k,v in R.items():
    if isinstance(v,(str,int,float)) and len(str(v))<110 and not k.startswith(('ABC','BW','P102','P106','P105_TAB')): print(k,":",v)
print(R['BW']); print(R['P102']); print(R['P102_BEST']); print(R['P106']); print(R['ABC'])
