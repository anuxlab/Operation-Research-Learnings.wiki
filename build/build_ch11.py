import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, math, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from queue_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
OUT='/home/claude/wiki/images/'
def save(n): plt.savefig(OUT+n,bbox_inches="tight",facecolor="white"); plt.close()
R={}; f=lambda x,d=4: f"{x:.{d}f}"
# ---- 11.1 M/M/1
lam,mu=8,10; r=mm1(lam,mu); m,W,S=sim_single(lam,lambda g,n:g.exponential(1/mu,n),n=600000,seed=11)
R.update(EX111_L=f(r['L'],2),EX111_LQ=f(r['Lq'],2),EX111_W=f(r['W']*60,1),EX111_WQ=f(r['Wq']*60,1),EX111_P5=f(.8**6,4),EX111_PW1=f(math.exp(-2),4),EX111_PWQ15=f(.8*math.exp(-(mu-lam)*.25),4))
R['EX111_SIMWQ']=f(m*60,1); R['EX111_SIMW']=f((W+S).mean()*60,1); R['EX111_SIMP1']=f(((W+S)>1).mean(),4); R['EX111_SIMPWQ15']=f((W>.25).mean(),4); R['EX111_SIMP0']=f((W==0).mean(),4); R['EX111_SIML']=f(lam*(W+S).mean(),2)
R['EX111_TAB']="\n".join(["| $`n`$ | "+" | ".join(str(k) for k in range(0,9))+" |","|---|"+"---|"*9,"| $`\\pi_n=(1-\\rho)\\rho^n`$ | "+" | ".join(f"{.2*.8**k:.4f}" for k in range(9))+" |"])
fig,ax=plt.subplots(1,2,figsize=(10,3.8)); ks=np.arange(0,20); ax[0].bar(ks,.2*.8**ks,color=BLUE); ax[0].set_xlabel("customers in system n"); ax[0].set_ylabel("probability"); ax[0].set_title("M/M/1 steady state, ρ = 0.8 (geometric)")
rho=np.linspace(.05,.97,200); ax[1].plot(rho,rho**2/(1-rho),color=RED); ax[1].axvline(.8,color=GREY,ls="--"); ax[1].set_xlabel("utilisation ρ"); ax[1].set_ylabel("Lq (customers waiting)"); ax[1].set_title("Queues explode as ρ → 1"); save("fig11_mm1.png")
# sample path
rng=np.random.default_rng(3); t=0; n=0; T=10; times=[0]; ns=[0]
while t<T:
    up=lam; dn=mu if n>0 else 0; tot=up+dn; t+=rng.exponential(1/tot); n= n+1 if rng.random()<up/tot else n-1; times.append(t); ns.append(n)
fig,ax=plt.subplots(figsize=(8,3)); ax.step(times,ns,where="post",color=BLUE); ax.set_xlim(0,T); ax.set_xlabel("hours"); ax.set_ylabel("customers in system"); ax.set_title("Example 11.1: a simulated sample path (λ=8, μ=10)"); save("fig11_path.png")
# ---- 11.2 M/M/1/K
K=5; rho_=lam/mu; pk_=np.array([rho_**n for n in range(K+1)]); pk_/=pk_.sum(); PB=pk_[K]; lam_eff=lam*(1-PB); Lk=(np.arange(K+1)*pk_).sum(); Wk=Lk/lam_eff
p_bd=birth_death(lambda n:lam,lambda n:mu,K); R.update(EX112_PB=f(PB,4),EX112_LE=f(lam_eff,3),EX112_L=f(Lk,3),EX112_W=f(Wk*60,2),EX112_LQ=f(Lk-lam_eff/mu,3),EX112_CHK=f(abs(p_bd-pk_).max(),12),EX112_UTIL=f(lam_eff/mu,4))
R['EX112_TAB']="\n".join(["| $`n`$ | "+" | ".join(str(k) for k in range(K+1))+" |","|---|"+"---|"*(K+1),"| $`\\pi_n`$ | "+" | ".join(f"{x:.4f}" for x in pk_)+" |"])
# ---- 11.3 M/M/c
lam3,mu3=40,15; rows=["| $`c`$ | $`\\rho=a/c`$ | $`C(c,a)=P(\\text{wait})`$ | $`L_q`$ | $`W_q`$ (s) | P(wait ≤ 30 s) |","|---|---|---|---|---|---|"]; res3={}
for c in (3,4,5,6):
    q=mmc(lam3,mu3,c); sl=1-q['C']*math.exp(-(c*mu3-lam3)*30/3600); res3[c]=(q,sl); rows.append(f"| {c} | {q['rho']:.3f} | {q['C']:.4f} | {q['Lq']:.3f} | {q['Wq']*3600:.1f} | {100*sl:.1f} % |")
R['EX113_TAB']="\n".join(rows)
for c in (4,5):
    ms,Wm,Sm=sim_multi(lam3,lambda g,n:g.exponential(1/mu3,n),c,n=500000,seed=30+c); R[f'EX113_SIM{c}']=f"mean Wq = {ms*3600:.1f} s (theory {res3[c][0]['Wq']*3600:.1f}); P(wait>0) = {(Wm>0).mean():.4f} (theory {res3[c][0]['C']:.4f}); P(wait ≤ 30 s) = {(Wm<=30/3600).mean()*100:.1f} % (theory {100*res3[c][1]:.1f} %)"
R['EX113_A']=f(lam3/mu3,4); R['EX113_P0']=f(1/(sum((lam3/mu3)**k/math.factorial(k) for k in range(4))+(lam3/mu3)**4/(math.factorial(4)*(1-lam3/(4*mu3)))),4)
fig,ax=plt.subplots(1,2,figsize=(10,3.6)); cs=np.arange(3,9); ax[0].plot(cs,[mmc(lam3,mu3,c)['C'] for c in cs],"o-",color=RED); ax[0].set_xlabel("agents c"); ax[0].set_ylabel("P(customer must wait)"); ax[0].set_title("Erlang C (λ=40, μ=15 per agent)")
ax[1].plot(cs,[100*(1-mmc(lam3,mu3,c)['C']*math.exp(-(c*mu3-lam3)*30/3600)) for c in cs],"s-",color=GREEN); ax[1].axhline(80,color=GREY,ls="--"); ax[1].set_xlabel("agents c"); ax[1].set_ylabel("% answered within 30 s"); ax[1].set_title("Service level; target 80 % needs c = 5"); save("fig11_erlang.png")
# ---- 11.4 economics
cs_,cw=300,400; rows=["| $`c`$ | Server cost $`300c`$ | Waiting cost $`400\\,L_q`$ | Total ₹/hour |","|---|---|---|---|"]; tot={}
for c in range(3,9): q=mmc(lam3,mu3,c); tot[c]=cs_*c+cw*q['Lq']; rows.append(f"| {c} | {cs_*c} | {cw*q['Lq']:,.1f} | **{tot[c]:,.1f}** |")
R['EX114_TAB']="\n".join(rows); R['EX114_BEST']=min(tot,key=tot.get); R['EX114_COST']=f"{min(tot.values()):,.1f}"
fig,ax=plt.subplots(figsize=(6.4,3.6)); ax.plot(list(tot),[cs_*c for c in tot],"--",color=BLUE,label="server cost"); ax.plot(list(tot),[cw*mmc(lam3,mu3,c)['Lq'] for c in tot],"--",color=ORANGE,label="waiting cost"); ax.plot(list(tot),list(tot.values()),"o-",color=RED,lw=2,label="total"); ax.set_ylim(0,3000); ax.legend(); ax.set_xlabel("agents c"); ax.set_ylabel("₹ per hour"); ax.set_title("Example 11.4: staffing trade-off"); save("fig11_staffing.png")
# ---- 11.5 machine interference
N=6; l5=.1; m5=.5; rows=["| Repairmen | $`P_0`$ | Machines down $`L`$ | Machines running | Availability | Repairman utilisation |","|---|---|---|---|---|---|"]; mi={}
for c in (1,2,3): d=machine_interference(N,l5,m5,c); mi[c]=d; rows.append(f"| {c} | {d['p'][0]:.4f} | {d['L']:.4f} | {d['running']:.4f} | {100*d['avail']:.2f} % | {100*d['util']:.2f} % |")
R['EX115_TAB']="\n".join(rows); d1=mi[1]; R['EX115_P']=", ".join(f"{x:.4f}" for x in d1['p']); 
wts=[math.factorial(N)/math.factorial(N-n)*(l5/m5)**n for n in range(N+1)]; R['EX115_W']=", ".join(f"{w:.4f}" for w in wts); R['EX115_SUM']=f"{sum(wts):.4f}"; R['EX115_P0']=f"{1/sum(wts):.4f}"
g=gillespie_machines(N,l5,m5,1,T=300000,seed=5); R['EX115_SIM']=f"{(np.arange(N+1)*g).sum():.4f} machines down (exact {d1['L']:.4f})"
down=500; rep=150; R['EX115_COST']="\n".join(["| Repairmen | Repair cost ₹/h | Downtime cost $`500L`$ | Total ₹/h |","|---|---|---|---|"]+[f"| {c} | {rep*c} | {down*mi[c]['L']:,.1f} | **{rep*c+down*mi[c]['L']:,.1f}** |" for c in (1,2,3)])
R['EX115_BEST']=min((1,2,3),key=lambda c:rep*c+down*mi[c]['L'])
# finite queueing table
rows=["| $`N`$ | $`X=\\lambda/(\\lambda+\\mu)`$ | Efficiency $`F`$ (1 repairman) | Efficiency $`F`$ (2 repairmen) |","|---|---|---|---|"]
for Nn in (4,6,8,10):
    for lm in (0.1,0.2):
        mu_=1.0; lam_=lm*mu_; X=lam_/(lam_+mu_); e1=machine_interference(Nn,lam_,mu_,1)['avail']; e2=machine_interference(Nn,lam_,mu_,2)['avail']; rows.append(f"| {Nn} | {X:.4f} | {e1:.3f} | {e2:.3f} |")
R['FQT']="\n".join(rows)
fig,ax=plt.subplots(1,2,figsize=(10,3.6)); w=.35; ks=np.arange(N+1); ax[0].bar(ks-w/2,mi[1]['p'],w,color=RED,label="1 repairman"); ax[0].bar(ks+w/2,mi[2]['p'],w,color=GREEN,label="2 repairmen"); ax[0].legend(); ax[0].set_xlabel("machines down n"); ax[0].set_ylabel("probability"); ax[0].set_title("Machine interference, N = 6")
cc=[1,2,3]; ax[1].plot(cc,[100*mi[c]['avail'] for c in cc],"o-",color=BLUE); ax[1].set_xlabel("repairmen"); ax[1].set_ylabel("machine availability (%)"); ax[1].set_title("Diminishing returns of extra repairmen"); save("fig11_machines.png")
# ---- 11.6 M/G/1
lam6=8; ms=.1; p1=(1+math.sqrt(3/5))/2; mu1=2*p1/ms; mu2=2*(1-p1)/ms
dists={"Deterministic (cv²=0)":(0.0,lambda g,n:np.full(n,ms)),"Erlang-2 (cv²=0.5)":(0.5,lambda g,n:g.gamma(2,ms/2,n)),"Exponential (cv²=1)":(1.0,lambda g,n:g.exponential(ms,n)),"Hyperexponential (cv²=4)":(4.0,lambda g,n:np.where(g.random(n)<p1,g.exponential(1/mu1,n),g.exponential(1/mu2,n)))}
rows=["| Service-time distribution | $`c_s^2`$ | $`E[S^2]`$ | $`W_q`$ (P–K), min | $`L_q`$ | $`W_q`$ simulation, min |","|---|---|---|---|---|---|"]; sim6={}
for k,(cv2,smp) in dists.items():
    q=pk(lam6,ms,cv2); m6,_,_=sim_single(lam6,smp,n=800000,seed=61); sim6[k]=m6; rows.append(f"| {k} | {cv2:g} | {ms**2*(1+cv2):.4f} | {q['Wq']*60:.2f} | {q['Lq']:.2f} | {m6*60:.2f} |")
R['EX116_TAB']="\n".join(rows); R['EX116_P1']=f"{p1:.4f}"; R['EX116_MU1']=f"{mu1:.3f}"; R['EX116_MU2']=f"{mu2:.3f}"
cvs=np.linspace(0,4,50); fig,ax=plt.subplots(figsize=(6.6,3.8)); ax.plot(cvs,[pk(lam6,ms,c)['Wq']*60 for c in cvs],color=BLUE,label="Pollaczek–Khinchine"); ax.scatter([v[0] for v in dists.values()],[sim6[k]*60 for k in dists],color=RED,zorder=3,label="simulation"); ax.set_xlabel("service-time variability c_s²"); ax.set_ylabel("mean wait in queue (min)"); ax.legend(); ax.set_title("Example 11.6: variability, not just the mean, creates queues"); save("fig11_pk.png")
# ---- 11.7 M/G/c
lam7=24; mu7=10; c7=3; cv2=2.25; sg=math.sqrt(math.log(1+cv2)); mu_l=math.log(.1)-sg**2/2
mmcq=mmc(lam7,mu7,c7); ac=mmcq['Wq']*(1+cv2)/2; m7,_,_=sim_multi(lam7,lambda g,n:g.lognormal(mu_l,sg,n),c7,n=600000,seed=71); m7e,_,_=sim_multi(lam7,lambda g,n:g.exponential(.1,n),c7,n=600000,seed=72)
R.update(EX117_MMC=f(mmcq['Wq']*60,2),EX117_AC=f(ac*60,2),EX117_SIM=f(m7*60,2),EX117_SIME=f(m7e*60,2),EX117_C=f(mmcq['C'],4),EX117_ERR=f(100*(ac-m7)/m7,1),EX117_RHO=f(mmcq['rho'],3))
fig,ax=plt.subplots(figsize=(6,3.6)); ax.bar(["M/M/3\n(exact)","M/M/3\nsimulated","M/G/3\nAllen–Cunneen","M/G/3\nsimulated\n(cv²=2.25)"],[mmcq['Wq']*60,m7e*60,ac*60,m7*60],color=[BLUE,BLUE,ORANGE,RED]); ax.set_ylabel("mean wait in queue (min)"); ax.set_title("Example 11.7: M/G/c approximation"); save("fig11_mgc.png")
# ---- practice
q=mm1(9,12); R.update(P111_L=f(q['L'],2),P111_LQ=f(q['Lq'],2),P111_W=f(q['W']*60,1),P111_WQ=f(q['Wq']*60,1),P111_P4=f(.75**4,4),P111_PW=f(math.exp(-(12-9)*.5),4),P111_P0=f(.25,3))
for c in (2,3):
    q=mmc(18,10,c); R[f'P112_{c}']=f"{q['rho']:.3f} | {q['C']:.4f} | {q['Lq']:.3f} | {q['Wq']*60:.2f} | {q['W']*60:.2f} | {q['L']:.3f}"
R['P112_A']="1.8"
Kp=4; lam_p=6; mu_p=5; rp=lam_p/mu_p; pp=np.array([rp**n for n in range(Kp+1)]); pp/=pp.sum(); le=lam_p*(1-pp[Kp]); Lp=(np.arange(Kp+1)*pp).sum()
R['P113_TAB']="\n".join(["| $`n`$ | "+" | ".join(map(str,range(Kp+1)))+" |","|---|"+"---|"*(Kp+1),"| $`\\pi_n`$ | "+" | ".join(f"{x:.4f}" for x in pp)+" |"]); R.update(P113_PB=f(pp[Kp],4),P113_LE=f(le,3),P113_L=f(Lp,3),P113_W=f(Lp/le*60,2),P113_LOST=f(lam_p*pp[Kp],3),P113_UTIL=f(le/mu_p,4),P113_SUMW=f(sum(rp**n for n in range(Kp+1)),4))
fig,ax=plt.subplots(figsize=(6,3.4)); ax.bar(range(Kp+1),pp,color=[BLUE]*Kp+[RED]); ax.set_xlabel("n in system (K=4 is the full system; red = blocking state)"); ax.set_title("P11.3 M/M/1/4 (ρ = 1.2)"); save("fig_p11_3.png")
N4=4; l4=.2; m4=1.0; d=machine_interference(N4,l4,m4,1); d2=machine_interference(N4,l4,m4,2); wts=[math.factorial(N4)/math.factorial(N4-n)*(l4/m4)**n for n in range(N4+1)]
R['P114_W']=", ".join(f"{w:.4f}" for w in wts); R['P114_SUM']=f"{sum(wts):.4f}"; R['P114_P']=", ".join(f"{x:.4f}" for x in d['p']); R['P114_L']=f"{d['L']:.4f}"; R['P114_AV']=f"{100*d['avail']:.2f}"; R['P114_UT']=f"{100*d['util']:.2f}"; R['P114_L2']=f"{d2['L']:.4f}"; R['P114_AV2']=f"{100*d2['avail']:.2f}"; R['P114_TH']=f"{d['thr']:.4f}"
ms5=1/6; sd=(8/60)/math.sqrt(12); cvu=(sd/ms5)**2*1.0; # uniform 6..14 min: sd in hours
sd_h=(8/60)/math.sqrt(12); cv2u=sd_h**2/ms5**2; q=pk(5,ms5,cv2u); q1=pk(5,ms5,1.0)
R.update(P115_CV2=f(cv2u,4),P115_ES2=f(ms5**2*(1+cv2u),5),P115_WQ=f(q['Wq']*60,2),P115_LQ=f(q['Lq'],3),P115_W=f(q['W']*60,2),P115_WQ1=f(q1['Wq']*60,2),P115_RHO=f(q['rho'],4))
m_,_,_=sim_single(5,lambda g,n:g.uniform(6/60,14/60,n),n=800000,seed=15); R['P115_SIM']=f(m_*60,2)
lam6b=30; mu6b=12; cs2=200; cw2=300; rows=["| $`c`$ | $`\\rho`$ | $`L_q`$ | Server cost | Waiting cost | Total ₹/h |","|---|---|---|---|---|---|"]; tt={}
for c in range(3,9): 
    qq=mmc(lam6b,mu6b,c); tt[c]=cs2*c+cw2*qq['Lq']; rows.append(f"| {c} | {qq['rho']:.3f} | {qq['Lq']:.3f} | {cs2*c} | {cw2*qq['Lq']:,.1f} | **{tt[c]:,.1f}** |")
R['P116_TAB']="\n".join(rows); R['P116_BEST']=min(tt,key=tt.get); R['P116_COST']=f"{min(tt.values()):,.1f}"; R['P116_A']=f(lam6b/mu6b,2)
# P11.8 experiment: transient bias & batch means
rho_=.9; lam8=.9; mu8=1.0; theo=rho_/(mu8-lam8); reps=300; n=2000; means=[]; means_w=[]; cover=[]
for r_ in range(reps):
    rng=np.random.default_rng(1000+r_); A=rng.exponential(1/lam8,n); Sx=rng.exponential(1/mu8,n); W=np.zeros(n)
    for i in range(1,n): W[i]=max(0.0,W[i-1]+Sx[i-1]-A[i])
    means.append(W.mean()); means_w.append(W[500:].mean()); cover.append(abs(W.mean()-theo)<=1.96*W.std()/math.sqrt(n))
means=np.array(means); means_w=np.array(means_w)
R['EXP_THEO']=f(theo,2); R['EXP_M']=f(means.mean(),3); R['EXP_MW']=f(means_w.mean(),3); R['EXP_SD']=f(means.std(),3); R['EXP_SDW']=f(means_w.std(),3); R['EXP_BIAS']=f(100*(means.mean()/theo-1),1); R['EXP_BIASW']=f(100*(means_w.mean()/theo-1),1)
cov=lambda x:np.mean(np.abs(x.mean()-theo)<=1.96*x.std()); R['EXP_COV']=f(100*np.mean(cover),1)
# long run + batch means single run
rng=np.random.default_rng(77); n=400000; A=rng.exponential(1/lam8,n); Sx=rng.exponential(1/mu8,n); W=np.zeros(n)
for i in range(1,n): W[i]=max(0.0,W[i-1]+Sx[i-1]-A[i])
Wd=W[20000:]; B=40; bm=Wd[:len(Wd)//B*B].reshape(B,-1).mean(axis=1); hw=2.02*bm.std(ddof=1)/math.sqrt(B); R['EXP_LONG']=f(Wd.mean(),3); R['EXP_HW']=f(hw,3); R['EXP_NAIVE']=f(1.96*Wd.std()/math.sqrt(len(Wd)),4)
fig,ax=plt.subplots(1,2,figsize=(10,3.6)); ax[0].hist(means,bins=25,alpha=.6,color=RED,label="include warm-up"); ax[0].hist(means_w,bins=25,alpha=.6,color=BLUE,label="delete first 500"); ax[0].axvline(theo,color="k",ls="--"); ax[0].legend(fontsize=8); ax[0].set_xlabel("average wait of a 2000-customer run"); ax[0].set_title("ρ = 0.9: 300 replications")
cw_=np.cumsum(W)/np.arange(1,len(W)+1); ax[1].plot(cw_[:100000][::200],color=BLUE); ax[1].axhline(theo,color="k",ls="--"); ax[1].set_xlabel("customers (× 200)"); ax[1].set_ylabel("running average wait"); ax[1].set_title("Slow convergence at high utilisation"); save("fig_p11_8.png")
tpl=open('/home/claude/new/ch11_template.md').read()
for k,v in R.items(): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl)); open('/home/claude/wiki/Ch11-Queueing-Theory.md','w').write(tpl)
for k,v in R.items():
    if len(str(v))<150 and not k.endswith(('TAB','FQT')) : print(k,":",v)
for k in ('EX113_TAB','EX115_TAB','EX115_COST','EX116_TAB','EX114_TAB','P113_TAB'): print(R[k])
