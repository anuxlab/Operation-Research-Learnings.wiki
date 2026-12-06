import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, itertools, math, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, networkx as nx
from matplotlib.patches import Rectangle
from scipy.stats import norm
from project_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
OUT='/home/claude/wiki/images/'
def save(n): plt.savefig(OUT+n,bbox_inches="tight",facecolor="white"); plt.close()
R={}
def cpm_md(acts,r):
    L=["| Activity | Duration | Predecessors | ES | EF | LS | LF | Total float | Free float | Critical? |","|---|---|---|---|---|---|---|---|---|---|"]
    for a in sorted(acts):
        L.append(f"| **{a}** | {acts[a][0]} | {', '.join(acts[a][1]) or '–'} | {r['ES'][a]} | {r['EF'][a]} | {r['LS'][a]} | {r['LF'][a]} | {r['TF'][a]} | {r['FF'][a]} | {'**yes**' if r['TF'][a]==0 else 'no'} |")
    return "\n".join(L)
def draw_net(acts,r,fname,title):
    G=r['G']; lev={}
    for a in r['order']: lev[a]=max([lev[q]+1 for q in acts[a][1]],default=0)
    cols={}; 
    for a in r['order']: cols.setdefault(lev[a],[]).append(a)
    pos={}
    for l,ns in cols.items():
        for k,a in enumerate(ns): pos[a]=(l*2.2,-k*1.7+(len(ns)-1)*.85)
    fig,ax=plt.subplots(figsize=(2.3*(max(lev.values())+1)+1,2.2*max(len(v) for v in cols.values())+.8)); crit=set(r['crit'])
    for u,v in G.edges: ax.annotate("",pos[v],pos[u],arrowprops=dict(arrowstyle="-|>",color=RED if (u in crit and v in crit and r['EF'][u]==r['ES'][v]) else GREY,lw=2.4 if (u in crit and v in crit) else 1,shrinkA=22,shrinkB=22))
    for a,(x,y) in pos.items():
        ax.add_patch(Rectangle((x-.6,y-.5),1.2,1.0,fc="#fee2e2" if a in crit else "#dbeafe",ec="k",lw=1.6 if a in crit else 1))
        ax.text(x,y+.22,f"{a} ({acts[a][0]})",ha="center",va="center",weight="bold",fontsize=9); ax.text(x,y-.08,f"ES {r['ES'][a]}  EF {r['EF'][a]}",ha="center",va="center",fontsize=7.5); ax.text(x,y-.33,f"LS {r['LS'][a]}  LF {r['LF'][a]}",ha="center",va="center",fontsize=7.5)
    ax.set_xlim(-1,max(p[0] for p in pos.values())+1); ax.set_ylim(min(p[1] for p in pos.values())-.9,max(p[1] for p in pos.values())+.9); ax.axis("off"); ax.set_title(title); save(fname)
def gantt(acts,r,fname,title):
    names=sorted(acts,reverse=True); fig,ax=plt.subplots(figsize=(8,3.6))
    for i,a in enumerate(names):
        ax.barh(i,acts[a][0],left=r['ES'][a],color=RED if r['TF'][a]==0 else BLUE,edgecolor="k"); 
        if r['TF'][a]>0: ax.barh(i,r['TF'][a],left=r['EF'][a],color="#e5e7eb",edgecolor="k",hatch="//")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_xlabel("time"); ax.set_title(title+" (red = critical, hatched = float)"); save(fname)
# ---- 9.1 CPM
acts={"A":(3,[]),"B":(3,[]),"C":(2,["A"]),"D":(5,["A"]),"E":(4,["B"]),"F":(3,["C","D"]),"G":(6,["D","E"]),"H":(2,["F","G"]),"I":(4,["E"]),"J":(3,["H","I"])}
r=cpm(acts); R['EX91']=cpm_md(acts,r); R['EX91_T']=r['T']; R['EX91_PATH']=" → ".join(r['paths'][0])
draw_net(acts,r,"fig09_cpm_network.png","Example 9.1: activity-on-node network (critical path in red)"); gantt(acts,r,"fig09_gantt.png","Example 9.1 early-start Gantt chart")
# forward/backward pass narrative strings
R['EX91_FWD']="; ".join(f"ES({a})={r['ES'][a]}, EF({a})={r['EF'][a]}" for a in r['order'])
# ---- 9.2 PERT
a3={"A":(2,3,4),"B":(2,3,4),"C":(1,2,3),"D":(3,5,7),"E":(2,4,6),"F":(2,3,4),"G":(4,6,8),"H":(1,2,3),"I":(3,4,5),"J":(2,3,4)}
te={k:(a+4*m+b)/6 for k,(a,m,b) in a3.items()}; var={k:((b-a)/6)**2 for k,(a,m,b) in a3.items()}
L=["| Activity | $`a`$ | $`m`$ | $`b`$ | $`t_e=\\frac{a+4m+b}{6}`$ | $`\\sigma^2=\\left(\\frac{b-a}{6}\\right)^2`$ |","|---|---|---|---|---|---|"]
for k in sorted(a3): L.append(f"| {k} | {a3[k][0]} | {a3[k][1]} | {a3[k][2]} | {te[k]:g} | {var[k]:.4f} |")
R['EX92_TAB']="\n".join(L); cp=r['paths'][0]; mu=sum(te[a] for a in cp); s2=sum(var[a] for a in cp); sd=math.sqrt(s2); R['EX92_MU']=mu; R['EX92_VAR']=f"{s2:.4f}"; R['EX92_SD']=f"{sd:.4f}"
R['EX92_P21']=f"{norm.cdf((21-mu)/sd):.4f}"; R['EX92_Z21']=f"{(21-mu)/sd:.3f}"; R['EX92_P19']=f"{norm.cdf((19-mu)/sd):.4f}"; R['EX92_T95']=f"{mu+norm.ppf(.95)*sd:.2f}"
# Monte Carlo with triangular
rng=np.random.default_rng(9); N=200000; order=r['order']; dur={k:rng.triangular(a,m,b,N) for k,(a,m,b) in a3.items()}; EF={}
for a in order: EF[a]=np.maximum.reduce([EF[q] for q in acts[a][1]]) + dur[a] if acts[a][1] else dur[a]
Tsim=EF["J"]; R['EX92_MC_MEAN']=f"{Tsim.mean():.3f}"; R['EX92_MC_SD']=f"{Tsim.std():.3f}"; R['EX92_MC_P21']=f"{(Tsim<=21).mean():.4f}"; R['EX92_MC_P19']=f"{(Tsim<=19).mean():.4f}"
fig,ax=plt.subplots(figsize=(7,3.8)); ax.hist(Tsim,bins=70,density=True,color="#bfdbfe",edgecolor="white",label="Monte-Carlo (200 000 runs)"); xs=np.linspace(14,26,300); ax.plot(xs,norm.pdf(xs,mu,sd),color=RED,lw=2,label=f"PERT normal N({mu:g}, {sd:.2f}²)"); ax.axvline(21,color=GREY,ls="--"); ax.text(21.1,.05,"T=21",color=GREY)
ax.set_xlabel("project duration"); ax.legend(fontsize=8); ax.set_title("Example 9.2: PERT approximation vs simulation"); save("fig09_pert.png")
# ---- 9.3 crashing
cr={"A":(4,2,400,600,[]),"B":(6,4,500,800,["A"]),"C":(5,4,300,400,["A"]),"D":(3,2,200,350,["B"]),"E":(4,2,600,900,["C"]),"F":(2,1,150,250,["D","E"])}
ac2={k:(v[0],v[4]) for k,v in cr.items()}; r2=cpm(ac2); normal_cost=sum(v[2] for v in cr.values())
L=["| Activity | Normal time | Crash time | Normal cost | Crash cost | Max crash | Cost slope (per day) |","|---|---|---|---|---|---|---|"]
for k,v in cr.items(): L.append(f"| {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | {v[0]-v[1]} | {(v[3]-v[2])/(v[0]-v[1]):g} |")
R['EX93_TAB']="\n".join(L); R['EX93_NORMAL']=normal_cost; R['EX93_CP']="; ".join(" → ".join(p) for p in r2['paths']); R['EX93_T']=r2['T']
rows=["| Target duration | Extra crash cost | Total cost | Activities crashed (days) |","|---|---|---|---|"]; curve=[]
for T in range(r2['T'],8,-1):
    out=crash_lp(cr,T)
    if out is None: break
    cc,y,sl=out; curve.append((T,cc)); rows.append(f"| {T} | {cc:g} | {normal_cost+cc:g} | "+(", ".join(f"{k}: {v:g}" for k,v in y.items() if v>1e-6) or "none")+" |")
R['EX93_LP']="\n".join(rows); R['EX93_MIN']=curve[-1][0]
# indirect cost
ind=lambda T:120*T
fig,ax=plt.subplots(figsize=(7,3.8)); Ts=[c[0] for c in curve]; direct=[normal_cost+c[1] for c in curve]; tot=[d+ind(T) for d,T in zip(direct,Ts)]
ax.plot(Ts,direct,"o-",color=BLUE,label="direct cost (normal + crash)"); ax.plot(Ts,[ind(T) for T in Ts],"s--",color=GREY,label="indirect cost (120/day)"); ax.plot(Ts,tot,"^-",color=RED,lw=2,label="total cost"); bi=int(np.argmin(tot)); ax.scatter([Ts[bi]],[tot[bi]],s=140,color=GREEN,zorder=4)
ax.invert_xaxis(); ax.set_xlabel("project duration (days)"); ax.set_ylabel("cost"); ax.legend(fontsize=8); ax.set_title("Example 9.3: time–cost trade-off"); save("fig09_time_cost.png")
R['EX93_BEST']=f"{Ts[bi]} days, total cost {tot[bi]:g}"; R['EX93_TOT']="\n".join(["| Duration | Direct | Indirect (120/day) | Total |","|---|---|---|---|"]+[f"| {T} | {d:g} | {ind(T)} | {t:g} |" for T,d,t in zip(Ts,direct,tot)])
# ---- 9.4 resource levelling
res={"A":4,"B":3,"C":2,"D":3,"E":2,"F":4,"G":3,"H":2,"I":3,"J":4}; T=r['T']; nc=[a for a in sorted(acts) if r['TF'][a]>0]
def usage(st): 
    u=[0]*T
    for a,s in st.items():
        for t in range(s,s+acts[a][0]): u[t]+=res[a]
    return u
base={a:r['ES'][a] for a in acts}; sols=[]
for sh in itertools.product(*[range(r['TF'][a]+1) for a in nc]):
    st=dict(base)
    for a,d in zip(nc,sh): st[a]=r['ES'][a]+d
    if all(st[a]>=max([st[q]+acts[q][0] for q in acts[a][1]],default=0) for a in acts): u=usage(st); sols.append((max(u),sum(x*x for x in u),sh,u,st))
sols.sort(key=lambda x:(x[0],x[1])); u0=usage(base); bst=sols[0]; R['EX94_N']=len(sols)
R['EX94_U0']=u0; R['EX94_U1']=bst[3]; R['EX94_SH']=", ".join(f"{a}: +{d}" for a,d in zip(nc,bst[2])); R['EX94_PK']=f"{max(u0)} → {bst[0]}"; R['EX94_SS']=f"{sum(x*x for x in u0)} → {bst[1]}"; R['EX94_ST']=", ".join(f"{a} starts at {bst[4][a]}" for a in nc)
fig,ax=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
for a_,u,t_ in zip(ax,(u0,bst[3]),("Early-start schedule (peak 10)","Levelled schedule (peak 7)")): a_.bar(range(1,T+1),u,color=BLUE,edgecolor="k"); a_.axhline(np.mean(u0),color=RED,ls="--"); a_.set_title(t_); a_.set_xlabel("day"); a_.set_ylim(0,11)
ax[0].set_ylabel("workers"); save("fig09_levelling.png")
# ---- 9.5 Johnson
jobs={"J1":(5,2),"J2":(1,6),"J3":(9,7),"J4":(3,8),"J5":(10,4)}; seq=johnson(jobs); rows,mk=flowshop_schedule(jobs,seq)
bf=min((flowshop_schedule(jobs,list(p))[1],p) for p in itertools.permutations(jobs)); R['EX95_SEQ']=" → ".join(seq); R['EX95_MK']=mk; R['EX95_BF']=f"{bf[0]} (e.g. {' → '.join(bf[1])})"
R['EX95_TAB']="\n".join(["| Job | Machine 1: start–end | Machine 2: start–end |","|---|---|---|"]+[f"| {j} | {s1}–{e1} | {s2}–{e2} |" for j,s1,e1,s2,e2 in rows]); R['EX95_FIFO']=flowshop_schedule(jobs,list(jobs))[1]
def gantt2(rows,fname,title):
    fig,ax=plt.subplots(figsize=(8,2.8)); cols=[BLUE,ORANGE,GREEN,PURPLE,RED,GREY]
    for k,(j,s1,e1,s2,e2) in enumerate(rows): ax.barh(1,e1-s1,left=s1,color=cols[k%6],edgecolor="k"); ax.text((s1+e1)/2,1,j,ha="center",va="center",color="white"); ax.barh(0,e2-s2,left=s2,color=cols[k%6],edgecolor="k"); ax.text((s2+e2)/2,0,j,ha="center",va="center",color="white")
    ax.set_yticks([0,1]); ax.set_yticklabels(["Machine 2","Machine 1"]); ax.set_xlabel("time"); ax.set_title(title); save(fname)
gantt2(rows,"fig09_johnson.png",f"Example 9.5: Johnson sequence {' → '.join(seq)}, makespan {mk}")
# ---- 9.6 single machine
p={"J1":4,"J2":7,"J3":2,"J4":6,"J5":5}; d={"J1":12,"J2":20,"J3":6,"J4":15,"J5":10}
def eval_seq(seq):
    t=0; C={}; 
    for j in seq: t+=p[j]; C[j]=t
    return C,sum(C.values())/len(C),max(C[j]-d[j] for j in seq),sum(1 for j in seq if C[j]>d[j])
spt=sorted(p,key=lambda j:p[j]); edd=sorted(d,key=lambda j:d[j])
def moore(p,d):
    seq=[]; 
    for j in sorted(d,key=lambda j:d[j]):
        seq.append(j)
        if sum(p[x] for x in seq)>d[j]: rem=max(seq,key=lambda x:p[x]); seq.remove(rem); late.append(rem)
    return seq
late=[]; mh=moore(p,d); mh_full=mh+late
def row(name,seq):
    C,mf,lm,nl=eval_seq(seq); return f"| {name} | {' → '.join(seq)} | {', '.join(f'{j}:{C[j]}' for j in seq)} | {mf:.2f} | {lm} | {nl} |"
R['EX96']="\n".join(["| Rule | Sequence | Completion times | Mean flow time | Max lateness | # late |","|---|---|---|---|---|---|",row("SPT",spt),row("EDD",edd),row("Moore–Hodgson",mh_full),row("Arbitrary (J1…J5)",list(p))])
perms=list(itertools.permutations(p)); R['EX96_BF']=f"min mean flow {min(eval_seq(q)[1] for q in perms):.2f}; min Lmax {min(eval_seq(q)[2] for q in perms)}; min late jobs {min(eval_seq(q)[3] for q in perms)}"
# ---- 9.7 DSM
names=list("ABCDEFGH"); deps={("B","A"),("C","B"),("D","C"),("B","D"),("E","C"),("F","E"),("G","F"),("F","G"),("H","G"),("H","D")}
blocks=dsm_partition(names,deps); order=[x for b in blocks for x in b]
def dsm_mat(order): 
    M=np.zeros((len(order),len(order)),int)
    for i,j in deps: M[order.index(i),order.index(j)]=1
    return M
fig,ax=plt.subplots(1,2,figsize=(10,4.3))
for a_,od,t_ in zip(ax,(names,order),("Original order (marks above the diagonal = feedback)","After partitioning (blocks on the diagonal)")):
    M=dsm_mat(od); a_.imshow(M,cmap="Blues",vmin=0,vmax=1.4)
    for i in range(8):
        for j in range(8):
            if M[i,j]: a_.text(j,i,"×",ha="center",va="center",fontsize=11)
    a_.set_xticks(range(8)); a_.set_xticklabels(od); a_.set_yticks(range(8)); a_.set_yticklabels(od); a_.set_title(t_,fontsize=9); a_.grid(False); a_.xaxis.tick_top()
pos=0
for b in blocks:
    ax[1].add_patch(Rectangle((pos-.5,pos-.5),len(b),len(b),fill=False,ec=RED,lw=2.5)); pos+=len(b)
fig.suptitle("Example 9.7: DSM — row i, column j marked if task i needs input from task j"); save("fig09_dsm.png")
R['EX97_BLOCKS']="; ".join("{"+", ".join(b)+"}" for b in blocks); R['EX97_ORDER']=" → ".join(order)
def dsm_md(od):
    M=dsm_mat(od); L=["| |"+"".join(f" {x} |" for x in od),"|---|"+"---|"*8]
    for i,x in enumerate(od): L.append(f"| **{x}** | "+" | ".join("×" if M[i,j] else "·" for j in range(8))+" |")
    return "\n".join(L)
R['EX97_M0']=dsm_md(names); R['EX97_M1']=dsm_md(order)
# ---- 9.8 M7: prioritisation matrix + interrelationship digraph
crit_w={"Cost":.4,"Time to implement":.35,"Risk reduction":.25}; opts={"Option 1: new ERP":(3,2,9),"Option 2: automate scheduling":(8,7,6),"Option 3: train staff":(9,8,4),"Option 4: outsource":(5,9,3)}
L=["| Option | Cost (0.40) | Time (0.35) | Risk (0.25) | Weighted score |","|---|---|---|---|---|"]; sc={}
for k,v in opts.items(): sc[k]=sum(w*s for w,s in zip(crit_w.values(),v)); L.append(f"| {k} | {v[0]} | {v[1]} | {v[2]} | **{sc[k]:.2f}** |")
R['EX98_PM']="\n".join(L); R['EX98_BEST']=max(sc,key=sc.get)
iss=["Unclear ownership","Poor requirements","Late decisions","Scope creep","Rework","Schedule slip","Cost overrun"]; arcs=[(0,1),(0,2),(1,3),(1,4),(2,3),(2,5),(3,4),(3,5),(4,6),(4,5),(5,6)]
outd={i:sum(1 for a,b in arcs if a==i) for i in range(7)}; ind={i:sum(1 for a,b in arcs if b==i) for i in range(7)}
R['EX98_ID']="\n".join(["| Issue | Arrows out | Arrows in | out − in | Role |","|---|---|---|---|---|"]+[f"| {iss[i]} | {outd[i]} | {ind[i]} | {outd[i]-ind[i]:+d} | {'**driver (root cause)**' if outd[i]-ind[i]>=2 else ('**outcome**' if outd[i]-ind[i]<=-2 else 'intermediate')} |" for i in range(7)])
G=nx.DiGraph(); G.add_nodes_from(range(7)); G.add_edges_from(arcs); posn={0:(0,1),1:(1.4,1.8),2:(1.4,.2),3:(2.8,1.8),4:(2.8,.2),5:(4.2,1.4),6:(5.2,.6)}
fig,ax=plt.subplots(figsize=(8.4,3.8)); nx.draw_networkx_nodes(G,posn,ax=ax,node_size=2200,node_color=["#fecaca" if outd[i]-ind[i]>=2 else ("#bbf7d0" if outd[i]-ind[i]<=-2 else "#dbeafe") for i in range(7)],edgecolors="k")
nx.draw_networkx_labels(G,posn,labels={i:iss[i].replace(" ","\n") for i in range(7)},ax=ax,font_size=7); nx.draw_networkx_edges(G,posn,ax=ax,arrowsize=14,node_size=2200,edge_color=GREY); ax.set_title("Interrelationship digraph (red = driver, green = outcome)"); ax.axis("off"); save("fig09_digraph.png")
# ---- practice
# P9.1 CPM
pa={"A":(4,[]),"B":(6,[]),"C":(3,["A"]),"D":(5,["A","B"]),"E":(7,["C"]),"F":(2,["D"]),"G":(4,["E","F"]),"H":(3,["F"])}
pr=cpm(pa); R['P91']=cpm_md(pa,pr); R['P91_T']=pr['T']; R['P91_PATHS']="; ".join(" → ".join(p_) for p_ in pr['paths']); draw_net(pa,pr,"fig_p9_1.png","P9.1 network")
# P9.2 PERT
a3b={"A":(2,3,4,[]),"B":(3,5,9,["A"]),"C":(4,6,14,["A"]),"D":(2,3,4,["B"]),"E":(3,4,11,["C"]),"F":(1,2,3,["D","E"])}
pt={k:(a+4*m+b)/6 for k,(a,m,b,q) in a3b.items()}; pv={k:((b-a)/6)**2 for k,(a,m,b,q) in a3b.items()}; pp=cpm({k:(pt[k],v[3]) for k,v in a3b.items()})
R['P92_TAB']="\n".join(["| Activity | $`a`$ | $`m`$ | $`b`$ | $`t_e`$ | $`\\sigma^2`$ |","|---|---|---|---|---|---|"]+[f"| {k} | {a3b[k][0]} | {a3b[k][1]} | {a3b[k][2]} | {pt[k]:.3f} | {pv[k]:.3f} |" for k in sorted(a3b)])
cp2=pp['paths'][0]; mu2=sum(pt[a] for a in cp2); s22=sum(pv[a] for a in cp2); R['P92_CP']=" → ".join(cp2); R['P92_MU']=f"{mu2:.3f}"; R['P92_VAR']=f"{s22:.3f}"; R['P92_SD']=f"{math.sqrt(s22):.3f}"
R['P92_Z']=f"{(17-mu2)/math.sqrt(s22):.3f}"; R['P92_P']=f"{norm.cdf((17-mu2)/math.sqrt(s22)):.4f}"; R['P92_Z19']=f"{(19-mu2)/math.sqrt(s22):.3f}"; R['P92_P19']=f"{norm.cdf((19-mu2)/math.sqrt(s22)):.4f}"; R['P92_T95']=f"{mu2+norm.ppf(.95)*math.sqrt(s22):.2f}"; R['P92_PATHS']="; ".join(f"{' → '.join(p_)} = {sum(pt[a] for a in p_):.3f}" for p_ in nx.all_simple_paths(pp['G'],'A','F'))
# P9.3 crash
cr3={"A":(5,3,500,800,[]),"B":(4,3,300,400,["A"]),"C":(6,4,600,1000,["A"]),"D":(3,2,250,400,["B","C"]),"E":(4,2,400,700,["D"])}
a3c={k:(v[0],v[4]) for k,v in cr3.items()}; r3=cpm(a3c); nc3=sum(v[2] for v in cr3.values())
L=["| Activity | Normal time | Crash time | Normal cost | Crash cost | Cost slope |","|---|---|---|---|---|---|"]+[f"| {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | {(v[3]-v[2])/(v[0]-v[1]):g} |" for k,v in cr3.items()]
R['P93_TAB']="\n".join(L); rows=["| Target | Extra crash cost | Total cost | Crashed (days) |","|---|---|---|---|"]
for T in range(r3['T'],4,-1):
    out=crash_lp(cr3,T)
    if out is None: break
    cc,y,sl=out; rows.append(f"| {T} | {cc:g} | {nc3+cc:g} | "+(", ".join(f"{k}: {v:g}" for k,v in y.items() if v>1e-6) or "none")+" |"); last=T
R['P93_LP']="\n".join(rows); R['P93_T']=r3['T']; R['P93_PATH']=" → ".join(r3['paths'][0]); R['P93_MIN']=last; R['P93_NC']=nc3
# P9.4 Johnson 6 jobs
j6={"J1":(3,6),"J2":(8,2),"J3":(4,7),"J4":(9,5),"J5":(6,6),"J6":(2,3)}; s6=johnson(j6); rows6,mk6=flowshop_schedule(j6,s6); bf6=min(flowshop_schedule(j6,list(q))[1] for q in itertools.permutations(j6))
R['P94_SEQ']=" → ".join(s6); R['P94_MK']=mk6; R['P94_BF']=bf6; R['P94_FIFO']=flowshop_schedule(j6,list(j6))[1]; R['P94_TAB']="\n".join(["| Job | M1 start–end | M2 start–end |","|---|---|---|"]+[f"| {j} | {a}–{b} | {c}–{d_} |" for j,a,b,c,d_ in rows6]); gantt2(rows6,"fig_p9_4.png",f"P9.4 Johnson sequence, makespan {mk6}")
# P9.5 single machine
p={"J1":4,"J2":7,"J3":2,"J4":6,"J5":5,"J6":3}; d={"J1":10,"J2":22,"J3":6,"J4":15,"J5":9,"J6":12}
spt=sorted(p,key=lambda j:p[j]); edd=sorted(d,key=lambda j:d[j]); late=[]; mh=moore(p,d); mh_full=mh+late
R['P95']="\n".join(["| Rule | Sequence | Completion times | Mean flow time | Max lateness | # late |","|---|---|---|---|---|---|",row("SPT",spt),row("EDD",edd),row("Moore–Hodgson",mh_full)])
perms=list(itertools.permutations(p)); R['P95_BF']=f"min mean flow {min(eval_seq(q)[1] for q in perms):.2f}; min Lmax {min(eval_seq(q)[2] for q in perms)}; min late jobs {min(eval_seq(q)[3] for q in perms)}"
R['P95_MH']=f"{' → '.join(mh)} then late: {', '.join(late)}"
# P9.6 DSM
names7=list("ABCDEFG"); deps7={("B","A"),("C","B"),("D","C"),("C","D"),("E","D"),("F","E"),("G","F"),("E","G"),("G","B")}
bl7=dsm_partition(names7,deps7); R['P96_BLOCKS']="; ".join("{"+", ".join(b)+"}" for b in bl7)
def dsm_md2(od,deps):
    L=["| |"+"".join(f" {x} |" for x in od),"|---|"+"---|"*len(od)]
    for i in od: L.append(f"| **{i}** | "+" | ".join("×" if (i,j) in deps else "·" for j in od)+" |")
    return "\n".join(L)
R['P96_M0']=dsm_md2(names7,deps7); R['P96_M1']=dsm_md2([x for b in bl7 for x in b],deps7)
# P9.7 prioritisation & digraph numbers
pm_w={"Impact":.5,"Effort (inverse)":.3,"Strategic fit":.2}; po={"P1":(7,4,9),"P2":(9,3,6),"P3":(5,9,5),"P4":(6,7,8)}
L=["| Project | Impact (0.5) | Ease (0.3) | Fit (0.2) | Score |","|---|---|---|---|---|"]; ps={}
for k,v in po.items(): ps[k]=sum(w*s for w,s in zip(pm_w.values(),v)); L.append(f"| {k} | {v[0]} | {v[1]} | {v[2]} | **{ps[k]:.2f}** |")
R['P97_PM']="\n".join(L); R['P97_BEST']=max(ps,key=ps.get); R['P97_ORDER']=" > ".join(sorted(ps,key=lambda k:-ps[k]))
# P9.9 PERT bias experiment
rng=np.random.default_rng(3); rows=["| Parallel paths $`k`$ | PERT estimate | Simulated mean | Bias | Simulated P(T ≤ PERT mean) |","|---|---|---|---|---|"]; bias=[]
for k in (1,2,3,5,10):
    N=200000; tot=np.zeros((k,N))
    for pth in range(k):
        for stage in range(4): tot[pth]+=rng.triangular(2,4,6,N)
    T=tot.max(axis=0); te_=(2+4*4+6)/6*4; bias.append((k,te_,T.mean(),(T<=te_).mean())); rows.append(f"| {k} | {te_:.2f} | {T.mean():.2f} | {T.mean()-te_:+.2f} | {(T<=te_).mean():.3f} |")
R['P99_TAB']="\n".join(rows)
fig,ax=plt.subplots(figsize=(6,3.6)); ax.plot([b[0] for b in bias],[b[2] for b in bias],"o-",color=RED,label="simulated mean"); ax.axhline(bias[0][1],color=BLUE,ls="--",label="PERT estimate"); ax.set_xlabel("number of parallel paths k"); ax.set_ylabel("project duration"); ax.legend(); ax.set_title("P9.9 merge-event bias grows with parallel paths"); save("fig_p9_9.png")
tpl=open('/home/claude/new/ch9_template.md').read()
for k,v in R.items(): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl)); open('/home/claude/wiki/Ch09-Project-Management.md','w').write(tpl)
print(R['P99_TAB']); print(R['EX93_LP']); print(R['EX93_TOT']); print(R['P93_LP']); print(R['P92_Z19'],R['P92_P19'],R['P92_T95'])
for k in R:
    if len(str(R[k]))<260 and not k.endswith(('TAB','PM','ID','M0','M1','LP','TOT','_P91')) and k not in ('EX91','P91','P95','EX96','EX95_TAB','P94_TAB','P92_TAB','EX92_TAB','EX93_TAB'): print(k,":",R[k])
