import sys; sys.path.insert(0,'/home/claude/wiki/code')
import numpy as np, itertools, math, random, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, networkx as nx
from matplotlib.patches import Rectangle
from dp_tools import *
from scipy.optimize import minimize, milp, LinearConstraint, Bounds
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
OUT='/home/claude/wiki/images/'
def save(n): plt.savefig(OUT+n,bbox_inches="tight",facecolor="white"); plt.close()
R={}
# ---------- shortest route (stagecoach)
def route(arcs, stages, src, dst, fname, title, pos):
    G=nx.DiGraph(); [G.add_edge(u,v,weight=w) for (u,v),w in arcs.items()]
    f={dst:0}; nxt={}; out=[]
    for stg in reversed(stages):
        for u in stg:
            c={v:arcs[(u,v)]+f[v] for (a,v) in arcs if a==u}; f[u]=min(c.values()); nxt[u]=[v for v in c if c[v]==f[u]]
            out.append((u,c,f[u],nxt[u]))
    L=["| Stage | Node | Options (arc + cost-to-go) | $`f^*`$ | Best next |","|---|---|---|---|---|"]
    for k,(u,c,fu,nx_) in enumerate(out):
        L.append(f"| | {u} | "+"; ".join(f"→{v}: {arcs[(u,v)]}+{f[v]}={c[v]}" for v in c)+f" | **{fu}** | {', '.join(nx_)} |")
    path=[src]
    while path[-1]!=dst: path.append(nxt[path[-1]][0])
    fig,ax=plt.subplots(figsize=(8.4,4.2)); H=[(path[i],path[i+1]) for i in range(len(path)-1)]
    nx.draw_networkx_nodes(G,pos,ax=ax,node_color="#dbeafe",edgecolors="k",node_size=800); nx.draw_networkx_labels(G,pos,labels={k:f"{k}\n[{f[k]}]" for k in G.nodes},ax=ax,font_size=8)
    nx.draw_networkx_edges(G,pos,ax=ax,edge_color=[RED if e in H else GREY for e in G.edges],width=[3.2 if e in H else 1 for e in G.edges],arrowsize=14,node_size=800)
    nx.draw_networkx_edge_labels(G,pos,edge_labels=arcs,ax=ax,font_size=8,label_pos=.35,bbox=dict(fc="white",ec="none",pad=.5)); ax.set_title(title); ax.axis("off"); save(fname)
    return "\n".join(L),path,f[src],f
arcs={("A","B"):3,("A","C"):5,("A","D"):4,("B","E"):8,("B","F"):5,("B","G"):7,("C","E"):4,("C","F"):3,("C","G"):5,("D","E"):5,("D","F"):1,("D","G"):6,("E","H"):2,("E","I"):5,("F","H"):7,("F","I"):4,("G","H"):4,("G","I"):4,("H","J"):4,("I","J"):5}
pos={"A":(0,1),"B":(1.2,2),"C":(1.2,1),"D":(1.2,0),"E":(2.6,2),"F":(2.6,1),"G":(2.6,0),"H":(4,1.6),"I":(4,.4),"J":(5.2,1)}
# fix order: stages given reversed above; recompute ordering properly
R['EX81'],p,v,f81=route(arcs,[["A"],["B","C","D"],["E","F","G"],["H","I"]],"A","J","fig08_stage_network.png","Example 8.1: shortest route A→J (labels [cost-to-go]; optimal route red)",pos)
R['EX81_PATH']=" → ".join(p); R['EX81_VAL']=v
# forward values
Gf=nx.DiGraph(); [Gf.add_edge(u,w,weight=c) for (u,w),c in arcs.items()]; dist=nx.single_source_dijkstra_path_length(Gf,"A"); R['EX81_FWD']=", ".join(f"g({k})={dist[k]}" for k in "ABCDEFGHIJ")
# ---------- resource allocation
def alloc(Rt, S, label_names):
    N=len(Rt); st={n:list(range(0,S+1)) for n in range(2,N+2)}; st[1]=[S]
    f,pol,tabs=backward(list(range(1,N+1)),st,lambda n,s:range(s+1),lambda n,s,x:s-x,lambda n,s,x:Rt[n-1][x],lambda s:0,True)
    return f,pol,tabs
Rt=[[0,6,10,13,15,16,16],[0,4,8,12,15,17,18],[0,6,9,11,12,12,12]]; S=6
brute=max((sum(Rt[i][x[i]] for i in range(3)),x) for x in itertools.product(range(S+1),repeat=3) if sum(x)==S); R['EX82_BRUTE']=f"{brute[1]} → {brute[0]}"
ties=sorted([(sum(Rt[i][x[i]] for i in range(3)),x) for x in itertools.product(range(S+1),repeat=3) if sum(x)==S],reverse=True)[:3]
# present tables stage 3 -> 1
f,pol,tabs=alloc(Rt,S,None); R['EX82_T3']=md_stage(3,tabs,f,pol,range(S+1),"s","x","Stage 3 (project 3): $`f_3(s)=r_3(x_3)`$ with $`x_3=s`$")
R['EX82_T2']=md_stage(2,tabs,f,pol,range(S+1),"s","x","Stage 2 (projects 2–3): $`f_2(s)=\\max_{x_2}\\{r_2(x_2)+f_3(s-x_2)\\}`$")
R['EX82_T1']=md_stage(1,tabs,f,pol,range(S+1),"s","x","Stage 1 (all projects), $`s_1=6`$")
path,end=recover([1,2,3],S,pol,lambda n,s,x:s-x); R['EX82_PLAN']=", ".join(f"project {n}: {x}" for n,s,x in path); R['EX82_VAL']=f[1][S]; R['EX82_TIES']=str(ties)
fig,ax=plt.subplots(1,2,figsize=(10,3.8)); 
for n,c in zip((3,2,1),(GREEN,ORANGE,BLUE)): 
    xs=sorted(f[n]); ax[0].plot(xs,[f[n][s] for s in xs],"o-",color=c,label=f"$f_{n}(s)$")
ax[0].set_xlabel("budget s"); ax[0].set_ylabel("best return"); ax[0].legend(); ax[0].set_title("Value functions (concave)")
for i,r in enumerate(Rt): ax[1].plot(range(7),r,"s--",label=f"project {i+1}")
ax[1].legend(); ax[1].set_xlabel("units allocated"); ax[1].set_title("Return tables"); save("fig08_allocation.png")
# ---------- knapsack
items=[(3,4),(4,4),(2,3),(5,8),(3,5)]; W=9; tab=[[0]*(W+1)]
for (w,v) in items: tab.append([max(tab[-1][c],(tab[-1][c-w]+v) if c>=w else -1) for c in range(W+1)])
hdr="| item $`i`$ (weight, value) | "+" | ".join(f"w={c}" for c in range(W+1))+" |"; rows=[hdr,"|---|"+"---|"*(W+1)]
rows.append("| 0 (none) | "+" | ".join(str(x) for x in tab[0])+" |")
for i,(w,v) in enumerate(items,1): rows.append(f"| {i} ({w}, {v}) | "+" | ".join(str(x) for x in tab[i])+" |")
R['EX83']="\n".join(rows)
c=W; chosen=[]
for i in range(len(items),0,-1):
    if tab[i][c]!=tab[i-1][c]: chosen.append(i); c-=items[i-1][0]
R['EX83_ITEMS']=sorted(chosen); R['EX83_VAL']=tab[-1][W]
brute=max((sum(v for (w,v),x in zip(items,xs) if x),xs) for xs in itertools.product([0,1],repeat=5) if sum(w for (w,v),x in zip(items,xs) if x)<=W); R['EX83_BRUTE']=brute
def knap_fig(tab,items,W,fname,title):
    fig,ax=plt.subplots(figsize=(7.5,3.6)); ax.imshow(np.array(tab),cmap="Blues",aspect="auto")
    for i in range(len(tab)):
        for j in range(W+1): ax.text(j,i,tab[i][j],ha="center",va="center",fontsize=8)
    c=W; pth=[]
    for i in range(len(items),0,-1):
        if tab[i][c]!=tab[i-1][c]: pth.append((i,c)); c-=items[i-1][0]
    for i,c0 in pth: ax.add_patch(Rectangle((c0-.5,i-.5),1,1,fill=False,ec=RED,lw=3))
    ax.set_xlabel("capacity w"); ax.set_ylabel("items considered"); ax.set_yticks(range(len(tab))); ax.set_title(title); ax.grid(False); save(fname)
knap_fig(tab,items,W,"fig08_knapsack_table.png","Example 8.3: DP table f(i,w); red = items taken during backtracking")
# ---------- equipment replacement
def replacement(P,m,sv,N,start_age=0):
    st={n:list(range(0,len(m)+1)) for n in range(1,N+1)}; st[N+1]=list(range(0,len(m)+2))
    def dec(n,a): return (["keep"] if a<len(m) else [])+(["replace"] if a>0 else [])
    tr=lambda n,a,x:(a+1) if x=="keep" else 1
    rt=lambda n,a,x: m[a] if x=="keep" else P-sv[a]+m[0]
    f,pol,tabs=backward(list(range(1,N+1)),st,dec,tr,rt,lambda a:-sv.get(a,0),False); return f,pol,tabs,tr
P=100; m=[10,14,20,28,38]; sv={1:60,2:45,3:30,4:15,5:5}
f,pol,tabs,tr=replacement(P,m,sv,5)
L=["| Age $`a`$ at start of year | "+" | ".join(f"Year {n}" for n in (5,4,3,2,1))+" |","|---|"+"---|"*5]
for a in range(0,6):
    cells=[]
    for n in (5,4,3,2,1):
        if a in f[n]: cells.append(f"{fmt(f[n][a])} ({'/'.join(x[0].upper() for x in pol[n][a])})")
        else: cells.append("–")
    L.append(f"| {a} | "+" | ".join(cells)+" |")
R['EX84_TAB']="\n".join(L); 
a=0; seq=[]
for n in range(1,6):
    x=pol[n][a][0]; seq.append((n,a,x)); a=tr(n,a,x)
R['EX84_SEQ']="; ".join(f"year {n}: age {a} → **{x}**" for n,a,x in seq); R['EX84_VAL']=f[1][0]
# brute force via all policies
def total(policy):
    a=0; cost=0
    for x in policy:
        if x=="keep": cost+=m[a]; a+=1
        else: cost+=P-sv[a]+m[0]; a=1
    return cost-sv.get(a,0)
bf=min((total(p),p) for p in itertools.product(["keep","replace"],repeat=5) if all(not(i==0 and x=="replace") for i,x in enumerate(p)) and True)
R['EX84_BF']=f"{bf[0]} {bf[1]}"
fig,ax=plt.subplots(figsize=(6.4,3.8))
for n,c in zip((5,4,3,2,1),(GREY,PURPLE,ORANGE,GREEN,BLUE)): xs=sorted(f[n]); ax.plot(xs,[f[n][a_] for a_ in xs],"o-",color=c,label=f"year {n}")
ax.set_xlabel("age of machine at start of year"); ax.set_ylabel("minimum cost-to-go"); ax.legend(fontsize=8); ax.set_title("Example 8.4: value function of the replacement problem"); save("fig08_replacement.png")
# ---------- lot sizing (Wagner-Whitin)
def wagner(d,K,h):
    T=len(d); f=[0]+[None]*T; arg=[None]*(T+1); opts={}
    for j in range(1,T+1):
        best=None
        for i in range(1,j+1):
            hold=sum(h*(t-i)*d[t-1] for t in range(i,j+1)); c=f[i-1]+K+hold; opts[(i,j)]=(f[i-1],hold,c)
            if best is None or c<best[0]-1e-9: best=(c,i)
        f[j]=best[0]; arg[j]=best[1]
    plan=[]; j=T
    while j>0: i=arg[j]; plan.append((i,j)); j=i-1
    return f,arg,opts,plan[::-1]
d=[40,60,50,70,30]; K=100; h=1; f,arg,opts,plan=wagner(d,K,h)
L=["| $`j`$ | "+" | ".join(f"last order in $i={i}$" for i in range(1,6))+" | $`f(j)`$ | best $`i`$ |","|---|"+"---|"*5+"---|---|"]
for j in range(1,6): L.append(f"| {j} | "+" | ".join((f"{opts[(i,j)][0]:g}+{K}+{opts[(i,j)][1]:g}=**{opts[(i,j)][2]:g}**" if i<=j else "–") for i in range(1,6))+f" | **{f[j]:g}** | {arg[j]} |")
R['EX85_TAB']="\n".join(L); R['EX85_PLAN']="; ".join(f"order in period {i} to cover periods {i}–{j} (quantity {sum(d[i-1:j])})" for i,j in plan); R['EX85_VAL']=f[5]
# verify by milp
T=5; nv=3*T  # x_t, I_t, y_t
c=[0]*T+[h]*T+[K]*T; Aeq=[];beq=[];Aub=[]
for t in range(T):
    r=np.zeros(nv); r[t]=1; r[T+t]=-1
    if t>0: r[T+t-1]=1
    Aeq.append(r); beq.append(d[t]); r2=np.zeros(nv); r2[t]=1; r2[2*T+t]=-sum(d); Aub.append(r2)
rm=milp(c,constraints=[LinearConstraint(np.array(Aeq),beq,beq),LinearConstraint(np.array(Aub),-np.inf,0)],integrality=[1]*nv,bounds=Bounds(0,np.inf)); R['EX85_MILP']=round(rm.fun)
prod=[0]*5; 
for i,j in plan: prod[i-1]=sum(d[i-1:j])
inv=[]; I=0
for t in range(5): I+=prod[t]-d[t]; inv.append(I)
fig,ax=plt.subplots(figsize=(6.4,3.8)); ax.bar(np.arange(1,6)-.2,d,.4,color=GREY,label="demand"); ax.bar(np.arange(1,6)+.2,prod,.4,color=BLUE,label="production (orders)"); ax.plot(range(1,6),inv,"o-",color=RED,label="end inventory"); ax.legend(fontsize=8); ax.set_xlabel("period"); ax.set_title(f"Example 8.5: optimal lot sizes, cost {f[5]:g}"); save("fig08_lotsizing.png")
# ---------- continuous
def grid_dp(S,N,step):
    sg=[round(k*step,6) for k in range(int(round(S/step))+1)]; st={n:sg for n in range(2,N+2)}; st[1]=[S]
    f,pol,tabs=backward(list(range(1,N+1)),st,lambda n,s:[xx for xx in sg if xx<=s+1e-9],lambda n,s,x:round(s-x,6),lambda n,s,x:x*x,lambda s:0.0 if abs(s)<1e-9 else INF,False); return f,pol
fg,pg=grid_dp(10,3,.5); path,end=recover([1,2,3],10,pg,lambda n,s,x:round(s-x,6)); R['EX86_GRID']=f"x = {[x for n,s,x in path]}, cost = {fg[1][10]:g}"; R['EX86_EXACT']=f"{100/3:.4f}"
fg2,pg2=grid_dp(12,3,1); R['EX86_12']=fg2[1][12]
fig,ax=plt.subplots(figsize=(6.4,3.8)); ss=np.linspace(0,12,100)
for k,c in zip((1,2,3),(GREEN,ORANGE,BLUE)): ax.plot(ss,ss**2/k,color=c,label=f"$f(s)=s^2/{k}$  ({k} stage{'s' if k>1 else ''} left)")
ax.set_xlabel("remaining resource s"); ax.set_ylabel("minimum cost"); ax.legend(fontsize=8); ax.set_title("Example 8.6: exact value functions (equal split is optimal)"); save("fig08_continuous.png")
# ---------- reliability
rel=[.7,.8,.6]; cost=[3,4,2]; B=14; best=None; tab=[]
for k in itertools.product(range(1,6),repeat=3):
    cc=sum(a*b for a,b in zip(k,cost))
    if cc<=B: r=np.prod([1-(1-rel[i])**k[i] for i in range(3)]); tab.append((r,k,cc))
tab.sort(reverse=True); R['EX87_TOP']="\n".join(["| Units $`(k_1,k_2,k_3)`$ | Cost | System reliability |","|---|---|---|"]+[f"| {k} | {cc} | {r:.4f} |" for r,k,cc in tab[:5]])
# DP
st={n:list(range(0,B+1)) for n in range(2,5)}; st[1]=[B]
def rr(n,s,x): return 1-(1-rel[n-1])**x
fR,pR,tR=backward([1,2,3],st,lambda n,s:[x for x in range(1,6) if x*cost[n-1]<=s],lambda n,s,x:s-x*cost[n-1],lambda n,s,x:rr(n,s,x),lambda s:1.0,True)
# multiplicative: need product not sum -> do manual DP
def mult_dp():
    f={4:{s:1.0 for s in range(B+1)}}; pol={}
    for n in (3,2,1):
        f[n]={}; pol[n]={}
        for s in range(B+1):
            c={x:rr(n,s,x)*f[n+1][s-x*cost[n-1]] for x in range(1,6) if x*cost[n-1]<=s and (s-x*cost[n-1]) in f[n+1] and (n==3 or True)}
            c={x:v for x,v in c.items() if True}
            if c: f[n][s]=max(c.values()); pol[n][s]=[x for x in c if abs(c[x]-f[n][s])<1e-12]
    return f,pol
fm_,pm_=mult_dp()
# feasibility: later stages need at least one unit each -> enforce via minimal costs
def mult_dp2():
    f={4:{s:1.0 for s in range(B+1)}}; pol={}
    mins={1:cost[0]+cost[1]+cost[2],2:cost[1]+cost[2],3:cost[2]}
    for n in (3,2,1):
        f[n]={}; pol[n]={}
        for s in range(B+1):
            c={}
            for x in range(1,6):
                s2=s-x*cost[n-1]
                if s2<0: continue
                if n<3 and s2<(cost[n]+(cost[2] if n==1 else 0)): continue
                c[x]=rr(n,s,x)*f[n+1][s2]
            if c: f[n][s]=max(c.values()); pol[n][s]=[x for x in c if abs(c[x]-f[n][s])<1e-12]
    return f,pol
fm_,pm_=mult_dp2(); s=B; seq=[]
for n in (1,2,3): x=pm_[n][s][0]; seq.append(x); s-=x*cost[n-1]
R['EX87_DP']=f"k = {tuple(seq)}, reliability = {fm_[1][B]:.4f}"; R['EX87_BRUTE']=f"k = {tab[0][1]}, reliability = {tab[0][0]:.4f}"
# DP tables for stage 3,2 value
R['EX87_F3']="\n".join(["| budget $`s`$ | "+" | ".join(str(s) for s in range(2,15))+" |","|---|"+"---|"*13,"| $`f_3(s)`$ | "+" | ".join(f"{fm_[3][s]:.4f}" if s in fm_[3] else "–" for s in range(2,15))+" |"])
fig,ax=plt.subplots(figsize=(6.4,3.6)); labs=[str(t[1]) for t in tab[:6]]; ax.bar(labs,[t[0] for t in tab[:6]],color=[GREEN]+[BLUE]*5); ax.set_ylim(.8,1); ax.set_ylabel("system reliability"); ax.set_xlabel("units (k1,k2,k3)"); ax.set_title("Example 8.7: best redundancy allocations (budget 14)"); save("fig08_reliability.png")
# ---------- practice
arcsP={("S","A"):4,("S","B"):6,("S","C"):5,("A","D"):7,("A","E"):5,("A","F"):9,("B","D"):4,("B","E"):8,("B","F"):3,("C","D"):8,("C","E"):3,("C","F"):6,("D","T"):6,("E","T"):5,("F","T"):4}
posP={"S":(0,1),"A":(1.4,2),"B":(1.4,1),"C":(1.4,0),"D":(2.8,2),"E":(2.8,1),"F":(2.8,0),"T":(4.2,1)}
# need stages order backward: nodes D,E,F then A,B,C then S
R['P81'],p,v,_=route(arcsP,[["S"],["A","B","C"],["D","E","F"]],"S","T","fig_p8_1.png","P8.1 shortest route S→T (labels [cost-to-go])",posP)
R['P81_PATH']=" → ".join(p); R['P81_VAL']=v
# P8.2
Rt2=[[0,7,11,14,16,17,17,17],[0,5,10,14,17,19,20,20],[0,6,9,11,12,12,12,12],[0,5,8,11,13,15,16,17]]; S2=7
f2,pol2,tabs2=alloc(Rt2,S2,None)
for nn in (4,3,2,1): R[f'P82_T{nn}']=md_stage(nn,tabs2,f2,pol2,range(S2+1),"s","x",f"Stage {nn} (project {nn})")
path,end=recover([1,2,3,4],S2,pol2,lambda n,s,x:s-x); R['P82_PLAN']=", ".join(f"project {n}: {x}" for n,s,x in path); R['P82_VAL']=f2[1][S2]
br=max((sum(Rt2[i][x[i]] for i in range(4)),x) for x in itertools.product(range(S2+1),repeat=4) if sum(x)==S2); R['P82_BRUTE']=str(br)
# P8.3 knapsack
it3=[(2,12),(1,10),(3,20),(2,15)]; W3=5; t3=[[0]*(W3+1)]
for (w,v) in it3: t3.append([max(t3[-1][c],(t3[-1][c-w]+v) if c>=w else -1) for c in range(W3+1)])
R['P83']="\n".join(["| item (weight, value) | "+" | ".join(f"w={c}" for c in range(W3+1))+" |","|---|"+"---|"*(W3+1),"| 0 (none) | "+" | ".join(map(str,t3[0]))+" |"]+[f"| {i} {it3[i-1]} | "+" | ".join(map(str,t3[i]))+" |" for i in range(1,5)])
c=W3; ch=[]
for i in range(4,0,-1):
    if t3[i][c]!=t3[i-1][c]: ch.append(i); c-=it3[i-1][0]
R['P83_ITEMS']=sorted(ch); R['P83_VAL']=t3[-1][W3]; knap_fig(t3,it3,W3,"fig_p8_3.png","P8.3 DP table")
# P8.4
P4=80; m4=[8,12,18,26]; sv4={1:50,2:35,3:22,4:10}
f4,pol4,tabs4,tr4=replacement(P4,m4,sv4,4)
L=["| Age $`a`$ | "+" | ".join(f"Year {n}" for n in (4,3,2,1))+" |","|---|"+"---|"*4]
for a in range(0,5): L.append(f"| {a} | "+" | ".join((f"{fmt(f4[n][a])} ({'/'.join(x[0].upper() for x in pol4[n][a])})" if a in f4[n] else "–") for n in (4,3,2,1))+" |")
R['P84_TAB']="\n".join(L); a=0; seq=[]
for n in range(1,5): x=pol4[n][a][0]; seq.append((n,a,x)); a=tr4(n,a,x)
R['P84_SEQ']="; ".join(f"year {n}: age {a} → **{x}**" for n,a,x in seq); R['P84_VAL']=f4[1][0]
def total4(policy):
    a=0; cost=0
    for x in policy:
        if x=="keep": cost+=m4[a]; a+=1
        else: cost+=P4-sv4[a]+m4[0]; a=1
    return cost-sv4.get(a,0)
R['P84_BF']=min((total4(p),p) for p in itertools.product(["keep","replace"],repeat=4) if p[0]=="keep")
fig,ax=plt.subplots(figsize=(6,3.6))
for n,c in zip((4,3,2,1),(PURPLE,ORANGE,GREEN,BLUE)): xs=sorted(f4[n]); ax.plot(xs,[f4[n][a_] for a_ in xs],"o-",color=c,label=f"year {n}")
ax.legend(fontsize=8); ax.set_xlabel("age at start of year"); ax.set_ylabel("cost-to-go"); ax.set_title("P8.4 value function"); save("fig_p8_4.png")
# P8.5
d5=[30,20,40,10,50,30]; K5=80; h5=2; f5,arg5,opts5,plan5=wagner(d5,K5,h5)
L=["| $`j`$ | "+" | ".join(f"$i={i}$" for i in range(1,7))+" | $`f(j)`$ | best $`i`$ |","|---|"+"---|"*6+"---|---|"]
for j in range(1,7): L.append(f"| {j} | "+" | ".join((f"{opts5[(i,j)][0]:g}+{K5}+{opts5[(i,j)][1]:g}=**{opts5[(i,j)][2]:g}**" if i<=j else "–") for i in range(1,7))+f" | **{f5[j]:g}** | {arg5[j]} |")
R['P85_TAB']="\n".join(L); R['P85_PLAN']="; ".join(f"order in period {i} for periods {i}–{j} (quantity {sum(d5[i-1:j])})" for i,j in plan5); R['P85_VAL']=f5[6]
prod=[0]*6
for i,j in plan5: prod[i-1]=sum(d5[i-1:j])
inv=[];I=0
for t in range(6): I+=prod[t]-d5[t]; inv.append(I)
fig,ax=plt.subplots(figsize=(6.4,3.6)); ax.bar(np.arange(1,7)-.2,d5,.4,color=GREY,label="demand"); ax.bar(np.arange(1,7)+.2,prod,.4,color=BLUE,label="orders"); ax.plot(range(1,7),inv,"o-",color=RED,label="end inventory"); ax.legend(fontsize=8); ax.set_title(f"P8.5 optimal plan, cost {f5[6]:g}"); save("fig_p8_5.png")
# P8.6 continuous weighted
w6=[1,2,4]; S6=10; inv_=[1/x for x in w6]; x6=[S6*i/sum(inv_) for i in inv_]; R['P86_X']=", ".join(f"{x:.4f}" for x in x6); R['P86_F']=f"{S6**2/sum(inv_):.4f}"
rr_=minimize(lambda x:sum(wi*xi**2 for wi,xi in zip(w6,x)),[3,3,4],constraints=[{"type":"eq","fun":lambda x:sum(x)-S6}],bounds=[(0,None)]*3); R['P86_SCIPY']=f"{rr_.x.round(4).tolist()} → {rr_.fun:.4f}"
fig,ax=plt.subplots(figsize=(5.6,3.4)); ax.bar(["x₁ (w=1)","x₂ (w=2)","x₃ (w=4)"],x6,color=[BLUE,ORANGE,GREEN]); [ax.text(i,x+.1,f"{x:.2f}",ha="center") for i,x in enumerate(x6)]; ax.set_title("P8.6 optimal split ∝ 1/w"); save("fig_p8_6.png")
fig,ax=plt.subplots(1,2,figsize=(10,3.6)); n_=[10,14,18,20]; ax[0].semilogy(n_,[.0006,.0131,.2630,1.3924],"s-",color=RED,label="brute force 2ⁿ"); ax[0].semilogy(n_,[.000063,.000045,.000099,.000104],"o-",color=GREEN,label="DP"); ax[0].legend(); ax[0].set_xlabel("n items"); ax[0].set_ylabel("seconds"); ax[0].set_title("Exponential vs pseudo-polynomial")
ax[1].loglog([1000,10000,100000,1000000],[.0004,.0023,.0987,.7777],"o-",color=BLUE); ax[1].set_xlabel("capacity W (n=200)"); ax[1].set_title("DP time vs capacity"); save("fig_p8_8.png")
tpl=open('/home/claude/new/ch8_template.md').read()
for k,v in R.items(): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl)); open('/home/claude/wiki/Ch08-Dynamic-Programming.md','w').write(tpl)
for k in ['EX81_PATH','EX81_VAL','EX81_FWD','EX82_BRUTE','EX82_PLAN','EX82_VAL','EX82_TIES','EX83_ITEMS','EX83_VAL','EX83_BRUTE','EX84_SEQ','EX84_VAL','EX84_BF','EX85_PLAN','EX85_VAL','EX85_MILP','EX86_GRID','EX86_EXACT','EX86_12','EX87_DP','EX87_BRUTE','P81_PATH','P81_VAL','P82_PLAN','P82_VAL','P82_BRUTE','P83_ITEMS','P83_VAL','P84_SEQ','P84_VAL','P84_BF','P85_PLAN','P85_VAL','P86_X','P86_F','P86_SCIPY']: print(k,":",R[k])
