import sys; sys.path.insert(0,'/home/claude/wiki/code')
from network_tools import *
import networkx as nx
def f(x): return "∞" if x==INF else (str(int(x)) if abs(x-round(x))<1e-9 else f"{x:g}")
def tbl_dij(log,nodes,src):
    h="| Step | Settled | "+" | ".join(nodes)+" | Updated |"; L=[h,"|---|---|"+"---|"*len(nodes)+"---|"]
    for k,s in enumerate(log,1):
        L.append(f"| {k} | **{s['settled']}** | "+" | ".join(("**"+f(s['dist'][n])+"**" if n in s['done'] else f(s['dist'][n])) for n in nodes)+" | "+(", ".join(s['updated']) or "–")+" |")
    return "\n".join(L)+"\n\n*Bold = permanently settled (final distance).*"
def tbl_bf(log,nodes):
    L=["| Pass | "+" | ".join(nodes)+" |","|---|"+"---|"*len(nodes)]
    for k,d in enumerate(log): L.append(f"| {k} | "+" | ".join(f(d[n]) for n in nodes)+" |")
    return "\n".join(L)
def tbl_kru(log):
    L=["| # | Edge | Weight | Decision |","|---|---|---|---|"]
    for k,u,v,w,dec in log: L.append(f"| {k} | {u}–{v} | {w} | {'✔ accept' if dec=='accept' else '✘ reject (cycle)'} |")
    return "\n".join(L)
def tbl_prim(log):
    L=["| Step | Tree nodes | Cheapest crossing edges (weight, from, to) | Chosen |","|---|---|---|---|"]
    for k,(T,cand,ch) in enumerate(log,1): L.append(f"| {k} | {{{', '.join(T)}}} | "+"; ".join(f"({w},{u},{v})" for w,u,v in cand)+f" | **{ch[0]}–{ch[1]}** ({ch[2]}) |")
    return "\n".join(L)
def lst_ek(log): return "\n".join(f"{k}. Augmenting path **{' → '.join(p)}**, bottleneck **{b}** → total flow **{fl}**." for k,(p,b,fl) in enumerate(log,1))
def lst_ssp(log):
    out=[]
    for k,(p,b,d,tot,rev) in enumerate(log,1): out.append(f"{k}. Cheapest residual path **{' → '.join(p)}**, unit cost **{d}**"+(f" (uses the *reverse* of arc {rev[0][1]}→{rev[0][0]}, i.e. cancels flow)" if rev else "")+f", push **{b}** units → cumulative cost **{tot}**.")
    return "\n".join(out)
R={}
a=[("S","A",4),("S","B",2),("A","B",1),("A","C",5),("B","C",8),("B","D",10),("C","D",2),("C","T",6),("D","T",3)]
d,p,l,nodes=dijkstra_log(a,"S"); R['EX61']=tbl_dij(l,nodes,"S"); R['EX61_PATH']=" → ".join(path_to(p,"T"))
bf=[("s","t",6),("s","y",7),("t","x",5),("t","y",8),("t","z",-4),("x","t",-2),("y","x",-3),("y","z",9),("z","x",7),("z","s",2)]
d,p,l,neg,nodes=bellman_ford_log(bf,"s"); R['EX62']=tbl_bf(l,nodes); R['EX62_PATHS']=", ".join(f"{n}: {' → '.join(path_to(p,n))}" for n in nodes if n!="s")
E=[("A","B",7),("A","D",5),("B","C",8),("B","D",9),("B","E",7),("C","E",5),("D","E",15),("D","F",6),("E","F",8),("E","G",9),("F","G",11)]
t,lg=kruskal_log(E,list("ABCDEFG")); R['EX63']=tbl_kru(lg)
t2,lg2=prim_log(E,list("ABCDEFG"),"A"); R['EX64']=tbl_prim(lg2)
cap={("s","a"):16,("s","c"):13,("a","b"):12,("c","a"):4,("b","c"):9,("c","d"):14,("d","b"):7,("b","t"):20,("d","t"):4}
fv,lg,S,cut,fl=edmonds_karp_log(cap,"s","t"); R['EX65']=lst_ek(lg)
arcs=[("A","B",2,15),("A","C",4,10),("B","C",1,10),("B","D",3,10),("C","D",2,15)]
fw,tot,lg=ssp_mincost_log(arcs,{"A":20,"C":-10,"D":-10}); R['EX66']=lst_ssp(lg)
# practice
a1=[("O","A",3),("O","B",6),("A","B",2),("A","C",7),("B","C",3),("B","D",8),("C","D",2),("C","E",6),("D","E",3)]
d,p,l,nodes=dijkstra_log(a1,"O"); R['P61']=tbl_dij(l,nodes,"O")
b1=[("1","2",4),("1","3",5),("2","3",-3),("3","4",4),("2","4",6)]; d,p,l,neg,nodes=bellman_ford_log(b1,"1"); R['P62A']=tbl_bf(l,nodes)
b2=b1+[("4","2",-2)]; d,p,l,neg,nodes=bellman_ford_log(b2,"1"); R['P62B']=tbl_bf(l,nodes)
E3=[("A","B",4),("A","C",3),("B","C",5),("B","D",6),("C","D",7),("C","E",8),("D","E",2),("D","F",9),("E","F",5)]
t,lg=kruskal_log(E3,list("ABCDEF")); R['P63K']=tbl_kru(lg); t2,lg2=prim_log(E3,list("ABCDEF"),"A"); R['P63P']=tbl_prim(lg2)
cap4={("S","1"):10,("S","2"):8,("1","2"):2,("1","3"):5,("2","4"):10,("3","T"):7,("4","3"):6,("4","T"):10}
fv,lg,S,cut,fl=edmonds_karp_log(cap4,"S","T"); R['P64']=lst_ek(lg)
arcs5=[("W1","H1",4,20),("W1","H2",6,15),("W2","H1",5,25),("W2","H2",3,20),("H1","C1",2,25),("H1","C2",5,15),("H2","C1",4,10),("H2","C2",1,25)]
fw,tot,lg=ssp_mincost_log(arcs5,{"W1":30,"W2":20,"C1":-25,"C2":-25}); R['P65']=lst_ssp(lg)
# P6.6 dual check
dist={"S":0,"A":4,"B":2,"C":9,"D":11,"T":14}
rows=["| arc $`(u,v)`$ | $`w_{uv}`$ | $`y_u`$ | $`y_v`$ | $`y_v-y_u`$ | tight? |","|---|---|---|---|---|---|"]
for u,v,w in a: rows.append(f"| {u}→{v} | {w} | {dist[u]} | {dist[v]} | {dist[v]-dist[u]} | {'✔ tight' if dist[v]-dist[u]==w else 'slack '+str(w-(dist[v]-dist[u]))} |")
R['P66']="\n".join(rows)
tpl=open('/home/claude/new/ch6_template.md').read()
for k,v in R.items(): tpl=tpl.replace("{{"+k+"}}",str(v))
import re; print("unfilled:",re.findall(r"\{\{(\w+)\}\}",tpl))
open('/home/claude/wiki/Ch06-Network-Optimisation.md','w').write(tpl)
