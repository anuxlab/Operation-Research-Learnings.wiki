"""Chapter 9 verification: CPM, PERT, crashing LP, Johnson's rule, sequencing, DSM partition."""
import itertools, numpy as np, networkx as nx
from scipy.stats import norm
from project_tools import cpm, crash_lp, johnson, flowshop_schedule, dsm_partition
acts = {"A":(3,[]),"B":(3,[]),"C":(2,["A"]),"D":(5,["A"]),"E":(4,["B"]),"F":(3,["C","D"]),"G":(6,["D","E"]),"H":(2,["F","G"]),"I":(4,["E"]),"J":(3,["H","I"])}
r = cpm(acts); G = r["G"]; [G.nodes[a].__setitem__("d", acts[a][0]) for a in acts]
print("CPM duration", r["T"], "critical", r["crit"], "float C/F/I/B/E:", [r["TF"][a] for a in "CFIBE"])
lp = nx.dag_longest_path_length(nx.DiGraph([(u, v, {"w": acts[u][0]}) for u, v in G.edges]), weight="w")+acts["J"][0]; print("longest path (networkx):", lp)
te = {"A":3,"D":5,"G":6,"H":2,"J":3}; var = {"A":1/9,"D":4/9,"G":4/9,"H":1/9,"J":1/9}; mu = sum(te.values()); sd = sum(var.values())**.5; print("PERT mean %.1f sd %.4f P(T<=21)=%.4f" % (mu, sd, norm.cdf((21-mu)/sd)))
cr = {"A":(4,2,400,600,[]),"B":(6,4,500,800,["A"]),"C":(5,4,300,400,["A"]),"D":(3,2,200,350,["B"]),"E":(4,2,600,900,["C"]),"F":(2,1,150,250,["D","E"])}
print("crash cost by target:", {T: crash_lp(cr, T)[0] for T in range(15, 8, -1)})
jobs = {"J1":(5,2),"J2":(1,6),"J3":(9,7),"J4":(3,8),"J5":(10,4)}; seq = johnson(jobs); print("Johnson", seq, flowshop_schedule(jobs, seq)[1], "best of 120:", min(flowshop_schedule(jobs, list(p))[1] for p in itertools.permutations(jobs)))
names = list("ABCDEFGH"); deps = {("B","A"),("C","B"),("D","C"),("B","D"),("E","C"),("F","E"),("G","F"),("F","G"),("H","G"),("H","D")}; print("DSM blocks", dsm_partition(names, deps))
