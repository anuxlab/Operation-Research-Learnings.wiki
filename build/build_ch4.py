import sys; sys.path.insert(0,'/home/claude/wiki/code')
from simplex_tableau import *
R=sp.Rational
def J(l): return "\n\n".join(l)
# furniture
t=Tableau([[2,1,1,0,0],[1,1,0,1,0],[1,0,0,0,1]],[100,80,40],[50,40,0,0,0],["T","C","s1","s2","s3"],[2,3,4],"max"); FURN=J(run(t))
# big M
t=Tableau([[3,1,0,0,1,0],[4,3,-1,0,0,1],[1,2,0,1,0,0]],[3,6,4],[4,1,0,0,M,M],["x1","x2","s2","s3","R1","R2"],[4,5,3],"min"); BIGM=J(run(t))
# two phase on Ex3.2
nm=["x1","x2","s1","s2","R1","R2"]; A=[[2,1,-1,0,1,0],[1,3,0,-1,0,1]]
t=Tableau(A,[10,15],[0,0,0,0,1,1],nm,[4,5],"min"); PH1=J(run(t)); bas=list(t.basis)
t2=Tableau([r[:4] for r in A],[10,15],[3,2,0,0],nm[:4],bas,"min"); PH2=J(run(t2))
# dual simplex Ex3.2
t=Tableau([[-2,-1,1,0],[-1,-3,0,1]],[-10,-15],[3,2,0,0],["x1","x2","s1","s2"],[2,3],"min"); DUAL=J(run_dual(t))
# P4.1
t=Tableau([[6,4,1,0,0,0],[1,2,0,1,0,0],[-1,1,0,0,1,0],[0,1,0,0,0,1]],[24,6,1,2],[5,4,0,0,0,0],["x1","x2","s1","s2","s3","s4"],[2,3,4,5],"max"); P41=J(run(t))
# P4.2
nm=["x1","x2","s1","s2","R1","R2"]; A=[[R(1,2),R(1,4),1,0,0,0],[1,3,0,-1,1,0],[1,1,0,0,0,1]]; b=[4,20,10]
t=Tableau(A,b,[0,0,0,0,1,1],nm,[2,4,5],"min"); P42A=J(run(t)); bas=list(t.basis)
t2=Tableau([r[:4] for r in A],b,[2,3,0,0],nm[:4],bas,"min"); P42B=J(run(t2))
# P4.5
t=Tableau([[-1,-1,1,0],[-4,-1,0,1]],[-2,-4],[5,6,0,0],["x1","x2","s1","s2"],[2,3],"min"); P45=J(run_dual(t))
A=[[2,1,1,0,0,0],[1,1,0,1,0,0],[1,0,0,0,1,0],[4,1,0,0,0,1]]
t=Tableau(A,[100,80,40,140],[50,40,0,0,0,0],["T","C","s1","s2","s3","s4"],[2,3,4,5],"max"); DEG=J(run(t))
tpl=open('/home/claude/new/ch4_template.md').read()
for k,v in dict(FURN=FURN,BIGM=BIGM,PH1=PH1,PH2=PH2,DUAL=DUAL,P41=P41,P42A=P42A,P42B=P42B,P45=P45,DEG=DEG).items(): tpl=tpl.replace("{{"+k+"}}",v)
open('/home/claude/wiki/Ch04-Simplex-Duality-Sensitivity.md','w').write(tpl)
print("built",len(tpl))
