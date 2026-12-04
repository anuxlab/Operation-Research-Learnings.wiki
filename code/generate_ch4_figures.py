"""Figures for Chapter 4 (simplex, duality, sensitivity).  Needs generate_figures.py in the same folder."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from scipy.optimize import linprog
from generate_figures import *

def arr(ax,a,b,c=RED):ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=14,color=c,lw=2))
def simplex_path():
    fig,ax=plt.subplots(1,2,figsize=(11,4.6));a=ax[0];V=feasible_polygon([(2,1,100),(1,1,80),(1,0,40)]);a.add_patch(Polygon(V,color=BLUE,alpha=.13))
    P=[(0,0),(40,0),(40,20),(20,60)];lab=["it 0","it 1: T in, s3 out","it 2: C in, s1 out","it 3: s3 in, s2 out"]
    for p,q in zip(P[:-1],P[1:]):arr(a,p,q)
    for p,l in zip(P,lab):a.scatter(*p,color=GREY,zorder=3);a.annotate(f"{l}\n({p[0]},{p[1]}) Z={50*p[0]+40*p[1]}",p,(p[0]+2,p[1]+4),fontsize=8)
    a.set_xlim(-3,62);a.set_ylim(-3,92);a.set_xlabel("T");a.set_ylabel("C");a.set_title("Simplex path (Dantzig rule)")
    b=ax[1];Z=[0,2000,2800,3400];b.bar(range(4),Z,color=[GREY,BLUE,BLUE,GREEN])
    for i,z in enumerate(Z):b.text(i,z+60,str(z),ha="center")
    b.set_xticks(range(4));b.set_xticklabels(["0","1","2","3"]);b.set_xlabel("iteration");b.set_ylabel("Z");b.set_title("Objective never decreases");save("fig04_simplex_path.png")
def dual_path():
    fig,ax=plt.subplots(figsize=(6.5,5.2));x=np.linspace(0,16,200);ax.fill([0,3,15,16,16,0],[10,4,0,0,12,12],color=BLUE,alpha=.13,label="primal feasible region")
    ax.plot(x,10-2*x,color=BLUE);ax.plot(x,(15-x)/3,color=GREEN)
    P=[(0,0),(0,5),(3,4)];arr(ax,P[0],P[1]);arr(ax,P[1],P[2]);lab=["(0,0)  z=0  infeasible","(0,5)  z=10  infeasible","(3,4)  z=17  optimal"]
    for p,l in zip(P,lab):ax.scatter(*p,color=GREY if p!=(3,4) else RED,zorder=3,s=60);ax.annotate(l,p,(p[0]+.4,p[1]-.8 if p!=(3,4) else p[1]+.6),fontsize=8)
    ax.set_xlim(-.5,12);ax.set_ylim(-.5,11);ax.set_xlabel("x₁");ax.set_ylabel("x₂");ax.legend(fontsize=8);ax.set_title("Dual simplex: walks through infeasible points, z rises 0→10→17");save("fig04_dual_simplex_path.png")
def beale():
    import math
    B=["{x1,x2,x3}","{x4,x2,x3}","{x4,x5,x3}","{x6,x5,x3}","{x6,x7,x3}","{x1,x7,x3}"];ent=["x4","x5","x6","x7","x1","x2"];lv=["x1","x2","x4","x5","x6","x7"]
    fig,ax=plt.subplots(figsize=(6.5,6));ax.axis("off");ax.set_xlim(-1.8,1.8);ax.set_ylim(-1.8,1.8);pos=[(1.15*math.sin(2*math.pi*i/6),1.15*math.cos(2*math.pi*i/6)) for i in range(6)]
    for i,p in enumerate(pos):
        ax.text(*p,B[i],ha="center",va="center",fontsize=9,bbox=dict(boxstyle="round",fc="#fee2e2",ec=RED))
    for i in range(6):
        a,b=np.array(pos[i]),np.array(pos[(i+1)%6]);d=(b-a);u=d/np.linalg.norm(d);ax.add_patch(FancyArrowPatch(a+.28*u,b-.28*u,arrowstyle="-|>",mutation_scale=12,color=GREY))
        m=(a+b)/2*1.16;ax.text(*m,f"{ent[i]} in\n{lv[i]} out",ha="center",va="center",fontsize=7.5)
    ax.text(0,0,"z = 0 forever\n(Dantzig rule cycles\nwith period 6)",ha="center",va="center",fontsize=10,color=RED);ax.set_title("Beale's example: cycling at a degenerate vertex");save("fig04_beale_cycle.png")
def weak():
    rng=np.random.default_rng(1);pz=[];dz=[]
    while len(pz)<60:
        T,C=rng.uniform(0,60),rng.uniform(0,100)
        if 2*T+C<=100 and T+C<=80 and T<=40:pz.append(50*T+40*C)
    while len(dz)<60:
        y=rng.uniform(0,60,3)
        if 2*y[0]+y[1]+y[2]>=50 and y[0]+y[1]>=40:dz.append(100*y[0]+80*y[1]+40*y[2])
    fig,ax=plt.subplots(figsize=(9,2.8));ax.scatter(pz,np.zeros(60)+.1,color=BLUE,alpha=.6,label="primal feasible Z (all ≤ 3400)");ax.scatter(dz,np.zeros(60)-.1,color=ORANGE,alpha=.6,label="dual feasible objective (all ≥ 3400)")
    ax.axvline(3400,color=RED,lw=2);ax.text(3420,.3,"Z* = W* = 3400",color=RED);ax.set_yticks([]);ax.set_ylim(-.5,.6);ax.set_xlabel("objective value");ax.legend(fontsize=8,loc="lower left");ax.set_title("Weak duality: the optimum squeezes between random feasible solutions");ax.grid(False);save("fig04_weak_duality.png")
def zb2():
    b=np.linspace(0,130,300);Z=[-linprog([-50,-40],A_ub=[[2,1],[1,1],[1,0]],b_ub=[100,bb,40],method="highs").fun*-1 for bb in b]
    fig,ax=plt.subplots(figsize=(7.5,4));ax.plot(b,Z,color=BLUE,lw=2);ax.axvspan(60,100,color=GREEN,alpha=.15);ax.scatter([80],[3400],color=RED,zorder=3)
    ax.text(42,2250,"slope 40",fontsize=9);ax.text(68,3000,"slope 30\n(shadow price)",fontsize=9);ax.text(108,3850,"slope 0",fontsize=9)
    ax.set_xlabel("finishing hours b₂");ax.set_ylabel("optimal profit Z*(b₂)");ax.set_title("The shadow price is the slope — valid only inside the ranging interval [60,100]");save("fig04_zstar_vs_b2.png")
def p41():
    fig,ax=plt.subplots(figsize=(6.5,5));V=feasible_polygon([(6,4,24),(1,2,6),(-1,1,1),(0,1,2)]);ax.add_patch(Polygon(V,color=BLUE,alpha=.13));x=np.linspace(0,6,100)
    ax.plot(x,(24-6*x)/4,color=BLUE,label="6x₁+4x₂≤24");ax.plot(x,(6-x)/2,color=GREEN,label="x₁+2x₂≤6");ax.plot(x,1+x,color=PURPLE,label="−x₁+x₂≤1");ax.axhline(2,color=GREY,label="x₂≤2")
    for p,q in zip([(0,0),(4,0)],[(4,0),(3,1.5)]):arr(ax,p,q)
    for p,z in [((0,0),0),((4,0),20),((3,1.5),21)]:ax.scatter(*p,color=GREY,zorder=3);ax.annotate(f"({p[0]},{p[1]}) Z={z}",p,(p[0]+.1,p[1]+.25),fontsize=8)
    ax.scatter([3],[1.5],color=RED,s=110,zorder=4);ax.set_xlim(-.3,6);ax.set_ylim(-.3,4);ax.legend(fontsize=7.5);ax.set_xlabel("x₁");ax.set_ylabel("x₂");ax.set_title("P4.1  simplex path (0,0)→(4,0)→(3,1.5)");save("fig04_p4_1.png")
def p42():
    fig,ax=plt.subplots(figsize=(6.5,4.6));x=np.linspace(0,12,100);ax.plot(x,10-x,color=BLUE,lw=3,alpha=.4,label="x₁+x₂=10 (equality)");ax.plot(x,(20-x)/3,color=GREEN,label="x₁+3x₂≥20");ax.plot(x,(4-.5*x)/.25,color=PURPLE,label="0.5x₁+0.25x₂≤4")
    ax.plot([0,5],[10,5],color=RED,lw=4);ax.scatter([5],[5],color=RED,s=100,zorder=4);ax.annotate("optimum (5,5)  z=25",(5,5),(6,7),arrowprops=dict(arrowstyle="->"),fontsize=8);ax.annotate("feasible segment",(2,8),(0.3,4),arrowprops=dict(arrowstyle="->"),fontsize=8,color=RED)
    ax.set_xlim(-.3,12);ax.set_ylim(-.3,12);ax.legend(fontsize=7.5);ax.set_xlabel("x₁");ax.set_ylabel("x₂");ax.set_title("P4.2  an equality constraint leaves only a segment");save("fig04_p4_2.png")
def p44():
    fig,ax=plt.subplots(figsize=(6.2,5));V=feasible_polygon([(1,2,2),(2,-1,3),(1,3,4)]);ax.add_patch(Polygon(V,color=ORANGE,alpha=.18));y=np.linspace(0,2.2,100)
    ax.plot(y,(2-y)/2,color=BLUE,label="y₁+2y₂≤2");ax.plot(y,2*y-3,color=GREEN,label="2y₁−y₂≤3");ax.plot(y,(4-y)/3,color=GREY,ls="--",label="y₁+3y₂≤4 (slack)")
    for z in (7.5,9.6):ax.plot(y,(z-5*y)/8,color=RED,ls=":" if z<9 else "-",lw=1.2)
    for v in V:ax.scatter(*v,color=GREY,zorder=3);ax.annotate(f"({v[0]:.1f},{v[1]:.1f}) W={5*v[0]+8*v[1]:.1f}",v,(v[0]+.05,v[1]+.07),fontsize=8)
    ax.scatter([1.6],[.2],color=RED,s=110,zorder=4);ax.set_xlim(-.1,2.2);ax.set_ylim(-.1,1.3);ax.legend(fontsize=7.5);ax.set_xlabel("y₁");ax.set_ylabel("y₂");ax.set_title("P4.4  graphical solution of the dual");save("fig04_p4_4.png")
def p45():
    fig,ax=plt.subplots(figsize=(6.2,4.8));x=np.linspace(0,3,100);ax.fill([0,.5,2,3,3,0],[4,2,0,0,3,3],color=BLUE,alpha=.13)
    ax.plot(x,2-x,color=BLUE,label="x₁+x₂≥2");ax.plot(x,4-4*x,color=GREEN,label="4x₁+x₂≥4")
    P=[(0,0),(1,0),(2,0)];arr(ax,P[0],P[1]);arr(ax,P[1],P[2]);
    for p,l in zip(P,["z=0 infeasible","z=5 infeasible","z=10 optimal"]):ax.scatter(*p,color=GREY if l[-1]!="l" else RED,zorder=3,s=60);ax.annotate(f"({p[0]},{p[1]}) {l}",p,(p[0]+.05,p[1]+.25),fontsize=8)
    ax.set_xlim(-.2,3);ax.set_ylim(-.3,3);ax.legend(fontsize=8);ax.set_xlabel("x₁");ax.set_ylabel("x₂");ax.set_title("P4.5  dual simplex path");save("fig04_p4_5.png")
def p46():
    items=[("b₁ machine",80,52.5,102),("b₂ labour",60,44.29,104),("b₃ material",90,35,126.67),("c₁",22,16.5,30.8),("c₂",18,11.71,31.2),("c₃",28,11.5,35.33)]
    fig,ax=plt.subplots(figsize=(8,3.8))
    for i,(n,c,lo,hi) in enumerate(items[::-1]):ax.plot([lo,hi],[i,i],color=BLUE,lw=6,solid_capstyle="butt");ax.scatter([c],[i],color=RED,zorder=3);ax.text(hi+2,i,f"[{lo:g}, {hi:g}]",va="center",fontsize=8)
    ax.set_yticks(range(6));ax.set_yticklabels([n for n,*_ in items[::-1]]);ax.set_xlim(0,150);ax.set_xlabel("value (red = current)");ax.set_title("P4.6  allowable ranges: basis stays optimal inside each bar");save("fig04_p4_6.png")
if __name__=="__main__":
    for f in [simplex_path,dual_path,beale,weak,zb2,p41,p42,p44,p45,p46]:f();print("ok",f.__name__)
