"""Figures for the practice-problem solutions (Chapters 1-3).  Run after generate_figures.py (imports its helpers)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.optimize import linprog
from generate_figures import *   # palette, save(), feasible_polygon()

def p12():
    pts=[(a,b) for a in range(9) for b in range(9) if a+2*b<=8 and 3*a+2*b<=12]
    fig,ax=plt.subplots(figsize=(6,5)); A=np.linspace(0,9,200)
    ax.fill([0,4,2,0],[0,0,3,4],color=BLUE,alpha=.12); ax.plot(A,(8-A)/2,color=BLUE,label="A+2B≤8"); ax.plot(A,(12-3*A)/2,color=GREEN,label="3A+2B≤12")
    ax.scatter(*zip(*pts),color=GREY,zorder=3,label="16 feasible integer plans"); ax.scatter([2],[3],color=RED,s=110,zorder=4,label="optimum (2,3): Z=18")
    for z in (8,13,18): ax.plot(A,(z-3*A)/4,color=ORANGE,ls=":" if z<18 else "-",lw=1.2)
    ax.set_xlim(-.3,6);ax.set_ylim(-.3,5);ax.set_xlabel("A");ax.set_ylabel("B");ax.legend(fontsize=8);ax.set_title("P1.2  max 3A+4B (integers)");save("fig_p1_2.png")
def p13():
    x=np.array([0,3,4,10]);w=np.array([20,10,30,40]);p=np.linspace(-1,11,500);f=[(w*abs(x-q)).sum() for q in p]
    fig,ax=plt.subplots(1,2,figsize=(10,3.8));ax[0].plot(p,f,color=BLUE,lw=2);ax[0].scatter(x,[(w*abs(x-q)).sum() for q in x],color=GREY,zorder=3)
    ax[0].scatter([4],[330],color=RED,s=100,zorder=4,label="median x=4: 330");ax[0].scatter([5.5],[360],color=ORANGE,s=80,zorder=4,label="mean x=5.5: 360");ax[0].legend(fontsize=8);ax[0].set_xlabel("p");ax[0].set_ylabel("f(p)");ax[0].set_title("P1.3  total weighted distance")
    cum=np.cumsum(w);ax[1].step([0]+list(x),[0]+list(cum),where="post",color=GREEN);ax[1].axhline(50,color=RED,ls="--");ax[1].text(.2,53,"half of total weight = 50",color=RED,fontsize=8)
    ax[1].set_xlabel("position");ax[1].set_ylabel("cumulative weight");ax[1].set_title("Median = first point where cumulative ≥ 50");save("fig_p1_3.png")
def p14():
    q=np.linspace(60,2500,500);D,S,h=2400,50,1.25;tc=D/q*S+h*q/2
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(q,tc,color=RED,lw=2);ax.scatter([438.2],[547.7],color=GREEN,s=90,zorder=3,label="EOQ 438 → 547.72");ax.scatter([2400],[1550],color=BLUE,s=90,zorder=3,label="single run 2400 → 1550")
    ax.set_ylim(0,2600);ax.set_xlabel("lot size q");ax.set_ylabel("annual cost");ax.legend(fontsize=8);ax.set_title("P1.4  EOQ versus one annual run");save("fig_p1_4.png")
def p16():
    x=np.array([0,3,4,10]);w=np.array([20,10,30,40]);W=w.sum();p=np.linspace(-1,11,1200)
    f=np.array([(w*abs(x-q)).sum() for q in p]);sl=np.array([w[x<q].sum()-w[x>q].sum() for q in p])
    fig,ax=plt.subplots(1,2,figsize=(10,3.6));ax[0].plot(p,f,color=BLUE);ax[0].set_title("f(p) convex, piecewise linear");ax[1].plot(p,sl,color=GREEN,drawstyle="steps-post")
    ax[1].axhline(0,color="k",lw=.8);ax[1].set_title("slope f′(p): −100,−80,−60?… crosses 0 at median");ax[1].set_title("slope f′(p) = (left weight) − (right weight)")
    for a in ax:a.set_xlabel("p")
    ax[1].scatter([4],[0],color=RED,zorder=3);save("fig_p1_6.png")
def p21():
    r=np.array([4,8,10,7,12,4]);x=np.array([4,4,6,1,11,0]);cov=np.array([x[(i-1)%6]+x[i] for i in range(6)])
    fig,ax=plt.subplots(figsize=(7,4));i=np.arange(1,7);ax.bar(i-.2,r,.4,color=GREY,label="required");ax.bar(i+.2,cov,.4,color=BLUE,label="covered by plan x=(4,4,6,1,11,0)")
    for k in (1,3,5):ax.annotate("",(k-.2,r[k-1]+.4),(k-.2,r[k-1]+1.8),arrowprops=dict(arrowstyle="->",color=RED))
    ax.text(3,13.3,"blocks 1,3,5 (red) cannot share a nurse → lower bound 4+10+12=26",ha="center",color=RED,fontsize=8);ax.set_ylim(0,15)
    ax.set_xlabel("4-hour block");ax.set_ylabel("nurses");ax.legend(fontsize=8,loc="upper left");ax.set_title("P2.1  Coverage of the optimal 26-nurse roster");save("fig_p2_1.png")
def p22():
    x=np.linspace(0,10,200);fig,ax=plt.subplots(figsize=(6.5,4));ax.plot(x,3*x+2*(10-x),color=BLUE,label="3x₁+2x₂ = x₁+20");ax.plot(x,x+4*(10-x),color=GREEN,label="x₁+4x₂ = 40−3x₁")
    ax.plot(x,np.maximum(x+20,40-3*x),color=RED,lw=3,alpha=.6,label="max of the two");ax.scatter([5],[25],color=RED,s=100,zorder=4);ax.annotate("min at x₁=5, z=25",(5,25),(6.2,33),arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("x₁ (with x₂ = 10−x₁)");ax.set_ylabel("value");ax.legend(fontsize=8);ax.set_title("P2.2  minimax: minimise the upper envelope");save("fig_p2_2.png")
def p23():
    o=np.array([50,60,55,70,65,80]);p=np.array([52,57,58,66,67,76]);e=o-p;fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    ax[0].plot(range(1,7),o,"o-",color=BLUE,label="observed");ax[0].plot(range(1,7),p,"s--",color=ORANGE,label="predicted");ax[0].legend(fontsize=8);ax[0].set_title("P2.3  observed vs predicted");ax[0].set_xlabel("t")
    ax[1].bar(range(1,7),e,color=[GREEN if v>=0 else RED for v in e]);ax[1].axhline(0,color="k",lw=.8);ax[1].set_title("errors e = o − p  (bias 0.67, RMSE 3.11)");ax[1].set_xlabel("t");save("fig_p2_3.png")
def p24():
    D=np.linspace(0,320,400);fig,ax=plt.subplots(figsize=(6.5,4));ax.plot(D[D<=300],500+4*D[D<=300],color=BLUE,label="in-house 500+4D");ax.plot(D,7*D,color=ORANGE,label="outsource 7D")
    ax.scatter([166.67],[1166.7],color=RED,s=90,zorder=3);ax.annotate("break-even D=166.67",(166.67,1166.7),(200,700),arrowprops=dict(arrowstyle="->"),fontsize=8)
    ax.set_xlabel("quantity D");ax.set_ylabel("cost");ax.legend(fontsize=8);ax.set_title("P2.4  fixed-charge break-even");save("fig_p2_4.png")
def p25():
    q=np.linspace(0,100,400);bp=np.array([0,20,50,100.]);C=48*np.sqrt(bp);fig,ax=plt.subplots(figsize=(7,4.2))
    ax.plot(q,48*np.sqrt(q),color=BLUE,lw=2,label="C(q)=48√q");ax.plot(bp,C,"o--",color=RED,label="piecewise linear");ax.plot([10,10],[107.33,151.79],color=GREEN,lw=3)
    ax.annotate("error 44.46 at q=10",(10,130),(25,60),arrowprops=dict(arrowstyle="->"),fontsize=8)
    for a,b,s in [(0,20,10.733),(20,50,4.158),(50,100,2.812)]:ax.text((a+b)/2,48*np.sqrt((a+b)/2)-45,f"slope {s}",ha="center",fontsize=8,color=RED)
    ax.set_xlabel("q");ax.set_ylabel("cost");ax.legend(fontsize=8);ax.set_title("P2.5  chords lie below a concave curve");save("fig_p2_5.png")

def poly(ax,rows,**kw):
    V=feasible_polygon(rows);ax.add_patch(Polygon(V,**kw));return V
def p31():
    fig,ax=plt.subplots(figsize=(6.5,5));x=np.linspace(0,6,100);V=poly(ax,[(1,1,4),(1,3,6),(1,0,2)],color=BLUE,alpha=.15)
    ax.plot(x,4-x,color=GREY,ls="--",label="x+y≤4 (redundant)");ax.plot(x,(6-x)/3,color=GREEN,label="x+3y≤6");ax.axvline(2,color=PURPLE,label="x≤2")
    for z in (4,6,26/3):ax.plot(x,(z-3*x)/2,color=ORANGE,ls="-" if z>8 else ":",lw=1.2)
    for v in V:ax.scatter(*v,color=GREY,zorder=3);ax.annotate(f"({v[0]:.2f},{v[1]:.2f})\nZ={3*v[0]+2*v[1]:.2f}",v,(v[0]+.1,v[1]+.15),fontsize=8)
    ax.scatter([2],[4/3],color=RED,s=110,zorder=4);ax.set_xlim(-.2,5);ax.set_ylim(-.2,4.5);ax.legend(fontsize=8);ax.set_xlabel("x");ax.set_ylabel("y");ax.set_title("P3.1  max 3x+2y → (2, 4/3), Z=26/3");save("fig_p3_1.png")
def p32():
    fig,ax=plt.subplots(figsize=(6.5,5));x=np.linspace(0,10,200);ax.fill([0,2,8,10,10,0],[9,3,0,0,10,10],color=BLUE,alpha=.13)
    ax.plot(x,9-3*x,color=BLUE,label="3x+y≥9");ax.plot(x,(8-x)/2,color=GREEN,label="x+2y≥8");ax.plot(x,4-x,color=GREY,ls="--",label="x+y≥4 (redundant)")
    for z in (22,30,40):ax.plot(x,(z-5*x)/4,color=ORANGE,ls="-" if z==22 else ":",lw=1.2)
    for v,z in [((0,9),36),((2,3),22),((8,0),40)]:ax.scatter(*v,color=GREY,zorder=3);ax.annotate(f"{v}  Z={z}",v,(v[0]+.2,v[1]+.4),fontsize=8)
    ax.scatter([2],[3],color=RED,s=110,zorder=4);ax.set_xlim(-.3,10);ax.set_ylim(-.3,10);ax.legend(fontsize=8);ax.set_xlabel("x");ax.set_ylabel("y");ax.set_title("P3.2  min 5x+4y → (2,3), Z=22");save("fig_p3_2.png")
def p34():
    fig,ax=plt.subplots(figsize=(6.8,5.4));V=poly(ax,[(1,1,6),(1,3,12),(2,1,10)],color=BLUE,alpha=.15);x=np.linspace(0,8,100)
    ax.plot(x,6-x,color=BLUE,label="x₁+x₂≤6");ax.plot(x,(12-x)/3,color=GREEN,label="x₁+3x₂≤12");ax.plot(x,10-2*x,color=PURPLE,label="2x₁+x₂≤10")
    lab={(0,0):"{s1,s2,s3}",(5,0):"{x1,s1,s2}",(4,2):"{x1,x2,s2}",(3,3):"{x1,x2,s3}",(0,4):"{x2,s1,s3}"}
    for v in V:
        k=(round(v[0]),round(v[1]));ax.scatter(*v,color=GREY,zorder=3);ax.annotate(f"{k} Z={2*v[0]+3*v[1]:.0f}\nbasis {lab[k]}",v,(v[0]+.15,v[1]+.2),fontsize=7.5)
    for pt,t in [((3.6,2.8),"infeasible basis\n{x1,x2,s1}"),((6,0),""),]:
        if t:ax.scatter(*pt,marker="x",color=RED);ax.annotate(t,pt,(pt[0]+1.2,pt[1]+1.4),fontsize=7.5,color=RED,arrowprops=dict(arrowstyle="->",color=RED))
    ax.scatter([3],[3],color=RED,s=120,zorder=4);ax.set_xlim(-.3,8);ax.set_ylim(-.3,7);ax.legend(fontsize=8);ax.set_xlabel("x₁");ax.set_ylabel("x₂");ax.set_title("P3.4  each feasible basis is a vertex");save("fig_p3_4.png")
def p35():
    fig,ax=plt.subplots(1,3,figsize=(12,3.8));x=np.linspace(0,8,100)
    ax[0].fill_between(x,np.clip(2-x,0,None),8,color=BLUE,alpha=.15);ax[0].plot(x,2-x,color=BLUE);ax[0].annotate("",(7,7),(3,3),arrowprops=dict(arrowstyle="->",color=RED,lw=2));ax[0].set_title("(a) max x₁+2x₂, x₁+x₂≥2: unbounded")
    ax[1].fill_between(x,0,np.clip(3-x,0,None),color=BLUE,alpha=.15);ax[1].fill_between(x,np.clip(5-x,0,None),8,color=GREEN,alpha=.15);ax[1].plot(x,3-x,color=BLUE);ax[1].plot(x,5-x,color=GREEN);ax[1].set_title("(b) x₁+x₂≤3 and ≥5: infeasible")
    V=feasible_polygon([(1,1,4),(1,0,3)]);ax[2].add_patch(Polygon(V,color=BLUE,alpha=.15));ax[2].plot([0,3],[4,1],color=RED,lw=4,alpha=.7);ax[2].set_title("(c) max x₁+x₂, x₁+x₂≤4, x₁≤3: alternate optima")
    for a in ax:a.set_xlim(0,8);a.set_ylim(0,8);a.set_xlabel("x₁");a.set_ylabel("x₂")
    save("fig_p3_5.png")
def p36():
    fig,ax=plt.subplots(1,2,figsize=(11,4.6));a=ax[0];x=np.linspace(0,9,100);V=poly(a,[(2,1,16),(1,2,14),(1,0,7)],color=BLUE,alpha=.15)
    a.plot(x,16-2*x,color=BLUE,label="machine");a.plot(x,(14-x)/2,color=GREEN,label="labour");a.axvline(7,color=PURPLE,label="market x≤7")
    for z in (140,196,248):a.plot(x,(z-28*x)/20,color=ORANGE,ls="-" if z==248 else ":",lw=1.2)
    for v in V:a.scatter(*v,color=GREY,zorder=3);a.annotate(f"({v[0]:.0f},{v[1]:.0f}) Z={28*v[0]+20*v[1]:.0f}",v,(v[0]+.15,v[1]+.3),fontsize=8)
    a.scatter([6],[4],color=RED,s=110,zorder=4);a.set_xlim(-.3,9);a.set_ylim(-.3,10);a.legend(fontsize=8);a.set_xlabel("x");a.set_ylabel("y");a.set_title("P3.6  optimum (6,4), Z=248")
    b=np.linspace(2,24,300);Z=[]
    for bb in b:
        r=linprog([-28,-20],A_ub=[[2,1],[1,2],[1,0]],b_ub=[bb,14,7],method="highs");Z.append(-r.fun)
    ax[1].plot(b,Z,color=BLUE,lw=2);ax[1].axvspan(7,17.5,color=GREEN,alpha=.15);ax[1].scatter([16],[248],color=RED,zorder=3);ax[1].text(8,200,"slope 12 (shadow price)\nvalid for 7 ≤ b₁ ≤ 17.5",fontsize=8)
    ax[1].set_xlabel("machine hours b₁");ax[1].set_ylabel("optimal profit Z*(b₁)");ax[1].set_title("Z* is piecewise linear and concave in b₁");save("fig_p3_6.png")
def p37():
    fig,ax=plt.subplots(figsize=(5.5,4.5));V=poly(ax,[(2,1,100),(1,1,80),(1,0,40)],color=BLUE,alpha=.15);T=np.linspace(20,40,10)
    ax.plot([20,40],[60,20],color=RED,lw=3);ax.scatter([20,40],[60,20],color=RED,zorder=3);ax.scatter([30],[40],color=ORANGE,s=90,zorder=4)
    ax.annotate("x¹",(20,60),(12,66));ax.annotate("x²",(40,20),(42,22));ax.annotate("λx¹+(1−λ)x²  also optimal",(30,40),(34,50),arrowprops=dict(arrowstyle="->"),fontsize=8)
    ax.set_xlim(-2,50);ax.set_ylim(-2,100);ax.set_xlabel("T");ax.set_ylabel("C");ax.set_title("P3.7  optimal set = a segment (face)");save("fig_p3_7.png")
def p38():
    n=[10,20,40,80];it=[7.8,15.1,27.1,48.4];fig,ax=plt.subplots(1,2,figsize=(10,3.8));ax[0].plot(n,it,"o-",color=BLUE);ax[0].plot(n,[0.6*k for k in n],"--",color=GREY,label="0.6·m");ax[0].legend();ax[0].set_xlabel("m = n");ax[0].set_ylabel("mean simplex iterations");ax[0].set_title("Random LPs: roughly linear growth")
    kn=[3,5,8,10];ax[1].semilogy(kn,[2**k-1 for k in kn],"s--",color=RED,label="2ⁿ−1 (Dantzig rule worst case)");ax[1].semilogy(kn,[1,1,4,4],"o-",color=GREEN,label="HiGHS dual simplex (measured)");ax[1].legend(fontsize=8);ax[1].set_xlabel("n");ax[1].set_title("Klee–Minty cube");save("fig_p3_8.png")
if __name__=="__main__":
    for f in [p12,p13,p14,p16,p21,p22,p23,p24,p25,p31,p32,p34,p35,p36,p37,p38]:f();print("ok",f.__name__)
