import sys, re, math, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.stats import norm
from scipy.optimize import linprog
from sto_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE, feasible_polygon
from handwritten_cards import card
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "images"); W = os.path.join(HERE, "..")
def save(n): plt.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"); plt.close()
R = {}; f = lambda x, d=2: f"{x:.{d}f}"
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|"*len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
# =============================================================== Ex 14.1 two-stage production problem
c = np.array([4, 5.]); q = np.array([9, 12.]); v = np.array([2, 3.]); a = np.array([1, 2.]); cap = 300
D = np.array([[60, 40], [100, 80], [140, 120.]]); P = np.array([.3, .4, .3]); names = ["low", "medium", "high"]
x_rp, rp, cs_rp = two_stage(c, q, v, a, cap, D, P)
ws, wsv, wsx = wait_and_see(c, q, v, a, cap, D, P)
xm, _, _ = two_stage(c, q, v, a, cap, [P @ D], [1.0]); cs_eev = np.array([total_cost(xm, d, c, q, v) for d in D]); eev = float(P @ cs_eev)
# brute-force check of RP on an integer grid
best = min((float(P @ np.array([total_cost((i, j), d, c, q, v) for d in D])), (i, j)) for i in range(0, 201) for j in range(0, 201) if i + 2*j <= cap)
assert abs(best[0] - rp) < 1e-6, (best, rp)
R['RP'] = f(rp, 1); R['WS'] = f(ws, 1); R['EEV'] = f(eev, 1); R['VSS'] = f(eev - rp, 1); R['EVPI'] = f(rp - ws, 1); R['XRP'] = f"({x_rp[0]:.0f}, {x_rp[1]:.0f})"; R['XEEV'] = f"({xm[0]:.0f}, {xm[1]:.0f})"
R['EX141_SC'] = tab(["Scenario", "Probability", "$`(d_1,d_2)`$", "cost of RP plan $`x=(100,100)`$", "cost of EEV plan $`x=(100,80)`$", "wait-and-see plan", "wait-and-see cost"],
    [(names[s], P[s], f"({D[s,0]:.0f}, {D[s,1]:.0f})", f(cs_rp[s], 0), f(cs_eev[s], 0), f"({wsx[s,0]:.0f}, {wsx[s,1]:.0f})", f(wsv[s], 0)) for s in range(3)])
R['EX141_TOT'] = tab(["Quantity", "Value"], [("here-and-now optimum RP", f(rp, 1)), ("wait-and-see WS", f(ws, 1)), ("EEV (plan for the mean demand)", f(eev, 1)), ("EVPI = RP − WS", f(rp - ws, 1)), ("VSS = EEV − RP", f(eev - rp, 1)), ("ordering WS ≤ RP ≤ EEV", f"{ws:.0f} ≤ {rp:.0f} ≤ {eev:.0f} ✓")])
# critical ratios
R['CR1'] = f((q[0]-c[0])/(q[0]-v[0]), 4); R['CR2'] = f((q[1]-c[1])/(q[1]-v[1]), 4)
xu,ou,_=two_stage(c,q,v,a,1e9,D,P); R['UNC_X']=f"({xu[0]:.0f}, {xu[1]:.0f})"; R['UNC_O']=f(ou,1); R['CAPVAL']=f(rp-ou,1)
# =============================================================== Ex 14.5 CVaR
alpha = .7; rows = []; sols = {}
for lam in (0, .5, 1.0):
    xc, oc, csc = two_stage(c, q, v, a, cap, D, P, cvar_alpha=alpha, lam=lam); sols[lam] = (xc, oc, csc)
    rows.append((lam, f"({xc[0]:.0f}, {xc[1]:.0f})", f(oc, 1), f(cvar(csc, P, alpha), 1), f(csc.max(), 0)))
R['EX145_TAB'] = tab(["weight $`\\lambda`$ on CVaR", "plan $`x`$", "expected cost", "CVaR$`_{0.7}`$", "worst-scenario cost"], rows)
R['CVAR_RP'] = f(cvar(cs_rp, P, alpha), 1); R['CVAR_WORST'] = f(cvar(sols[1.0][2], P, alpha), 1); R['CVAR_EXP'] = f(sols[1.0][1], 1)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); w = .27; xs_ = np.arange(3)
ax[0].bar(xs_ - w, cs_rp, w, color=BLUE, label=f"RP plan {R['XRP']}: mean {rp:.0f}"); ax[0].bar(xs_, cs_eev, w, color=ORANGE, label=f"EEV plan {R['XEEV']}: mean {eev:.0f}"); ax[0].bar(xs_ + w, wsv, w, color=GREEN, label=f"wait-and-see: mean {ws:.0f}")
ax[0].set_xticks(xs_); ax[0].set_xticklabels(names); ax[0].set_ylabel("net cost (₹)"); ax[0].legend(fontsize=7.5); ax[0].set_title("Example 14.1: cost in each scenario")
ax[1].bar(xs_ - w/2, sols[0][2], w, color=BLUE, label="minimise expected cost"); ax[1].bar(xs_ + w/2, sols[1.0][2], w, color=RED, label="minimise CVaR$_{0.7}$"); ax[1].set_xticks(xs_); ax[1].set_xticklabels(names); ax[1].legend(fontsize=8); ax[1].set_title("Example 14.5: CVaR trims the bad tail"); save("fig14_two_stage.png")
# =============================================================== Ex 14.2 chance constraint
cc = np.array([40, 30.]); A2 = [np.array([1, 1.]), np.array([1, 0.])]; b2 = [45, 35]; abar = np.array([3, 2.]); mu_b, sd_b = 120., 12.
def chance_lp(alpha):
    rhs = mu_b - norm.ppf(alpha)*sd_b
    r = linprog(-cc, A_ub=[abar, *A2], b_ub=[rhs, *b2], bounds=[(0, None)]*2, method="highs"); return r.x, -r.fun, rhs
rng = np.random.default_rng(14); bs = rng.normal(mu_b, sd_b, 400000); rows = []; curve = []
for al in (.5, .8, .9, .95, .99):
    x, z, rhs = chance_lp(al); emp = float((abar @ x <= bs).mean()); rows.append((al, f(norm.ppf(al), 4), f(rhs, 2), f"({x[0]:.2f}, {x[1]:.2f})", f(z, 1), f"{100*emp:.2f} %"))
R['EX142_TAB'] = tab(["target $`\\alpha`$", "$`z_\\alpha`$", "labour limit $`120-z_\\alpha\\cdot12`$", "plan $`(x_1,x_2)`$", "profit", "empirical $`P(\\text{labour ok})`$"], rows)
als = np.linspace(.5, .995, 60); fig, ax = plt.subplots(figsize=(6.6, 3.8)); ax.plot(als, [chance_lp(al)[1] for al in als], color=BLUE); ax.set_xlabel("required probability α"); ax.set_ylabel("optimal profit"); ax.set_title("Example 14.2: price of the chance constraint"); save("fig14_chance.png")
x95, z95, rhs95 = chance_lp(.95); R['X95'] = f"({x95[0]:.2f}, {x95[1]:.2f})"; R['Z95'] = f(z95, 1); R['RHS95'] = f(rhs95, 2); R['Z50'] = f(chance_lp(.5)[1], 1)
# =============================================================== Ex 14.3 robust counterparts
ahat = np.array([.6, .5]); ub = [35, None]; nom = linprog(-cc, A_ub=[abar, *A2], b_ub=[120, *b2], bounds=[(0, None)]*2, method="highs"); xn = nom.x; zn = -nom.fun
A2r, b2r = A2, b2
xb, zb = robust_box(cc, abar, ahat, 120, A2r, b2r)
res_b = {G: robust_budget(cc, abar, ahat, 120, G, A2r, b2r) for G in (0, .5, 1, 1.5, 2)}
xe, ze = robust_ellipsoid(cc, abar, np.diag(ahat), 1.5, 120, A2r, b2r, x0=[20, 10])
rows = [("nominal", f"({xn[0]:.2f}, {xn[1]:.2f})", f(zn, 1), f(100*violation_prob(xn, abar, ahat, 120, seed=1), 2) + " %")]
for G in (.5, 1, 1.5): x_, z_ = res_b[G]; rows.append((f"budget Γ={G}", f"({x_[0]:.2f}, {x_[1]:.2f})", f(z_, 1), f(100*violation_prob(x_, abar, ahat, 120, seed=1), 2) + " %"))
rows.append(("ellipsoid Ω=1.5", f"({xe[0]:.2f}, {xe[1]:.2f})", f(ze, 1), f(100*violation_prob(xe, abar, ahat, 120, seed=1), 2) + " %"))
rows.append(("box (Γ=2)", f"({xb[0]:.2f}, {xb[1]:.2f})", f(zb, 1), f(100*violation_prob(xb, abar, ahat, 120, seed=1), 2) + " %"))
R['EX143_TAB'] = tab(["model", "plan", "profit", "P(labour exceeded), $`a_j`$ uniform in box"], rows)
R['XN'] = f"({xn[0]:.0f}, {xn[1]:.0f})"; R['ZN'] = f(zn, 0); R['XB'] = f"({xb[0]:.2f}, {xb[1]:.2f})"; R['ZB'] = f(zb, 1); R['ZE'] = f(ze, 1); R['PRICE_BOX'] = f(100*(zn-zb)/zn, 1)
xg1 = res_b[1][0]; R['XG1'] = f"({xg1[0]:.2f}, {xg1[1]:.2f})"; R['ZG1'] = f(res_b[1][1], 1)
# cross-check: box == budget with Gamma = n ; budget G=1 vs enumeration of the worst case (adversary picks one coefficient at its upper end, because Gamma=1 gives one unit of deviation)
assert abs(res_b[2][1] - zb) < 1e-6
def worst_lhs(x, G):  # exact adversary for Gamma in [0,2], n=2: deviations d_j in [0,1], sum<=G
    dev = np.sort(ahat * x)[::-1]; return abar @ x + sum(dev[:int(G)]) + (G - int(G))*(dev[int(G)] if int(G) < 2 else 0)
assert abs(worst_lhs(res_b[1][0], 1) - 120) < 1e-6 or worst_lhs(res_b[1][0], 1) < 120 + 1e-6
fig, ax = plt.subplots(figsize=(6.8, 5.2)); xx = np.linspace(0, 46, 200)
ax.add_patch(Polygon(feasible_polygon([(3, 2, 120), (1, 1, 45), (1, 0, 35)]), color=BLUE, alpha=.08))
for lab, aa, col, ls in [("nominal 3x₁+2x₂≤120", (3, 2), BLUE, "-"), ("box 3.6x₁+2.5x₂≤120", (3.6, 2.5), RED, "-")]: ax.plot(xx, (120 - aa[0]*xx)/aa[1], color=col, ls=ls, label=lab)
ax.plot(xx, 45 - xx, color=GREY, ls=":", label="x₁+x₂≤45"); ax.axvline(35, color=GREY, ls=":")
for lab, p, col in [("nominal", xn, BLUE), ("budget Γ=1", xg1, ORANGE), ("ellipsoid", xe, PURPLE), ("box", xb, RED)]: ax.scatter(*p, s=90, color=col, zorder=4, label=f"{lab} optimum")
ax.set_xlim(0, 46); ax.set_ylim(0, 50); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.legend(fontsize=7.5, loc="upper right"); ax.set_title("Example 14.3: robust counterparts shrink the labour constraint"); save("fig14_robust.png")
# price of robustness curve
Gs = np.linspace(0, 2, 21); prof = [robust_budget(cc, abar, ahat, 120, G, A2r, b2r)[1] for G in Gs]; viol = [100*violation_prob(robust_budget(cc, abar, ahat, 120, G, A2r, b2r)[0], abar, ahat, 120, n=100000, seed=5) for G in Gs]
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.plot(Gs, prof, "o-", color=BLUE); ax.set_xlabel("budget of uncertainty Γ"); ax.set_ylabel("profit", color=BLUE); a2 = ax.twinx(); a2.plot(Gs, viol, "s--", color=RED); a2.set_ylabel("P(violation) %", color=RED); a2.grid(False); ax.set_title("Price of robustness: profit falls, violation risk collapses"); save("fig14_price_rob.png")
R['EXP_ROB'] = tab(["Γ", "profit", "loss vs nominal", "P(violation) %"], [(f(G, 1), f(p_, 1), f(100*(zn - p_)/zn, 1) + " %", f(vv, 2)) for G, p_, vv in zip(Gs[::4], prof[::4], viol[::4])])
# =============================================================== Ex 14.4 SAA
cu, co = q[0] - c[0], c[0] - v[0]; mu_d, sd_d = 100., 25.; CRn = cu/(cu + co); xstar = mu_d + norm.ppf(CRn)*sd_d
Lz = lambda z: norm.pdf(z) - z*(1 - norm.cdf(z))
def G(x): z = (x - mu_d)/sd_d; el = sd_d*Lz(z); return c[0]*x + q[0]*el - v[0]*((x - mu_d) + el)
Gstar = G(xstar); rng = np.random.default_rng(3); rows = []; err = []
for N in (10, 30, 100, 300, 1000, 3000):
    xs = np.array([np.quantile(rng.normal(mu_d, sd_d, N), CRn) for _ in range(500)]); gap = np.array([G(x) - Gstar for x in xs]); err.append((N, xs.mean(), xs.std(), gap.mean()))
    rows.append((N, f(xs.mean(), 2), f(xs.std(), 2), f(gap.mean(), 3), f(np.quantile(gap, .95), 3)))
R['EXP_SAA'] = tab(["sample size $`N`$", "mean $`\\hat x_N`$", "std. dev. of $`\\hat x_N`$", "mean cost gap $`G(\\hat x_N)-G(x^*)`$", "95th percentile of gap"], rows); R['XSTAR'] = f(xstar, 2); R['GSTAR'] = f(Gstar, 2); R['CRN'] = f(CRn, 4)
# LP check of SAA = empirical quantile for one sample
smp = np.random.default_rng(9).normal(mu_d, sd_d, 200); xl, _, _ = two_stage(c[:1], q[:1], v[:1], a[:1], 1e9, smp[:, None], np.ones(200)/200); R['SAA_LP'] = f"{xl[0]:.3f} vs sample quantile {np.quantile(smp, CRn, method='inverted_cdf'):.3f}"
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7)); Ns = [e[0] for e in err]; ax[0].loglog(Ns, [e[2] for e in err], "o-", color=BLUE, label="std of $\\hat x_N$"); ax[0].loglog(Ns, [e[2]*math.sqrt(Ns[0]/n_) for e, n_ in zip([err[0]]*6, Ns)], "--", color=GREY, label="∝ 1/√N"); ax[0].legend(); ax[0].set_xlabel("N"); ax[0].set_title("SAA solution: error ∝ 1/√N")
ax[1].loglog(Ns, [e[3] for e in err], "s-", color=RED, label="mean cost gap"); ax[1].loglog(Ns, [err[0][3]*Ns[0]/n_ for n_ in Ns], "--", color=GREY, label="∝ 1/N"); ax[1].legend(); ax[1].set_xlabel("N"); ax[1].set_title("…but the cost gap shrinks like 1/N"); save("fig14_saa.png")
# =============================================================== Ex 14.6 out-of-sample stress test
rng = np.random.default_rng(6); S_ = 6000; sc = rng.choice(3, S_, p=P); Dtest = D[sc] + rng.normal(0, 8, (S_, 2)); Dtest = np.maximum(Dtest, 0)
Dtrain = D[rng.choice(3, 30, p=P)] + rng.normal(0, 8, (30, 2)); x_saa, _, _ = two_stage(c, q, v, a, cap, Dtrain, np.ones(30)/30)
plans = {"mean-value (EEV)": xm, "stochastic RP": x_rp, "SAA (N=30)": x_saa, "CVaR$_{0.7}$ (= worst-case plan)": sols[1.0][0]}
rows = []; dist = {}
for k, x_ in plans.items(): cs_ = np.array([total_cost(x_, d, c, q, v) for d in Dtest]); dist[k] = cs_; rows.append((k, f"({x_[0]:.0f}, {x_[1]:.0f})", f(cs_.mean(), 1), f(np.quantile(cs_, .95), 0), f(cs_.max(), 0)))
R['EX146_TAB'] = tab(["policy", "plan", "mean cost", "95th percentile", "worst of 6000"], rows)
fig, ax = plt.subplots(figsize=(7.4, 3.8)); ax.boxplot([dist[k] for k in plans], tick_labels=[k.replace("$_{0.7}$", "₀.₇").replace("$", "") for k in plans], showfliers=False); ax.set_ylabel("cost on 6000 unseen demand draws"); ax.set_title("Example 14.6: out-of-sample comparison"); plt.xticks(fontsize=8); save("fig14_oos.png")
# =============================================================== practice problems
# P14.1 one-product two-stage
c1, q1, v1 = 4., 9., 2.; Dp = np.array([[50.], [100.]]); Pp = np.array([.5, .5]); xp, op, csp = two_stage(np.array([c1]), np.array([q1]), np.array([v1]), np.array([1.]), 1e9, Dp, Pp)
wsp, wsvp, _ = wait_and_see(np.array([c1]), np.array([q1]), np.array([v1]), np.array([1.]), 1e9, Dp, Pp); xmp = 75.; eevp = float(Pp @ [total_cost([xmp], d, np.array([c1]), np.array([q1]), np.array([v1])) for d in Dp])
R['P141'] = dict(x=f(xp[0], 0), rp=f(op, 1), ws=f(wsp, 1), eev=f(eevp, 1), evpi=f(op - wsp, 1), vss=f(eevp - op, 1), c50=f(csp[0], 0), c100=f(csp[1], 0))
# P14.2 normal chance
bm, bs_, al = 40., 5., .95; rhs = bm - norm.ppf(al)*bs_; r = linprog([-3, -1], A_ub=[[2, 1]], b_ub=[rhs], bounds=[(0, 15), (0, None)], method="highs")
R['P142'] = dict(z=f(norm.ppf(al), 4), rhs=f(rhs, 3), x1=f(r.x[0], 3), x2=f(r.x[1], 3), z_=f(-r.fun, 3), nom=f(-linprog([-3, -1], A_ub=[[2, 1]], b_ub=[bm], bounds=[(0, 15), (0, None)], method='highs').fun, 3))
# P14.3 box
A3=[np.array([1,1.]),np.array([1,0.])]; b3=[8,6]; xb3,zb3=robust_box(np.array([5,3.]),np.array([4,2.]),np.array([1,.5]),20,A3,b3)
xn3=linprog([-5,-3],A_ub=[[4,2],*A3],b_ub=[20,*b3],bounds=[(0,None)]*2,method="highs")
R['P143']=dict(x=f"({xb3[0]:.3f}, {xb3[1]:.3f})",z=f(zb3,3),xn=f"({xn3.x[0]:.2f}, {xn3.x[1]:.2f})",zn=f(-xn3.fun,2),pv=f(100*violation_prob(xn3.x,np.array([4,2.]),np.array([1,.5]),20,seed=2),1))
# P14.4 ellipsoid max x1+x2 s.t. 2x1+x2+||x||<=10
xe4, ze4 = robust_ellipsoid([1, 1.], [2, 1.], np.eye(2), 1., 10, x0=[2, 2]); g = np.linspace(0, 10, 2001); best4 = max((i + j, i, j) for i in g[::4] for j in g[::4] if 2*i + j + math.hypot(i, j) <= 10 + 1e-9)
R['P144'] = dict(x=f"({xe4[0]:.3f}, {xe4[1]:.3f})", z=f(ze4, 3), grid=f"{best4[0]:.3f}")
# P14.6 CVaR discrete
cost6 = np.array([20, 35, 50, 80, 120.]); p6 = np.array([.4, .25, .2, .1, .05]); R['P146'] = dict(e=f(p6 @ cost6, 2), cv80=f(cvar(cost6, p6, .8), 2), cv90=f(cvar(cost6, p6, .9), 2), cv95=f(cvar(cost6, p6, .95), 2))
# =============================================================== handwritten cards
T0=lambda t: f"{t:.0f}"
L=[("given",r"Given: $c=(4,5)$, $q=(9,12)$, $v=(2,3)$, $x_1+2x_2\leq300$, 3 scenarios"),
 ("step","Step 1 — cost of a plan in one scenario"),("eq",r"$c\cdot x+q\cdot(d-x)^+-v\cdot(x-d)^+$"),
 ("step",r"Step 2 — RP plan $x=(100,100)$"),("eq",r"costs $"+T0(cs_rp[0])+","+T0(cs_rp[1])+","+T0(cs_rp[2])+r"$  $\Rightarrow$  $0.3(" +T0(cs_rp[0])+")+0.4("+T0(cs_rp[1])+")+0.3("+T0(cs_rp[2])+")="+R['RP']+"$"),
 ("step",r"Step 3 — plan for the mean, $x=(100,80)$"),("eq",r"costs $"+T0(cs_eev[0])+","+T0(cs_eev[1])+","+T0(cs_eev[2])+r"$  $\Rightarrow$  EEV $="+R['EEV']+"$"),
 ("step","Step 4 — know the scenario first (wait-and-see)"),("eq",r"costs $"+T0(wsv[0])+","+T0(wsv[1])+","+T0(wsv[2])+r"$  $\Rightarrow$  WS $="+R['WS']+"$"),
 ("ok",r"$"+R['WS'].split('.')[0]+r"\leq"+R['RP'].split('.')[0]+r"\leq"+R['EEV'].split('.')[0]+r"$   (WS $\leq$ RP $\leq$ EEV)  $\checkmark$"),
 ("box",r"EVPI $="+R['EVPI']+r"$,    VSS $="+R['VSS']+"$")]
card("fig14_card_twostage.png","Ex 14.1 — Two-stage plan, by hand",L,OUT)
L=[("given",r"max $40x_1+30x_2$,  $a_1x_1+a_2x_2\leq120$,  $a_1\in[2.4,3.6]$,  $a_2\in[1.5,2.5]$"),
 ("step","Step 1 — worst case of the uncertain row"),("eq",r"$x\geq0\ \Rightarrow\ a_jx_j$ is largest at the upper end of $a_j$"),
 ("eq",r"robust row:  $3.6x_1+2.5x_2\leq120$"),
 ("step","Step 2 — intersect with  $x_1+x_2\leq45$"),("eq",r"$3.6x_1+2.5(45-x_1)=120\ \Rightarrow\ 1.1x_1=7.5\ \Rightarrow\ x_1=6.82$"),
 ("eq",r"$x_2=45-6.82=38.18$"),
 ("step","Step 3 — profit"),("eq",r"$40(6.82)+30(38.18)="+R['ZB']+"$"),
 ("ok",r"nominal $(30,15)$: 1650, but row violated ~50 %"),
 ("box",r"price of robustness: $1650\to"+R['ZB']+"$  ($-"+R['PRICE_BOX']+r"\%$)")]
card("fig14_card_robust.png","Ex 14.3 — Robust counterpart, by hand",L,OUT)
os.makedirs(OUT, exist_ok=True)
print(R['RP'], R['WS'], R['EEV'], R['XRP'], R['XEEV'], R['VSS'], R['EVPI']); print(R['EX143_TAB']); print(R['EX142_TAB']); print(R['EXP_SAA']); print(R['EX146_TAB']); print(R['EX145_TAB']); print(R['P141'], R['P142'], R['P143'], R['P144'], R['P146'], R['SAA_LP'], R['EXP_ROB'], sep="\n")
# =============================================================== fill template
import subprocess
R['VERIFIED'] = subprocess.run([sys.executable, "ch14_examples.py"], cwd=os.path.join(W, "code"), capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.path.join(W, "code")}).stdout.strip()
flat = {}
for k, val in R.items():
    if isinstance(val, dict):
        for kk, vv in val.items(): flat[f"{k}_{kk}"] = vv
    else: flat[k] = val
tpl = open(os.path.join(HERE, "ch14_template.md"), encoding="utf8").read()
for k, val in flat.items(): tpl = tpl.replace("{{" + k + "}}", str(val))
print("unfilled:", sorted(set(re.findall(r"\{\{(\w+)\}\}", tpl))))
open(os.path.join(W, "Ch14-Stochastic-and-Robust-Optimisation.md"), "w", encoding="utf8").write(tpl)
