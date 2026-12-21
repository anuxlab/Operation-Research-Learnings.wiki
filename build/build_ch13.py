import sys; sys.path.insert(0, '/home/claude/wiki/code')
import numpy as np, math, itertools, re, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, sympy as sp
from matplotlib.patches import Polygon, FancyArrowPatch
from scipy.optimize import minimize, linprog, brentq
from nlp_tools import *
from ch13_experiment import quad_experiment, rosen_experiment
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
OUT = '/home/claude/wiki/images/'
def save(n): plt.savefig(OUT + n, bbox_inches="tight", facecolor="white"); plt.close()
R = {}; Rt = sp.Rational
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])
def n4(x, d=4): return f"{float(x):.{d}f}"
def arrow(ax, a, b, c=RED, lw=2): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=c, lw=lw))
def grid(f, xl, yl, n=300):
    X, Y = np.meshgrid(np.linspace(*xl, n), np.linspace(*yl, n)); return X, Y, f(X, Y)

# =============================================================== Ex 13.1  stationary points and Hessian test
f1 = lambda x, y: x**3 - 3*x + y**2
rows = []; sy = {}
for (a, b) in [(1, 0), (-1, 0)]:
    Hm = [[6*a, 0], [0, 2]]; cl, ev = classify(Hm); rows.append((f"$`({a},{b})`$", f"$`\\mathrm{{diag}}({6*a},2)`$", ", ".join(f"{e:g}" for e in ev), cl, f"{f1(a, b):g}"))
R['EX131_TAB'] = tab(["Stationary point", "Hessian", "Eigenvalues", "Verdict", "$`f`$"], rows)
Qs = {"A": [[2, 1, 0], [1, 2, 1], [0, 1, 2]], "B": [[1, 2], [2, 1]], "C": [[1, 2], [2, 4]]}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); xx = np.linspace(-2, 2, 200)
for a_, (t, Qm, ttl) in zip(ax, [("convex bowl", [[2, 0], [0, 1]], "Hessian eigenvalues 2, 1  (positive definite)"), ("saddle", [[1, 0], [0, -1]], "eigenvalues 1, −1  (indefinite)"), ("flat valley", [[1, 0], [0, 0]], "eigenvalues 1, 0  (semidefinite)")]):
    X, Y = np.meshgrid(xx, xx); Z = 0.5*(Qm[0][0]*X**2 + 2*Qm[0][1]*X*Y + Qm[1][1]*Y**2); cs = a_.contourf(X, Y, Z, 18, cmap="Blues"); a_.contour(X, Y, Z, 18, colors="k", linewidths=.3); a_.set_title(t + "\n" + ttl, fontsize=9); a_.set_aspect("equal"); a_.grid(False)
fig.suptitle("Figure 13.1 — what the Hessian says about the shape of $f$ near a stationary point"); save("fig13_convexity.png")
X, Y, Z = grid(f1, (-2.6, 2.6), (-2.2, 2.2)); fig, ax = plt.subplots(figsize=(6.4, 4.6)); cs = ax.contour(X, Y, Z, np.arange(-4, 12, 1), cmap="viridis"); ax.clabel(cs, fontsize=7)
ax.scatter([1], [0], color=GREEN, s=110, zorder=4, label="local min (1,0), f=−2"); ax.scatter([-1], [0], color=RED, s=110, zorder=4, marker="X", label="saddle (−1,0), f=2"); ax.legend(fontsize=8, loc="upper left"); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.set_title("Example 13.1: $f=x_1^3-3x_1+x_2^2$"); ax.grid(False); save("fig13_stationary.png")

# =============================================================== Ex 13.2  steepest descent (exact)
Q2 = [[2, 0], [0, 10]]; sd = steepest_descent_quad(Q2, [0, 0], [5, 1], 5)
rr = []
for k, r in enumerate(sd):
    ratio = "–" if k == 0 else fr(r['f'] / sd[k-1]['f'])
    rr.append((k, vec(r['x']), vec(r['g']), (fr(r['alpha']) if r['alpha'] is not None else "–"), fr(r['f']), ratio))
R['EX132_TAB'] = tab(["$`k`$", "$`x_k`$", "$`g_k=Qx_k`$", "$`\\alpha_k=\\dfrac{g^\\top g}{g^\\top Qg}`$", "$`f(x_k)`$", "$`f(x_k)/f(x_{k-1})`$"], rr)
R['EX132_G0'] = vec(sd[0]['g']); R['EX132_A0'] = fr(sd[0]['alpha']); R['EX132_X1'] = vec(sd[1]['x']); R['EX132_F0'] = fr(sd[0]['f']); R['EX132_F1'] = fr(sd[1]['f'])
R['EX132_GG'] = fr(sd[0]['gg']); R['EX132_GQG'] = fr(sd[0]['gQg']); R['EX132_G1'] = vec(sd[1]['g']); R['EX132_DOT'] = fr((sd[0]['g'].T * sd[1]['g'])[0])
assert fr(sd[1]['f']/sd[0]['f']) == "4/9"
def sd_path(Q, x0, n):
    Q = np.array(Q, float); x = np.array(x0, float); P = [x.copy()]
    for _ in range(n): g = Q @ x; x = x - (g @ g)/(g @ Q @ g)*g; P.append(x.copy())
    return np.array(P)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
P = sd_path(Q2, [5, 1], 8); X, Y = np.meshgrid(np.linspace(-1, 6, 300), np.linspace(-3.2, 3.2, 300)); Z = X**2 + 5*Y**2
ax[0].contour(X, Y, Z, [1, 3, 6, 10, 15, 22, 30], colors=BLUE, linewidths=.9); ax[0].plot(P[:, 0], P[:, 1], "o-", color=RED, lw=1.6, ms=4)
for i, p in enumerate(P[:5]): ax[0].annotate(f"x{i}", p, (p[0]+.12, p[1]+.18), fontsize=8)
ax[0].set_aspect("equal"); ax[0].set_title("Example 13.2: zig-zag, κ = 5"); ax[0].set_xlabel("x₁"); ax[0].set_ylabel("x₂"); ax[0].grid(False)
ks = np.arange(0, 12)
for kap, c in zip((1.5, 5, 20), (GREEN, BLUE, RED)):
    Pk = sd_path([[2, 0], [0, 2*kap]], [5, 1], 11); fk = Pk[:, 0]**2 + kap*Pk[:, 1]**2; ax[1].semilogy(ks, fk/fk[0], "o-", color=c, label=f"κ = {kap:g}  (rate {((kap-1)/(kap+1))**2:.3f})")
ax[1].set_xlabel("iteration k"); ax[1].set_ylabel("f(x_k)/f(x_0)"); ax[1].legend(fontsize=8); ax[1].set_title("Linear convergence; rate ((κ−1)/(κ+1))²")
kk = np.linspace(1, 100, 300); ax[2].plot(kk, ((kk-1)/(kk+1))**2, color=PURPLE, label="steepest descent"); ax[2].plot(kk, ((np.sqrt(kk)-1)/(np.sqrt(kk)+1))**2, color=GREEN, label="conjugate gradient (bound)"); ax[2].set_xlabel("condition number κ"); ax[2].set_ylabel("contraction factor per iteration (f-values)"); ax[2].legend(fontsize=8); ax[2].set_title("Ill-conditioning hurts steepest descent most")
fig.suptitle("Figure 13.2 — steepest descent with exact line search"); save("fig13_sd_zigzag.png")

# =============================================================== Ex 13.3  Newton
# (a) 1-D: f = e^x - 2x
xk = 0.0; rows = []; xs_ = math.log(2)
for k in range(5):
    fp = math.exp(xk) - 2; fpp = math.exp(xk); rows.append((k, f"{xk:.10f}", f"{fp:+.3e}", f"{fpp:.6f}", f"{abs(xk-xs_):.3e}")); xk = xk - fp/fpp
R['EX133A'] = tab(["$`k`$", "$`x_k`$", "$`f'(x_k)=e^{x_k}-2`$", "$`f''(x_k)=e^{x_k}`$", "$`\\lvert x_k-\\ln2\\rvert`$"], rows); errs1d = [float(r[4]) for r in rows]
# (b) 2-D quartic exact
X1, X2 = sp.symbols('x1 x2'); F = (X1 - 2)**4 + (X1 - 2*X2)**2; Gs = sp.Matrix([F.diff(X1), F.diff(X2)]); Hs_ = Gs.jacobian([X1, X2]); x = sp.Matrix([0, 3]); rows = []; npath = [np.array([0., 3.])]
for k in range(5):
    sub = {X1: x[0], X2: x[1]}; gv = Gs.subs(sub); Hv = Hs_.subs(sub); d = -Hv.LUsolve(gv)
    rows.append((k, vec(x), fr(F.subs(sub)), vec(gv), "[[" + ", ".join(fr(Hv[0, j]) for j in range(2)) + "], [" + ", ".join(fr(Hv[1, j]) for j in range(2)) + "]]", vec(d)))
    x = x + d; npath.append(np.array([float(x[0]), float(x[1])]))
R['EX133B'] = tab(["$`k`$", "$`x_k`$", "$`f(x_k)`$", "$`\\nabla f(x_k)`$", "$`\\nabla^2f(x_k)`$", "$`d_k=-H^{-1}g`$"], rows)
Ff = sp.lambdify([X1, X2], F); Gf = sp.lambdify([X1, X2], Gs); Hf = sp.lambdify([X1, X2], Hs_)
FF = lambda v: float(Ff(*v)); GG = lambda v: np.array(Gf(*v), float).ravel(); HH = lambda v: np.array(Hf(*v), float)
xn, itn, pn = newton(FF, GG, HH, [0, 3], tol=1e-8, damped=False); xg, itg, pg = gradient_descent(FF, GG, [0, 3], tol=1e-6, maxit=200000)
R['EX133_NIT'] = itn; R['EX133_GIT'] = itg; R['EX133_NX'] = f"({xn[0]:.6f}, {xn[1]:.6f})"; R['EX133_GX'] = f"({xg[0]:.4f}, {xg[1]:.4f})"
e1 = [abs(float(p[0]) - 2) for p in npath]; R['EX133_RATIO'] = f"{e1[3]/e1[2]:.4f}"
Hstar = HH([2, 1]); R['EX133_HSTAR'] = f"{Hstar.tolist()}"; R['EX133_DETSTAR'] = f"{np.linalg.det(Hstar):.1f}"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); Xg, Yg = np.meshgrid(np.linspace(-.5, 3, 300), np.linspace(-.2, 3.4, 300)); Zg = (Xg - 2)**4 + (Xg - 2*Yg)**2
ax[0].contour(Xg, Yg, Zg, [.05, .3, 1, 3, 8, 16, 30], colors=BLUE, linewidths=.9); ax[0].plot(pn[:12, 0], pn[:12, 1], "o-", color=RED, label="Newton"); ax[0].plot(pg[:60, 0], pg[:60, 1], ".-", color=ORANGE, lw=.8, ms=3, label="gradient descent (first 60 steps)"); ax[0].scatter([2], [1], marker="*", s=160, color=GREEN, zorder=5)
ax[0].legend(fontsize=8); ax[0].set_title("Example 13.3(b): paths from (0,3)"); ax[0].set_xlabel("x₁"); ax[0].set_ylabel("x₂"); ax[0].grid(False)
ax[1].semilogy(range(1, len(errs1d) + 1), errs1d, "o-", color=RED); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("|x_k − ln 2|"); ax[1].set_title("(a) f = eˣ − 2x: quadratic convergence\n(digits of accuracy roughly double)")
ne = [max(np.linalg.norm(p - 1*np.array([2, 1])), 1e-17) for p in pn]; ge = [np.linalg.norm(p - np.array([2, 1])) for p in pg[::max(1, len(pg)//300)]]
ax[2].semilogy(range(len(ne)), ne, "o-", color=RED, label=f"Newton ({itn} its, linear: ratio 2/3)"); ax[2].semilogy(np.arange(len(ge)) * max(1, len(pg)//300), ge, color=ORANGE, label=f"gradient descent ({itg} its)"); ax[2].set_xscale("symlog"); ax[2].set_xlabel("iteration"); ax[2].set_ylabel("distance to (2,1)"); ax[2].legend(fontsize=8); ax[2].set_title("(b) singular Hessian at x* → only linear rate")
fig.suptitle("Figure 13.3 — Newton's method"); save("fig13_newton.png")

# =============================================================== Ex 13.4  conjugate gradients (spring chain)
Q4 = [[2, -1, 0], [-1, 2, -1], [0, -1, 4]]; b4 = [0, 2, 0]; cg, xs4 = cg_quad(Q4, b4, [0, 0, 0]); Qm4 = sp.Matrix(Q4)
R['EX134_XSTAR'] = vec(xs4); R['EX134_FSTAR'] = fr(quad_f(Qm4, sp.Matrix(b4), xs4))
rows = []
for r in cg: rows.append((r['k'], vec(r['x']), vec(r['r']), vec(r['d']), vec(r['Qd']), fr(r['alpha']), vec(r['xn']), vec(r['rn']), fr(r['beta'])))
R['EX134_TAB'] = tab(["$`k`$", "$`x_k`$", "$`r_k=b-Qx_k`$", "$`d_k`$", "$`Qd_k`$", "$`\\alpha_k`$", "$`x_{k+1}`$", "$`r_{k+1}`$", "$`\\beta_k`$"], rows)
dd = [r['d'] for r in cg]; R['EX134_CONJ'] = ", ".join(f"$`d_{i}^\\top Q d_{j}={(dd[i].T*Qm4*dd[j])[0]}`$" for i, j in [(0, 1), (0, 2), (1, 2)])
R['EX134_RR'] = ", ".join(f"$`r_{i}^\\top r_{j}={(cg[i]['r'].T*cg[j]['r'])[0]}`$" for i, j in [(0, 1), (0, 2), (1, 2)])
sd4 = steepest_descent_quad(Q4, b4, [0, 0, 0], 8)
_, it_sd4 = sd_float(np.array(Q4, float), np.array(b4, float), tol=1e-10); R['EX134_SDIT'] = it_sd4; ev4 = np.linalg.eigvalsh(np.array(Q4, float)); R['EX134_KAPPA'] = f"{ev4[-1]/ev4[0]:.2f}"; R['EX134_EV'] = ", ".join(f"{e:.3f}" for e in ev4)
R['EX134_SDTAB'] = tab(["$`k`$", "$`x_k`$ (decimal)", "$`\\lVert g_k\\rVert`$"], [(r['k'], "(" + ", ".join(f"{float(v):.4f}" for v in r['x']) + ")", f"{float(sp.sqrt((r['g'].T*r['g'])[0])):.4f}") for r in sd4])
# figure: 2-D path SD vs CG + residual history
Q2d = np.array([[4., 1.], [1., 3.]]); b2d = np.array([1., 2.]); xs2 = np.linalg.solve(Q2d, b2d)
def hist_sd(Q, b, n):
    x = np.zeros(len(b)); H = [np.linalg.norm(Q @ x - b)]; P = [x.copy()]
    for _ in range(n): g = Q @ x - b; x = x - (g @ g)/(g @ Q @ g)*g; H.append(np.linalg.norm(Q @ x - b)); P.append(x.copy())
    return np.array(H), np.array(P)
def hist_cg(Q, b, n):
    x = np.zeros(len(b)); r = b - Q @ x; d = r.copy(); H = [np.linalg.norm(r)]; P = [x.copy()]
    for _ in range(n):
        if H[-1] < 1e-14: H.append(H[-1]); continue
        Qd = Q @ d; a = (r @ r)/(d @ Qd); x = x + a*d; rn = r - a*Qd; d = rn + (rn @ rn)/(r @ r)*d; r = rn; H.append(np.linalg.norm(r)); P.append(x.copy())
    return np.array(H), np.array(P)
Qb = np.array([[10., 0], [0, 1.]]); Rot = np.array([[math.cos(.5), -math.sin(.5)], [math.sin(.5), math.cos(.5)]]); Qr = Rot @ Qb @ Rot.T; br = np.array([2., 1.])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); Hs_, Ps_ = hist_sd(Qr, br, 14); Hc_, Pc_ = hist_cg(Qr, br, 2); xsr = np.linalg.solve(Qr, br)
Xg, Yg = np.meshgrid(np.linspace(-.4, 2.4, 300), np.linspace(-.6, 2.6, 300)); Zg = 0.5*(Qr[0, 0]*Xg**2 + 2*Qr[0, 1]*Xg*Yg + Qr[1, 1]*Yg**2) - br[0]*Xg - br[1]*Yg
lev = np.sort(0.5*np.array([(np.array(p) @ Qr @ np.array(p)) for p in [Ps_[0], Ps_[1], Ps_[2], Ps_[3], Ps_[5], Ps_[8]]]) - np.array([br @ p for p in [Ps_[0], Ps_[1], Ps_[2], Ps_[3], Ps_[5], Ps_[8]]]) + 1e-9)
ax[0].contour(Xg, Yg, Zg, np.unique(np.round(lev, 6)), colors=BLUE, linewidths=.8); ax[0].plot(Ps_[:, 0], Ps_[:, 1], "o-", color=ORANGE, ms=3, lw=1.1, label="steepest descent (14 steps shown)"); ax[0].plot(Pc_[:, 0], Pc_[:, 1], "s-", color=RED, lw=2, label="conjugate gradient (2 steps → exact)")
ax[0].scatter(*xsr, marker="*", s=170, color=GREEN, zorder=5); ax[0].legend(fontsize=8); ax[0].set_aspect("equal"); ax[0].set_title("n = 2: CG needs n = 2 steps"); ax[0].grid(False)
Hs3, _ = hist_sd(np.array(Q4, float), np.array(b4, float), 40); Hc3, _ = hist_cg(np.array(Q4, float), np.array(b4, float), 6)
ax[1].semilogy(range(len(Hs3)), Hs3, "o-", color=ORANGE, ms=3, label="steepest descent"); ax[1].semilogy(range(len(Hc3)), np.maximum(Hc3, 1e-16), "s-", color=RED, label="conjugate gradient (exact in 3 steps)"); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("‖b − Qx‖"); ax[1].legend(fontsize=8); ax[1].set_title("Example 13.4: the 3-mass spring chain")
fig.suptitle("Figure 13.4 — conjugate directions: n steps for an n-variable quadratic"); save("fig13_cg.png")

# =============================================================== Ex 13.5  Lagrange multipliers
lam = sp.symbols('lam'); xs_l = sp.solve([2*X1 - lam, 4*X2 - lam, 8*sp.Symbol('x3') - lam], [X1, X2, sp.Symbol('x3')], dict=True)[0]
x3 = sp.Symbol('x3'); lam_v = sp.solve(sum(xs_l.values()) - 10, lam)[0]; xv = [xs_l[X1].subs(lam, lam_v), xs_l[X2].subs(lam, lam_v), xs_l[x3].subs(lam, lam_v)]
fv = sum(c*v**2 for c, v in zip((1, 2, 4), xv)); R['EX135_LAM'] = fr(lam_v); R['EX135_X'] = vec(xv); R['EX135_F'] = fr(fv); R['EX135_FD'] = f"{float(fv):.4f}"
fstar = lambda b: float(b**2/1.75); R['EX135_F11'] = f"{fstar(11):.4f}"; R['EX135_DIFF'] = f"{fstar(11)-fstar(10):.4f}"; R['EX135_LAMD'] = f"{float(lam_v):.4f}"; R['EX135_F101'] = f"{fstar(10.01)-fstar(10):.5f}"
rr = minimize(lambda v: v[0]**2 + 2*v[1]**2 + 4*v[2]**2, [3, 3, 4], constraints=[dict(type="eq", fun=lambda v: sum(v) - 10)]); R['EX135_SCIPY'] = f"{np.round(rr.x, 4).tolist()} → {rr.fun:.4f}"
# (b) nonlinear equality
sol_b = [(1, 1, sp.Rational(1, 2)), (-1, -1, -sp.Rational(1, 2))]; rows = []
for a, b, l in sol_b:
    HL = -2*l*np.eye(2); cl, ev = classify(HL); rows.append((f"$`({a},{b})`$", f"$`\\lambda={fr(l)}`$", f"$`f={a+b}`$", f"$`\\nabla^2L=-2\\lambda I=\\mathrm{{diag}}({-2*float(l):g},{-2*float(l):g})`$", cl.replace("strict local minimum", "min on the circle").replace("strict local maximum", "max on the circle")))
R['EX135B_TAB'] = tab(["Candidate", "Multiplier", "Value", "Hessian of the Lagrangian", "Verdict"], rows)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6)); th = np.linspace(0, 2*np.pi, 300); ax[0].plot(np.sqrt(2)*np.cos(th), np.sqrt(2)*np.sin(th), color=BLUE, lw=2, label="constraint $x_1^2+x_2^2=2$")
xx = np.linspace(-2.2, 2.2, 10)
for c_ in (-2, -1, 0, 1, 2): ax[0].plot(xx, c_ - xx, color=ORANGE, ls=":" if abs(c_) < 2 else "-", lw=1)
ax[0].scatter([-1], [-1], color=GREEN, s=110, zorder=4, label="min (−1,−1), f=−2"); ax[0].scatter([1], [1], color=RED, s=110, zorder=4, label="max (1,1), f=2")
arrow(ax[0], (-1, -1), (-1.6, -1.6), GREEN); arrow(ax[0], (1, 1), (1.6, 1.6), RED); ax[0].text(-1.95, -1.25, "∇f ∥ ∇g", fontsize=8)
ax[0].set_xlim(-2.4, 2.4); ax[0].set_ylim(-2.4, 2.4); ax[0].set_aspect("equal"); ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_title("(b) Lagrange: ∇f is parallel to ∇g at the optimum"); ax[0].grid(False)
bb = np.linspace(0, 20, 200); ax[1].plot(bb, bb**2/1.75, color=BLUE, lw=2); bt = np.linspace(5, 15, 10); ax[1].plot(bt, 10**2/1.75 + float(lam_v)*(bt - 10), color=RED, ls="--", label=f"tangent of slope λ = {float(lam_v):.3f}"); ax[1].scatter([10], [100/1.75], color=RED, zorder=4)
ax[1].set_xlabel("right-hand side b  (x₁+x₂+x₃ = b)"); ax[1].set_ylabel("optimal value f*(b)"); ax[1].legend(fontsize=8); ax[1].set_title("(a) the multiplier is the slope of f*(b): shadow price")
fig.suptitle("Figure 13.5 — Lagrange multipliers"); save("fig13_lagrange.png")

# =============================================================== Ex 13.6  KKT by cases
H6 = [[2, 0], [0, 2]]; c6 = [-6, -4]; A6 = [[1, 1], [0, 1]]; b6 = [4, Rt(1, 2)]; cases, best = kkt_enumerate(H6, c6, A6, b6)
lab = lambda W: "none active" if not W else " & ".join(f"$`g_{i+1}`$" for i in W)
R['EX136_TAB'] = tab(["Active set", "Solve", "$`x`$", "$`\\mu`$", "Verdict"], [(lab(c['W']), {(): "$`\\nabla f=0`$", (0,): "$`\\nabla f+\\mu_1\\nabla g_1=0,\\ g_1=0`$", (1,): "$`\\nabla f+\\mu_2\\nabla g_2=0,\\ g_2=0`$", (0, 1): "$`g_1=g_2=0`$"}[c['W']], vec(c['x']), (vec(c['mu']) if len(c['mu']) else "–"), ("**" + c['status'] + "**" if c['status'] == "KKT point" else c['status'])) for c in cases])
R['EX136_X'] = vec(best['x']); R['EX136_MU'] = vec(best['mu']); fS = lambda x1, x2: (x1 - 3)**2 + (x2 - 2)**2; R['EX136_F'] = f"{fS(3, .5):.2f}"
fb = lambda b2: (b2 - 2)**2; R['EX136_DF'] = f"{fb(.51)-fb(.5):.5f}"
fig, ax = plt.subplots(figsize=(6.8, 5)); Xg, Yg = np.meshgrid(np.linspace(-.5, 5, 300), np.linspace(-1, 4, 300)); ax.contour(Xg, Yg, fS(Xg, Yg), [.5, 1.5, 2.25, 4, 6, 9], colors=BLUE, linewidths=.8)
xl = np.array([-.5, 5]); ax.fill_between(np.linspace(-.5, 5, 400), -1, np.minimum(4 - np.linspace(-.5, 5, 400), .5), color="#bfdbfe", alpha=.5, label="feasible region"); ax.plot(xl, 4 - xl, color=GREEN, label="$g_1$: $x_1+x_2\\leq4$"); ax.axhline(.5, color=PURPLE, label="$g_2$: $x_2\\leq0.5$")
ax.scatter([3], [2], color=GREY, zorder=4); ax.annotate("unconstrained min (3,2)", (3, 2), (3.2, 2.6), fontsize=8); ax.scatter([3], [.5], color=RED, s=110, zorder=5, label="KKT point (3, 0.5)")
arrow(ax, (3, .5), (3, 1.4), BLUE); ax.text(3.08, 1.05, "−∇f", color=BLUE, fontsize=8); arrow(ax, (3, .5), (3, -.1), PURPLE); ax.text(3.08, -.25, "∇g₂", color=PURPLE, fontsize=8)
ax.set_xlim(-.5, 5); ax.set_ylim(-1, 3.2); ax.legend(fontsize=7.5, loc="upper left"); ax.set_aspect("equal"); ax.grid(False); ax.set_title("Example 13.6: −∇f = μ₂∇g₂ with μ₂ = 3 ≥ 0"); save("fig13_kkt.png")

# =============================================================== Ex 13.7  penalty and barrier
rows = []
for mu_ in (1, 10, 100, 1000, 10000):
    x_ = mu_/(2 + 2*mu_); rows.append((mu_, f"({x_:.5f}, {x_:.5f})", f"{2*x_-1:+.5f}", f"{x_**2*2:.5f}", f"{-mu_*(2*x_-1):.5f}"))
R['EX137_PEN'] = tab(["$`\\mu`$", "$`x(\\mu)`$", "violation $`x_1+x_2-1`$", "$`f(x(\\mu))`$", "multiplier estimate $`-\\mu\\,(x_1+x_2-1)`$"], rows)
chk = minimize(lambda v: v[0]**2 + v[1]**2 + 50*(v[0] + v[1] - 1)**2, [0, 0]); R['EX137_CHK'] = f"({chk.x[0]:.5f}, {chk.x[1]:.5f})"; R['EX137_CHKF'] = f"{100/(2+200):.5f}"
rows = []
for t_ in (1, .3, .1, .03, .01, .001):
    x_ = (6 - math.sqrt(4 + 8*t_))/4; rows.append((t_, f"{x_:.5f}", f"{1-x_:.5f}", f"{(x_-2)**2:.5f}", f"{t_/(1-x_):.5f}"))
R['EX137_BAR'] = tab(["$`t`$", "$`x(t)`$", "slack $`1-x`$", "$`f(x(t))`$", "multiplier estimate $`t/(1-x)`$"], rows)
chk = minimize(lambda v: (v[0] - 2)**2 - .1*np.log(1 - v[0]), [0.5], bounds=[(-5, .9999999)]); R['EX137_BCHK'] = f"{chk.x[0]:.5f}"
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); ax[0].plot([0, 1], [1, 0], color=BLUE, lw=2, label="constraint $x_1+x_2=1$")
mus = np.logspace(-1, 4, 60); pts = mus/(2 + 2*mus); ax[0].plot(pts, pts, color=RED, lw=1, alpha=.5)
for m_, off in zip((1, 10, 100, 1000), ((.05, -.07), (.05, -.07), (-.25, .12), (.2, .2))): p_ = m_/(2 + 2*m_); ax[0].scatter([p_], [p_], s=50, zorder=4); ax[0].annotate(f"μ={m_}", (p_, p_), (p_ + off[0], p_ + off[1]), fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY, lw=.6))
ax[0].scatter([.5], [.5], marker="*", s=160, color=GREEN, zorder=5, label="constrained optimum (0.5,0.5)"); ax[0].set_aspect("equal"); ax[0].legend(fontsize=8); ax[0].set_title("Quadratic penalty: approach from the infeasible side"); ax[0].set_xlim(-.05, 1); ax[0].set_ylim(-.05, 1); ax[0].grid(False)
xx = np.linspace(-.5, .999, 400)
for t_, c_ in ((1, GREY), (.3, ORANGE), (.1, RED)): yv = (xx - 2)**2 - t_*np.log(1 - xx); ax[1].plot(xx, yv, color=c_, label=f"t = {t_}"); xm = (6 - math.sqrt(4 + 8*t_))/4; ax[1].scatter([xm], [(xm - 2)**2 - t_*math.log(1 - xm)], color=c_, zorder=4)
ax[1].axvline(1, color=BLUE, ls="--", label="boundary x = 1"); ax[1].set_ylim(0, 8); ax[1].set_xlabel("x"); ax[1].set_ylabel("$(x-2)^2-t\\ln(1-x)$"); ax[1].legend(fontsize=8); ax[1].set_title("Log barrier: minimiser stays inside and creeps to x = 1")
fig.suptitle("Figure 13.7 — penalty and barrier methods"); save("fig13_penalty.png")

# =============================================================== Ex 13.8  portfolio (convex QP, KKT)
import cvxpy as cp
names8 = ["Index fund", "Mid-cap fund", "Gold fund"]; mu8 = [Rt(11, 100), Rt(15, 100), Rt(7, 100)]; sd8 = [Rt(16, 100), Rt(25, 100), Rt(14, 100)]; C8 = [[1, Rt(7, 10), Rt(1, 10)], [Rt(7, 10), 1, Rt(1, 20)], [Rt(1, 10), Rt(1, 20), 1]]
S8 = sp.Matrix(3, 3, lambda i, j: sd8[i]*sd8[j]*C8[i][j]); S8n = np.array(S8.tolist(), float); mu8n = np.array([float(m) for m in mu8])
R['EX138_DATA'] = tab(["Fund", "Expected return $`\\mu_i`$", "Volatility $`\\sigma_i`$", "Correlation with index", "with mid-cap", "with gold"], [(names8[i], f"{float(mu8[i])*100:g} %", f"{float(sd8[i])*100:g} %", *[f"{float(C8[i][j]):g}" for j in range(3)]) for i in range(3)])
R['EX138_SIGMA'] = "\n".join(["```math", "\\Sigma=\\begin{pmatrix}" + "\\\\".join("&".join(f"{S8n[i,j]:.5f}" for j in range(3)) for i in range(3)) + "\\end{pmatrix}", "```"])
def solve_port(r):
    A = [[-mu8[0], -mu8[1], -mu8[2]], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]; b = [-r, 0, 0, 0]; cs, best = kkt_enumerate(2*S8, [0, 0, 0], A, b, E=[[1, 1, 1]], e=[1]); return cs, best
def cvx_port(r):
    w = cp.Variable(3); p = cp.Problem(cp.Minimize(cp.quad_form(w, S8n)), [w.sum() == 1, mu8n @ w >= r, w >= 0]); p.solve(); return w.value, p.value
scen = {}
for key, r in (("A", Rt(11, 100)), ("B", Rt(8, 100))):
    cs, best = solve_port(r); w = np.array([float(v) for v in best['x']]); wc, vc = cvx_port(float(r)); mu_ = [float(v) for v in best['mu']]
    cnt = {}
    for c in cs: k = ("KKT point" if c['status'] == "KKT point" else ("singular" if c['status'].startswith("singular") else ("infeasible" if c['status'].startswith("infeasible") else "negative multiplier"))); cnt[k] = cnt.get(k, 0) + 1
    scen[key] = dict(r=float(r), w=w, wc=wc, mu=mu_, lam=float(best['lam'][0]), var=float(w @ S8n @ w), ret=float(mu8n @ w), W=best['W'], cnt=cnt, n=len(cs), vc=vc)
    R[f'EX138_{key}_W'] = ", ".join(f"{v:.4f}" for v in w); R[f'EX138_{key}_SD'] = f"{math.sqrt(scen[key]['var'])*100:.2f}"; R[f'EX138_{key}_RET'] = f"{scen[key]['ret']*100:.3f}"; R[f'EX138_{key}_CVX'] = ", ".join(f"{v:.4f}" for v in wc)
    R[f'EX138_{key}_MU'] = ", ".join(f"{v:.5f}" for v in mu_); R[f'EX138_{key}_LAM'] = f"{scen[key]['lam']:.5f}"; R[f'EX138_{key}_CNT'] = f"{len(cs)} active sets examined: " + ", ".join(f"{v} {k}" for k, v in cnt.items())
    R[f'EX138_{key}_ACT'] = " & ".join(["return constraint" if i == 0 else f"$`w_{i}\\ge0`$ ({names8[i-1]})" for i in best['W']]) or "none (only the budget equation)"
    R[f'EX138_{key}_STAT'] = vec([sp.nsimplify(0)]) if False else ""
# multiplier meaning: dV/dr by finite difference
dr = 1e-4; v1 = cvx_port(.11 + dr)[1]; v0 = cvx_port(.11 - dr)[1]; R['EX138_DVDR'] = f"{(v1 - v0)/(2*dr):.4f}"; R['EX138_MURET'] = f"{scen['A']['mu'][0]:.4f}"
# KKT residual check scenario A
wA = scen['A']['w']; gradv = 2*S8n @ wA; resA = gradv + scen['A']['mu'][0]*(-mu8n) + scen['A']['lam']*np.ones(3); R['EX138_RES'] = f"{np.max(np.abs(resA)):.1e}"
sl = minimize(lambda w: w @ S8n @ w, [1/3]*3, constraints=[dict(type="eq", fun=lambda w: w.sum() - 1), dict(type="ineq", fun=lambda w: mu8n @ w - .11)], bounds=[(0, None)]*3, method="SLSQP"); R['EX138_SLSQP'] = ", ".join(f"{v:.4f}" for v in sl.x)
R['EX138_TABW'] = tab(["", "Index fund", "Mid-cap fund", "Gold fund", "Return", "Volatility", "Active set"], [(f"Target return ≥ {100*scen[k]['r']:g} %", *[f"{v:.2%}" for v in scen[k]['w']], f"{scen[k]['ret']*100:.2f} %", f"{math.sqrt(scen[k]['var'])*100:.2f} %", R[f'EX138_{k}_ACT']) for k in "AB"])
fr_r = np.linspace(.075, .15, 60); fr_s = []; fr_w = []
for r_ in fr_r: w_, v_ = cvx_port(r_); fr_s.append(math.sqrt(v_)); fr_w.append(w_)
fr_w = np.array(fr_w); fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); ax[0].plot(np.array(fr_s)*100, fr_r*100, color=BLUE, lw=2, label="efficient frontier (long-only)")
for i in range(3): ax[0].scatter(float(sd8[i])*100, float(mu8[i])*100, s=60, color=GREY, zorder=3); ax[0].annotate(names8[i], (float(sd8[i])*100, float(mu8[i])*100), (float(sd8[i])*100 + .4, float(mu8[i])*100 - .35), fontsize=8)
for k, c_ in (("A", RED), ("B", GREEN)): ax[0].scatter(math.sqrt(scen[k]['var'])*100, scen[k]['ret']*100, s=110, color=c_, zorder=4, label=f"Example 13.8: target {scen[k]['r']*100:g} %")
ax[0].set_xlabel("volatility σ (%)"); ax[0].set_ylabel("expected return (%)"); ax[0].legend(fontsize=8); ax[0].set_title("Risk–return trade-off")
ax[1].stackplot(fr_r*100, fr_w.T, labels=names8, colors=[BLUE, ORANGE, GREEN], alpha=.85); ax[1].set_xlabel("target return (%)"); ax[1].set_ylabel("portfolio weight"); ax[1].legend(fontsize=8, loc="center left"); ax[1].set_title("Weights change as constraints go active / inactive"); ax[1].set_xlim(7.5, 14.99)
fig.suptitle("Figure 13.8 — Example 13.8: minimum-variance portfolio as a convex QP"); save("fig13_portfolio.png")

# =============================================================== practice problems
# P13.1  f = x^3 + y^3 - 3xy
xs_, ys_ = sp.symbols('x y'); fp = xs_**3 + ys_**3 - 3*xs_*ys_; gp = [fp.diff(xs_), fp.diff(ys_)]; sols = sp.solve(gp, [xs_, ys_], dict=True); rows = []
for s in sols:
    if all(v.is_real for v in s.values()):
        Hm = sp.hessian(fp, (xs_, ys_)).subs(s); cl, ev = classify(np.array(Hm.tolist(), float)); rows.append((f"$`({s[xs_]},{s[ys_]})`$", f"$`\\begin{{pmatrix}}{Hm[0,0]}&{Hm[0,1]}\\\\{Hm[1,0]}&{Hm[1,1]}\\end{{pmatrix}}`$", ", ".join(f"{e:g}" for e in ev), cl, f"{fp.subs(s)}"))
R['P131_TAB'] = tab(["Point", "Hessian", "Eigenvalues", "Verdict", "$`f`$"], sorted(rows))
X, Y, Z = grid(lambda x, y: x**3 + y**3 - 3*x*y, (-1.6, 2), (-1.6, 2)); fig, ax = plt.subplots(figsize=(5.8, 4.8)); cs = ax.contour(X, Y, Z, np.arange(-1, 8, .6), cmap="viridis"); ax.contour(X, Y, Z, [0], colors="k", linewidths=1.6)
ax.scatter([1], [1], color=GREEN, s=100, zorder=4, label="local min (1,1), f=−1"); ax.scatter([0], [0], color=RED, s=100, marker="X", zorder=4, label="saddle (0,0), f=0"); ax.legend(fontsize=8); ax.grid(False); ax.set_title("P13.1  $f=x^3+y^3-3xy$ (black: f = 0, the folium)"); save("fig_p13_1.png")
# P13.2 definiteness table
rows = []
for nm, Qm in Qs.items():
    M_ = sp.Matrix(Qm); n_ = M_.shape[0]; minors = [M_[:k, :k].det() for k in range(1, n_ + 1)]; cl, ev = classify(np.array(Qm, float)); rows.append((nm, "$`\\begin{pmatrix}" + "\\\\".join("&".join(str(M_[i, j]) for j in range(n_)) for i in range(n_)) + "\\end{pmatrix}`$", ", ".join(str(m) for m in minors), ", ".join(f"{e:.3f}" for e in ev), cl))
R['P132_TAB'] = tab(["", "$`Q`$", "Leading principal minors", "Eigenvalues", "Verdict"], rows)
# P13.3 SD exact off-diagonal
sd3 = steepest_descent_quad([[2, 1], [1, 2]], [3, 0], [0, 0], 4); fs3 = Rt(-3)
R['P133_TAB'] = tab(["$`k`$", "$`x_k`$", "$`g_k=Qx_k-b`$", "$`\\alpha_k`$", "$`f(x_k)`$", "$`\\dfrac{f(x_k)-f^*}{f(x_{k-1})-f^*}`$"], [(r['k'], vec(r['x']), vec(r['g']), (fr(r['alpha']) if r['alpha'] is not None else "–"), fr(r['f']), "–" if r['k'] == 0 else fr((r['f'] - fs3)/(sd3[r['k']-1]['f'] - fs3))) for r in sd3])
P3 = sd_path_gen = None
def sd_path_b(Q, b, x0, n):
    Q = np.array(Q, float); b = np.array(b, float); x = np.array(x0, float); P = [x.copy()]
    for _ in range(n): g = Q @ x - b; x = x - (g @ g)/(g @ Q @ g)*g; P.append(x.copy())
    return np.array(P)
P = sd_path_b([[2, 1], [1, 2]], [3, 0], [0, 0], 12); X, Y = np.meshgrid(np.linspace(-.4, 2.6, 300), np.linspace(-1.5, .5, 300)); Zq = X**2 + X*Y + Y**2 - 3*X
fig, ax = plt.subplots(figsize=(6.2, 4.4)); ax.contour(X, Y, Zq, [-2.9, -2.7, -2.4, -2, -1.5, -.8, 0], colors=BLUE, linewidths=.8); ax.plot(P[:, 0], P[:, 1], "o-", color=RED, ms=4); ax.scatter([2], [-1], marker="*", s=170, color=GREEN, zorder=5); ax.annotate("x* = (2, −1)", (2, -1), (1.45, -1.3), fontsize=8)
ax.set_aspect("equal"); ax.grid(False); ax.set_title("P13.3  steepest descent: right-angle turns"); save("fig_p13_3.png")
# P13.4 Newton x - ln x
xk = .5; rows = []
for k in range(5): rows.append((k, f"{xk:.10f}", f"{1-xk:.3e}", f"{(1-xk)**2:.3e}")); xk = 2*xk - xk**2
R['P134_TAB'] = tab(["$`k`$", "$`x_k`$", "$`e_k=1-x_k`$", "$`e_k^2`$"], rows)
Hq = sp.Matrix([[2, 1], [1, 2]]); bq = sp.Matrix([3, 0]); xq0 = sp.Matrix([5, 5]); gq = Hq*xq0 - bq; xq1 = xq0 - Hq.inv()*gq; R['P134_G'] = vec(gq); R['P134_HINV'] = "$`\\tfrac13\\begin{pmatrix}2&-1\\\\-1&2\\end{pmatrix}`$"; R['P134_X1'] = vec(xq1); R['P134_STEP'] = vec(Hq.inv()*gq)
# P13.5 CG 2x2
cg5, x5 = cg_quad([[4, 1], [1, 3]], [1, 2], [0, 0]); R['P135_X'] = vec(x5)
R['P135_TAB'] = tab(["$`k`$", "$`x_k`$", "$`r_k`$", "$`d_k`$", "$`\\alpha_k`$", "$`x_{k+1}`$", "$`r_{k+1}`$", "$`\\beta_k`$"], [(r['k'], vec(r['x']), vec(r['r']), vec(r['d']), fr(r['alpha']), vec(r['xn']), vec(r['rn']), fr(r['beta'])) for r in cg5])
R['P135_CONJ'] = fr((cg5[0]['d'].T*sp.Matrix([[4, 1], [1, 3]])*cg5[1]['d'])[0]); _, R['P135_SDIT'] = sd_float(np.array([[4., 1], [1, 3]]), np.array([1., 2]), tol=1e-10)
Ps5 = sd_path_b([[4, 1], [1, 3]], [1, 2], [0, 0], 10); Pc5 = hist_cg(np.array([[4., 1], [1, 3]]), np.array([1., 2]), 2)[1]; X, Y = np.meshgrid(np.linspace(-.2, .6, 300), np.linspace(-.1, .9, 300)); Zq = 2*X**2 + X*Y + 1.5*Y**2 - X - 2*Y
fig, ax = plt.subplots(figsize=(6, 4.6)); ax.contour(X, Y, Zq, np.sort([float(x) for x in [-.95, -.9, -.8, -.6, -.4, -.2, 0]]), colors=BLUE, linewidths=.8); ax.plot(Ps5[:, 0], Ps5[:, 1], "o-", color=ORANGE, ms=3, label="steepest descent"); ax.plot(Pc5[:, 0], Pc5[:, 1], "s-", color=RED, lw=2, label="CG: 2 steps"); ax.scatter([1/11*1], [7/11], marker="*", s=170, color=GREEN, zorder=5); ax.legend(fontsize=8); ax.grid(False); ax.set_title("P13.5  CG finishes in n = 2 steps"); save("fig_p13_5.png")
# P13.6 Lagrange: max xy s.t. 2x+3y=12
xl_, yl_, ll_ = sp.symbols('x y l'); s6 = sp.solve([yl_ - 2*ll_, xl_ - 3*ll_, 2*xl_ + 3*yl_ - 12], [xl_, yl_, ll_], dict=True)[0]; R['P136_SOL'] = f"x = {s6[xl_]}, y = {s6[yl_]}, λ = {s6[ll_]}, xy = {s6[xl_]*s6[yl_]}"
fb6 = lambda b: b**2/24; R['P136_DB'] = f"{fb6(12.1)-fb6(12):.5f}"
fig, ax = plt.subplots(figsize=(5.8, 4.5)); xx = np.linspace(.2, 6, 300); ax.plot(xx, (12 - 2*xx)/3, color=BLUE, lw=2, label="budget $2x+3y=12$")
for c_ in (2, 4, 6, 9): ax.plot(xx, c_/xx, color=ORANGE, ls="-" if c_ == 6 else ":", lw=1.4 if c_ == 6 else 1)
ax.scatter([3], [2], color=RED, s=110, zorder=4, label="optimum (3,2), xy = 6"); arrow(ax, (3, 2), (3.6, 2.8)); ax.text(3.65, 2.8, "∇f=(2,3)", fontsize=8); ax.set_xlim(0, 6); ax.set_ylim(0, 5); ax.legend(fontsize=8); ax.set_title("P13.6  level curves xy = c touch the budget line"); save("fig_p13_6.png")
# P13.7 KKT cases
H7 = [[2, 0], [0, 2]]; c7 = [2, -6]; A7 = [[1, 1], [-1, 0], [0, -1]]; b7 = [Rt(5, 2), 0, 0]; cs7, best7 = kkt_enumerate(H7, c7, A7, b7)
R['P137_TAB'] = tab(["Active set", "$`x`$", "$`\\mu`$", "Verdict"], [(("none" if not c['W'] else " & ".join(f"$`g_{i+1}`$" for i in c['W'])), vec(c['x']) if c['x'] is not None else "–", vec(c['mu']) if c['mu'] is not None and len(c['mu']) else "–", ("**" + c['status'] + "**" if c['status'] == "KKT point" else c['status'])) for c in cs7])
R['P137_X'] = vec(best7['x']); R['P137_MU'] = vec(best7['mu']); R['P137_F'] = f"{float((best7['x'][0] + 1)**2 + (best7['x'][1] - 3)**2):.2f}"
fig, ax = plt.subplots(figsize=(6.2, 4.8)); Xg, Yg = np.meshgrid(np.linspace(-2, 3.4, 300), np.linspace(-.8, 4.2, 300)); ax.contour(Xg, Yg, (Xg + 1)**2 + (Yg - 3)**2, [1.25, 2, 4, 6, 9], colors=BLUE, linewidths=.8)
poly = Polygon([[0, 0], [2.5, 0], [0, 2.5]], color="#bfdbfe", alpha=.6, label="feasible triangle"); ax.add_patch(poly); ax.plot([-.5, 3], [3, -.5], color=GREEN, label="$g_1$: $x_1+x_2\\leq2.5$"); ax.axvline(0, color=PURPLE, label="$g_2$: $x_1\\geq0$"); ax.axhline(0, color=GREY, label="$g_3$: $x_2\\geq0$")
ax.scatter([-1], [3], color=GREY, zorder=4); ax.annotate("unconstrained (−1,3)", (-1, 3), (-1.9, 3.5), fontsize=8); ax.scatter([0], [2.5], color=RED, s=110, zorder=5, label="KKT point (0, 2.5)"); ax.set_aspect("equal"); ax.set_xlim(-2, 3.4); ax.set_ylim(-.8, 4.2); ax.legend(fontsize=7.5, loc="upper right"); ax.grid(False); ax.set_title("P13.7  two active constraints"); save("fig_p13_7.png")
# P13.8 LP KKT numeric check (furniture)
c8 = np.array([50., 40]); A8 = np.array([[2., 1], [1, 1], [1, 0]]); b8 = np.array([100., 80, 40]); r8 = linprog(-c8, A_ub=A8, b_ub=b8, method="highs"); mu_lp = -r8.ineqlin.marginals; slack = r8.slack; rc = c8 - A8.T @ mu_lp
R['P138_TAB'] = tab(["Constraint", "slack $`b_i-a_i^\\top x^*`$", "multiplier $`y_i`$ (= $`\\mu_i`$)", "product (must be 0)"], [(nm_, f"{s:g}", f"{m:g}", f"{s*m:g}") for nm_, s, m in zip(["carpentry $`2T+C\\le100`$", "finishing $`T+C\\le80`$", "demand $`T\\le40`$"], slack, mu_lp)])
R['P138_RC'] = ", ".join(f"{v:g}" for v in rc); R['P138_X'] = ", ".join(f"{v:g}" for v in r8.x)
fig, ax = plt.subplots(figsize=(6.2, 4.8)); V = feasible_polygon([(2, 1, 100), (1, 1, 80), (1, 0, 40)]) if 'feasible_polygon' in globals() else None
from generate_figures import feasible_polygon as fpoly
V = fpoly([(2, 1, 100), (1, 1, 80), (1, 0, 40)]); ax.add_patch(Polygon(V, color="#bfdbfe", alpha=.5)); T = np.linspace(0, 60, 100); ax.plot(T, 100 - 2*T, color=BLUE, label="carpentry (binding)"); ax.plot(T, 80 - T, color=GREEN, label="finishing (binding)"); ax.axvline(40, color=PURPLE, ls=":", label="demand (slack)")
ax.scatter([20], [60], color=RED, s=100, zorder=4); arrow(ax, (20, 60), (20 + 50*.28, 60 + 40*.28), RED); ax.text(36, 74, "∇z = (50,40)", color=RED, fontsize=8); arrow(ax, (20, 60), (20 + 2*3.2, 60 + 1*3.2), BLUE, 1.4); arrow(ax, (20, 60), (20 + 3.2, 60 + 3.2), GREEN, 1.4)
ax.text(33, 66, "a₁=(2,1)", color=BLUE, fontsize=8); ax.text(26, 69.5, "a₂=(1,1)", color=GREEN, fontsize=8); ax.set_xlim(0, 56); ax.set_ylim(0, 100); ax.legend(fontsize=8, loc="lower left"); ax.set_title("P13.8  ∇z lies in the cone of the binding normals: 10a₁+30a₂ = ∇z"); save("fig_p13_8.png")
# P13.10 experiment
qe = quad_experiment(); re_ = rosen_experiment()
R['P1310_Q'] = tab(["$`\\kappa`$", "SD iterations", "SD rate $`((\\kappa-1)/(\\kappa+1))^2`$", "CG iterations", "CG bound (theory)", "CG relative error"], [(f"{r['kappa']:,}", f"{r['sd']:,}", f"{r['sd_rate']:.4f}", r['cg'], r['cg_bound'], f"{r['cg_err']:.1e}") for r in qe])
R['P1310_R'] = tab(["Method", "Iterations", "$`\\lVert x-x^*\\rVert`$", "Time (s)"], [(k, f"{v[0]:,}", f"{v[1]:.1e}", f"{v[2]:.3f}") for k, v in re_.items()])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); kk_ = [r['kappa'] for r in qe]; ax[0].loglog(kk_, [r['sd'] for r in qe], "s-", color=ORANGE, label="steepest descent"); ax[0].loglog(kk_, [r['cg'] for r in qe], "o-", color=RED, label="conjugate gradient"); ax[0].loglog(kk_, [.25*np.sqrt(k)*np.log(2/1e-8)*0.5 for k in kk_], "--", color=GREY, label="∝ √κ"); ax[0].loglog(kk_, [.5*k for k in kk_], ":", color=GREY, label="∝ κ")
ax[0].set_xlabel("condition number κ"); ax[0].set_ylabel("iterations to ‖g‖ ≤ 1e−8‖b‖"); ax[0].legend(fontsize=8); ax[0].set_title("n = 100 quadratics: κ versus √κ")
ax[1].barh(list(re_.keys())[::-1], [re_[k][0] for k in list(re_.keys())[::-1]], color=[GREEN, BLUE, RED, ORANGE]); ax[1].set_xscale("log"); ax[1].set_xlabel("iterations (log scale)"); ax[1].set_title("Rosenbrock from (−1.2, 1)")
fig.suptitle("P13.10 experiment"); save("fig_p13_10.png")

# =============================================================== finishing: extra keys, asserts, cards, verified output, fill template
R['EX136_MU'] = "(0, 3)"
R['EX138_DSIGMA'] = f"{scen['A']['mu'][0]/(2*math.sqrt(scen['A']['var'])):.2f}"
R['EX135_LAMD'] = f"{float(lam_v):.4f}"
# assertions for numbers typed into the template prose
assert fr(lam_v) == "80/7" and vec(xv) == "(40/7, 20/7, 10/7)" and fr(fv) == "400/7"
assert vec(cg[-1]['xn']) == "(4/5, 8/5, 2/5)" and [fr(c['alpha']) for c in cg] == ["1/2", "1/2", "2/5"]
assert vec(npath[1].tolist() and sp.Matrix([sp.Rational(2, 3), sp.Rational(1, 3)])) == "(2/3, 1/3)" and abs(npath[1][0] - 2/3) < 1e-12 and abs(npath[1][1] - 1/3) < 1e-12
assert R['EX132_G1'] == "(20/3, -20/3)" and R['EX132_DOT'] == "0" and R['EX133_DETSTAR'] == "0.0"
assert R['EX136_X'] == "(3, 1/2)" and abs(scen['A']['mu'][0] - .5766) < 1e-3 and abs(float(R['EX138_DVDR']) - .5766) < 1e-3
assert R['P135_X'] == "(1/11, 7/11)" and sd3[1]['x'][0] == sp.Rational(3, 2) and vec(best7['x']) == "(0, 5/2)" and vec(best7['mu']) == "(1, 3)"
import handwritten_cards, subprocess
handwritten_cards.all_cards(OUT)
R['VERIFIED'] = subprocess.run([sys.executable, '/home/claude/wiki/code/ch13_examples.py'], capture_output=True, text=True, cwd='/home/claude/wiki/code').stdout.strip()
tpl = open('/home/claude/new/ch13_template.md').read()
for k, v in R.items(): tpl = tpl.replace("{{" + k + "}}", str(v))
print("unfilled:", re.findall(r"\{\{(\w+)\}\}", tpl)); open('/home/claude/wiki/Ch13-Nonlinear-Optimisation.md', 'w').write(tpl)
for k in ['EX133_NIT', 'EX133_GIT', 'EX134_SDIT', 'EX134_KAPPA', 'EX135_LAMD', 'EX135_F101', 'EX135_DIFF', 'EX136_DF', 'EX138_A_CNT', 'EX138_B_CNT', 'EX138_DSIGMA', 'EX138_B_RET', 'EX138_B_MU', 'P135_SDIT']: print(k, ":", R[k])
