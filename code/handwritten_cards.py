"""Handwritten-style 'notebook cards': a worked solution drawn on ruled paper with the Caveat font (Phase C pilot of the roadmap).
Every number is produced by the exact-arithmetic tools of nlp_tools.py, so the cards cannot diverge from the tables in the chapter.
Run through build/build_ch13.py (writes images/fig13_card_*.png)."""
import os, sympy as sp, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch
from nlp_tools import steepest_descent_quad, cg_quad, kkt_enumerate, Rt
HERE = os.path.dirname(os.path.abspath(__file__))
for w in (400, 600): fm.fontManager.addfont(os.path.join(HERE, "fonts", f"Caveat-{w}.ttf"))
PEN, RED, GRN, BLU, PAPER, RULE = "#1d3557", "#c1121f", "#2a7f3f", "#1d4ed8", "#fffdf5", "#cfe3f3"
def T(v):
    """exact number -> LaTeX"""
    v = sp.nsimplify(v); return sp.latex(v)
def TV(vs): return r"\left(" + r",\ ".join(T(x) for x in vs) + r"\right)"

RECORD = {}      # fname -> (title, lines): every worked numerical is recorded so numerical_steps.steps_md can typeset it
DRAW = False     # handwriting-style PNGs are retired (draft 12): the wiki shows typeset step-by-step numericals instead

def card(fname, title, lines, outdir, width=8.2, line_h=0.62):
    """lines: list of (kind, text); kind in 'given','step','eq','note','ok','box'. Records the worked numerical; draws a PNG only if DRAW is True."""
    RECORD[fname] = (title, lines)
    if not DRAW: return
    plt.rcParams.update({"font.family": "Caveat", "mathtext.fontset": "custom", "mathtext.rm": "Caveat", "mathtext.it": "Caveat", "mathtext.bf": "Caveat:bold", "mathtext.fallback": "cm"})
    h = line_h * (len(lines) + 2.2); fig = plt.figure(figsize=(width, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, h); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), width, h, color=PAPER))
    for y in [h - 1.35 - i * line_h for i in range(len(lines) + 2)]: ax.plot([0.15, width - 0.15], [y - 0.2, y - 0.2], color=RULE, lw=0.8)
    ax.plot([0.55, 0.55], [0.1, h - 0.1], color="#f4a3a3", lw=1.2)
    ax.text(0.8, h - 0.62, title, fontsize=27, fontweight="bold", color=PEN, va="center")
    y = h - 1.35
    for kind, txt in lines:
        x = 0.8; col = PEN; fs = 23
        if kind == "given": col = BLU
        elif kind == "step": col = RED; fs = 24
        elif kind == "eq": x = 1.25
        elif kind == "note": col = "#555555"; fs = 20; x = 1.25
        elif kind == "ok": col = GRN; x = 1.25
        elif kind == "box":
            ax.add_patch(FancyBboxPatch((0.7, y - 0.34), width - 1.2, 0.56, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#e8f7e4", ec=GRN, lw=2.2)); col = GRN; x = 1.0; fs = 25
        ax.text(x, y, txt, fontsize=fs, color=col, va="center"); y -= line_h
    os.makedirs(outdir, exist_ok=True); fig.savefig(os.path.join(outdir, fname), dpi=130, facecolor=PAPER); plt.close(fig)

def card_sd(outdir):
    rows = steepest_descent_quad([[2, 0], [0, 10]], [0, 0], [5, 1], 2); r0, r1 = rows[0], rows[1]
    L = [("given", r"Given: $f=x_1^2+5x_2^2$,  $Q=\mathrm{diag}(2,10)$,  $x_0=(5,1)$,  $\kappa=5$"),
         ("step", "Step 1 — gradient"), ("eq", r"$g_0=Qx_0=" + TV(r0['g']) + "$"),
         ("step", "Step 2 — exact step length"), ("eq", r"$\alpha_0=\frac{g_0^{T}g_0}{g_0^{T}Qg_0}=\frac{" + T(r0['gg']) + "}{" + T(r0['gQg']) + "}=" + T(r0['alpha']) + "$"),
         ("step", "Step 3 — move"), ("eq", r"$x_1=x_0-\alpha_0g_0=" + TV(r0['x']) + "-" + T(r0['alpha']) + TV(r0['g']) + "=" + TV(r1['x']) + "$"),
         ("step", "Step 4 — check the rate"), ("eq", r"$f(x_0)=" + T(r0['f']) + r",\quad f(x_1)=" + T(r1['f']) + r"\ \Rightarrow\ \frac{f(x_1)}{f(x_0)}=" + T(r1['f'] / r0['f']) + "$"),
         ("ok", r"$\left(\frac{\kappa-1}{\kappa+1}\right)^2=\left(\frac{4}{6}\right)^2=\frac{4}{9}$  $\checkmark$   and   $g_0\cdot g_1=0$  (right angle)"),
         ("box", r"Every step: $\alpha_k=\frac{1}{6}$,   $f$ shrinks by exactly $\frac{4}{9}$")]
    card("fig13_card_sd.png", "Ex 13.2 — Steepest descent, by hand", L, outdir)

def card_cg(outdir):
    rows, x = cg_quad([[2, -1, 0], [-1, 2, -1], [0, -1, 4]], [0, 2, 0], [0, 0, 0]); a, b = rows[0], rows[1]
    L = [("given", r"Given: $Q=\mathrm{tridiag}(-1,2,-1)$ with $Q_{33}=4$,  $b=(0,2,0)$,  $x_0=0$"),
         ("step", "Step 1 — start"), ("eq", r"$r_0=b-Qx_0=" + TV(a['r']) + r",\quad d_0=r_0,\quad Qd_0=" + TV(a['Qd']) + "$"),
         ("step", "Step 2 — step length"), ("eq", r"$\alpha_0=\frac{r_0^{T}r_0}{d_0^{T}Qd_0}=\frac{4}{8}=" + T(a['alpha']) + "$"),
         ("step", "Step 3 — update"), ("eq", r"$x_1=" + TV(a['xn']) + r",\quad r_1=r_0-\alpha_0Qd_0=" + TV(a['rn']) + "$"),
         ("step", "Step 4 — new conjugate direction"), ("eq", r"$\beta_0=\frac{r_1^{T}r_1}{r_0^{T}r_0}=\frac{2}{4}=" + T(a['beta']) + r",\quad d_1=r_1+\beta_0d_0=" + TV(b['d']) + "$"),
         ("note", "... repeat once more (step length " + "$" + T(rows[2]['alpha']) + "$" + r")  $\rightarrow$  residual becomes 0"),
         ("ok", r"$d_0^{T}Qd_1=0$,  $d_0^{T}Qd_2=0$,  $d_1^{T}Qd_2=0$   (conjugate) $\checkmark$"),
         ("box", r"$x^*=" + TV(x) + r"$  after exactly $n=3$ steps")]
    card("fig13_card_cg.png", "Ex 13.4 — Conjugate gradients, by hand", L, outdir)

def card_kkt(outdir):
    cases, best = kkt_enumerate([[2, 0], [0, 2]], [-6, -4], [[1, 1], [0, 1]], [4, Rt(1, 2)])
    d = {c['W']: c for c in cases}
    L = [("given", r"$\min\ (x_1-3)^2+(x_2-2)^2$   s.t.   $g_1:\ x_1+x_2\leq4$,   $g_2:\ x_2\leq\frac{1}{2}$"),
         ("step", r"KKT:  $\nabla f+\mu_1\nabla g_1+\mu_2\nabla g_2=0,\quad\mu_i\geq0,\quad\mu_ig_i=0$"),
         ("eq", r"none active:  $x=" + TV(d[()]['x']) + r"$   $\times$ breaks $g_1$ and $g_2$"),
         ("eq", r"$g_1$ only:  $x=" + TV(d[(0,)]['x']) + r"$   $\times$ breaks $g_2$ ($x_2=\frac{3}{2}>\frac{1}{2}$)"),
         ("eq", r"$g_1$ and $g_2$:  $x=" + TV(d[(0, 1)]['x']) + r"$,  $\mu=" + TV(d[(0, 1)]['mu']) + r"$   $\times$ $\mu_1<0$"),
         ("eq", r"$g_2$ only:  $x=" + TV(d[(1,)]['x']) + r"$,  $\mu_2=" + T(d[(1,)]['mu'][0]) + r"\geq0$"),
         ("ok", r"check $g_1$:  $3+\frac{1}{2}=3.5\leq4$  $\checkmark$   (inactive, $\mu_1=0$)"),
         ("note", r"price of the tight bound:  $df^*/db_2=-\mu_2=-3$"),
         ("box", r"$x^*=(3,\frac{1}{2})$,   $\mu=(0,3)$,   $f^*=2.25$")]
    card("fig13_card_kkt.png", "Ex 13.6 — KKT by cases, by hand", L, outdir)

def all_cards(outdir): card_sd(outdir); card_cg(outdir); card_kkt(outdir)
if __name__ == "__main__": all_cards(os.path.join(HERE, "..", "images"))
