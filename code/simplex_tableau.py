"""Educational exact-arithmetic tableau simplex (and dual simplex) that prints Markdown tableaus.
Conventions: standard form  min c.x  s.t. A x = b, x >= 0 (internally).  For 'max' problems the
objective is negated internally; the displayed bottom row is always  cj - zj in the ORIGINAL sense
(max: optimal when all <= 0; min: optimal when all >= 0).
Big-M is supported through a sympy symbol M (entering/leaving decisions use M = 10**6).
"""
import sympy as sp
M = sp.Symbol("M")
BIG = 10**6

def fmt(v):
    v = sp.nsimplify(sp.simplify(v)); s = str(v).replace("*", "")
    return s

class Tableau:
    def __init__(self, A, b, c, names, basis, sense="min"):
        self.A = sp.Matrix(A); self.b = sp.Matrix(b); self.names = names
        self.sense = sense; self.c = sp.Matrix([(-1 if sense == "max" else 1)*sp.sympify(ci) for ci in c])
        self.basis = list(basis); m, n = self.A.shape
        # make basis columns unit vectors
        Bm = self.A[:, self.basis]; Binv = Bm.inv(); self.T = Binv*self.A; self.x = Binv*self.b
    def reduced(self):
        cb = sp.Matrix([self.c[j] for j in self.basis]); return [sp.expand(self.c[j] - (cb.T*self.T[:, j])[0]) for j in range(self.A.shape[1])]
    def z(self):
        cb = sp.Matrix([self.c[j] for j in self.basis]); return sp.expand((cb.T*self.x)[0])
    def md(self, title="", enter=None, leave=None):
        r = self.reduced(); z = self.z(); sg = -1 if self.sense == "max" else 1
        out = ["**"+title+"**", "", "| Basis | " + " | ".join(self.names) + " | RHS |", "|---|" + "---|"*len(self.names) + "---|"]
        for i, bj in enumerate(self.basis):
            out.append("| " + self.names[bj] + " | " + " | ".join(fmt(self.T[i, j]) for j in range(len(self.names))) + " | " + fmt(self.x[i]) + " |")
        lab = "cj−zj"
        out.append("| **" + lab + "** | " + " | ".join(fmt(sg*(-1 if self.sense=="max" else 1)*rj if False else (-rj if self.sense == "max" else rj)) for rj in r) + " | **" + ("Z=" if self.sense == "max" else "z=") + fmt(-z if self.sense == "max" else z) + "** |")
        return "\n".join(out)
    def val(self, e): return sp.N(e.subs(M, BIG)) if hasattr(e, "subs") else e
    def pick_entering(self, rule="dantzig"):
        r = self.reduced(); cand = [(self.val(r[j]), j) for j in range(len(r)) if j not in self.basis and self.val(r[j]) < -1e-9]
        if not cand: return None
        if rule == "bland": return min(j for _, j in cand)
        mn = min(v for v, _ in cand); return min(j for v, j in cand if v == mn)
    def ratio(self, k, rule="dantzig"):
        best = None
        for i in range(len(self.basis)):
            if self.T[i, k] > 0:
                q = self.x[i]/self.T[i, k]
                key = (q, self.basis[i]) if rule == "bland" else (q, i)
                if best is None or key < best[0]: best = (key, i)
        return None if best is None else best[1]
    def pivot(self, i, k):
        self.T[i, :] = self.T[i, :]/self.T[i, k]; self.x[i] = self.x[i]/ (1 if False else 1)
        # recompute using augmented matrix for clarity
    def pivot_aug(self, i, k):
        Aug = self.T.row_join(self.x); Aug[i, :] = Aug[i, :]/Aug[i, k]
        for r_ in range(Aug.shape[0]):
            if r_ != i: Aug[r_, :] = Aug[r_, :] - Aug[r_, k]*Aug[i, :]
        self.T = Aug[:, :-1]; self.x = Aug[:, -1]; self.basis[i] = k

def run(tab, rule="dantzig", log=None, maxit=50):
    log = log if log is not None else []; it = 0
    log.append(tab.md("Iteration 0"))
    while it < maxit:
        k = tab.pick_entering(rule)
        if k is None: log.append("*All reduced costs have the optimal sign → optimal.*"); break
        i = tab.ratio(k, rule)
        if i is None: log.append("*Unbounded: no positive entry in the entering column.*"); break
        rat = [ (fmt(tab.x[r_]/tab.T[r_, k]) if tab.T[r_, k] > 0 else "–") for r_ in range(len(tab.basis))]
        log.append(f"*Entering **{tab.names[k]}**; ratios (RHS ÷ column) = {rat}; leaving **{tab.names[tab.basis[i]]}**.*")
        tab.pivot_aug(i, k); it += 1; log.append(tab.md(f"Iteration {it}"))
    return log

def run_dual(tab, log=None, maxit=50):
    """Dual simplex: requires dual feasibility (all reduced costs >= 0 in internal min form)."""
    log = log if log is not None else []; it = 0; log.append(tab.md("Iteration 0"))
    while it < maxit:
        neg = [(tab.x[i], i) for i in range(len(tab.basis)) if tab.x[i] < 0]
        if not neg: log.append("*All RHS values ≥ 0 → primal feasible and dual feasible → optimal.*"); break
        _, i = min(neg); r = tab.reduced()
        cand = [(r[j]/(-tab.T[i, j]), j) for j in range(len(r)) if tab.T[i, j] < 0 and j not in tab.basis]
        if not cand: log.append("*Row has no negative entry → primal infeasible.*"); break
        q, k = min(cand)
        log.append(f"*Leaving row **{tab.names[tab.basis[i]]}** (RHS {fmt(tab.x[i])}); ratios |cj−zj|/|a_rj| = " + ", ".join(f"{tab.names[j]}: {fmt(v)}" for v, j in cand) + f"; entering **{tab.names[k]}**.*")
        tab.pivot_aug(i, k); it += 1; log.append(tab.md(f"Iteration {it}"))
    return log
