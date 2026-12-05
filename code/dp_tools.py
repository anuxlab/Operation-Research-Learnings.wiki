"""Dynamic-programming helpers with Markdown tables (deterministic, finite horizon)."""
import itertools, math
INF = float("inf")

def backward(stages, states, decisions, trans, ret, terminal, maximize=False):
    """stages: list of stage ids in forward order [1..N].  states[n]: list of states.  decisions(n,s): list of x.
    trans(n,s,x): next state (or None if infeasible).  ret(n,s,x): immediate return.  terminal(s): value after stage N.
    Returns f[n][s] and policy[n][s] (list of optimal x) plus table rows for printing."""
    f = {stages[-1]+1: {s: terminal(s) for s in states[stages[-1]+1]}}; pol = {}; tabs = {}
    better = (lambda a, b: a > b) if maximize else (lambda a, b: a < b)
    for n in reversed(stages):
        f[n] = {}; pol[n] = {}; tabs[n] = {}
        for s in states[n]:
            row = {}
            for x in decisions(n, s):
                t = trans(n, s, x)
                if t is None or t not in f[n+1]: continue
                row[x] = ret(n, s, x)+f[n+1][t]
            if not row: continue
            best = max(row.values()) if maximize else min(row.values()); f[n][s] = best; pol[n][s] = [x for x, v in row.items() if abs(v-best) < 1e-9]; tabs[n][s] = row
    return f, pol, tabs

def fmt(v):
    if v is None: return "–"
    if isinstance(v, float) and abs(v-round(v)) < 1e-9: return str(int(round(v)))
    if isinstance(v, float): return f"{v:.4g}"
    return str(v)

def md_stage(n, tabs, f, pol, xs, name_s="s", name_x="x", label=None):
    L = [f"**{label or 'Stage '+str(n)}**", "", f"| ${name_s}_{n}$ | " + " | ".join(f"{name_x}={x}" for x in xs) + f" | $f_{n}^*({name_s})$ | optimal {name_x} |", "|---|" + "---|"*len(xs) + "---|---|"]
    for s in tabs[n]:
        row = tabs[n][s]; L.append(f"| {s} | " + " | ".join((("**"+fmt(row[x])+"**") if (x in pol[n][s]) else fmt(row[x])) if x in row else "–" for x in xs) + f" | **{fmt(f[n][s])}** | {', '.join(str(x) for x in pol[n][s])} |")
    return "\n".join(L)

def recover(stages, s0, pol, trans):
    path = []; s = s0
    for n in stages:
        x = pol[n][s][0]; path.append((n, s, x)); s = trans(n, s, x)
    return path, s
