"""Simulation tools for Chapter 17 (NumPy/SciPy only). Every function takes a numpy Generator or explicit sample arrays, so runs are reproducible
and common random numbers can be used by passing the SAME arrays to several system configurations."""
import heapq, math
from collections import deque
import numpy as np
from scipy import stats

# ------------------------------------------------------------------ Monte Carlo basics
def mc_ci(x, conf=0.95):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / math.sqrt(n); t = stats.t.ppf((1 + conf) / 2, n - 1); return m, se, (m - t * se, m + t * se)
def pi_hit_or_miss(n, rng):
    u = rng.random((n, 2)); hit = (u ** 2).sum(1) <= 1; return 4 * hit.mean(), 4 * hit.std(ddof=1) / math.sqrt(n)

# ------------------------------------------------------------------ discrete-event simulation of an M/G/c queue (FIFO)
def des_mmc(c, ia, sv, trace=False):
    """Next-event simulation. ia = interarrival times, sv = service times (arrays, same length n).
    Event list = heap of (time, sequence number, kind, customer). Returns waiting times in the queue (and, optionally, the event log)."""
    n = len(ia); t_arr = np.cumsum(ia); heap = [(t_arr[0], 0, "A", 0)]; seq = 1; busy = 0; q = deque(); wait = np.zeros(n); log = []; area_q = 0.0; last = 0.0; area_b = 0.0
    while heap:
        t, _, kind, i = heapq.heappop(heap)
        area_q += len(q) * (t - last); area_b += busy * (t - last); last = t                    # time-average statistics
        if kind == "A":
            if i + 1 < n: heapq.heappush(heap, (t_arr[i + 1], seq, "A", i + 1)); seq += 1
            if busy < c: busy += 1; heapq.heappush(heap, (t + sv[i], seq, "D", i)); seq += 1
            else: q.append(i)
        else:
            if q: j = q.popleft(); wait[j] = t - t_arr[j]; heapq.heappush(heap, (t + sv[j], seq, "D", j)); seq += 1
            else: busy -= 1
        if trace: log.append((float(t), kind, int(i), busy, len(q)))
    out = dict(wait=wait, avg_queue=area_q / last, utilisation=area_b / (c * last), end=last)
    if trace: out["log"] = log
    return out

def kw_waits(c, ia, sv):
    """Kiefer-Wolfowitz recursion: the next customer goes to the server that frees up first. Exactly the FIFO M/G/c waits, much faster."""
    t_arr = np.cumsum(ia); free = [0.0] * c; heapq.heapify(free); w = np.empty(len(ia))
    for i in range(len(ia)):
        f = heapq.heappop(free); s = f if f > t_arr[i] else t_arr[i]; w[i] = s - t_arr[i]; heapq.heappush(free, s + sv[i])
    return w

def erlang_c(c, a):
    s = sum(a ** k / math.factorial(k) for k in range(c)); top = a ** c / (math.factorial(c) * (1 - a / c)); return top / (s + top)
def mmc_theory(lam, mu, c):
    a = lam / mu; C = erlang_c(c, a); wq = C / (c * mu - lam); return dict(C=C, Wq=wq, Lq=lam * wq, rho=a / c, service_level=lambda t: 1 - C * math.exp(-(c * mu - lam) * t))

# ------------------------------------------------------------------ output analysis
def batch_means_ci(x, k=20, conf=0.95):
    x = np.asarray(x); m = len(x) // k; b = x[: m * k].reshape(k, m).mean(1); mean, se, ci = mc_ci(b, conf); return mean, se, ci
def replication_deletion_ci(runs, warm, conf=0.95):
    return mc_ci([np.mean(r[warm:]) for r in runs], conf)

# ------------------------------------------------------------------ input modelling
def fit_family(data, fam):
    data = np.asarray(data, float)
    if fam == "exponential": return (0.0, data.mean())
    if fam == "gamma": a, loc, sc = stats.gamma.fit(data, floc=0); return (a, sc)
    if fam == "lognormal": s, loc, sc = stats.lognorm.fit(data, floc=0); return (s, sc)
def cdf_family(fam, p): return {"exponential": lambda x: stats.expon.cdf(x, scale=p[1]), "gamma": lambda x: stats.gamma.cdf(x, p[0], scale=p[1]), "lognormal": lambda x: stats.lognorm.cdf(x, p[0], scale=p[1])}[fam]
def sample_family(fam, p, n, rng):
    if fam == "exponential": return rng.exponential(p[1], n)
    if fam == "gamma": return rng.gamma(p[0], p[1], n)
    return rng.lognormal(math.log(p[1]), p[0], n)
def loglik(data, fam, p):
    pdf = {"exponential": lambda x: stats.expon.logpdf(x, scale=p[1]), "gamma": lambda x: stats.gamma.logpdf(x, p[0], scale=p[1]), "lognormal": lambda x: stats.lognorm.logpdf(x, p[0], scale=p[1])}[fam]; return float(pdf(np.asarray(data)).sum())
def ks_stat(data, cdf): x = np.sort(data); n = len(x); F = cdf(x); return float(max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(0, n) / n)))
def ks_bootstrap_p(data, fam, B, rng):
    """Kolmogorov-Smirnov p-value with estimated parameters (parametric bootstrap = Lilliefors-type); the textbook KS table is NOT valid after fitting."""
    p = fit_family(data, fam); d0 = ks_stat(data, cdf_family(fam, p)); cnt = 0; n = len(data)
    for _ in range(B):
        s = sample_family(fam, p, n, rng); ps = fit_family(s, fam); cnt += ks_stat(s, cdf_family(fam, ps)) >= d0
    return d0, (cnt + 1) / (B + 1)

# ------------------------------------------------------------------ triangular distribution by inverse transform and a PERT network
def tri_inv(u, a, m, b):
    u = np.asarray(u); Fc = (m - a) / (b - a); return np.where(u < Fc, a + np.sqrt(u * (b - a) * (m - a)), b - np.sqrt((1 - u) * (b - a) * (b - m)))
