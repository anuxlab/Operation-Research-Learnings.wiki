"""Queueing toolkit: exact formulas (M/M/1, M/M/1/K, M/M/c, Erlang B/C, machine interference, Pollaczek-Khinchine), a generic birth-death solver and event simulations."""
import math, heapq, numpy as np

def mm1(lam, mu):
    r = lam/mu; assert r < 1
    return dict(rho=r, P0=1-r, L=r/(1-r), Lq=r*r/(1-r), W=1/(mu-lam), Wq=r/(mu-lam))

def birth_death(birth, death, n_max):
    """Steady-state probabilities of a birth-death chain: birth(n) = rate n->n+1, death(n) = rate n->n-1 (n>=1)."""
    w = [1.0]
    for n in range(1, n_max+1): w.append(w[-1]*birth(n-1)/death(n))
    w = np.array(w); return w/w.sum()

def erlang_c(c, a):
    rho = a/c; s = sum(a**k/math.factorial(k) for k in range(c)); top = a**c/(math.factorial(c)*(1-rho)); return top/(s+top)

def erlang_b(c, a):
    b = 1.0
    for k in range(1, c+1): b = a*b/(k+a*b)
    return b

def mmc(lam, mu, c):
    a = lam/mu; rho = a/c; assert rho < 1; C = erlang_c(c, a); Lq = C*rho/(1-rho); Wq = Lq/lam
    return dict(a=a, rho=rho, C=C, Lq=Lq, Wq=Wq, W=Wq+1/mu, L=Lq+a)

def machine_interference(N, lam, mu, c):
    """Finite-source model: N machines, each breaks down at rate lam, c repairmen each repairing at rate mu."""
    p = birth_death(lambda n: (N-n)*lam, lambda n: min(n, c)*mu, N); n = np.arange(N+1)
    L = (n*p).sum(); busy = sum(min(k, c)*p[k] for k in range(N+1))/c
    return dict(p=p, L=L, running=N-L, avail=(N-L)/N, util=busy, Lq=sum(max(k-c, 0)*p[k] for k in range(N+1)), thr=(N-L)*lam)

def pk(lam, mean_s, cv2):
    rho = lam*mean_s; es2 = mean_s**2*(1+cv2); Wq = lam*es2/(2*(1-rho)); return dict(rho=rho, Wq=Wq, Lq=lam*Wq, W=Wq+mean_s, L=lam*(Wq+mean_s))

def sim_single(lam, sampler, n=400000, seed=1, warm=20000):
    """Lindley recursion; sampler(rng, n) returns service times. Returns mean wait in queue."""
    rng = np.random.default_rng(seed); A = rng.exponential(1/lam, n); S = sampler(rng, n); W = np.zeros(n)
    for i in range(1, n): W[i] = max(0.0, W[i-1]+S[i-1]-A[i])
    return W[warm:].mean(), W[warm:], S[warm:]

def sim_multi(lam, sampler, c, n=400000, seed=1, warm=20000):
    rng = np.random.default_rng(seed); A = np.cumsum(rng.exponential(1/lam, n)); S = sampler(rng, n); free = [0.0]*c; heapq.heapify(free); W = np.empty(n)
    for i in range(n):
        f = heapq.heappop(free); st = max(A[i], f); W[i] = st-A[i]; heapq.heappush(free, st+S[i])
    return W[warm:].mean(), W[warm:], S[warm:]

def gillespie_machines(N, lam, mu, c, T=200000, seed=1):
    rng = np.random.default_rng(seed); n = 0; t = 0.0; time_in = np.zeros(N+1)
    while t < T:
        up = (N-n)*lam; down = min(n, c)*mu; tot = up+down; dt = rng.exponential(1/tot); time_in[n] += dt; t += dt
        n = n+1 if rng.random() < up/tot else n-1
    return time_in/time_in.sum()
