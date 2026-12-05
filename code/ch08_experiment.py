"""P8.8: knapsack by dynamic programming vs brute force; DP time vs capacity (pseudo-polynomial)."""
import time, itertools, numpy as np
rng = np.random.default_rng(8)
def dp(w, v, W):
    f = np.zeros(W+1, dtype=np.int64)
    for wi, vi in zip(w, v): f[wi:] = np.maximum(f[wi:], f[:W+1-wi]+vi)
    return int(f[W])
def brute(w, v, W):
    best = 0
    for mask in range(1 << len(w)):
        tw = tv = 0
        for i in range(len(w)):
            if mask >> i & 1: tw += w[i]; tv += v[i]
        if tw <= W and tv > best: best = tv
    return best
print("n  brute-force(s)  DP(s)  same?")
for n in (10, 14, 18, 20):
    w = rng.integers(5, 40, n).tolist(); v = rng.integers(10, 100, n).tolist(); W = sum(w)//2
    t0 = time.perf_counter(); b = brute(w, v, W); t1 = time.perf_counter(); d = dp(w, v, W); t2 = time.perf_counter()
    print(n, "%.4f" % (t1-t0), "%.6f" % (t2-t1), b == d)
print("DP time vs capacity (n = 200 items)")
w = rng.integers(5, 40, 200).tolist(); v = rng.integers(10, 100, 200).tolist()
for W in (1000, 10000, 100000, 1000000):
    t0 = time.perf_counter(); dp(w, v, W); print(W, "%.4f s" % (time.perf_counter()-t0))
