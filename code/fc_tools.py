"""Forecasting tools for Chapter 18 (NumPy/SciPy; statsmodels only for cross-checks and SARIMA).
Every smoothing function returns one-step-ahead forecasts F[t] (made BEFORE seeing x[t]) and the final state, so accuracy can be computed honestly."""
import math, numpy as np
from scipy.optimize import minimize

SEAS = np.array([-80, -60, -20, 20, 60, 90, 100, 70, 30, -10, -60, -100.]); SEAS = SEAS - SEAS.mean()
def gen_series(n=84, seed=1, level=1000.0, trend=4.0, sigma=30.0, phi=0.0, amp=1.0):
    """monthly demand: level + trend*t + seasonal(12) + AR(1) noise. Returns y and the noise-free signal."""
    rng = np.random.default_rng(seed); e = rng.normal(0, sigma, n); u = np.zeros(n); u[0] = e[0]
    for t in range(1, n): u[t] = phi * u[t-1] + e[t]
    sig = level + trend * np.arange(n) + amp * SEAS[np.arange(n) % 12]; return sig + u, sig

# ------------------------------------------------------------------ simple methods
def moving_average(x, k): x = np.asarray(x, float); F = np.full(len(x), np.nan); [F.__setitem__(t, x[t-k:t].mean()) for t in range(k, len(x))]; return F, x[-k:].mean()
def ses(x, alpha, l0=None):
    x = np.asarray(x, float); l = x[0] if l0 is None else l0; F = np.empty(len(x))
    for t, v in enumerate(x): F[t] = l; l = alpha * v + (1 - alpha) * l
    return F, l
def holt(x, alpha, beta, l0=None, b0=None):
    x = np.asarray(x, float); l = x[0] if l0 is None else l0; b = (x[1] - x[0]) if b0 is None else b0; F = np.empty(len(x))
    for t, v in enumerate(x): F[t] = l + b; ln = alpha * v + (1 - alpha) * (l + b); b = beta * (ln - l) + (1 - beta) * b; l = ln
    return F, (l, b)
def hw_init(x, m):
    x = np.asarray(x, float); l0 = x[:m].mean(); b0 = (x[m:2*m].mean() - x[:m].mean()) / m; s0 = x[:m] - l0 - b0 * (np.arange(m) - (m - 1) / 2); return l0 - 0 * b0, b0, s0
def holt_winters(x, m, alpha, beta, gamma, init=None):
    """additive Holt-Winters. State BEFORE the first observation: (level, trend, seasonal[0..m-1]); F[t] = l + b + s[t mod m]."""
    x = np.asarray(x, float); l, b, s = init if init is not None else hw_init(x, m); s = np.array(s, float).copy(); F = np.empty(len(x))
    for t, v in enumerate(x):
        i = t % m; F[t] = l + b + s[i]; ln = alpha * (v - s[i]) + (1 - alpha) * (l + b); bn = beta * (ln - l) + (1 - beta) * b; s[i] = gamma * (v - l - b) + (1 - gamma) * s[i]; l, b = ln, bn
    return F, (l, b, s, len(x))
def hw_forecast(state, h, m=12): l, b, s, n = state; return np.array([l + k * b + s[(n + k - 1) % m] for k in range(1, h + 1)])
def fit_params(x, fn, k, starts=((.3, .1, .1), (.1, .05, .3), (.6, .2, .05), (.2, .01, .5))):
    """minimise the one-step SSE over k smoothing parameters in (0.001, 0.999); several starts"""
    x = np.asarray(x, float); best = None
    for s0 in starts:
        r = minimize(lambda p: float(np.sum((x - fn(x, *p)[0]) ** 2)), s0[:k], bounds=[(1e-3, .999)] * k, method="L-BFGS-B")
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun

# ------------------------------------------------------------------ AR(1) by ordinary least squares
def ar1_ols(x):
    x = np.asarray(x, float); y = x[1:]; z = x[:-1]; zc = z - z.mean(); phi = float((zc * (y - y.mean())).sum() / (zc ** 2).sum()); c = float(y.mean() - phi * z.mean()); res = y - c - phi * z
    return c, phi, float(res.var(ddof=2)), res

# ------------------------------------------------------------------ accuracy
def accuracy(actual, fc, scale=None):
    a = np.asarray(actual, float); f = np.asarray(fc, float); e = a - f; out = dict(bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(math.sqrt((e ** 2).mean())), mape=float(100 * np.mean(np.abs(e) / a)))
    if scale: out["mase"] = out["mae"] / scale
    return out
def tracking_signal(e): e = np.asarray(e, float); return np.cumsum(e) / np.maximum(np.abs(e).cumsum() / np.arange(1, len(e) + 1), 1e-12)
def mase_scale(train, m=1): x = np.asarray(train, float); return float(np.abs(x[m:] - x[:-m]).mean())

# ------------------------------------------------------------------ h-step forecasters with a common interface: f(history, H) -> array(H)
def fc_naive(y, H): return np.full(H, y[-1])
def fc_snaive(y, H, m=12): return np.array([y[len(y) - m + (k % m)] for k in range(H)])
def fc_ma(y, H, k=12): return np.full(H, np.mean(y[-k:]))
def fc_ses(y, H): (a,), _ = fit_params(y, lambda x, a: ses(x, a), 1); F, l = ses(y, a); return np.full(H, l)
def fc_holt(y, H): (a, b), _ = fit_params(y, lambda x, a, b: holt(x, a, b), 2); F, (l, bb) = holt(y, a, b); return np.array([l + k * bb for k in range(1, H + 1)])
def fc_hw(y, H, m=12): p, _ = fit_params(y, lambda x, a, b, g: holt_winters(x, m, a, b, g), 3); F, st = holt_winters(y, m, *p); return hw_forecast(st, H, m)
def fc_sarima(y, H):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings; warnings.filterwarnings("ignore"); r = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False); return np.asarray(r.forecast(H))
METHODS = {"naive": fc_naive, "seasonal naive": fc_snaive, "moving average (12)": fc_ma, "SES": fc_ses, "Holt": fc_holt, "Holt-Winters": fc_hw, "SARIMA(1,1,1)(0,1,1)12": fc_sarima}
def rolling_origin(y, fn, t0, H):
    """forecast H steps from every origin t0..n-H using only data before the origin. Returns error array (origins x H) = actual - forecast."""
    y = np.asarray(y, float); E = []
    for t in range(t0, len(y) - H + 1): E.append(y[t:t+H] - fn(y[:t], H))
    return np.array(E)

# ------------------------------------------------------------------ decision links
def newsvendor_normal(mu, sigma, price, cost, salvage):
    from scipy.stats import norm
    cu, co = price - cost, cost - salvage; cr = cu / (cu + co); z = float(norm.ppf(cr)); Q = mu + z * sigma; cost_exp = (cu + co) * sigma * float(norm.pdf(z)); return dict(cr=cr, z=z, Q=Q, exp_cost=cost_exp)
