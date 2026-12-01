"""
Option pricing library: Black-Scholes closed form, Cox-Ross-Rubinstein binomial tree,
and Monte Carlo simulation with variance reduction.

All prices are for options on a non-dividend-paying stock following a geometric
Brownian motion under the risk-neutral measure:
    dS_t = r S_t dt + sigma S_t dW_t
"""
import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# 1. Black-Scholes closed form (benchmark)
# ---------------------------------------------------------------------------
def bs_price(S0, K, T, r, sigma, kind="call"):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def bs_delta(S0, K, T, r, sigma, kind="call"):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0


def bs_vega(S0, K, T, r, sigma):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S0 * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S0, K, T, r, kind="call", tol=1e-8, max_iter=100):
    """Newton-Raphson on sigma, using vega as the derivative."""
    sigma = 0.2
    for _ in range(max_iter):
        diff = bs_price(S0, K, T, r, sigma, kind) - price
        if abs(diff) < tol:
            return sigma
        sigma -= diff / bs_vega(S0, K, T, r, sigma)
    return sigma


# ---------------------------------------------------------------------------
# 2. Cox-Ross-Rubinstein binomial tree (European and American)
# ---------------------------------------------------------------------------
def crr_price(S0, K, T, r, sigma, n_steps, kind="call", american=False):
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)          # risk-neutral up probability
    disc = np.exp(-r * dt)

    j = np.arange(n_steps + 1)
    S = S0 * u**j * d**(n_steps - j)            # terminal stock prices
    V = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)

    for step in range(n_steps - 1, -1, -1):     # backward induction
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if american:
            S = S[1:] / u                        # stock prices at this step
            exercise = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)
            V = np.maximum(V, exercise)
    return V[0]


# ---------------------------------------------------------------------------
# 3. Monte Carlo for European options
# ---------------------------------------------------------------------------
def mc_european(S0, K, T, r, sigma, n_paths, kind="call", method="plain", seed=None):
    """Returns (price, standard error).

    method = "plain"      : standard estimator
             "antithetic" : pairs (Z, -Z)
             "control"    : control variate on the discounted terminal stock price,
                            whose expectation is known exactly (= S0)
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)

    def terminal(Z):
        return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    def payoff(ST):
        return np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)

    if method == "antithetic":
        Z = rng.standard_normal(n_paths // 2)
        Y = 0.5 * (payoff(terminal(Z)) + payoff(terminal(-Z))) * disc
    else:
        Z = rng.standard_normal(n_paths)
        ST = terminal(Z)
        Y = payoff(ST) * disc
        if method == "control":
            X = disc * ST                        # E[X] = S0 under Q
            b = np.cov(Y, X)[0, 1] / np.var(X)  # optimal coefficient
            Y = Y - b * (X - S0)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(len(Y))


# ---------------------------------------------------------------------------
# 4. Monte Carlo for a path-dependent option: arithmetic Asian call
#    (no closed form -> this is where Monte Carlo is actually needed)
# ---------------------------------------------------------------------------
def geometric_asian_call_exact(S0, K, T, r, sigma, n_dates):
    """Closed form for the discretely monitored geometric-average Asian call."""
    n = n_dates
    sigma_g = sigma * np.sqrt((n + 1) * (2 * n + 1) / (6 * n**2))
    mu_g = 0.5 * (r - 0.5 * sigma**2) * (n + 1) / n + 0.5 * sigma_g**2
    d1 = (np.log(S0 / K) + (mu_g + 0.5 * sigma_g**2) * T) / (sigma_g * np.sqrt(T))
    d2 = d1 - sigma_g * np.sqrt(T)
    return np.exp(-r * T) * (S0 * np.exp(mu_g * T) * norm.cdf(d1) - K * norm.cdf(d2))


def mc_asian_call(S0, K, T, r, sigma, n_dates, n_paths, control=True, seed=None):
    """Arithmetic-average Asian call; geometric Asian call used as control variate."""
    rng = np.random.default_rng(seed)
    dt = T / n_dates
    Z = rng.standard_normal((n_paths, n_dates))
    log_paths = np.log(S0) + np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z, axis=1)
    paths = np.exp(log_paths)
    disc = np.exp(-r * T)

    Y = disc * np.maximum(paths.mean(axis=1) - K, 0.0)
    if control:
        X = disc * np.maximum(np.exp(log_paths.mean(axis=1)) - K, 0.0)
        EX = geometric_asian_call_exact(S0, K, T, r, sigma, n_dates)
        b = np.cov(Y, X)[0, 1] / np.var(X)
        Y = Y - b * (X - EX)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(n_paths)


# ---------------------------------------------------------------------------
# 5. Monte Carlo delta (pathwise estimator)
# ---------------------------------------------------------------------------
def mc_delta_call(S0, K, T, r, sigma, n_paths, seed=None):
    """Pathwise derivative: dPayoff/dS0 = 1{S_T > K} * S_T / S0."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    D = np.exp(-r * T) * (ST > K) * ST / S0
    return D.mean(), D.std(ddof=1) / np.sqrt(n_paths)
