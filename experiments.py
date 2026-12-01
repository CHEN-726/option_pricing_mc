"""
Runs all experiments and writes figures/ and outputs/.

Base case (used everywhere unless stated): S0 = 100, K = 100, T = 1 year,
r = 3%, sigma = 20%.
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import (bs_price, bs_delta, implied_vol, crr_price, mc_european,
                     geometric_asian_call_exact, mc_asian_call, mc_delta_call)

os.makedirs("figures", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20
SEED = 42
summary = {}

# ---------------------------------------------------------------------------
# 1. Benchmark: Black-Scholes and put-call parity
# ---------------------------------------------------------------------------
call_bs = bs_price(S0, K, T, r, sigma, "call")
put_bs = bs_price(S0, K, T, r, sigma, "put")
parity_gap = call_bs - put_bs - (S0 - K * np.exp(-r * T))
summary["bs_call"] = round(call_bs, 4)
summary["bs_put"] = round(put_bs, 4)
summary["put_call_parity_gap"] = float(f"{parity_gap:.2e}")

# ---------------------------------------------------------------------------
# 2. Binomial tree converges to Black-Scholes
# ---------------------------------------------------------------------------
steps = np.arange(10, 501, 5)
crr = np.array([crr_price(S0, K, T, r, sigma, n, "call") for n in steps])
plt.figure(figsize=(7, 4))
plt.plot(steps, crr, lw=1, label="CRR binomial price")
plt.axhline(call_bs, color="crimson", ls="--", label=f"Black-Scholes = {call_bs:.4f}")
plt.xlabel("Number of time steps")
plt.ylabel("Call price")
plt.title("Binomial tree converges to Black-Scholes (odd/even oscillation)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/01_crr_convergence.png")
plt.close()
summary["crr_500_steps_error"] = float(f"{abs(crr_price(S0, K, T, r, sigma, 500) - call_bs):.2e}")

# ---------------------------------------------------------------------------
# 3. American put: early exercise premium
# ---------------------------------------------------------------------------
strikes = np.arange(80, 125, 5)
rows = []
for k in strikes:
    eu = crr_price(S0, k, T, r, sigma, 500, "put", american=False)
    am = crr_price(S0, k, T, r, sigma, 500, "put", american=True)
    rows.append({"strike": k, "european_put": eu, "american_put": am, "early_exercise_premium": am - eu})
am_df = pd.DataFrame(rows)
am_df.round(4).to_csv("outputs/american_put_premium.csv", index=False)
plt.figure(figsize=(7, 4))
plt.bar(am_df["strike"], am_df["early_exercise_premium"], width=3)
plt.xlabel("Strike")
plt.ylabel("American - European put")
plt.title("Early exercise premium grows as the put goes deeper in the money")
plt.tight_layout()
plt.savefig("figures/02_american_put_premium.png")
plt.close()
am_call = crr_price(S0, K, T, r, sigma, 500, "call", american=True)
summary["american_call_minus_european_call"] = float(f"{am_call - crr_price(S0, K, T, r, sigma, 500, 'call'):.2e}")

# ---------------------------------------------------------------------------
# 4. Monte Carlo: convergence and variance reduction
# ---------------------------------------------------------------------------
Ns = [1_000, 5_000, 10_000, 50_000, 100_000, 500_000]
conv = []
for N in Ns:
    for m in ["plain", "antithetic", "control"]:
        t0 = time.perf_counter()
        p, se = mc_european(S0, K, T, r, sigma, N, "call", m, seed=SEED)
        conv.append({"n_paths": N, "method": m, "price": p, "std_error": se,
                     "abs_error_vs_bs": abs(p - call_bs), "seconds": time.perf_counter() - t0})
conv_df = pd.DataFrame(conv)
conv_df.round(6).to_csv("outputs/mc_convergence.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for m, c in zip(["plain", "antithetic", "control"], ["tab:blue", "tab:orange", "tab:green"]):
    d = conv_df[conv_df.method == m]
    ax[0].errorbar(d.n_paths, d.price, yerr=1.96 * d.std_error, fmt="o-", capsize=3, color=c, label=m)
    ax[1].loglog(d.n_paths, d.std_error, "o-", color=c, label=m)
ax[0].axhline(call_bs, color="crimson", ls="--", label="Black-Scholes")
ax[0].set_xscale("log")
ax[0].set_xlabel("Number of paths")
ax[0].set_ylabel("Call price (95% CI)")
ax[0].set_title("Monte Carlo estimates with 95% confidence intervals")
ax[0].legend()
ref = conv_df[conv_df.method == "plain"].std_error.iloc[0] * np.sqrt(Ns[0] / np.array(Ns))
ax[1].loglog(Ns, ref, "k:", label=r"slope $-1/2$ ($1/\sqrt{N}$)")
ax[1].set_xlabel("Number of paths")
ax[1].set_ylabel("Standard error")
ax[1].set_title("Standard error falls as 1/sqrt(N)")
ax[1].legend()
plt.tight_layout()
plt.savefig("figures/03_mc_convergence.png")
plt.close()

# variance reduction factor at N = 100,000 (same budget of normal draws)
vr = {}
base_se = conv_df[(conv_df.method == "plain") & (conv_df.n_paths == 100_000)].std_error.iloc[0]
for m in ["antithetic", "control"]:
    se = conv_df[(conv_df.method == m) & (conv_df.n_paths == 100_000)].std_error.iloc[0]
    vr[m] = round((base_se / se) ** 2, 2)
summary["variance_reduction_factor_at_100k"] = vr

# ---------------------------------------------------------------------------
# 5. Path-dependent option: arithmetic Asian call (no closed form)
# ---------------------------------------------------------------------------
n_dates = 12
geo_exact = geometric_asian_call_exact(S0, K, T, r, sigma, n_dates)
asian_rows = []
for N in [10_000, 50_000, 200_000]:
    p0, se0 = mc_asian_call(S0, K, T, r, sigma, n_dates, N, control=False, seed=SEED)
    p1, se1 = mc_asian_call(S0, K, T, r, sigma, n_dates, N, control=True, seed=SEED)
    asian_rows.append({"n_paths": N, "plain_price": p0, "plain_se": se0,
                       "control_variate_price": p1, "control_variate_se": se1,
                       "variance_reduction_factor": (se0 / se1) ** 2})
asian_df = pd.DataFrame(asian_rows)
asian_df.round(6).to_csv("outputs/asian_call.csv", index=False)
summary["asian_call_price_200k_cv"] = round(asian_df.control_variate_price.iloc[-1], 4)
summary["asian_call_se_200k_cv"] = float(f"{asian_df.control_variate_se.iloc[-1]:.2e}")
summary["asian_variance_reduction_factor"] = round(asian_df.variance_reduction_factor.iloc[-1], 1)
summary["geometric_asian_exact"] = round(geo_exact, 4)

# ---------------------------------------------------------------------------
# 6. Greeks: Monte Carlo pathwise delta vs analytic delta across spot
# ---------------------------------------------------------------------------
spots = np.arange(70, 131, 5)
g = []
for s in spots:
    d_mc, d_se = mc_delta_call(s, K, T, r, sigma, 200_000, seed=SEED)
    g.append({"spot": s, "delta_bs": bs_delta(s, K, T, r, sigma), "delta_mc": d_mc, "delta_mc_se": d_se})
g_df = pd.DataFrame(g)
g_df.round(6).to_csv("outputs/delta_comparison.csv", index=False)
plt.figure(figsize=(7, 4))
plt.plot(g_df.spot, g_df.delta_bs, "-", label="Black-Scholes delta")
plt.errorbar(g_df.spot, g_df.delta_mc, yerr=1.96 * g_df.delta_mc_se, fmt="o", capsize=3, label="Monte Carlo pathwise delta")
plt.xlabel("Spot price")
plt.ylabel("Delta")
plt.title("Call delta: pathwise Monte Carlo estimator vs closed form")
plt.legend()
plt.tight_layout()
plt.savefig("figures/04_delta.png")
plt.close()
summary["max_abs_delta_error"] = float(f"{(g_df.delta_mc - g_df.delta_bs).abs().max():.2e}")

# ---------------------------------------------------------------------------
# 7. Implied volatility round trip
# ---------------------------------------------------------------------------
iv_rows = []
for k in np.arange(80, 121, 10):
    for true_sigma in [0.1, 0.2, 0.4]:
        price = bs_price(S0, k, T, r, true_sigma, "call")
        iv_rows.append({"strike": k, "true_sigma": true_sigma, "recovered_sigma": implied_vol(price, S0, k, T, r)})
iv_df = pd.DataFrame(iv_rows)
iv_df.to_csv("outputs/implied_vol_roundtrip.csv", index=False)
summary["implied_vol_max_error"] = float(f"{(iv_df.recovered_sigma - iv_df.true_sigma).abs().max():.2e}")

# ---------------------------------------------------------------------------
# 8. Final comparison table at the base case
# ---------------------------------------------------------------------------
p_plain, se_plain = mc_european(S0, K, T, r, sigma, 500_000, "call", "plain", seed=SEED)
p_cv, se_cv = mc_european(S0, K, T, r, sigma, 500_000, "call", "control", seed=SEED)
table = pd.DataFrame([
    {"method": "Black-Scholes (closed form)", "call_price": call_bs, "std_error": 0.0},
    {"method": "CRR binomial, 500 steps", "call_price": crr_price(S0, K, T, r, sigma, 500), "std_error": 0.0},
    {"method": "Monte Carlo plain, 500k paths", "call_price": p_plain, "std_error": se_plain},
    {"method": "Monte Carlo control variate, 500k paths", "call_price": p_cv, "std_error": se_cv},
])
table.round(5).to_csv("outputs/method_comparison.csv", index=False)

with open("outputs/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(table.round(5).to_string(index=False))
print(json.dumps(summary, indent=2))
