# Option pricing: Black-Scholes, binomial tree and Monte Carlo

Three ways to price the same option, compared against each other, plus the cases where
only Monte Carlo works.

```
pricing.py       pricing library (closed form, CRR tree, Monte Carlo, Greeks, implied vol)
experiments.py   runs every experiment  ->  figures/ + outputs/
```

```bash
pip install numpy scipy pandas matplotlib
python experiments.py
```

**Model.** Non-dividend-paying stock following a geometric Brownian motion under the
risk-neutral measure, `dS = r S dt + sigma S dW`.
**Base case:** S0 = 100, K = 100, T = 1 year, r = 3%, sigma = 20%.

## 1. Three methods, one price

| Method | Call price | Std. error |
|---|---|---|
| Black-Scholes closed form | 9.4134 | – |
| CRR binomial tree, 500 steps | 9.4094 | – |
| Monte Carlo, 500,000 paths | 9.4140 | 0.0200 |
| Monte Carlo + control variate, 500,000 paths | 9.4181 | 0.0082 |

Put-call parity holds to machine precision (`C - P - (S0 - K e^{-rT}) = 0`).

## 2. Binomial tree (Cox-Ross-Rubinstein)

- Backward induction under the risk-neutral probability `p = (e^{r dt} - d) / (u - d)`.
- Converges to Black-Scholes with the typical odd/even oscillation; error 0.004 at 500 steps
  (`figures/01_crr_convergence.png`).
- **American options:** at each node, value = max(continuation, immediate exercise).
  - American put > European put, and the early-exercise premium grows as the put goes deeper
    in the money: 0.29 at K = 100, 1.39 at K = 120 (`figures/02_american_put_premium.png`).
  - American call = European call (difference 0): without dividends it is never optimal to
    exercise a call early. The code recovers this known result.

## 3. Monte Carlo and variance reduction

- Estimates come with a **95% confidence interval**; the standard error falls as `1/sqrt(N)`
  (`figures/03_mc_convergence.png`).
- **Antithetic variates** (pair `Z` with `-Z`): variance divided by **1.8**.
- **Control variate** (discounted terminal stock price, whose expectation `S0` is known
  exactly): variance divided by **5.9**, i.e. the same precision with about 6 times fewer paths.

## 4. Where Monte Carlo is actually needed: arithmetic Asian call

The payoff depends on the average price over 12 monthly dates, and there is no closed form.

- Control variate: the **geometric** Asian call, which does have a closed form (5.4353) and is
  almost perfectly correlated with the arithmetic one.
- Price **5.6321** with a standard error of **0.0005** at 200,000 paths.
- Variance divided by about **1,300** compared with plain Monte Carlo.

## 5. Greeks and implied volatility

- **Delta by Monte Carlo** with the pathwise estimator `1{S_T > K} S_T / S0`: matches the
  Black-Scholes delta within 0.0014 across spot prices 70–130 (`figures/04_delta.png`).
- **Implied volatility** by Newton-Raphson on sigma (vega as derivative): recovers the input
  volatility to within 1e-10 across strikes and volatility levels.

## Limits

- Constant volatility and interest rate: the model cannot produce a volatility smile.
- Monte Carlo for American options would need a regression method (Longstaff-Schwartz),
  not implemented here; the binomial tree is used instead.
