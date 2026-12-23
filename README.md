# Pricing Deep Out-of-the-Money Options with Importance Sampling

*Draft: fill in the bracketed parts after running the notebook.*

In my STAT 428 (Statistical Computing) final project, the clearest lesson was how much better **importance sampling** handles rare events than other simulation techniques. This project applies that lesson to a real finance problem: pricing options that only pay off in rare scenarios.

A call option with strike $K$ pays $\max(S_T - K, 0)$ at expiry, and its fair price is the discounted average payoff over all possible futures. When $K$ is far above today's stock price, almost every simulated future pays nothing, so plain Monte Carlo spends nearly all its effort on zeros. Banks price exotic options and run risk reports with Monte Carlo every day, so getting accurate answers with fewer simulations matters.

Under Black–Scholes the exact price is known, so every method is scored against the truth across hundreds of independent repetitions.

## How importance sampling works

Instead of drawing scenarios from the real distribution $f$, draw them from a proposal $g$ that lands in the paying region often, then reweight each draw so the average stays unbiased:

```math
\mathbb{E}_f[h(X)] = \mathbb{E}_g\!\left[h(X)\,\frac{f(X)}{g(X)}\right]
```

Here the proposal is a normal shifted toward $z_K$, the shock at which the stock reaches the strike.

![Where the draws land](figures/draws_where.png)

## Setup

A one-year call on a \$100 stock (3% risk-free rate, 20% volatility) at strikes from \$105 to \$250. Three methods, each run 300 times with 10,000 draws:

- **Plain Monte Carlo:** simulate from the real distribution.
- **Antithetic sampling:** pair each draw with its mirror image to cancel noise.
- **Importance sampling:** draw from the shifted proposal and reweight.

## Results

![Gain by strike](figures/gain_by_strike.png)

- [Importance sampling's error stays around X% at every strike, while plain Monte Carlo's grows from Y% to Z%.]
- [Variance reduction: from about 2× near the money to about N× at K = 250. In other words, plain Monte Carlo would need N times as many simulations to match.]
- [Antithetic sampling barely helps for rare payoffs, because ...]

![Coverage by strike](figures/coverage_by_strike.png)

- [Plain Monte Carlo's 95% intervals contain the true price only X% of the time at K = 225 and Y% at K = 250. With almost no paying draws, it reports a near-zero price with a near-zero standard error: confidently wrong.]
- [Importance sampling's intervals stay close to 95% at every strike.]

![Shift sweep](figures/shift_sweep.png)

- [The best proposal center is about z = N, slightly past z_K, because ...]

## Takeaways

[Two or three sentences: how the gain from importance sampling grows as the event gets rarer, why plain Monte Carlo's failure is dangerous (it looks precise), and where this matters in practice.]

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab        # run notebooks/01_options.ipynb
```

The notebook runs in under a minute. All randomness is seeded.

## Files

```
├── src/rare_mc.py           # estimators, Black-Scholes pricing, repetition checks
├── notebooks/01_options.ipynb
└── figures/                 # created by the notebook
```

The estimator design follows `midwayMC`, an R package for Monte Carlo integration that I wrote with Luna Yang for STAT 428 at UIUC.
