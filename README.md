# Pricing Deep Out-of-the-Money Options with Importance Sampling

The final project for my Statistical Computing course (STAT 428 at UIUC) showed me how effective **importance sampling** is for rare events compared with other simulation techniques. Here I put those techniques to work on a real finance problem: estimating the fair price of out-of-the-money options, which pay off only in rare scenarios, and comparing each method against the true price from Black–Scholes.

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

- Importance sampling's error stays between about 1.1% and 1.5% at every strike, while plain Monte Carlo's grows from 1.9% near the money to over 1,100% at K = 250.
- The variance reduction grows as the payoff gets rarer: about 2× at K = 105, 144× at K = 160, 3,700× at K = 200 and about 550,000× at K = 250. Plain Monte Carlo would need that many times more simulations to match importance sampling's accuracy.
- Antithetic sampling barely helps here. It pairs each draw $z$ with its mirror $-z$, which cancels noise when the payoff changes smoothly across typical outcomes. For a deep out-of-the-money option, almost every pair pays nothing on both sides, so there's nothing to cancel.

![Coverage by strike](figures/coverage_by_strike.png)

- At K = 250, 95% of plain Monte Carlo runs got zero paying draws out of 10,000. Each of those runs reported a price of exactly \$0 with a standard error of \$0, so its "95% confidence interval" was [0, 0]. Overall, plain Monte Carlo's intervals contained the true price only 27% of the time at K = 225 and 5% at K = 250.
- Importance sampling's intervals contained the true price 93–97% of the time at every strike.

![Shift sweep](figures/shift_sweep.png)

- The error is smallest with the proposal centered near $z = 3.5$, slightly past $z_K \approx 3.42$. The payoff keeps growing beyond the strike, so the region contributing most to the price (payoff × probability) sits a little to the right of $z_K$. Shifting too far makes it worse again, as a few heavily down-weighted draws dominate.

## Takeaways

The rarer the event, the more importance sampling pays off: its accuracy stays nearly constant while plain Monte Carlo's collapses. The dangerous part isn't just plain Monte Carlo's noise. On rare payoffs it can report a confident, precise answer that's completely wrong, which matters anywhere simulation is used to price or measure tail risk, from exotic options to risk reports.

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

The estimator design follows `midwayMC`, the R package for Monte Carlo integration that I wrote with Luna Yang for that STAT 428 final project.
