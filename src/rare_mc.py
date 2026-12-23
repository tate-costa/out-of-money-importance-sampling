"""Monte Carlo estimators for rare-payoff option pricing: plain, antithetic and importance sampling.

The estimator interface follows the midwayMC R package (Costa & Yang, STAT 428):
each method returns one value per draw, and `summarize` turns those values into an
estimate, a standard error and a 95% confidence interval.
"""
from dataclasses import dataclass

import numpy as np
from scipy import stats

Z95 = stats.norm.ppf(0.975)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

@dataclass
class MCResult:
    estimate: float
    se: float
    lower: float
    upper: float
    n: int
    hits: int          # draws where the payoff / indicator was nonzero
    ess: float = np.nan  # effective sample size (importance sampling only)


def summarize(values, weights=None):
    """Estimate, standard error and 95% CI from per-draw values.

    `values` are the per-draw contributions (h(x) for plain MC, h(x) * w(x) for
    importance sampling). `weights`, if given, are only used for diagnostics.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    est = values.mean()
    se = values.std(ddof=1) / np.sqrt(n)
    ess = np.nan
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        ess = w.sum() ** 2 / np.sum(w ** 2)
    return MCResult(est, se, est - Z95 * se, est + Z95 * se, n, int(np.sum(values != 0)), ess)


def variance_reduction(se_plain, se_other):
    """How many times fewer draws `other` needs for the same accuracy as plain MC."""
    return (se_plain / se_other) ** 2


# ---------------------------------------------------------------------------
# Generic estimators (one draw per row; the target is a standard normal unless stated)
# ---------------------------------------------------------------------------

def plain_mc(h, n, rng, sampler=None):
    """Draw from the target and average h(x)."""
    x = sampler(n, rng) if sampler else rng.standard_normal(n)
    return summarize(h(x))


def antithetic_normal(h, n, rng):
    """Pair each draw z with -z and average h over the pair (standard normal target)."""
    z = rng.standard_normal(n // 2)
    return summarize(0.5 * (h(z) + h(-z)))


def importance(h, n, rng, sample_proposal, log_target, log_proposal):
    """Draw from a proposal g, reweight by f(x)/g(x), and average h(x) * w(x)."""
    x = sample_proposal(n, rng)
    w = np.exp(log_target(x) - log_proposal(x))
    return summarize(h(x) * w, weights=w)


def shifted_normal_is(h, n, rng, shift, scale=1.0):
    """Importance sampling for a standard normal target with an N(shift, scale^2) proposal.
    Shifting the mean toward the rare region is called exponential tilting."""
    return importance(
        h, n, rng,
        sample_proposal=lambda n, rng: shift + scale * rng.standard_normal(n),
        log_target=stats.norm.logpdf,
        log_proposal=lambda x: stats.norm.logpdf(x, loc=shift, scale=scale),
    )


# ---------------------------------------------------------------------------
# Part 1: European call under Black-Scholes
# ---------------------------------------------------------------------------

@dataclass
class Market:
    S0: float = 100.0    # stock price today
    r: float = 0.03      # risk-free rate
    sigma: float = 0.20  # annual volatility
    T: float = 1.0       # years to expiry


def bs_call(K, m: Market):
    """Exact Black-Scholes price of a European call."""
    d1 = (np.log(m.S0 / K) + (m.r + 0.5 * m.sigma ** 2) * m.T) / (m.sigma * np.sqrt(m.T))
    d2 = d1 - m.sigma * np.sqrt(m.T)
    return m.S0 * stats.norm.cdf(d1) - K * np.exp(-m.r * m.T) * stats.norm.cdf(d2)


def call_payoff(K, m: Market):
    """Discounted call payoff as a function of the standard normal shock z."""
    def h(z):
        ST = m.S0 * np.exp((m.r - 0.5 * m.sigma ** 2) * m.T + m.sigma * np.sqrt(m.T) * z)
        return np.exp(-m.r * m.T) * np.maximum(ST - K, 0.0)
    return h


def strike_z(K, m: Market):
    """The shock z at which the call starts paying off (S_T = K)."""
    return (np.log(K / m.S0) - (m.r - 0.5 * m.sigma ** 2) * m.T) / (m.sigma * np.sqrt(m.T))


# ---------------------------------------------------------------------------
# Repetition: run an estimator many times to check accuracy and CI coverage
# ---------------------------------------------------------------------------

def repeat(run_once, reps, seed=0):
    """Call run_once(rng) `reps` times with independent seeds; return a list of MCResults."""
    seeds = np.random.SeedSequence(seed).spawn(reps)
    return [run_once(np.random.default_rng(s)) for s in seeds]


def repetition_summary(results, truth):
    """Bias, spread, average reported SE, CI coverage and worst miss across repetitions."""
    est = np.array([r.estimate for r in results])
    se = np.array([r.se for r in results])
    covered = np.array([(r.lower <= truth <= r.upper) for r in results])
    return {
        "mean estimate": est.mean(),
        "relative bias (%)": 100 * (est.mean() - truth) / truth,
        "actual sd of estimates": est.std(ddof=1),
        "average reported SE": se.mean(),
        "CI coverage (%)": 100 * covered.mean(),
        "worst relative error (%)": 100 * np.max(np.abs(est - truth)) / truth,
    }
