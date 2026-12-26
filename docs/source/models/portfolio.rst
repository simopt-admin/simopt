Portfolio
=========

See the :mod:`simopt.models.portfolio` module for API details.

Model: Portfolio Returns
------------------------

Description
^^^^^^^^^^^

An investor splits their wealth over :math:`n` assets and holds the portfolio for one month. Asset :math:`i` gets the
fraction :math:`w_i` of the wealth, the fractions sum to 1, and a negative fraction is a short sale. If :math:`R` is the
random vector of the assets' returns, the portfolio's return is :math:`w^T R` and its loss is :math:`L = -w^T R`.

The model returns the portfolio's return and a *tail loss* that measures the risk of large losses. The value at risk
(VaR) at confidence level :math:`\alpha` is the :math:`\alpha`-quantile of :math:`L`, and the conditional value at risk
(CVaR) is the mean of :math:`L` over the worst :math:`1 - \alpha` share of months. Rockafellar and Uryasev (2000) show
that

:math:`CVaR_\alpha(L) = \min_t E\left[t + \frac{\max(L - t, 0)}{1 - \alpha}\right]`,

and that the VaR is a minimizer. The tail loss is the quantity inside the expectation, so its mean is at least the CVaR
for any threshold :math:`t`.

Sources of Randomness
^^^^^^^^^^^^^^^^^^^^^

1. The vector of returns :math:`R` follows a multivariate normal distribution or a multivariate t distribution with the
   given mean and covariance.

Model Factors
^^^^^^^^^^^^^

Returns and losses are in percent per month.

* mean: Mean return of each asset.
    * Default: (0.86, 1.21, 1.00, 1.00, 1.30, 0.67, 1.08, 0.98, 0.87, 0.94)
* cov: Covariance matrix of the returns.
    * Default: a 10 x 10 matrix, see ``COV_RETURNS`` in :mod:`simopt.simulations.portfolio`
* distribution: Distribution of the returns, "normal" or "t".
    * Default: "normal"
* dof: Degrees of freedom, used only when distribution is "t". Must be above 2, so that the covariance exists.
    * Default: 5
* confidence: Confidence level :math:`\alpha` of the CVaR.
    * Default: 0.95
* weights: Weights of the first :math:`n - 1` assets. The last asset gets 1 minus their sum.
    * Default: (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
* loss_threshold: Threshold :math:`t` in the tail loss.
    * Default: 8

The default mean and covariance are the sample mean, rounded to 2 decimals, and the sample covariance (with divisor
:math:`T - 1`), rounded to 1 decimal, of the monthly value-weighted returns of the 10 industry portfolios in Kenneth R.
French's data library, from January 1995 to December 2024 (:math:`T = 360` months). The assets are, in order, the
industries NoDur, Durbl, Manuf, Enrgy, HiTec, Telcm, Shops, Hlth, Utils and Other. The file was created using the 202610
CRSP database.

Responses
^^^^^^^^^

* portfolio_return: The portfolio's return :math:`w^T R`.
* tail_loss: :math:`t + \max(-w^T R - t, 0) / (1 - \alpha)`.

References
^^^^^^^^^^

* Rockafellar, R.T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. Journal of Risk, 2(3), 21-41.
* Merton, R.C. (1972). An analytic derivation of the efficient portfolio frontier. Journal of Financial and Quantitative
  Analysis, 7(4), 1851-1872.
* French, K.R. Data library, 10 industry portfolios.
  `(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)`

Optimization Problem: Maximize Mean Return with Capped CVaR (PORTFOLIO-1)
-------------------------------------------------------------------------

Our goal is to choose the portfolio with the highest mean return among those whose CVaR is at most a cap :math:`b`.
Short selling is allowed.

Decision Variables
^^^^^^^^^^^^^^^^^^

* weights
* loss_threshold

The threshold is a decision variable so that the CVaR can be written as an expectation: some threshold satisfies the
constraint below if and only if the portfolio's CVaR is at most :math:`b`.

Objectives
^^^^^^^^^^

Maximize the mean return :math:`E[w^T R]`.

Constraints
^^^^^^^^^^^

1 stochastic constraint: :math:`E\left[t + \max(-w^T R - t, 0) / (1 - \alpha)\right] \le b`.

The weights sum to 1 because the last one is computed from the others. There are no deterministic constraints.

Problem Factors
^^^^^^^^^^^^^^^

* budget: Max # of replications for a solver to take.
    * Default: 10000
* cvar_cap: Largest allowed CVaR :math:`b` of the monthly loss, in percent.
    * Default: 10

Fixed Model Factors
^^^^^^^^^^^^^^^^^^^

None

Starting Solution
^^^^^^^^^^^^^^^^^

* weights: (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
* loss_threshold: 8

This solution is feasible.

Random Solutions
^^^^^^^^^^^^^^^^

* Each weight is :math:`1/n` plus a Normal(0, 0.1) variate (0.1 is the standard deviation).
* The threshold is Uniform(0, :math:`b`).

Optimal Solution
^^^^^^^^^^^^^^^^

Known in closed form, and computed from the factors. Let :math:`\mu` and :math:`\Sigma` be the mean and covariance of the
returns. For both distributions, a portfolio with mean return :math:`m` and standard deviation :math:`s` has

:math:`VaR_\alpha = q s - m` and :math:`CVaR_\alpha = c s - m`,

where :math:`q` and :math:`c` are the VaR and the CVaR of a loss with mean 0 and standard deviation 1. For the normal
distribution, :math:`q = \Phi^{-1}(\alpha)` and :math:`c = \phi(q) / (1 - \alpha)`. The smallest variance of a portfolio
with mean :math:`m` is (Merton, 1972)

:math:`s^2(m) = (C m^2 - 2 A m + B) / D`, with :math:`A = 1^T \Sigma^{-1} \mu`, :math:`B = \mu^T \Sigma^{-1} \mu`,
:math:`C = 1^T \Sigma^{-1} 1` and :math:`D = B C - A^2`.

So the cap can be met with mean :math:`m` if and only if :math:`c^2 s^2(m) \le (m + b)^2` and :math:`m + b \ge 0`. The
optimal mean is the larger root of this quadratic, the weights are those of the minimum variance portfolio with that
mean, and the threshold is its VaR.

With the default factors the optimal weights are approximately (0.250, 0.012, -0.194, 0.197, 0.604, -1.046, 0.830, 0.455,
0.326), with -0.433 in the last asset, and the threshold is approximately 7.663.

No optimal solution is reported when no portfolio meets the cap, when all assets have the same mean, or when the mean
return is unbounded (:math:`c^2 C \le D`, which means that taking on more risk always raises the mean return faster than
the CVaR).

Optimal Objective Function Value
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Approximately 1.5345 with the default factors.
