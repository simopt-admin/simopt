"""Tests for the portfolio problem, whose optimal solution is known in closed form."""

import cvxpy as cp
import numpy as np
import pytest
from scipy import stats

from mrg32k3a.mrg32k3a import MRG32k3a
from simopt.models.portfolio import Portfolio, PortfolioMaxReturn

DISTRIBUTIONS = [
    {"distribution": "normal"},
    {"distribution": "t", "dof": 5.0},
]
THREE_ASSETS = {
    "mean": [0.5, 0.8, 1.2],
    "cov": [[9.0, 3.0, 2.0], [3.0, 16.0, 6.0], [2.0, 6.0, 25.0]],
    "weights": [0.3, 0.3],
}


def _cvar_factor(factors):
    """CVaR of a return with mean 0 and standard deviation 1, by numerical integration."""
    if factors["distribution"] == "t":
        dist = stats.t(factors["dof"], scale=np.sqrt((factors["dof"] - 2) / factors["dof"]))
    else:
        dist = stats.norm()
    alpha = factors["confidence"]
    return dist.expect(lambda z: z, lb=dist.ppf(alpha)) / (1 - alpha)


def _optimal_solution(problem):
    solution = problem.optimal_solution
    assert solution is not None
    return solution


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
@pytest.mark.parametrize("model_factors", [{}, THREE_ASSETS])
@pytest.mark.parametrize("confidence", [0.9, 0.95])
def test_optimum_matches_a_direct_solve(model_factors, distribution, confidence):
    model_factors = {**model_factors, **distribution, "confidence": confidence}
    n_assets = len(Portfolio(model_factors).factors["mean"])
    problem = PortfolioMaxReturn(
        fixed_factors={"initial_solution": (1 / n_assets,) * (n_assets - 1) + (8.0,)},
        model_fixed_factors=model_factors,
    )
    factors = problem.model.factors
    mean, cov = np.array(factors["mean"]), np.array(factors["cov"])

    w = cp.Variable(n_assets)
    risk = _cvar_factor(factors) * cp.norm(np.linalg.cholesky(cov).T @ w)
    direct = cp.Problem(
        cp.Maximize(mean @ w), [cp.sum(w) == 1, risk - mean @ w <= problem.factors["cvar_cap"]]
    )
    direct.solve(solver=cp.CLARABEL)

    assert problem.optimal_value == pytest.approx(direct.value, abs=1e-5)
    solution = _optimal_solution(problem)
    assert len(solution) == problem.dim
    np.testing.assert_allclose(solution[:-1], np.asarray(w.value)[:-1], atol=1e-3)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_simulation_agrees_with_the_optimum(distribution):
    """At the optimum, the mean return is the optimal value and the CVaR cap binds."""
    problem = PortfolioMaxReturn(model_fixed_factors=distribution)
    solution = _optimal_solution(problem)
    rngs = [MRG32k3a(s_ss_sss_index=[1, 0, 0])]
    n_reps = 20000
    samples = np.empty((n_reps, 2))
    for i in range(n_reps):
        out = problem.optimization_problem.run_replication(solution, rngs)
        samples[i] = out.objective, out.stochastic_constraints[0].value
    means = samples.mean(axis=0)
    standard_errors = samples.std(axis=0, ddof=1) / np.sqrt(n_reps)
    assert abs(means[0] - problem.optimal_value) < 4 * standard_errors[0]
    assert abs(means[1]) < 4 * standard_errors[1]


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_gradients_match_finite_differences(distribution):
    problem = PortfolioMaxReturn(model_fixed_factors=distribution)
    model = problem.optimization_problem
    # A low threshold, so that replications fall on both sides of it.
    x = (*problem.factors["initial_solution"][:-1], 0.0)
    eps = 1e-6
    beyond_threshold = set()

    def evaluate(point, substream):
        out = model.run_replication(point, [MRG32k3a(s_ss_sss_index=[2, substream, 0])])
        constraint = out.stochastic_constraints[0]
        return (
            np.array([out.objective, constraint.value]),
            np.array([out.objective_gradient, constraint.gradient]),
        )

    for substream in range(30):
        _, gradients = evaluate(x, substream)
        beyond_threshold.add(gradients[1, -1] < 0)
        for j in range(problem.dim):
            up, down = list(x), list(x)
            up[j] += eps
            down[j] -= eps
            difference = evaluate(up, substream)[0] - evaluate(down, substream)[0]
            np.testing.assert_allclose(gradients[:, j], difference / (2 * eps), atol=1e-5)
    assert beyond_threshold == {True, False}


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_returns_have_the_given_mean_and_covariance(distribution):
    model = Portfolio({**THREE_ASSETS, **distribution})
    mean, cov = np.array(THREE_ASSETS["mean"]), np.array(THREE_ASSETS["cov"])
    dof = distribution.get("dof", np.inf)
    rng = MRG32k3a(s_ss_sss_index=[3, 0, 0])
    draws = np.array([model.return_model.random(rng, mean, cov, dof) for _ in range(20000)])
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.15)
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=2.0)


@pytest.mark.parametrize(
    ("cvar_cap", "model_factors"),
    [
        (1.0, {}),  # no portfolio has a CVaR this low
        (10.0, {"mean": [1.0] * 10}),  # every portfolio has the same mean
        (10.0, {"mean": [float(i) for i in range(10)]}),  # more risk always pays
    ],
)
def test_no_optimum_is_reported_when_there_is_none(cvar_cap, model_factors):
    problem = PortfolioMaxReturn(
        fixed_factors={"cvar_cap": cvar_cap}, model_fixed_factors=model_factors
    )
    assert problem.optimal_value is None
    assert problem.optimal_solution is None


@pytest.mark.parametrize(
    ("factors", "message"),
    [
        ({"weights": [0.5]}, "one element fewer"),
        ({"cov": [[1.0, 0.0], [0.0, 1.0]]}, "square matrix"),
        ({**THREE_ASSETS, "cov": [[1, 2, 0], [0, 1, 0], [0, 0, 1]]}, "symmetric"),
        ({**THREE_ASSETS, "cov": [[1, 2, 0], [2, 1, 0], [0, 0, 1]]}, "positive definite"),
    ],
)
def test_invalid_factors_are_rejected(factors, message):
    with pytest.raises(ValueError, match=message):
        Portfolio(factors)


def test_initial_solution_must_match_the_number_of_assets():
    problem = PortfolioMaxReturn(model_fixed_factors=THREE_ASSETS)
    with pytest.raises(ValueError, match="initial_solution"):
        problem.build()
