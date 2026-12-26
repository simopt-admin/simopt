"""Choose a portfolio with a high mean return and a capped CVaR."""

from __future__ import annotations

from typing import Annotated, ClassVar

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats

from mrg32k3a.mrg32k3a import MRG32k3a
from simopt import dsl
from simopt.model import Model
from simopt.problem import Problem
from simopt.simulations.portfolio import NUM_ASSETS, PortfolioConfig, ReturnInputModel, replicate
from simopt.utils import override
from simopt_solvers.problem_types import ConstraintType, VariableType


class PortfolioMaxReturnConfig(BaseModel):
    """Configuration model for the Portfolio Max Return Problem."""

    initial_solution: Annotated[
        tuple[float, ...],
        Field(
            default=(1 / NUM_ASSETS,) * (NUM_ASSETS - 1) + (8.0,),
            description="initial solution: the free weights, then the loss threshold",
        ),
    ]
    budget: Annotated[
        int,
        Field(
            default=10000,
            description="max # of replications for a solver to take",
            gt=0,
            json_schema_extra={"isDatafarmable": False},
        ),
    ]
    cvar_cap: Annotated[
        float,
        Field(
            default=10.0,
            description="largest allowed CVaR of the monthly loss, in percent",
            gt=0,
        ),
    ]


class Portfolio(Model[PortfolioConfig]):
    """Portfolio Model.

    A model that simulates one month of returns, multivariate normal or multivariate t, of a
    portfolio that may sell assets short.
    """

    class_name_abbr: ClassVar[str] = "PORTFOLIO"
    class_name: ClassVar[str] = "Portfolio Returns"
    config_class: ClassVar[type[BaseModel]] = PortfolioConfig
    n_rngs: ClassVar[int] = 1
    n_responses: ClassVar[int] = 2

    def __init__(self, fixed_factors: dict | None = None) -> None:
        """Initialize the Portfolio model.

        Args:
            fixed_factors (dict | None): Fixed factors for the model.
                If None, default values are used.
        """
        # Let the base class handle default arguments.
        super().__init__(fixed_factors)

        self.return_model = ReturnInputModel()

    def replicate(self, factors: PortfolioConfig, rngs: list[MRG32k3a]) -> tuple[dict, dict]:
        """Simulate a single replication using the current model factors.

        Args:
            factors (PortfolioConfig): Configuration used for the replication.
            rngs (list[MRG32k3a]): Random number generators for the model to use
                when simulating a replication.

        Returns:
            tuple[dict, dict]: A tuple containing:
                - responses (dict): Performance measures of interest, including:
                    - "portfolio_return": Return of the portfolio, in percent.
                    - "tail_loss": loss_threshold plus the loss beyond it divided by
                        1 - confidence. Its mean is at least the CVaR of the loss, with
                        equality when loss_threshold is the value at risk.
                - gradients (dict): Gradient estimates for each response.
        """
        portfolio_return, tail_loss, return_grad, tail_grad, threshold_grad = replicate(
            factors, rngs, self.return_model
        )
        responses = {"portfolio_return": portfolio_return, "tail_loss": tail_loss}
        gradients = {
            "portfolio_return": {"weights": return_grad, "loss_threshold": 0.0},
            "tail_loss": {"weights": tail_grad, "loss_threshold": threshold_grad},
        }
        return responses, gradients


class PortfolioMaxReturn(Problem):
    """Maximize the mean return subject to a cap on the CVaR, with short selling allowed."""

    class_name_abbr: ClassVar[str] = "PORTFOLIO-1"
    class_name: ClassVar[str] = "Max Mean Return for Portfolio with Capped CVaR"
    config_class: ClassVar[type[BaseModel]] = PortfolioMaxReturnConfig
    model_class: ClassVar[type[Model]] = Portfolio
    n_objectives: ClassVar[int] = 1
    n_stochastic_constraints: ClassVar[int] = 1
    minmax: ClassVar[tuple[int, ...]] = (1,)
    constraint_type: ClassVar[ConstraintType] = ConstraintType.STOCHASTIC
    variable_type: ClassVar[VariableType] = VariableType.CONTINUOUS
    gradient_available: ClassVar[bool] = True
    model_default_factors: ClassVar[dict] = {}
    model_decision_factors: ClassVar[set[str]] = {"weights", "loss_threshold"}

    @property
    def optimal_value(self) -> float | None:
        optimum = self._optimum()
        return None if optimum is None else optimum[0]

    @property
    def optimal_solution(self) -> tuple | None:
        optimum = self._optimum()
        return None if optimum is None else optimum[1]

    def _optimum(self) -> tuple[float, tuple[float, ...]] | None:
        """Return the optimal mean return and solution, or None if there is no unique optimum.

        A portfolio with mean return m and standard deviation s has VaR q * s - m and CVaR
        c * s - m, where q and c depend only on the distribution and the confidence level. The
        smallest variance at mean m is (cc * m^2 - 2 * aa * m + bb) / dd (Merton, 1972), so the
        cap b holds for some portfolio with mean m if and only if
        c^2 * (cc * m^2 - 2 * aa * m + bb) / dd <= (m + b)^2 and m + b >= 0. The optimal mean is
        the larger root of that quadratic.
        """
        factors = self.model.factors
        alpha = factors["confidence"]
        cap = self.factors["cvar_cap"]
        if factors["distribution"] == "t":
            dof = factors["dof"]
            # Standard deviations are those of the returns, so rescale the standard t.
            unit = np.sqrt((dof - 2) / dof)
            t_quantile = stats.t.ppf(alpha, dof)
            tail = (dof + t_quantile**2) / (dof - 1) * stats.t.pdf(t_quantile, dof) / (1 - alpha)
            q, c = unit * t_quantile, unit * tail
        else:
            q = stats.norm.ppf(alpha)
            c = stats.norm.pdf(q) / (1 - alpha)

        mean = np.array(factors["mean"])
        cov = np.array(factors["cov"])
        ones = np.ones(len(mean))
        cov_inv_ones, cov_inv_mean = np.linalg.solve(cov, np.column_stack([ones, mean])).T
        aa, bb, cc = ones @ cov_inv_mean, mean @ cov_inv_mean, ones @ cov_inv_ones
        dd = bb * cc - aa**2
        if dd <= 1e-12 * bb * cc:
            return None  # All assets have the same mean, so every feasible portfolio is optimal.

        quad = c**2 * cc / dd - 1
        half_lin = -(c**2 * aa / dd + cap)
        const = c**2 * bb / dd - cap**2
        discriminant = half_lin**2 - quad * const
        # quad <= 0: taking on more risk always pays, so the mean return is unbounded.
        # discriminant < 0: no portfolio meets the cap.
        if quad <= 0 or discriminant < 0:
            return None
        value = (-half_lin + np.sqrt(discriminant)) / quad
        if value + cap < 0:
            return None

        weights = ((cc * value - aa) * cov_inv_mean + (bb - aa * value) * cov_inv_ones) / dd
        value_at_risk = q * np.sqrt(weights @ cov @ weights) - value
        return float(value), (*map(float, weights[:-1]), float(value_at_risk))

    @override
    def build(self) -> dsl.Model:
        problem = dsl.Model()
        n_free = len(self.model.factors["mean"]) - 1
        initial_solution = self.factors["initial_solution"]
        if len(initial_solution) != n_free + 1:
            raise ValueError("The length of initial_solution must equal the number of assets.")
        weights = problem.add_continuous_vector(
            lb=-np.inf, ub=np.inf, shape=(n_free,), initial=initial_solution[:-1]
        )
        loss_threshold = problem.add_continuous_variable(
            lb=-np.inf, ub=np.inf, initial=initial_solution[-1]
        )
        simulation = self.add_simulation(
            problem, {"weights": weights, "loss_threshold": loss_threshold}
        )
        problem.maximize(dsl.mean(simulation.metric("portfolio_return")))
        problem.add_stochastic_constraint(
            simulation.metric("tail_loss") <= self.factors["cvar_cap"]
        )
        return problem

    def vector_to_factor_dict(self, vector: tuple) -> dict:
        return {"weights": list(vector[:-1]), "loss_threshold": vector[-1]}

    def get_random_solution(self, rand_sol_rng: MRG32k3a) -> tuple:
        # Equal weights plus noise, and a threshold below the cap (no threshold above it can
        # be feasible).
        n_assets = len(self.model.factors["mean"])
        weights = [1 / n_assets + rand_sol_rng.normalvariate(0, 0.1) for _ in range(n_assets - 1)]
        return (*weights, rand_sol_rng.uniform(0, self.factors["cvar_cap"]))
