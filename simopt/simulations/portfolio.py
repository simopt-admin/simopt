"""Standalone Python simulation for one period of portfolio returns."""

from __future__ import annotations

import math
from random import Random
from typing import Annotated, Final, Literal, Self

import numpy as np
from pydantic import BaseModel, Field, model_validator

from mrg32k3a.mrg32k3a import MRG32k3a
from simopt._markers import input_model, simulation
from simopt.input_models import InputModel

# Sample mean (rounded to 2 decimals) and sample covariance (rounded to 1 decimal) of the
# monthly value-weighted returns, in percent, of the 10 industry portfolios in Kenneth R.
# French's data library, January 1995 to December 2024 (360 months). In order: NoDur, Durbl,
# Manuf, Enrgy, HiTec, Telcm, Shops, Hlth, Utils, Other.
# https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
MEAN_RETURNS: Final[tuple[float, ...]] = (
    0.86,
    1.21,
    1.00,
    1.00,
    1.30,
    0.67,
    1.08,
    0.98,
    0.87,
    0.94,
)
COV_RETURNS: Final[tuple[tuple[float, ...], ...]] = (
    (14.1, 15.7, 14.1, 12.5, 11.3, 12.2, 11.5, 10.3, 9.3, 14.8),
    (15.7, 77.3, 31.1, 25.0, 35.7, 23.9, 28.5, 15.2, 11.2, 32.9),
    (14.1, 31.1, 25.2, 21.8, 23.8, 18.2, 18.3, 13.3, 10.5, 23.5),
    (12.5, 25.0, 21.8, 46.4, 17.4, 16.2, 13.3, 11.0, 13.5, 21.3),
    (11.3, 35.7, 23.8, 17.4, 48.1, 24.5, 22.5, 15.5, 6.9, 23.4),
    (12.2, 23.9, 18.2, 16.2, 24.5, 28.3, 16.5, 12.6, 8.9, 19.9),
    (11.5, 28.5, 18.3, 13.3, 22.5, 16.5, 21.8, 11.5, 7.2, 19.5),
    (10.3, 15.2, 13.3, 11.0, 15.5, 12.6, 11.5, 18.1, 7.8, 14.8),
    (9.3, 11.2, 10.5, 13.5, 6.9, 8.9, 7.2, 7.8, 17.7, 10.5),
    (14.8, 32.9, 23.5, 21.3, 23.4, 19.9, 19.5, 14.8, 10.5, 28.4),
)
NUM_ASSETS: Final[int] = len(MEAN_RETURNS)


class PortfolioConfig(BaseModel):
    """Configuration model for the portfolio simulation.

    A model that simulates one month of asset returns, multivariate normal or multivariate t,
    and returns the portfolio's return and the Rockafellar-Uryasev tail loss.
    """

    mean: Annotated[
        list[float],
        Field(
            default_factory=lambda: list(MEAN_RETURNS),
            description="mean return of each asset, in percent",
            min_length=2,
        ),
    ]
    cov: Annotated[
        list[list[float]],
        Field(
            default_factory=lambda: [list(row) for row in COV_RETURNS],
            description="covariance matrix of the returns, in percent squared",
        ),
    ]
    distribution: Annotated[
        Literal["normal", "t"],
        Field(
            default="normal",
            description="return distribution: multivariate normal or multivariate t",
        ),
    ]
    dof: Annotated[
        float,
        Field(
            default=5.0,
            description="degrees of freedom, used only when distribution is t",
            gt=2,
        ),
    ]
    confidence: Annotated[
        float,
        Field(
            default=0.95,
            description="confidence level of the CVaR",
            gt=0,
            lt=1,
        ),
    ]
    weights: Annotated[
        list[float],
        Field(
            default_factory=lambda: [1 / NUM_ASSETS] * (NUM_ASSETS - 1),
            description="weights of all assets but the last, which gets 1 minus their sum",
        ),
    ]
    loss_threshold: Annotated[
        float,
        Field(
            default=8.0,
            description="threshold above which losses count as tail losses, in percent",
        ),
    ]

    @model_validator(mode="after")
    def _validate_model(self) -> Self:
        n = len(self.mean)
        if len(self.cov) != n or any(len(row) != n for row in self.cov):
            raise ValueError("cov must be a square matrix with one row per element of mean.")
        cov = np.array(self.cov)
        if not np.allclose(cov, cov.T):
            raise ValueError("cov must be symmetric.")
        try:
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as err:
            raise ValueError("cov must be positive definite.") from err
        if len(self.weights) != n - 1:
            raise ValueError("weights must have one element fewer than mean.")
        return self


@input_model
class ReturnInputModel(InputModel):
    """Input model for multivariate normal or multivariate t returns."""

    def random(
        self, rng: Random, mean: np.ndarray, cov: np.ndarray, dof: float = math.inf
    ) -> np.ndarray:
        """Draw a return vector with the given mean and covariance.

        A finite ``dof`` gives a multivariate t, scaled so that its covariance is ``cov``.
        """
        normals = np.array([rng.normalvariate(0, 1) for _ in range(len(mean))])
        deviation = np.linalg.cholesky(cov) @ normals
        if math.isfinite(dof):
            chi_squared = rng.gammavariate(dof / 2, 2)
            deviation *= math.sqrt((dof - 2) / chi_squared)
        return mean + deviation


@simulation
def replicate(
    factors: PortfolioConfig,
    rngs: list[MRG32k3a],
    return_model: InputModel,
) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    """Simulate one month of returns.

    Returns the portfolio return, the tail loss, and the derivatives of the portfolio return
    in the weights, of the tail loss in the weights, and of the tail loss in the threshold.
    """
    dof = factors.dof if factors.distribution == "t" else math.inf
    returns = return_model.random(rngs[0], np.array(factors.mean), np.array(factors.cov), dof)
    # The last weight is 1 minus the others, so raising weight i sells the last asset.
    excess = returns[:-1] - returns[-1]
    portfolio_return = float(returns[-1] + excess @ np.array(factors.weights))

    shortfall = -portfolio_return - factors.loss_threshold
    # d(tail loss) / d(loss) is this scale beyond the threshold and 0 below it.
    scale = 1 / (1 - factors.confidence) if shortfall > 0 else 0.0
    tail_loss = factors.loss_threshold + scale * shortfall
    return portfolio_return, tail_loss, excess, -scale * excess, 1 - scale
