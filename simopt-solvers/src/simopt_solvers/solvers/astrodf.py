"""ASTRO-DF Solver.

The ASTRO-DF solver progressively builds local models (quadratic with diagonal Hessian)
using interpolation on a set of points on the coordinate bases of the best (incumbent)
solution. Solving the local models within a trust region (closed ball around the
incumbent solution) at each iteration suggests a candidate solution for the next
iteration. If the candidate solution is worse than the best interpolation point, it is
replaced with the latter (a.k.a. direct search). The solver then decides whether to
accept the candidate solution and expand the trust-region or reject it and shrink the
trust-region based on a success ratio test. The sample size at each visited point is
determined adaptively and based on closeness to optimality. A detailed description of
the solver can be found `here <https://simopt.readthedocs.io/en/latest/astrodf.html>`__.

This version does not require a delta_max, instead it estimates the maximum step size
using get_random_solution(). Parameter tuning on delta_max is therefore not needed and
removed from this version as well.
- Delta_max is so longer a factor, instead the maximum step size is estimated using get_random_solution().
- Parameter tuning on delta_max is therefore not needed and removed from this version as well.
- No upper bound on sample size may be better - testing
- It seems for SAN we always use pattern search - why? because the problem is convex and model may be misleading at the beginning
- Added sufficient reduction for the pattern search
"""  # noqa: E501

# TODO: check if bullet points can be indented and ignore tag removed

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import ceil, log
from typing import Annotated, ClassVar, Self

import numpy as np
import numpy.typing as npt
import simopt_dsl as dsl
from numpy.linalg import norm
from pydantic import Field, model_validator
from scipy.optimize import Bounds, NonlinearConstraint, minimize

from simopt_solvers.base import (
    ConstraintType,
    Context,
    ObjectiveType,
    Solution,
    Solver,
    SolverConfig,
    VariableType,
)


class GeometryError(ValueError):
    """A reliable interpolation model cannot be built from these points."""


class ASTRODFConfig(SolverConfig):
    """Configuration for ASTRO-DF solver."""

    eta_1: Annotated[
        float,
        Field(default=0.1, gt=0, description="threshold for a successful iteration"),
    ]
    eta_2: Annotated[
        float,
        Field(
            default=0.8,
            description="threshold for a very successful iteration",
        ),
    ]
    gamma_1: Annotated[
        float,
        Field(
            default=1.5,
            gt=1,
            description="trust-region radius increase rate after successful iteration",
        ),
    ]
    gamma_2: Annotated[
        float,
        Field(
            default=0.5,
            gt=0,
            lt=1,
            description="trust-region radius decrease rate after failed iteration",
        ),
    ]
    lambda_min: Annotated[int, Field(default=5, gt=2, description="minimum sample size")]
    easy_solve: Annotated[
        bool,
        Field(
            default=True,
            description="solve the subproblem approximately with Cauchy point",
        ),
    ]
    reuse_points: Annotated[
        bool, Field(default=True, description="reuse the previously visited points")
    ]
    ps_sufficient_reduction: Annotated[
        float,
        Field(
            default=0.001,
            ge=0,
            description=(
                "use pattern search if with sufficient reduction, "
                "0 always allows it, large value never does"
            ),
        ),
    ]
    use_gradients: bool = Field(
        default=False,
        description="Use observed gradients and BFGS when available; otherwise use interpolation.",
    )

    @model_validator(mode="after")
    def _validate_eta_2_greater_than_eta_1(self) -> Self:
        if self.eta_2 <= self.eta_1:
            raise ValueError("Eta 2 must be greater than Eta 1.")
        return self


@dataclass
class _RunState:
    problem: dsl.Model
    delta_k: float
    delta_max: float
    incumbent_x: tuple[float, ...]
    incumbent_solution: Solution
    h_k: np.ndarray
    enable_gradient: bool
    delta_power: int
    iteration_count: int = 0
    visited_pts_list: list[Solution] = field(default_factory=list)
    kappa: float | None = None
    hessian_skip_count: int = 0


class ASTRODF(Solver):
    """The ASTRO-DF solver."""

    name: str = "ASTRODF"
    config_class: ClassVar[type[SolverConfig]] = ASTRODFConfig
    class_name_abbr: ClassVar[str] = "ASTRODF"
    class_name: ClassVar[str] = "ASTRO-DF"
    objective_type: ClassVar[ObjectiveType] = ObjectiveType.SINGLE
    constraint_type: ClassVar[ConstraintType] = ConstraintType.BOX
    variable_type: ClassVar[VariableType] = VariableType.CONTINUOUS
    gradient_needed: ClassVar[bool] = False

    def get_coordinate_vector(self, size: int, v_no: int) -> np.ndarray:
        """Generate the coordinate vector corresponding to the variable number v_no."""
        arr = np.zeros(size)
        arr[v_no] = 1.0
        return arr

    def get_rotated_basis(self, first_basis: npt.ArrayLike) -> np.ndarray:
        """Orthonormal rows with the reused-point direction first."""
        first = np.asarray(first_basis, dtype=float)
        length = np.linalg.norm(first)
        if length == 0 or not np.isfinite(length):
            raise GeometryError("Cannot rotate around a zero/nonfinite direction.")
        first = first / length
        pivot = int(np.argmax(np.abs(first)))
        remaining = np.delete(np.eye(len(first)), pivot, axis=1)
        q, _ = np.linalg.qr(np.column_stack([first, remaining]))
        if q[:, 0] @ first < 0:
            q[:, 0] *= -1
        return q.T

    def evaluate_model(self, x_k: np.ndarray, q: np.ndarray) -> float:
        """Evaluate a local quadratic model using linear interpolation and a diagonal Hessian.

        Args:
            x_k (np.ndarray): The point at which to evaluate the model
                (decision variables).
            q (np.ndarray): Coefficient vector defining the local quadratic model.

        Returns:
            np.ndarray: The evaluated model value as a NumPy array.
        """
        xk_arr = np.array(x_k).flatten()
        x_val = np.hstack(([1], xk_arr, xk_arr**2))
        return np.matmul(x_val, q).item()

    def get_stopping_time(
        self,
        run_state: _RunState,
        pilot_run: int,
        sig2: float,
        delta: float,
        kappa: float,
    ) -> int:
        """Compute the sample size using adaptive stopping based on the optimality gap.

        Args:
            run_state (_RunState): State for this solver run.
            pilot_run (int): Number of initial samples used in the pilot run.
            sig2 (float): Estimated variance of the solution.
            delta (float): Optimality gap threshold.
            kappa (float): Constant in the stopping time denominator.
                If 0, it defaults to 1.

        Returns:
            int: The computed sample size, rounded up to the nearest integer.
        """
        if kappa == 0:
            kappa = 1

        # compute sample size
        raw_sample_size = pilot_run * max(1.0, sig2 / (kappa**2 * delta**run_state.delta_power))
        return ceil(raw_sample_size)

    def select_interpolation_points(
        self, run_state: _RunState, delta_k: float, f_index: int
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
        center = np.asarray(run_state.incumbent_x, dtype=float)
        problem = run_state.problem
        lower, upper = self._bounds(problem)
        points = self._axis_points(center, delta_k, problem)
        self._design(points - center, problem.dim)
        kind = "coordinate"
        reused = np.asarray(run_state.visited_pts_list[f_index].x, dtype=float)
        distance = np.linalg.norm(reused - center)
        can_reuse = (
            self.factors["reuse_points"]
            and run_state.iteration_count > 1
            and np.isfinite(reused).all()
            and 0 < distance <= delta_k
            and np.all(reused >= lower)
            and np.all(reused <= upper)
        )
        if can_reuse:
            try:
                basis = self.get_rotated_basis((reused - center) / distance)
                rotated = self._directional_points(center, delta_k, problem, basis, reused)
                self._design(rotated - center, problem.dim)
                points, kind = rotated, "rotated"
            except GeometryError:
                # Preserve one cached point if replacing an axis point still gives
                # a full-rank, well-conditioned global-coordinate quadratic.
                kind = "coordinate_fallback"
                best, best_condition = None, self._condition_limit
                for i in range(1, len(points)):
                    candidate = points.copy()
                    candidate[i] = reused
                    try:
                        _, _, condition = self._design(candidate - center, problem.dim)
                    except GeometryError:
                        continue
                    if condition < best_condition:
                        best, best_condition = candidate, condition
                if best is not None:
                    points = best
        _, _, condition = self._design(points - center, problem.dim)
        if np.any(points < lower) or np.any(points > upper):
            raise GeometryError("Generated an infeasible interpolation point.")
        if np.any(
            np.linalg.norm(points - center, axis=1) > delta_k * (1 + 32 * np.finfo(float).eps)
        ):
            raise GeometryError("Generated an interpolation point outside the trust region.")
        self._last_geometry = kind, condition
        return [[point] for point in points], [[point - center] for point in points]

    def perform_adaptive_sampling(
        self,
        run_state: _RunState,
        ctx: Context,
        solution: Solution,
        pilot_run: int,
        delta_k: float,
        compute_kappa: bool = False,
    ) -> None:
        """Perform adaptive sampling on a solution until the stopping condition is met.

        Args:
            run_state (_RunState): State for this solver run.
            ctx (Context): Runtime services for this solver run.
            solution (Solution): The solution object being sampled.
            pilot_run (int): The number of initial pilot runs.
            delta_k (float): The current trust-region radius.
            compute_kappa (bool): Whether or not to compute kappa dynamically (needed in
                the first iteration).
        """
        sample_size = solution.n_reps if solution.n_reps > 0 else pilot_run
        lambda_max = ctx.budget.remaining

        # Initial Simulation (only if needed)
        if solution.n_reps == 0:
            solution = ctx.evaluate(solution, pilot_run)
            sample_size = pilot_run

        while True:
            # Compute variance
            sig2 = solution.objectives_var[0]
            if run_state.delta_power == 0:
                # Stored as (objectives, coordinates), not a covariance matrix.
                sig2 = max(sig2, np.sum(solution.objectives_gradients_var[0]))

            # Compute stopping condition
            kappa: float | None = None
            if compute_kappa:
                if run_state.enable_gradient:
                    rhs_for_kappa = norm(solution.objectives_gradients_mean[0])
                else:
                    rhs_for_kappa = solution.objectives_mean
                kappa = (
                    rhs_for_kappa * np.sqrt(pilot_run) / (delta_k ** (run_state.delta_power / 2))
                ).item()

            # Set k to the right kappa
            if kappa is not None:
                k = kappa
            elif run_state.kappa is not None:
                k = run_state.kappa
            else:
                # TODO: figure out if we need to raise an error instead
                logging.warning("kappa is not set. Using default value of 0.")
                k = 0
            # Compute stopping time
            stopping = self.get_stopping_time(run_state, pilot_run, sig2, delta_k, k)

            # Stop if conditions are met
            if sample_size >= min(stopping, lambda_max) or ctx.budget.remaining <= 0:
                if compute_kappa:
                    run_state.kappa = kappa  # Update kappa only if needed
                break

            # Perform additional simulation
            solution = ctx.evaluate(solution, 1)
            sample_size += 1

    def construct_model(
        self, run_state: _RunState, ctx: Context
    ) -> tuple[list, list, np.ndarray, np.ndarray, np.ndarray, list[Solution]]:
        center = np.asarray(run_state.incumbent_x, dtype=float)
        radius = run_state.delta_k
        lower, upper = self._bounds(run_state.problem)
        eligible = [
            (i, np.linalg.norm(np.asarray(sol.x) - center))
            for i, sol in enumerate(run_state.visited_pts_list)
            if np.all(np.asarray(sol.x) >= lower)
            and np.all(np.asarray(sol.x) <= upper)
            and np.linalg.norm(np.asarray(sol.x) - center) <= radius
        ]
        if not eligible:
            run_state.visited_pts_list.append(run_state.incumbent_solution)
            eligible = [(len(run_state.visited_pts_list) - 1, 0.0)]
        index = max(eligible, key=lambda item: item[1])[0]
        points, offsets = self.select_interpolation_points(run_state, radius, index)
        kind, condition = self._last_geometry
        stats = self.last_run_diagnostics
        stats["models"] += 1
        stats[kind + "_sets"] += 1
        stats["max_scaled_condition"] = max(stats["max_scaled_condition"], condition)
        pilot = ceil(
            max(
                self.factors["lambda_min"] * log(10 + run_state.iteration_count, 10) ** 1.1,
                min(0.5 * run_state.problem.dim, ctx.budget.remaining),
            )
            - 1
        )
        cache = {}
        if self.factors["reuse_points"]:
            for sol in run_state.visited_pts_list:
                key = tuple(sol.x)
                if key not in cache or sol.n_reps > cache[key].n_reps:
                    cache[key] = sol
        solutions, values = [], []
        for i, point in enumerate(points):
            key = tuple(float(v) for v in point[0])
            if i == 0:
                sol = run_state.incumbent_solution
            elif key in cache:
                sol = cache[key]
                stats["reused_noncenter_points"] += 1
            else:
                sol = ctx.evaluate(key, pilot)
                run_state.visited_pts_list.append(sol)
            self.perform_adaptive_sampling(run_state, ctx, sol, pilot, radius)
            solutions.append(sol)
            values.append(sol.objectives_mean)
        q, gradient, hessian = self.get_model_coefficients(offsets, values, run_state.problem)
        return values, points, q, gradient, hessian, solutions

    def get_model_coefficients(
        self, y_var: npt.ArrayLike, fval: npt.ArrayLike, problem: dsl.Model
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        matrix, scale, _ = self._design(y_var, problem.dim)
        values = np.asarray(fval, dtype=float).reshape(-1)
        if not np.isfinite(values).all():
            raise GeometryError("Interpolation observations must be finite.")
        # Subtract the intercept before solving to reduce cancellation.
        coefficients = np.linalg.solve(matrix, values - values[0])
        coefficients[0] += values[0]
        coefficients[1 : problem.dim + 1] /= scale
        coefficients[problem.dim + 1 :] /= scale
        coefficients[problem.dim + 1 :] /= scale
        if not np.isfinite(coefficients).all():
            raise GeometryError("Model coefficients exceed floating-point range.")
        gradient = coefficients[1 : problem.dim + 1].copy()
        hessian = 2 * coefficients[problem.dim + 1 :]
        return coefficients, gradient, hessian

    def get_coordinate_basis_interpolation_points(
        self, x_k: npt.ArrayLike, delta: float, problem: dsl.Model
    ) -> list[list[np.ndarray]]:
        return [[point] for point in self._axis_points(x_k, delta, problem)]

    def get_rotated_basis_interpolation_points(
        self,
        x_k: npt.ArrayLike,
        delta: float,
        problem: dsl.Model,
        rotate_matrix: np.ndarray,
        reused_x: npt.ArrayLike,
    ) -> list[list[np.ndarray]]:
        points = self._directional_points(x_k, delta, problem, rotate_matrix, reused_x)
        self._design(points - np.asarray(x_k), problem.dim)
        return [[point] for point in points]

    def update_hessian(
        self, run_state: _RunState, candidate_solution: Solution, grad: np.ndarray, s: np.ndarray
    ) -> None:
        """Performs Hessian update if gradients are enabled."""
        epsilon = 1e-15

        def handle_hessian_skip(variable: str, value: float | np.ndarray) -> None:
            """Handles skipping Hessian update if gradients are near zero."""
            run_state.hessian_skip_count += 1
            message = (
                f"{variable} near zero ({value}); "
                "skipping Hessian update to avoid numerical instability. "
                f"({run_state.hessian_skip_count} consecutive skips)"
            )
            logging.debug(message)
            if run_state.hessian_skip_count == 10:
                message = (
                    "Hessian update skipped 10 consecutive times. Check optimization stability."
                )
                logging.info(message)
            # If Hessian updates fail too often, the current approximation may
            # be useless or unstable. Resetting can prevent further instability
            # elif self.hessian_skip_count == 50:
            #     message = (
            #         "Hessian update skipped 50 consecutive times. "
            #         "Resetting Hessian approximation."
            #     )
            #     logging.warning(message)
            #     self.h_k = np.identity(self.problem.dim)
            #     self.hessian_skip_count = 0

        candidate_grad = candidate_solution.objectives_gradients_mean[0]
        y_k = candidate_grad - grad
        y_ks = y_k @ s

        if np.isclose(y_ks, 0, atol=epsilon):
            handle_hessian_skip("y_ks", y_ks)
            return

        r_k = 1.0 / y_ks
        h_s_k = run_state.h_k @ s
        s_h_s_k = s @ h_s_k

        if np.all(np.isclose(s_h_s_k, 0, atol=epsilon)):
            handle_hessian_skip("s_h_s_k", s_h_s_k)
            return
        run_state.h_k += np.outer(y_k, y_k) * r_k - np.outer(h_s_k, h_s_k) / s_h_s_k
        # Reset counter on successful update
        run_state.hessian_skip_count = 0

    def iterate(self, run_state: _RunState, ctx: Context) -> None:
        """Run one iteration of ASTRO-DF using the state for this solver run."""
        pilot_run = self._sample_incumbent(run_state, ctx)
        fval, y_var, q, grad, hessian, interpolation_solns = self._build_model(run_state, ctx)
        candidate_x, grad = self._solve_subproblem(run_state, grad, hessian)
        candidate_solution = self._evaluate_candidate(run_state, ctx, candidate_x, pilot_run)
        candidate_x, candidate_solution, fval_tilde = self._select_candidate(
            run_state, candidate_x, candidate_solution, fval, y_var, interpolation_solns
        )
        self._update_trust_region(
            run_state, ctx, candidate_x, candidate_solution, fval, fval_tilde, q, grad, hessian
        )

    def _sample_incumbent(self, run_state: _RunState, ctx: Context) -> int:
        run_state.iteration_count += 1

        # determine power of delta in adaptive sampling rule
        pilot_run = ceil(
            max(
                self.factors["lambda_min"] * log(10 + run_state.iteration_count, 10) ** 1.1,
                min(0.5 * run_state.problem.dim, ctx.budget.total),
            )
            - 1
        )
        if run_state.iteration_count == 1:
            run_state.incumbent_solution = ctx.evaluate(run_state.incumbent_x, 0)
            run_state.visited_pts_list.append(run_state.incumbent_solution)

            self.perform_adaptive_sampling(
                run_state,
                ctx,
                run_state.incumbent_solution,
                pilot_run,
                run_state.delta_k,
                compute_kappa=True,
            )
            ctx.log(run_state.incumbent_solution)
        # Since incument was only evaluated with the sample size of previous incumbent,
        # here we compute its adaptive sample size
        elif self.factors["crn_across_solns"]:
            self.perform_adaptive_sampling(
                run_state, ctx, run_state.incumbent_solution, pilot_run, run_state.delta_k
            )

        return pilot_run

    def _build_model(
        self, run_state: _RunState, ctx: Context
    ) -> tuple[list | np.ndarray, list, np.ndarray, np.ndarray, np.ndarray, list[Solution]]:
        # use Taylor expansion if gradient available
        if run_state.enable_gradient:
            fval = (
                np.ones(2 * run_state.problem.dim + 1)
                * run_state.incumbent_solution.objectives_mean
            )
            grad = run_state.incumbent_solution.objectives_gradients_mean[0]
            hessian = run_state.h_k
            # Set empty variables to get rid of typing warnings
            q = np.array([])
            y_var = [[]]
            interpolation_solns: list[Solution] = []
        else:
            # build the local model with interpolation (subproblem)
            (
                fval,
                y_var,
                q,
                grad,
                hessian,
                interpolation_solns,
            ) = self.construct_model(run_state, ctx)

        return fval, y_var, q, grad, hessian, interpolation_solns

    def _solve_subproblem(
        self, run_state: _RunState, grad: npt.ArrayLike, hessian: npt.ArrayLike
    ) -> tuple[tuple[float, ...], np.ndarray]:
        center = np.asarray(run_state.incumbent_x, dtype=float)
        grad = np.asarray(grad, dtype=float).ravel()
        hessian = np.asarray(hessian, dtype=float)
        if not run_state.enable_gradient:
            hessian = hessian.ravel()
        radius = run_state.delta_k
        if self.factors["easy_solve"]:
            length = np.linalg.norm(grad)
            if length == 0:
                step = np.zeros_like(grad)
            else:
                curvature = grad @ (hessian @ grad if run_state.enable_gradient else hessian * grad)
                step_scale = radius / length
                if curvature > 0:
                    step_scale = min(step_scale, (grad @ grad) / curvature)
                step = -step_scale * grad
        else:
            lower, upper = self._bounds(run_state.problem)
            constraint = NonlinearConstraint(
                lambda s: s @ s,
                0.0,
                radius**2,
                jac=lambda s: 2 * s,
                hess=lambda s, v: 2 * v[0] * np.eye(len(s)),
            )

            def hessian_product(s: np.ndarray) -> np.ndarray:
                return hessian @ s if run_state.enable_gradient else hessian * s

            result = minimize(
                lambda s: grad @ s + 0.5 * (s @ hessian_product(s)),
                np.zeros_like(grad),
                jac=lambda s: grad + hessian_product(s),
                hess=lambda _s: hessian if run_state.enable_gradient else np.diag(hessian),
                method="trust-constr",
                bounds=Bounds(lower - center, upper - center),
                constraints=constraint,
            )
            step = result.x
        candidate = self._project(center + step, center, radius, run_state.problem)
        return tuple(float(v) for v in candidate), grad

    def _evaluate_candidate(
        self, run_state: _RunState, ctx: Context, candidate_x: tuple[float, ...], pilot_run: int
    ) -> Solution:
        # Store the solution (and function estimate at it) to the subproblem as a
        # candidate for the next iterate
        candidate_solution = ctx.evaluate(candidate_x, 0)
        run_state.visited_pts_list.append(candidate_solution)

        # if we use crn, then the candidate solution has the same sample size as the
        # incumbent solution
        if self.factors["crn_across_solns"]:
            num_sims = run_state.incumbent_solution.n_reps
            candidate_solution = ctx.evaluate(candidate_solution, num_sims)
        else:
            self.perform_adaptive_sampling(
                run_state, ctx, candidate_solution, pilot_run, run_state.delta_k
            )

        return candidate_solution

    def _select_candidate(
        self,
        run_state: _RunState,
        candidate_x: tuple[float, ...],
        candidate_solution: Solution,
        fval: list | np.ndarray,
        y_var: list,
        interpolation_solns: list[Solution],
    ) -> tuple[tuple[float, ...], Solution, np.ndarray]:
        # TODO: make sure the solution whose estimated objevtive is abrupted bc of
        # budget is not added to the list of recommended solutions, unless the error
        # is negligible ...
        # if (expended_budget >= budget_limit) and (sample_size < stopping):
        #     final_ob = fval[0]
        # else:
        # calculate success ratio
        fval_tilde = candidate_solution.objectives_mean
        # replace the candidate x if the interpolation set has lower objective function
        # value and with sufficient reduction (pattern search)
        # also if the candidate solution's variance is high that could be caused by
        # stopping early due to exhausting budget
        # logging.debug(
        #     "cv "
        #     + str(
        #         candidate_solution.objectives_var
        #         / (candidate_solution.n_reps * candidate_solution.objectives_mean**2)
        #     )
        # )
        # logging.debug("fval[0] - min(fval) " + str(fval[0] - min(fval)))

        if not run_state.enable_gradient:
            min_fval = min(fval)
            sufficient_reduction = (fval[0] - min_fval) >= self.factors[
                "ps_sufficient_reduction"
            ] * run_state.delta_k**2

            condition_met = min_fval < fval_tilde and sufficient_reduction

            high_variance = False
            if not condition_met:
                # Treat variance as low if mean is zero to avoid division by
                # zero (zero mean typically indicates negligible uncertainty)
                if candidate_solution.objectives_mean[0] == 0:
                    logging.debug(
                        "Candidate solution objectives_mean is zero, skipping variance check."
                    )
                else:
                    high_variance = (
                        candidate_solution.objectives_var[0]
                        / (candidate_solution.n_reps * candidate_solution.objectives_mean[0] ** 2)
                    ) > 0.75

            if condition_met or high_variance:
                fval_tilde = min_fval
                min_idx = np.argmin(fval)
                candidate_x = y_var[min_idx][0]
                candidate_solution = interpolation_solns[min_idx]

        return candidate_x, candidate_solution, fval_tilde

    def _update_trust_region(
        self,
        run_state: _RunState,
        ctx: Context,
        candidate_x: tuple[float, ...],
        candidate_solution: Solution,
        fval: list | np.ndarray,
        fval_tilde: np.ndarray,
        q: np.ndarray,
        grad: np.ndarray,
        hessian: np.ndarray,
    ) -> None:
        # compute the success ratio rho
        candidate_x_arr = np.array(candidate_x)
        incumbent_x_arr = np.array(run_state.incumbent_x)
        s = np.subtract(candidate_x_arr, incumbent_x_arr)
        if run_state.enable_gradient:
            model_reduction = -np.dot(s, grad) - 0.5 * np.dot(np.dot(s, hessian), s)
        else:
            model_reduction = self.evaluate_model(
                np.zeros(run_state.problem.dim),
                q,
            ) - self.evaluate_model(s, q)
        rho = 0 if model_reduction <= 0 else (fval[0] - fval_tilde) / model_reduction

        successful = rho >= self.factors["eta_1"]
        # successful: accept
        if successful:
            run_state.incumbent_x = candidate_x
            run_state.incumbent_solution = candidate_solution
            ctx.log(candidate_solution)
            run_state.delta_k = min(run_state.delta_k, run_state.delta_max)

            # very successful: expand
            if rho >= self.factors["eta_2"]:
                run_state.delta_k = min(
                    self.factors["gamma_1"] * run_state.delta_k, run_state.delta_max
                )

            if run_state.enable_gradient:
                self.update_hessian(run_state, candidate_solution, grad, s)

        elif not successful:
            run_state.delta_k = min(
                self.factors["gamma_2"] * run_state.delta_k, run_state.delta_max
            )

        # TODO: unified TR management
        # delta_k = min(kappa * norm(grad), self.delta_max)
        # logging.debug("norm of grad "+str(norm(grad)))

    def _initialize_solving(self, problem: dsl.Model, ctx: Context) -> _RunState:
        """Setup the solver for the first iteration."""
        self._bounds(problem)
        # Designate random number generator for random sampling
        rng = ctx.rng(1)

        # Generate dummy solutions to estimate a reasonable maximum radius
        dummy_solns = [problem.random_solution(rng) for _ in range(1000 * problem.dim)]

        # Range for each dimension is calculated and compared with box constraints
        # range if given
        # TODO: just use box constraints range if given
        # self.delta_max = min(
        #     self.factors["delta_max"],
        #     problem.upper_bounds()[0] - problem.lower_bounds()[0]
        # )
        delta_max_candidates: list[float | int] = []
        for i in range(problem.dim):
            sol_values = [sol[i] for sol in dummy_solns]
            min_soln, max_soln = min(sol_values), max(sol_values)
            bound_range = problem.upper_bounds()[i] - problem.lower_bounds()[i]
            delta_max_candidates.append(min(max_soln - min_soln, bound_range))

        # TODO: update this so that it could be used for problems with decision
        # variables at varying scales!
        delta_max = max(delta_max_candidates)
        # logging.debug("delta_max  " + str(self.delta_max))

        # Initialize trust-region radius
        delta_k = 10 ** (ceil(log(delta_max * 2, 10) - 1) / problem.dim)
        # logging.debug("initial delta " + str(self.delta_k))

        incumbent_x = tuple(problem.initial_vector())

        incumbent_solution = ctx.evaluate(incumbent_x, 0)
        h_k = np.identity(problem.dim)

        enable_gradient = problem.gradient_available and self.factors["use_gradients"]

        # FIXME: fix type check error
        delta_power = (0 if enable_gradient else 2) if self.factors["crn_across_solns"] else 4

        # Reset iteration count and data storage
        state = _RunState(
            problem=problem,
            delta_k=delta_k,
            delta_max=delta_max,
            incumbent_x=incumbent_x,
            incumbent_solution=incumbent_solution,
            h_k=h_k,
            enable_gradient=enable_gradient,
            delta_power=delta_power,
        )
        self.last_run_diagnostics = {
            "models": 0,
            "coordinate_sets": 0,
            "rotated_sets": 0,
            "coordinate_fallback_sets": 0,
            "reused_noncenter_points": 0,
            "max_scaled_condition": 0.0,
        }
        return state

    def solve(self, problem: dsl.Model, ctx: Context) -> None:
        run_state = self._initialize_solving(problem, ctx)

        while ctx.budget.remaining > 0:
            self.iterate(run_state, ctx)

    # Dimensionless interpolation conditioning safeguard.
    _condition_limit: ClassVar[float] = 1e8

    @staticmethod
    def _bounds(problem: dsl.Model) -> tuple[np.ndarray, np.ndarray]:
        lower = np.asarray(problem.lower_bounds(), dtype=float)
        upper = np.asarray(problem.upper_bounds(), dtype=float)
        if np.isnan(lower).any() or np.isnan(upper).any() or np.any(lower >= upper):
            raise GeometryError(
                "Each decision coordinate needs a nonempty interval; "
                "eliminate fixed variables first."
            )
        return lower, upper

    @classmethod
    def _project(
        cls, point: npt.ArrayLike, center: npt.ArrayLike, radius: float, problem: dsl.Model
    ) -> np.ndarray:
        """Project into the ball/box without an absolute inward epsilon.

        The center is feasible, so box projection cannot increase distance from
        it. At a reached endpoint, one representable step toward the center
        avoids introducing a new exact-boundary point when the center is interior.
        """
        lower, upper = cls._bounds(problem)
        center = np.asarray(center, dtype=float)
        point = np.asarray(point, dtype=float)
        if not np.isfinite(center).all() or np.any(center < lower) or np.any(center > upper):
            raise GeometryError("The trust-region center must satisfy the problem's box bounds.")
        if not np.isfinite(point).all() or not np.isfinite(radius) or radius <= 0:
            raise GeometryError("A finite candidate and a positive finite radius are required.")
        step = point - center
        length = np.linalg.norm(step)
        if length > radius:
            point = center + step * ((radius / length) * (1 - 8 * np.finfo(float).eps))
        point = np.clip(point, lower, upper)
        at_lower = (point == lower) & (center > lower)
        at_upper = (point == upper) & (center < upper)
        point[at_lower] = np.nextafter(lower[at_lower], center[at_lower])
        point[at_upper] = np.nextafter(upper[at_upper], center[at_upper])
        # Account for rounding in center + step, without expanding the radius.
        length = np.linalg.norm(point - center)
        if length > radius:
            point = np.clip(
                center + (point - center) * ((radius / length) * (1 - 8 * np.finfo(float).eps)),
                lower,
                upper,
            )
        # When |center| is large relative to radius, adding a rescaled step can
        # round back to exactly the same out-of-ball coordinate. Move by actual
        # representable values toward the center instead of relaxing the radius.
        for _ in range(4):
            if np.linalg.norm(point - center) <= radius:
                break
            point = np.nextafter(point, center)
        if np.linalg.norm(point - center) > radius:
            raise GeometryError("Cannot represent a projected point inside the trust region.")
        return point

    @staticmethod
    def _two_offsets(positive: float, negative: float) -> tuple[float, float]:
        """Two separated offsets; use one-sided interpolation near a boundary."""
        reach = max(positive, negative)
        if reach <= 0 or not np.isfinite(reach):
            raise GeometryError("No feasible displacement along this direction.")
        if min(positive, negative) >= 0.25 * reach:
            return positive, -negative
        extent = positive if positive >= negative else -negative
        return extent, 0.5 * extent

    def _axis_points(self, center: npt.ArrayLike, radius: float, problem: dsl.Model) -> np.ndarray:
        lower, upper = self._bounds(problem)
        center = np.asarray(center, dtype=float)
        points = [center.copy()]
        for i in range(problem.dim):
            positive = min(radius, upper[i] - center[i])
            negative = min(radius, center[i] - lower[i])
            for offset in self._two_offsets(positive, negative):
                point = center.copy()
                point[i] += offset
                points.append(self._project(point, center, radius, problem))
        return np.asarray(points)

    def _directional_points(
        self,
        center: npt.ArrayLike,
        radius: float,
        problem: dsl.Model,
        basis: np.ndarray,
        reused: npt.ArrayLike,
    ) -> np.ndarray:
        lower, upper = self._bounds(problem)
        center = np.asarray(center, dtype=float)
        points = [center.copy()]
        for i, direction in enumerate(basis):
            positive = negative = radius
            for j, component in enumerate(direction):
                if component > 0:
                    positive = min(positive, (upper[j] - center[j]) / component)
                    negative = min(negative, (center[j] - lower[j]) / component)
                elif component < 0:
                    positive = min(positive, (lower[j] - center[j]) / component)
                    negative = min(negative, (center[j] - upper[j]) / component)
            pair = [
                self._project(center + offset * direction, center, radius, problem)
                for offset in self._two_offsets(positive, negative)
            ]
            if i == 0:
                # The first point's cached observations must match its coordinate.
                other = max(pair, key=lambda point: np.linalg.norm(point - reused))
                pair = [np.asarray(reused, dtype=float).copy(), other]
            points.extend(pair)
        return np.asarray(points)

    @classmethod
    def _design(cls, offsets: npt.ArrayLike, dim: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Scale coordinates before checking rank/conditioning and solving."""
        offsets = np.asarray(offsets, dtype=float).reshape(-1, dim)
        if offsets.shape != (2 * dim + 1, dim) or not np.isfinite(offsets).all():
            raise GeometryError("Expected 2*d+1 finite interpolation displacements.")
        scale = np.max(np.abs(offsets), axis=0)
        if np.any(scale == 0):
            raise GeometryError("Interpolation points do not span all decision coordinates.")
        z = offsets / scale
        matrix = np.column_stack([np.ones(len(z)), z, z * z])
        singular = np.linalg.svd(matrix, compute_uv=False)
        if singular[-1] <= singular[0] / cls._condition_limit:
            raise GeometryError("Interpolation matrix is singular or numerically unstable.")
        return matrix, scale, float(singular[0] / singular[-1])


def clamp_with_epsilon(
    val: float, lower_bound: float, upper_bound: float, epsilon: float = 0.01
) -> float:
    """Clamp a value within bounds while avoiding exact boundary values.

    Adds a small epsilon to the lower bound or subtracts it from the upper bound
    if `val` lies outside the specified range.

    Args:
        val (float): The value to clamp.
        lower_bound (float): Minimum acceptable value.
        upper_bound (float): Maximum acceptable value.
        epsilon (float, optional): Small margin to avoid returning exact boundary
            values. Defaults to 0.01.

    Returns:
        float: The adjusted value, guaranteed to lie strictly within the bounds.
    """
    if val <= lower_bound:
        return lower_bound + epsilon
    if val >= upper_bound:
        return upper_bound - epsilon
    return val
