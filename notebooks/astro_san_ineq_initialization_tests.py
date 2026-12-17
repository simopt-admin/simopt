# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python [conda env:base] *
#     language: python
#     name: conda-base-py
# ---

# %% [markdown]
# # SAN: sensitivity to initial solutions
#
# Compare CASTRODF (SQP-ASTRO-DF) and COBYQA on five SAN-4 networks at several starting points. Within each network, only the initial solution changes: the arc costs, network topology, constraint budget and simulation budget remain fixed. Solver settings, replication counts and plotting options are retained from the original notebook.
#
# The default suite uses five starts per network (25 problem variants, 50 solver–problem pairs). Additional starts can be enabled in the configuration cell. For the budget inequality `sum(c_i / x_i) <= total_cost`, an under-budget start is feasible, even if it is far from the budget boundary. Both signed residuals and inequality violations are reported below; absolute residuals are also useful if comparing an equality-budget formulation.

# %% [markdown]
# ## Append SimOpt Path
#
# Since the notebook is stored in simopt/notebooks, we need to append the parent simopt directory to the system path to import the necessary modules later on.

# %%
import sys
from pathlib import Path

# Take the current directory, find the parent, and add it to the system path
sys.path.append(str(Path.cwd().parent))

# %% [markdown]
# ## Configuration Parameters
#
# This section defines the core parameters for the demo.
#
# To query model/problem/solver names, run `python scripts/list_directories.py`

# %%
#set up san arcs

import numpy as np


# ============================================================
# Network 1: Default SAN network
# ============================================================

arcs_1 = [
    (1, 2),
    (1, 3),
    (2, 3),
    (2, 4),
    (2, 6),
    (3, 6),
    (4, 5),
    (4, 7),
    (5, 6),
    (5, 8),
    (6, 9),
    (7, 8),
    (8, 9),
]

costs_1 = (
    1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
)


# ============================================================
# Network 2: Small diamond
# Early arcs are expensive
# ============================================================

arcs_2 = [
    (1, 2),
    (1, 3),
    (2, 4),
    (3, 4),
    (2, 5),
    (3, 5),
    (4, 6),
    (5, 6),
]

costs_2 = (
    3.0, 3.0,      # arcs out of source
    2.0, 2.0,
    2.0, 2.0,
    1.0, 1.0,      # arcs into sink
)


# ============================================================
# Network 3: Deep network with shortcuts
# Later arcs are more expensive
# ============================================================

arcs_3 = [
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (1, 4),   # shortcut
    (2, 6),   # shortcut
    (4, 8),   # shortcut
]

costs_3 = (
    0.75,
    1.00,
    1.00,
    1.50,
    2.00,
    2.50,
    3.00,
    0.75,
    1.25,
    2.50,
)


# ============================================================
# Network 4: Wide parallel network
# Alternating low/high arc costs
# ============================================================

arcs_4 = [
    (1, 2),
    (1, 3),
    (1, 4),

    (2, 5),
    (2, 6),

    (3, 5),
    (3, 6),

    (4, 6),
    (4, 7),

    (5, 8),
    (6, 8),
    (7, 8),
]

costs_4 = (
    0.5, 2.0, 0.5,
    2.0, 0.5,
    2.0, 0.5,
    2.0, 0.5,
    2.0, 0.5, 2.0,
)


# ============================================================
# Network 5: Larger mesh
# More heterogeneous cost structure
# ============================================================

arcs_5 = [
    (1, 2),
    (1, 3),
    (1, 4),

    (2, 5),
    (2, 6),

    (3, 5),
    (3, 6),
    (3, 7),

    (4, 6),
    (4, 7),

    (5, 8),

    (6, 8),
    (6, 9),

    (7, 9),

    (8, 10),
    (9, 10),
]

costs_5 = (
    1.0, 1.0, 1.0,
    1.5, 3.0,
    1.5, 3.0, 1.5,
    3.0, 1.5,
    1.0,
    2.5, 3.0,
    2.5,
    1.0, 1.0,
)


# %%
def make_san_problem_factors(
    arcs,
    num_nodes,
    arc_costs,
    budget=1000,
    x0_value=8.0,
    cost_multiplier=1.25,
    reference_x0=8.0,
):
    """Build matching SAN model/problem factors for a network."""

    n_arcs = len(arcs)
    arc_costs = tuple(float(c) for c in arc_costs)

    if len(arc_costs) != n_arcs:
        raise ValueError(
            f"Need one cost per arc: "
            f"{n_arcs} arcs but {len(arc_costs)} costs."
        )

    arc_means = (1.0,) * n_arcs

    # Allow either uniform or heterogeneous starting points.
    if np.isscalar(x0_value):
        initial_solution = (float(x0_value),) * n_arcs
    else:
        initial_solution = tuple(float(x) for x in x0_value)

    if len(initial_solution) != n_arcs:
        raise ValueError("Incorrect initial solution dimension.")

    if any(not np.isfinite(x) or x <= 0 for x in initial_solution):
        raise ValueError("Initial arc means must be positive.")

    # Fixed constraint budget, independent of starting point.
    reference_cost = sum(
        c / reference_x0
        for c in arc_costs
    )

    total_cost = cost_multiplier * reference_cost

    return {
        "budget": budget,
        "total_cost": total_cost,

        # Problem factors
        "initial_solution": initial_solution,
        "arc_costs": arc_costs,

        # Model factors
        "arcs": arcs,
        "num_nodes": num_nodes,
        "arc_means": arc_means,
    }


# %%
# ============================================================
# Network and initial-solution configurations
# ============================================================

networks = {
    "SAN-Default-13": (arcs_1, 9, costs_1),
    "SAN-Diamond-8": (arcs_2, 6, costs_2),
    "SAN-Deep-10": (arcs_3, 8, costs_3),
    "SAN-Wide-12": (arcs_4, 8, costs_4),
    "SAN-Mesh-16": (arcs_5, 10, costs_5),
}

# Fixed for every start within a network.
reference_x0 = 8.0
cost_multiplier = 1.25
simulation_budget = 1000


def make_initial_solutions(arc_costs):
    """Construct the proposed positive starting points for a network."""
    costs = np.asarray(arc_costs, dtype=float)
    d = len(costs)
    rng = np.random.default_rng(42)

    return {
        "baseline": (8.0,) * d,
        "severely_over_budget": (0.5,) * d,
        "severely_under_budget": (64.0,) * d,
        "alternating": tuple(np.where(np.arange(d) % 2 == 0, 1.0, 32.0)),
        "expensive_arc_infeasibility": tuple(2.0 * np.min(costs) / costs),
        # Additional optional starting points
        "budget_boundary": (reference_x0 / cost_multiplier,) * d,
        "moderately_over_budget": (4.0,) * d,
        "over_budget": (2.0,) * d,
        "very_over_budget": (1.0,) * d,
        "moderately_under_budget": (16.0,) * d,
        "under_budget": (32.0,) * d,
        "increasing": tuple(np.geomspace(0.5, 32.0, d)),
        "decreasing": tuple(np.geomspace(32.0, 0.5, d)),
        "random": tuple(np.exp(rng.uniform(np.log(0.5), np.log(32.0), d))),
    }


# Default: the five prioritized experiments for each network.
selected_starts = [
    "baseline",
    "severely_over_budget",
    "severely_under_budget",
    "alternating",
    "expensive_arc_infeasibility",
]

# Uncomment to run every proposed starting point instead (70 variants).
# selected_starts = list(make_initial_solutions(costs_1))

# To run only a subset of networks, edit this list.
selected_networks = list(networks)

san_experiments = {}
for network_name in selected_networks:
    arcs, num_nodes, costs = networks[network_name]
    initial_solutions = make_initial_solutions(costs)

    for start_name in selected_starts:
        experiment_name = f"{network_name}-{start_name}"
        san_experiments[experiment_name] = make_san_problem_factors(
            arcs=arcs,
            num_nodes=num_nodes,
            arc_costs=costs,
            budget=simulation_budget,
            x0_value=initial_solutions[start_name],
            cost_multiplier=cost_multiplier,
            reference_x0=reference_x0,
        )

    # Confirm that the budget and all other factors are identical across starts.
    variants = [san_experiments[f"{network_name}-{name}"] for name in selected_starts]
    fixed_factors = {k: v for k, v in variants[0].items() if k != "initial_solution"}
    assert all(
        {k: v for k, v in factors.items() if k != "initial_solution"} == fixed_factors
        for factors in variants
    )

print(f"Configured {len(san_experiments)} SAN problem variants.")

# %%
# ============================================================
# Solvers
# ============================================================

solver_abbr_names = [
    "CASTRODF",
    "COBYQA",
]

solver_factors = [
    {
        "feas_tol": 1e-5,
        "easy_solve_tangent": True,
        "use_gradients": False,
        "sampling_method": "adaptive",
        "ps_sufficient_reduction": 0,
        "easy_solve_normal": True,
        "mu": 0.1,
        "nu": .001,
        "tau_1":2.0,
        "tau_2": 1.0,
        "sigma_min":10,
        "a_normal": 0.9,
        "a_tangent": 0.1,
        "eta_2": 0.5,
        "gamma_1": 3,
        "sigma_min": 10,
        "reuse_interpolation_set": True,
        "recenter_mode": "shift",
        "theta_decrease": 0.9999,
        "dist_threshold": 20,
        "delta_0": 1,
    },
    {
        "sample_size": 5,
        "feas_tol": 1e-5,
    },
]


# ============================================================
# SAN problems
# ============================================================

problem_renames = list(san_experiments)
problem_abbr_names = ["SAN-4"] * len(problem_renames)
problem_factors = [san_experiments[name] for name in problem_renames]


# ============================================================
# Experiment size
# ============================================================

num_macroreps = 10
num_postreps = 50
num_postreps_init_opt = 50

# %% [markdown]
# ## Initial feasibility diagnostics
#
# `Rel. viol.` is the positive-part budget residual divided by the fixed cost limit. `Rel. |res.|` is the absolute residual divided by the limit; it measures distance from the budget boundary in residual units, not distance in decision space. For the inequality formulation, only the former measures budget infeasibility. All proposed coordinates are positive; the installed SAN implementation may impose additional bounds.

# %%
# Inspect starting points before launching simulations.
# Assumes the SAN budget constraint is sum(c_i / x_i) - total_cost <= 0.
print(f"{'Problem':58s} {'Cost':>9s} {'Limit':>9s} {'Residual':>10s} "
      f"{'Rel. viol.':>11s} {'Rel. |res.|':>12s} {'Budget status':>14s}")
print("-" * 135)
for name, factors in san_experiments.items():
    x0 = np.asarray(factors["initial_solution"], dtype=float)
    costs = np.asarray(factors["arc_costs"], dtype=float)
    total_cost = factors["total_cost"]
    initial_cost = np.sum(costs / x0)
    residual = initial_cost - total_cost
    relative_violation = max(0.0, residual) / total_cost
    relative_abs_residual = abs(residual) / total_cost
    status = "over budget" if residual > 1e-10 else (
        "under budget" if residual < -1e-10 else "on boundary"
    )
    print(f"{name:58s} {initial_cost:9.3f} {total_cost:9.3f} {residual:10.3f} "
          f"{relative_violation:11.1%} {relative_abs_residual:12.1%} {status:>14s}")

n_pairs = len(problem_renames) * len(solver_abbr_names)
print(f"\n{n_pairs} solver–problem pairs; {n_pairs * num_macroreps} macroreplications.")
print("Check starting points against any additional model bounds before running.")

# %%
# Initialize an instance of the experiment class.
from simopt.experiment_base import ProblemsSolvers

mymetaexperiment = ProblemsSolvers(
    solver_names=solver_abbr_names, 
    problem_names=problem_abbr_names, 
    solver_factors = solver_factors, 
    problem_factors = problem_factors,
    problem_renames = problem_renames
)

# Write to log file.
mymetaexperiment.log_group_experiment_results()

# %%
# Run a fixed number of macroreplications of each solver on each problem.
mymetaexperiment.run(n_macroreps=num_macroreps)

# %%
print("Post-processing results.")
# Run a fixed number of postreplications at all recommended solutions.
mymetaexperiment.post_replicate(n_postreps=num_postreps)

# %%
print("Post-normalizing results.")

# Find an optimal solution x* for normalization.
mymetaexperiment.post_normalize(n_postreps_init_opt=num_postreps_init_opt)

# %%
#mymetaexperiment.report_group_statistics()

# %%
# Produce basic plots.

from simopt.experiment_base import (
    plot_area_scatterplots,  # noqa: F401
    plot_feasibility_progress,  # noqa: F401
    plot_progress_curves,  # noqa: F401
    plot_solvability_cdfs,  # noqa: F401
    plot_solvability_profiles,  # noqa: F401
    plot_terminal_feasibility,  # noqa: F401
    plot_terminal_progress,  # noqa: F401
    plot_terminal_scatterplots, 
    plot_det_feasibility,
    plot_det_terminal_feasibility,
    PlotType # noqa: F401
)


# %%
# plot merit progress curves for each problem variation
def _print_path(plot_path: list[Path]) -> None:
    print(f"Plot saved to {plot_path!s}")


_print_path(
    plot_det_feasibility(
        experiments=mymetaexperiment.experiments, 
        score_type = "merit",  
        feas_tol_upper = .01,
        feas_tol_lower = 1e-5,
        save_as_pickle = True,
        log_scale = True,
        floor_feas = True
    )
)

print("Plotting complete!")


# %%
# plot objective vs feasibility for each problem variation
def _print_path(plot_path: list[Path]) -> None:
    print(f"Plot saved to {plot_path!s}")


_print_path(
    plot_det_terminal_feasibility(
        experiments=mymetaexperiment.experiments,  
        score_type = "norm", 
        feas_tol = 1e-5,
        log_scale = True,
        floor_feas=False,
        #plot_zero = True,
        save_as_pickle=True,
    )
)

print("Plotting complete!")


# %%
# plot terminal objective for each problem 
def _print_path(plot_path: list[Path]) -> None:
    print(f"Plot saved to {plot_path!s}")


n_problems = len(mymetaexperiment.experiments[0])

for problem_idx in range(n_problems):
    experiments = [
        solver_experiments[problem_idx]
        for solver_experiments in mymetaexperiment.experiments
    ]

    _print_path(
        plot_terminal_progress(
            experiments=experiments,
            plot_type=PlotType.VIOLIN,
            normalize=False,
            all_in_one=True,
            save_as_pickle=True,
        )
    )

print("Plotting complete!")

# %%
