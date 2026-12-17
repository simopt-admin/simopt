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
# ============================================================
# Solvers
# ============================================================

solver_abbr_names = [
    "SQPASTRODF",
    "SQPASTRODF",
]

solver_factors = [
    {
        "feas_tol": 1e-5,
        "use_gradients": False,
        "sampling_method": "adaptive",
        "ps_sufficient_reduction": 0,
        "mu": 0.1,
        "nu": .001,
        #"easy_solve_tangent": True,
        #"easy_solve_normal":True,
        "tau_1":2.0,
        "tau_2": 1.0,
        "sigma_min":10,
        "a_normal": 0.9,
        "a_tangent": 0.1,
        "eta_2": 0.5,
        "gamma_1": 3,
        "sigma_min": 10,
        "reuse_interpolation_set": True,
        "dist_threshold": 20,
        "delta_0": 1,
        "dogleg": True,
        "kappa_scale": 100,
    },
    {
        "feas_tol": 1e-5,
        "use_gradients": False,
        "sampling_method": "adaptive",
        "ps_sufficient_reduction": 0,
        "mu": 0.1,
        "nu": .001,
        #"easy_solve_tangent": True,
        #"easy_solve_normal":True,
        "tau_1":2.0,
        "tau_2": 1.0,
        "sigma_min":10,
        "a_normal": 0.9,
        "a_tangent": 0.1,
        "eta_2": 0.5,
        "gamma_1": 3,
        "sigma_min": 10,
        "reuse_interpolation_set": True,
        "dist_threshold": 20,
        "delta_0": 1,
        "dogleg": True,
        "kappa_scale": 100,
        "adaptive_barrier":False
    },
]



# ============================================================
# SAN problems
# ============================================================

#problem_renames = list(san_experiments)
problem_abbr_names = ["SAN-4"]
initial_sol = (
    20.0, 2.0, 2.0,
    20.0, 2.0, 2.0,
    2.0, 20.0, 2.0,
    2.0, 2.0, 20.0, 20.0
)
problem_factors = [{"initial_solution": initial_sol}]
#problem_factors = [{}]
solver_renames = ["theta_fixed", "theta_adapt"]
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
# Initialize an instance of the experiment class.
from simopt.experiment_base import ProblemsSolvers

mymetaexperiment = ProblemsSolvers(
    solver_names=solver_abbr_names, 
    problem_names=problem_abbr_names, 
    solver_factors = solver_factors, 
    problem_factors = problem_factors,
    solver_renames = solver_renames
    #problem_renames = problem_renames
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
        floor_feas=True,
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
