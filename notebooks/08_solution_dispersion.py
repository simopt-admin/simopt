# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 08 · How Much Do Returned Solutions Vary?
#
# SimOpt's diagnostics describe the **score** of the solution a solver returns,
# $f(\hat{x})$, across macroreplications: progress curves, solvability profiles,
# terminal distributions. They do not describe the returned **answer** $\hat{x}$
# itself. Two runs can return very different policies with nearly the same
# estimated cost — which matters if you have to implement one of them.
#
# Felice, Shashaani, Eckman & Sanchez (WSC 2024, "Repeatedly Solving Similar
# Simulation-Optimization Problems") plot the range of returned first-stage
# solutions across macroreplications and observe that the values "vary
# dramatically across macroreplications". The `solution_dispersion` analysis
# turns that figure into summary statistics with bootstrap confidence
# intervals:
#
# - **mean pairwise distance** between returned solutions — the disagreement
#   you see when running the solver twice;
# - **mean distance to the centroid** of the returned solutions;
# - **mean distance to a reference** solution (opt-in via `x_ref=`), and
#   the fraction of runs landing within a chosen radius of it;
# - **coordinate ranges** (the Felice et al. figure), means, SDs and IQRs in
#   raw units;
# - **identical-pair fraction** — how often two runs return exactly the same
#   solution, the natural agreement summary for discrete problems (shown in
#   summaries only when discrete coordinates exist).

# %%
import matplotlib.pyplot as plt

from simopt.analysis.solution_dispersion import SolutionDispersion, analyze
from simopt.analysis.terminal_progress import TerminalProgress
from simopt.experiment import Experiment
from simopt.experiment.api import SimulationConfig, run
from simopt.models.sscont import SSContMinCost
from simopt.options import ConfidenceIntervalOptions, CrnOptions
from simopt_solvers import ASTRODF, NelderMead

# %% [markdown]
# ## Run two solvers on an (s, S) inventory problem
#
# The decision vector is $(s, S - s)$: reorder point and order gap. Ten
# macroreplications at budget 500 keep this notebook fast; use more
# macroreplications for stable dispersion estimates. Intervals are
# approximate at small macroreplication counts and are not reported below
# five.

# %%
simulation_config = SimulationConfig(n_mreps=10, n_preps=20, n_preps_x0_xstar=30)
ci_options = ConfidenceIntervalOptions(n_bootstraps=100)
problem = SSContMinCost(fixed_factors={"budget": 500})
experiments = [
    Experiment(solver=ASTRODF(), problem=problem),
    Experiment(solver=NelderMead(), problem=problem),
]
results = run(experiments, simulation_config)

# %% [markdown]
# ## The score view (existing diagnostic)
#
# Terminal objective distributions first: how much the *cost* of the returned
# policy varies across runs.

# %%
TerminalProgress(plot_type="box").plot(results, experiments)
plt.show()

# %% [markdown]
# ## The answer view (solution dispersion)
#
# One call per experiment. Distances use the default `"x0_xstar"` scale
# ($|x^* - x_0|$ per coordinate), so the scaled distance from $x_0$ to $x^*$
# is $\sqrt{d}$ ($\sqrt{2}$ here); each coordinate's scale is floored at
# 5% of the largest coordinate movement, so coordinates that barely moved
# from $x_0$ to $x^*$ do not dominate every distance. Use
# `scale="x0_xstar_scalar"` to scale every coordinate by
# $\|x^* - x_0\|$ instead (scaled $x_0$-to-$x^*$ distance exactly 1, but
# a large-unit coordinate then dominates), `scale="raw"` for distances in
# the problem's own units, or pass explicit per-coordinate scales.

# %%
for result, experiment in zip(results, experiments, strict=True):
    dispersion = analyze(result, ci_options, CrnOptions())
    print(experiment.solver.name)
    print(dispersion.summary())
    print()

# %% [markdown]
# The scatter plot shows every returned policy in solution space, coloured by
# normalized objective: distant points with similar colours are different
# answers with similar scores. The black `x` is $x_0$ and the open marker is
# each solver's centroid. (Pass `x_ref=` to the config to also mark a
# reference solution.)

# %%
SolutionDispersion().plot(results, experiments)
plt.show()

# %% [markdown]
# ## Reading the numbers
#
# - A large pairwise distance with a tight terminal objective distribution
#   means the solver's answer is not pinned down by the budget, even though
#   its score looks stable. Implementing one run's policy is then a choice
#   among near-equal alternatives, not a settled answer.
# - Reference distances are opt-in via `x_ref=`. They are not reported
#   against $x^*$ by default: when a problem has no known optimum, $x^*$ is
#   the best solution found in the experiment group — often one of the
#   returned solutions itself — so those distances would be optimistic.
#   Pass an independently found reference for an honest version, and lean
#   on the pairwise/centroid summaries otherwise.
# - Confidence intervals resample macroreplications only: dispersion depends
#   on which solutions were returned, not on post-replication noise. They
#   are approximate at small macroreplication counts (the centroid interval
#   in particular is uncorrected and undercovers), and none are reported
#   below five macroreplications.
