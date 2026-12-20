"""Analysis and plotting of dispersion of terminal recommended solutions.

SimOpt's other diagnostics summarise the objective value of the solution a
solver returns, f(x-hat), across macroreplications. This module summarises
the returned solution x-hat itself: how far apart the answers from repeated
runs are, in solution space. Felice, Shashaani, Eckman & Sanchez (WSC 2024,
"Repeatedly Solving Similar Simulation-Optimization Problems") plot the
range of returned first-stage solutions across macroreplications (their
Figures 5b and 6b) and note that the values "vary dramatically across
macroreplications"; this diagnostic turns that one-off figure into reusable
summary statistics with bootstrap confidence intervals.

The headline summaries need no reference optimum: the mean pairwise distance
between returned solutions (the disagreement a user sees when running a
solver twice) and the mean distance to their centroid. Distances to a
reference solution are opt-in via ``x_ref``: the obvious default,
``xstar``, is optimistic by construction when a problem has no known
optimum, because it is then the best post-replicated solution found in the
experiment group, often one of the very solutions being summarised. A
diagnostic should not report a known-biased number by default, so pass an
independently found ``x_ref`` to get reference distances.

Solution-dispersion statistics depend only on which solutions were
returned, not on post-replication noise in their objective estimates, so
the bootstrap resamples macroreplications only; the inner-level
(post-replicate) resampling used by the objective-space bootstrap does not
apply. In bootstrap replicates, pairs drawn from the same original
macroreplication are skipped when computing pairwise summaries: duplicated
points would otherwise contribute zero distances and bias pairwise
statistics low. Skipping same-index pairs removes that bias exactly in
expectation for pairwise-distance and identical-pair statistics (the naive
bootstrap pairwise mean is shrunk by exactly a factor of 1 - 1/M). The
centroid-distance interval is not corrected: duplicated points pull the
resample centroid toward themselves, its bootstrap distribution is biased
low, and it undercovers at small M. Read it as approximate. All intervals
are approximate at small M, and none are reported below M = 5
macroreplications, where bootstrap distributions are too coarse to support
them. The default scale is also held fixed across bootstrap replicates,
even though it is derived from the experiment group when the problem has
no known optimum; the intervals therefore do not include uncertainty in
choosing it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from scipy.spatial.distance import pdist, squareform

from mrg32k3a.mrg32k3a import MRG32k3a
from simopt.experiment.api import AnalysisInput, PlotConfig
from simopt.experiment.experiment import Experiment
from simopt.logging import Logger, null_logger
from simopt.options import (
    DEFAULT_CRN_OPTIONS,
    ConfidenceIntervalOptions,
    CrnOptions,
)

from .bootstrap import compute_bootstrap_conf_int
from .common import styled_group_entries, validate_ci_options

# Floor for the default x0_xstar scale, as a fraction of the largest
# coordinate movement; see _resolve_scale.
_SCALE_FLOOR_FRACTION = 0.05


@dataclass(frozen=True, eq=False)
class SolutionDispersionResult:
    """Result of a solution-dispersion analysis.

    Attributes:
        n_macroreps: Number of macroreplications (returned solutions).
        dim: Dimension of the solution space.
        solutions: Terminal recommended solutions, shape (n_macroreps, dim).
        normalized_objectives: Normalized objective of each terminal
            solution, shape (n_macroreps,).
        coordinate_mean: Per-coordinate mean, in raw units.
        coordinate_std: Per-coordinate standard deviation (ddof=1), in raw
            units; NaN when n_macroreps == 1.
        coordinate_iqr: Per-coordinate interquartile range, in raw units;
            NaN when n_macroreps == 1.
        coordinate_min: Per-coordinate minimum, in raw units. Together with
            coordinate_max this is the solution range plotted by Felice
            et al. (WSC 2024).
        coordinate_max: Per-coordinate maximum, in raw units.
        centroid: Coordinate-wise mean of the returned solutions.
        centroid_distance_mean: Mean scaled distance to the centroid.
        centroid_distance_median: Median scaled distance to the centroid.
        pairwise_distance_mean: Mean scaled distance over all pairs of
            returned solutions; NaN when n_macroreps == 1.
        pairwise_distance_median: Median scaled pairwise distance.
        pairwise_distance_iqr: Interquartile range of scaled pairwise
            distances.
        reference: Reference solution supplied via ``x_ref``, or None when
            no reference was supplied (reference summaries are opt-in).
        reference_distance_mean: Mean scaled distance to the reference,
            or None without ``x_ref``.
        reference_distance_median: Median scaled distance to the
            reference, or None without ``x_ref``.
        reference_within: Mapping from radius to the fraction of returned
            solutions within that scaled distance of the reference;
            empty without ``x_ref``.
        identical_pair_fraction: Fraction of pairs returning exactly equal
            solutions; NaN when n_macroreps == 1.
        discrete_identical_pair_fraction: Fraction of pairs agreeing exactly
            on every discrete coordinate, or None when no discrete
            coordinates were specified.
        initial_solution: The initial solution x0, for plotting.
        scale: Per-coordinate scale used for scaled distances.
        scale_source: Where the scale came from: "x0_xstar",
            "x0_xstar_fallback" (some coordinates hit the scale floor;
            see scale_fallback_coordinates), "x0_xstar_scalar" (every
            coordinate scaled by ||xstar - x0||), "x0_xstar_scalar_fallback"
            (xstar == x0, raw units), "raw", or "custom".
        scale_fallback_coordinates: Coordinates whose |xstar - x0| fell
            below the scale floor (5% of the largest coordinate
            movement), and whose scale is that floor instead. Empty
            unless scale_source is "x0_xstar_fallback". When
            xstar == x0 every coordinate is listed and the scale is
            raw units (1 per coordinate), not a floor.
        lb_pairwise_distance_mean: Bootstrap CI lower bound, if computed.
        ub_pairwise_distance_mean: Bootstrap CI upper bound, if computed.
        lb_centroid_distance_mean: Bootstrap CI lower bound, if computed.
        ub_centroid_distance_mean: Bootstrap CI upper bound, if computed.
        lb_reference_distance_mean: Bootstrap CI lower bound, if computed.
        ub_reference_distance_mean: Bootstrap CI upper bound, if computed.
        lb_identical_pair_fraction: Bootstrap CI lower bound, if computed.
        ub_identical_pair_fraction: Bootstrap CI upper bound, if computed.
    """

    n_macroreps: int
    dim: int
    solutions: np.ndarray
    normalized_objectives: np.ndarray
    coordinate_mean: np.ndarray
    coordinate_std: np.ndarray
    coordinate_iqr: np.ndarray
    coordinate_min: np.ndarray
    coordinate_max: np.ndarray
    centroid: np.ndarray
    centroid_distance_mean: float
    centroid_distance_median: float
    pairwise_distance_mean: float
    pairwise_distance_median: float
    pairwise_distance_iqr: float
    reference: np.ndarray | None
    reference_distance_mean: float | None
    reference_distance_median: float | None
    reference_within: dict[float, float]
    identical_pair_fraction: float
    discrete_identical_pair_fraction: float | None
    initial_solution: np.ndarray
    scale: np.ndarray
    scale_source: str
    scale_fallback_coordinates: tuple[int, ...] = ()
    lb_pairwise_distance_mean: float | None = None
    ub_pairwise_distance_mean: float | None = None
    lb_centroid_distance_mean: float | None = None
    ub_centroid_distance_mean: float | None = None
    lb_reference_distance_mean: float | None = None
    ub_reference_distance_mean: float | None = None
    lb_identical_pair_fraction: float | None = None
    ub_identical_pair_fraction: float | None = None

    def summary(self) -> str:
        """Return a short human-readable summary of the dispersion."""

        def with_ci(value: float, lb: float | None, ub: float | None) -> str:
            if lb is None or ub is None:
                return f"{value:.4g}"
            return f"{value:.4g} [{lb:.4g}, {ub:.4g}]"

        lines = [
            f"Terminal solution dispersion over {self.n_macroreps} macroreplications "
            f"(scale: {self.scale_source})",
            "  mean pairwise distance: "
            + with_ci(
                self.pairwise_distance_mean,
                self.lb_pairwise_distance_mean,
                self.ub_pairwise_distance_mean,
            ),
            "  mean distance to centroid: "
            + with_ci(
                self.centroid_distance_mean,
                self.lb_centroid_distance_mean,
                self.ub_centroid_distance_mean,
            ),
        ]
        if self.reference is not None and self.reference_distance_mean is not None:
            lines.append(
                "  mean distance to reference: "
                + with_ci(
                    self.reference_distance_mean,
                    self.lb_reference_distance_mean,
                    self.ub_reference_distance_mean,
                )
            )
        if self.discrete_identical_pair_fraction is not None:
            lines.append(
                "  identical-pair fraction: "
                + with_ci(
                    self.identical_pair_fraction,
                    self.lb_identical_pair_fraction,
                    self.ub_identical_pair_fraction,
                )
            )
            lines.append(
                "  discrete-coordinate agreement fraction: "
                f"{self.discrete_identical_pair_fraction:.4g}"
            )
        lines.append(
            "  coordinate ranges: "
            f"{[float(f'{v:.4g}') for v in self.coordinate_min]} to "
            f"{[float(f'{v:.4g}') for v in self.coordinate_max]}"
        )
        return "\n".join(lines)


def _terminal_solutions(
    analysis_input: AnalysisInput,
) -> tuple[np.ndarray, np.ndarray]:
    terminal = analysis_input.mean_df.groupby("mrep").last()
    if len(terminal) == 0:
        raise ValueError("analysis input contains no macroreplications.")
    raw_solutions = [tuple(x) for x in terminal["solution"]]
    if len({len(x) for x in raw_solutions}) != 1:
        raise ValueError("terminal solutions must all have the same dimension.")
    solutions = np.array(raw_solutions, dtype=float)
    if not np.all(np.isfinite(solutions)):
        raise ValueError("terminal solutions contain non-finite coordinates.")
    objectives = terminal["normalized_objective"].to_numpy(dtype=float)
    if not np.all(np.isfinite(objectives)):
        raise ValueError("terminal normalized objectives contain non-finite values.")
    return solutions, objectives


def _resolve_scale(
    analysis_input: AnalysisInput,
    dim: int,
    scale: Sequence[float] | Literal["x0_xstar", "x0_xstar_scalar", "raw"],
) -> tuple[np.ndarray, str, tuple[int, ...]]:
    if isinstance(scale, str):
        if scale == "raw":
            return np.ones(dim), "raw", ()
        if scale not in ("x0_xstar", "x0_xstar_scalar"):
            raise ValueError(
                "scale must be 'x0_xstar', 'x0_xstar_scalar', 'raw', or per-coordinate scales."
            )
        x0 = np.asarray(analysis_input.x0, dtype=float)
        xstar = np.asarray(analysis_input.xstar, dtype=float)
        if x0.shape != (dim,) or xstar.shape != (dim,):
            raise ValueError("x0 and xstar must match the solution dimension.")
        if not np.all(np.isfinite(xstar)):
            raise ValueError("xstar contains non-finite coordinates.")
        if scale == "x0_xstar_scalar":
            # One scale for every coordinate: ||xstar - x0||. The scaled
            # distance from x0 to xstar is then exactly 1, which is the
            # easier interpretation, but a coordinate with large units
            # dominates every distance and a barely-moved coordinate is
            # not floored separately. Offered so maintainers/users can
            # compare against the per-coordinate default; see analyze.
            norm = float(np.linalg.norm(xstar - x0))
            if norm == 0.0:
                return np.ones(dim), "x0_xstar_scalar_fallback", tuple(range(dim))
            return np.full(dim, norm), "x0_xstar_scalar", ()
        movement = np.abs(xstar - x0)
        # A coordinate the solver barely moved from x0 to xstar would get
        # a tiny scale and dominate every distance (movement 1e-3 against
        # a largest movement of 10 turns a 0.5 separation into 500 scaled
        # units). Floor each coordinate's scale at 5% of the largest
        # movement: scale_j = max(|xstar_j - x0_j|, 0.05 * largest). The
        # floor is continuous in xstar, unlike swapping in the largest
        # movement below a threshold, where a factor-of-two change in a
        # barely-moved coordinate could change reported dispersion by
        # orders of magnitude. Coordinates that hit the floor are recorded
        # in the result. The floor is relative to movement, not coordinate
        # magnitude, so problems whose coordinates legitimately live at a
        # tiny scale keep their x0_xstar scaling.
        largest = float(np.max(movement)) if dim else 0.0
        if largest == 0.0:
            # xstar == x0: no movement to scale by; fall back to raw units.
            return np.ones(dim), "x0_xstar_fallback", tuple(range(dim))
        floor = _SCALE_FLOOR_FRACTION * largest
        resolved = np.maximum(movement, floor)
        coordinates = tuple(int(j) for j in np.flatnonzero(movement < floor))
        if coordinates:
            return resolved, "x0_xstar_fallback", coordinates
        return resolved, "x0_xstar", ()
    resolved = np.asarray(scale, dtype=float)
    if resolved.shape != (dim,):
        raise ValueError("scale must have one entry per coordinate.")
    if not np.all(np.isfinite(resolved)) or np.any(resolved <= 0):
        raise ValueError("scale entries must be positive and finite.")
    return resolved, "custom", ()


def _resolve_reference(dim: int, x_ref: Sequence[float]) -> np.ndarray:
    reference = np.asarray(x_ref, dtype=float)
    if reference.shape != (dim,):
        raise ValueError("x_ref must match the solution dimension.")
    if not np.all(np.isfinite(reference)):
        raise ValueError("x_ref contains non-finite coordinates.")
    return reference


def _scaled_distances(solutions: np.ndarray, point: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.linalg.norm((solutions - point) / scale, axis=1)


def _pairwise_matrices(solutions: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full scaled pairwise-distance and exact-agreement matrices.

    Computed once, O(M^2 d) time and O(M^2) memory; bootstrap replicates
    then reduce to counts-weighted sums over these matrices, independent
    of the dimension. Diagonals are zero so same-index pairs contribute
    nothing to counts-weighted sums.
    """
    scaled = solutions / scale
    # Direct pairwise differences via SciPy (already a dependency). A
    # Gram-matrix form (||a||^2 + ||b||^2 - 2 a.b) is faster in BLAS but
    # loses precision for tight clusters far from the origin, where the
    # squared norms nearly cancel; pdist subtracts first, so separations
    # are computed at their own magnitude.
    distances = squareform(pdist(scaled)) if len(scaled) > 1 else np.zeros((len(scaled),) * 2)
    np.fill_diagonal(distances, 0.0)
    identical = np.all(solutions[:, None, :] == solutions[None, :, :], axis=2).astype(float)
    np.fill_diagonal(identical, 0.0)
    return distances, identical


def _bootstrap_scalars(
    solutions: np.ndarray,
    scale: np.ndarray,
    reference_distances: np.ndarray | None,
    pairwise_distances: np.ndarray,
    identical: np.ndarray,
    ci_options: ConfidenceIntervalOptions,
) -> dict[str, list[float]]:
    """Bootstrap the headline scalar summaries over macroreplications.

    Pairwise, identical-pair and reference summaries are counts-weighted
    sums over precomputed matrices/vectors, O(M^2) per replicate and
    independent of dimension. Same-original-index pairs are excluded by
    construction (zero diagonals and the denominator below), which removes
    the exact (1 - 1/M) shrinkage of pairwise statistics in expectation.
    """
    n = len(solutions)
    replicates: dict[str, list[float]] = {
        "pairwise_distance_mean": [],
        "centroid_distance_mean": [],
        "reference_distance_mean": [],
        "identical_pair_fraction": [],
    }
    for i in range(ci_options.n_bootstraps):
        # Stream 1 dedicated for bootstrapping, as in bootstrap.bootstrap,
        # so resamples line up with the objective-space diagnostics.
        rng = MRG32k3a(s_ss_sss_index=[1, i, 0])
        indices = np.array(rng.choices(range(n), k=n))
        counts = np.bincount(indices, minlength=n).astype(float)
        # Ordered pairs of distinct original macroreplications in the
        # resample; zero only when every draw is the same macroreplication
        # (probability M^(1-M), negligible for M >= 5, and handled by the
        # NaN filter in analyze; no intervals are reported below M = 5).
        denom = float(n * n - counts @ counts)
        replicates["pairwise_distance_mean"].append(
            float(counts @ pairwise_distances @ counts / denom) if denom > 0 else float("nan")
        )
        replicates["identical_pair_fraction"].append(
            float(counts @ identical @ counts / denom) if denom > 0 else float("nan")
        )
        centroid = counts @ solutions / n
        replicates["centroid_distance_mean"].append(
            float(counts @ _scaled_distances(solutions, centroid, scale) / n)
        )
        if reference_distances is not None:
            replicates["reference_distance_mean"].append(float(counts @ reference_distances / n))
    return replicates


def analyze(
    analysis_input: AnalysisInput,
    ci_options: ConfidenceIntervalOptions | None,
    crn_options: CrnOptions,
    /,
    *,
    x_ref: Sequence[float] | None = None,
    radii: Sequence[float] = (),
    scale: Sequence[float] | Literal["x0_xstar", "x0_xstar_scalar", "raw"] = "x0_xstar",
    discrete_coordinates: Sequence[bool] | None = None,
) -> SolutionDispersionResult:
    """Analyze dispersion of terminal recommended solutions.

    Args:
        analysis_input: Analysis input containing the experiment results and
            references.
        ci_options: Options for computing confidence intervals, or None for
            point estimates only. Intervals resample macroreplications
            only, are approximate at small M, and are not reported below
            M = 5 macroreplications.
        crn_options: Options for handling common random numbers. Accepted
            for consistency with the other analyses; the macroreplication
            bootstrap does not use post-replicates, so it has no effect.
        x_ref: Reference solution for reference distances, or None (the
            default) for no reference summaries; see the module docstring
            for why distances to ``xstar`` are not reported by default.
        radii: Radii for the fraction of returned solutions within each
            scaled distance of the reference. Requires ``x_ref``.
        scale: Per-coordinate scale for distances: "x0_xstar" (default;
            |xstar - x0| per coordinate, floored at 5% of the largest
            coordinate movement so barely-moved coordinates do not
            dominate; see ``scale_fallback_coordinates``. Without the
            floor binding, the scaled distance from x0 to xstar is
            sqrt(dim)), "x0_xstar_scalar" (every coordinate scaled by
            ||xstar - x0||, so the scaled x0-to-xstar distance is
            exactly 1; simpler to interpret, but a large-unit
            coordinate then dominates every distance, which is why it
            is not the default for mixed-unit problems), "raw"
            (unscaled), or explicit per-coordinate scales. Bound widths
            are deliberately not a default: many problems are unbounded
            in some coordinate.
        discrete_coordinates: Which coordinates are discrete (integer), for
            the exact-agreement summary on those coordinates. The
            ``SolutionDispersion`` plot configuration fills this in from
            the problem; direct callers may pass it explicitly. An
            all-False mask is treated the same as None (no discrete
            coordinates), and the result field is then None.

    Returns:
        SolutionDispersionResult: The results of the dispersion analysis.
    """
    del crn_options  # macroreplication-only bootstrap; see docstring
    if ci_options is not None:
        validate_ci_options(ci_options)
    solutions, objectives = _terminal_solutions(analysis_input)
    n_macroreps, dim = solutions.shape
    initial_solution = np.asarray(analysis_input.x0, dtype=float)
    if initial_solution.shape != (dim,):
        raise ValueError("x0 must match the solution dimension.")
    if not np.all(np.isfinite(initial_solution)):
        raise ValueError("x0 contains non-finite coordinates.")
    resolved_scale, scale_source, fallback_coordinates = _resolve_scale(analysis_input, dim, scale)
    reference = None if x_ref is None else _resolve_reference(dim, x_ref)
    radii = tuple(float(radius) for radius in radii)
    if radii and reference is None:
        raise ValueError("radii require an x_ref reference solution.")
    if any(not np.isfinite(radius) or radius < 0 for radius in radii):
        raise ValueError("radii must be non-negative and finite.")
    discrete_mask: np.ndarray | None = None
    if discrete_coordinates is not None:
        discrete_mask = np.asarray(discrete_coordinates, dtype=bool)
        if discrete_mask.shape != (dim,):
            raise ValueError("discrete_coordinates must have one entry per coordinate.")
        if not np.any(discrete_mask):
            discrete_mask = None

    # Point estimates use the same counts-weighted formulas as the
    # bootstrap replicates (all counts 1), so a resample that is a
    # permutation of the data ties the estimate exactly. Computing the
    # estimate by a different formula (e.g. np.mean over the upper
    # triangle) can differ in the last bit, and at small M whether those
    # permutation resamples count as below the estimate in the
    # bias-corrected interval then depends on rounding.
    ones = np.ones(n_macroreps)
    centroid = ones @ solutions / n_macroreps
    centroid_distances = _scaled_distances(solutions, centroid, resolved_scale)
    centroid_mean = float(ones @ centroid_distances / n_macroreps)
    reference_distances = (
        None if reference is None else _scaled_distances(solutions, reference, resolved_scale)
    )
    pairwise_matrix, identical_matrix = _pairwise_matrices(solutions, resolved_scale)
    rows, cols = np.triu_indices(n_macroreps, k=1)
    pairwise_distances = pairwise_matrix[rows, cols]
    if n_macroreps == 1:
        coordinate_std = np.full(dim, np.nan)
        coordinate_iqr = np.full(dim, np.nan)
        pairwise_mean = pairwise_median = pairwise_iqr = float("nan")
        identical_fraction = float("nan")
        discrete_fraction = float("nan") if discrete_mask is not None else None
    else:
        coordinate_std = np.std(solutions, axis=0, ddof=1)
        quartiles = np.percentile(solutions, [25, 75], axis=0)
        coordinate_iqr = quartiles[1] - quartiles[0]
        pairwise_denom = float(n_macroreps * n_macroreps - ones @ ones)
        pairwise_mean = float(ones @ pairwise_matrix @ ones / pairwise_denom)
        pairwise_median = float(np.median(pairwise_distances))
        pairwise_iqr = float(
            np.percentile(pairwise_distances, 75) - np.percentile(pairwise_distances, 25)
        )
        identical_fraction = float(ones @ identical_matrix @ ones / pairwise_denom)
        discrete_fraction = None
        if discrete_mask is not None:
            masked = solutions[:, discrete_mask]
            agree = np.all(masked[:, None, :] == masked[None, :, :], axis=2)
            discrete_fraction = float(np.mean(agree[rows, cols]))

    result = SolutionDispersionResult(
        n_macroreps=n_macroreps,
        dim=dim,
        solutions=solutions,
        normalized_objectives=objectives,
        coordinate_mean=centroid.copy(),
        coordinate_std=coordinate_std,
        coordinate_iqr=coordinate_iqr,
        coordinate_min=np.min(solutions, axis=0),
        coordinate_max=np.max(solutions, axis=0),
        centroid=centroid,
        centroid_distance_mean=centroid_mean,
        centroid_distance_median=float(np.median(centroid_distances)),
        pairwise_distance_mean=pairwise_mean,
        pairwise_distance_median=pairwise_median,
        pairwise_distance_iqr=pairwise_iqr,
        reference=reference,
        reference_distance_mean=(
            None if reference_distances is None else float(ones @ reference_distances / n_macroreps)
        ),
        reference_distance_median=(
            None if reference_distances is None else float(np.median(reference_distances))
        ),
        reference_within=(
            {}
            if reference_distances is None
            else {radius: float(np.mean(reference_distances <= radius)) for radius in radii}
        ),
        identical_pair_fraction=identical_fraction,
        discrete_identical_pair_fraction=discrete_fraction,
        initial_solution=initial_solution,
        scale=resolved_scale,
        scale_source=scale_source,
        scale_fallback_coordinates=fallback_coordinates,
    )
    if ci_options is None or n_macroreps < 5:
        return result
    replicates = _bootstrap_scalars(
        solutions,
        resolved_scale,
        reference_distances,
        pairwise_matrix,
        identical_matrix,
        ci_options,
    )
    estimates: dict[str, float] = {
        "pairwise_distance_mean": result.pairwise_distance_mean,
        "centroid_distance_mean": result.centroid_distance_mean,
        "identical_pair_fraction": result.identical_pair_fraction,
    }
    if result.reference_distance_mean is not None:
        estimates["reference_distance_mean"] = result.reference_distance_mean
    bounds: dict[str, float] = {}
    for name, values in replicates.items():
        if name not in estimates:
            continue
        # NaN replicates (every draw the same macroreplication) carry no
        # pairwise information and are dropped; at M >= 5 their
        # probability is at most 0.16%.
        finite = [value for value in values if np.isfinite(value)]
        if not finite:
            continue
        lb, ub = compute_bootstrap_conf_int(
            finite,
            ci_options.confidence_level,
            ci_options.bias_correction,
            estimates[name] if ci_options.bias_correction else None,
        )
        bounds[f"lb_{name}"] = float(lb)
        bounds[f"ub_{name}"] = float(ub)
    return replace(result, **bounds)


def _project(
    results: list[SolutionDispersionResult],
) -> tuple[list[np.ndarray], list[np.ndarray], str, str]:
    """Project solutions (and reference points) to two plotting dimensions."""
    if not results:
        raise ValueError("at least one result is required to plot.")
    dim = results[0].dim
    if any(result.dim != dim for result in results):
        raise ValueError("all results must share the same solution dimension.")
    if dim == 1:
        projected = [
            np.column_stack([result.solutions[:, 0], np.zeros(result.n_macroreps)])
            for result in results
        ]
        points = [
            np.array(
                [
                    [result.initial_solution[0], 0.0],
                    [result.reference[0] if result.reference is not None else np.nan, 0.0],
                    [result.centroid[0], 0.0],
                ]
            )
            for result in results
        ]
        return projected, points, "x1", ""
    if dim == 2:
        projected = [result.solutions for result in results]
        points = [
            np.vstack(
                [
                    result.initial_solution,
                    result.reference if result.reference is not None else np.full(dim, np.nan),
                    result.centroid,
                ]
            )
            for result in results
        ]
        return projected, points, "x1", "x2"
    # Project scaled coordinates, consistent with the reported distances,
    # so a large-unit coordinate does not dominate PC1 by units alone.
    pooled = np.vstack([result.solutions / result.scale for result in results])
    centre = np.mean(pooled, axis=0)
    _, singular, vt = np.linalg.svd(pooled - centre, full_matrices=False)
    # With very few points (e.g. M = 1) SVD returns fewer than two
    # components; pad with zero components so plotting degrades to a
    # point/line instead of raising.
    components = np.zeros((2, dim))
    components[: min(2, vt.shape[0])] = vt[:2]
    variance = np.zeros(2)
    variance[: min(2, len(singular))] = singular[:2] ** 2
    total = float(np.sum(singular**2))
    explained = variance / total if total > 0 else variance
    projected = [(result.solutions / result.scale - centre) @ components.T for result in results]
    points = [
        (
            np.vstack(
                [
                    result.initial_solution,
                    result.reference if result.reference is not None else np.full(dim, np.nan),
                    result.centroid,
                ]
            )
            / result.scale
            - centre
        )
        @ components.T
        for result in results
    ]
    xlabel = f"PC1, scaled coordinates ({explained[0]:.0%} of variance)"
    ylabel = f"PC2, scaled coordinates ({explained[1]:.0%} of variance)"
    return projected, points, xlabel, ylabel


def _result_fingerprint(result: SolutionDispersionResult) -> tuple:
    """Identify a result by value, so re-analysing the same data matches."""

    def arr(values: np.ndarray) -> tuple[tuple[int, ...], bytes]:
        array = np.asarray(values, dtype=float)
        return (array.shape, array.tobytes())

    return (
        arr(result.solutions),
        arr(result.normalized_objectives),
        arr(result.initial_solution),
        None if result.reference is None else arr(result.reference),
        arr(result.scale),
    )


def _guarded_fingerprint(ax: plt.Axes) -> tuple | None:
    """Fingerprint of the dispersion plot still drawn on ``ax``, if any.

    The guard tracks the drawn collection itself: once it leaves the
    axes (``ax.cla()``, removal), the axes is free again.
    """
    guard = getattr(ax, "_solution_dispersion_guard", None)
    if guard is None:
        return None
    fingerprint, collection = guard
    if collection not in ax.collections:
        return None
    return fingerprint


def plot(
    ax: plt.Axes,
    result: SolutionDispersionResult,
    color: str,
    marker: str,
    label: str | None = None,
    logger: Logger = null_logger,
) -> PathCollection:
    """Plot terminal recommended solutions in solution space.

    Points are coloured by normalized objective, so distant solutions that
    are also worse solutions can be told apart from distant solutions that
    are merely different ones. The initial solution, reference, and
    centroid are marked. One result per axes: plotting a second,
    different result on the same axes raises ValueError, because colour
    autoscaling and the per-result PCA projection would mislabel the
    overlay; use ``plot_many`` for several solvers on one problem.
    Replotting the same result (or an equal re-analysis) redraws the
    points without adding a second colour bar or duplicate legend
    entries; clearing the axes frees it for a new result.

    Args:
        ax: Matplotlib axes to plot on.
        result: The solution-dispersion result to plot.
        color: Color for the centroid marker edge.
        marker: Marker style for the returned solutions.
        label: Legend label for the plot element.
        logger: Logger for debugging.

    Returns:
        The created plot collection.
    """
    logger.debug("data", shape=result.solutions.shape)
    # Single-result plot: overlaying a second, different result on the
    # same axes would mislead. Each call autoscales its own colours
    # (the shared colour bar would show only the last range) and, above
    # two dimensions, projects onto its own principal components
    # centred on its own data, so distinct centroids can both land at
    # the origin. plot_many pools colours and projection for overlays.
    # Replotting the same result (or an equal re-analysis of the
    # same data) redraws without duplicating colour bar or legend
    # entries; clearing the axes frees it.
    fingerprint = _result_fingerprint(result)
    plotted = _guarded_fingerprint(ax)
    if plotted is not None and plotted != fingerprint:
        raise ValueError(
            "plot() draws a single result per axes; overlaying a second "
            "result would mislabel colours and, above two dimensions, "
            "project onto different principal components. Use plot_many "
            "to overlay solvers on one problem."
        )
    projected, points, xlabel, ylabel = _project([result])

    def fresh_label(name: str | None) -> str | None:
        # Replotting the same result on one axes must not duplicate
        # legend entries for the shared markers; only the first
        # occurrence carries the label.
        if name is None:
            return None
        existing = {artist.get_label() for artist in ax.collections}
        existing.update(line.get_label() for line in ax.lines)
        return None if name in existing else name

    collection = ax.scatter(
        projected[0][:, 0],
        projected[0][:, 1],
        c=result.normalized_objectives,
        marker=marker,
        label=fresh_label(label),
    )
    ax._solution_dispersion_guard = (fingerprint, collection)  # ty: ignore[missing-attribute]
    ax.scatter(
        points[0][0, 0],
        points[0][0, 1],
        marker="x",
        color="black",
        s=90,
        label=fresh_label("x0"),
    )
    if result.reference is not None:
        ax.scatter(
            points[0][1, 0],
            points[0][1, 1],
            marker="*",
            color="black",
            s=140,
            label=fresh_label("reference"),
        )
    ax.scatter(
        points[0][2, 0],
        points[0][2, 1],
        marker=marker,
        facecolors="none",
        edgecolors=color,
        s=160,
        linewidths=1.5,
        label=fresh_label("centroid"),
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # Reuse the colorbar from an earlier plot call on this axes instead
    # of stacking a new colorbar axes (and shrinking the plot) each time.
    colorbar = getattr(ax, "_solution_dispersion_colorbar", None)
    if colorbar is not None and colorbar.ax in ax.figure.axes:
        colorbar.update_normal(collection)
        colorbar.set_label("Normalized objective")
    else:
        colorbar = ax.figure.colorbar(collection, ax=ax, label="Normalized objective")
        ax._solution_dispersion_colorbar = colorbar  # ty: ignore[missing-attribute]
    return collection


def analyze_many(
    analysis_inputs: list[AnalysisInput],
    ci_options: ConfidenceIntervalOptions | None,
    crn_options: CrnOptions,
    /,
    *,
    x_ref: Sequence[float] | None = None,
    radii: Sequence[float] = (),
    scale: Sequence[float] | Literal["x0_xstar", "x0_xstar_scalar", "raw"] = "x0_xstar",
    discrete_coordinates: Sequence[bool] | None = None,
) -> list[SolutionDispersionResult]:
    """Analyze solution dispersion for multiple experiments on the same problem."""
    return [
        analyze(
            analysis_input,
            ci_options,
            crn_options,
            x_ref=x_ref,
            radii=radii,
            scale=scale,
            discrete_coordinates=discrete_coordinates,
        )
        for analysis_input in analysis_inputs
    ]


def plot_many(
    results: list[SolutionDispersionResult],
    experiments: list[Experiment],
    /,
    *,
    colors: list[str] | None = None,
    markers: list[str] | None = None,
    logger: Logger = null_logger,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot terminal recommended solutions for several solvers on one problem.

    Solvers share the problem's coordinates, so their returned solutions
    overlay meaningfully: marker shape identifies the solver, colour shows
    each solution's normalized objective.
    """
    if not results:
        raise ValueError("at least one result is required to plot.")
    if len(experiments) != len(results):
        raise ValueError("experiments must be the same length as results.")
    if colors is None:
        colors = [f"C{i}" for i in range(len(results))]
    if markers is None:
        markers = ["o", "v", "s", "*", "P", "X", "D", "V", ">", "<"]

    group = list(zip(experiments, results, strict=True))
    fig, ax = plt.subplots()
    styled_entries, used_labels = styled_group_entries(group, colors, markers)
    projected, points, xlabel, ylabel = _project(results)
    # One pooled colour scale for every solver, so colours are comparable
    # across solvers under the single colorbar.
    pooled_objectives = np.concatenate([result.normalized_objectives for result in results])
    vmin = float(np.min(pooled_objectives))
    vmax = float(np.max(pooled_objectives))
    if vmin == vmax:
        vmin -= 0.5
        vmax += 0.5
    collection = None
    for index, (_, result, color, marker, label) in enumerate(styled_entries):
        logger.debug("data", shape=result.solutions.shape)
        collection = ax.scatter(
            projected[index][:, 0],
            projected[index][:, 1],
            c=result.normalized_objectives,
            marker=marker,
            label=label,
            vmin=vmin,
            vmax=vmax,
        )
        ax.scatter(
            points[index][2, 0],
            points[index][2, 1],
            marker=marker,
            facecolors="none",
            edgecolors=color,
            s=160,
            linewidths=1.5,
            label="centroid" if index == 0 else None,
        )
    # Initial solution and reference are shared across solvers on a problem.
    ax.scatter(points[0][0, 0], points[0][0, 1], marker="x", color="black", s=90, label="x0")
    if results[0].reference is not None:
        ax.scatter(
            points[0][1, 0],
            points[0][1, 1],
            marker="*",
            color="black",
            s=140,
            label="reference",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if collection is not None:
        # Guard these axes against a later plot() overlay, which would
        # autoscale colours and re-project against the pooled plot.
        ax._solution_dispersion_guard = (  # ty: ignore[missing-attribute]
            ("plot_many", tuple(_result_fingerprint(r) for r in results)),
            collection,
        )
        # Store where plot() looks, so clearing these axes and then
        # calling plot() reuses this colour bar instead of adding one.
        ax._solution_dispersion_colorbar = fig.colorbar(  # ty: ignore[missing-attribute]
            collection, ax=ax, label="Normalized objective"
        )
    if used_labels:
        ax.legend()
    return fig, ax


@dataclass(frozen=True)
class SolutionDispersion(PlotConfig):
    """Options for solution-dispersion analysis.

    Attributes:
        ci_options: Options for computing confidence intervals. Defaults
            to None: the plot draws no intervals, so computing them by
            default would be wasted work. Pass options explicitly to
            have ``analyze`` compute them (they are still not drawn).
        crn_options: Options for handling common random numbers.
        scale: Scale for distances (per-coordinate, scalar, or raw);
            see ``analyze``.
        x_ref: Independent reference solution to mark on the plot, or
            None for no reference marker; see ``analyze``.
    """

    ci_options: ConfidenceIntervalOptions | None = None
    crn_options: CrnOptions = DEFAULT_CRN_OPTIONS
    scale: tuple[float, ...] | Literal["x0_xstar", "x0_xstar_scalar", "raw"] = "x0_xstar"
    x_ref: tuple[float, ...] | None = None

    def plot(
        self,
        analysis_inputs: list[AnalysisInput],
        experiments: list[Experiment],
    ) -> tuple[plt.Figure, plt.Axes]:
        """Analyze and plot solution-dispersion results."""
        if len(experiments) != len(analysis_inputs):
            raise ValueError("experiments must be the same length as analysis_inputs.")
        discrete = None
        for experiment, analysis_input in zip(experiments, analysis_inputs, strict=True):
            variables = experiment.problem.optimization_problem.variables
            terminal = analysis_input.mean_df.groupby("mrep").last()
            solution_dims = {len(tuple(x)) for x in terminal["solution"]}
            if solution_dims != {len(variables)}:
                raise ValueError(
                    "problem dimension "
                    f"{len(variables)} does not match solution dimension "
                    f"{sorted(solution_dims)}."
                )
        if experiments:
            variables = experiments[0].problem.optimization_problem.variables
            discrete = tuple(bool(variable.integer) for variable in variables)
            if not any(discrete):
                discrete = None
        results = analyze_many(
            analysis_inputs,
            self.ci_options,
            self.crn_options,
            x_ref=self.x_ref,
            scale=self.scale,
            discrete_coordinates=discrete,
        )
        return plot_many(results, experiments)
