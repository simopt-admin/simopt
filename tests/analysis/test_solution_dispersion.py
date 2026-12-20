import matplotlib.pyplot as plt
import numpy as np
import pytest

from simopt.analysis.solution_dispersion import (
    SolutionDispersion,
    analyze,
    analyze_many,
    plot,
    plot_many,
)
from simopt.experiment.experiment import from_names
from simopt.options import ConfidenceIntervalOptions, CrnOptions
from tests.utils import build_analysis_input

CI = ConfidenceIntervalOptions(n_bootstraps=200, confidence_level=0.9)


def make_input(solutions, x0=(0.0, 0.0), xstar=(9.0, 9.0), objectives=None):
    solutions = [tuple(float(v) for v in x) for x in solutions]
    if objectives is None:
        objectives = [1.0] * len(solutions)
    return build_analysis_input(
        [[0, 10] for _ in solutions],
        [[x0, x] for x in solutions],
        [[[10.0, 10.0], [obj, obj]] for obj in objectives],
        [],
        False,
        x0,
        xstar,
        [10.0, 10.0],
        [0.0, 0.0],
    )


def test_identical_solutions_have_zero_dispersion():
    result = analyze(make_input([(3, 4)] * 5), CI, CrnOptions(), scale="raw")
    assert result.pairwise_distance_mean == 0.0
    assert result.centroid_distance_mean == 0.0
    assert result.identical_pair_fraction == 1.0
    assert result.lb_pairwise_distance_mean == 0.0
    assert result.ub_pairwise_distance_mean == 0.0
    np.testing.assert_array_equal(result.coordinate_min, [3.0, 4.0])
    np.testing.assert_array_equal(result.coordinate_max, [3.0, 4.0])


def test_two_solutions_known_separation_and_scaling():
    data = make_input([(0, 0), (3, 4)])
    raw = analyze(data, None, CrnOptions(), scale="raw")
    assert raw.pairwise_distance_mean == pytest.approx(5.0)
    assert raw.centroid_distance_mean == pytest.approx(2.5)
    scaled = analyze(data, None, CrnOptions(), scale=(2.0, 2.0))
    assert scaled.pairwise_distance_mean == pytest.approx(2.5)
    assert scaled.scale_source == "custom"


def test_symmetric_square():
    data = make_input([(0, 0), (0, 2), (2, 0), (2, 2)])
    result = analyze(data, None, CrnOptions(), scale="raw", x_ref=(1, 1), radii=(0, 1.5))
    np.testing.assert_allclose(result.centroid, [1.0, 1.0])
    assert result.centroid_distance_mean == pytest.approx(np.sqrt(2))
    # Four sides of length 2 and two diagonals of length 2*sqrt(2).
    assert result.pairwise_distance_mean == pytest.approx((8 + 4 * np.sqrt(2)) / 6)
    assert result.reference_distance_mean == pytest.approx(np.sqrt(2))
    assert result.reference_within[0.0] == 0.0
    assert result.reference_within[1.5] == 1.0
    np.testing.assert_allclose(result.coordinate_std, [np.sqrt(4 / 3)] * 2)


def test_reference_at_returned_solution():
    data = make_input([(0, 0), (3, 4), (6, 8), (9, 12)])
    result = analyze(data, None, CrnOptions(), scale="raw", x_ref=(3, 4), radii=(0,))
    assert result.reference_within[0.0] == pytest.approx(0.25)


def test_single_macrorep_degrades_to_nan():
    result = analyze(make_input([(3, 4)]), CI, CrnOptions(), scale="raw")
    assert np.isnan(result.pairwise_distance_mean)
    assert np.isnan(result.identical_pair_fraction)
    assert np.all(np.isnan(result.coordinate_std))
    assert result.centroid_distance_mean == 0.0
    assert result.lb_pairwise_distance_mean is None


def test_invalid_inputs_raise():
    data = make_input([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="x_ref"):
        analyze(data, None, CrnOptions(), x_ref=(1, 2, 3))
    with pytest.raises(ValueError, match="scale"):
        analyze(data, None, CrnOptions(), scale=(1.0,))
    with pytest.raises(ValueError, match="positive"):
        analyze(data, None, CrnOptions(), scale=(1.0, 0.0))
    with pytest.raises(ValueError, match="radii"):
        analyze(data, None, CrnOptions(), radii=(-1.0,))
    with pytest.raises(ValueError, match="discrete_coordinates"):
        analyze(data, None, CrnOptions(), discrete_coordinates=(True,))
    with pytest.raises(ValueError, match="non-finite"):
        analyze(make_input([(0, 0), (np.inf, 1)]), None, CrnOptions())


def test_discrete_exact_agreement():
    data = make_input([(1, 0.5), (1, 0.7), (2, 0.5), (1, 0.5)])
    result = analyze(
        data,
        None,
        CrnOptions(),
        scale="raw",
        discrete_coordinates=(True, False),
    )
    # First coordinate agrees in 3 of 6 pairs; full solutions in 1 of 6.
    assert result.discrete_identical_pair_fraction == pytest.approx(0.5)
    assert result.identical_pair_fraction == pytest.approx(1 / 6)


def test_x0_xstar_scale_and_fallback():
    data = make_input([(0, 0), (9, 9)], x0=(0, 0), xstar=(9, 9))
    result = analyze(data, None, CrnOptions())
    assert result.scale_source == "x0_xstar"
    assert result.pairwise_distance_mean == pytest.approx(np.sqrt(2))

    # x0 and xstar coincide in the second coordinate: its scale is the
    # floor, 5% of the largest movement (9), i.e. 0.45.
    data = make_input([(0, 0), (9, 3)], x0=(0, 5), xstar=(9, 5))
    result = analyze(data, None, CrnOptions())
    assert result.scale_source == "x0_xstar_fallback"
    np.testing.assert_allclose(result.scale, [9.0, 0.45])
    assert np.isfinite(result.pairwise_distance_mean)


def test_bootstrap_interval_contains_estimate_and_shrinks():
    rng = np.random.default_rng(7)
    solutions = [tuple(x) for x in rng.normal(size=(30, 2))]
    small = analyze(make_input(solutions), CI, CrnOptions(), scale="raw")
    assert small.lb_pairwise_distance_mean is not None
    assert small.ub_pairwise_distance_mean is not None
    assert small.lb_pairwise_distance_mean <= small.pairwise_distance_mean
    assert small.pairwise_distance_mean <= small.ub_pairwise_distance_mean
    big = analyze(make_input(solutions * 10), CI, CrnOptions(), scale="raw")
    assert big.lb_pairwise_distance_mean is not None
    assert big.ub_pairwise_distance_mean is not None
    small_width = small.ub_pairwise_distance_mean - small.lb_pairwise_distance_mean
    big_width = big.ub_pairwise_distance_mean - big.lb_pairwise_distance_mean
    assert big_width < small_width


def test_bootstrap_pairwise_mean_is_not_shrunk():
    # Skipping same-index pairs removes the exact (1 - 1/M) downward bias
    # of the naive bootstrap pairwise mean. Check the mean of the
    # bootstrap replicates directly against the estimate and against the
    # naive shrunk value.
    from simopt.analysis.solution_dispersion import _bootstrap_scalars, _pairwise_matrices

    solutions = np.array([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0), (5.0, 5.0)])
    result = analyze(make_input([tuple(x) for x in solutions]), CI, CrnOptions(), scale="raw")
    distances, identical = _pairwise_matrices(solutions, np.ones(2))
    reps = _bootstrap_scalars(
        solutions,
        np.ones(2),
        None,
        distances,
        identical,
        ConfidenceIntervalOptions(n_bootstraps=2000),
    )
    # NaN replicates (every draw the same macroreplication) are dropped,
    # as analyze does.
    replicate_mean = float(np.nanmean(reps["pairwise_distance_mean"]))
    assert replicate_mean == pytest.approx(result.pairwise_distance_mean, rel=0.01)
    naive = result.pairwise_distance_mean * (1 - 1 / 5)
    assert abs(replicate_mean - result.pairwise_distance_mean) < abs(replicate_mean - naive) / 5


def test_plot_and_plot_many():
    data = make_input([(0, 0), (1, 2), (2, 1), (3, 3)], objectives=[4, 3, 2, 1])
    result = analyze(data, None, CrnOptions(), scale="raw")
    fig, ax = plt.subplots()
    plot(ax, result, "C0", "o", label="solver")
    plt.close(fig)

    experiment = from_names("RNDSRCH", "SSCONT-1", problem_fixed_factors={"budget": 10})
    results = analyze_many([data, data], None, CrnOptions(), scale="raw")
    fig, ax = plot_many(results, [experiment, experiment])
    plt.close(fig)


def test_plot_higher_dimension_and_1d():
    rng = np.random.default_rng(3)
    solutions = [tuple(x) for x in rng.normal(size=(12, 5))]
    data = build_analysis_input(
        [[0, 10]] * 12,
        [[(0.0,) * 5, x] for x in solutions],
        [[[10.0], [1.0]]] * 12,
        [],
        False,
        (0.0,) * 5,
        (9.0,) * 5,
        [10.0],
        [0.0],
    )
    result = analyze(data, None, CrnOptions(), scale="raw")
    fig, ax = plt.subplots()
    plot(ax, result, "C0", "o")
    assert "PC1" in ax.get_xlabel()
    plt.close(fig)

    data_1d = build_analysis_input(
        [[0, 10]] * 3,
        [[(0.0,), (float(i),)] for i in range(3)],
        [[[10.0], [1.0]]] * 3,
        [],
        False,
        (0.0,),
        (9.0,),
        [10.0],
        [0.0],
    )
    result_1d = analyze(data_1d, None, CrnOptions(), scale="raw")
    fig, ax = plt.subplots()
    plot(ax, result_1d, "C0", "o")
    plt.close(fig)


def test_config_plot_uses_problem_discrete_coordinates():
    # DUALSOURCING-1 has two integer coordinates, matching the 2-D data,
    # so the discrete mask branch is exercised with matching dimensions.
    experiment = from_names("RNDSRCH", "DUALSOURCING-1", problem_fixed_factors={"budget": 10})
    data = make_input([(1, 1), (2, 1), (3, 2), (4, 1)])
    config = SolutionDispersion(ci_options=None)
    fig, _ax = config.plot([data], [experiment])
    plt.close(fig)


def test_summary_mentions_headline_numbers():
    result = analyze(make_input([(0, 0), (3, 4)]), CI, CrnOptions(), scale="raw")
    text = result.summary()
    assert "mean pairwise distance" in text
    assert "coordinate ranges" in text
    # Reference summaries are opt-in and the identical-pair fraction is
    # shown only when discrete coordinates exist.
    assert "reference" not in text
    assert "identical" not in text
    discrete = analyze(
        make_input([(0, 0), (3, 4)]),
        None,
        CrnOptions(),
        scale="raw",
        x_ref=(0.0, 0.0),
        discrete_coordinates=(True, True),
    )
    text = discrete.summary()
    assert "mean distance to reference" in text
    assert "identical-pair fraction" in text


def test_save_plots_integration(tmp_path):
    from simopt.experiment.plot import save_plots

    experiment = from_names("RNDSRCH", "SSCONT-1", problem_fixed_factors={"budget": 10})
    data = make_input([(1, 1), (2, 1), (3, 2), (4, 1)])
    paths = save_plots([(experiment, data)], SolutionDispersion(), output_dir=tmp_path)
    assert len(paths) == 1
    assert paths[0].exists()


def test_plot_many_uses_pooled_colour_scale():
    low = analyze(
        make_input([(0, 0), (1, 1)], objectives=[0.01, 1.0]),
        None,
        CrnOptions(),
        scale="raw",
    )
    high = analyze(
        make_input([(0, 0), (1, 1)], objectives=[1.0, 1.01]),
        None,
        CrnOptions(),
        scale="raw",
    )
    experiment = from_names("RNDSRCH", "SSCONT-1", problem_fixed_factors={"budget": 10})
    fig, ax = plot_many([low, high], [experiment, experiment])
    pooled = np.concatenate([low.normalized_objectives, high.normalized_objectives])
    expected = (float(pooled.min()), float(pooled.max()))
    clims = [c.get_clim() for c in ax.collections if c.get_array() is not None]
    assert clims[0] == clims[1] == expected
    plt.close(fig)


def test_single_plot_has_colorbar_and_marker_labels():
    result = analyze(
        make_input([(0, 0), (1, 2)], objectives=[0.0, 1.0]),
        None,
        CrnOptions(),
        scale="raw",
        x_ref=(0.0, 0.0),
    )
    fig, ax = plt.subplots()
    plot(ax, result, "C0", "o", label="solver")
    assert len(fig.axes) == 2  # main axes + colorbar axes
    labels = [c.get_label() for c in ax.collections]
    assert {"x0", "reference", "centroid"} <= set(labels)
    plt.close(fig)


def test_plot_single_macrorep_higher_dimension_and_empty_plot_many():
    data = build_analysis_input(
        [[0, 10]],
        [[(0.0,) * 5, (1.0, 2.0, 3.0, 4.0, 5.0)]],
        [[[10.0], [1.0]]],
        [],
        False,
        (0.0,) * 5,
        (9.0,) * 5,
        [10.0],
        [0.0],
    )
    result = analyze(data, None, CrnOptions(), scale="raw")
    fig, ax = plt.subplots()
    plot(ax, result, "C0", "o")  # must not raise for M=1, d>2
    plt.close(fig)
    with pytest.raises(ValueError, match="at least one"):
        plot_many([], [])


def test_no_intervals_below_five_macroreps():
    points = [(0, 0), (3, 4), (6, 0), (0, 8), (3, 3)]
    for m in (2, 3, 4):
        result = analyze(make_input(points[:m]), CI, CrnOptions(), scale="raw", x_ref=(0, 0))
        assert result.pairwise_distance_mean > 0  # point estimates still reported
        assert result.lb_pairwise_distance_mean is None
        assert result.ub_pairwise_distance_mean is None
        assert result.lb_centroid_distance_mean is None
        assert result.lb_reference_distance_mean is None
        assert result.lb_identical_pair_fraction is None
    result = analyze(make_input(points), CI, CrnOptions(), scale="raw", x_ref=(0, 0))
    assert result.lb_pairwise_distance_mean is not None
    assert result.lb_centroid_distance_mean is not None
    assert result.lb_reference_distance_mean is not None


def test_bootstrap_rng_aligns_with_library_bootstrap():
    from mrg32k3a.mrg32k3a import MRG32k3a
    from simopt.analysis.bootstrap import _resample_macroreps
    from simopt.analysis.solution_dispersion import _bootstrap_scalars, _pairwise_matrices

    solutions = np.array([(0.0, 0.0), (3.0, 4.0), (6.0, 0.0), (0.0, 8.0)])
    scale = np.ones(2)
    distances, identical = _pairwise_matrices(solutions, scale)
    reps = _bootstrap_scalars(
        solutions,
        scale,
        None,
        distances,
        identical,
        ConfidenceIntervalOptions(n_bootstraps=5),
    )
    # Replicate 0 must use the same indices bootstrap.py draws at [1, 0, 0].
    rng = MRG32k3a(s_ss_sss_index=[1, 0, 0])
    indices = _resample_macroreps(rng, list(range(4)), False)
    counts = np.bincount(indices, minlength=4).astype(float)
    expected = counts @ distances @ counts / (16 - counts @ counts)
    assert reps["pairwise_distance_mean"][0] == pytest.approx(expected)


def test_x0_dimension_validated_on_all_routes():
    data = make_input([(0, 0), (1, 1)], x0=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="x0"):
        analyze(data, None, CrnOptions(), scale="raw", x_ref=(0.0, 0.0))


def test_nonfinite_objective_raises():
    data = make_input([(0, 0), (1, 1)], objectives=[1.0, np.inf])
    with pytest.raises(ValueError, match="non-finite"):
        analyze(data, None, CrnOptions(), scale="raw")


def test_tiny_coordinate_scale_keeps_x0_xstar_scaling():
    data = make_input([(0.0, 0.0), (1e-9, 2e-9)], x0=(0.0, 0.0), xstar=(1e-9, 2e-9))
    result = analyze(data, None, CrnOptions())
    assert result.scale_source == "x0_xstar"
    assert result.pairwise_distance_mean == pytest.approx(np.sqrt(2))


def test_config_passes_scale_x_ref_and_discrete_mask(monkeypatch):
    import simopt.analysis.solution_dispersion as module

    captured = {}

    def spy(analysis_inputs, *args, **kwargs):
        captured.update(kwargs)
        return [analyze(analysis_inputs[0], None, CrnOptions(), **kwargs)]

    monkeypatch.setattr(module, "analyze_many", spy)
    # DUALSOURCING-1: two integer coordinates, matching the 2-D fixture.
    experiment = from_names("RNDSRCH", "DUALSOURCING-1", problem_fixed_factors={"budget": 10})
    data = make_input([(1, 1), (2, 1), (3, 2), (4, 1)])
    config = SolutionDispersion(scale=(2.0, 2.0), x_ref=(0.0, 0.0))
    assert config.ci_options is None  # plot draws no intervals; none computed
    fig, _ax = config.plot([data], [experiment])
    plt.close(fig)
    assert captured["scale"] == (2.0, 2.0)
    assert captured["x_ref"] == (0.0, 0.0)
    assert captured["discrete_coordinates"] == (True, True)


def test_config_dimension_mismatch_raises():
    experiment = from_names("RNDSRCH", "SAN-2", problem_fixed_factors={"budget": 10})
    data = make_input([(1, 1), (2, 1)])
    with pytest.raises(ValueError, match="dimension"):
        SolutionDispersion().plot([data], [experiment])


def test_near_zero_scale_coordinate_falls_back_and_is_recorded():
    # Coordinate 2 barely moves from x0 to xstar: without the floor a 0.5
    # separation there would score 500 (movement 1e-3) or 5e8 (1e-9)
    # scaled units. The floor is 5% of the largest movement (10), i.e.
    # 0.5, so the separation scores 0.5 / 0.5 = 1, and the coordinate
    # hitting the floor is recorded.
    for tiny in (1e-3, 1e-9):
        data = make_input([(0.0, 0.0), (0.0, 0.5)], x0=(0.0, 0.0), xstar=(10.0, tiny))
        result = analyze(data, None, CrnOptions())
        assert result.scale_source == "x0_xstar_fallback"
        assert result.scale_fallback_coordinates == (1,)
        np.testing.assert_allclose(result.scale, [10.0, 0.5])
        assert result.pairwise_distance_mean == pytest.approx(1.0)
    # Exact tie in one coordinate also hits the floor: 5% of 9 is 0.45.
    data = make_input([(0, 0), (9, 3)], x0=(0, 5), xstar=(9, 5))
    result = analyze(data, None, CrnOptions())
    assert result.scale_fallback_coordinates == (1,)
    np.testing.assert_allclose(result.scale, [9.0, 0.45])


def test_scale_floor_is_continuous_in_xstar():
    # Doubling a barely-moved coordinate's movement must not change the
    # reported dispersion by orders of magnitude (the old swap-in
    # fallback changed it ~400x between these two xstar values).
    solutions = [(0.0, 5.0), (10.0, 5.5), (5.0, 4.5)]
    results = [
        analyze(make_input(solutions, x0=(0, 5), xstar=xstar), None, CrnOptions())
        for xstar in [(10.0, 5.01), (10.0, 5.02)]
    ]
    ratio = results[1].pairwise_distance_mean / results[0].pairwise_distance_mean
    assert 0.5 < ratio < 2.0
    # Straddling the floor itself: largest movement 10, floor 0.5, so
    # second-coordinate movements of 0.49 (floored to 0.5) and 0.51
    # (kept) must give near-equal pairwise distances, with no jump at
    # the floor.
    results = [
        analyze(make_input(solutions, x0=(0, 5), xstar=xstar), None, CrnOptions())
        for xstar in [(10.0, 5.49), (10.0, 5.51)]
    ]
    assert results[0].scale_fallback_coordinates == (1,)
    assert results[1].scale_fallback_coordinates == ()
    ratio = results[1].pairwise_distance_mean / results[0].pairwise_distance_mean
    assert ratio == pytest.approx(1.0, abs=0.05)


def test_non_finite_xstar_raises_under_x0_xstar_scale():
    for bad in (np.inf, np.nan):
        data = make_input([(0.0, 0.0), (1.0, 1.0)], x0=(0.0, 0.0), xstar=(bad, 9.0))
        with pytest.raises(ValueError, match="xstar contains non-finite"):
            analyze(data, None, CrnOptions())


def test_reference_summaries_are_opt_in():
    data = make_input([(0, 0), (3, 4), (6, 0), (0, 8), (3, 3)])
    result = analyze(data, CI, CrnOptions(), scale="raw")
    assert result.reference is None
    assert result.reference_distance_mean is None
    assert result.reference_within == {}
    assert result.lb_reference_distance_mean is None
    with pytest.raises(ValueError, match="x_ref"):
        analyze(data, None, CrnOptions(), scale="raw", radii=(1.0,))


def test_ragged_solutions_raise():
    with pytest.raises(ValueError, match="same dimension"):
        analyze(make_input([(0, 0), (1,)]), None, CrnOptions(), scale="raw")


def test_real_experiment_fixture(experiment_pair):
    # CNTNEWS-1 / ADAM stored experiment: 10 macroreplications, 1-D.
    # Values pinned from the fixture so a change in terminal-solution
    # extraction or distance computation shows up here, not only
    # non-finite values.
    _experiment, analysis_input = experiment_pair
    result = analyze(
        analysis_input,
        None,
        CrnOptions(),
        scale="raw",
        x_ref=tuple(analysis_input.xstar),
        radii=(0.0, 0.03, 1.0),
    )
    assert result.n_macroreps == 10
    assert result.dim == 1
    np.testing.assert_allclose(result.coordinate_min, [0.1434989459659648])
    np.testing.assert_allclose(result.coordinate_max, [0.22900671490707622])
    np.testing.assert_allclose(result.centroid, [0.18375652431383394])
    assert result.pairwise_distance_mean == pytest.approx(0.03849630108071103)
    assert result.pairwise_distance_median == pytest.approx(0.03800441182408057)
    assert result.centroid_distance_mean == pytest.approx(0.028082039393357672)
    assert result.reference_distance_mean == pytest.approx(0.03337598311222534)
    assert result.reference_distance_median == pytest.approx(0.03365010042747672)
    # Radius 0.03 is nontrivial here (distances are about 0.03):
    # half the returned solutions lie within it of the reference.
    assert result.reference_within == {0.0: 0.0, 0.03: 0.5, 1.0: 1.0}
    assert result.identical_pair_fraction == 0.0
    # Reference summaries remain opt-in on the same fixture.
    assert analyze(analysis_input, None, CrnOptions(), scale="raw").reference is None


def test_plot_twice_on_same_axes_is_idempotent():
    result = analyze(
        make_input([(0, 0), (1, 2), (2, 1)], objectives=[0.0, 0.5, 1.0]),
        None,
        CrnOptions(),
        scale="raw",
        x_ref=(0.0, 0.0),
    )
    fig, ax = plt.subplots()
    plot(ax, result, "C0", "o", label="solver")
    axes_after_first = len(fig.axes)
    position_after_first = ax.get_position().bounds
    plot(ax, result, "C1", "s", label="solver")
    # No second colorbar axes, no further shrinking of the plot axes,
    # and no duplicated legend labels for the shared markers.
    assert len(fig.axes) == axes_after_first == 2
    assert ax.get_position().bounds == position_after_first
    labels = [
        str(c.get_label())
        for c in ax.collections
        if c.get_label() and not str(c.get_label()).startswith("_")
    ]
    assert sorted(labels) == ["centroid", "reference", "solver", "x0"]
    plt.close(fig)


def test_pairwise_distances_tight_cluster_far_from_origin():
    # Separations of 1e-3 around an offset of 1e8: a Gram-matrix
    # distance loses precision here (squared norms ~1e16 nearly cancel);
    # direct pairwise differences keep it.
    from simopt.analysis.solution_dispersion import _pairwise_matrices

    offset = 1e8
    solutions = np.array(
        [
            [offset, offset],
            [offset + 0.001, offset],
            [offset, offset + 0.002],
            [offset + 0.003, offset + 0.004],
        ]
    )
    distances, _identical = _pairwise_matrices(solutions, np.ones(2))
    expected = np.array([[np.linalg.norm(a - b) for b in solutions] for a in solutions])
    np.testing.assert_allclose(distances, expected, rtol=1e-9, atol=1e-12)
    result = analyze(
        make_input([tuple(x) for x in solutions], x0=(0.0, 0.0), xstar=(1.0, 1.0)),
        None,
        CrnOptions(),
        scale="raw",
    )
    rows, cols = np.triu_indices(4, k=1)
    assert result.pairwise_distance_mean == pytest.approx(
        float(np.mean(expected[rows, cols])), rel=1e-9
    )


def test_scalar_x0_xstar_scale():
    # x0=(0,0), xstar=(3,4): ||xstar-x0|| = 5, so the x0-to-xstar
    # separation itself scores exactly 1 under the scalar scale (and
    # sqrt(2) under the per-coordinate default).
    data = make_input([(0, 0), (3, 4)], x0=(0, 0), xstar=(3, 4))
    scalar = analyze(data, None, CrnOptions(), scale="x0_xstar_scalar")
    assert scalar.scale_source == "x0_xstar_scalar"
    np.testing.assert_allclose(scalar.scale, [5.0, 5.0])
    assert scalar.scale_fallback_coordinates == ()
    assert scalar.pairwise_distance_mean == pytest.approx(1.0)
    default = analyze(data, None, CrnOptions())
    assert default.pairwise_distance_mean == pytest.approx(np.sqrt(2))
    # A barely-moved coordinate is not floored under the scalar scale:
    # its separation keeps the common scale, unlike the default.
    data = make_input([(0.0, 0.0), (0.0, 0.5)], x0=(0.0, 0.0), xstar=(10.0, 0.001))
    scalar = analyze(data, None, CrnOptions(), scale="x0_xstar_scalar")
    assert scalar.pairwise_distance_mean == pytest.approx(0.5 / np.hypot(10.0, 0.001))
    # xstar == x0 falls back to raw units, recorded; non-finite xstar
    # raises exactly as under the default scale.
    data = make_input([(0, 0), (3, 4)], x0=(1, 1), xstar=(1, 1))
    scalar = analyze(data, None, CrnOptions(), scale="x0_xstar_scalar")
    assert scalar.scale_source == "x0_xstar_scalar_fallback"
    assert scalar.scale_fallback_coordinates == (0, 1)
    assert scalar.pairwise_distance_mean == pytest.approx(5.0)
    for bad in (np.inf, np.nan):
        data = make_input([(0.0, 0.0), (1.0, 1.0)], x0=(0.0, 0.0), xstar=(bad, 9.0))
        with pytest.raises(ValueError, match="xstar contains non-finite"):
            analyze(data, None, CrnOptions(), scale="x0_xstar_scalar")


def test_plot_refuses_second_different_result_on_same_axes():
    # Overlaying via repeated plot() calls would mislabel colours
    # (each call autoscales; the shared colour bar shows only the
    # last range) and, above two dimensions, project onto different
    # principal components. plot_many pools both, so plot() refuses.
    first = analyze(
        make_input([(0, 0), (1, 2), (2, 1)], objectives=[0.0, 0.5, 1.0]),
        None,
        CrnOptions(),
        scale="raw",
    )
    second = analyze(
        make_input([(5, 5), (6, 7), (7, 6)], objectives=[2.0, 2.5, 3.0]),
        None,
        CrnOptions(),
        scale="raw",
    )
    fig, ax = plt.subplots()
    plot(ax, first, "C0", "o", label="A")
    with pytest.raises(ValueError, match="plot_many"):
        plot(ax, second, "C1", "s", label="B")
    # The refused call drew nothing.
    labels = [
        str(c.get_label())
        for c in ax.collections
        if c.get_label() and not str(c.get_label()).startswith("_")
    ]
    assert "B" not in labels
    plt.close(fig)
    # A fresh axes accepts the second result, and replotting the same
    # result object on its own axes stays idempotent.
    fig, ax = plt.subplots()
    plot(ax, second, "C1", "s", label="B")
    plot(ax, second, "C1", "s", label="B")
    assert len(fig.axes) == 2
    plt.close(fig)


def test_point_estimates_tie_permutation_resamples_exactly():
    # At M = 5 a few percent of bootstrap resamples are permutations
    # of the data; their counts are all 1, so they must tie the point
    # estimate exactly, or whether they count as below it in the
    # bias-corrected interval depends on floating-point rounding.
    # Point estimates therefore use the same counts-weighted formulas
    # as the replicates.
    from simopt.analysis.solution_dispersion import _pairwise_matrices, _scaled_distances

    rng = np.random.default_rng(20261219)
    for _ in range(50):
        solutions = rng.normal(size=(5, 2)) * rng.uniform(0.1, 100.0)
        result = analyze(
            make_input([tuple(x) for x in solutions]),
            ConfidenceIntervalOptions(n_bootstraps=100, confidence_level=0.95),
            CrnOptions(),
            scale="raw",
            x_ref=(0.0, 0.0),
        )
        ones = np.ones(5)
        pairwise, identical = _pairwise_matrices(solutions, np.ones(2))
        denom = float(25 - ones @ ones)
        assert result.pairwise_distance_mean == float(ones @ pairwise @ ones / denom)
        assert result.identical_pair_fraction == float(ones @ identical @ ones / denom)
        centroid = ones @ solutions / 5
        assert result.centroid_distance_mean == float(
            ones @ _scaled_distances(solutions, centroid, np.ones(2)) / 5
        )
        assert result.lb_pairwise_distance_mean is not None
        assert result.ub_pairwise_distance_mean is not None
        assert result.lb_pairwise_distance_mean <= result.ub_pairwise_distance_mean


def test_plot_guard_clears_with_axes_and_matches_equal_reanalysis():
    data = make_input([(0, 0), (1, 2), (2, 1)], objectives=[0.0, 0.5, 1.0])
    first = analyze(data, None, CrnOptions(), scale="raw")
    # Re-analysing the same data gives a new object with equal values;
    # replotting it on the same axes is allowed (idempotent).
    again = analyze(data, None, CrnOptions(), scale="raw")
    assert again is not first
    fig, ax = plt.subplots()
    plot(ax, first, "C0", "o", label="A")
    plot(ax, again, "C0", "o", label="A")
    # After clearing, the axes accepts a different result.
    other = analyze(
        make_input([(5, 5), (6, 7), (7, 6)], objectives=[2.0, 2.5, 3.0]),
        None,
        CrnOptions(),
        scale="raw",
    )
    with pytest.raises(ValueError, match="plot_many"):
        plot(ax, other, "C1", "s", label="B")
    ax.cla()
    plot(ax, other, "C1", "s", label="B")
    plt.close(fig)


def test_plot_many_axes_refuse_plot_overlay():
    experiment = from_names("RNDSRCH", "SSCONT-1", problem_fixed_factors={"budget": 10})
    results = analyze_many(
        [
            make_input([(0, 0), (1, 2), (2, 1)], objectives=[0.0, 0.5, 1.0]),
            make_input([(5, 5), (6, 7), (7, 6)], objectives=[2.0, 2.5, 3.0]),
        ],
        None,
        CrnOptions(),
        scale="raw",
    )
    fig, ax = plot_many(results, [experiment, experiment])
    with pytest.raises(ValueError, match="plot_many"):
        plot(ax, results[0], "C0", "o", label="A")
    # Clearing frees the axes again, and plot() reuses plot_many's
    # colour bar rather than adding a second one.
    n_axes = len(fig.axes)
    ax.cla()
    plot(ax, results[0], "C0", "o", label="A")
    assert len(fig.axes) == n_axes
    plt.close(fig)
