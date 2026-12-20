"""Check the web/GUI exposure of the solution-dispersion diagnostic."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from simopt.analysis.solution_dispersion import SolutionDispersion
from simopt.experiment import api
from simopt.experiment.experiment import from_names
from simopt.experiment.plot import save_plots
from simopt.plot_type import PlotType
from simopt.web import server
from simopt.web.plots import PlotSolutionDispersionConfig
from simopt.web.server import generate_plots


@pytest.fixture(scope="module")
def stored_pair():
    experiment = from_names("RNDSRCH", "SAN-2", problem_fixed_factors={"budget": 20})
    (analysis_input,) = api.run(
        [experiment], api.SimulationConfig(n_mreps=2, n_preps=2, n_preps_x0_xstar=2), n_jobs=1
    )
    return experiment, analysis_input


def test_plot_type_roundtrip():
    assert PlotType.SOLUTION_DISPERSION.value == "solution_dispersion"
    assert PlotType.from_str("solution_dispersion") is PlotType.SOLUTION_DISPERSION
    assert PlotType.from_str("Solution Dispersion") is PlotType.SOLUTION_DISPERSION


def test_plots_listing_includes_solution_dispersion():
    assert "SOLUTION_DISPERSION" in server.list_plots()["plots"]


def test_get_plot_params_returns_parameters():
    parameters = server.get_plot_params("SOLUTION_DISPERSION")["parameters"]
    by_name = {parameter["name"]: parameter for parameter in parameters}
    assert set(by_name) == {
        "plot_type",
        "scale",
        "all_in_one",
        "plot_title",
        "legend_loc",
        "ext",
        "save_as_pickle",
        "solver_set_name",
        "problem_set_name",
    }
    assert by_name["plot_type"]["default"] is PlotType.SOLUTION_DISPERSION
    assert by_name["scale"]["default"] == "x0_xstar"
    assert by_name["all_in_one"]["default"] is True
    assert by_name["ext"]["default"] == ".png"
    assert by_name["save_as_pickle"]["default"] is False
    # The endpoint upper-cases the requested name.
    assert server.get_plot_params("solution_dispersion")["parameters"] == parameters


def test_config_model_defaults_and_scale_validation():
    config = PlotSolutionDispersionConfig()
    assert config.plot_type is PlotType.SOLUTION_DISPERSION
    assert config.scale == "x0_xstar"
    assert config.all_in_one is True
    assert config.solver_set_name == "SOLVER_SET"
    assert config.problem_set_name == "PROBLEM_SET"
    for scale in ("x0_xstar", "x0_xstar_scalar", "raw"):
        assert PlotSolutionDispersionConfig(scale=scale).scale == scale
    with pytest.raises(ValidationError):
        PlotSolutionDispersionConfig(scale="not_a_scale")


@pytest.mark.parametrize("params", [{}, {"scale": "x0_xstar_scalar"}, {"scale": "raw"}])
def test_generate_plots_solution_dispersion_single_problem(
    stored_pair, tmp_path, monkeypatch, params
):
    records = []

    def spy_save(pairs, config, **kwargs):
        records.append((pairs, config, kwargs))
        return save_plots(pairs, config, **kwargs)

    monkeypatch.setattr("simopt.experiment.plot.save_plots", spy_save)
    # A single problem is enough: the plot is per problem, unlike the
    # multi-problem solvability/terminal-scatter plots.
    files = generate_plots(
        [{"plot_type": "SOLUTION_DISPERSION", "params": params}],
        [[stored_pair]],
        [0],
        [0],
        {0: 0},
        {0: 0},
        [{"name": "RNDSRCH"}],
        [{"name": "SAN-2"}],
        tmp_path,
    )
    assert files == ["solution_dispersion_problem_1.png"]
    assert (tmp_path / files[0]).exists()
    (pairs, config, kwargs) = records[0]
    assert pairs == [stored_pair]
    assert isinstance(config, SolutionDispersion)
    assert config.scale == params.get("scale", "x0_xstar")
    # The plot draws no intervals, so none are computed or requested.
    assert config.ci_options is None
    assert kwargs["plot_conf_ints"] is False
    assert kwargs["print_max_hw"] is False
    assert kwargs["all_in_one"] is True


def test_generate_plots_solution_dispersion_per_problem(stored_pair, tmp_path):
    second_problem = deepcopy(stored_pair)
    second_problem[0].problem.name = "second problem"
    files = generate_plots(
        [{"plot_type": "SOLUTION_DISPERSION", "params": {"all_in_one": False}}],
        [[stored_pair], [second_problem]],
        [0],
        [0, 1],
        {0: 0},
        {0: 0, 1: 1},
        [{"name": "RNDSRCH"}],
        [{"name": "SAN-2"}, {"name": "second problem"}],
        tmp_path,
    )
    assert files == [
        "solution_dispersion_problem_1.png",
        "solution_dispersion_problem_2.png",
    ]
    assert all((tmp_path / name).exists() for name in files)


def test_config_blank_or_null_scale_uses_default():
    # Clearing the web form field sends null/blank: that means the
    # default scale, not a validation failure. A mistyped non-blank
    # value still fails validation clearly.
    for blank in (None, "", "   "):
        assert PlotSolutionDispersionConfig(scale=blank).scale == "x0_xstar"
    with pytest.raises(ValidationError):
        PlotSolutionDispersionConfig(scale="x0-xstar")


@pytest.mark.parametrize("params", [{"scale": None}, {"scale": ""}, {"scale": "  "}])
def test_generate_plots_blank_scale_uses_default(stored_pair, tmp_path, params):
    files = generate_plots(
        [{"plot_type": "SOLUTION_DISPERSION", "params": params}],
        [[stored_pair]],
        [0],
        [0],
        {0: 0},
        {0: 0},
        [{"name": "RNDSRCH"}],
        [{"name": "SAN-2"}],
        tmp_path,
    )
    assert files == ["solution_dispersion_problem_1.png"]
    assert (tmp_path / files[0]).exists()


def test_generate_plots_mistyped_scale_fails_validation(stored_pair, tmp_path, capsys):
    # The server validates scale through the pydantic config model, so
    # a mistyped value produces no plot and a validation error in the
    # log naming the bad value, instead of failing obscurely inside
    # analyze.
    files = generate_plots(
        [{"plot_type": "SOLUTION_DISPERSION", "params": {"scale": "not_a_scale"}}],
        [[stored_pair]],
        [0],
        [0],
        {0: 0},
        {0: 0},
        [{"name": "RNDSRCH"}],
        [{"name": "SAN-2"}],
        tmp_path,
    )
    assert files == []
    assert "not_a_scale" in capsys.readouterr().out
