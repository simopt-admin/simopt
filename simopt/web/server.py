"""FastAPI server for the SimOpt web interface."""

# ruff: noqa: ANN001, ANN201, ANN202, D101, D103, E501

import csv
import io
import json
import re
import threading
from datetime import datetime
from html import escape as html_escape

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import inspect
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mrg32k3a.mrg32k3a import MRG32k3a
from simopt.data_farming.design import DesignSpec, build_design
from simopt.data_farming_base import DesignPoint
from simopt.directory import (
    model_directory,
    problem_directory,
    solver_directory,
)
from simopt.experiment import api
from simopt.experiment.api import SimulationConfig
from simopt.experiment.experiment import Experiment
from simopt.experiment.experiment import check_compatibility as check_experiment_compatibility
from simopt.options import DEFAULT_CRN_OPTIONS, CrnOptions
from simopt.plot_type import PlotType
from simopt.web.plots import (
    PlotAreaScatterplotsConfig,
    PlotProgressCurvesConfig,
    PlotSolutionDispersionConfig,
    PlotSolvabilityCDFConfig,
    PlotSolvabilityProfilesConfig,
    PlotTerminalProgressCurvesConfig,
    PlotTerminalScatterplotsConfig,
)


# ── Pydantic request models ──
# These define the expected shape of incoming JSON payloads for each endpoint.
class ProblemRequest(BaseModel):
    name: str
    rename: str | None = None
    fixed_factors: dict[str, Any]
    model_fixed_factors: dict[str, Any] = {}


class SolverRequest(BaseModel):
    name: str
    rename: str | None = None
    fixed_factors: dict[str, Any]


class PlotRequest(BaseModel):
    plot_type: str
    params: dict[str, Any] = {}


class ExperimentParams(BaseModel):
    num_macroreps: int
    num_postreps: int
    num_postnorms: int


class ExperimentRequest(BaseModel):
    experiment_params: ExperimentParams
    problems: list[ProblemRequest]
    solvers: list[SolverRequest]
    plots: list[PlotRequest]


# ── Path configuration ──
# WEB_DIR points to simopt/web; the built frontend is always served from there.
# Results are stored in the directory where the server is launched.
WEB_DIR = Path(__file__).resolve().parent
BASE_DIR = WEB_DIR.parent.parent
RESULTS_DIR = Path.cwd() / "results"
DESIGNS_DIR = BASE_DIR / "simopt-web" / "designs"
DIST_DIR = WEB_DIR / "dist"
STATIC_DIR = DIST_DIR / "assets"

# ── FastAPI app setup ──
app = FastAPI(title="SimOpt API")

# Allow all origins so the frontend (served on the same server) can make API calls.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Static file serving ──
@app.get("/")
def serve_frontend():
    """Serve the main frontend HTML page."""
    return FileResponse(str(DIST_DIR / "index.html"))


@app.get("/results/{run_id}/experiment.log")
def serve_log(run_id: str):
    """Serve experiment log file for a given run.

    Reads the file fresh on each request to avoid Content-Length mismatches
    that occur when the static file handler caches file size at request start
    while the background thread is still writing to the file.
    """
    path = RESULTS_DIR / run_id / "experiment.log"
    if not path.exists():
        return Response(content="", media_type="text/plain")
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            content = f.read()
        return Response(content=content, media_type="text/plain")
    except Exception:
        return Response(content="", media_type="text/plain")


@app.get("/results/{run_id}/index.html")
def serve_result(run_id: str):
    """Serve the results page for a given run.

    Same rationale as serve_log — reads fresh each time to avoid
    Content-Length errors while update_status() is still rewriting the file.
    """
    path = RESULTS_DIR / run_id / "index.html"
    if not path.exists():
        return Response(content="", media_type="text/html")
    content = path.read_text(encoding="utf-8", errors="replace")
    return Response(content=content, media_type="text/html")


# Mount static directories. Routes defined above take priority over these mounts
# because FastAPI processes explicit routes before static mounts.
RESULTS_DIR.mkdir(exist_ok=True)
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/assets", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Name mappings ──
def create_name_mappings():
    """Create bidirectional mappings between abbreviated and full names."""
    solver_abbr_to_full = {}
    solver_full_to_abbr = {}

    for abbr_name in solver_directory:
        solver_cls = solver_directory[abbr_name]
        full_name = getattr(solver_cls, "class_name", abbr_name)
        display_name = f"{abbr_name} ({full_name})" if full_name != abbr_name else abbr_name
        solver_abbr_to_full[abbr_name] = display_name
        solver_full_to_abbr[display_name] = abbr_name

    problem_abbr_to_full = {}
    problem_full_to_abbr = {}

    for abbr_name in problem_directory:
        problem_cls = problem_directory[abbr_name]
        full_name = getattr(problem_cls, "class_name", abbr_name)
        display_name = f"{abbr_name} ({full_name})" if full_name != abbr_name else abbr_name
        problem_abbr_to_full[abbr_name] = display_name
        problem_full_to_abbr[display_name] = abbr_name

    return (
        solver_abbr_to_full,
        solver_full_to_abbr,
        problem_abbr_to_full,
        problem_full_to_abbr,
    )


SOLVER_ABBR_TO_FULL, SOLVER_FULL_TO_ABBR, PROBLEM_ABBR_TO_FULL, PROBLEM_FULL_TO_ABBR = (
    create_name_mappings()
)


# ── Schema endpoints ──
@app.get("/postreplicate_schema")
def postreplicate_schema() -> dict[str, Any]:
    """Returns a simple schema for the post-replicate form."""
    d = {
        "num_post_reps": 100,
        "crn_diff_times": True,
        "crn_diff_macroreps": True,
    }
    return {
        "params": [
            {
                "name": "num_post_reps",
                "label": "Number of post-replications",
                "type": "int",
                "default": d["num_post_reps"],
            },
            {
                "name": "crn_diff_times",
                "label": "Use CRN on post-replications for solutions recommended at different times?",
                "type": "bool",
                "default": d["crn_diff_times"],
            },
            {
                "name": "crn_diff_macroreps",
                "label": "Use CRN on post-replications for solutions recommended on different macro-replications?",
                "type": "bool",
                "default": d["crn_diff_macroreps"],
            },
        ]
    }


@app.get("/postnormalize_schema")
def postnormalize_schema() -> dict[str, Any]:
    """Returns a simple schema for the post-normalize form."""
    d = {
        "num_post_reps_init_opt": 100,
        "crn_init_opt": True,
    }
    return {
        "params": [
            {
                "name": "num_post_reps_init_opt",
                "label": "Number of post-replications at initial and optimal solutions",
                "type": "int",
                "default": d["num_post_reps_init_opt"],
            },
            {
                "name": "crn_init_opt",
                "label": "Use CRN on post-replications for initial and optimal solution?",
                "type": "bool",
                "default": d["crn_init_opt"],
            },
        ]
    }


@app.get("/plots")
def list_plots():
    """Returns a flat list of plot names derived from PlotType."""
    plot_type_cls = PlotType

    plots = []
    try:
        plots = [member.name for member in plot_type_cls]
        source = "enum"
    except TypeError:
        plots = [n for n in dir(plot_type_cls) if n.isupper()]
        source = "class-attrs"

    return {"plots": plots, "source": source}


def extract_params_from_config(config_cls):
    """Extract parameter info (name, default, description) from a Pydantic BaseModel config."""
    params = []
    if config_cls and hasattr(config_cls, "model_fields"):
        for name, field in config_cls.model_fields.items():
            default = None
            if field.default_factory is not None:
                try:
                    default = field.default_factory()
                except Exception:
                    default = "<factory>"
            else:
                default = field.default

            params.append(
                {
                    "name": name,
                    "default": default,
                    "description": field.description or "",
                }
            )
    return params


# ── Solver and problem info endpoints ─
@app.get("/solvers")
def get_solvers():
    """Return all available solvers with display names."""
    return {"solvers": list(SOLVER_ABBR_TO_FULL.values())}


@app.get("/problems")
def get_problems():
    """Return all available problems with display names."""
    return {"problems": list(PROBLEM_ABBR_TO_FULL.values())}


@app.get("/solver_params/{solver_name}")
def get_solver_params(solver_name: str):
    """Return parameters for a solver (accepts display name)."""
    # Convert display name to abbreviated name
    abbr_name = SOLVER_FULL_TO_ABBR.get(solver_name, solver_name)
    solver_cls = solver_directory.get(abbr_name)
    if solver_cls is None:
        return {"parameters": []}

    params = []
    config_cls = getattr(solver_cls, "config_class", None)
    params += extract_params_from_config(config_cls)

    return {"parameters": params}


@app.get("/problem_params/{problem_name}")
def get_problem_params(problem_name: str):
    """Return parameters for both the problem and its model config (accepts display name)."""
    abbr_name = PROBLEM_FULL_TO_ABBR.get(problem_name, problem_name)
    problem_cls = problem_directory.get(abbr_name)
    if problem_cls is None:
        return {"parameters": []}

    params = []
    config_cls = getattr(problem_cls, "config_class", None)
    params += extract_params_from_config(config_cls)

    model_cls = getattr(problem_cls, "model_class", None)
    if model_cls is not None:
        model_config_cls = getattr(model_cls, "config_class", None)
        params += extract_params_from_config(model_config_cls)
    else:
        try:
            sig = inspect.signature(problem_cls)
            if "model" in sig.parameters:
                model_default = sig.parameters["model"].default
                model_config_cls = getattr(model_default.__class__, "config_class", None)
                params += extract_params_from_config(model_config_cls)
        except Exception:
            pass

    return {"parameters": params}


@app.get("/plot_params/{plot_name}")
def get_plot_params(plot_name: str):
    """Return parameter specs for plots that need them."""
    name = plot_name.strip().upper()
    if name in ["ALL", "MEAN", "QUANTILE"]:
        return {"parameters": extract_params_from_config(PlotProgressCurvesConfig)}
    if name in ["VIOLIN", "BOX"]:
        return {"parameters": extract_params_from_config(PlotTerminalProgressCurvesConfig)}
    if name in [
        "CDF_SOLVABILITY",
        "QUANTILE_SOLVABILITY",
        "DIFFERENCE_OF_CDF_SOLVABILITY",
        "DIFFERENCE_OF_QUANTILE_SOLVABILITY",
    ]:
        return {"parameters": extract_params_from_config(PlotSolvabilityProfilesConfig)}
    if name in ["AREA", "AREA_MEAN", "AREA_STD_DEV"]:
        return {"parameters": extract_params_from_config(PlotAreaScatterplotsConfig)}
    if name == "SOLVE_TIME_CDF":
        return {"parameters": extract_params_from_config(PlotSolvabilityCDFConfig)}
    if name == "TERMINAL_SCATTER":
        return {"parameters": extract_params_from_config(PlotTerminalScatterplotsConfig)}
    if name == "SOLUTION_DISPERSION":
        return {"parameters": extract_params_from_config(PlotSolutionDispersionConfig)}
    return {"parameters": []}


# ── Compatibility checking ──
@app.post("/check_compatibility")
def check_compatibility(payload: dict):
    """Check compatibility between solvers and problems."""
    solvers = payload.get("solvers", [])
    problems = payload.get("problems", [])

    compatibility = {}

    for display_name in solvers:
        abbr_name = SOLVER_FULL_TO_ABBR.get(display_name, display_name)
        solver_cls = solver_directory.get(abbr_name)
        if not solver_cls:
            continue
        solver = solver_cls()
        compatibility[display_name] = {}

        for prob_display_name in problems:
            prob_abbr_name = PROBLEM_FULL_TO_ABBR.get(prob_display_name, prob_display_name)
            problem_cls = problem_directory.get(prob_abbr_name)
            if not problem_cls:
                continue
            problem = problem_cls()

            try:
                exp = Experiment(solver=solver, problem=problem)
                err = check_experiment_compatibility(exp)
                if err.strip() == "":
                    compatibility[display_name][prob_display_name] = {
                        "compatible": True,
                        "message": "",
                    }
                else:
                    compatibility[display_name][prob_display_name] = {
                        "compatible": False,
                        "message": err,
                    }
            except Exception as e:
                compatibility[display_name][prob_display_name] = {
                    "compatible": False,
                    "message": str(e),
                }

    return {"compatibility": compatibility}


# ── Rerun detection ──
def _check_rerun_logic(payload: dict) -> bool:
    """Returns True if experiment needs to rerun, False if only plots changed."""
    last_run_id = payload.get("last_run_id")
    if not last_run_id:
        print("check_rerun: no last_run_id, needs rerun")
        return True

    config_path = RESULTS_DIR / last_run_id / "experiment_config.json"
    experiments_path = RESULTS_DIR / last_run_id / "results.pkl"

    if not config_path.exists() or not experiments_path.exists():
        print(
            f"check_rerun: missing files - config:{config_path.exists()} pkl:{experiments_path.exists()}"
        )
        return True

    import json
    import pickle

    with config_path.open(encoding="utf-8") as f:
        saved = json.load(f)

    # Older runs only executed the solvers/problems their plots selected, so
    # their results can't serve plots that select others. Force a rerun.
    maps_path = RESULTS_DIR / last_run_id / "index_maps.pkl"
    if not maps_path.exists():
        print("check_rerun: missing index_maps.pkl, needs rerun")
        return True
    with maps_path.open("rb") as f:
        maps = pickle.load(f)
    if len(maps["solver_idx_map"]) < len(saved["solvers"]) or len(maps["problem_idx_map"]) < len(
        saved["problems"]
    ):
        print("check_rerun: saved results cover only a subset of solvers/problems, needs rerun")
        return True

    new_problems = [
        {
            "name": PROBLEM_FULL_TO_ABBR.get(p["name"], p["name"]),
            "fixed_factors": p.get("fixed_factors", {}),
            "model_fixed_factors": p.get("model_fixed_factors", {}),
        }
        for p in payload.get("problems", [])
    ]
    new_solvers = [
        {
            "name": SOLVER_FULL_TO_ABBR.get(s["name"], s["name"]),
            "fixed_factors": s.get("fixed_factors", {}),
        }
        for s in payload.get("solvers", [])
    ]
    new_params = payload.get("experiment_params", {})

    problems_match = saved["problems"] == new_problems
    solvers_match = saved["solvers"] == new_solvers
    params_match = saved["experiment_params"] == new_params

    print(f"check_rerun: problems={problems_match}, solvers={solvers_match}, params={params_match}")
    if not problems_match:
        print(f"  saved problems: {saved['problems']}")
        print(f"  new problems:   {new_problems}")
    if not solvers_match:
        print(f"  saved solvers:  {saved['solvers']}")
        print(f"  new solvers:    {new_solvers}")
    if not params_match:
        print(f"  saved params:   {saved['experiment_params']}")
        print(f"  new params:     {new_params}")

    return not (problems_match and solvers_match and params_match)


def _apply_rename(obj, rename: str | None, kind: str) -> None:
    """Set a user-defined name on a solver or problem; an empty name is rejected."""
    if rename is None:
        return
    if rename == "":
        raise ValueError(f"{kind} rename cannot be an empty string.")
    obj.name = rename


# ── Plot generation ──
def generate_plots(
    plots_config,
    all_experiments,
    needed_solver_indices,
    needed_problem_indices,
    solver_idx_map,
    problem_idx_map,
    solvers_config,
    problems_config,
    folder,
    run_crn_options=DEFAULT_CRN_OPTIONS,
):
    """Shared plot generation logic used by both run_experiment_async and run_plots_only."""
    from simopt.analysis.auc import Auc
    from simopt.analysis.deterministic_feasibility_progress import DeterministicFeasibilityProgress
    from simopt.analysis.deterministic_terminal_feasibility import DeterministicTerminalFeasibility
    from simopt.analysis.diff import DiffSolvability
    from simopt.analysis.feasibility_progress import FeasibilityProgress
    from simopt.analysis.progress_curve import ProgressCurve
    from simopt.analysis.solution_dispersion import SolutionDispersion
    from simopt.analysis.solvability_cdf import SolvabilityCdf
    from simopt.analysis.solvability_profile import SolvabilityProfile
    from simopt.analysis.terminal_feasibility import TerminalFeasibility
    from simopt.analysis.terminal_progress import TerminalProgress
    from simopt.analysis.terminal_scatterplot import TerminalScatter
    from simopt.experiment.plot import save_plots
    from simopt.options import ConfidenceIntervalOptions

    plot_files = []

    for plot_cfg in plots_config:
        plot_type_name = plot_cfg.get("plot_type", "MEAN").upper()
        plot_params = plot_cfg.get("params", {})
        plot_solvers = plot_cfg.get("solvers")
        plot_problems = plot_cfg.get("problems")

        # Map selected indices to experiment array positions
        if plot_solvers:
            plot_solver_abbrs = [SOLVER_FULL_TO_ABBR.get(s, s) for s in plot_solvers]
            orig_solver_indices = [
                i for i, s in enumerate(solvers_config) if s["name"] in plot_solver_abbrs
            ]
            solver_exp_indices = [solver_idx_map[i] for i in orig_solver_indices]
        else:
            solver_exp_indices = list(range(len(needed_solver_indices)))

        if plot_problems:
            plot_problem_abbrs = [PROBLEM_FULL_TO_ABBR.get(p, p) for p in plot_problems]
            orig_problem_indices = [
                i for i, p in enumerate(problems_config) if p["name"] in plot_problem_abbrs
            ]
            problem_exp_indices = [problem_idx_map[i] for i in orig_problem_indices]
        else:
            problem_exp_indices = list(range(len(needed_problem_indices)))

        if not solver_exp_indices or not problem_exp_indices:
            continue

        per_problem = plot_type_name in {
            "ALL",
            "MEAN",
            "QUANTILE",
            "BOX",
            "VIOLIN",
            "SOLVE_TIME_CDF",
            "SOLVE_TIME_QUANTILE",
            "ALL_FEASIBILITY_PROGRESS",
            "MEAN_FEASIBILITY_PROGRESS",
            "QUANTILE_FEASIBILITY_PROGRESS",
            "FEASIBILITY_SCATTER",
            "FEASIBILITY_VIOLIN",
            "DETERMINISTIC_FEASIBILITY_PROGRESS",
            "DETERMINISTIC_FEASIBILITY_SCATTER",
            "SOLUTION_DISPERSION",
        }
        if not per_problem and len(problem_exp_indices) < 2:
            print(f"Warning: {plot_type_name} requires multiple problems. Skipping.")
            continue
        problem_groups = (
            [[index] for index in problem_exp_indices] if per_problem else [problem_exp_indices]
        )
        for problem_group in problem_groups:
            try:
                pairs = [
                    all_experiments[exp_prob_idx][exp_solver_idx]
                    for exp_prob_idx in problem_group
                    for exp_solver_idx in solver_exp_indices
                ]
                crn_options = CrnOptions(
                    across_budget=plot_params.get(
                        "crn_across_budget", run_crn_options.across_budget
                    ),
                    across_macroreps=plot_params.get(
                        "crn_across_macroreps", run_crn_options.across_macroreps
                    ),
                    across_x0_xstar=plot_params.get(
                        "crn_across_init_opt", run_crn_options.across_x0_xstar
                    ),
                )
                default_ci = (
                    plot_type_name
                    in {"ALL", "MEAN", "QUANTILE", "AREA", "AREA_MEAN", "AREA_STD_DEV"}
                    or "FEASIBILITY" in plot_type_name
                )
                plot_conf_ints = plot_params.get("plot_conf_ints", default_ci)
                print_max_hw = plot_params.get("print_max_hw", default_ci)
                ci_options = (
                    ConfidenceIntervalOptions(
                        n_bootstraps=plot_params.get("n_bootstraps", 100),
                        confidence_level=plot_params.get("conf_level", 0.95),
                        bias_correction=plot_params.get("bias_correction", True),
                    )
                    if plot_conf_ints or print_max_hw
                    else None
                )
                options = {"ci_options": ci_options, "crn_options": crn_options}
                normalize = plot_params.get(
                    "normalize", plot_type_name not in {"ALL", "MEAN", "QUANTILE"}
                )
                beta = plot_params.get("beta", 0.5)
                solve_tol = plot_params.get("solve_tol", 0.1)
                feasibility_options = {
                    "score_type": plot_params.get("score_type", "inf_norm"),
                    "norm_degree": plot_params.get("norm_degree", 1),
                    "two_sided": plot_params.get(
                        "two_sided",
                        plot_type_name
                        not in {"MEAN_FEASIBILITY_PROGRESS", "QUANTILE_FEASIBILITY_PROGRESS"},
                    ),
                }
                if plot_type_name in {"ALL", "MEAN", "QUANTILE"}:
                    config = ProgressCurve(
                        agg=plot_type_name.lower(), normalize=normalize, beta=beta, **options
                    )
                elif plot_type_name in {"BOX", "VIOLIN"}:
                    config = TerminalProgress(plot_type=plot_type_name.lower(), normalize=normalize)
                elif plot_type_name in {"AREA", "AREA_MEAN", "AREA_STD_DEV"}:
                    config = Auc(**options)
                elif plot_type_name == "SOLVE_TIME_CDF":
                    config = SolvabilityCdf(
                        normalize=normalize, solve_tolerance=solve_tol, **options
                    )
                elif plot_type_name == "DETERMINISTIC_FEASIBILITY_PROGRESS":
                    config = DeterministicFeasibilityProgress(
                        score_type=plot_params.get("score_type", "norm"),
                        obj_const=plot_params.get("obj_const", 100.0),
                        feas_tol_upper=plot_params.get("feas_tol_upper", 1e-5),
                        feas_tol_lower=plot_params.get("feas_tol_lower", 1e-8),
                        floor_feas=plot_params.get("floor_feas", False),
                        log_scale=plot_params.get("log_scale", False),
                        log_base=plot_params.get("log_base", 10),
                        sym_log=plot_params.get("sym_log", False),
                        plot_zero=plot_params.get("plot_zero", False),
                    )
                elif plot_type_name == "DETERMINISTIC_FEASIBILITY_SCATTER":
                    config = DeterministicTerminalFeasibility(
                        score_type=plot_params.get("score_type", "norm"),
                        feas_tol=plot_params.get("feas_tol"),
                        feas_tol_lower=plot_params.get("feas_tol_lower", 1e-8),
                        floor_feas=plot_params.get("floor_feas", False),
                        plot_zero=plot_params.get("plot_zero", True),
                        log_scale=plot_params.get("log_scale", False),
                        sym_log=plot_params.get("sym_log", False),
                        **options,
                    )
                elif plot_type_name in {"FEASIBILITY_SCATTER", "FEASIBILITY_VIOLIN"}:
                    config = TerminalFeasibility(
                        plot_type=plot_type_name.lower().removeprefix("feasibility_"),
                        **feasibility_options,
                        **options,
                    )
                elif plot_type_name.endswith("FEASIBILITY_PROGRESS"):
                    config = FeasibilityProgress(
                        agg=plot_type_name.lower().removesuffix("_feasibility_progress"),
                        beta=beta,
                        **feasibility_options,
                        **options,
                    )
                elif plot_type_name == "TERMINAL_SCATTER":
                    config = TerminalScatter(normalize=normalize)
                elif plot_type_name == "SOLUTION_DISPERSION":
                    # ci_options stays at its None default: the plot draws
                    # no intervals, so none are computed.
                    # Validate through the pydantic config model: the
                    # web form sends scale as free text, so a mistyped
                    # value must fail here with a clear validation
                    # error, and a cleared field (null/blank) must
                    # fall back to the default, instead of either
                    # reaching analyze and failing obscurely.
                    config = SolutionDispersion(
                        scale=PlotSolutionDispersionConfig(
                            scale=plot_params.get("scale", "x0_xstar")
                        ).scale,
                        crn_options=crn_options,
                    )
                elif plot_type_name in {
                    "CDF_SOLVABILITY",
                    "QUANTILE_SOLVABILITY",
                    "SOLVE_TIME_QUANTILE",
                    "DIFFERENCE_OF_CDF_SOLVABILITY",
                    "DIFFERENCE_OF_QUANTILE_SOLVABILITY",
                }:
                    profile_options: dict[str, Any] = {
                        "plot_type": "quantile" if "QUANTILE" in plot_type_name else "cdf",
                        "normalize": normalize,
                        "solve_tolerance": solve_tol,
                        "beta": beta,
                        **options,
                    }
                    if plot_type_name.startswith("DIFFERENCE_OF"):
                        ref_solver = plot_params.get("ref_solver")
                        if ref_solver is None:
                            raise ValueError("Difference plots require ref_solver.")
                        config = DiffSolvability(reference_solver=ref_solver, **profile_options)
                    else:
                        config = SolvabilityProfile(**profile_options)
                else:
                    raise ValueError(f"Unsupported plot type: {plot_type_name}")

                if per_problem:
                    exp_prob_idx = problem_group[0]
                    actual_prob_idx = needed_problem_indices[exp_prob_idx]
                    if plot_type_name == "SOLVE_TIME_CDF":
                        filename = f"solvability_cdf_problem_{actual_prob_idx + 1}.png"
                    elif plot_type_name == "SOLUTION_DISPERSION":
                        filename = f"solution_dispersion_problem_{actual_prob_idx + 1}.png"
                    else:
                        filename = f"{plot_type_name.lower()}_progress_curves_problem_{actual_prob_idx + 1}.png"
                elif plot_type_name in {"AREA", "AREA_MEAN", "AREA_STD_DEV"}:
                    filename = f"{plot_type_name.lower()}_area_scatterplot.png"
                elif plot_type_name == "TERMINAL_SCATTER":
                    filename = "terminal_scatterplot.png"
                else:
                    filename = f"{plot_type_name.lower()}_solvability_profile.png"
                paths = save_plots(
                    pairs,
                    config,
                    output_dir=folder,
                    filename=filename,
                    all_in_one=plot_params.get("all_in_one", True),
                    plot_title=plot_params.get("plot_title"),
                    legend_loc=plot_params.get("legend_loc"),
                    plot_conf_ints=plot_conf_ints,
                    print_max_hw=print_max_hw,
                    plot_zero=plot_params.get("plot_zero", True),
                    plot_optimal=plot_params.get("plot_optimal", False),
                    save_as_pickle=plot_params.get("save_as_pickle", False),
                )
                for path in paths:
                    plot_files.append(path.name)
                    print(f"  Saved {path.name}")
            except Exception as e:
                print(f"Error generating {plot_type_name} plot: {e}")
                import traceback

                traceback.print_exc()

    return plot_files


# ── Output capture ──
def setup_print_capture(log_file):
    """Sets up stdout capture to log file. Returns (original_stdout, capture_instance)."""
    import json as _json
    import sys
    import threading

    write_lock = threading.Lock()

    class PrintCapture:
        def __init__(self, original) -> None:
            self.original = original
            self.buf = ""

        def write(self, text):
            self.original.write(text)
            self.buf += text
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                line = line.strip()
                if line:
                    entry = {
                        "time": __import__("datetime").datetime.now().strftime("%H:%M:%S"),
                        "level": "INFO",
                        "msg": line,
                    }
                    with write_lock, log_file.open("a", encoding="utf-8") as f:
                        f.write(_json.dumps(entry) + "\n")

        def flush(self):
            self.original.flush()

        def isatty(self):
            return False

    original_stdout = sys.stdout
    sys.stdout = PrintCapture(original_stdout)
    return original_stdout


# ── Experiment runner ──
def run_experiment_async(run_id: str, payload: dict):
    """Run the experiment in a background thread."""
    folder = RESULTS_DIR / run_id
    print(f"Results folder: {folder}")
    print(f"Folder exists: {folder.exists()}")

    import json as _json
    import sys

    log_file = folder / "experiment.log"

    original_stdout = setup_print_capture(log_file)
    import logging as _logging

    class PrintForwardHandler(_logging.Handler):
        def emit(self, record):
            if record.name.startswith(("matplotlib", "PIL", "urllib", "findfont")):
                return
            msg = self.format(record)
            if msg.startswith("findfont:"):
                return
            print(msg)

    log_handler = PrintForwardHandler()
    log_handler.setFormatter(_logging.Formatter("%(message)s"))
    log_handler.setLevel(_logging.DEBUG)

    root_logger = _logging.getLogger()
    original_level = root_logger.level
    root_logger.setLevel(_logging.DEBUG)
    root_logger.addHandler(log_handler)

    try:
        update_status(folder, "Running experiments...")

        exp_params = payload.get("experiment_params", {})
        num_macroreps = exp_params.get("num_macroreps", 10)
        num_postreps = exp_params.get("num_postreps", 100)
        num_postnorms = exp_params.get("num_postnorms", 200)

        problems_config = payload.get("problems", [])
        solvers_config = payload.get("solvers", [])
        plots_config = payload.get("plots", [])

        # Convert display names to abbreviated names
        for solver_cfg in solvers_config:
            display_name = solver_cfg["name"]
            abbr_name = SOLVER_FULL_TO_ABBR.get(display_name, display_name)
            solver_cfg["name"] = abbr_name
            print(f"Converted solver: '{display_name}' -> '{abbr_name}'")

        for prob_cfg in problems_config:
            display_name = prob_cfg["name"]
            abbr_name = PROBLEM_FULL_TO_ABBR.get(display_name, display_name)
            prob_cfg["name"] = abbr_name
            print(f"Converted problem: '{display_name}' -> '{abbr_name}'")

        # Validate solver and problem names
        for solver_cfg in solvers_config:
            if solver_cfg["name"] not in solver_directory:
                raise ValueError(
                    f"Solver '{solver_cfg['name']}' not found in solver directory. Available solvers: {list(solver_directory.keys())[:10]}"
                )

        for prob_cfg in problems_config:
            if prob_cfg["name"] not in problem_directory:
                raise ValueError(
                    f"Problem '{prob_cfg['name']}' not found in problem directory. Available problems: {list(problem_directory.keys())[:10]}"
                )

        # Run every configured solver/problem, regardless of which ones the
        # plots select. Later plot-only requests reuse these results and may
        # select any configured solver/problem, so all of them must exist.
        needed_solver_indices = list(range(len(solvers_config)))
        needed_problem_indices = list(range(len(problems_config)))

        solver_idx_map = {
            orig_idx: new_idx for new_idx, orig_idx in enumerate(needed_solver_indices)
        }
        problem_idx_map = {
            orig_idx: new_idx for new_idx, orig_idx in enumerate(needed_problem_indices)
        }

        print(
            f"Running experiments for {len(needed_solver_indices)} solvers and {len(needed_problem_indices)} problems"
        )

        # Experiments for the same problem share one Problem so they normalize together
        experiments_by_problem = []
        for prob_idx in needed_problem_indices:
            prob_cfg = problems_config[prob_idx]
            print(f"Creating problem {prob_idx + 1}: {prob_cfg['name']}")
            print(f"  Problem factors: {prob_cfg.get('fixed_factors', {})}")
            problem = problem_directory[prob_cfg["name"]](
                fixed_factors=prob_cfg.get("fixed_factors", {}),
                model_fixed_factors=prob_cfg.get("model_fixed_factors", {}),
            )
            _apply_rename(problem, prob_cfg.get("rename"), "Problem")

            experiments_same_problem = []
            for solver_idx in needed_solver_indices:
                solver_cfg = solvers_config[solver_idx]
                print(f"Creating Experiment with solver={solver_cfg['name']}")
                print(f"  Solver factors: {solver_cfg.get('fixed_factors', {})}")
                solver = solver_directory[solver_cfg["name"]](
                    fixed_factors=solver_cfg.get("fixed_factors", {})
                )
                _apply_rename(solver, solver_cfg.get("rename"), "Solver")
                experiments_same_problem.append(Experiment(solver=solver, problem=problem))
            experiments_by_problem.append(experiments_same_problem)

        all_experiment_list = [e for group in experiments_by_problem for e in group]
        run_crn_options = CrnOptions()
        print(
            f"Running {len(all_experiment_list)} experiments with {num_macroreps} macroreps, "
            f"{num_postreps} postreps and {num_postnorms} postnorms..."
        )
        analysis_inputs = api.run(
            all_experiment_list,
            SimulationConfig(
                n_mreps=num_macroreps, n_preps=num_postreps, n_preps_x0_xstar=num_postnorms
            ),
            run_crn_options,
        )
        print("Finished running experiments.")

        all_experiments = []
        offset = 0
        for experiments_same_problem in experiments_by_problem:
            group_inputs = analysis_inputs[offset : offset + len(experiments_same_problem)]
            offset += len(experiments_same_problem)
            all_experiments.append(list(zip(experiments_same_problem, group_inputs, strict=True)))

        import pickle

        with (folder / "results.pkl").open("wb") as f:
            pickle.dump(all_experiments, f)
        with (folder / "index_maps.pkl").open("wb") as f:
            pickle.dump(
                {
                    "needed_solver_indices": needed_solver_indices,
                    "needed_problem_indices": needed_problem_indices,
                    "solver_idx_map": solver_idx_map,
                    "problem_idx_map": problem_idx_map,
                    "crn_options": run_crn_options,
                },
                f,
            )

        print("Generating plots...")
        plot_files = generate_plots(
            plots_config=plots_config,
            all_experiments=all_experiments,
            needed_solver_indices=needed_solver_indices,
            needed_problem_indices=needed_problem_indices,
            solver_idx_map=solver_idx_map,
            problem_idx_map=problem_idx_map,
            solvers_config=solvers_config,
            problems_config=problems_config,
            folder=folder,
            run_crn_options=run_crn_options,
        )

        config_to_save = {
            "problems": [
                {
                    "name": p["name"],
                    "fixed_factors": p.get("fixed_factors", {}),
                    "model_fixed_factors": p.get("model_fixed_factors", {}),
                }
                for p in problems_config
            ],
            "solvers": [
                {"name": s["name"], "fixed_factors": s.get("fixed_factors", {})}
                for s in solvers_config
            ],
            "experiment_params": exp_params,
        }
        with (folder / "experiment_config.json").open("w", encoding="utf-8") as f:
            _json.dump(config_to_save, f)

        # Create final results page with plots
        update_status(folder, "Complete!", plot_files)
        print(f"Experiment {run_id} completed successfully!")

    except Exception as e:
        error_msg = f"Error: {e!s}"
        update_status(folder, error_msg)
        print(f"Experiment {run_id} failed: {error_msg}")
        import traceback

        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        root_logger.removeHandler(log_handler)
        root_logger.setLevel(original_level)


# ── Results page generation ──
def update_status(
    folder: Path,
    status: str,
    plot_files: list[str] | None = None,
):
    """Update the results page with current status and plots."""
    run_id = folder.name
    plots_html = ""
    if plot_files:
        plot_cards = ""
        minimized_icons = ""
        preview_data = ""
        for i, plot_file in enumerate(plot_files):
            plot_id = f"plot_{i}"
            label = plot_file.replace("_", " ").replace(".png", "")
            plot_cards += f"""
            <div class="plot-card" id="{plot_id}">
                <div class="plot-card-header">
                    <span class="plot-label">{label}</span>
                    <button class="collapse-btn" onclick="collapsePlot('{plot_id}')" title="Minimize plot" aria-label="Minimize plot">&minus;</button>
                </div>
                <img src="/results/{run_id}/{plot_file}" alt="{plot_file}">
            </div>
            """
            minimized_icons += f"""
            <div class="mini-icon" id="mini_{plot_id}" style="display:none;"
                 onmouseenter="expandPreview('{plot_id}', this)"
                 onmouseleave="collapsePreview()"
                 onclick="restorePlot('{plot_id}')">
                <div class="mini-thumbnail-wrapper">
                    <img src="{plot_file}" alt="{label}" class="mini-thumbnail">
                    <div class="mini-overlay">
                        <span class="mini-restore-hint">Restore</span>
                    </div>
                </div>
                <span class="mini-label">{label}</span>
            </div>
            """
            preview_data += (
                f'"{plot_id}": {{"src": "/results/{run_id}/{plot_file}", "label": "{label}"}},'
            )

        plot_count = f"{len(plot_files)} plot{'' if len(plot_files) == 1 else 's'}"
        plots_html = f"""
        <div class="section-head"><h2>Plots</h2><span>{plot_count}</span></div>
        <div id="plots-grid">{plot_cards}</div>
        <div id="minimized-tray">{minimized_icons}</div>
        <div id="global-preview" style="display:none;">
            <img id="global-preview-img" src="" alt="">
            <p id="global-preview-label"></p>
        </div>
        <script>var previewData = {{ {preview_data} }};</script>
        """

    status_class = (
        "success"
        if status == "Complete!"
        else ("error" if status.startswith("Error:") else "running")
    )
    is_running_js = "true" if status_class == "running" else "false"
    log_dot_class = "" if status_class == "running" else " idle"
    safe_status = html_escape(status)
    if status_class == "error":
        status_html = (
            '<span class="status error"><span class="status-dot"></span>Failed</span>'
            f'<p class="status-detail">{safe_status}</p>'
        )
    else:
        status_html = f'<span class="status {status_class}"><span class="status-dot"></span>{safe_status}</span>'

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <title>Experiment {run_id} &ndash; SimOpt</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --nav-bg: #17223a; --nav-ink: #b9c2d3; --brand-accent: #5ec2c9;
            --canvas: #eef1f4; --surface: #ffffff; --ink: #17223a; --text: #3e475b;
            --muted: #6a7387; --muted-2: #98a0b0; --border: #dde2e9; --border-strong: #c9d0da;
            --chip-bg: #e7ebf0; --primary: #0b6477; --primary-hover: #084f5e; --primary-tint: #e3f0f2;
            --focus: #3b9aab; --ok: #2f8a5f; --ok-tint: #e6f3ec; --bad: #c2423a; --bad-tint: #fbeceb;
            --radius: 7px; --radius-lg: 10px;
            --shadow-sm: 0 1px 2px rgba(23,34,58,0.05); --shadow-lg: 0 12px 32px rgba(23,34,58,0.22);
            --font-sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
            --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: var(--font-sans); font-size: 14px; line-height: 1.5; color: var(--text);
            background: var(--canvas); min-height: 100vh;
            -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
        }}
        a {{ color: var(--primary); text-decoration: none; font-weight: 500; }}
        a:hover {{ color: var(--primary-hover); }}
        button {{ font-family: inherit; cursor: pointer; }}
        button:focus-visible {{ outline: 2px solid var(--focus); outline-offset: 2px; }}

        /* ── Header (matches the app) ── */
        .topbar {{
            background: var(--nav-bg); height: 52px; padding: 0 1.5rem;
            display: flex; align-items: center; justify-content: space-between; gap: 1rem;
            position: sticky; top: 0; z-index: 200;
        }}
        .brand {{ display: inline-flex; align-items: center; gap: 0.55rem; color: #fff; font-size: 17px; font-weight: 600; letter-spacing: -0.01em; }}
        .brand:hover {{ color: #fff; }}
        .brand svg {{ width: 22px; height: 22px; color: var(--brand-accent); }}
        .topbar-link {{ color: var(--nav-ink); font-size: 14px; }}
        .topbar-link:hover {{ color: #fff; }}

        .container {{ max-width: 1480px; margin: 0 auto; padding: 1.5rem 1.5rem 7rem; }}

        /* ── Summary ── */
        .summary {{
            background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
            box-shadow: var(--shadow-sm); padding: 1.25rem 1.5rem; margin-bottom: 1.5rem;
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1rem;
        }}
        .summary h1 {{ color: var(--ink); font-size: 18px; font-weight: 600; letter-spacing: -0.01em; line-height: 1.3; }}
        .run-id {{ margin-top: 0.2rem; color: var(--muted); font-size: 13px; }}
        .run-id code {{ font-family: var(--font-mono); font-size: 12.5px; color: var(--text); }}
        .status {{
            display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.35rem 0.85rem;
            border-radius: 999px; font-weight: 600; font-size: 13px; white-space: nowrap;
        }}
        .status-dot {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; flex: none; }}
        .status.running {{ background: var(--primary-tint); color: var(--primary); }}
        .status.running .status-dot {{ animation: pulse 1.5s infinite; }}
        .status.success {{ background: var(--ok-tint); color: var(--ok); }}
        .status.error   {{ background: var(--bad-tint); color: var(--bad); }}
        .status-detail {{
            flex-basis: 100%; color: var(--bad); background: var(--bad-tint); border-radius: var(--radius);
            padding: 0.6rem 0.8rem; font-size: 13px; line-height: 1.5; overflow-wrap: anywhere;
        }}
        @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.3; }} }}

        /* ── Log panel ── */
        .log-panel {{
            background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
            box-shadow: var(--shadow-sm); margin-bottom: 1.5rem; overflow: hidden;
        }}
        .log-header {{
            display: flex; align-items: center; justify-content: space-between; gap: 1rem;
            padding: 0.8rem 1.25rem; cursor: pointer; user-select: none;
        }}
        .log-header:hover {{ background: #f7f9fb; }}
        .log-header-left {{ display: flex; align-items: center; gap: 0.6rem; }}
        .log-title {{ color: var(--ink); font-size: 15px; font-weight: 600; }}
        .log-dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--ok); flex-shrink: 0; animation: pulse 1.5s infinite; }}
        .log-dot.idle {{ background: var(--muted-2); animation: none; }}
        .log-chevron {{ color: var(--muted-2); font-size: 10px; transition: transform 0.2s ease; }}
        .log-chevron.open {{ transform: rotate(180deg); }}
        .log-controls {{ display: flex; gap: 0.4rem; align-items: center; }}
        .log-btn {{
            background: var(--surface); border: 1px solid var(--border-strong); color: var(--muted);
            font-size: 12px; font-weight: 500; height: 28px; padding: 0 0.7rem; border-radius: 6px;
            transition: background 0.15s, color 0.15s, border-color 0.15s;
        }}
        .log-btn:hover {{ background: var(--canvas); color: var(--ink); border-color: var(--muted-2); }}
        .log-btn.on {{ color: var(--primary); border-color: var(--primary); background: var(--primary-tint); }}
        .log-body-wrapper {{ display: none; border-top: 1px solid var(--border); }}
        .log-body-wrapper.open {{ display: block; }}
        #log-body {{
            padding: 0.75rem 1.25rem; height: 280px; overflow-y: auto;
            font-family: var(--font-mono); font-size: 12px; line-height: 1.75; background: #f7f9fb;
        }}
        .log-entry {{ display: flex; gap: 1rem; padding: 0.05rem 0; }}
        .log-time {{ color: var(--muted-2); flex-shrink: 0; min-width: 58px; font-variant-numeric: tabular-nums; }}
        .log-msg {{ color: var(--text); word-break: break-word; }}
        .log-msg .kw-success {{ color: var(--ok); font-weight: 500; }}
        .log-msg .kw-error   {{ color: var(--bad); font-weight: 500; }}
        .log-msg .kw-running {{ color: var(--primary); }}
        .log-msg .kw-saved   {{ color: var(--ink); font-weight: 500; }}
        .log-empty {{ color: var(--muted-2); padding: 0.5rem 0; }}

        /* ── Plot grid ── */
        .section-head {{ display: flex; align-items: baseline; gap: 0.6rem; margin: 0.5rem 0 0.9rem; }}
        .section-head h2 {{ color: var(--ink); font-size: 15px; font-weight: 600; }}
        .section-head span {{ color: var(--muted); font-size: 13px; }}
        #plots-grid {{
            display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 520px), 1fr)); gap: 1.5rem;
        }}
        .plot-card {{
            background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
            box-shadow: var(--shadow-sm); overflow: hidden;
        }}
        .plot-card-header {{
            display: flex; align-items: center; justify-content: space-between; gap: 0.75rem;
            padding: 0.6rem 0.75rem 0.6rem 1.1rem; border-bottom: 1px solid var(--border);
        }}
        .plot-label {{ display: inline-block; font-size: 13.5px; font-weight: 600; color: var(--ink); }}
        .plot-label::first-letter {{ text-transform: uppercase; }}
        .collapse-btn {{
            width: 28px; height: 28px; border-radius: 6px; border: 1px solid transparent; background: transparent;
            color: var(--muted); font-size: 18px; line-height: 1; display: flex; align-items: center; justify-content: center;
            flex-shrink: 0; transition: background 0.15s, color 0.15s, border-color 0.15s;
        }}
        .collapse-btn:hover {{ background: var(--canvas); border-color: var(--border-strong); color: var(--ink); }}
        .plot-card img {{ width: 100%; height: auto; display: block; padding: 0.5rem; }}

        /* ── Minimized tray ── */
        #minimized-tray {{
            position: fixed; bottom: 0; left: 0; right: 0; display: none; flex-wrap: wrap; gap: 12px;
            padding: 10px 1.5rem; background: rgba(255,255,255,0.94); backdrop-filter: blur(8px);
            border-top: 1px solid var(--border); box-shadow: 0 -4px 16px rgba(23,34,58,0.06); z-index: 100;
        }}
        .mini-icon {{ position: relative; display: flex; flex-direction: column; align-items: center; gap: 4px; cursor: pointer; }}
        .mini-thumbnail-wrapper {{
            position: relative; width: 72px; height: 52px; border-radius: 6px; overflow: hidden;
            border: 1px solid var(--border-strong); background: var(--surface); transition: border-color 0.15s;
        }}
        .mini-icon:hover .mini-thumbnail-wrapper {{ border-color: var(--primary); }}
        .mini-thumbnail {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
        .mini-overlay {{
            position: absolute; inset: 0; background: rgba(23,34,58,0); display: flex;
            align-items: center; justify-content: center; transition: background 0.15s;
        }}
        .mini-icon:hover .mini-overlay {{ background: rgba(23,34,58,0.55); }}
        .mini-restore-hint {{ color: #fff; font-size: 11px; font-weight: 600; opacity: 0; transition: opacity 0.15s; }}
        .mini-icon:hover .mini-restore-hint {{ opacity: 1; }}
        .mini-label {{
            font-size: 11px; color: var(--muted); text-align: center; max-width: 76px;
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }}
        .mini-icon:hover .mini-label {{ color: var(--primary); }}

        /* ── Global preview ── */
        #global-preview {{
            display: none; position: fixed; width: 380px; background: var(--surface); border-radius: var(--radius-lg);
            border: 1px solid var(--border); box-shadow: var(--shadow-lg); padding: 0.75rem;
            pointer-events: none; z-index: 9999;
        }}
        #global-preview::after {{
            content: ''; position: absolute; top: 100%; left: var(--arrow-left, 50%);
            transform: translateX(-50%); border: 7px solid transparent; border-top-color: var(--surface);
        }}
        #global-preview img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
        #global-preview p {{ font-size: 12.5px; color: var(--muted); text-align: center; margin-top: 0.5rem; font-weight: 500; }}

        @media (max-width: 640px) {{
            .topbar {{ padding: 0 0.75rem; }}
            .container {{ padding: 1rem 0.75rem 7rem; }}
            .summary {{ padding: 1rem; }}
            .log-header {{ padding: 0.75rem 1rem; flex-wrap: wrap; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            * {{ animation: none !important; transition: none !important; }}
        }}
    </style>
    <script>
        var allLogs = [];
        var autoScroll = true;
        var lastLogCount = 0;
        var hasReloadedAfterCompletion = false;
        var lastCompletionDetected = false;

        function fetchLogs() {{
            fetch('experiment.log?t=' + Date.now())
                .then(function(r) {{ return r.text(); }})
                .catch(function() {{ return ''; }})
                .then(function(text) {{
                    if (!text.trim()) return;
                    var lines = text.trim().split('\\n');
                    if (lines.length === lastLogCount) return;
                    lastLogCount = lines.length;
                    allLogs = [];
                    lines.forEach(function(line) {{
                        try {{ allLogs.push(JSON.parse(line)); }} catch(e) {{}}
                    }});
                    renderLogs();
                    var completed = allLogs.some(function(e) {{
                        return e.msg && (
                            e.msg.includes("completed successfully") ||
                            e.msg.includes("Complete!")
                        );
                    }});
                    if (completed && !lastCompletionDetected) {{
                        lastCompletionDetected = true;
                        var reloadKey = 'reloaded_' + window.location.pathname;
                        if (!sessionStorage.getItem(reloadKey)) {{
                            sessionStorage.setItem(reloadKey, '1');
                            setTimeout(function() {{
                                window.location.reload();
                            }}, 1200);
                        }}
                    }}
                }});
        }}

        function colorize(msg) {{
            msg = msg.replace(/(completed successfully|Complete!)/gi, '<span class="kw-success">$1</span>');
            msg = msg.replace(/(error|failed|exception)/gi, '<span class="kw-error">$1</span>');
            msg = msg.replace(/(Running|Starting|Creating|Post-replicating|Post-normalizing)/gi, '<span class="kw-running">$1</span>');
            msg = msg.replace(/(Saved [^ ]+[.]png)/gi, '<span class="kw-saved">$1</span>');
            return msg;
        }}

        function escHtml(s) {{
            return String(s)
                .replace(/&/g,'&amp;').replace(/</g,'&lt;')
                .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
        }}

        function renderLogs() {{
            var body = document.getElementById('log-body');
            if (allLogs.length === 0) {{
                body.innerHTML = '<div class="log-empty">Waiting for output...</div>';
                return;
            }}
            var atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 60;
            body.innerHTML = allLogs.map(function(e) {{
                return '<div class="log-entry">' +
                    '<span class="log-time">' + escHtml(e.time) + '</span>' +
                    '<span class="log-msg">' + colorize(escHtml(e.msg)) + '</span>' +
                    '</div>';
            }}).join('');
            if (autoScroll && atBottom) {{
                body.scrollTop = body.scrollHeight;
            }}
        }}

        var logOpen = false;
        function toggleLog() {{
            logOpen = !logOpen;
            var wrapper = document.getElementById('log-body-wrapper');
            var chevron = document.getElementById('log-chevron');
            if (logOpen) {{
                wrapper.classList.add('open');
                chevron.classList.add('open');
            }} else {{
                wrapper.classList.remove('open');
                chevron.classList.remove('open');
            }}
        }}

        function toggleAutoScroll() {{
            autoScroll = !autoScroll;
            var btn = document.getElementById('autoscroll-btn');
            btn.textContent = autoScroll ? 'Auto-scroll: ON' : 'Auto-scroll: OFF';
            btn.classList.toggle('on', autoScroll);
        }}

        function clearDisplay() {{
            allLogs = [];
            renderLogs();
        }}

        // ── Plot functions ──
        function collapsePlot(plotId) {{
            document.getElementById(plotId).style.display = 'none';
            document.getElementById('mini_' + plotId).style.display = 'flex';
            document.getElementById('minimized-tray').style.display = 'flex';
        }}

        function restorePlot(plotId) {{
            collapsePreview();
            document.getElementById('mini_' + plotId).style.display = 'none';
            var card = document.getElementById(plotId);
            card.style.display = '';
            var anyMinimized = Array.prototype.some.call(
                document.querySelectorAll('.mini-icon'),
                function(el) {{ return el.style.display !== 'none'; }}
            );
            if (!anyMinimized) document.getElementById('minimized-tray').style.display = 'none';
            card.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
        }}

        function expandPreview(plotId, iconEl) {{
            var preview = document.getElementById('global-preview');
            var data = previewData[plotId];
            if (!data) return;
            document.getElementById('global-preview-img').src = data.src;
            document.getElementById('global-preview-img').alt = data.label;
            document.getElementById('global-preview-label').textContent = data.label;
            preview.style.display = 'block';
            preview.style.visibility = 'hidden';
            preview.style.left = '0px';
            preview.style.top = '0px';
            var previewW = preview.offsetWidth;
            var previewH = preview.offsetHeight;
            var margin = 12;
            var iconRect = iconEl.getBoundingClientRect();
            var left = iconRect.left + iconRect.width / 2 - previewW / 2;
            var top = iconRect.top - previewH - 14;
            var clampedLeft = Math.max(margin, Math.min(left, window.innerWidth - previewW - margin));
            preview.style.left = clampedLeft + 'px';
            preview.style.top = top + 'px';
            var arrowLeft = (iconRect.left + iconRect.width / 2) - clampedLeft;
            preview.style.setProperty('--arrow-left', arrowLeft + 'px');
            preview.style.visibility = 'visible';
        }}

        function collapsePreview() {{
            document.getElementById('global-preview').style.display = 'none';
        }}

        // ── Init ──
        function saveLogState() {{
            sessionStorage.setItem('logOpen', logOpen ? '1' : '0');
        }}

        window.addEventListener('beforeunload', saveLogState);

        window.addEventListener('DOMContentLoaded', function() {{
            var savedOpen = sessionStorage.getItem('logOpen');
            if (savedOpen === '1') {{
                logOpen = true;
                document.getElementById('log-body-wrapper').classList.add('open');
                document.getElementById('log-chevron').classList.add('open');
            }}
            fetchLogs();
            if ({is_running_js}) {{
                setInterval(fetchLogs, 1500);
            }}
        }});
    </script>
</head>
<body>
    <header class="topbar">
        <a class="brand" href="/">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 4 L8 13 L12 9 L16 17 L21 19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="21" cy="19" r="2.2" fill="currentColor"/></svg>
            SimOpt
        </a>
        <a class="topbar-link" href="/">Back to simulator</a>
    </header>
    <main class="container">

        <section class="summary">
            <div>
                <h1>Experiment results</h1>
                <p class="run-id">Run <code>{run_id}</code></p>
            </div>
            {status_html}
        </section>

        <section class="log-panel">
            <div class="log-header" onclick="toggleLog()">
                <div class="log-header-left">
                    <div class="log-dot{log_dot_class}" id="log-dot"></div>
                    <span class="log-title">Output Log</span>
                    <span class="log-chevron" id="log-chevron">&#9660;</span>
                </div>
                <div class="log-controls">
                    <button class="log-btn on" id="autoscroll-btn"
                        onclick="event.stopPropagation(); toggleAutoScroll();">Auto-scroll: ON</button>
                    <button class="log-btn"
                        onclick="event.stopPropagation(); clearDisplay();">Clear</button>
                </div>
            </div>
            <div class="log-body-wrapper" id="log-body-wrapper">
                <div id="log-body">
                    <div class="log-empty">Waiting for output…</div>
                </div>
            </div>
        </section>

        {plots_html}

    </main>
    <div id="global-preview" style="display:none;">
        <img id="global-preview-img" src="" alt="">
        <p id="global-preview-label"></p>
    </div>
</body>
</html>"""

    with (folder / "index.html").open("w", encoding="utf-8") as f:
        f.write(html_content)


# ── Plot-only rerun ──
def run_plots_only(run_id: str, payload: dict):
    """Regenerate plots only using saved experiment objects."""
    import pickle

    folder = RESULTS_DIR / run_id

    import sys

    log_file = folder / "experiment.log"

    original_stdout = setup_print_capture(log_file)

    try:
        print("Reusing existing experiment results, generating new plots only...")
        update_status(folder, "Generating plots...")

        # Defensive guard: _check_rerun_logic already re-runs legacy-only results via HTTP.
        if not (folder / "results.pkl").exists() and (folder / "experiments.pkl").exists():
            raise ValueError(
                "This experiment was saved by an older version and cannot be reused "
                "for plots. Please re-run the experiment."
            )
        with (folder / "results.pkl").open("rb") as f:
            all_experiments = pickle.load(f)
        with (folder / "index_maps.pkl").open("rb") as f:
            maps = pickle.load(f)

        needed_solver_indices = maps["needed_solver_indices"]
        needed_problem_indices = maps["needed_problem_indices"]
        solver_idx_map = maps["solver_idx_map"]
        problem_idx_map = maps["problem_idx_map"]
        run_crn_options = maps["crn_options"]

        plot_files = []

        plots_config = payload.get("plots", [])
        solvers_config = payload.get("solvers", [])
        problems_config = payload.get("problems", [])

        # Convert display names
        for solver_cfg in solvers_config:
            solver_cfg["name"] = SOLVER_FULL_TO_ABBR.get(solver_cfg["name"], solver_cfg["name"])
        for prob_cfg in problems_config:
            prob_cfg["name"] = PROBLEM_FULL_TO_ABBR.get(prob_cfg["name"], prob_cfg["name"])

        plot_files = generate_plots(
            plots_config=plots_config,
            all_experiments=all_experiments,
            needed_solver_indices=needed_solver_indices,
            needed_problem_indices=needed_problem_indices,
            solver_idx_map=solver_idx_map,
            problem_idx_map=problem_idx_map,
            solvers_config=solvers_config,
            problems_config=problems_config,
            folder=folder,
            run_crn_options=run_crn_options,
        )

        update_status(folder, "Complete!", plot_files)
        print("Plots generated successfully!")

    except Exception as e:
        print(f"Error generating plots: {e}")
        import traceback

        traceback.print_exc()
        update_status(folder, f"Error: {e!s}")
    finally:
        sys.stdout = original_stdout


# ── API endpoints ──
@app.post("/api/run")
def run_experiment(payload: Annotated[dict[str, Any], Body()]):
    from datetime import datetime

    needs_rerun = _check_rerun_logic(payload)

    if needs_rerun:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = RESULTS_DIR / run_id
        folder.mkdir(parents=True, exist_ok=True)
        update_status(folder, "Initializing...")
        thread = threading.Thread(target=run_experiment_async, args=(run_id, payload))
        thread.daemon = True
        thread.start()
    else:
        run_id = payload.get("last_run_id")
        if not isinstance(run_id, str):
            return {"error": "Missing last_run_id for plot-only run"}
        folder = RESULTS_DIR / run_id
        print(f"Skipping rerun, generating plots only for {run_id}")
        thread = threading.Thread(target=run_plots_only, args=(run_id, payload))
        thread.daemon = True
        thread.start()

    return {"id": run_id}


@app.get("/api/results/{experiment_id}")
def get_results(experiment_id: str):
    """Get results for an experiment."""
    path = Path(f"svelte-app/results/{experiment_id}")
    images = [f"svelte-app/results/{experiment_id}/{p.name}" for p in path.glob("*.png")]
    return {"images": images}


# ── Data farming endpoints ──
class RunModelRequest(BaseModel):
    spec: DesignSpec
    n_reps: int = 10
    crn_across_design_pts: bool = True


def _df_abbr_name(kind: str, name: str) -> str:
    """Convert a display name to its abbreviated name for the given kind."""
    mapping = {"solver": SOLVER_FULL_TO_ABBR, "problem": PROBLEM_FULL_TO_ABBR}.get(kind, {})
    return mapping.get(name, name)


def _df_factor_type(datatype) -> str:
    """Map a factor datatype to one of int/float/bool/list/str/other."""
    for type_name, py_type in [("bool", bool), ("int", int), ("float", float), ("str", str)]:
        if datatype is py_type:
            return type_name
    return "list" if datatype in (list, tuple) else "other"


def _df_json_safe(value):
    """Convert tuples to lists (recursively) so the value is JSON-serializable."""
    if isinstance(value, (list, tuple)):
        return [_df_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _df_json_safe(v) for k, v in value.items()}
    return value


def _df_columns(spec: DesignSpec, rows: list[dict]) -> list[str]:
    """Return design column names: varied, then crossed, then the remaining factors."""
    first = [*spec.varied, *spec.crossed]
    return first + [name for name in (rows[0] if rows else {}) if name not in first]


def _df_design_path(name: str) -> Path:
    """Return the file path of a saved design, rejecting names outside [A-Za-z0-9_-]{1,64}."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise HTTPException(status_code=422, detail="Name must match [A-Za-z0-9_-]{1,64}.")
    return DESIGNS_DIR / f"{name}.json"


def _df_load_design(name: str) -> dict:
    """Load a saved design by name, raising 404 if it does not exist."""
    path = _df_design_path(name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Design '{name}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/models")
def get_models():
    """Return all available models with display names."""
    return {
        "models": [
            {"name": abbr, "display": f"{abbr} ({getattr(cls, 'class_name', abbr)})"}
            for abbr, cls in model_directory.items()
        ]
    }


@app.get("/df/factors/{kind}/{name}")
def get_df_factors(kind: str, name: str):
    """Return the factors of a solver, problem (including its model) or model."""
    directories = {
        "solver": solver_directory,
        "problem": problem_directory,
        "model": model_directory,
    }
    if kind not in directories:
        raise HTTPException(status_code=404, detail=f"Unknown kind '{kind}'.")
    cls = directories[kind].get(_df_abbr_name(kind, name))
    if cls is None:
        raise HTTPException(status_code=404, detail=f"{kind.capitalize()} '{name}' not found.")

    sources = [(cls.specifications, kind)]
    if kind == "problem":
        problem_cls = problem_directory[_df_abbr_name(kind, name)]
        sources.append((problem_cls.model_class.specifications, "model"))
    factors = []
    for specifications, source in sources:
        for factor_name, factor in specifications.items():
            factor_type = _df_factor_type(factor["datatype"])
            factors.append(
                {
                    "name": factor_name,
                    "type": factor_type,
                    "default": _df_json_safe(factor.get("default")),
                    "description": factor.get("description", ""),
                    "datafarmable": factor_type in ("int", "float", "bool")
                    and factor.get("isDatafarmable", True) is not False,
                    "source": source,
                }
            )
    return {"factors": factors}


@app.post("/df/preview")
def df_preview(spec: DesignSpec):
    """Build a design and return its points."""
    spec.name = _df_abbr_name(spec.kind, spec.name)
    try:
        rows = build_design(spec)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    columns = _df_columns(spec, rows)
    return {"columns": columns, "rows": _df_json_safe(rows), "n_points": len(rows)}


@app.post("/df/run_model")
def df_run_model(req: RunModelRequest):
    """Run replications of a model at every point of a design and write raw_results.csv."""
    spec = req.spec
    if spec.kind != "model":
        raise HTTPException(status_code=422, detail="Only kind 'model' can be run.")
    if req.n_reps <= 0:
        raise HTTPException(status_code=422, detail="n_reps must be greater than 0.")
    try:
        design = build_design(spec)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    model_cls = model_directory[spec.name]
    design_pts = [DesignPoint(model_cls(fixed_factors=point)) for point in design]

    # Same CRN logic as DataFarmingExperiment.run.
    n_rngs = design_pts[0].model.n_rngs
    main_rng_list = [MRG32k3a(s_ss_sss_index=[0, ss, 0]) for ss in range(n_rngs)]
    for design_pt in design_pts:
        design_pt.attach_rngs(rng_list=main_rng_list, copy=False)
        design_pt.simulate(req.n_reps)
        if req.crn_across_design_pts:
            for rng in main_rng_list:
                rng.reset_substream()
        else:
            for rng in main_rng_list:
                for _ in range(len(main_rng_list)):
                    rng.advance_substream()

    # Same columns/format as DataFarmingExperiment.print_to_csv.
    run_id = f"df_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    folder = RESULTS_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "raw_results.csv"
    factor_names = list(design_pts[0].model.specifications.keys())
    response_names = list(design_pts[0].responses.keys())
    columns = ["DesignPt#", *factor_names, "MacroRep#", *response_names]
    rows = []
    with csv_path.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", quotechar='"', quoting=csv.QUOTE_MINIMAL)
        writer.writerow(columns)
        for index, design_pt in enumerate(design_pts):
            for mrep in range(design_pt.n_reps):
                values = [
                    index,
                    *(design_pt.model_factors[name] for name in factor_names),
                    mrep,
                    *(design_pt.responses[name][mrep] for name in response_names),
                ]
                writer.writerow(values)
                rows.append(_df_json_safe(dict(zip(columns, values, strict=True))))
    return {"run_id": run_id, "csv_path": str(csv_path), "columns": columns, "rows": rows}


@app.get("/df/results/{run_id}/raw_results.csv")
def serve_df_csv(run_id: str):
    """Serve the raw_results.csv of a data-farming run."""
    path = (RESULTS_DIR / run_id / "raw_results.csv").resolve()
    if not path.is_relative_to(RESULTS_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail="Results not found.")
    return FileResponse(str(path), media_type="text/csv", filename="raw_results.csv")


@app.get("/df/designs")
def list_df_designs():
    """List saved designs, newest first."""
    designs = []
    for path in DESIGNS_DIR.glob("*.json") if DESIGNS_DIR.is_dir() else []:
        saved = json.loads(path.read_text(encoding="utf-8"))
        spec = saved["spec"]
        designs.append(
            {
                "name": saved["name"],
                "kind": spec["kind"],
                "target": spec["name"],
                "n_points": len(saved["rows"]),
                "created_at": saved["created_at"],
            }
        )
    designs.sort(key=lambda d: d["created_at"], reverse=True)
    return {"designs": designs}


@app.get("/df/designs/{name}/design.csv")
def download_df_design(name: str):
    """Download a saved design as a tab-separated CSV."""
    saved = _df_load_design(name)
    spec = DesignSpec(**saved["spec"])
    rows = saved["rows"]
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", quotechar='"', quoting=csv.QUOTE_MINIMAL)
    columns = _df_columns(spec, rows)
    writer.writerow(columns)
    for row in rows:
        writer.writerow([str(row.get(column, "")) for column in columns])
    return Response(
        out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}_design.csv"'},
    )


@app.get("/df/designs/{name}")
def get_df_design(name: str):
    """Return a saved design."""
    return _df_load_design(name)


@app.put("/df/designs/{name}")
def save_df_design(name: str, spec: DesignSpec, overwrite: bool = False):
    """Build a design and save it to disk under the given name."""
    path = _df_design_path(name)
    if path.exists() and not overwrite:
        raise HTTPException(status_code=409, detail=f"Design '{name}' already exists.")
    spec.name = _df_abbr_name(spec.kind, spec.name)
    try:
        rows = build_design(spec)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    saved = {
        "name": name,
        "spec": spec.model_dump(mode="json"),
        "rows": _df_json_safe(rows),
        "created_at": datetime.now().isoformat(),
    }
    DESIGNS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved), encoding="utf-8")
    return saved


@app.delete("/df/designs/{name}")
def delete_df_design(name: str):
    """Delete a saved design."""
    _df_load_design(name)
    _df_design_path(name).unlink()
    return {"deleted": name}
