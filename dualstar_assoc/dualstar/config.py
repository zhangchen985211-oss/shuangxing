"""Strict configuration loading for public commands."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import yaml

from dualstar.utils import canonical_hash


@dataclass(frozen=True)
class InputConfig:
    public_root: Path
    solver_subdir: str
    tasks_csv: Path
    allowed_scene_keys: tuple[str, ...]


@dataclass(frozen=True)
class GeometryConfig:
    n_supported: tuple[int, ...]
    k_supported: tuple[int, ...]
    time_tolerance_s: float
    normalization_tolerance: float


@dataclass(frozen=True)
class ObjectiveConfig:
    version: str
    noise: str
    loss: str
    v_floor: float


@dataclass(frozen=True)
class SearchConfig:
    chart_count: int
    bound: str
    precision_mode: str
    min_halfwidth: float
    max_nodes: int
    max_new_mapping_refines: int
    initial_mapping_limit: int
    refine_depth_stride: int
    seed_time_fraction: float
    assignment_integer_scale_bits: int
    diagnostic_tau_q: float
    diagnostic_tau_gap: float


@dataclass(frozen=True)
class RuntimeConfig:
    protocol_version: str
    dataset_version: str
    method: str
    seed: int
    input: InputConfig
    geometry: GeometryConfig
    objective: ObjectiveConfig
    search: SearchConfig
    raw: dict[str, Any]
    config_hash: str


def _require(mapping: dict, key: str, expected: type | tuple[type, ...]):
    if key not in mapping or not isinstance(mapping[key], expected) or (
        isinstance(mapping[key], bool) and expected != bool
    ):
        raise ValueError(f"Missing or invalid config key: {key}")
    return mapping[key]


def _check_keys(mapping, required: set[str], name: str) -> None:
    if not isinstance(mapping, dict) or set(mapping) != required:
        actual = set(mapping) if isinstance(mapping, dict) else set()
        raise ValueError(f"{name} keys differ: unknown={sorted(actual-required)}, missing={sorted(required-actual)}")


def load_config(path: Path, *, project_root: Path | None = None) -> RuntimeConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a YAML object")
    allowed = {"protocol_version", "dataset_version", "method", "seed", "input", "geometry", "objective", "seeds", "refine", "baseline", "search", "budget", "confirmation", "reproducibility"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    _check_keys(raw, allowed, "root")
    groups = {
        "input": {"public_root", "solver_subdir", "tasks_csv", "allowed_scene_keys"},
        "geometry": {"n_supported", "k_supported", "time_tolerance_s", "normalization_tolerance"},
        "objective": {"version", "noise", "loss", "v_floor"},
        "seeds": {"five_point_subsets", "linear_seed", "enumerate_all_returned_roots", "seed_family"},
        "refine": {"max_nfev", "ftol", "xtol", "gtol"},
        "baseline": {"beam_width", "delta_vote"} if raw.get("method") == "epoch-vote-v1" else {"beam_width"},
        "search": {"chart_count", "bound", "precision_mode", "split_rule", "min_halfwidth", "max_nodes", "max_new_mapping_refines", "initial_mapping_limit", "refine_depth_stride", "seed_time_fraction", "assignment_integer_scale_bits", "diagnostic_tau_q", "diagnostic_tau_gap"},
        "budget": {"wall_time_s", "verify_reserve_s", "max_rss_mib", "coefficient_cache_mib", "workers"},
        "confirmation": {"policy", "tau_q", "tau_gap", "min_motion_proxy", "cheirality_margin", "rank_threshold"},
        "reproducibility": {"blas_threads", "input_sha256_required", "source_version_required"},
    }
    for group, required in groups.items():
        _check_keys(raw.get(group), required, group)
    numeric_keys = {
        "geometry": ("time_tolerance_s", "normalization_tolerance"),
        "objective": ("v_floor",),
        "refine": ("ftol", "xtol", "gtol"),
        "search": ("min_halfwidth", "seed_time_fraction", "diagnostic_tau_q", "diagnostic_tau_gap"),
        "budget": ("wall_time_s", "verify_reserve_s"),
    }
    for group, keys in numeric_keys.items():
        for key in keys:
            value = raw[group][key]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{group}.{key} must be a finite positive number")
    root = Path(project_root or path.parent.parent).resolve()
    def resolve(value: str) -> Path:
        result = Path(value).expanduser()
        return (root / result).resolve() if not result.is_absolute() else result
    inp = _require(raw, "input", dict)
    geometry = _require(raw, "geometry", dict)
    objective = _require(raw, "objective", dict)
    search = _require(raw, "search", dict)
    input_config = InputConfig(
        public_root=resolve(_require(inp, "public_root", str)),
        solver_subdir=_require(inp, "solver_subdir", str),
        tasks_csv=resolve(_require(inp, "tasks_csv", str)),
        allowed_scene_keys=tuple(_require(inp, "allowed_scene_keys", list)),
    )
    geometry_config = GeometryConfig(
        n_supported=tuple(_require(geometry, "n_supported", list)),
        k_supported=tuple(_require(geometry, "k_supported", list)),
        time_tolerance_s=float(_require(geometry, "time_tolerance_s", (float, int))),
        normalization_tolerance=float(_require(geometry, "normalization_tolerance", (float, int))),
    )
    objective_config = ObjectiveConfig(
        version=_require(objective, "version", str),
        noise=_require(objective, "noise", str),
        loss=_require(objective, "loss", str),
        v_floor=float(_require(objective, "v_floor", (float, int))),
    )
    search_config = SearchConfig(
        chart_count=int(_require(search, "chart_count", int)),
        bound=_require(search, "bound", str),
        precision_mode=_require(search, "precision_mode", str),
        min_halfwidth=float(_require(search, "min_halfwidth", (float, int))),
        max_nodes=int(_require(search, "max_nodes", int)),
        max_new_mapping_refines=int(_require(search, "max_new_mapping_refines", int)),
        initial_mapping_limit=int(_require(search, "initial_mapping_limit", int)),
        refine_depth_stride=int(_require(search, "refine_depth_stride", int)),
        seed_time_fraction=float(_require(search, "seed_time_fraction", (float, int))),
        assignment_integer_scale_bits=int(_require(search, "assignment_integer_scale_bits", int)),
        diagnostic_tau_q=float(_require(search, "diagnostic_tau_q", (float, int))),
        diagnostic_tau_gap=float(_require(search, "diagnostic_tau_gap", (float, int))),
    )
    if geometry_config.time_tolerance_s <= 0 or geometry_config.normalization_tolerance <= 0:
        raise ValueError("Tolerances must be positive")
    if objective_config.v_floor <= 0 or search_config.min_halfwidth <= 0:
        raise ValueError("Numerical floors must be positive")
    from dualstar.io.v3_reader import SCENE_KEYS
    if set(input_config.allowed_scene_keys) != SCENE_KEYS:
        raise ValueError("Allowed observation keys must exactly match v3")
    if input_config.solver_subdir != "solver_input":
        raise ValueError("solver_subdir must be solver_input")
    if objective_config.version != "objective_v1" or objective_config.noise != "isotropic_public" or objective_config.loss != "quadratic":
        raise ValueError("Only objective_v1 isotropic_public quadratic is implemented")
    if raw["confirmation"]["policy"] != "candidate_only":
        raise ValueError("This implementation is not calibrated; only candidate_only is enabled")
    if any(raw["confirmation"][key] is not None for key in raw["confirmation"] if key != "policy"):
        raise ValueError("Uncalibrated candidate_only thresholds must be null")
    if raw["budget"]["wall_time_s"] <= raw["budget"]["verify_reserve_s"] or raw["budget"]["verify_reserve_s"] <= 0:
        raise ValueError("Reserve must be positive and smaller than total wall budget")
    for group, key in [("seeds", "five_point_subsets"), ("refine", "max_nfev"), ("baseline", "beam_width"), ("budget", "max_rss_mib"), ("budget", "workers")]:
        value = raw[group][key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{group}.{key} must be a positive integer")
    if search_config.chart_count != 24 or search_config.max_nodes < 1 or not 0 < search_config.seed_time_fraction < 1:
        raise ValueError("Invalid search coverage or budget settings")
    if not geometry_config.n_supported or any(type(n) is not int or n not in (5, 6, 7, 8) for n in geometry_config.n_supported):
        raise ValueError("n_supported must be a nonempty subset of [5,6,7,8]")
    allowed_k = (1, 2, 3) if raw["method"] == "epoch-vote-v1" else (2, 3)
    if not geometry_config.k_supported or any(type(k) is not int or k not in allowed_k for k in geometry_config.k_supported):
        raise ValueError(f"k_supported must be a nonempty subset of {list(allowed_k)} for {raw['method']}")
    if raw["method"] == "epoch-vote-v1" and 1 not in geometry_config.k_supported:
        raise ValueError("epoch-vote-v1 configuration must explicitly allow K=1")
    methods = {"g0-exhaustive": None, "g0-beam": 128, "g0-beam512-dev-v1": 512,
               "epoch-vote-v1": 128}
    if raw["method"] not in methods:
        raise ValueError(f"Unknown or unsupported method ID: {raw['method']!r}")
    required_beam = methods[raw["method"]]
    if required_beam is not None and raw["baseline"]["beam_width"] != required_beam:
        raise ValueError(f"{raw['method']} requires baseline.beam_width={required_beam}")
    if raw["method"] == "epoch-vote-v1":
        vote_delta = raw["baseline"]["delta_vote"]
        if isinstance(vote_delta, bool) or not isinstance(vote_delta, (int, float)) or not math.isfinite(vote_delta) or vote_delta < 0:
            raise ValueError("baseline.delta_vote must be finite and nonnegative")
    if raw["budget"]["workers"] != 1 or raw["reproducibility"]["blas_threads"] != 1:
        raise ValueError("The current protocol runner requires one worker and one BLAS thread")
    if raw["seeds"]["linear_seed"] is not True or raw["seeds"]["enumerate_all_returned_roots"] is not True:
        raise ValueError("The shared seed contract requires linear_seed and all returned roots")
    if raw["seeds"]["seed_family"] != "shared_mapping_fit_v1":
        raise ValueError("Unsupported seed_family")
    if raw["reproducibility"]["input_sha256_required"] is not True or raw["reproducibility"]["source_version_required"] is not True:
        raise ValueError("Input and source SHA256 records are mandatory")
    if any(raw["refine"][key] >= 1 for key in ("ftol", "xtol", "gtol")):
        raise ValueError("Refinement tolerances must be smaller than one")
    resolved = dict(raw)
    resolved["input"] = dict(inp)
    resolved["input"]["public_root"] = str(input_config.public_root)
    resolved["input"]["tasks_csv"] = str(input_config.tasks_csv)
    return RuntimeConfig(
        protocol_version=_require(raw, "protocol_version", str),
        dataset_version=_require(raw, "dataset_version", str),
        method=_require(raw, "method", str),
        seed=int(_require(raw, "seed", int)),
        input=input_config, geometry=geometry_config, objective=objective_config,
        search=search_config, raw=resolved, config_hash=canonical_hash(resolved),
    )
