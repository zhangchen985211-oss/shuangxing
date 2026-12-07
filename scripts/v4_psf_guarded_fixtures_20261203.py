"""Fresh artificial samples for the guarded PSF fallback comparison.

Public API: ``plan(split)``, ``render(case)``, and JSON-compatible
``configuration()``. Only validation (488 cases) and smoke (8) are supported.
The frozen joint-PSF generator is loaded as a private module instance, with
new namespaces applied *before* planning so both geometry and noise change.
All physical distributions, strata, trials, and rendering code are reused.
No project images, labels, data, or fitting code are accessed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


EXPERIMENT_ID = "psf_guarded_20261203"
SPLIT_SEED_NAMESPACES = {"validation": 2026120332, "smoke": 2026120333}


def _load_frozen_generator() -> ModuleType:
    source = Path(__file__).resolve().with_name("v4_joint_psf_fixtures_20261203.py")
    spec = importlib.util.spec_from_file_location(f"{__name__}._frozen_joint_psf", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the frozen fixture generator: {source}")
    module = importlib.util.module_from_spec(spec)
    # Do not import, mutate, or replace the shared frozen module in sys.modules.
    spec.loader.exec_module(module)
    module.SPLIT_SEED_NAMESPACES = dict(SPLIT_SEED_NAMESPACES)
    return module


_FROZEN = _load_frozen_generator()


def plan(split: str) -> list[dict[str, Any]]:
    """Return a fresh plan using the original grid and new random streams."""
    if split not in SPLIT_SEED_NAMESPACES:
        raise ValueError(f"Unknown split {split!r}; choose validation or smoke")
    cases = _FROZEN.plan(split)
    for case in cases:
        for key in ("family_id", "case_id"):
            case[key] = f"{EXPERIMENT_ID}/{case[key]}"
    return cases


def render(case: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Use the frozen renderer unchanged; truth retains the experiment IDs."""
    return _FROZEN.render(case)


def configuration() -> dict[str, Any]:
    """Return a fresh JSON-compatible declaration of sampling and code reuse."""
    return {
        "experiment_id": EXPERIMENT_ID,
        "supported_splits": list(SPLIT_SEED_NAMESPACES),
        "split_seed_namespaces": dict(SPLIT_SEED_NAMESPACES),
        "case_counts": {"validation": 488, "smoke": 8},
        "seed_stride": _FROZEN._SEED_STRIDE,
        "random_streams": {
            "algorithm": "PCG64(SeedSequence([seed, stream]))",
            "seed_formula": "seed_namespace * seed_stride + case_ordinal",
            "geometry_stream": 0,
            "noise_stream": 1,
        },
        "reuse": {
            "source": "scripts/v4_joint_psf_fixtures_20261203.py",
            "loading": "importlib private module instance, not registered in sys.modules",
            "namespace_scope": "private instance only, replaced before plan(split)",
            "plan": "private_instance.plan(split), then prefix case_id and family_id",
            "render": "private_instance.render(case), unchanged",
            "identifier_prefix": f"{EXPERIMENT_ID}/",
            "unchanged": ["grid", "trials", "physical distributions", "noise parameters"],
        },
        "image_shape": list(_FROZEN.IMAGE_SHAPE),
        "noise": dict(_FROZEN.NOISE),
        "quadrature_order": _FROZEN.QUADRATURE_ORDER,
    }
