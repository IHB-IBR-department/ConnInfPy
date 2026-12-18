"""Advanced inference API: the permutation pipelines behind :func:`conninfpy.analyze`.

Use these when you need control that ``analyze()`` does not expose — a
custom design matrix and contrast, an F-contrast, or the raw null
distribution. They expect data already on the analysis scale (e.g. Fisher
z) and return :class:`~conninfpy.results.InferenceResult`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from conninfpy.stats._design import build_design_matrix
    from conninfpy.stats._types import GLMStatType, StatMethod, TestType
    from conninfpy.stats._workers import InferenceCancelled, ProgressSession
    from conninfpy.stats.glm import (
        compute_glm_stat,
        compute_p_val_glm,
        compute_p_val_glm_multi,
        compute_p_val_paired_glm,
    )
    from conninfpy.stats.pairwise import (
        compute_null_dist,
        compute_p_val,
        compute_t_stat,
        compute_t_stat_diff,
    )

__all__ = [
    # permutation pipelines
    "compute_p_val",
    "compute_p_val_glm",
    "compute_p_val_glm_multi",
    "compute_p_val_paired_glm",
    "compute_null_dist",
    # edge-wise statistics and designs
    "compute_t_stat",
    "compute_t_stat_diff",
    "compute_glm_stat",
    "build_design_matrix",
    # enums
    "StatMethod",
    "TestType",
    "GLMStatType",
    # progress / cooperative cancellation
    "InferenceCancelled",
    "ProgressSession",
]

_LAZY_SUBMODULES = frozenset({
    "_design",
    "_engine",
    "_mc",
    "_types",
    "_workers",
    "acceleration",
    "glm",
    "pairwise",
})

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "build_design_matrix": ("conninfpy.stats._design", "build_design_matrix"),
    "GLMStatType": ("conninfpy.stats._types", "GLMStatType"),
    "StatMethod": ("conninfpy.stats._types", "StatMethod"),
    "TestType": ("conninfpy.stats._types", "TestType"),
    "InferenceCancelled": ("conninfpy.stats._workers", "InferenceCancelled"),
    "ProgressSession": ("conninfpy.stats._workers", "ProgressSession"),
    "compute_glm_stat": ("conninfpy.stats.glm", "compute_glm_stat"),
    "compute_p_val_glm": ("conninfpy.stats.glm", "compute_p_val_glm"),
    "compute_p_val_glm_multi": ("conninfpy.stats.glm", "compute_p_val_glm_multi"),
    "compute_p_val_paired_glm": ("conninfpy.stats.glm", "compute_p_val_paired_glm"),
    "compute_null_dist": ("conninfpy.stats.pairwise", "compute_null_dist"),
    "compute_p_val": ("conninfpy.stats.pairwise", "compute_p_val"),
    "compute_t_stat": ("conninfpy.stats.pairwise", "compute_t_stat"),
    "compute_t_stat_diff": ("conninfpy.stats.pairwise", "compute_t_stat_diff"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"conninfpy.stats.{name}")
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
