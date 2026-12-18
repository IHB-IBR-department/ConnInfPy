"""ConnInfPy — Connectivity Inference in Python.

Permutation-based statistical inference on brain connectivity networks (fMRI).
One permutation engine shared across nine inference methods, edge-wise
GLM (Freedman--Lane), parametric empirical-Bayes ComBat, and tail-approximation
acceleration.

Quick-start
-----------
>>> import numpy as np
>>> import conninfpy
>>> rng = np.random.default_rng(0)
>>> r = np.tanh(rng.normal(0, 0.3, (16, 8, 8)))      # 16 correlation matrices
>>> r = (r + r.transpose(0, 2, 1)) / 2
>>> out = conninfpy.analyze(group1=r[:8], group2=r[8:], input="r",
...                         test_type="two-sample", method="tstat",
...                         n_permutations=50, rng=0, use_mp=False)
>>> out["positive"].shape
(8, 8)

:func:`analyze` is the main entry point; it returns an
:class:`AnalyzeResult` whose ``positive`` / ``negative`` maps hold
FWER-corrected p-values. Everything else is grouped by module:

- :mod:`conninfpy.stats` — advanced permutation pipelines (custom designs,
  F-contrasts, null distributions)
- :mod:`conninfpy.enhance` — network enhancement (TFNBS, NBS, cNBS, ...)
- :mod:`conninfpy.harmonize` — ComBat and design diagnostics
- :mod:`conninfpy.stats.acceleration` — GPD / gamma tail approximation
- :mod:`conninfpy.loaders` — manifest-based data loading (also :func:`load`)
- :mod:`conninfpy.sim` — synthetic data and topology scenarios
- :mod:`conninfpy.plot` — figures

Names imported directly from ``conninfpy`` in earlier versions remain
importable; ``__all__`` lists the recommended surface.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:
    from conninfpy import (
        defaults,
        enhance,
        harmonize,
        interpret,
        loaders,
        sim,
        stats,
    )
    from conninfpy._compat import TailResult
    from conninfpy._shared.arrays import (
        binarize,
        create_prior_weights,
        fisher_r_to_z,
        fisher_z_to_r,
        get_components,
    )
    from conninfpy.analysis import AnalyzeResult, analyze
    from conninfpy.atlas.brainnetome import BrainnetomeReference
    from conninfpy.atlas.metadata import AtlasInfo
    from conninfpy.atlas.resources import (
        fetch_bna_behavioral_decoding,
        get_bna_246_nifti_path,
    )
    from conninfpy.connectivity import compute_connectivity
    from conninfpy.defaults import (
        DEFAULT_EXTENT_EXPONENT,
        DEFAULT_HEIGHT_EXPONENT,
        DEFAULT_MIN_CLUSTER_SIZE,
        DEFAULT_N_PERMUTATIONS,
        DEFAULT_N_THRESHOLDS_PERMUTATION,
        DEFAULT_N_THRESHOLDS_SCORING,
        DEFAULT_NBS_STAT,
        DEFAULT_NBS_THRESHOLD,
        DEFAULT_START_THRESHOLD,
    )
    from conninfpy.enhance import (
        apply_cnbs,
        apply_fbc_tfnbs,
        apply_nbs,
        apply_ni_tfnbs,
        apply_tfnbs,
    )
    from conninfpy.enhance.nbs import nbs_bct
    from conninfpy.enhance.tfnbs import (
        get_fbc_tfnbs_score,
        get_network_informed_tfnbs_score,
        get_tfnbs_score,
    )
    from conninfpy.harmonize import (
        ComBatModel,
        CombatResult,
        block_mass,
        combat_apply,
        combat_fit,
        combat_harmonize,
        compute_vif,
        design_diagnostics,
        flatten_upper,
        unflatten_upper,
    )
    from conninfpy.interpret.annotate import (
        RoiAnnotation,
        annotate_bna_regions,
        annotate_edges,
        annotate_rois,
        summarize_annotation,
    )
    from conninfpy.loaders import load
    from conninfpy.post_analysis import ResultBundle, brainnetome_crosswalk
    from conninfpy.results import InferenceResult, OmnibusInferenceResult
    from conninfpy.sim.datasets import (
        ModularDatasetGenerator,
        generate_fc_matrices,
        generate_multisite_glm_dataset,
    )
    from conninfpy.sim.topologies import (
        TopologyDataset,
        TopologyDatasetGenerator,
        TopologyScenario,
        get_scenario,
        get_scenarios,
        list_scenarios,
    )
    from conninfpy.stats import acceleration as acceleration
    from conninfpy.stats._design import build_design_matrix
    from conninfpy.stats._types import GLMStatType, StatMethod, TestType
    from conninfpy.stats._workers import InferenceCancelled, ProgressSession
    from conninfpy.stats.acceleration import (
        compute_p_values_accelerated,
        fit_gamma_tail,
        fit_gpd_tail,
    )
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

# The recommended public surface. Everything resolved below stays
# importable from ``conninfpy`` for backward compatibility, but new code
# should reach advanced functions through their module (``conninfpy.stats``,
# ``conninfpy.enhance``, ...).
__all__ = [
    "compute_connectivity",
    "__version__",
    # main entry point and results
    "analyze",
    "AnalyzeResult",
    "InferenceResult",
    "OmnibusInferenceResult",
    "ResultBundle",
    "brainnetome_crosswalk",
    # data in
    "load",
    "AtlasInfo",
    "fetch_bna_behavioral_decoding",
    "fisher_r_to_z",
    "fisher_z_to_r",
    # modules
    "stats",
    "interpret",
    "enhance",
    "harmonize",
    "acceleration",
    "loaders",
    "sim",
    "defaults",
]

_LAZY_SUBMODULES: dict[str, str] = {
    "defaults": "conninfpy.defaults",
    "enhance": "conninfpy.enhance",
    "harmonize": "conninfpy.harmonize",
    "interpret": "conninfpy.interpret",
    "loaders": "conninfpy.loaders",
    "sim": "conninfpy.sim",
    "stats": "conninfpy.stats",
    "acceleration": "conninfpy.stats.acceleration",
}

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "TailResult": ("conninfpy._compat", "TailResult"),
    "binarize": ("conninfpy._shared.arrays", "binarize"),
    "create_prior_weights": ("conninfpy._shared.arrays", "create_prior_weights"),
    "fisher_r_to_z": ("conninfpy._shared.arrays", "fisher_r_to_z"),
    "fisher_z_to_r": ("conninfpy._shared.arrays", "fisher_z_to_r"),
    "get_components": ("conninfpy._shared.arrays", "get_components"),
    "compute_connectivity": ("conninfpy.connectivity", "compute_connectivity"),
    "AnalyzeResult": ("conninfpy.analysis", "AnalyzeResult"),
    "analyze": ("conninfpy.analysis", "analyze"),
    "BrainnetomeReference": ("conninfpy.atlas.brainnetome", "BrainnetomeReference"),
    "AtlasInfo": ("conninfpy.atlas.metadata", "AtlasInfo"),
    "fetch_bna_behavioral_decoding": ("conninfpy.atlas.resources", "fetch_bna_behavioral_decoding"),
    "get_bna_246_nifti_path": ("conninfpy.atlas.resources", "get_bna_246_nifti_path"),
    "DEFAULT_EXTENT_EXPONENT": ("conninfpy.defaults", "DEFAULT_EXTENT_EXPONENT"),
    "DEFAULT_HEIGHT_EXPONENT": ("conninfpy.defaults", "DEFAULT_HEIGHT_EXPONENT"),
    "DEFAULT_MIN_CLUSTER_SIZE": ("conninfpy.defaults", "DEFAULT_MIN_CLUSTER_SIZE"),
    "DEFAULT_N_PERMUTATIONS": ("conninfpy.defaults", "DEFAULT_N_PERMUTATIONS"),
    "DEFAULT_N_THRESHOLDS_PERMUTATION": ("conninfpy.defaults", "DEFAULT_N_THRESHOLDS_PERMUTATION"),
    "DEFAULT_N_THRESHOLDS_SCORING": ("conninfpy.defaults", "DEFAULT_N_THRESHOLDS_SCORING"),
    "DEFAULT_NBS_STAT": ("conninfpy.defaults", "DEFAULT_NBS_STAT"),
    "DEFAULT_NBS_THRESHOLD": ("conninfpy.defaults", "DEFAULT_NBS_THRESHOLD"),
    "DEFAULT_START_THRESHOLD": ("conninfpy.defaults", "DEFAULT_START_THRESHOLD"),
    "apply_cnbs": ("conninfpy.enhance", "apply_cnbs"),
    "apply_fbc_tfnbs": ("conninfpy.enhance", "apply_fbc_tfnbs"),
    "apply_nbs": ("conninfpy.enhance", "apply_nbs"),
    "apply_ni_tfnbs": ("conninfpy.enhance", "apply_ni_tfnbs"),
    "apply_tfnbs": ("conninfpy.enhance", "apply_tfnbs"),
    "nbs_bct": ("conninfpy.enhance.nbs", "nbs_bct"),
    "get_fbc_tfnbs_score": ("conninfpy.enhance.tfnbs", "get_fbc_tfnbs_score"),
    "get_network_informed_tfnbs_score": ("conninfpy.enhance.tfnbs", "get_network_informed_tfnbs_score"),
    "get_tfnbs_score": ("conninfpy.enhance.tfnbs", "get_tfnbs_score"),
    "ComBatModel": ("conninfpy.harmonize", "ComBatModel"),
    "CombatResult": ("conninfpy.harmonize", "CombatResult"),
    "block_mass": ("conninfpy.harmonize", "block_mass"),
    "combat_apply": ("conninfpy.harmonize", "combat_apply"),
    "combat_fit": ("conninfpy.harmonize", "combat_fit"),
    "combat_harmonize": ("conninfpy.harmonize", "combat_harmonize"),
    "compute_vif": ("conninfpy.harmonize", "compute_vif"),
    "design_diagnostics": ("conninfpy.harmonize", "design_diagnostics"),
    "flatten_upper": ("conninfpy.harmonize", "flatten_upper"),
    "unflatten_upper": ("conninfpy.harmonize", "unflatten_upper"),
    "RoiAnnotation": ("conninfpy.interpret.annotate", "RoiAnnotation"),
    "annotate_bna_regions": ("conninfpy.interpret.annotate", "annotate_bna_regions"),
    "annotate_edges": ("conninfpy.interpret.annotate", "annotate_edges"),
    "annotate_rois": ("conninfpy.interpret.annotate", "annotate_rois"),
    "summarize_annotation": ("conninfpy.interpret.annotate", "summarize_annotation"),
    "load": ("conninfpy.loaders", "load"),
    "InferenceResult": ("conninfpy.results", "InferenceResult"),
    "OmnibusInferenceResult": ("conninfpy.results", "OmnibusInferenceResult"),
    "ResultBundle": ("conninfpy.post_analysis", "ResultBundle"),
    "brainnetome_crosswalk": ("conninfpy.post_analysis", "brainnetome_crosswalk"),
    "ModularDatasetGenerator": ("conninfpy.sim.datasets", "ModularDatasetGenerator"),
    "generate_fc_matrices": ("conninfpy.sim.datasets", "generate_fc_matrices"),
    "generate_multisite_glm_dataset": ("conninfpy.sim.datasets", "generate_multisite_glm_dataset"),
    "TopologyDataset": ("conninfpy.sim.topologies", "TopologyDataset"),
    "TopologyDatasetGenerator": ("conninfpy.sim.topologies", "TopologyDatasetGenerator"),
    "TopologyScenario": ("conninfpy.sim.topologies", "TopologyScenario"),
    "get_scenario": ("conninfpy.sim.topologies", "get_scenario"),
    "get_scenarios": ("conninfpy.sim.topologies", "get_scenarios"),
    "list_scenarios": ("conninfpy.sim.topologies", "list_scenarios"),
    "build_design_matrix": ("conninfpy.stats._design", "build_design_matrix"),
    "GLMStatType": ("conninfpy.stats._types", "GLMStatType"),
    "StatMethod": ("conninfpy.stats._types", "StatMethod"),
    "TestType": ("conninfpy.stats._types", "TestType"),
    "compute_p_values_accelerated": ("conninfpy.stats.acceleration", "compute_p_values_accelerated"),
    "fit_gamma_tail": ("conninfpy.stats.acceleration", "fit_gamma_tail"),
    "fit_gpd_tail": ("conninfpy.stats.acceleration", "fit_gpd_tail"),
    "compute_glm_stat": ("conninfpy.stats.glm", "compute_glm_stat"),
    "compute_p_val_glm": ("conninfpy.stats.glm", "compute_p_val_glm"),
    "compute_p_val_glm_multi": ("conninfpy.stats.glm", "compute_p_val_glm_multi"),
    "compute_p_val_paired_glm": ("conninfpy.stats.glm", "compute_p_val_paired_glm"),
    "compute_null_dist": ("conninfpy.stats.pairwise", "compute_null_dist"),
    "compute_p_val": ("conninfpy.stats.pairwise", "compute_p_val"),
    "compute_t_stat": ("conninfpy.stats.pairwise", "compute_t_stat"),
    "compute_t_stat_diff": ("conninfpy.stats.pairwise", "compute_t_stat_diff"),
    "InferenceCancelled": ("conninfpy.stats._workers", "InferenceCancelled"),
    "ProgressSession": ("conninfpy.stats._workers", "ProgressSession"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(_LAZY_SUBMODULES[name])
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
    return sorted(
        set(globals()) | set(__all__) | set(_LAZY_SUBMODULES) | set(_LAZY_ATTRS)
    )
