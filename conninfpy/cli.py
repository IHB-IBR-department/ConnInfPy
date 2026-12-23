"""Command line: ``conninfpy {run,qc,init,interpret,influence,selftest,app,info}``.

An analysis file names a data manifest, the design (which phenotype
columns hold the predictor, confounds, sites or groups) and the inference
settings. ``run`` loads the data, calls :func:`conninfpy.analyze`, and
writes three files to the output directory:

- ``edges.csv`` — significant edges (atlas-annotated when an atlas is known)
- ``pvals.npz`` — ``positive`` / ``negative`` p-value maps, ``stat_signed``,
  and the coefficient maps of the tested model: ``beta`` (p, N, N) with
  ``beta_columns``, ``effect`` (the contrast c' beta) and the predicted
  connectivity at the two compared profiles (``fc[<profile>]``)
- ``provenance.json`` — package version, the analysis file, data and design
  summary, resolved tail/correction/native-unit policy, the significance
  level ``alpha``, warnings (``flags``), and run time

Optional descriptive diagnostics are opt-in through ``diagnostics.motion_qc``
(or ``--motion-qc``); they are summarised before inference, written into
``provenance.json`` and never change the analysis. ``diagnostics.motion_qc.fd``
names the phenotype FD column (``Motion_FD``/``func_mean_fd`` are auto-detected);
no FD is ever invented and an unavailable FD is reported as such.

Both directions are reported, so ``inference.two_tailed`` defaults to True
(one two-sided family; a single alpha covers both directions). Set it
explicitly to False for the legacy separate one-sided families (each at the
nominal alpha; the combined-direction FWER is then not the nominal alpha).
A directional hypothesis fixed before the run is declared with
``inference.tested_tail: positive`` (or ``negative``): that direction is
tested against its own null and the other is reported as not tested.

``design.interest_reference`` declares the reference level of one binary
GLM/paired predictor, categorical or numeric 0/1 (the application exports
it so a group indicator keeps the level order the finished run used;
absent it, the first sorted level of a categorical column is the reference
and numeric columns pass through unchanged, as before). ``connectivity.fisher`` replays a
Fisher r-to-z transform applied upstream of a finished run with the exact
captured policy — ``clip_r`` (clip correlations before arctanh, e.g. the
application's ±0.9999), ``clip_z`` (clip z afterwards, the library default
±5) or ``unbounded`` — instead of silently reapplying a different one;
absent, nothing is transformed. With it the analysis runs on Fisher z
(``input: z``) and the applied transform is recorded in the run's
provenance.

Example analysis file: ``examples/abide/configs/abide_mini_age.yaml``.
"""
from __future__ import annotations

import argparse
import json
import numbers
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

from conninfpy._version import __version__

if TYPE_CHECKING:  # only needed for the type checker (keep CLI startup lightweight)
    import numpy as np
    import pandas as pd

    from conninfpy.results import InferenceResult

DESIGNS = ("glm", "two-sample", "paired", "one-sample")
_TOP_LEVEL_KEYS = {"data", "input", "design", "inference", "atlas", "atlas_lut", "alpha", "output", "connectivity",
                    "diagnostics", "interpret"}
_KIND_TO_INPUT = {"correlation": "r", "fisher_z": "z"}
_BUILTIN_ATLASES = ("schaefer_100_yeo7", "schaefer_200_yeo7", "schaefer_400_yeo7", "bna_246")


class ConfigError(ValueError):
    """A problem in the analysis file, reported without a traceback."""


# ---------------------------------------------------------------------------
# Analysis file
# ---------------------------------------------------------------------------

def load_config(path: "str | os.PathLike[str]") -> Dict[str, Any]:
    """Read and minimally validate an analysis file."""
    import yaml

    # Checked explicitly: opening a directory raises IsADirectoryError on Unix but PermissionError on Windows.
    if os.path.isdir(path):
        raise ConfigError(f"{path}: Is a directory, expected an analysis file.")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: expected a YAML mapping at the top level.")
    unknown = set(cfg) - _TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(
            f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(_TOP_LEVEL_KEYS)}."
        )
    for key in ("data", "design"):
        if key not in cfg:
            raise ConfigError(f"{path}: missing required key '{key}'.")
    design_type = cfg["design"].get("type")
    if design_type not in DESIGNS:
        raise ConfigError(f"design.type must be one of {DESIGNS}; got {design_type!r}.")
    return cfg


def _columns(pheno: pd.DataFrame, names: Sequence[str], what: str) -> pd.DataFrame:
    missing = [n for n in names if n not in pheno.columns]
    if missing:
        raise ConfigError(
            f"{what}: column(s) {missing} not in the phenotype table; "
            f"available: {list(pheno.columns)}."
        )
    return pheno[list(names)]


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _numeric(frame: pd.DataFrame) -> np.ndarray:
    """Numeric columns as-is; text columns one-hot encoded (first level dropped)."""
    import pandas as pd

    return pd.get_dummies(frame, drop_first=True, dtype=float).to_numpy(float)


def _reference_coded_indicator(column: pd.Series, reference: Any, name: str) -> np.ndarray:
    """Indicator of (value != reference) for one binary predictor.

    Categorical or numeric 0/1 columns alike: the declared reference level
    is coded 0 and the other level 1, matching the application's group
    coding instead of the first-sorted-category default.
    """
    import numpy as np
    import pandas as pd

    values = column.reset_index(drop=True)
    levels = list(pd.Categorical(values).categories) if not pd.api.types.is_numeric_dtype(values) \
        else sorted(pd.unique(values.dropna()).tolist())
    if len(levels) != 2:
        raise ConfigError(
            f"design.interest_reference needs a binary predictor; {name!r} has "
            f"{len(levels)} level(s): {levels}."
        )
    if reference not in levels:
        raise ConfigError(
            f"design.interest_reference {reference!r} is not a level of {name!r}; "
            f"observed: {levels}."
        )
    return (values != reference).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Data → analyze() arguments
# ---------------------------------------------------------------------------

def _apply_fisher_policy(Y: np.ndarray, fisher_cfg: Dict[str, Any]) -> Tuple[np.ndarray, dict]:
    """Apply the captured in-app Fisher policy to correlation matrices.

    Shared helper and parameters only; nothing is invented. The returned
    entry is the structured provenance of the actually applied call.
    """
    from conninfpy._prepare import make_fisher_entry
    from conninfpy._shared.arrays import fisher_r_to_z

    if not isinstance(fisher_cfg, dict):
        raise ConfigError("connectivity.fisher must be a mapping.")
    policy = fisher_cfg.get("policy")
    if policy == "clip_r":
        clip_r = fisher_cfg.get("clip_r")
        if not isinstance(clip_r, (int, float)) or isinstance(clip_r, bool) or not 0 < float(clip_r) < 1:
            # The actual bound is part of the policy: it is never defaulted,
            # because a different bound is a different analysis.
            raise ConfigError("connectivity.fisher.clip_r must be an explicit number "
                              "in (0, 1) (the bound actually used upstream).")
        z, report = fisher_r_to_z(Y, clip_r=float(clip_r), return_report=True)
    elif policy == "clip_z":
        max_z = fisher_cfg.get("max_z")
        if not isinstance(max_z, (int, float)) or isinstance(max_z, bool) or float(max_z) <= 0:
            raise ConfigError("connectivity.fisher.max_z must be an explicit positive "
                              "number (the bound actually used upstream).")
        z, report = fisher_r_to_z(Y, handle_bounds=True, max_z=float(max_z), return_report=True)
    elif policy == "unbounded":
        if "clip_r" in fisher_cfg or "max_z" in fisher_cfg:
            raise ConfigError("connectivity.fisher policy 'unbounded' takes no parameters.")
        z, report = fisher_r_to_z(Y, handle_bounds=False, return_report=True)
    else:
        raise ConfigError(
            "connectivity.fisher.policy must be 'clip_r', 'clip_z' or 'unbounded'; "
            f"got {policy!r}."
        )
    entry = make_fisher_entry(stage="cli_connectivity_fisher", scope="dataset_in_memory",
                              report=report)
    return z, entry


def _connectivity(dataset: Any, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Optional[str]]:
    """Construct connectivity when needed and retain observation diagnostics."""
    import numpy as np

    if dataset.data_kind == "timeseries":
        from conninfpy.connectivity import connectivity_from_dataset
        opts = dict(options or {})
        kind = opts.pop("kind", "correlation")
        if not hasattr(dataset, "pheno"):
            # Retain the lightweight internal conversion contract for callers
            # that supply only data and data_kind.
            from conninfpy.connectivity import compute_connectivity
            opts.pop("group_column", None)
            return compute_connectivity(dataset.data, kind=kind, **opts), "r"
        connectivity_from_dataset(dataset, kind=kind, **opts)
    elif options:
        raise ConfigError("connectivity options require raw timeseries data; configure the manifest for loaders that construct matrices.")
    return np.asarray(dataset.data, dtype=np.float64), _KIND_TO_INPUT.get(dataset.data_kind)


def build_analysis(dataset: Any, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Turn a loaded dataset and the ``design`` block into ``analyze()`` kwargs.

    Rows with a missing value in any column the design uses are dropped and
    counted in the returned summary.
    """
    import numpy as np
    import pandas as pd

    from conninfpy._shared.alignment import IdAlignmentError, paired_id_permutation

    design = cfg["design"]
    kind = design["type"]
    conn_cfg = dict(cfg.get("connectivity") or {})
    fisher_cfg = conn_cfg.pop("fisher", None)
    if dataset.data_kind == "timeseries":
        options = conn_cfg
        if design.get("group") and "group_column" not in options:
            options["group_column"] = design["group"]
        Y, scale = _connectivity(dataset, options)
        if dataset.provenance.get("manifest_missing_policy") == "drop_subjects":
            from conninfpy.loaders.manifest import drop_subjects_with_missing
            drop_subjects_with_missing(dataset)
            Y = np.asarray(dataset.data, dtype=np.float64)
    else:
        # Matrix data: remaining connectivity options (beyond the Fisher
        # replay block, handled below) are still matrix-data errors.
        Y, scale = _connectivity(dataset, conn_cfg if conn_cfg else None)
    fisher_entry = None
    if fisher_cfg is not None:
        if dataset.data_kind == "fisher_z":
            raise ConfigError(
                "connectivity.fisher cannot be applied: the manifest data are already "
                "Fisher z (applying it again would transform twice)."
            )
        if cfg.get("input") == "r":
            raise ConfigError(
                "connectivity.fisher produces Fisher z output; remove the explicit "
                "input: r or the fisher block."
            )
        if scale != "r":
            raise ConfigError(
                "connectivity.fisher requires correlation-scale matrices "
                f"(manifest data_kind 'correlation'); got scale {scale!r}."
            )
        Y, fisher_entry = _apply_fisher_policy(Y, fisher_cfg)
        scale = "z"
    # Three-state preprocessing facts (gsr / estimator / standardize /
    # shrinkage / tr_seconds, each with a source) recorded by the loaders and
    # the connectivity backend; kept unknown where no explicit source exists.
    preprocessing_record = dataset.provenance.get("preprocessing")
    pheno = dataset.pheno.reset_index(drop=True)
    if design.get("group") and "n_valid_tr" in pheno:
        from conninfpy.connectivity import warn_group_diagnostics
        warn_group_diagnostics(dataset, design["group"])
    if len(pheno) != Y.shape[0]:
        raise ConfigError(
            f"phenotype table has {len(pheno)} rows but the data has {Y.shape[0]} subjects."
        )
    input_kind = cfg.get("input") or scale
    if fisher_entry is not None and input_kind == "r":
        raise ConfigError("internal: fisher adapter produced z but input stayed 'r'.")
    confound_cols = _as_list(design.get("confounds"))
    site_col = design.get("sites")
    kwargs: Dict[str, Any] = {"input": input_kind}
    if fisher_entry is not None:
        kwargs["fisher_history"] = [fisher_entry]
    if preprocessing_record:
        kwargs["preprocessing"] = preprocessing_record
    encoding_frame = None
    encoding_columns: List[str] = []
    interest_reference = design.get("interest_reference")
    if "harmonize" in design:
        kwargs["harmonize"] = design.get("harmonize")

    if kind == "glm":
        interest_cols = _as_list(design.get("interest"))
        if not interest_cols:
            raise ConfigError("design.interest is required for type 'glm'.")
        used = interest_cols + confound_cols + _as_list(site_col)
        keep = _columns(pheno, used, "design").notna().all(axis=1).to_numpy()
        p = pheno[keep]
        encoding_frame = p
        encoding_columns = interest_cols + confound_cols
        interest = {}
        for c in interest_cols:
            values = _numeric(_columns(p, [c], "design.interest"))
            if values.shape[1] != 1:
                raise ConfigError(
                    f"design.interest {c!r} has more than two categories; code it "
                    "numerically, or use one indicator column per level."
                )
            interest[c] = values.ravel()
        kwargs["Y"] = Y[keep]
        interactions = design.get("interactions")
        kwargs["interest"] = interest if len(interest) > 1 or interactions is not None else interest[interest_cols[0]]
        if interactions is not None:
            kwargs["interactions"] = interactions
        if len(interest) == 1 and interactions is None:
            kwargs["contrast_id"] = interest_cols[0]
        if interest_reference is not None:
            if len(interest_cols) != 1 or interactions is not None:
                raise ConfigError(
                    "design.interest_reference needs exactly one interest column without interactions."
                )
            # The declared reference level of one binary predictor: coded as
            # indicator of (value != reference) — categorical or numeric 0/1
            # columns alike, matching the application's group coding.
            column = p[interest_cols[0]]
            kwargs["interest"] = _reference_coded_indicator(column, interest_reference, interest_cols[0])
        if confound_cols:
            kwargs["confounds"] = _numeric(p[confound_cols])
        if site_col:
            kwargs["sites"] = p[site_col].to_numpy()
        n_used = int(keep.sum())

    elif kind in ("two-sample", "one-sample"):
        if kind == "two-sample":
            group_col = design.get("group")
            levels = design.get("levels")
            if not group_col or not levels or len(levels) != 2:
                raise ConfigError("type 'two-sample' needs design.group and two design.levels.")
            if confound_cols:
                conf_yaml = ", ".join(confound_cols)
                raise ConfigError(
                    "type 'two-sample' does not support design.confounds; use type 'glm' instead.\n"
                    "design:\n"
                    "  type: glm\n"
                    f"  interest: {group_col}\n"
                    f"  interest_reference: {levels[0]}\n"
                    f"  confounds: [{conf_yaml}]"
                )
            used = [group_col] + _as_list(site_col)
            keep = _columns(pheno, used, "design").notna().all(axis=1).to_numpy()
            keep = keep & pheno[group_col].isin(levels).to_numpy()  # not in place: pandas 3 arrays can be read-only
            for level in levels:
                if not (pheno[group_col] == level).any():
                    raise ConfigError(f"design.levels: {level!r} not found in column {group_col!r}.")
            g1 = keep & (pheno[group_col] == levels[0]).to_numpy()
            g2 = keep & (pheno[group_col] == levels[1]).to_numpy()
            kwargs.update(group1=Y[g1], group2=Y[g2], test_type="two-sample")
            if site_col:
                kwargs["sites"] = np.concatenate([pheno.loc[g1, site_col], pheno.loc[g2, site_col]])
            n_used = int(g1.sum() + g2.sum())
        else:
            if confound_cols or site_col:
                unsupported = []
                if confound_cols:
                    unsupported.append("design.confounds")
                if site_col:
                    unsupported.append("design.sites")
                raise ConfigError(
                    f"type 'one-sample' does not support {' or '.join(unsupported)}; "
                    "one-sample tests the group mean against zero without covariates or site harmonization."
                )
            kwargs.update(group1=Y, test_type="one-sample")
            n_used = Y.shape[0]

    else:  # paired
        cond_col = design.get("condition") or getattr(dataset, "condition_column", None)
        levels = design.get("levels")
        subj_col = design.get("subject", "subject_id")
        if not cond_col or not levels or len(levels) != 2 or levels[0] == levels[1]:
            raise ConfigError("type 'paired' needs design.condition and two design.levels.")
        interest_cols = _as_list(design.get("interest"))
        subject_confounds = _as_list(design.get("subject_confounds"))
        if set(confound_cols) & set(subject_confounds):
            raise ConfigError("a confound cannot be both condition-specific and subject-level")
        used = [cond_col, subj_col] + confound_cols + interest_cols + subject_confounds + _as_list(site_col)
        _columns(pheno, used, "design")
        if pheno[used].isna().any().any():
            raise ConfigError("paired design columns cannot contain missing values")
        observed = set(pheno[cond_col].unique())
        if observed != set(levels):
            raise ConfigError(f"paired condition levels {levels!r} do not match observed levels {sorted(observed, key=str)!r}")
        rows = {lvl: pheno.index[pheno[cond_col] == lvl] for lvl in levels}
        ids_a = pheno.loc[rows[levels[0]], subj_col].to_numpy()
        ids_b = pheno.loc[rows[levels[1]], subj_col].to_numpy()
        missing_pair = f"each subject must have both conditions {levels}; missing pair detected"
        if len(ids_a) == 0 or len(ids_b) == 0:
            raise ConfigError(missing_pair)
        # One shared bijection helper with the Python API: condition A
        # (levels[0]) is the reference row order and condition B is permuted
        # into it. The CLI keeps its own messages on top of the codes.
        try:
            perm = paired_id_permutation(ids_a, ids_b, name_group1=subj_col, name_group2=subj_col)
        except IdAlignmentError as exc:
            if exc.code == "duplicate":
                lvl = levels[0] if exc.condition == "group1" else levels[1]
                raise ConfigError(
                    f"subject column {subj_col!r} repeats within condition {lvl!r}; "
                    "each subject needs exactly one row per condition."
                ) from exc
            if exc.code == "missing_pair":
                raise ConfigError(missing_pair) from exc
            raise ConfigError(str(exc)) from exc
        ia = rows[levels[0]].to_numpy()
        ib = rows[levels[1]].to_numpy()[perm]
        rows_b = rows[levels[1]].to_numpy()  # condition B in the caller's row order
        encoding_frame = pheno
        encoding_columns = interest_cols + confound_cols + subject_confounds
        # Condition-B data goes to analyze() in its *original* row order: the
        # single B -> A permutation is applied there, from the IDs, and is what
        # the provenance records.  ia/ib stay inside the CLI for the
        # subject-level constancy checks and the shared encoding fit only.
        kwargs.update(
            group1=Y[ia], group2=Y[rows_b], test_type="paired",
            ids_group1=ids_a, ids_group2=ids_b,
        )
        for col in interest_cols + subject_confounds + _as_list(site_col):
            if not np.array_equal(pheno.loc[ia, col].to_numpy(), pheno.loc[ib, col].to_numpy()):
                raise ConfigError(f"paired subject-level column {col!r} must be constant across conditions")
        if interest_cols:
            interest = {}
            for c in interest_cols:
                values = _numeric(pheno.loc[ia, [c]])
                if values.shape[1] != 1:
                    raise ConfigError(f"design.interest {c!r} must be numeric or binary categorical")
                interest[c] = values.ravel()
            interactions = design.get("interactions")
            kwargs["interest"] = interest if len(interest) > 1 or interactions is not None else interest[interest_cols[0]]
            if interest_reference is not None:
                if len(interest_cols) != 1:
                    raise ConfigError("design.interest_reference needs exactly one interest column.")
                kwargs["interest"] = _reference_coded_indicator(
                    pheno.loc[ia, interest_cols[0]], interest_reference, interest_cols[0]
                )
            if interactions is not None:
                kwargs["interactions"] = interactions
            elif len(interest) == 1:
                kwargs["contrast_id"] = interest_cols[0]
            if subject_confounds:
                kwargs["confounds"] = _numeric(pheno.loc[ia, subject_confounds])
        elif subject_confounds or design.get("interactions") is not None:
            raise ConfigError("subject_confounds and interactions require paired design.interest")
        if confound_cols:
            for col in confound_cols:
                if not pd.api.types.is_numeric_dtype(pheno[col]):
                    if set(pheno.loc[ia, col]) != set(pheno.loc[ib, col]):
                        raise ConfigError(f"condition-specific categorical confound {col!r} has incompatible levels")
            # Fit one encoding on both conditions so the same columns are
            # subtracted even if rows are shuffled.  The fit does not depend on
            # row order, so B keeps its original order for analyze().
            combined = _numeric(pd.concat([pheno.loc[ia, confound_cols], pheno.loc[rows_b, confound_cols]]))
            kwargs["confounds_group1"] = combined[:len(ia)]
            kwargs["confounds_group2"] = combined[len(ia):]
        if site_col:
            kwargs["sites"] = pheno.loc[ia, site_col].to_numpy()
        n_used = len(ia)

    categorical_coding = {}
    if encoding_frame is not None:
        for col in dict.fromkeys(encoding_columns):
            series = encoding_frame[col].dropna()
            if not pd.api.types.is_numeric_dtype(series):
                levels_found = pd.Categorical(series).categories.tolist()
                reference = levels_found[0] if levels_found else None
                if col == design.get("interest") and interest_reference is not None:
                    reference = interest_reference
                categorical_coding[col] = {"levels": levels_found, "reference": reference}
            elif col == design.get("interest") and interest_reference is not None:
                levels_found = sorted(
                    pd.unique(series).tolist(),
                    key=lambda v: str(v),
                )
                categorical_coding[col] = {
                    "levels": levels_found,
                    "reference": interest_reference,
                }
    summary = {
        "design": kind,
        "n_subjects_in_data": int(Y.shape[0]),
        "n_subjects_used": n_used,
        "n_regions": int(Y.shape[-1]),
        "input": input_kind,
        "categorical_coding": categorical_coding,
        "connectivity": dataset.provenance.get("connectivity"),
        "preprocessing": dataset.provenance.get("preprocessing"),
        "connectivity_diagnostics": dataset.pheno[[c for c in ("n_valid_tr", "delta_s") if c in dataset.pheno]].to_dict(orient="list"),
        "loader_warnings": dataset.warnings,
    }
    if kind == "paired":
        summary["n_scans_in_data"] = int(Y.shape[0])
        summary["n_pairs_used"] = int(n_used)
        summary["n_scans_used"] = int(2 * n_used)
        summary["n_dropped"] = int(Y.shape[0] - 2 * n_used)
        if interest_cols:
            interest_label = interest_cols[0] if len(interest_cols) == 1 else ", ".join(interest_cols)
            summary["contrast_direction"] = (
                f"positive: higher {interest_label} -> larger ({levels[1]} - {levels[0]})"
            )
        else:
            summary["contrast_direction"] = f"positive: {levels[1]} > {levels[0]}"
    if fisher_entry is not None:
        summary["fisher_applied"] = {
            "policy": fisher_entry["policy"],
            "parameters": fisher_entry["parameters"],
            "source": fisher_entry["source"],
        }
    return kwargs, summary


def _is_nifti_path(spec: str) -> bool:
    lower = spec.lower()
    return lower.endswith(".nii") or lower.endswith(".nii.gz")


def _resolve_config_path(spec: str, base: Path) -> Path:
    """Resolve a configured path against the analysis file's directory, then the working directory.

    The analysis file's directory stays the first choice so configs remain portable; the
    working-directory fallback serves CLI paths typed relative to where the user runs.
    """
    candidate = (base / spec).resolve()
    if candidate.exists() or Path(spec).is_absolute():
        return candidate
    from_cwd = (Path.cwd() / spec).resolve()
    return from_cwd if from_cwd.exists() else candidate


def _atlas(
    spec: Any,
    dataset: Any,
    base: Path,
    n_regions: int,
    lut_spec: Any = None,
) -> Any:
    from conninfpy.atlas.metadata import AtlasInfo
    from conninfpy.atlas.resources import resolve_builtin_atlas_name

    if spec is None:
        atlas = getattr(dataset, "atlas", None)
    else:
        spec_path = _resolve_config_path(str(spec), base)
        canonical = None if spec_path.exists() else resolve_builtin_atlas_name(str(spec))
        if canonical is not None:
            atlas = getattr(AtlasInfo, canonical)()
        else:
            unknown = ConfigError(
                f"atlas {spec!r} is neither a built-in atlas nor an existing file. Built-in names: "
                f"{', '.join(_BUILTIN_ATLASES)}. Relative paths are resolved from the analysis "
                f"file's directory ({base}) and then from the working directory."
            )
            if _is_nifti_path(str(spec_path)):
                lut_path = str(_resolve_config_path(str(lut_spec), base)) if lut_spec else None
                try:
                    atlas = AtlasInfo.from_nifti(str(spec_path), lut=lut_path)
                except FileNotFoundError as exc:
                    raise unknown from exc
            else:
                try:
                    atlas = AtlasInfo.from_csv(str(spec_path))
                except FileNotFoundError as exc:
                    raise unknown from exc
    if atlas is not None and len(atlas) != n_regions:
        raise ConfigError(f"atlas has {len(atlas)} regions but the data has {n_regions}.")
    return atlas


def _validate_inference_options(
    inference: Mapping[str, Any], design_kind: Optional[str], *, n_permutations_given: bool
) -> None:
    """Reject option values the engines would only refuse after the data are loaded.

    Applies to ``--dry-run`` and to real runs alike, so a dry run really validates the options.
    """
    method = inference.get("method")
    if method is not None:
        from conninfpy.stats._types import StatMethod

        try:
            method_enum = StatMethod(str(method))
        except ValueError:
            raise ConfigError(
                f"method {method!r} is not a ConnInfPy method; choose one of: "
                f"{[m.value for m in StatMethod]}."
            ) from None
        if design_kind == "glm":
            from conninfpy.stats.glm import _ENHANCE_MAP

            if method_enum not in _ENHANCE_MAP:
                raise ConfigError(
                    f"method {method!r} is not supported in the GLM pipeline "
                    "(design.type: glm); use one of "
                    f"{[m.value for m in _ENHANCE_MAP]}, or compute_p_val() for the "
                    "parametric baselines."
                )
    n_perm = inference.get("n_permutations")
    if n_perm is None:
        return
    if isinstance(n_perm, bool) or not isinstance(n_perm, numbers.Integral) or n_perm < 1:
        source = "--n-permutations" if n_permutations_given else "inference.n_permutations"
        raise ConfigError(f"{source} must be an integer >= 1; got {n_perm!r}.")


def _dataset_atlas_reference(atlas: Any) -> Optional[Dict[str, Any]]:
    """A reloadable reference to an atlas that came with the dataset (its manifest).

    ``interpret`` reads an analysis file's ``atlas:`` back from provenance; an atlas supplied by
    the dataset manifest was invisible to it. Only a reference that reloads to the same ROI
    labels in the same order is returned, so a filtered atlas never points at the full table.
    """
    from conninfpy.atlas.metadata import AtlasInfo

    labels = getattr(atlas, "labels", None)
    if atlas is None or labels is None:
        return None
    labels = list(labels)
    candidates: List[Dict[str, str]] = []
    get_filename = getattr(getattr(atlas, "image", None), "get_filename", None)
    image_name = get_filename() if callable(get_filename) else None
    if image_name:
        candidates.append({"kind": "nifti", "path": str(image_name)})
    source = getattr(atlas, "source", None)
    if source and Path(str(source)).is_file():
        candidates.append({"kind": "csv", "path": str(source)})
    candidates.extend({"kind": "builtin", "name": name} for name in _BUILTIN_ATLASES)
    for candidate in candidates:
        try:
            if candidate["kind"] == "builtin":
                reloaded: Any = getattr(AtlasInfo, candidate["name"])()
            elif candidate["kind"] == "nifti":
                reloaded = AtlasInfo.from_nifti(candidate["path"])
            else:
                reloaded = AtlasInfo.from_csv(candidate["path"])
        except Exception:
            continue
        if list(reloaded.labels) == labels:
            return candidate
    return None


def _resolve_cli_net_labels(
    inference: Dict[str, Any],
    atlas: Any,
    cfg: Mapping[str, Any],
    base: Path,
    n_regions: int,
) -> tuple[Optional[np.ndarray], Optional[Dict[str, int]]]:
    """Resolve ``inference.net_labels`` ('atlas', CSV column, or array) for block methods."""
    import numpy as np
    import pandas as pd

    from conninfpy.analysis import _encode_net_labels
    from conninfpy.atlas.resources import resolve_builtin_atlas_name

    method_name = str(inference.get("method", "tfnbs")).lower()
    if method_name not in ("cnbs", "ni_tfnbs", "fbc_tfnbs"):
        return None, None
    nl_spec = inference.get("net_labels")
    if nl_spec is None:
        if atlas is not None and getattr(atlas, "networks", None) is not None:
            encoded, mapping = _encode_net_labels(atlas.networks)
            return encoded, mapping
        return None, None
    if nl_spec == "atlas":
        if atlas is None or getattr(atlas, "networks", None) is None:
            raise ConfigError("inference.net_labels='atlas' requires an atlas with network labels.")
        encoded, mapping = _encode_net_labels(atlas.networks)
        inference["net_labels"] = encoded
        inference["net_labels_mapping"] = mapping
        return encoded, mapping
    if isinstance(nl_spec, str):
        atlas_spec = cfg.get("atlas")
        csv_path = None
        if atlas_spec:
            cand_spec = (base / str(atlas_spec)).resolve()
            is_builtin = (not cand_spec.exists()) and (resolve_builtin_atlas_name(str(atlas_spec)) is not None)
            if not is_builtin and not _is_nifti_path(str(atlas_spec)):
                csv_path = cand_spec
        elif atlas is not None and getattr(atlas, "source", None) and str(atlas.source).lower().endswith(".csv"):
            cand = Path(str(atlas.source))
            if cand.is_file():
                csv_path = cand
        if csv_path is None or not csv_path.is_file():
            raise ConfigError(
                f"inference.net_labels={nl_spec!r} requires a CSV atlas file with that column."
            )
        df_atlas = pd.read_csv(csv_path)
        if nl_spec not in df_atlas.columns:
            raise ConfigError(
                f"inference.net_labels column {nl_spec!r} not found in atlas CSV {csv_path}."
            )
        if len(df_atlas) != n_regions:
            raise ConfigError(
                f"atlas CSV {csv_path} has {len(df_atlas)} rows; expected {n_regions}."
            )
        encoded, mapping = _encode_net_labels(df_atlas[nl_spec].tolist())
        inference["net_labels"] = encoded
        inference["net_labels_mapping"] = mapping
        return encoded, mapping
    arr = np.asarray(nl_spec)
    if arr.shape != (n_regions,):
        raise ConfigError(
            f"inference.net_labels shape {arr.shape} does not match {n_regions} regions."
        )
    return arr, None


def _cnbs_bonferroni_warning(
    inference: Mapping[str, Any],
    net_labels: Optional[np.ndarray],
    alpha: float,
) -> Optional[str]:
    """Return a warning message if cNBS Bonferroni min_p exceeds alpha."""
    import numpy as np

    method_name = str(inference.get("method", "tfnbs")).lower()
    if method_name != "cnbs" or net_labels is None:
        return None
    corr = str(inference.get("cnbs_correction", "bonferroni")).lower()
    if corr != "bonferroni":
        return None
    m_nets = int(len(np.unique(np.asarray(net_labels))))
    k_blocks = m_nets * (m_nets + 1) / 2
    n_perm = int(inference.get("n_permutations", 1000))
    min_p = k_blocks / (n_perm + 1)
    if min_p > alpha:
        return (
            f"cNBS with Bonferroni correction: M={m_nets} networks -> K={int(k_blocks)} blocks, "
            f"minimum attainable p-value K/(n_permutations+1) = {min_p:.4g} > alpha ({alpha}); "
            "increase n_permutations or use cnbs_correction='bh'."
        )
    return None


# ---------------------------------------------------------------------------
# run / info
# ---------------------------------------------------------------------------

def _jsonable(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 1000 else f"<array shape={obj.shape}>"
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


def _monte_carlo_summary(result: Any, alpha: float) -> Dict[str, Any]:
    """Scalar Monte-Carlo precision / RNG provenance for the report JSON.

    Describes the run that produced the result; nothing is re-run, and an
    unknown space or unavailable count stays explicitly unknown.
    """
    from conninfpy.stats._mc import build_report, report_summary

    return report_summary(build_report(result, alpha=alpha))


def _motion_qc_row_groups(dataset: Any, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Dataset-order row indices of the observations ``build_analysis`` analyses.

    Reuses the same design columns and level rules, purely to align an opt-in
    FD vector with the rows actually analysed; it never changes any analysis
    input. A caller-side length guard below fails closed if the two ever drift.
    """
    design = cfg["design"]
    kind = design["type"]
    pheno = dataset.pheno.reset_index(drop=True)
    import numpy as np

    if kind == "glm":
        used = (_as_list(design.get("interest")) + _as_list(design.get("confounds"))
                + _as_list(design.get("sites")))
        keep = _columns(pheno, used, "design").notna().all(axis=1).to_numpy()
        return {"observations": np.flatnonzero(keep)}
    if kind == "two-sample":
        group_col = design.get("group")
        levels = design.get("levels")
        used = [group_col] + _as_list(design.get("sites"))
        keep = _columns(pheno, used, "design").notna().all(axis=1).to_numpy()
        keep = keep & pheno[group_col].isin(levels).to_numpy()
        return {
            "group1": np.flatnonzero(keep & (pheno[group_col] == levels[0]).to_numpy()),
            "group2": np.flatnonzero(keep & (pheno[group_col] == levels[1]).to_numpy()),
        }
    if kind == "one-sample":
        return {"observations": np.arange(len(pheno), dtype=int)}
    if kind == "paired":
        cond_col = design.get("condition") or getattr(dataset, "condition_column", None)
        levels = design.get("levels")
        if not cond_col or not levels or len(levels) != 2:
            raise ConfigError("paired motion_qc needs design.condition and two design.levels.")
        return {
            "group1": pheno.index[pheno[cond_col] == levels[0]].to_numpy(),
            "group2": pheno.index[pheno[cond_col] == levels[1]].to_numpy(),
        }
    raise ConfigError(f"motion_qc does not support design type {kind!r}.")


def _motion_qc_spec(
    dataset: Any,
    cfg: Dict[str, Any],
    *,
    kwargs: Optional[Dict[str, Any]] = None,
    enabled: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build ``analyze(motion_qc=...)`` from ``diagnostics.motion_qc``.

    Opt-in and descriptive: an absent block (and no ``--motion-qc``) returns
    ``None`` and changes nothing. FD is taken from the named phenotype column
    (or the strict ``Motion_FD``/``func_mean_fd`` auto-detection) and sliced
    to exactly the rows the analysis uses; nothing is fabricated, and a
    missing FD column stays an explicit descriptive status rather than an
    error. Paired designs get one FD vector per condition, in each
    condition's original row order.
    """
    block = (cfg.get("diagnostics") or {}).get("motion_qc") if "diagnostics" in cfg else None
    if block is None:
        if not enabled:
            return None
        block = {}
    if not isinstance(block, Mapping):
        raise ConfigError("diagnostics.motion_qc must be a mapping.")
    allowed = {"fd", "fd_units", "pool", "space", "condition_a", "condition_b", "unit_of_observation"}
    unknown = set(block) - allowed
    if unknown:
        raise ConfigError(
            f"unknown diagnostics.motion_qc key(s): {sorted(unknown)}; allowed: {sorted(allowed)}"
        )
    import numpy as np
    import pandas as pd

    pheno = getattr(dataset, "pheno", None)
    if pheno is None:
        raise ConfigError("motion_qc needs a phenotype table to read FD from.")
    from conninfpy.interpret.motion_qc import detect_fd_column

    fd_column = block.get("fd")
    if fd_column is None:
        fd_column = detect_fd_column(pheno)
    elif fd_column not in pheno.columns:
        raise ConfigError(f"diagnostics.motion_qc.fd={fd_column!r} is not a phenotype column.")
    fd_values = None
    if fd_column is not None:
        fd_values = pd.to_numeric(pheno[fd_column], errors="coerce").to_numpy(dtype=np.float64)

    groups = _motion_qc_row_groups(dataset, cfg)
    design = cfg["design"]
    kind = design["type"]
    if kwargs is not None:
        if kind == "glm":
            expected = {"observations": len(np.asarray(kwargs.get("interest")).ravel())}
        elif kind == "two-sample":
            expected = {
                "group1": int(kwargs["group1"].shape[0]),
                "group2": int(kwargs["group2"].shape[0]),
            }
        elif kind == "paired":
            expected = {
                "group1": int(kwargs["group1"].shape[0]),
                "group2": int(kwargs["group2"].shape[0]),
            }
        else:  # one-sample
            expected = {"observations": int(kwargs["group1"].shape[0])}
        mismatched = {
            name: (len(groups[name]), count)
            for name, count in expected.items()
            if name not in groups or len(groups[name]) != count
        }
        if mismatched:
            raise ConfigError(
                "motion_qc row alignment guard: design rows disagree with the analysed "
                f"observations ({mismatched}); the side-car was not attached."
            )

    spec: Dict[str, Any] = {"pheno": pheno, "subject_ids": getattr(dataset, "subject_ids", None)}
    for key in ("fd_units", "space", "condition_a", "condition_b", "unit_of_observation"):
        if block.get(key) is not None:
            spec[key] = block[key]
    if block.get("pool") is not None:
        spec["pool"] = bool(block["pool"])
    condition_column = getattr(dataset, "condition_column", None)

    if kind == "paired":
        levels = design.get("levels") or []
        spec["condition_a"] = str(block.get("condition_a", levels[0]))
        spec["condition_b"] = str(block.get("condition_b", levels[1]))
        if condition_column:
            spec["condition_a"] = str(block.get("condition_a", levels[0]))
        if fd_values is not None:
            spec["fd_group1"] = fd_values[groups["group1"]]
            spec["fd_group2"] = fd_values[groups["group2"]]
            spec["fd_source_name"] = fd_column
        return spec

    order = (
        groups["group1"].tolist() + groups["group2"].tolist()
        if "group1" in groups else groups["observations"].tolist()
    )
    if spec.get("subject_ids") is not None:
        full_ids = list(spec["subject_ids"])
        if len(full_ids) == len(pheno):
            spec["subject_ids"] = [full_ids[k] for k in order]
        else:
            spec.pop("subject_ids", None)
    if fd_values is not None:
        spec["fd"] = fd_values[order]
        spec["fd_source_name"] = fd_column
    spec["index_values"] = [pheno.index[k] for k in order]
    if kind == "two-sample":
        levels = design.get("levels") or []
        spec["condition_labels"] = (
            [str(levels[0])] * len(groups["group1"])
            + [str(levels[1])] * len(groups["group2"])
        )
    elif condition_column and condition_column in pheno.columns:
        spec["condition_labels"] = [str(v) for v in pheno[condition_column].to_numpy()[order]]
    return spec


def run(
    config_path: "str | os.PathLike[str]",
    out_dir: "str | os.PathLike[str] | None" = None,
    *,
    n_permutations: Optional[int] = None,
    use_mp: Optional[bool] = None,
    n_processes: Optional[int] = None,
    method: Optional[str] = None,
    seed: Optional[int] = None,
    alpha: Optional[float] = None,
    atlas: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
    motion_qc: bool = False,
) -> Dict[str, Path]:
    """Run one analysis file; return the paths written, keyed by name."""
    import numpy as np
    import pandas as pd

    from conninfpy import __version__
    from conninfpy.analysis import analyze
    from conninfpy.loaders import load

    config_path = Path(config_path).resolve()
    cfg = load_config(config_path)
    if alpha is not None:
        alpha_val = float(alpha)
        if not 0 < alpha_val < 1:
            raise ConfigError(f"--alpha must be in (0, 1); got {alpha}.")
        cfg = {**cfg, "alpha": alpha_val}
    if atlas is not None:
        cfg = {**cfg, "atlas": str(atlas)}
    base = config_path.parent
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    dataset = load(base / cfg["data"])
    if dry_run:
        from conninfpy.loaders.validation import validate_loaded_dataset
        validation = validate_loaded_dataset(dataset, check_inference_ready=False)
    kwargs, summary = build_analysis(dataset, cfg)
    inference = dict(cfg.get("inference") or {})
    # CSV/report output includes both signs: declare one two-sided family
    # (one alpha over both directions) unless the file says otherwise.
    # A prespecified one-sided analysis declares inference.tested_tail
    # instead; forcing two_tailed=True there would contradict it.
    if "tested_tail" not in inference:
        inference.setdefault("two_tailed", True)
    if n_permutations is not None:
        inference["n_permutations"] = n_permutations
    if use_mp is not None:
        inference["use_mp"] = use_mp
    if n_processes is not None:
        if n_processes < 1:
            raise ConfigError("--n-jobs / --n-processes must be >= 1.")
        if use_mp is False and n_processes > 1:
            raise ConfigError("--no-mp cannot be combined with --n-jobs > 1.")
        inference["n_processes"] = int(n_processes)
        if use_mp is None:
            inference["use_mp"] = True
    if method is not None:
        inference["method"] = str(method)
    if seed is not None:
        inference["rng"] = int(seed)
    _validate_inference_options(
        inference,
        summary["design"],
        n_permutations_given=n_permutations is not None,
    )
    atlas_obj = _atlas(
        cfg.get("atlas"),
        dataset,
        base,
        summary["n_regions"],
        lut_spec=cfg.get("atlas_lut"),
    )
    # An atlas that came with the dataset is not in the analysis file; record how to reload it
    # so that `interpret` can annotate without a second --atlas.
    dataset_atlas_ref = (
        None if cfg.get("atlas") is not None else _dataset_atlas_reference(atlas_obj)
    )
    from conninfpy._shared.preflight import preflight_facts
    preflight = preflight_facts(dataset, {**cfg, "inference": inference}, summary, atlas_obj)
    if preflight["errors"]:
        raise ConfigError("Preflight failed: " + "; ".join(preflight["errors"]))
    resolved_alpha = float(cfg.get("alpha", 0.05))
    resolved_nl, _ = _resolve_cli_net_labels(
        inference, atlas_obj, cfg, base, int(summary["n_regions"])
    )
    cnbs_warn = _cnbs_bonferroni_warning(inference, resolved_nl, resolved_alpha)
    motion_qc_spec = _motion_qc_spec(dataset, cfg, kwargs=kwargs, enabled=motion_qc)
    if motion_qc_spec is not None:
        kwargs = {**kwargs, "motion_qc": motion_qc_spec}

    out = Path(out_dir) if out_dir else base / cfg.get("output", "conninfpy_results")
    if dry_run:
        from conninfpy._cli_tools import (
            _design_matrix_for_qc,
            _format_model_summary,
            _without_spurious_duplicate_warning,
        )
        from conninfpy.harmonize.diagnostics import design_diagnostics

        X_qc, col_names_qc, balance_qc = _design_matrix_for_qc(dataset, cfg, kwargs)
        preflight['warnings'].extend(_without_spurious_duplicate_warning(validation.warnings, dataset, cfg))
        preflight['warnings'].extend(w for w in (summary.get('loader_warnings') or []) if not w.startswith('Removed '))
        preflight['warnings'].extend(balance_qc.get('warnings', []))
        preflight['errors'].extend(validation.errors)
        if cnbs_warn is not None:
            preflight['warnings'].append(cnbs_warn)
        if 'n_valid_tr' in dataset.pheno:
            tr = pd.to_numeric(dataset.pheno['n_valid_tr'], errors='coerce').dropna()
            if len(tr) and tr.min() < 50:
                preflight['warnings'].append(f'Minimum n_valid_tr is {int(tr.min())} (< 50 valid frames).')
        model_summary = _format_model_summary(
            cfg, kwargs, harmonize_strategy=balance_qc.get("harmonize_strategy")
        )
        dd_line = "not applicable"
        if X_qc is not None:
            dd = design_diagnostics(X_qc, names=col_names_qc)
            preflight['warnings'].extend(dd['flags'])
            dd_line = (
                f"rank={dd['matrix_rank']}/{X_qc.shape[1]}, "
                f"cond={dd['condition_number']:.2f}, cond_std={dd['condition_number_standardized']:.2f}, "
                f"vif_max={dd['vif_max']:.2f}"
            )
            if dd["rank_deficient"]:
                dd_line += " [RANK DEFICIENT]"
                preflight['errors'].append('Design matrix is rank-deficient.')
        preflight['status'] = 'FAIL' if preflight['errors'] else 'WARN' if preflight['warnings'] else 'PASS'
        tested_tail = inference.get("tested_tail")
        if tested_tail is not None:
            tail_policy = f"one-sided-{tested_tail}"
        elif inference.get("two_tailed", True):
            tail_policy = "two-sided"
        else:
            tail_policy = "separate-one-sided"
        atlas_label = (
            cfg.get("atlas")
            or getattr(atlas_obj, "source", None)
            or ("present" if atlas_obj is not None else "none")
        )
        print(f"conninfpy {__version__} — dry-run (no permutations run, no files written)")
        print(f"  preflight:     {preflight['status']}")
        print(f"  design:        {summary['design']}")
        if model_summary is not None:
            print(f"  model:         {model_summary}")
        if summary["design"] == "paired":
            print(
                f"  scans/pairs:   {summary['n_scans_in_data']} scans -> "
                f"{summary['n_pairs_used']} complete pairs ({summary['n_dropped']} dropped)"
            )
            print(f"  contrast:      {summary['contrast_direction']}")
        else:
            print(f"  subjects:      {summary['n_subjects_used']}/{preflight['source_observations']} used")
        if preflight["contrast"]:
            reference = f" (reference={preflight['reference']})" if preflight['reference'] is not None else ""
            print(f"  effect:        {preflight['contrast']}{reference}")
        print(f"  source:        {preflight['source_observations']} observations; "
              f"{preflight['removed_missing_connectivity']} removed for missing connectivity; "
              f"{preflight['design_dropped']} excluded by design")
        print(f"  regions:       {summary['n_regions']}")
        print(f"  atlas:         {atlas_label}")
        print(f"  method:        {inference.get('method', 'tfnbs')}")
        print(f"  permutations:  {inference.get('n_permutations', 1000)}")
        print(f"  n_processes:   {inference.get('n_processes', 'auto')} (use_mp={inference.get('use_mp', True)})")
        print(f"  harmonize:     {kwargs.get('harmonize', 'auto')}")
        print(f"  tail_policy:   {tail_policy}")
        print(f"  inference:     alpha={preflight['alpha']}; unit={preflight['inference_unit']}")
        for warning in preflight['warnings']:
            print(f"  WARNING:       {warning}")
        print(f"  seed:          {inference.get('rng', 'none')}")
        print(f"  design_diag:   {dd_line}")
        print(f"  output_dir:    {out}")
        for error in preflight['errors']:
            print(f"  ERROR:         {error}")
        return {}

    if not force and out.exists():
        if out.is_file() or (out.is_dir() and any(out.iterdir())):
            raise ConfigError(
                f"Output directory '{out}' already exists and is not empty; "
                "pass --force to overwrite."
            )

    t0 = time.perf_counter()
    result = analyze(**kwargs, **inference, atlas=atlas_obj)
    wall = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    results = result if isinstance(result, dict) else {"": result}
    written: Dict[str, Path] = {}
    per_result: Dict[str, Any] = {}
    bundle_files: List[str] = []
    for name, res in results.items():
        suffix = f"_{name}" if name else ""
        # The CLI only runs t / β contrasts, never the F-stat omnibus path.
        inf = cast("InferenceResult", res.inference)
        design = getattr(inf, "design", None)
        if design is not None and cfg["design"]["type"] in ("glm", "paired"):
            # Keep the original field roles and categorical reference levels in
            # the self-contained bundle, without retaining phenotype rows.
            design["input_design"] = dict(cfg["design"])
            design["categorical_coding"] = summary["categorical_coding"]
        is_grid = bool(getattr(inf, "is_grid", False))
        e_arr = None
        h_arr = None
        k_grid = 0
        if is_grid:
            k_grid = int(inf["positive"].shape[2])
            e_grid = getattr(inf, "e_grid", None)
            h_grid = getattr(inf, "h_grid", None)
            e_arr = np.asarray(e_grid, dtype=np.float64).ravel() if e_grid is not None else None
            h_arr = np.asarray(h_grid, dtype=np.float64).ravel() if h_grid is not None else None
            iu, ju = np.triu_indices(inf["positive"].shape[0], k=1)
            sig_pos0 = inf["positive"][iu, ju, 0] <= resolved_alpha
            sig_neg0 = inf["negative"][iu, ju, 0] <= resolved_alpha
            grid_rows = []
            for idx in range(k_grid):
                cell_path = out / f"edges{suffix}_cell{idx}.csv"
                res.to_csv(cell_path, atlas=atlas_obj, alpha=resolved_alpha, param_idx=idx)
                written[f"edges{suffix}_cell{idx}"] = cell_path
                sig_pos_i = inf["positive"][iu, ju, idx] <= resolved_alpha
                sig_neg_i = inf["negative"][iu, ju, idx] <= resolved_alpha
                u_pos = int(np.sum(sig_pos0 | sig_pos_i))
                u_neg = int(np.sum(sig_neg0 | sig_neg_i))
                j_pos = float(np.sum(sig_pos0 & sig_pos_i) / u_pos) if u_pos > 0 else float("nan")
                j_neg = float(np.sum(sig_neg0 & sig_neg_i) / u_neg) if u_neg > 0 else float("nan")
                grid_rows.append({
                    "param_idx": idx,
                    "E": float(e_arr[idx]) if e_arr is not None else float("nan"),
                    "H": float(h_arr[idx]) if h_arr is not None else float("nan"),
                    "n_sig_pos": int(np.sum(sig_pos_i)),
                    "n_sig_neg": int(np.sum(sig_neg_i)),
                    "jaccard_pos_vs_cell0": j_pos,
                    "jaccard_neg_vs_cell0": j_neg,
                })
            grid_summary_path = out / f"grid_summary{suffix}.csv"
            pd.DataFrame(grid_rows).to_csv(grid_summary_path, index=False)
            written[f"grid_summary{suffix}"] = grid_summary_path
        else:
            edges_path = out / f"edges{suffix}.csv"
            res.to_csv(edges_path, atlas=atlas_obj, alpha=resolved_alpha)
            written[f"edges{suffix}"] = edges_path
        pvals_path = out / f"pvals{suffix}.npz"
        prov = getattr(inf, "analysis_provenance", None)
        arrays: Dict[str, Any] = {"positive": inf.positive, "negative": inf.negative}
        if is_grid:
            if e_arr is not None:
                arrays["e_grid"] = e_arr
            if h_arr is not None:
                arrays["h_grid"] = h_arr
        if getattr(inf, "stat_signed", None) is not None:
            arrays["stat_signed"] = inf.stat_signed
        if getattr(inf, "beta", None) is not None and design is not None:
            arrays["beta"] = inf.beta                                  # (p, N, N), response scale
            arrays["beta_columns"] = np.array(design["columns"])
            eff = inf.effect_map()
            if eff is not None:
                arrays["effect"] = eff                                 # c' beta
            for label in design.get("comparison") or []:
                arrays[f"fc[{label}]"] = inf.predicted(label)
        np.savez_compressed(pvals_path, **arrays)
        written[f"pvals{suffix}"] = pvals_path
        bundle_path = out / f"bundle{suffix}.pkl"
        res.to_bundle().save(bundle_path)
        written[f"bundle{suffix}"] = bundle_path
        bundle_files.append(bundle_path.name)
        if inf.inference_unit == "block" and getattr(inf, "block_report", None) is not None:
            blocks_path = out / f"blocks{suffix}.csv"
            inf.block_table(alpha=resolved_alpha).to_csv(blocks_path, index=False)
            written[f"blocks{suffix}"] = blocks_path
        mr = getattr(inf, "missing_report", None)
        missing_summary: Optional[Dict[str, Any]] = None
        if isinstance(mr, dict):
            missing_summary = {
                "edge_n_min": mr.get("edge_n_min"),
                "edge_n_max": (
                    int(np.max(mr["edge_n"]))
                    if mr.get("edge_n") is not None
                    else None
                ),
            }
        entry: Dict[str, Any] = {
            "n_significant": inf.n_significant(resolved_alpha),
            "is_grid": is_grid,
            "method": inf.method,
            "tail_policy": inf.tail_policy,
            "tested_tail": getattr(inf, "tested_tail", None),
            "tail_selection": getattr(inf, "tail_selection", None),
            "correction": inf.correction,
            "inference_unit": inf.inference_unit,
            "n_permutations": inf.n_permutations,
            "acceleration": inf.acceleration,
            # Monte-Carlo precision and RNG provenance, described (not re-run).
            "monte_carlo": _monte_carlo_summary(inf, resolved_alpha),
            "flags": list(res.flags),
            "resolved_strategy": getattr(res, "resolved_strategy", None),
            "combat_diagnostics": res.combat_diagnostics,
            "design_diagnostics": res.design_diagnostics,
            # Additive descriptive side-car (absent unless opted in).
            "motion_qc": getattr(res, "motion_qc", None),
            "missing_report": missing_summary,
            "fisher": (prov.get("fisher") if isinstance(prov, dict) else None),
            "design": None if design is None else {
                k: design.get(k) for k in ("kind", "columns", "contrast", "column_means", "profiles",
                                           "comparison", "interest", "scale", "estimable_columns",
                                           "enhancement", "paired_alignment")
            },
        }
        if is_grid:
            entry["param_grid"] = [
                {
                    "param_idx": idx,
                    "E": float(e_arr[idx]) if e_arr is not None else None,
                    "H": float(h_arr[idx]) if h_arr is not None else None,
                }
                for idx in range(k_grid)
            ]
        comp_rep = getattr(inf, "component_report", None)
        if inf.inference_unit == "component" and comp_rep is not None:
            sig_comps = {"positive": 0, "negative": 0}
            for row in comp_rep.get("components", ()):
                tail_k = row.get("tail")
                p_val = row.get("p_fwer")
                if tail_k in sig_comps and p_val is not None and np.isfinite(p_val) and float(p_val) <= resolved_alpha:
                    sig_comps[tail_k] += 1
            entry["n_components"] = sig_comps
        block_rep = getattr(inf, "block_report", None)
        if inf.inference_unit == "block" and block_rep is not None:
            sig_blocks = {"positive": 0, "negative": 0}
            for row in block_rep.get("blocks", ()):
                for tail_k in ("positive", "negative"):
                    p_key = f"p_{tail_k}"
                    p_val = row.get(p_key)
                    if p_val is not None and np.isfinite(p_val) and float(p_val) <= resolved_alpha:
                        sig_blocks[tail_k] += 1
            entry["n_blocks"] = sig_blocks
        if isinstance(prov, dict) and "net_labels_mapping" in prov:
            entry["net_labels_mapping"] = prov["net_labels_mapping"]
        per_result[name or "result"] = entry

    provenance = {
        "conninfpy_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "started_utc": started,
        "wall_time_s": round(wall, 3),
        "analysis_file": str(config_path),
        "config": cfg,
        # How to reload an atlas supplied by the dataset manifest (None when the analysis
        # file names the atlas itself or the dataset carries none).
        "resolved_atlas": dataset_atlas_ref,
        "data": {"manifest": str((base / cfg["data"]).resolve()), **summary},
        "alpha": resolved_alpha,
        "bundles": bundle_files,
        "results": per_result,
    }
    prov_path = out / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, default=_jsonable), encoding="utf-8")
    written["provenance"] = prov_path

    interp_cfg = cfg.get("interpret")
    if interp_cfg:
        from conninfpy._cli_tools import interpret_outputs

        opts = interp_cfg if isinstance(interp_cfg, Mapping) else {}
        interp_written = interpret_outputs(
            out,
            atlas_spec=opts.get("atlas"),
            atlas_lut=opts.get("atlas_lut") or cfg.get("atlas_lut"),
            cerebellum=opts.get("cerebellum"),
            alpha=float(opts.get("alpha", resolved_alpha)),
            out_dir=out / opts["out"] if opts.get("out") else out / "interpretation",
            no_plots=bool(opts.get("no_plots", False)),
            support=opts.get("support"),
            radius_mm=float(opts["radius_mm"]) if opts.get("radius_mm") is not None else 6.0,
            parcel_nifti=opts.get("parcel_nifti"),
            space=opts.get("space"),
            fig_format=str(opts.get("format", "png")),
            dpi=int(opts.get("dpi", 300)),
            methods=bool(opts.get("methods", False)),
            export_brainnet=bool(opts.get("export_brainnet", False)),
            brainnet_render=bool(opts.get("brainnet_render", False)),
            brainnet_bin=opts.get("brainnet_bin"),
            param_idx=opts.get("param_idx"),
        )
        for k, v in interp_written.items():
            written[f"interpret_{k}"] = v

    print(f"conninfpy {__version__} — {summary['design']} on {summary['n_subjects_used']} "
          f"subjects × {summary['n_regions']} regions ({wall:.1f} s)")
    for name, info_entry in per_result.items():
        label = "" if name == "result" else f"[{name}] "
        sig = info_entry["n_significant"]
        n_comp = info_entry.get("n_components")
        n_blk = info_entry.get("n_blocks")
        if n_comp is not None:
            print(
                f"  {label}significant at α={resolved_alpha}: "
                f"positive={n_comp['positive']} component(s) ({sig['positive']} edges), "
                f"negative={n_comp['negative']} component(s) ({sig['negative']} edges)"
            )
        elif n_blk is not None:
            print(
                f"  {label}significant at α={resolved_alpha}: "
                f"positive={n_blk['positive']} block(s) ({sig['positive']} edges), "
                f"negative={n_blk['negative']} block(s) ({sig['negative']} edges)"
            )
        else:
            print(
                f"  {label}significant at α={resolved_alpha}: positive={sig['positive']}, "
                f"negative={sig['negative']}"
            )
    print(f"  results written to {out}")
    return written


def info(*, as_json: bool = False) -> None:
    """Print versions, the compute backend, resources and cache visibility.

    Read-only and import-conservative: this command deliberately does **not**
    import numba (importing it creates the configured cache directory). It
    only looks for an installed distribution (``find_spec`` + distribution
    metadata) and reads the cache configuration from the environment. So
    numba *availability* is reported, while runtime importability and which
    kernel actually executed stay explicitly ``unknown/not measured``. No
    cache directory is created and no environment or user setting changes.
    """
    if as_json:
        from conninfpy._cli_tools import collect_info

        print(json.dumps(collect_info(), indent=2))
        return
    from importlib import metadata, util

    import numpy as np

    from conninfpy import __version__
    from conninfpy.stats._workers import describe_worker_policy

    lines = [f"conninfpy  {__version__}", f"python     {platform.python_version()}",
             f"numpy      {np.__version__}"]
    numba_version = None
    try:
        spec = util.find_spec("numba")
    except (ImportError, ValueError):  # pragma: no cover - defensive
        spec = None
    if spec is not None:
        try:
            numba_version = metadata.version("numba")
        except metadata.PackageNotFoundError:  # pragma: no cover - exotic install
            numba_version = "version unknown"
        lines.append(f"numba      {numba_version} (installed; not imported by this command)")
    else:
        lines.append("numba      not installed; Python/NumPy/SciPy fallback")
    lines.append(
        "backend    enhancement kernels: "
        + ("numba installed, but this command does not import it and no runtime "
           "dispatcher record exists: importability and which kernel actually "
           "executed are unknown/not measured" if spec is not None
           else "Python/NumPy/SciPy only (numba not installed)")
    )
    lines.append(f"cpu cores  {os.cpu_count()}")
    from conninfpy.stats._engine import get_available_cores

    lines.append(f"cpu usable {get_available_cores()} (default worker budget)")
    policy = describe_worker_policy(use_mp=True, n_processes=None, n_permutations=None)
    lines.append(
        "workers    requested: use_mp=auto, n_processes=engine default "
        f"(cap at the run's permutation count); start method {policy['worker_start_method']}"
    )
    lines.append(
        "workers    effective here: parent process (no pool started by 'info'); "
        "each pool worker runs 1 BLAS/OpenMP thread via threadpoolctl, parent unchanged"
    )
    lines.append("threads    BLAS/OpenMP library: unknown/not measured; parent settings below")
    try:
        from threadpoolctl import threadpool_info
        for pool in threadpool_info():
            lines.append(f"blas       {pool.get('internal_api')} {pool.get('version')} "
                         f"({pool.get('num_threads')} threads)")
    except ImportError:
        pass
    except Exception as exc:  # pragma: no cover - defensive
        lines.append(f"blas       threadpool_info failed: {type(exc).__name__}: {exc}")
    # Resolved from conninfpy.atlas.resources, not conninfpy._cli_tools: this
    # command must not import pandas or yaml.
    from conninfpy.atlas.resources import atlas_cache_status

    atlases = atlas_cache_status()
    lines.append(
        f"atlases    cache {atlases['atlas_cache_dir']} "
        f"(BNA-246: {'prepared' if atlases['bna_246'] else 'not prepared'}; "
        f"SUIT cerebellum: {'prepared' if atlases['suit_cerebellum'] else 'not prepared'}; "
        "see conninfpy download-atlases --help)"
    )
    lines.append(f"numba cache {_numba_cache_line(spec is not None)}")
    print("\n".join(lines))


def _numba_cache_line(numba_installed: bool) -> str:
    """Describe numba's cache configuration from the environment, read-only.

    numba is not imported (importing it creates the cache directory), so the
    path can only come from ``NUMBA_CACHE_DIR``. When it is unset, numba's
    default is per-module ``__pycache__`` locations, which are not enumerated
    here. Presence of files is never reported as a cache hit: no per-kernel
    hit/miss counter is available, so hits stay ``unknown/not measured``.
    """
    if not numba_installed:
        return "not applicable (numba not installed)"
    disabled = os.environ.get("NUMBA_DISABLE_JIT", "not set")
    cache_dir = os.environ.get("NUMBA_CACHE_DIR")
    if not cache_dir:
        return (
            "dir not configured (NUMBA_CACHE_DIR unset: numba falls back to "
            "per-module __pycache__ directories, which are not enumerated here); "
            f"cache hits unknown/not measured; NUMBA_DISABLE_JIT={disabled}"
        )
    if not os.path.isdir(cache_dir):
        return (
            f"dir {cache_dir} (absent: no cache written; this command does not "
            "create it); cache hits unknown/not measured; "
            f"NUMBA_DISABLE_JIT={disabled}"
        )
    count = 0
    try:
        for _root, _dirs, files in os.walk(cache_dir):
            count += sum(1 for f in files if f.endswith((".nbi", ".nbc")))
    except OSError as exc:  # pragma: no cover - permission-dependent
        return f"dir {cache_dir} (unreadable: {exc}); cache hits unknown/not measured"
    return (
        f"dir {cache_dir}; {count} numba cache file(s) present (presence is not a hit); "
        f"cache hits unknown/not measured; NUMBA_DISABLE_JIT={disabled}"
    )


def _configure_utf8_stdio() -> None:
    """Ensure stdout/stderr use UTF-8 on Windows so Unicode symbols never fail."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="conninfpy",
        description="Permutation-based inference on brain connectivity networks.",
    )
    parser.add_argument("--version", action="version", version=f"conninfpy {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    p_plot = sub.add_parser("plot", help="plot external p-values or binary adjacency matrices")
    plot_sub = p_plot.add_subparsers(dest="plot_command", required=True)
    p_conn = plot_sub.add_parser("connectogram", help="draw unsigned connections from a p or binary adjacency matrix")
    mat_group = p_conn.add_mutually_exclusive_group(required=True)
    mat_group.add_argument("--p-matrix", help="headerless square p-value CSV")
    mat_group.add_argument("--adjacency-matrix", help="headerless square binary 0/1 symmetric adjacency CSV")
    identity = p_conn.add_mutually_exclusive_group(required=True)
    identity.add_argument("--roi-ids", help="one native atlas or voxel label ID per line")
    identity.add_argument("--coordinates", help="CSV with x,y,z, optional radius_mm and inline annotation columns")
    identity.add_argument("--rois", help="CSV with roi_id, roi_name/label and optional mask_path or metadata in matrix order")
    identity.add_argument("--masks", nargs="+", help="individual binary .nii/.nii.gz masks in matrix order")
    p_conn.add_argument("--annotations", help="optional CSV keyed by roi_id with label/roi_name, group, hemisphere, etc.")
    p_conn.add_argument("--atlas", help="built-in atlas (bna_246/bna, schaefer_100_yeo7/schaefer100, schaefer_200_yeo7/schaefer200, schaefer_400_yeo7/schaefer400) or CSV path with ID and name columns")
    p_conn.add_argument("--project-to", choices=("bna", "none"), help="project ROI geometry onto Brainnetome or keep original ROIs")
    p_conn.add_argument("--parcellation", help="3D integer label NIfTI, labels match roi_id")
    p_conn.add_argument("--space", help="explicit MNI coordinate space")
    p_conn.add_argument("--radius-mm", type=float, help="sphere radius in mm")
    p_conn.add_argument("--alpha", type=float, default=None, help="strict p < alpha threshold (p-matrix mode; default 0.05)")
    p_conn.add_argument("--p-type", choices=("raw", "adjusted", "unknown"), default=None)
    p_conn.add_argument("--inference-unit", default="edges", help="unit corresponding to each matrix entry (visualization default: edges)")
    p_conn.add_argument("--correction", default="unknown", help="optional multiple-comparison / inference correction label")
    p_conn.add_argument("--dpi", type=int, default=300, help="raster figure DPI (default: 300)")
    p_conn.add_argument("--preview-only", action="store_true", help="print ROI mapping preview without rendering a figure")
    p_conn.add_argument("--out", help="figure path (.png or .svg); required unless --preview-only is set")
    p_conn.add_argument("--edges", help="edge CSV path (default: figure stem + _edges.csv)")
    p_conn.add_argument("--nodes", help="node CSV path (default: figure stem + _nodes.csv)")
    p_run = sub.add_parser("run", help="run an analysis file (YAML)")
    p_run.add_argument("config", help="analysis file, e.g. examples/abide/configs/abide_mini_age.yaml")
    p_run.add_argument("--out", help="output directory (default: 'output' in the file)")
    p_run.add_argument("--n-permutations", type=int, help="override inference.n_permutations")
    p_run.add_argument("--no-mp", action="store_true", help="run in a single process")
    p_run.add_argument(
        "--n-jobs",
        "--n-processes",
        dest="n_processes",
        type=int,
        help="override inference.n_processes (and enable multiprocessing unless --no-mp)",
    )
    p_run.add_argument("--method", help="override inference.method")
    p_run.add_argument("--seed", type=int, help="override inference.rng")
    p_run.add_argument("--alpha", type=float, help="override alpha significance level")
    p_run.add_argument("--atlas", help="override top-level atlas (canonical name/alias such as bna_246/bna or schaefer_200_yeo7/schaefer200, or CSV/NIfTI path)")
    p_run.add_argument(
        "--force",
        action="store_true",
        help="overwrite --out directory if it exists and is not empty",
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="validate manifest, design, and options without running permutations or writing files",
    )
    p_run.add_argument(
        "--motion-qc",
        action="store_true",
        help="add the descriptive motion/QC-FC side-car (FD from diagnostics.motion_qc.fd "
             "or an auto-detected Motion_FD/func_mean_fd phenotype column)",
    )
    p_info = sub.add_parser("info", help="show versions and the compute backend")
    p_info.add_argument("--json", action="store_true", help="print environment and backend info as JSON")

    p_selftest = sub.add_parser(
        "selftest",
        help="run a fast synthetic self-test verifying TFNBS, multiprocessing, and bundled atlases",
    )
    p_selftest.add_argument("--json", action="store_true", help="print self-test report as JSON")
    p_selftest.add_argument(
        "--reference",
        action="store_true",
        help="also run deterministic NBS schizophrenia reference and fixed-seed TFNBS reproducibility checks",
    )

    p_qc = sub.add_parser(
        "qc",
        aliases=["check"],
        help="check dataset manifest, design matrix conditioning, and motion/QC-FC before inference",
    )
    p_qc.add_argument("config", help="analysis file (YAML)")
    p_qc.add_argument("--motion-qc", action="store_true", help="include motion/QC-FC check")
    p_qc.add_argument("--json", action="store_true", help="print report as JSON")
    p_qc.add_argument("--out", help="optional path to save JSON QC report")

    p_init = sub.add_parser("init", help="generate an analysis.yaml template from a data manifest")
    p_init.add_argument("--manifest", required=True, help="dataset manifest YAML")
    p_init.add_argument("--out", help="output analysis.yaml path (prints to stdout if omitted)")
    p_init.add_argument("--design", choices=DESIGNS, help="design type to prefill")
    p_init.add_argument("--levels-json", help='explicit two levels in order as JSON, e.g. ["HC","ASD"]')
    p_init.add_argument("--force", action="store_true", help="overwrite --out if it exists")

    p_init_m = sub.add_parser("init-manifest", help="generate a dataset manifest YAML from a data directory or file")
    src_grp = p_init_m.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--data-dir", help="directory of subject connectivity/timeseries files or fMRIPrep derivatives")
    src_grp.add_argument("--data-file", help="3D .npy/.npz stack of connectivity matrices or timeseries")
    p_init_m.add_argument("--pheno", help="phenotype table (.csv, .tsv, .xlsx)")
    p_init_m.add_argument("--out", help="output manifest.yaml path (prints to stdout if omitted)")
    p_init_m.add_argument(
        "--kind",
        choices=("auto", "correlation", "fisher_z", "timeseries"),
        default="auto",
        help="data kind (default: auto)",
    )
    p_init_m.add_argument("--atlas", help="optional built-in atlas name/alias (e.g. bna_246, bna, schaefer_200_yeo7, schaefer200) or CSV path")
    p_init_m.add_argument("--id-col", help="override subject ID column name in --pheno")
    p_init_m.add_argument("--name", help="dataset name (defaults to directory/file stem)")
    p_init_m.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    p_init_m.add_argument("--trust-pickle", action="store_true", help="allow pickled NumPy object arrays from trusted sources")

    p_interp = sub.add_parser(
        "interpret",
        help="export node/network summaries, Brainnetome annotations, and figures from run outputs",
    )
    p_interp.add_argument("target", help="conninfpy run output directory or bundle*.pkl file")
    p_interp.add_argument("--atlas", help="override atlas (built-in name/alias such as bna_246/bna or schaefer_200_yeo7/schaefer200, CSV path, or 3D NIfTI .nii/.nii.gz path)")
    p_interp.add_argument("--atlas-lut", help="optional LUT file (CSV/TSV/FreeSurfer txt) for NIfTI --atlas")
    p_interp.add_argument(
        "--cerebellum",
        choices=("none", "anatom"),
        default="none",
        help="optional SUIT cerebellar companion atlas (atl-Anatom with Buckner-7/17 & Nettekoven crosswalks) on top of BNA-246",
    )
    p_interp.add_argument("--alpha", type=float, help="override significance threshold")
    p_interp.add_argument("--out", help="output directory (default: <target>/interpretation)")
    p_interp.add_argument("--no-plots", action="store_true", help="skip figure generation")
    p_interp.add_argument(
        "--support",
        choices=("point", "sphere", "parcel"),
        default=None,
        help="spatial support for coordinate atlases (default: sphere; parcel requires --parcel-nifti)",
    )
    p_interp.add_argument(
        "--radius-mm",
        type=float,
        default=6.0,
        help="sphere radius in mm when --support=sphere (default: 6.0)",
    )
    p_interp.add_argument(
        "--parcel-nifti",
        help="3D integer label NIfTI path when --support=parcel",
    )
    p_interp.add_argument(
        "--space",
        help="override MNI template space (e.g. MNI152NLin2009cAsym)",
    )
    p_interp.add_argument(
        "--format",
        choices=("png", "pdf", "svg"),
        default="png",
        help="figure output format (default: png)",
    )
    p_interp.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="figure DPI for raster/embedded outputs (default: 300)",
    )
    p_interp.add_argument(
        "--methods",
        action="store_true",
        help="write deterministic provenance-driven methods_boilerplate.md",
    )
    p_interp.add_argument(
        "--export-brainnet",
        action="store_true",
        help="export BrainNet Viewer .node, .edge, and .scene.json files",
    )
    p_interp.add_argument(
        "--brainnet-render",
        action="store_true",
        help="render BrainNet Viewer PNG via brainnet-render if available",
    )
    p_interp.add_argument(
        "--brainnet-bin",
        default=None,
        help="path to brainnet-render executable (default: search PATH)",
    )
    p_interp.add_argument(
        "--param-idx",
        type=int,
        default=None,
        help="cell index for (E, H) grid results (0..K-1)",
    )

    p_cmp = sub.add_parser(
        "compare",
        help="analyze a matrix directory + phenotype table in one command and save a replayable bundle",
    )
    p_cmp.add_argument("--data", required=True, help="directory of per-observation square connectivity matrices (.npy/.tsv/.csv)")
    p_cmp.add_argument("--pheno", required=True, help="phenotype table (.csv/.tsv/.xlsx/.xls)")
    p_cmp.add_argument("--out", help="explicit output directory (required unless --dry-run)")
    p_cmp.add_argument("--group", help="binary categorical group column for independent two-group contrast")
    p_cmp.add_argument("--paired", action="store_true", help="paired within-subject comparison across two conditions")
    p_cmp.add_argument("--condition", help="condition column in --pheno (required with --paired)")
    p_cmp.add_argument("--contrast", help="directional contrast TARGET-REF (positive = TARGET > REF; required for --group/--paired)")
    p_cmp.add_argument("--interest", help="continuous numeric predictor column for GLM")
    p_cmp.add_argument("--confounds", nargs="+", help="covariate column name(s) (space- or comma-separated)")
    p_cmp.add_argument("--sites", help="site/batch column for explicit multi-site handling")
    p_cmp.add_argument(
        "--harmonize",
        choices=("site_dummies_glm", "combat_site_dummies_glm", "combat_only", "strata_only"),
        default=None,
        help="explicit site policy when --sites is set (default: site_dummies_glm for --group/--interest, strata_only for --paired; no silent ComBat)",
    )
    p_cmp.add_argument("--id-col", help="phenotype column matching matrix file IDs")
    p_cmp.add_argument("--file-col", help="phenotype column with exact matrix filename, relative path, or stem (1-to-1 key for paired long data)")
    p_cmp.add_argument("--subject-col", help="participant ID column (required with --paired)")
    p_cmp.add_argument("--pattern", help="glob pattern for matrix files in --data (default: auto-detect unique *.npy/*.tsv/*.csv)")
    p_cmp.add_argument("--sep", default=",", help="delimiter for text matrices (default: ','; auto '\t' for .tsv)")
    p_cmp.add_argument("--header", action="store_true", help="treat first row of text matrix files as header")
    p_cmp.add_argument(
        "--kind",
        choices=("auto", "correlation", "fisher_z"),
        default="auto",
        help="matrix scale (default: auto)",
    )
    p_cmp.add_argument("--atlas", help="built-in atlas name/alias (e.g. schaefer_100_yeo7/schaefer100, schaefer_200_yeo7/schaefer200, bna_246/bna) or atlas CSV path")
    p_cmp.add_argument(
        "--method",
        default="tfnbs",
        choices=("tfnbs", "nbs", "cnbs", "ni_tfnbs", "fbc_tfnbs", "tstat", "bonferroni", "bh_fdr", "bh_fdr_perm"),
        help="inference method (default: tfnbs)",
    )
    p_cmp.add_argument("--n-permutations", type=int, default=1000, help="number of permutations (default: 1000)")
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="family-wise / FDR threshold (default: 0.05)")
    p_cmp.add_argument("--seed", type=int, help="random seed for reproducible inference")
    p_cmp.add_argument("--tested-tail", choices=("positive", "negative"), help="optional pre-specified one-sided tail")
    p_cmp.add_argument("--n-jobs", type=int, help="worker processes")
    p_cmp.add_argument("--no-mp", action="store_true", help="disable multiprocessing")
    p_cmp.add_argument("--drop-unmatched", action="store_true", help="explicitly exclude unmatched files/rows instead of failing")
    p_cmp.add_argument("--drop-missing", action="store_true", help="explicitly exclude rows with missing design values (--group/--interest)")
    p_cmp.add_argument("--dry-run", action="store_true", help="validate sample, exclusions, design, site policy, atlas, and seed without writing files or running permutations")
    p_cmp.add_argument("--force", action="store_true", help="overwrite an existing non-empty --out directory")
    p_cmp.add_argument("--plot", action="store_true", help="render separate per-tail connectograms")

    p_infl = sub.add_parser(
        "influence",
        help="descriptive per-subject leave-one-out influence on explicitly chosen edges",
    )
    p_infl.add_argument("target", help="conninfpy run output directory or bundle*.pkl file")
    p_infl.add_argument("--config", required=True, help="analysis YAML used for the run")
    p_infl.add_argument("--edges", help="comma-separated 0-based ROI pairs, e.g. '0:1,2:5'")
    p_infl.add_argument("--edges-file", help="CSV file with roi_i,roi_j (or i,j) columns")
    p_infl.add_argument("--out", help="output directory (default: <target>/influence)")
    p_infl.add_argument("--json", action="store_true", help="print influence report as JSON")

    p_app = sub.add_parser("app", help="launch the interactive Streamlit workspace")
    p_app.add_argument("streamlit_args", nargs=argparse.REMAINDER, help="extra arguments forwarded to streamlit run")
    sub.add_parser(
        "download-atlases",
        help="download/verify third-party BNA-246 and SUIT atlas caches (see --help)",
        add_help=False,
    )

    sub.add_parser("download-examples", help="verify/install an explicitly supplied examples archive", add_help=False)

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] == ["download-examples"]:
        from conninfpy._examples_download import main as download_examples_main
        return download_examples_main(raw_argv[1:])
    if raw_argv[:1] == ["download-atlases"]:
        from conninfpy.atlas.download import main as download_atlases_main

        return download_atlases_main(raw_argv[1:])
    if raw_argv[:1] == ["app"] and raw_argv[1:] not in (["--help"], ["-h"]):
        from conninfpy._cli_tools import launch_app

        return launch_app(raw_argv[1:])

    args = parser.parse_args(raw_argv)

    if args.command == "info":
        info(as_json=args.json)
        return 0
    if args.command == "selftest":
        from conninfpy._cli_tools import run_selftest

        code, _ = run_selftest(as_json=args.json, reference=args.reference)
        return code
    if args.command == "app":
        from conninfpy._cli_tools import launch_app

        return launch_app(args.streamlit_args)
    try:
        if args.command == "compare":
            from conninfpy._compare import compare_from_args

            compare_from_args(args)
            return 0
        if args.command == "plot":
            from conninfpy._cli_tools import plot_external_file
            plot_external_file(args)
            return 0
        if args.command in ("qc", "check"):
            from conninfpy._cli_tools import run_qc

            code, _ = run_qc(
                args.config,
                motion_qc=args.motion_qc,
                as_json=args.json,
                out_path=args.out,
            )
            return code
        if args.command == "init":
            from conninfpy._cli_tools import init_config

            init_config(
                args.manifest,
                out_path=args.out,
                design_type=args.design,
                levels=json.loads(args.levels_json) if args.levels_json is not None else None,
                force=args.force,
            )
            return 0
        if args.command == "init-manifest":
            from conninfpy._cli_tools import init_manifest

            init_manifest(
                data_dir=args.data_dir,
                data_file=args.data_file,
                pheno_path=args.pheno,
                out_path=args.out,
                kind=args.kind,
                atlas=args.atlas,
                id_col=args.id_col,
                name=args.name,
                force=args.force,
                trust_pickle=args.trust_pickle,
            )
            return 0
        if args.command == "interpret":
            from conninfpy._cli_tools import interpret_outputs

            interpret_outputs(
                args.target,
                atlas_spec=args.atlas,
                atlas_lut=args.atlas_lut,
                cerebellum=args.cerebellum,
                alpha=args.alpha,
                out_dir=args.out,
                no_plots=args.no_plots,
                support=args.support,
                radius_mm=args.radius_mm,
                parcel_nifti=args.parcel_nifti,
                space=args.space,
                fig_format=args.format,
                dpi=args.dpi,
                methods=args.methods,
                export_brainnet=args.export_brainnet,
                brainnet_render=args.brainnet_render,
                brainnet_bin=args.brainnet_bin,
                param_idx=args.param_idx,
            )
            return 0
        if args.command == "influence":
            from conninfpy._cli_tools import run_influence

            run_influence(
                args.target,
                config_path=args.config,
                edges_spec=args.edges,
                edges_file=args.edges_file,
                out_dir=args.out,
                as_json=args.json,
            )
            return 0
        run(
            args.config,
            args.out,
            n_permutations=args.n_permutations,
            use_mp=False if args.no_mp else None,
            n_processes=args.n_processes,
            method=args.method,
            seed=args.seed,
            alpha=args.alpha,
            atlas=args.atlas,
            force=args.force,
            dry_run=args.dry_run,
            motion_qc=args.motion_qc,
        )
    except (ConfigError, FileNotFoundError, FileExistsError, IsADirectoryError,
            NotADirectoryError, ValueError) as exc:
        print(f"conninfpy: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
