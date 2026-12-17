import hashlib
import io

import numpy as np
import pandas as pd
import streamlit as st
from conninfpy.app.utils.ui_state import persistent_key, reset_widget_scopes
from conninfpy.app.utils.workspace import DATA_TAB, go_to_step
import threading
import traceback
from conninfpy.harmonize.diagnostics import analyze_design_diagnostics
from conninfpy.defaults import (
    DEFAULT_ACCELERATION,
    DEFAULT_EXTENT_EXPONENT,
    DEFAULT_HEIGHT_EXPONENT,
    DEFAULT_MIN_CLUSTER_SIZE,
    DEFAULT_NBS_STAT,
    DEFAULT_NBS_THRESHOLD,
    DEFAULT_N_PERMUTATIONS,
    DEFAULT_N_THRESHOLDS_PERMUTATION,
    DEFAULT_START_THRESHOLD,
)
from conninfpy.app.utils.helpers import (
    is_public_mode,
    active_analysis_atlas,
    atlas_for_annotation,
    atlas_has_networks,
    clear_downstream_results,
    data_is_fisher_z,
    effect_direction_labels,
    fisher_clip_note,
    render_help,
)

class InferenceTask:
    """Background inference job with progress reporting.

    NETSTAT-27: ``status`` also takes ``cancelled`` (a cooperative cancel at
    a permutation chunk boundary, or a job superseded by a newer run). A
    cancelled task never carries a result: ``result``/``edges``/``run_plan``
    stay ``None`` so nothing can be published or exported from an
    incomplete null distribution.
    """

    def __init__(self):
        """Initialize an idle task with empty result slots."""
        # idle, running, success, failed, cancelled
        self.status = "idle"
        self.progress_message = ""
        self.result = None
        self.edges = None
        self.comp_result = None
        self.comp_edges = None
        self.run_plan = None
        self.error = None
        # Parent-side progress / cooperative cancellation (NETSTAT-27).
        self.cancel_event = threading.Event()
        self.cancel_reason = None
        self.generation = 0
        self.progress_done = 0
        self.progress_total = 0
        self.progress_stage = None
        self.launch_signature = None
        self.finished_generation = None

    # -- progress / cancel (called from the background thread) -----------
    def _on_progress(self, done, total):
        """Record parent-side ``(done, total)`` permutation progress."""
        try:
            self.progress_done = int(done)
            self.progress_total = int(total)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            pass

    def request_cancel(self, reason=None):
        """Ask the running pipeline to stop at the next chunk boundary."""
        if reason:
            self.cancel_reason = reason
        self.cancel_event.set()


class _StaleJob(Exception):
    """This background job was superseded; its payload must never publish."""


def _worker_plan(use_mp, n_processes, n_permutations):
    """Requested vs effective worker facts for the run plan (honest unknowns)."""
    from conninfpy.stats._workers import describe_worker_policy

    try:
        return describe_worker_policy(
            use_mp=bool(use_mp),
            n_processes=n_processes,
            n_permutations=n_permutations,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return {"request_error": f"{type(exc).__name__}: {exc}"}


def _normalize_fact(value):
    """Normalize one launch fact into a comparable, hashable plain value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, np.generic):
        return _normalize_fact(value.item())
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(np.asarray(value))
        if arr.size <= 200_000:
            digest = hashlib.sha256(arr.tobytes()).hexdigest()
        else:  # pragma: no cover - very large arrays stay a shape/type fact
            digest = f"large:{float(np.nansum(arr))}"
        return ("ndarray", arr.dtype.str, tuple(arr.shape), digest)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _normalize_fact(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_fact(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_normalize_fact(v) for v in value), key=repr))
    return f"{type(value).__name__}:{value!r}"


def _phenotype_fingerprint(frame):
    """Stable content fingerprint of the phenotype table (design-defining).

    Covers row order and index, column names and dtypes, the values and the
    missing-value markers, so swapping two group labels with identical levels
    and counts changes the fingerprint. Object identity is deliberately not
    used: the same content always yields the same fingerprint across reruns.
    """
    if frame is None:
        return None
    try:
        import pandas as pd

        values = pd.util.hash_pandas_object(frame, index=True, categorize=False)
        meta = "|".join(
            [
                str(frame.shape),
                repr([(str(name), str(dtype)) for name, dtype in zip(frame.columns, frame.dtypes, strict=True)]),
                repr([str(name) for name in frame.index.names]),
                f"na={int(frame.isna().sum().sum())}",
            ]
        )
        return (
            "phenotype",
            tuple(frame.shape),
            hashlib.sha256(meta.encode("utf-8")).hexdigest(),
            hashlib.sha256(np.asarray(values.values, dtype=np.uint64).tobytes()).hexdigest(),
        )
    except Exception as exc:  # pragma: no cover - defensive
        return ("phenotype-unavailable", f"{type(exc).__name__}: {exc}")


# Every parameter captured by the background worker, mapped to the launch
# facts that determine it. ``tests/test_background_runner_edge_cases.py`` asserts
# that the worker signature and this table stay in step, and that each fact
# actually reaches the launch signature.
LAUNCH_FACT_COVERAGE = {
    # worker parameter -> launch-signature facts that determine it
    "task": ("__worker_bookkeeping__",),
    "Y": ("data_id", "data_shape", "data_dtype", "roi_indices"),
    "interest": ("interest_var", "phenotype", "data_id"),
    "confounds": ("confounds", "phenotype"),
    "group1": ("reference_group", "question_choice", "phenotype"),
    "group2": ("target_group", "question_choice", "phenotype"),
    "test_type": ("test_type",),
    "sites": ("site_col", "phenotype"),
    "harmonization_choice": ("harmonization",),
    "operator_choice": ("method",),
    "n_perms": ("n_permutations",),
    "seed_val": ("seed",),
    "use_mp": ("use_mp",),
    "acceleration_choice": ("acceleration",),
    "op_kwargs": ("final_op_kwargs",),
    "run_sensitivity": ("run_sensitivity",),
    "comp_method": ("comp_method",),
    "comp_kwargs": ("final_comp_kwargs",),
    "sc_net_labels": ("sc_net_labels", "use_sc_prior", "sc_prior_path"),
    "use_sc_prior": ("use_sc_prior",),
    "atlas": ("atlas_signature", "sc_net_labels"),
    "annotation_atlas": ("atlas_signature", "data_id"),
    "alpha": ("alpha",),
    "question_choice": ("question_choice",),
    "loaded_settings_hash": ("loaded_settings_hash",),
    "recipe_choice": ("site_recipe",),
    "effective_recipe_choice": ("effective_site_recipe",),
    "group_col": ("group_col",),
    "ref_group": ("reference_group",),
    "target_group": ("target_group",),
    "interest_var": ("interest_var",),
    "subject_col": ("subject_col",),
    "condition_col": ("condition_col",),
    "baseline_val": ("baseline_condition",),
    "target_val": ("target_condition",),
    "confound_vars": ("confounds",),
    "site_col": ("site_col",),
    "active_atlas_signature": ("atlas_signature",),
    "data_kind": ("data_kind",),
    "tested_tail": ("tested_tail", "two_tailed"),
    "var_equal": ("var_equal",),
    "preprocessing": ("preprocessing",),
    "fisher_history": ("fisher_history",),
    "roi_indices": ("roi_indices",),
    "motion_qc": ("motion_qc_enabled", "motion_qc_fd_col"),
    "ids_group1": ("phenotype", "subject_col", "condition_col"),
    "ids_group2": ("phenotype", "subject_col", "condition_col"),
    "confounds_group1": ("phenotype", "condition_confounds"),
    "confounds_group2": ("phenotype", "condition_confounds"),
    "missing_policy": ("missing_policy",),
    "min_coverage": ("min_coverage",),
    "edge_mask_plan": ("edge_mask_plan", "edge_mask"),
    "primary_cell": ("primary_cell",),
    "design_facts": ("phenotype", "data_id", "grid_e", "grid_h", "condition_confounds"),
    "n_processes": ("n_processes",),
}

# Worker parameters whose value is not a launch widget but a deterministic
# function of the facts listed above (documented derivation, still tested to
# be a subset of the signature facts).
DERIVED_LAUNCH_FACTS = {
    "annotation_atlas": "derived from the same atlas + data identity",
    "design_facts": "paired counts/drop counts/grid metadata derived from the phenotype, arrays and grid facts",
    "motion_qc": "the spec is derived from the covered arrays, phenotype, test/condition facts and fd column",
    "ids_group1/2": "paired subject ids come from the phenotype columns/content",
    "confounds_group1/2": "condition-specific confound rows come from the phenotype content",
    "group1/group2/interest/confounds/sites": "design arrays built from the phenotype content by _build_design_arrays",
}


def _run_signature(**facts):
    """Comparable signature of the complete scientific launch/design snapshot.

    Every fact that changes the design or the execution of a run must be
    passed in: group/condition levels, method and all its parameters, grid
    values, declared primary cell, edge mask / ROI restriction, condition
    confounds, site recipe, columns, tail/variance/missing policy, seed,
    permutation count, worker settings and the data/atlas identity. Values are
    normalized (nested dicts, sequences, scalars, ndarray digests) so the same
    facts always produce the same signature.
    """
    return {str(key): _normalize_fact(value) for key, value in facts.items()}


def _task_cancel_requested(task):
    """True when this task has a parent-side cancel token that was set."""
    event = getattr(task, "cancel_event", None)
    return event is not None and bool(event.is_set())


def _invalidate_superseded_task(task, signature):
    """Cancel a running job whose loaded data/design no longer matches."""
    if getattr(task, "status", "") != "running":
        return
    launch = getattr(task, "launch_signature", None)
    if launch and launch != signature:
        task.request_cancel(
            "the loaded data or design changed while this run was active"
        )


ABIDE_DEFAULT_CONFOUNDS = ("Age", "Sex", "Motion_FD")
NON_COVARIATE_NAMES = {
    "subject",
    "subject_id",
    "sub",
    "subj",
    "sub_id",
    "id",
    "file_id",
    "session",
    "site",
    "group",
    "group_interest",
    "dx",
    "diagnosis",
    "class",
    "label",
}


def _numeric_covariate_candidates(pheno_df, exclude=()):
    """Numeric pheno columns usable as covariates, minus excluded names."""
    excluded = {str(c).lower() for c in exclude if c is not None}
    candidates = []
    for col in pheno_df.columns:
        col_key = str(col).lower()
        if col_key in excluded or col_key in NON_COVARIATE_NAMES:
            continue
        if pd.api.types.is_numeric_dtype(pheno_df[col]):
            candidates.append(col)
    return candidates


def _default_abide_confound_vars(candidates):
    """ABIDE default confound columns that exist among ``candidates``."""
    return [col for col in ABIDE_DEFAULT_CONFOUNDS if col in candidates]


def _resolve_site_strategy(recipe_choice, test_type, confound_vars):
    """Return (effective_recipe, harmonize_arg, note) for app-driven site handling."""
    if recipe_choice == "ComBat + site-aware GLM":
        if test_type != "glm":
            return (
                "Site-stratified permutation",
                None,
                "ComBat + site-aware GLM requires a GLM design. This run will pass sites for exchangeability/strata and skip ComBat.",
            )
        if not confound_vars:
            return (
                "Site-aware GLM",
                "site_dummies_glm",
                "ComBat + site-aware GLM requires at least one nuisance covariate to preserve. With no covariates selected, this run uses site dummies in the GLM and skips ComBat.",
            )
        return recipe_choice, "combat_site_dummies_glm", None

    if recipe_choice == "ComBat-only":
        if test_type != "glm":
            return (
                "Site-stratified permutation",
                None,
                "ComBat-only requires a GLM design with nuisance covariates. This run will pass sites for exchangeability/strata and skip ComBat.",
            )
        if not confound_vars:
            return (
                "No site handling",
                None,
                "ComBat-only requires at least one nuisance covariate to preserve. With no covariates selected, ComBat is skipped.",
            )
        return recipe_choice, "combat_only", None

    if recipe_choice == "Site-aware GLM":
        if test_type != "glm":
            return (
                "Site-stratified permutation",
                None,
                "Site dummies require a GLM design. This run will pass sites for exchangeability/strata instead.",
            )
        return recipe_choice, "site_dummies_glm", None

    return recipe_choice, None, None


def _format_runtime(seconds):
    """Human-readable wall-clock string (sec / min / h)."""
    seconds = max(1.0, float(seconds))
    if seconds < 90.0:
        return f"{int(round(seconds))} sec"
    if seconds < 3600.0:
        mins = int(round(seconds / 60.0))
        return f"{mins} min"
    hours = seconds / 3600.0
    return f"{hours:.1f} h"


def _method_plan_parameters(method, method_kwargs):
    """Keep only human-readable settings relevant to the selected method."""
    if method in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
        keys = ("e", "h", "n", "start_thres", "min_cluster_size", "normalization")
        labels = {
            "e": "E",
            "h": "H",
            "min_cluster_size": "minimum block size",
            "n": "integration steps",
            "start_thres": "start threshold",
            "normalization": "normalization",
        }
    elif method == "nbs":
        keys = ("threshold", "nbs_stat")
        labels = {"threshold": "tau", "nbs_stat": "component statistic"}
    else:
        return {}
    result = {
        labels[key]: method_kwargs[key]
        for key in keys
        if key in method_kwargs
    }
    if method in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
        result["integration"] = "exact" if method_kwargs.get("n") is None else "right-grid"
    return result


def _build_prelaunch_design_qc_summary(
    pheno_df,
    connectivity_data,
    *,
    question_choice,
    test_type,
    group_col=None,
    ref_group=None,
    target_group=None,
    interest_var=None,
    subject_col=None,
    condition_col=None,
    baseline_val=None,
    target_val=None,
    confound_vars=None,
    site_col=None,
    harmonization_choice=None,
    roi_indices=None,
):
    """Build pre-launch sample/group, site cross-tab, QC, and rank/VIF summary without mutating data."""
    confound_vars = list(confound_vars or [])
    summary = {
        "n_total_rows": 0 if pheno_df is None else int(len(pheno_df)),
        "n_complete_rows": 0,
        "n_dropped_na": 0,
        "na_counts": {},
        "sample_counts": {},
        "interest_stats": None,
        "site_table": None,
        "site_summary_kind": None,
        "site_notes": [],
        "qc_rows": [],
        "connectivity_qc": None,
        "design_preview": None,
        "warnings": [],
    }
    if pheno_df is None or len(pheno_df) == 0:
        return summary

    req_cols = []
    if test_type == "glm":
        if question_choice == "Group Difference" and group_col:
            req_cols.append(group_col)
        elif interest_var:
            req_cols.append(interest_var)
        req_cols.extend(confound_vars)
    elif test_type == "paired":
        for c in (condition_col, subject_col):
            if c:
                req_cols.append(c)
    elif test_type == "two-sample" and group_col:
        req_cols.append(group_col)
    if site_col:
        req_cols.append(site_col)
    req_cols = [c for c in dict.fromkeys(req_cols) if c in pheno_df.columns]

    if req_cols:
        na_counts = {c: int(pheno_df[c].isna().sum()) for c in req_cols if int(pheno_df[c].isna().sum()) > 0}
        summary["na_counts"] = na_counts
        valid_mask = pheno_df[req_cols].notna().all(axis=1).to_numpy()
    else:
        valid_mask = np.ones(len(pheno_df), dtype=bool)

    summary["n_complete_rows"] = int(valid_mask.sum())
    summary["n_dropped_na"] = int(len(pheno_df) - valid_mask.sum())
    if summary["n_dropped_na"] > 0:
        summary["warnings"].append(
            f"{summary['n_dropped_na']} subject(s) have NaN in selected model columns and will be dropped before inference."
        )

    df_valid = pheno_df.loc[valid_mask].reset_index(drop=True)
    Y_active = None
    if connectivity_data is not None:
        Y_active = connectivity_data
        if roi_indices is not None:
            Y_active = Y_active[:, roi_indices][:, :, roi_indices]
        Y_valid = Y_active[valid_mask]
    else:
        Y_valid = None

    active_df = df_valid
    active_Y = Y_valid
    sites_vec = None
    interest_vec = None
    group_labels = None

    if question_choice == "Group Difference" and group_col and group_col in df_valid.columns:
        g_mask = df_valid[group_col].isin([ref_group, target_group]).to_numpy()
        active_df = df_valid.loc[g_mask].reset_index(drop=True)
        if Y_valid is not None:
            active_Y = Y_valid[g_mask]
        n_ref = int((active_df[group_col] == ref_group).sum())
        n_target = int((active_df[group_col] == target_group).sum())
        summary["sample_counts"] = {
            f"Reference ({ref_group})": n_ref,
            f"Target ({target_group})": n_target,
            "Total in Contrast": int(len(active_df)),
        }
        group_labels = [str(v) for v in active_df[group_col].tolist()]
        interest_vec = (active_df[group_col] == target_group).to_numpy(dtype=np.float64)
        if n_ref < 2 or n_target < 2:
            summary["warnings"].append("At least one group has fewer than 2 observations.")
        if site_col and site_col in active_df.columns:
            sites_vec = active_df[site_col].astype(str).tolist()
            ct = pd.crosstab(active_df[site_col].astype(str), active_df[group_col].astype(str))
            for g in (str(ref_group), str(target_group)):
                if g not in ct.columns:
                    ct[g] = 0
            cols_order = [str(ref_group)] if str(ref_group) == str(target_group) else [str(ref_group), str(target_group)]
            ct = ct[cols_order]
            ct["Total"] = ct.sum(axis=1)
            summary["site_table"] = ct.reset_index().rename(columns={active_df[site_col].name or "row_0": "Site", "row_0": "Site"})
            if summary["site_table"].columns[0] != "Site":
                summary["site_table"] = summary["site_table"].rename(columns={summary["site_table"].columns[0]: "Site"})
            summary["site_summary_kind"] = "site_by_group"
            zero_cells = int((ct[cols_order] == 0).sum().sum())
            if zero_cells > 0:
                summary["site_notes"].append(f"{zero_cells} empty site × group cell(s) detected.")

    elif question_choice == "Continuous Predictor" and interest_var and interest_var in df_valid.columns:
        vals = pd.to_numeric(df_valid[interest_var], errors="coerce").to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        summary["sample_counts"] = {"Subjects": int(len(df_valid))}
        if finite.size:
            summary["interest_stats"] = {
                "predictor": interest_var,
                "n": int(finite.size),
                "mean": float(np.mean(finite)),
                "sd": float(np.std(finite)),
                "min": float(np.min(finite)),
                "max": float(np.max(finite)),
                "n_unique": int(np.unique(finite).size),
            }
        interest_vec = vals
        if site_col and site_col in df_valid.columns:
            sites_vec = df_valid[site_col].astype(str).tolist()
            site_df = pd.DataFrame({"Site": sites_vec, "val": vals}).dropna()
            if not site_df.empty:
                grp = site_df.groupby("Site")["val"].agg(
                    n="count",
                    mean="mean",
                    sd=lambda x: float(np.std(x, ddof=0)),
                    min="min",
                    max="max",
                ).reset_index()
                summary["site_table"] = grp
                summary["site_summary_kind"] = "site_by_interest"
                ss_tot = float(np.sum((site_df["val"] - site_df["val"].mean()) ** 2))
                ss_within = float(site_df.groupby("Site")["val"].apply(lambda s: np.sum((s - s.mean()) ** 2)).sum())
                if ss_tot > 1e-12:
                    r2 = max(0.0, min(1.0, 1.0 - ss_within / ss_tot))
                    summary["site_notes"].append(f"Descriptive between-site variance share in {interest_var}: R² = {r2:.3f}.")

    elif question_choice == "Paired Condition" and subject_col and condition_col and subject_col in df_valid.columns and condition_col in df_valid.columns:
        df_base = df_valid[df_valid[condition_col] == baseline_val]
        df_targ = df_valid[df_valid[condition_col] == target_val]
        base_subs = set(df_base[subject_col])
        targ_subs = set(df_targ[subject_col])
        common = sorted(base_subs & targ_subs)
        unpaired = len((base_subs | targ_subs) - set(common))
        summary["sample_counts"] = {
            f"Baseline ({baseline_val}) rows": int(len(df_base)),
            f"Target ({target_val}) rows": int(len(df_targ)),
            "Paired Subjects": int(len(common)),
            "Unpaired Excluded": int(unpaired),
        }
        if unpaired > 0:
            summary["warnings"].append(
                f"{unpaired} subject(s) lack one of the two paired conditions; a paired run "
                "is blocked until both conditions contain exactly the same subjects (no "
                "silent exclusion, no re-sorting and no positional matching)."
            )
        if site_col and site_col in df_valid.columns and common:
            idx_b = [df_base[df_base[subject_col] == s].index[0] for s in common]
            idx_t = [df_targ[df_targ[subject_col] == s].index[0] for s in common]
            b_sites = df_valid.loc[idx_b, site_col].astype(str).tolist()
            t_sites = df_valid.loc[idx_t, site_col].astype(str).tolist()
            mismatch = [s for s, bs, ts in zip(common, b_sites, t_sites, strict=True) if bs != ts]
            if mismatch:
                summary["warnings"].append(
                    "Site mismatch between paired conditions for: " + ", ".join(map(str, mismatch[:5]))
                )
            site_counts = pd.Series(b_sites).value_counts().rename_axis("Site").reset_index(name="Paired Subjects")
            summary["site_table"] = site_counts
            summary["site_summary_kind"] = "paired_sites"
        if Y_valid is not None and common:
            idx_all = sorted(
                {df_base[df_base[subject_col] == s].index[0] for s in common}
                | {df_targ[df_targ[subject_col] == s].index[0] for s in common}
            )
            active_Y = Y_valid[idx_all]
            active_df = df_valid.loc[idx_all].reset_index(drop=True)

    # Available QC from pheno + connectivity
    if active_Y is not None and active_Y.ndim == 3 and active_Y.shape[0] > 0:
        n_sub, n_roi, _ = active_Y.shape
        iu = np.triu_indices(n_roi, k=1)
        upper = active_Y[:, iu[0], iu[1]]
        nonfinite = ~np.isfinite(upper)
        subj_missing = int(nonfinite.any(axis=1).sum())
        edge_missing = int(nonfinite.any(axis=0).sum())
        pct_missing = float(100.0 * nonfinite.mean()) if nonfinite.size else 0.0
        constant_rois: list[int] = []
        for roi_i in range(n_roi):
            incident = np.delete(active_Y[:, roi_i, :], roi_i, axis=1)
            finite_counts = np.isfinite(incident).sum(axis=0)
            has_variation = False
            for edge_k in range(incident.shape[1]):
                if finite_counts[edge_k] >= 2:
                    vals_k = incident[:, edge_k]
                    vals_k = vals_k[np.isfinite(vals_k)]
                    if float(np.std(vals_k)) > 1e-12:
                        has_variation = True
                        break
            if not has_variation:
                constant_rois.append(int(roi_i))
        summary["connectivity_qc"] = {
            "n_subjects": int(n_sub),
            "n_rois": int(n_roi),
            "subjects_with_nan": subj_missing,
            "edges_with_nan": edge_missing,
            "pct_missing_entries": pct_missing,
            "constant_rois": constant_rois,
        }
        if subj_missing > 0:
            summary["warnings"].append(
                f"Connectivity contains NaN in {subj_missing}/{n_sub} subject(s) ({edge_missing} edge(s)); configure missing='available_case' or inspect data if unintended."
            )
        if constant_rois:
            idx_preview = ", ".join(map(str, constant_rois[:8]))
            suffix = "…" if len(constant_rois) > 8 else ""
            summary["warnings"].append(
                f"Constant ROI detected: {len(constant_rois)}/{n_roi} ROI(s) have zero-variance off-diagonal connectivity across active observations (indices: {idx_preview}{suffix})."
            )

    qc_candidates = []
    for col in active_df.columns:
        low = str(col).lower()
        if pd.api.types.is_numeric_dtype(active_df[col]) and (
            low in ("n_valid_tr", "delta_s")
            or any(tok in low for tok in ("motion", "framewise", "mean_fd", "dvars"))
            or low == "fd"
        ):
            qc_candidates.append(col)
    for col in dict.fromkeys(qc_candidates):
        vals = pd.to_numeric(active_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size:
            row = {
                "Metric": str(col),
                "n": int(vals.size),
                "Mean": round(float(np.mean(vals)), 4),
                "Median": round(float(np.median(vals)), 4),
                "Min": round(float(np.min(vals)), 4),
                "Max": round(float(np.max(vals)), 4),
            }
            if str(col) == "n_valid_tr" and int((vals < 50).sum()) > 0:
                summary["warnings"].append(f"{int((vals < 50).sum())} subject(s) have n_valid_tr < 50.")
            summary["qc_rows"].append(row)

    # Pre-launch design preview (rank / VIF / balance) for GLM paths
    if test_type == "glm" and interest_vec is not None and len(active_df) >= 2:
        try:
            blocks = [np.ones((len(active_df), 1), dtype=np.float64)]
            col_names = ["intercept"]
            roles = {"intercept": "intercept"}
            if confound_vars:
                c_mat = active_df[confound_vars].to_numpy(dtype=np.float64)
                blocks.append(c_mat)
                for cv in confound_vars:
                    col_names.append(str(cv))
                    roles[str(cv)] = "confound"
            if sites_vec is not None and harmonization_choice in ("combat_site_dummies_glm", "site_dummies_glm"):
                s_arr = np.asarray(sites_vec)
                uniq, inv = np.unique(s_arr, return_inverse=True)
                if len(uniq) >= 2:
                    s_dum = np.zeros((len(s_arr), len(uniq) - 1), dtype=np.float64)
                    for j in range(1, len(uniq)):
                        s_dum[inv == j, j - 1] = 1.0
                    blocks.append(s_dum)
                    for u in uniq[1:]:
                        nm = f"site[{u}]"
                        col_names.append(nm)
                        roles[nm] = "site_dummy"
            iv_col = interest_vec.reshape(-1, 1)
            blocks.append(iv_col)
            target_nm = str(group_col if question_choice == "Group Difference" else interest_var)
            if target_nm in col_names:
                target_nm = f"interest:{target_nm}"
            col_names.append(target_nm)
            roles[target_nm] = "interest"
            X_prev = np.hstack(blocks)
            c_prev = np.zeros(X_prev.shape[1], dtype=np.float64)
            c_prev[-1] = 1.0
            summary["design_preview"] = analyze_design_diagnostics(
                design_kind="glm_prelaunch_preview",
                unit_of_observation="subject",
                X=X_prev,
                names=col_names,
                column_roles=roles,
                contrast=c_prev,
                focus_contrast=target_nm,
                sites=sites_vec,
                group_labels=group_labels,
                interest_name=target_nm,
                interest_values=interest_vec,
            )
        except Exception:
            summary["design_preview"] = None

    return summary


def _render_prelaunch_design_qc_summary(summary):
    """Render pre-launch sample sizes, site cross-tabs, QC metrics, and rank/VIF warnings."""
    with st.container(border=True):
        st.markdown("**Pre-Launch Sample, Site & QC Check:**")
        facts = summary.get("shared_preflight")
        if facts is not None:
            st.caption(f"Preflight: {facts['status']} | source observations: {facts['source_observations']} | "
                       f"missing connectivity removed: {facts['removed_missing_connectivity']} | "
                       f"design exclusions: {facts['design_dropped']}")
            st.caption(f"Effect: {facts['contrast'] or 'not specified'} | FD: {facts['fd_column'] or 'not available'} | "
                       f"atlas: {facts['atlas_source'] or 'none'} ({facts['n_regions']} regions) | "
                       f"alpha: {facts['alpha']} | inference unit: {facts['inference_unit']}")
            for warning in facts['warnings']:
                st.warning(warning)
            for error in facts['errors']:
                st.error(error)
        if summary["sample_counts"]:
            cols = st.columns(min(len(summary["sample_counts"]), 4))
            for idx, (label, val) in enumerate(summary["sample_counts"].items()):
                cols[idx % len(cols)].metric(label, val)
        if summary["interest_stats"]:
            ist = summary["interest_stats"]
            st.caption(
                f"Predictor `{ist['predictor']}` (n={ist['n']}): "
                f"mean = {ist['mean']:.3g}, SD = {ist['sd']:.3g}, "
                f"range = [{ist['min']:.3g}, {ist['max']:.3g}] ({ist['n_unique']} unique values)"
            )
        if summary["site_table"] is not None:
            st.caption(
                "Site × Group Breakdown:" if summary["site_summary_kind"] == "site_by_group"
                else "Site × Predictor Breakdown:" if summary["site_summary_kind"] == "site_by_interest"
                else "Paired Subjects by Site:"
            )
            st.dataframe(summary["site_table"], hide_index=True, width="stretch")
            for note in summary["site_notes"]:
                st.caption(note)
        cqc = summary.get("connectivity_qc")
        if cqc is not None:
            const_count = len(cqc.get("constant_rois") or [])
            st.caption(
                f"Connectivity QC ({cqc['n_subjects']} × {cqc['n_rois']}×{cqc['n_rois']}): "
                f"{cqc['subjects_with_nan']} subject(s) with NaN, "
                f"{cqc['edges_with_nan']} edge(s) with NaN ({cqc['pct_missing_entries']:.2f}% missing entries), "
                f"{const_count} constant ROI(s)."
            )
        if summary["qc_rows"]:
            st.caption("Available Phenotype / Signal QC:")
            st.dataframe(pd.DataFrame(summary["qc_rows"]), hide_index=True, width="stretch")
        dp = summary.get("design_preview")
        if dp is not None:
            rank_txt = f"rank {dp['matrix_rank']}/{dp['n_columns']} (df={dp['residual_df']})"
            vif_txt = f"max VIF = {dp['vif_max']:.2f} ({dp['vif_max_col']})" if dp.get("vif_max") is not None else "VIF n/a"
            st.caption(f"GLM Design Preview: {rank_txt} | {vif_txt}")
            for fl in dp.get("flags", []):
                st.warning(f"Design check: {fl}")
        for w in summary.get("warnings", []):
            st.warning(w)


def _format_method_plan_parameters(method, method_kwargs):
    """One-line ``label=value`` summary of method parameters."""
    params = _method_plan_parameters(method, method_kwargs)
    return ", ".join(f"{label}={value}" for label, value in params.items()) or "Default settings"


def _estimate_runtime_range(
    *,
    n_subjects,
    n_nodes,
    n_permutations,
    test_type,
    method,
    use_mp,
    run_sensitivity=False,
):
    """Conservative Streamlit-facing runtime estimate for permutation runs.

    This is deliberately a range. Wall time depends heavily on BLAS, CPU
    topology, first-run compilation/cache effects, and multiprocessing startup.
    """
    n_edges = n_nodes * (n_nodes - 1) // 2
    work_units = max(1, n_permutations) * max(1, n_edges) * max(1, n_subjects)

    if test_type == "glm":
        seconds = work_units * 1.05e-7
    else:
        seconds = work_units * 3.0e-8

    method_factor = {
        "tstat": 0.75,
        "bh_fdr": 0.85,
        "nbs": 1.35,
        "tfnbs": 2.4,
        "ni_tfnbs": 3.0,
        "fbc_tfnbs": 3.2,
        "cnbs": 2.2,
    }.get(method, 2.0)
    seconds *= method_factor

    if use_mp:
        import os
        cores = os.cpu_count() or 1
        # Permutation work parallelizes, but Streamlit/process startup and
        # memory movement make near-linear core scaling unrealistic.
        speedup = min(3.0, max(1.0, cores ** 0.45))
        seconds = seconds / speedup + 20.0

    if run_sensitivity:
        seconds *= 1.75

    lower = seconds * 0.6
    upper = seconds * 1.8
    return f"{_format_runtime(lower)} - {_format_runtime(upper)}"


MOTION_QC_WIDGET = "design:motion_qc_sidecar"
MOTION_QC_FD_WIDGET = "design:motion_qc_fd_column"


def _motion_qc_fd_candidates(pheno_df):
    """Numeric phenotype columns that can carry mean framewise displacement."""
    from conninfpy.interpret.motion_qc import FD_COLUMN_CANDIDATES

    out = []
    columns = getattr(pheno_df, "columns", None)
    for col in ([] if columns is None else list(columns)):
        if not pd.api.types.is_numeric_dtype(pheno_df[col]):
            continue
        name = str(col)
        if name in FD_COLUMN_CANDIDATES or any(tok in name.lower() for tok in ("motion", "fd", "framewise")):
            out.append(name)
    return out


def _motion_qc_fd_values(pheno_df, column):
    """One FD value per phenotype row, NaN where the column is not numeric."""
    return pd.to_numeric(pheno_df[column], errors="coerce").to_numpy(dtype=np.float64)


def _motion_qc_subject_ids(pheno_df, explicit=None):
    """Subject IDs in row order, only from an explicitly named/recognised column."""
    if pheno_df is None:
        return None
    column = explicit
    if column is None:
        column = next(
            (c for c in ("subject_id", "subject", "sub_id", "participant_id") if c in pheno_df.columns),
            None,
        )
    if column is None or column not in pheno_df.columns:
        return None
    return list(pheno_df[column].to_numpy(dtype=object))


def _motion_qc_preview(spec, test_type, Y, group1, group2, *, atlas=None, scale=None):
    """Compute the descriptive side-car BEFORE the inference thread starts."""
    from conninfpy.interpret.motion_qc import motion_qc_fc, motion_qc_fc_paired

    common = dict(
        pheno=spec.get("pheno"),
        fd_units=spec.get("fd_units", "mm"),
        fd_source_name=spec.get("fd_source_name"),
        scale=scale,
        scale_source="loaded data kind (native scale)",
        atlas=atlas,
        input_stage="native input before inference (pre-launch preview)",
    )
    if test_type == "paired" and group1 is not None and group2 is not None:
        return motion_qc_fc_paired(
            group1, group2,
            fd_group1=spec.get("fd_group1"),
            fd_group2=spec.get("fd_group2"),
            subject_ids=spec.get("subject_ids"),
            pool=spec.get("pool", True),
            condition_a=spec.get("condition_a", "A"),
            condition_b=spec.get("condition_b", "B"),
            **common,
        )
    if test_type == "two-sample" and group2 is not None:
        data = np.concatenate([group1, group2], axis=0)
    else:
        data = Y if Y is not None else group1
    return motion_qc_fc(
        data,
        fd=spec.get("fd"),
        subject_ids=spec.get("subject_ids"),
        condition_labels=spec.get("condition_labels"),
        condition=spec.get("condition"),
        index_values=spec.get("index_values"),
        **common,
    )


class PairedDesignError(ValueError):
    """The two conditions of a paired contrast are not a one-to-one subject match."""


def _short_list(values, limit=8):
    """A short, readable enumeration of values for error messages."""
    values = list(values)
    items = [str(v) for v in values[:limit]]
    suffix = ", ..." if len(values) > limit else ""
    return ", ".join(items) + suffix


def _blank_subject_id_mask(series):
    """True where a subject ID is missing or empty (never filled in or guessed)."""
    text = series.map(lambda v: "" if v is None else str(v).strip())
    return text.isin(("", "nan", "NaN", "None", "<NA>", "NaT"))


def _paired_design_violations(
    pheno_df, condition_col, subject_col, baseline_val, target_val
):
    """Every reason the two conditions are not a strict one-to-one subject match.

    Nothing is repaired here: the launch and the pre-launch preview both call
    this so the reported paired n is the analysed paired n.
    """
    problems = []
    for column, label in ((condition_col, "condition"), (subject_col, "subject")):
        if column not in pheno_df.columns:
            return [f"the {label} column {column!r} is not in the phenotype table"]
    frames = {}
    for value in (baseline_val, target_val):
        frame = pheno_df[pheno_df[condition_col] == value]
        label = str(value)
        frames[label] = frame
        if frame.empty:
            problems.append(f"condition {label!r} has no rows")
            continue
        blanks = _blank_subject_id_mask(frame[subject_col])
        if bool(blanks.any()):
            problems.append(
                f"condition {label!r} has {int(blanks.sum())} row(s) with an empty subject ID"
            )
        ids = frame.loc[~blanks, subject_col].astype(str)
        duplicates = sorted(set(ids[ids.duplicated(keep=False)]))
        if duplicates:
            problems.append(
                f"condition {label!r} has duplicate subject IDs ({_short_list(duplicates)})"
            )
    if problems:
        return problems
    a_ids = frames[str(baseline_val)][subject_col].astype(str).tolist()
    b_ids = frames[str(target_val)][subject_col].astype(str).tolist()
    b_set, a_set = set(b_ids), set(a_ids)
    only_a = [s for s in a_ids if s not in b_set]
    only_b = [s for s in b_ids if s not in a_set]
    if only_a:
        problems.append(
            f"subject(s) measured only in {str(baseline_val)!r}: {_short_list(only_a)}"
        )
    if only_b:
        problems.append(
            f"subject(s) measured only in {str(target_val)!r}: {_short_list(only_b)}"
        )
    if not problems and len(a_ids) != len(b_ids):
        problems.append(
            f"the two conditions have different numbers of rows ({len(a_ids)} vs {len(b_ids)})"
        )
    return problems


def _edge_mask_metadata(mask, source_name=None):
    """Facts of a validated tested-family mask; the array itself never enters run_plan.

    Raises ``ValueError`` for anything that is not a non-empty square 2-D array,
    so a malformed stored/uploaded mask is reported instead of raising an
    ``IndexError`` deep in a caption or the run-plan table.
    """
    m = np.asarray(mask)
    if m.ndim != 2 or int(m.shape[0]) != int(m.shape[1]) or int(m.shape[0]) == 0:
        shape = tuple(int(s) for s in m.shape)
        raise ValueError(
            "an edge family mask must be a square 2-D (ROI x ROI) array; "
            f"got shape {shape}"
        )
    m = m.astype(bool)
    return {
        "purpose": "edge_family_mask",
        "sha256": hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest(),
        "shape": [int(m.shape[0]), int(m.shape[1])],
        "n_nodes": int(m.shape[0]),
        "eligible_edges": int(np.triu(m, 1).sum()),
        "source_filename": None if source_name is None else str(source_name),
    }


def _parse_float_list(text):
    """Parse a comma-separated float list; returns ``(values, error)``."""
    parts = [p.strip() for p in str(text or "").replace(";", ",").split(",")]
    parts = [p for p in parts if p]
    if not parts:
        return [], "enter at least one value"
    values = []
    for part in parts:
        try:
            values.append(float(part))
        except (TypeError, ValueError):
            return [], f"{part!r} is not a number"
    return values, None


def _validate_eh_grid(e_values, h_values, e_bounds, h_bounds):
    """Grid validation mirroring the scalar widget ranges and the engine's pairing."""
    errors = []
    if len(e_values) != len(h_values):
        errors.append(
            f"E and H lists must have the same length (E={len(e_values)}, H={len(h_values)})"
        )
    for name, values, (low, high) in (("E", e_values, e_bounds), ("H", h_values, h_bounds)):
        out = [v for v in values if not (low <= v <= high)]
        if out:
            errors.append(f"{name} values must lie within {low:g}-{high:g}; got {_short_list(out)}")
    return errors


def _resolve_primary_cell(result, primary_cell):
    """Resolve the declared primary (E, H) cell to the result's grid index.

    The cell was declared before the run. When the result carries its own
    ``e_grid``/``h_grid`` the declaration must name EXACTLY ONE cell of that
    grid: a cell that is absent, ambiguous (two identical (E, H) cells) or
    contradicted by the recorded index raises ``ValueError`` instead of
    silently reporting a different cell. Without a grid the declaration cannot
    be honoured at all and also raises.
    """
    if not primary_cell:
        return None, None
    record = dict(primary_cell)
    if not bool(getattr(result, "is_grid", False)):
        raise ValueError(
            "a primary (E, H) cell was declared before the run, but the completed "
            "result carries no (E, H) parameter grid; the declared primary cell "
            "cannot be reported"
        )
    e_grid = getattr(result, "e_grid", None)
    h_grid = getattr(result, "h_grid", None)
    if e_grid is None or h_grid is None or len(e_grid) != len(h_grid) or len(e_grid) == 0:
        raise ValueError(
            "the completed result carries an (E, H) grid but not its E/H axis labels; "
            "the declared primary cell cannot be resolved against it"
        )
    e_decl, h_decl = record.get("e"), record.get("h")
    if e_decl is None or h_decl is None:
        raise ValueError(
            "the run plan declares a primary cell without its (E, H) coordinates; "
            "the cell cannot be verified against the completed grid"
        )
    e_decl, h_decl = float(e_decl), float(h_decl)
    matches = [
        k for k in range(len(e_grid))
        if np.isclose(float(e_grid[k]), e_decl) and np.isclose(float(h_grid[k]), h_decl)
    ]
    if not matches:
        raise ValueError(
            f"the declared primary cell E={e_decl:g}, H={h_decl:g} is not a cell of the "
            f"completed (E, H) grid (E={[float(x) for x in e_grid]}, "
            f"H={[float(x) for x in h_grid]}); no cell can be reported as primary"
        )
    if len(matches) > 1:
        raise ValueError(
            f"the declared primary cell E={e_decl:g}, H={h_decl:g} matches {len(matches)} "
            "cells of the completed grid; the declaration is ambiguous"
        )
    idx = matches[0]
    declared_idx = record.get("param_idx")
    if declared_idx is not None:
        try:
            declared_idx = int(declared_idx)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"the recorded primary grid index {record.get('param_idx')!r} is not an integer"
            ) from exc
        if declared_idx != idx:
            raise ValueError(
                f"the run plan records primary grid index {declared_idx}, but the declared "
                f"cell E={e_decl:g}, H={h_decl:g} is index {idx}; the declaration contradicts "
                "itself"
            )
    record["param_idx"] = int(idx)
    record["resolved_from"] = "result_e_h_grid"
    return int(idx), record


def _build_design_arrays(
    Y,
    pheno_df,
    *,
    test_type,
    question_choice,
    group_col=None,
    ref_group=None,
    target_group=None,
    interest_var=None,
    confound_vars=None,
    site_col=None,
    condition_col=None,
    subject_col=None,
    baseline_val=None,
    target_val=None,
    paired_confound_cols=None,
    require_paired_bijection=False,
):
    """Slice connectivity + phenotype exactly as the launch does (no widgets).

    Shared by the launch handler and the pre-launch diagnostic preview so the
    side-car always describes the arrays that will actually be analysed: the
    same NaN filtering, the same group/level selection, condition A/B rows in
    condition A's order and ``group1`` followed by ``group2`` for the
    two-sample path. It does not run or alter any inference.

    Paired contrasts: with ``require_paired_bijection`` (the launch and the
    pre-launch preview always pass it) the two conditions must be a strict
    one-to-one subject match. Condition A (baseline) rows keep phenotype
    order, condition B is matched by subject ID into the same order, and any
    mismatch raises :class:`PairedDesignError` naming the subjects — no
    sorting, no intersection and no first-duplicate pick. Without the flag the
    historical permissive slicing (sorted intersection) is kept for direct
    callers. ``paired_confound_cols`` builds the condition-specific confound
    matrices in the same row order as ``group1``/``group2``; the difference
    ``B - A`` is computed package-side, never here.
    """
    confound_vars = list(confound_vars or [])
    paired_confound_cols = list(paired_confound_cols or [])
    index_before_filter = list(pheno_df.index)
    req_cols = []
    if test_type == "glm":
        if question_choice == "Group Difference":
            req_cols = [group_col] + confound_vars
        else:
            req_cols = [interest_var] + confound_vars
    elif test_type == "paired":
        req_cols = [condition_col, subject_col]
    elif test_type == "two-sample":
        req_cols = [group_col]
    if site_col:
        req_cols.append(site_col)
    req_cols = [c for c in req_cols if c in pheno_df.columns]

    n_dropped = 0
    if req_cols:
        valid_mask = pheno_df[req_cols].notna().all(axis=1)
        n_dropped = int(len(pheno_df) - valid_mask.sum())
        visible_index = [index_before_filter[k] for k, ok in enumerate(valid_mask.to_numpy()) if ok]
        Y = Y[valid_mask.to_numpy()]
        pheno_df = pheno_df.loc[valid_mask].reset_index(drop=True)
    else:
        visible_index = list(pheno_df.index)

    # Condition-specific confound columns: a NaN in either condition's value
    # excludes that subject's pair (both rows) before the run — a pre-run
    # exclusion reported to the user, never a silent half-pair drop.
    n_pairs_dropped_confound = 0
    if test_type == "paired" and paired_confound_cols and subject_col in pheno_df.columns:
        present_cols = [c for c in paired_confound_cols if c in pheno_df.columns]
        if present_cols:
            bad_rows = pheno_df[present_cols].isna().any(axis=1)
            if bool(bad_rows.any()):
                bad_subjects = set(pheno_df.loc[bad_rows, subject_col].tolist())
                keep_mask = ~pheno_df[subject_col].isin(bad_subjects).to_numpy()
                n_pairs_dropped_confound = len(bad_subjects)
                visible_index = [visible_index[k] for k, ok in enumerate(keep_mask) if ok]
                Y = Y[keep_mask]
                pheno_df = pheno_df.loc[keep_mask].reset_index(drop=True)

    interest = None
    confounds = None
    confounds_group1 = None
    confounds_group2 = None
    ids_group1 = None
    ids_group2 = None
    group1 = None
    group2 = None
    sites = list(pheno_df[site_col].values) if site_col else None
    analysis_df = None
    index_values = None
    idx_baseline = None
    idx_target = None
    paired_subjects = None

    if test_type == "glm":
        if question_choice == "Group Difference":
            group_mask = pheno_df[group_col].isin([ref_group, target_group])
            Y = Y[group_mask.to_numpy()]
            pheno_df_filtered = pheno_df.loc[group_mask].reset_index(drop=True)
            if site_col:
                sites = list(pheno_df_filtered[site_col].values)
            interest = (pheno_df_filtered[group_col] == target_group).values.astype(np.float64)
            if confound_vars:
                confounds = pheno_df_filtered[confound_vars].values.astype(np.float64)
            analysis_df = pheno_df_filtered
            index_values = [
                visible_index[k] for k, keep in enumerate(group_mask.to_numpy()) if keep
            ]
        else:
            interest = pheno_df[interest_var].values.astype(np.float64)
            if confound_vars:
                confounds = pheno_df[confound_vars].values.astype(np.float64)
            analysis_df = pheno_df
            index_values = visible_index

    elif test_type == "paired":
        df_baseline = pheno_df[pheno_df[condition_col] == baseline_val]
        df_target = pheno_df[pheno_df[condition_col] == target_val]
        if require_paired_bijection:
            problems = _paired_design_violations(
                pheno_df, condition_col, subject_col, baseline_val, target_val
            )
            if problems:
                raise PairedDesignError(
                    "Paired design must be a one-to-one subject match between the two "
                    "conditions; nothing is dropped, re-sorted or matched by row "
                    "position. " + " | ".join(problems)
                )
            # Condition A keeps phenotype order; condition B follows it by ID.
            idx_baseline = [int(i) for i in df_baseline.index]
            target_by_subject = dict(
                zip(df_target[subject_col].astype(str), df_target.index, strict=True)
            )
            idx_target = [
                int(target_by_subject[str(s)]) for s in df_baseline[subject_col].astype(str)
            ]
            paired_subjects = list(df_baseline[subject_col])
        else:
            common_subjects = sorted(
                list(set(df_baseline[subject_col]).intersection(set(df_target[subject_col])))
            )
            idx_baseline = [df_baseline[df_baseline[subject_col] == s].index[0] for s in common_subjects]
            idx_target = [df_target[df_target[subject_col] == s].index[0] for s in common_subjects]
            paired_subjects = common_subjects
        group1 = Y[idx_baseline]
        group2 = Y[idx_target]
        if paired_confound_cols:
            # Same row order as group1/group2; the B - A difference stays package-side.
            confounds_group1 = pheno_df.loc[idx_baseline, paired_confound_cols].to_numpy(
                dtype=np.float64
            )
            confounds_group2 = pheno_df.loc[idx_target, paired_confound_cols].to_numpy(
                dtype=np.float64
            )
        ids_group1 = list(paired_subjects)
        # group2 is in condition A's row order, so its alignment IDs are the same.
        ids_group2 = list(paired_subjects)
        if site_col:
            baseline_sites = pheno_df.loc[idx_baseline, site_col].astype(str).tolist()
            target_sites = pheno_df.loc[idx_target, site_col].astype(str).tolist()
            mismatched_sites = [
                subject
                for subject, baseline_site, target_site in zip(
                    paired_subjects, baseline_sites, target_sites, strict=True
                )
                if baseline_site != target_site
            ]
            if mismatched_sites:
                raise ValueError(
                    "Paired site handling requires one stable site per subject. "
                    "Site labels differ between conditions for: "
                    + ", ".join(map(str, mismatched_sites[:5]))
                    + ("..." if len(mismatched_sites) > 5 else "")
                )
            # One site label per paired subject, in the same order as group1/group2.
            sites = baseline_sites

    elif test_type == "two-sample":
        g1_mask = pheno_df[group_col] == ref_group
        g2_mask = pheno_df[group_col] == target_group
        group1 = Y[g1_mask.to_numpy()]
        group2 = Y[g2_mask.to_numpy()]
        analysis_df = pd.concat([pheno_df.loc[g1_mask], pheno_df.loc[g2_mask]]).reset_index(drop=True)
        index_values = (
            [visible_index[k] for k, keep in enumerate(g1_mask.to_numpy()) if keep]
            + [visible_index[k] for k, keep in enumerate(g2_mask.to_numpy()) if keep]
        )
        if site_col:
            sites = (
                list(pheno_df.loc[g1_mask, site_col].values)
                + list(pheno_df.loc[g2_mask, site_col].values)
            )

    return {
        "Y": Y,
        "pheno_filtered": pheno_df,
        "interest": interest,
        "confounds": confounds,
        "group1": group1,
        "group2": group2,
        "sites": sites,
        "analysis_df": analysis_df,
        "index_values": index_values,
        "n_dropped": n_dropped,
        "idx_baseline": idx_baseline,
        "idx_target": idx_target,
        "paired_subjects": paired_subjects,
        "ids_group1": ids_group1,
        "ids_group2": ids_group2,
        "confounds_group1": confounds_group1,
        "confounds_group2": confounds_group2,
        "condition_confound_cols": list(paired_confound_cols) if confounds_group1 is not None else [],
        "n_pairs_dropped_confound": n_pairs_dropped_confound,
    }


def _motion_qc_spec_from_arrays(
    arrays,
    *,
    test_type,
    question_choice,
    fd_col,
    subject_col,
    group_col=None,
    ref_group=None,
    target_group=None,
    baseline_val=None,
    target_val=None,
):
    """The descriptive side-car spec for the exact arrays the analysis uses."""
    pheno_filtered = arrays["pheno_filtered"]
    spec = {
        "pheno": pheno_filtered,
        "fd_units": "mm",
        "pool": True,
        "fd_source_name": fd_col,
    }
    if test_type == "paired":
        if fd_col is not None:
            fd_all = _motion_qc_fd_values(pheno_filtered, fd_col)
            spec["fd_group1"] = fd_all[np.asarray(arrays["idx_baseline"], dtype=int)]
            spec["fd_group2"] = fd_all[np.asarray(arrays["idx_target"], dtype=int)]
        spec["subject_ids"] = list(arrays["paired_subjects"])
        spec["condition_a"] = str(baseline_val)
        spec["condition_b"] = str(target_val)
        return spec

    frame = arrays["analysis_df"]
    if fd_col is not None:
        spec["fd"] = _motion_qc_fd_values(frame, fd_col)
    ids = _motion_qc_subject_ids(frame, subject_col)
    if ids is not None:
        spec["subject_ids"] = ids
    if arrays["index_values"] is not None:
        spec["index_values"] = list(arrays["index_values"])
    if test_type == "two-sample" and group_col is not None:
        # group1 rows then group2 rows, exactly the concatenation order of the
        # analysed arrays; the labels are not inferred from the FD vector.
        spec["condition_labels"] = (
            [str(ref_group)] * int(arrays["group1"].shape[0])
            + [str(target_group)] * int(arrays["group2"].shape[0])
        )
    elif test_type == "glm" and question_choice == "Group Difference" and group_col in frame.columns:
        spec["condition_labels"] = [str(v) for v in frame[group_col].to_numpy()]
    return spec


def _motion_qc_preview_key(*parts):
    """Stable, comparable signature for the cached pre-launch preview."""
    return tuple("" if p is None else str(p) for p in parts)


def _run_inference_background(
    task,
    Y, interest, confounds, group1, group2, test_type, sites, harmonization_choice,
    operator_choice, n_perms, seed_val, use_mp, acceleration_choice, op_kwargs,
    run_sensitivity, comp_method, comp_kwargs, sc_net_labels, use_sc_prior, atlas,
    annotation_atlas, alpha, question_choice, loaded_settings_hash, recipe_choice,
    effective_recipe_choice, group_col, ref_group, target_group, interest_var,
    subject_col, condition_col, baseline_val, target_val, confound_vars, site_col,
    active_atlas_signature, data_kind, tested_tail=None, var_equal=None,
    preprocessing=None, fisher_history=None, roi_indices=None, motion_qc=None,
    ids_group1=None, ids_group2=None, confounds_group1=None, confounds_group2=None,
    missing_policy="raise", min_coverage=0.8, edge_mask_plan=None,
    primary_cell=None, design_facts=None, n_processes=None,
):
    """Worker thread body: run the inference and record status.

    The data are analysed on the scale they were loaded with: raw
    correlations stay correlations (``r_to_z=False``); Fisher z is applied
    only by the explicit ingestion option or the Design-step button.
    ``tested_tail`` (``'positive'`` / ``'negative'``) is the prespecified
    one-sided hypothesis chosen in the design step: it is declared to
    ``analyze()`` *before* the permutation run, which uses per-tail nulls
    and marks the restriction ``prespecified`` in provenance; the other
    direction is reported as not tested. ``None`` is the two-sided default
    (one joint family; the single alpha covers both directions).
    ``var_equal`` (two-sample only) chooses Student's (True) or Welch's
    (False) t in the two-sample permutation test.

    ``roi_indices`` is the ROI subset the caller selected before subsetting
    the arrays; it is recorded as a launch fact (metadata only). The run
    plan captures the actual launch arguments of this execution — started
    time, resolved acceleration, multiprocessing, the operator kwargs
    actually passed (including the network-label vector used by
    network-informed methods) and the enhancement backend — so exports can
    report them without rerunning anything.

    ``ids_group1``/``ids_group2`` and ``confounds_group1``/``confounds_group2``
    are the paired design's subject IDs (condition A order) and its
    condition-specific confound rows; the ``B - A`` difference is computed by
    ``analyze()``, never here. ``missing_policy``/``min_coverage`` are the
    executed missing-connectivity policy. ``edge_mask_plan`` is the metadata
    of the validated tested-family mask (the array travels in ``op_kwargs``).
    ``primary_cell`` is the (E, H) cell declared before the run; on a grid
    result the completion table is the declared cell, not cell 0.
    """
    from datetime import datetime, timezone

    # Launch facts with defined fallbacks: the engine default is complete-case.
    missing_policy = "raise" if missing_policy in (None, "") else str(missing_policy)
    min_coverage = 0.8 if min_coverage is None else float(min_coverage)

    started_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Local import so the worker is self-contained when loaded through the
    # AST helper used by the app tests (module-level names are not visible).
    from conninfpy import InferenceCancelled, ProgressSession

    class _StaleJob(Exception):
        """This job was superseded; its payload must never be published."""

    generation = getattr(task, "generation", 0)
    # Parent-side only: the callback records progress on the task object and
    # the cancel predicate is evaluated here, never pickled into a worker.
    # Both are looked up defensively so a bare task-like object (tests, older
    # restored state) still runs without progress or cancellation.
    _progress_cb = getattr(task, "_on_progress", None)
    _cancel_event = getattr(task, "cancel_event", None)

    def _cancel_requested():
        return _cancel_event is not None and _cancel_event.is_set()

    def _resource_plan_facts(use_mp_flag, workers_requested, n_planned):
        """Requested vs engine-resolved worker facts (honest unknowns)."""
        try:
            from conninfpy.stats._workers import describe_worker_policy

            return describe_worker_policy(
                use_mp=bool(use_mp_flag),
                n_processes=workers_requested,
                n_permutations=n_planned,
            )
        except Exception as exc:  # pragma: no cover - defensive
            return {"request_error": f"{type(exc).__name__}: {exc}"}

    def _stale() -> bool:
        """True when this worker no longer owns the task state."""
        return getattr(task, "generation", generation) != generation

    def _write(attr, value):
        """Set a task attribute only for the generation captured at launch.

        Every mutation of task state goes through here (or through an explicit
        ``_stale()`` check) so a superseded worker can never overwrite the
        newer generation's status, result, run plan or progress.
        """
        if not _stale():
            setattr(task, attr, value)

    def _record_progress(done, total):
        if _stale():
            return  # a superseded loop reports nothing to the new generation
        if _progress_cb is not None:
            _progress_cb(done, total)
        stage = session.stage
        if stage is not None:
            _write("progress_stage", stage)

    session = ProgressSession(
        callback=_record_progress if _progress_cb is not None else None,
        cancel=_cancel_requested,
    )

    def _ensure_current():
        """Stop before publishing anything if this job was cancelled/superseded."""
        if _cancel_requested():
            raise InferenceCancelled("cancelled at a permutation chunk boundary")
        if getattr(task, "generation", generation) != generation:
            raise _StaleJob("superseded by a newer inference run")

    try:
        input_kind = {"correlation": "r", "fisher_z": "z"}.get(data_kind)
        # Only the two-sample t-test has the choice; analyze() rejects it elsewhere.
        variance_kwargs = (
            {"var_equal": bool(var_equal)}
            if test_type == "two-sample" and var_equal is not None
            else {}
        )
        t_statistic = (
            ("student" if var_equal else "welch") if variance_kwargs
            else ("glm" if test_type == "glm" else None)
        )
        _write(
            "progress_message",
            f"Executing primary method ({operator_choice.upper()}) permutation loops...",
        )
        from conninfpy import analyze
        from conninfpy.defaults import (
            DEFAULT_ACCELERATION,
            DEFAULT_EXTENT_EXPONENT,
            DEFAULT_HEIGHT_EXPONENT,
            DEFAULT_MIN_CLUSTER_SIZE,
            DEFAULT_NBS_STAT,
            DEFAULT_NBS_THRESHOLD,
            DEFAULT_N_PERMUTATIONS,
            DEFAULT_N_THRESHOLDS_PERMUTATION,
            DEFAULT_START_THRESHOLD,
        )
        effective_n_perms = DEFAULT_N_PERMUTATIONS if n_perms is None else n_perms
        if run_sensitivity and comp_method and effective_n_perms:
            # Announce the second permutation loop before the first one runs,
            # so the reported total is exact from the first callback.
            session.expect(
                int(effective_n_perms),
                f"Sensitivity companion ({str(comp_method).upper()}) planned",
            )
        effective_acceleration = (
            DEFAULT_ACCELERATION
            if acceleration_choice in (None, "none")
            else acceleration_choice
        )
        primary_run_kwargs = dict(op_kwargs or {})
        if operator_choice in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
            primary_run_kwargs.setdefault("e", DEFAULT_EXTENT_EXPONENT)
            primary_run_kwargs.setdefault("h", DEFAULT_HEIGHT_EXPONENT)
            primary_run_kwargs.setdefault("n", DEFAULT_N_THRESHOLDS_PERMUTATION)
            primary_run_kwargs.setdefault("start_thres", DEFAULT_START_THRESHOLD)
            if operator_choice == "fbc_tfnbs":
                primary_run_kwargs.setdefault("min_cluster_size", DEFAULT_MIN_CLUSTER_SIZE)
        elif operator_choice == "nbs":
            primary_run_kwargs.setdefault("threshold", DEFAULT_NBS_THRESHOLD)
            primary_run_kwargs.setdefault("nbs_stat", DEFAULT_NBS_STAT)
        if operator_choice in ("ni_tfnbs", "fbc_tfnbs", "cnbs") and "net_labels" not in primary_run_kwargs:
            if use_sc_prior and sc_net_labels is not None:
                primary_run_kwargs["net_labels"] = sc_net_labels
            elif atlas is not None:
                primary_run_kwargs["net_labels"] = atlas.network_index()
        # The actual network labels used by this run, captured from the
        # arguments that are about to be passed (never recomputed at export
        # time and never replaced by the current UI selection).
        used_net_labels = primary_run_kwargs.get("net_labels")
        net_labels_capture = None
        if used_net_labels is not None:
            label_values = used_net_labels.tolist() if hasattr(used_net_labels, "tolist") else used_net_labels
            net_labels_capture = {
                "source": "sc_prior" if (use_sc_prior and sc_net_labels is not None) else "atlas_networks",
                "labels": [int(x) for x in label_values],
            }
        res = analyze(
            Y=Y if test_type == "glm" else None,
            interest=interest,
            confounds=confounds,
            group1=group1,
            group2=group2,
            test_type=test_type,
            sites=sites,
            harmonize=harmonization_choice,
            input=input_kind,
            atlas=atlas,
            r_to_z=False,
            method=operator_choice,
            n_permutations=effective_n_perms,
            rng=seed_val,
            verbose=False,
            use_mp=use_mp,
            tested_tail=tested_tail,
            acceleration=effective_acceleration,
            preprocessing=preprocessing,
            fisher_history=fisher_history if input_kind == "z" else None,
            motion_qc=motion_qc,
            ids_group1=ids_group1,
            ids_group2=ids_group2,
            confounds_group1=confounds_group1,
            confounds_group2=confounds_group2,
            missing=missing_policy,
            min_coverage=min_coverage,
            progress=session,
            cancel=_cancel_requested,
            n_processes=n_processes,
            **variance_kwargs,
            **primary_run_kwargs
        )
        _ensure_current()
        # ``analyze`` returns an AnalyzeResult wrapper; the grid facts and the
        # p-value maps live on the wrapped inference result.
        primary_inner = getattr(res, "inference", res)
        primary_idx, primary_record = (
            _resolve_primary_cell(primary_inner, primary_cell) if primary_cell else (None, None)
        )
        if getattr(primary_inner, "is_grid", False) and primary_idx is None:
            raise ValueError(
                "the analysis returned an (E, H) grid but no primary cell was declared "
                "before the run; a grid cell must be declared to report a completion table"
            )
        edges = res.significant_edges(
            atlas=annotation_atlas,
            alpha=alpha,
            **({"param_idx": primary_idx}
               if getattr(primary_inner, "is_grid", False) else {}),
        )
        
        comp_res = None
        comp_edges = None
        if run_sensitivity and comp_method:
            _write(
                "progress_message",
                f"Executing sensitivity companion ({comp_method.upper()}) permutation loops...",
            )
            comp_run_kwargs = dict(comp_kwargs or {})
            if comp_method in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
                comp_run_kwargs.setdefault("e", DEFAULT_EXTENT_EXPONENT)
                comp_run_kwargs.setdefault("h", DEFAULT_HEIGHT_EXPONENT)
                comp_run_kwargs.setdefault("n", DEFAULT_N_THRESHOLDS_PERMUTATION)
                comp_run_kwargs.setdefault("start_thres", DEFAULT_START_THRESHOLD)
                if comp_method == "fbc_tfnbs":
                    comp_run_kwargs.setdefault("min_cluster_size", DEFAULT_MIN_CLUSTER_SIZE)
                if comp_method in ("ni_tfnbs", "fbc_tfnbs") and "net_labels" not in comp_run_kwargs:
                    if use_sc_prior and sc_net_labels is not None:
                        comp_run_kwargs["net_labels"] = sc_net_labels
                    elif atlas is not None:
                        comp_run_kwargs["net_labels"] = atlas.network_index()
            elif comp_method == "cnbs" and "net_labels" not in comp_run_kwargs:
                if use_sc_prior and sc_net_labels is not None:
                    comp_run_kwargs["net_labels"] = sc_net_labels
                elif atlas is not None:
                    comp_run_kwargs["net_labels"] = atlas.network_index()
            elif comp_method == "nbs":
                comp_run_kwargs.setdefault("threshold", DEFAULT_NBS_THRESHOLD)
                comp_run_kwargs.setdefault("nbs_stat", DEFAULT_NBS_STAT)
                
            comp_res = analyze(
                Y=Y if test_type == "glm" else None,
                interest=interest,
                confounds=confounds,
                group1=group1,
                group2=group2,
                test_type=test_type,
                sites=sites,
                harmonize=harmonization_choice,
                input=input_kind,
                atlas=atlas,
                r_to_z=False,
                method=comp_method,
                n_permutations=effective_n_perms,
                rng=seed_val,
                verbose=False,
                use_mp=use_mp,
                tested_tail=tested_tail,
                acceleration=effective_acceleration,
                preprocessing=preprocessing,
                fisher_history=fisher_history if input_kind == "z" else None,
                progress=session,
                cancel=_cancel_requested,
                n_processes=n_processes,
                **variance_kwargs,
                **comp_run_kwargs
            )
            _ensure_current()
            comp_edges = comp_res.significant_edges(
                atlas=annotation_atlas,
                alpha=alpha,
                **({"param_idx": 0}
                   if getattr(getattr(comp_res, "inference", comp_res), "is_grid", False)
                   else {}),
            )
            
        session.finalize()
        _ensure_current()
        _write("result", res)
        _write("edges", edges)
        _write("comp_result", comp_res)
        _write("comp_edges", comp_edges)
        
        run_plan = {
            "question_type": question_choice,
            "alpha": alpha,
            "loaded_settings_hash": loaded_settings_hash,
            "design_family": test_type,
            "method": operator_choice,
            "n_permutations": effective_n_perms,
            "site_recipe": recipe_choice,
            "effective_site_recipe": effective_recipe_choice,
            "harmonize": harmonization_choice,
            "group_col": group_col,
            "reference_group": ref_group,
            "target_group": target_group,
            "interest_var": interest_var,
            "subject_col": subject_col,
            "condition_col": condition_col,
            "baseline_condition": baseline_val,
            "target_condition": target_val,
            "confound_vars": confound_vars,
            "site_col": site_col,
            "active_atlas_signature": active_atlas_signature,
            "data_kind": data_kind,
            "input": input_kind,
            # The scale the inference ran on: the loaded one, never converted here.
            "analysis_scale": {"r": "correlation", "z": "fisher_z"}.get(input_kind),
            "preprocessing": preprocessing,
            # NETSTAT-28: descriptive side-car opted in before this run (the
            # computed diagnostic itself rides on the result, not here).
            "motion_qc_enabled": motion_qc is not None,
            # Upstream Fisher transforms captured at load/button time (the
            # full record — applied here + upstream — lives on the result and
            # its provenance/exports).
            "fisher_history": fisher_history,
            "fisher": getattr(res, "fisher", None),
            "tail_policy": f"one-sided-{tested_tail}" if tested_tail else "two-sided",
            "tested_tail": tested_tail,
            "tail_selection": "prespecified" if tested_tail else None,
            "two_tailed": tested_tail is None,
            # 'student' / 'welch' (two-sample test), 'glm' (pooled residual variance).
            "t_statistic": t_statistic,
            "seed": seed_val,
            "method_parameters": _method_plan_parameters(operator_choice, primary_run_kwargs),
            "companion_method": comp_method if run_sensitivity else None,
            "companion_method_parameters": (
                _method_plan_parameters(comp_method, comp_run_kwargs)
                if run_sensitivity and comp_method else {}
            ),
            # ---- actual launch facts of this execution (metadata only) ----
            "started_at": started_at_utc,
            "wall_time_s": getattr(getattr(res, "inference", res), "wall_time_s", None),
            "use_mp": bool(use_mp),
            # NETSTAT-27 resource facts: requested vs engine-resolved workers.
            # The BLAS library and which enhancement backend ran are not
            # measured, so they stay explicitly unknown.
            "n_processes_requested": n_processes,
            "resource_plan": _resource_plan_facts(use_mp, n_processes, effective_n_perms),
            "progress_final": session.snapshot(),
            "generation": generation,
            "acceleration": effective_acceleration,
            "var_equal": var_equal,
            # The executed missing-connectivity policy and its coverage floor;
            # missing design fields are excluded earlier and never appear here.
            "missing_policy": missing_policy,
            "min_coverage": (
                float(min_coverage) if missing_policy == "available_case" else None
            ),
            # Tested-family mask metadata of this run (never the array).
            "edge_mask": edge_mask_plan,
            # Declared-before-the-run primary (E, H) cell of a sensitivity grid.
            "primary_cell": primary_record,
            "r_to_z": False,
            "roi_indices": list(roi_indices) if roi_indices is not None else None,
            "net_labels": net_labels_capture,
            "operator_kwargs": {
                key: (value.tolist() if hasattr(value, "tolist") else value)
                for key, value in primary_run_kwargs.items()
                if key != "edge_mask"  # recorded as metadata (sha256), not as an array
            },
            # Installation fact only: whether the numba module was present in
            # the run environment. Which enhancement backend actually
            # executed is not recorded by the kernels (no runtime dispatcher
            # metadata exists), so it is never guessed: methods without
            # enhancement kernels are marked not-applicable, everything else
            # stays unknown until a genuine runtime record exists.
            "numba_module_found": (
                __import__("importlib.util", fromlist=["util"]).find_spec("numba") is not None
            ),
            "enhancement_backend": (
                "not-applicable"
                if str(operator_choice).lower() in ("tstat", "bonferroni", "bh_fdr", "bh_fdr_perm", "nbs")
                else None
            ),
            "package_version": __import__("conninfpy").__version__,
            "python_version": __import__("platform").python_version(),
        }
        if isinstance(design_facts, dict):
            # Launch facts of the sliced design (paired alignment, pre-run
            # exclusions); never inferred later from the current widgets.
            run_plan.update(
                {str(k): v for k, v in design_facts.items() if str(k) not in run_plan}
            )
        if primary_record is not None:
            run_plan["primary_cell"] = primary_record
        _write("run_plan", run_plan)
        _write("finished_generation", generation)
        _write("status", "success")
        _write("progress_message", "✅ Completed!")
    except (InferenceCancelled, _StaleJob) as exc:
        # Nothing computed from an incomplete null distribution may survive.
        session.finalize()
        if _stale():
            # Superseded: a newer generation owns this task now. Drop the
            # payload silently instead of writing over its state.
            return
        for attr in ("result", "edges", "comp_result", "comp_edges", "run_plan"):
            _write(attr, None)
        _write("error", None)
        _write("finished_generation", generation)
        _write("status", "cancelled")
        if not getattr(task, "cancel_reason", None):
            _write(
                "cancel_reason",
                "superseded by a newer run"
                if isinstance(exc, _StaleJob)
                else "cancelled by the user",
            )
        _write(
            "progress_message",
            "⏹ Cancelled at a permutation chunk boundary — no p-values, "
            "no result and no export were produced.",
        )
    except Exception as e:
        if _stale():
            return  # never write an old failure into a newer generation
        if is_public_mode():
            # Public deployments never capture tracebacks or server paths in
            # session state (they could surface in exports or the UI).
            _write("error", "Inference failed with an internal error; technical details are withheld in public mode.")
        else:
            _write("error", f"{e}\n{traceback.format_exc()}")
        _write("status", "failed")
        _write("progress_message", "❌ Failed")


def _render_failed_inference(task) -> None:
    """Failure notice for a finished-failed task; public mode shows no traceback."""
    st.error("❌ Inference failed!")
    if is_public_mode():
        st.warning(
            "The analysis could not be completed with the current data and design. "
            "Adjust the design or re-load the data and try again; technical error "
            "details are withheld in public mode."
        )
    else:
        st.text_area("Error Traceback", value=task.error or "Unknown error", height=150, key=persistent_key('design:error_traceback', scope='design'))


def render_design_inference_view(base_atlas, tabs_list, *, analysis_only=False):
    """Render the approved Design or Analysis desktop page from one shared draft."""
    from conninfpy.app.components.design_views import render_design_inference_view as _render

    return _render(base_atlas, tabs_list, analysis_only=analysis_only)
