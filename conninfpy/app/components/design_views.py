"""Desktop Design and Analysis views for the ConnInfPy app (NETSTAT-111).

Design owns the single model draft (research question, bindings, covariates,
site handling, hypothesis and missing-observation policy) and renders a live,
model-derived preview.  Analysis owns inference method, parameters, budget,
significance, sensitivity and execution, plus the run summary that mirrors the
draft export and the executed run_plan.  Both pages read the same session state
keys; only the owning page renders editing widgets.  Preview helpers never
start inference and never mutate data or completed results.
"""

from __future__ import annotations

import io
import re
import threading
from contextlib import nullcontext
from html import escape
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd
import streamlit as st

from conninfpy.app.components import design_inference as di
from conninfpy.app.utils.cli_export import build_analyze_export_plan, build_draft_run_plan
from conninfpy.app.utils.cli_export_ui import render_cli_export_panel
from conninfpy.app.utils.helpers import (
    active_analysis_atlas,
    atlas_for_annotation,
    atlas_has_networks,
    clear_downstream_results,
    data_is_fisher_z,
    effect_direction_labels,
    fisher_clip_note,
    is_public_mode,
)
from conninfpy.app.utils.ui_state import persistent_key, reset_widget_scopes
from conninfpy.app.utils.workspace import (
    DATA_TAB,
    dataset_summary,
    go_to_step,
    render_restored_workspace_notice,
)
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


_QUESTION_LABELS = {
    "Group Difference": "Group difference",
    "Paired Condition": "Paired condition",
    "Continuous Predictor": "Continuous predictor",
}

_PROFILE_OPTIONS = [
    "Balanced default (TFNBS)",
    "Conservative network-aware (NI-TFNBS)",
    "Diffuse block effect (FBC-TFNBS/cNBS)",
    "Classical connected component (NBS)",
    "Diagnostic baseline (t-stat max-permutation)",
    "Fast edge-wise screen (BH-FDR)",
]

_METHOD_LABELS = {
    "tfnbs": "TFNBS",
    "ni_tfnbs": "NI-TFNBS",
    "fbc_tfnbs": "FBC-TFNBS",
    "cnbs": "cNBS",
    "nbs": "NBS",
    "tstat": "t-stat max-permutation",
    "bh_fdr": "BH-FDR",
    "bh_fdr_perm": "BH-FDR (permutation)",
    "bonferroni": "Bonferroni",
}

_METHOD_DESCRIPTIONS = {
    "tfnbs": "Threshold-free network-based statistic",
    "ni_tfnbs": "Network-informed threshold-free network-based statistic",
    "fbc_tfnbs": "Focus block cluster TFNBS (Louvain prior)",
    "cnbs": "Constrained NBS (block-level inference)",
    "nbs": "Classical connected-component network-based statistic",
    "tstat": "Max-t permutation (edge-level inference)",
    "bh_fdr": "Edge-wise Benjamini–Hochberg FDR correction",
}

_METHOD_CORRECTION = {
    "tfnbs": "Max-statistic FWER",
    "ni_tfnbs": "Max-statistic FWER",
    "fbc_tfnbs": "Max-statistic FWER",
    "tstat": "Max-statistic FWER",
    "nbs": "Max-component FWER",
    "cnbs": "Bonferroni across blocks (FWER)",
    "bh_fdr": "Benjamini–Hochberg FDR",
    "bh_fdr_perm": "Permutation BH-FDR",
    "bonferroni": "Bonferroni",
}

_METHOD_UNIT = {
    "cnbs": "Block",
    "nbs": "Component",
}


# ---------------------------------------------------------------------------
# Small widget / formatting helpers


def _question_display(value):
    return _QUESTION_LABELS.get(value, str(value))


def _profile_display(value):
    labels = {
        "Balanced default (TFNBS)": "TFNBS",
        "Conservative network-aware (NI-TFNBS)": "NI-TFNBS",
        "Diffuse block effect (FBC-TFNBS/cNBS)": "FBC-TFNBS / cNBS",
        "Classical connected component (NBS)": "NBS",
        "Diagnostic baseline (t-stat max-permutation)": "t-stat max-permutation",
        "Fast edge-wise screen (BH-FDR)": "BH-FDR",
    }
    return labels.get(value, value)


def _variance_display(value):
    if str(value).startswith("Equal"):
        return "Equal"
    if str(value).startswith("Unequal"):
        return "Unequal"
    return str(value)


def _budget_display(value):
    return {
        "Quick check (100 permutations)": "100",
        "Exploratory (1000 permutations)": "1,000",
        "Manuscript (5000 permutations)": "5,000",
        "Custom": "Custom",
    }.get(value, value)


def _in_options(value, options) -> bool:
    for option in options:
        try:
            if option is value or option == value:
                return True
        except Exception:
            continue
    return False


def _read_state(key, default, options=None, *, multiple=False):
    value = st.session_state.get(key, default)
    if options is None:
        if multiple and not isinstance(value, (list, tuple)):
            return list(default or [])
        return value
    if multiple:
        if not isinstance(value, (list, tuple)):
            return list(default or [])
        return [item for item in value if _in_options(item, options)]
    if _in_options(value, options):
        return value
    return default


def _index_of(default, options):
    for index, option in enumerate(options):
        try:
            if option == default:
                return index
        except Exception:
            continue
    return 0


def _choice(label, options, key, default, *, render, format_func=None, help=None, label_visibility="visible"):
    if not options:
        return default
    if render:
        kwargs = {}
        if format_func is not None:
            kwargs["format_func"] = format_func
        if help is not None:
            kwargs["help"] = help
        if label_visibility != "visible":
            kwargs["label_visibility"] = label_visibility
        return st.selectbox(
            label,
            options,
            index=_index_of(default, options),
            key=persistent_key(key, scope="design", options=options),
            **kwargs,
        )
    return _read_state(key, default, options)


def _radio(label, options, key, default, *, render, horizontal=False, format_func=None, help=None):
    if not options:
        return default
    if render:
        kwargs = {}
        if format_func is not None:
            kwargs["format_func"] = format_func
        if help is not None:
            kwargs["help"] = help
        return st.radio(
            label,
            options,
            index=_index_of(default, options),
            horizontal=horizontal,
            key=persistent_key(key, scope="design", options=options),
            **kwargs,
        )
    return _read_state(key, default, options)


def _multi(label, options, key, default, *, render, help=None):
    default_list = list(default or [])
    if render:
        return st.multiselect(
            label,
            options,
            default=default_list,
            key=persistent_key(key, scope="design", options=options, multiple=True),
            help=help,
        )
    return _read_state(key, default_list, options, multiple=True)


def _group_display_label(value):
    text = str(value)
    if text.isdigit() or (text.startswith("Group") and text[5:].strip().isdigit()):
        return f"Group {text}" if text.isdigit() else text
    return text


def _recommended_question(pheno_df):
    """Same advisory heuristic used by the original guided workflow."""
    cols = list(pheno_df.columns)
    recomm = "Group Difference"
    subject_repeats = False
    for column in cols:
        if str(column).lower() in ("subject", "subject_id", "sub", "id", "subj"):
            if pheno_df[column].duplicated().any():
                subject_repeats = True
                break
    condition_candidates = [c for c in cols if str(c).lower() in ("condition", "state", "task", "session")]
    if subject_repeats and condition_candidates:
        recomm = "Paired Condition"
    else:
        group_candidates = [c for c in cols if str(c).lower() in ("group", "dx", "diagnosis", "class", "label")]
        if group_candidates:
            recomm = "Group Difference"
        else:
            numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(pheno_df[c])]
            if len(numeric_cols) > 0:
                recomm = "Continuous Predictor"
    return recomm


def _page_context_pieces():
    info = dataset_summary()
    if not info:
        return []
    pieces = [str(info.get("name") or "Dataset")]
    subjects = info.get("subjects")
    if subjects in (None, "—"):
        subjects = info.get("observations")
    if subjects not in (None, "—"):
        pieces.append(f"{subjects} subjects")
    atlas = info.get("atlas")
    if atlas not in (None, "", "—"):
        pieces.append(str(atlas))
    return pieces


def _render_page_header(title):
    pieces = _page_context_pieces()
    context_html = ""
    if pieces:
        context_html = '<div class="analysis-context">' + "".join(
            f"<span>{escape(piece)}</span>" for piece in pieces
        ) + "</div>"
    st.markdown(
        '<div class="step-page-head">'
        f'<h2>{escape(title)}</h2>'
        f"{context_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def _dataset_load_note_summary(note):
    text = str(note)
    if "this is descriptive, not a significance test" in text:
        subject = text.removeprefix("Observed empirical distributions of ").split(" (", 1)[0]
        return f"Descriptive diagnostic, not a significance test: {subject}."
    if text.startswith("Removed ") and " with missing connectivity" in text:
        return text.split(" (", 1)[0] + "."
    return text


def _render_dataset_load_notes():
    """Keep advisory conclusions visible and retain complete diagnostic details."""
    notes = [str(note) for note in st.session_state.get("dataset_load_notes") or []]
    if not notes:
        return
    with st.container(key="dataset_load_advisories"):
        for note in notes:
            summary = _dataset_load_note_summary(note)
            st.markdown(
                f'<div class="dataset-advisory-summary">{escape(summary)}</div>',
                unsafe_allow_html=True,
            )
        with st.expander("Dataset diagnostic details", expanded=False):
            for note in notes:
                st.info(note)


def _format_value(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isclose(f, round(f), atol=1e-9):
        return str(int(round(f)))
    return f"{f:.4g}"


def _format_probability(value):
    """Format a p-value / resolution without rounding it to ``0.0000``."""
    if value is None:
        return "—"
    value = float(value)
    if not np.isfinite(value):
        return "—"
    if value <= 0.0:
        return "< positive float"
    return f"{value:.4g}"


def _count_testable_cnbs_blocks(net_labels, n_nodes):
    """Count the blocks ``stats/_cnbs.py`` will actually present for cNBS.

    This is the number of within/between network blocks with at least one
    edge (``cnbs_blocks(...).n_blocks``), not the nominal K = k(k+1)/2: a
    one-node network has no within-network block. With available-case edges,
    a block can additionally lose every eligible edge at run time, so callers
    should treat the count as unknown there instead of claiming nominal K.
    """
    if net_labels is None or n_nodes is None:
        return None
    try:
        from conninfpy.enhance.nbs import cnbs_blocks

        labels = np.asarray(net_labels)
        if labels.ndim != 1 or labels.shape[0] != int(n_nodes):
            return None
        return int(cnbs_blocks(labels, int(n_nodes)).n_blocks)
    except Exception:
        return None


def _method_resolution_facts(
    method,
    *,
    n_perms,
    alpha,
    acceleration=None,
    net_labels=None,
    n_nodes=None,
    missing_policy="raise",
    data_qc_ok=True,
):
    """Method-specific permutation budget / minimum attainable p statement.

    - ``bh_fdr`` / ``bonferroni`` are parametric (t distribution): no
      permutation budget or Monte-Carlo resolution.
    - cNBS with Bonferroni: the raw permutation grid is ``1/(B+1)`` and the
      corrected floor is ``min(1, m/(B+1))`` with ``m`` the *actual* number of
      testable blocks defined by ``stats/_cnbs.py``; m is reported as unknown
      when it cannot be determined before the run (e.g. available-case).
    - GPD/gamma tail acceleration is an approximation: fitted values are not
      on the exact permutation grid and may be below ``1/(B+1)``.
    """
    method = str(method or "").lower()
    alpha = float(alpha)
    acceleration = None if acceleration in (None, "", "none") else str(acceleration).lower()
    try:
        n_perms_int = int(n_perms)
    except (TypeError, ValueError):
        n_perms_int = 0
    raw_floor = 1.0 / (n_perms_int + 1.0) if n_perms_int > 0 else None
    facts = {
        "method": method,
        "parametric": method in ("bh_fdr", "bonferroni"),
        "permutations_label": None,
        "min_p_label": "—",
        "captions": [],
        "warnings": [],
        "raw_floor": raw_floor,
        "adjusted_floor": None,
        "tested_blocks": None,
        "acceleration": acceleration,
    }
    if facts["parametric"]:
        facts["permutations_label"] = "Not used (parametric)"
        facts["min_p_label"] = "— (t-distribution p-values)"
        facts["captions"].append(
            "Parametric t-distribution p-values; the permutation budget and "
            "Monte-Carlo resolution do not apply."
        )
        return facts

    facts["permutations_label"] = (
        f"{n_perms_int:,}" if n_perms_int > 0 else "—"
    )
    if method == "cnbs":
        if missing_policy == "available_case" or not data_qc_ok:
            m = None
        else:
            m = _count_testable_cnbs_blocks(net_labels, n_nodes)
        facts["tested_blocks"] = m
        if raw_floor is None:
            facts["min_p_label"] = "—"
            return facts
        if m is not None:
            adjusted = min(1.0, m * raw_floor)
            facts["adjusted_floor"] = adjusted
            facts["min_p_label"] = (
                f"raw ≈ {_format_probability(raw_floor)}; "
                f"Bonferroni floor ≈ {_format_probability(adjusted)} ({m} blocks)"
            )
            facts["captions"].append(
                f"cNBS raw permutation grid floor ≈ 1/(B+1) = {_format_probability(raw_floor)}; "
                f"Bonferroni-adjusted floor = min(1, m/(B+1)) = {_format_probability(adjusted)} "
                f"with m = {m} actual testable blocks (blocks with at least one edge), not nominal K."
            )
            if adjusted > alpha:
                facts["warnings"].append(
                    f"cNBS Bonferroni-adjusted minimum attainable p ≈ "
                    f"{_format_probability(adjusted)} exceeds selected α = {alpha:g}; "
                    f"no block can reach α at B = {n_perms_int} permutations."
                )
        else:
            facts["min_p_label"] = (
                f"raw ≈ {_format_probability(raw_floor)}; Bonferroni floor depends on "
                "tested blocks (m unknown)"
            )
            facts["captions"].append(
                f"cNBS raw permutation grid floor ≈ 1/(B+1) = {_format_probability(raw_floor)}; "
                "Bonferroni-adjusted floor = min(1, m/(B+1)) depends on the actual testable "
                "blocks m (not nominal K); m is not claimed before the run here."
            )
            if raw_floor > alpha:
                facts["warnings"].append(
                    f"cNBS raw permutation grid floor ≈ {_format_probability(raw_floor)} exceeds "
                    f"selected α = {alpha:g}; no block can reach α even before Bonferroni correction."
                )
        if acceleration is not None:
            facts["captions"].append(
                f"Tail acceleration ({acceleration.upper()}) is not applied to cNBS: each "
                "block's p-value is counted from its own permutation null."
            )
        return facts

    if method == "bh_fdr_perm":
        facts["min_p_label"] = (
            f"raw edge grid ≈ {_format_probability(raw_floor)}; BH-FDR adjusted ≥ raw"
            if raw_floor is not None
            else "—"
        )
        if raw_floor is not None:
            facts["captions"].append(
                f"Permutation BH-FDR uses per-edge permutation p-values with raw grid floor "
                f"≈ 1/(B+1) = {_format_probability(raw_floor)}; the BH-adjusted values cannot "
                "be below their raw p-values."
            )
            if raw_floor > alpha:
                facts["warnings"].append(
                    f"Raw permutation grid floor ≈ {_format_probability(raw_floor)} exceeds "
                    f"selected α = {alpha:g}; BH-FDR adjustment cannot make a p-value smaller."
                )
        return facts

    # Permutation max-statistic / component methods.
    if raw_floor is None:
        facts["min_p_label"] = "—"
        return facts
    if acceleration is not None:
        facts["min_p_label"] = (
            f"empirical grid ≈ {_format_probability(raw_floor)}; "
            f"{acceleration.upper()} tail approximation can fall below (approximate)"
        )
        facts["captions"].append(
            f"Empirical permutation grid floor ≈ 1/(B+1) = {_format_probability(raw_floor)}. "
            f"{acceleration.upper()} tail approximation is exploratory and replaces sparse-tail "
            "counts with fitted approximate p-values that are not on the exact permutation grid."
        )
        if raw_floor > alpha:
            facts["warnings"].append(
                f"Empirical permutation floor ≈ {_format_probability(raw_floor)} exceeds selected "
                f"α = {alpha:g}; only approximate {acceleration.upper()} tail values could fall below α."
            )
    else:
        facts["min_p_label"] = f"≈ {_format_probability(raw_floor)}"
        facts["captions"].append(
            f"Empirical permutation grid floor ≈ 1/(B+1) = {_format_probability(raw_floor)}."
        )
        if raw_floor > alpha:
            facts["warnings"].append(
                f"Minimum attainable permutation p ≈ {_format_probability(raw_floor)} exceeds "
                f"selected α = {alpha:g}; no detection is attainable at this α with B = {n_perms_int} permutations."
            )
    return facts


# ---------------------------------------------------------------------------
# Live model-derived design preview


def _connectivity_qc_warnings(Y, roi_indices=None):
    """Descriptive missingness / constant-ROI warnings for the active matrices."""
    arr = np.asarray(Y)
    if arr.ndim != 3 or arr.shape[1] < 2:
        return []
    if roi_indices is not None:
        arr = arr[:, roi_indices][:, :, roi_indices]
    n_sub, n_roi, _ = arr.shape
    iu = np.triu_indices(n_roi, k=1)
    upper = arr[:, iu[0], iu[1]]
    nonfinite = ~np.isfinite(upper)
    subjects_with_nan = int(nonfinite.any(axis=1).sum())
    edges_with_nan = int(nonfinite.any(axis=0).sum())
    warnings = []
    if subjects_with_nan > 0:
        pct = float(100.0 * nonfinite.mean()) if nonfinite.size else 0.0
        warnings.append(
            f"Connectivity contains NaN in {subjects_with_nan}/{n_sub} subject(s) "
            f"({edges_with_nan} edge(s) with NaN, {pct:.2f}% missing entries); "
            "choose available-case or inspect data if unintended."
        )
    finite_mask = np.isfinite(upper)
    counts = finite_mask.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sums = np.where(finite_mask, upper, 0.0).sum(axis=0)
        means = sums / np.maximum(counts, 1)
        sq = np.where(finite_mask, (upper - means) ** 2, 0.0)
        variances = sq.sum(axis=0) / np.maximum(counts, 1)
    varies = (counts >= 2) & (variances > 1e-24)
    has_variation = np.zeros(n_roi, dtype=bool)
    np.logical_or.at(has_variation, iu[0], varies)
    np.logical_or.at(has_variation, iu[1], varies)
    constant_rois = [int(i) for i in range(n_roi) if not has_variation[i]]
    if constant_rois:
        preview = ", ".join(map(str, constant_rois[:8])) + ("…" if len(constant_rois) > 8 else "")
        warnings.append(
            f"Constant ROI detected: {len(constant_rois)}/{n_roi} ROI(s) have "
            "zero-variance off-diagonal connectivity across active observations "
            f"(indices: {preview})."
        )
    return warnings


def _row_groups_from_labels(labels, formatter=None):
    if not labels:
        return []
    runs = []
    current = str(formatter(labels[0]) if formatter else labels[0])
    start = 0
    count = 1
    for index, label in enumerate(labels[1:], start=1):
        text = str(formatter(label) if formatter else label)
        if text == current:
            count += 1
        else:
            runs.append({"label": current, "start": start, "count": count})
            start = index
            current = text
            count = 1
    runs.append({"label": current, "start": start, "count": count})
    return runs


def _preview_failure(message, *, model_label=None, model_note=None):
    return {
        "ok": False,
        "errors": [str(message)],
        "warnings": [],
        "design_kind": None,
        "unit_of_observation": None,
        "model_label": model_label,
        "model_note": model_note,
        "X": None,
        "columns": [],
        "roles": {},
        "contrast": None,
        "contrast_label": None,
        "contrast_estimable": None,
        "matrix_rank": None,
        "n_columns": None,
        "n_observations": 0,
        "residual_df": None,
        "inference_df": None,
        "inference_df_kind": None,
        "inference_df_note": None,
        "rank_deficient": None,
        "row_labels": None,
        "row_groups": [],
        "sample_counts": {},
        "source_observations": 0,
        "n_design_dropped": 0,
        "n_pairs_dropped_confound": 0,
        "flags": [],
        "diagnostics": None,
        "missing_policy": None,
    }


def build_live_design_preview(
    Y,
    pheno_df,
    *,
    question_choice,
    test_type,
    var_equal=None,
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
    harmonization_choice=None,
    missing_policy="raise",
    min_coverage=None,
    roi_indices=None,
):
    """Model-derived design matrix, contrast, rank, df and estimability preview.

    Uses the same ``_build_design_arrays`` slicing and alignment as the launch
    path.  No inference is started and nothing is mutated.  When the design is
    invalid or incomplete, no matrix or df is invented: ``ok`` is False and
    ``errors`` explains why.
    """
    from conninfpy._analysis_stages import _site_dummies
    from conninfpy.harmonize.diagnostics import analyze_design_diagnostics

    if Y is None or pheno_df is None:
        return _preview_failure("Load a dataset to preview the design.")
    if not question_choice or not test_type:
        return _preview_failure("Select a research question to preview the design.")
    source_observations = int(len(pheno_df))
    confound_vars = list(confound_vars or [])
    paired_confound_cols = list(paired_confound_cols or [])
    try:
        Y_active = np.asarray(Y)
        if Y_active.ndim != 3:
            return _preview_failure("Connectivity data must be a 3-D subject × ROI × ROI array.")
        if roi_indices is not None:
            Y_active = Y_active[:, roi_indices][:, :, roi_indices]
        arrays = di._build_design_arrays(
            Y_active,
            pheno_df,
            test_type=test_type,
            question_choice=question_choice,
            group_col=group_col,
            ref_group=ref_group,
            target_group=target_group,
            interest_var=interest_var,
            confound_vars=confound_vars,
            site_col=site_col,
            condition_col=condition_col,
            subject_col=subject_col,
            baseline_val=baseline_val,
            target_val=target_val,
            paired_confound_cols=paired_confound_cols,
            require_paired_bijection=(test_type == "paired"),
        )
    except Exception as exc:
        label = "Paired difference design" if test_type == "paired" else "Design"
        return _preview_failure(f"{label} preview unavailable: {exc}")

    warnings: list[str] = []
    if arrays.get("n_dropped"):
        warnings.append(
            f"{int(arrays['n_dropped'])} observation(s) excluded for missing values "
            "in selected model fields before the model is built."
        )
    if arrays.get("n_pairs_dropped_confound"):
        warnings.append(
            f"{int(arrays['n_pairs_dropped_confound'])} subject pair(s) excluded for "
            "missing condition-specific confound values."
        )

    row_labels = None
    row_groups = []
    sample_counts: dict[str, Any] = {}
    qc_source_Y = None

    if test_type == "two-sample":
        g1 = arrays.get("group1")
        g2 = arrays.get("group2")
        n1 = int(g1.shape[0]) if g1 is not None else 0
        n2 = int(g2.shape[0]) if g2 is not None else 0
        n = n1 + n2
        if n == 0:
            return _preview_failure(
                "No observations remain in the selected reference/target groups.",
                model_label="Two-sample t-test",
            )
        X = np.column_stack([
            np.ones(n, dtype=np.float64),
            np.concatenate([np.zeros(n1, dtype=np.float64), np.ones(n2, dtype=np.float64)]),
        ])
        columns = ["Intercept", "Group"]
        roles = {"Intercept": "intercept", "Group": "group_indicator"}
        ref_label = _group_display_label(ref_group)
        tgt_label = _group_display_label(target_group)
        contrast = np.array([0.0, 1.0], dtype=np.float64)
        contrast_label = f"{tgt_label} − {ref_label}"
        row_labels = [str(ref_group)] * n1 + [str(target_group)] * n2
        row_groups = []
        if n1:
            row_groups.append({"label": f"{ref_label} · n = {n1}", "start": 0, "count": n1})
        if n2:
            row_groups.append({"label": f"{tgt_label} · n = {n2}", "start": n1, "count": n2})
        sample_counts = {str(ref_group): n1, str(target_group): n2, "Total": n}
        design_kind = "two-sample"
        unit = "subject"
        model_label = "Two-sample t-test"
        is_welch = bool(var_equal is False)
        if is_welch:
            model_note = (
                "Two-sample Welch t-test with separate group variances. The indicator "
                "design matrix is shown for balance, rank and estimability; residual df "
                "of the indicator matrix (n − rank) is not a pooled residual df or the "
                "Welch test df, which is computed per edge (Welch–Satterthwaite)."
            )
        else:
            model_note = (
                "Two-sample Student t-test with pooled variance. The indicator design "
                "matrix is [Intercept, Group] and the test uses pooled residual df (n − rank)."
            )
        diag = analyze_design_diagnostics(
            design_kind="two-sample",
            unit_of_observation="subject",
            X=X,
            names=columns,
            column_roles=roles,
            contrast=contrast,
            focus_contrast=contrast_label,
            sites=arrays.get("sites"),
            group_labels=row_labels,
            var_equal=not is_welch,
            design_note=model_note,
        )
        qc_source_Y = np.concatenate([g1, g2], axis=0) if g1 is not None and g2 is not None else None
    elif test_type == "paired":
        n_pairs = int(arrays.get("group1").shape[0]) if arrays.get("group1") is not None else 0
        if n_pairs == 0:
            return _preview_failure(
                "No paired subjects remain for the selected conditions.",
                model_label="Paired t-test (within-subject differences)",
            )
        subject_ids = list(arrays.get("paired_subjects") or [f"pair_{k + 1}" for k in range(n_pairs)])
        row_labels = [str(s) for s in subject_ids]
        row_groups = [{"label": f"Paired subjects · n = {n_pairs}", "start": 0, "count": n_pairs}]
        sample_counts = {"Paired subjects": n_pairs}
        target_label = str(target_val)
        baseline_label = str(baseline_val)
        contrast_label = f"{target_label} − {baseline_label}"
        unit = "subject_pair_difference"
        if paired_confound_cols:
            cg1 = np.asarray(arrays.get("confounds_group1"), dtype=np.float64)
            cg2 = np.asarray(arrays.get("confounds_group2"), dtype=np.float64)
            if cg1.ndim == 1:
                cg1 = cg1[:, np.newaxis]
            if cg2.ndim == 1:
                cg2 = cg2[:, np.newaxis]
            delta = cg2 - cg1
            columns = ["Intercept"] + [f"Δ{name}" for name in paired_confound_cols]
            roles = {"Intercept": "intercept"}
            for name in paired_confound_cols:
                roles[f"Δ{name}"] = "confound_difference"
            X = np.column_stack([np.ones(n_pairs, dtype=np.float64), delta])
            contrast = np.zeros(X.shape[1], dtype=np.float64)
            contrast[0] = 1.0
            design_kind = "paired_glm"
            model_label = "GLM on paired differences (B − A)"
            model_note = (
                f"Paired within-subject difference ({target_label} − {baseline_label}) "
                "regressed on condition-specific confound differences (B − A); the "
                "intercept tests the adjusted mean paired difference. Not a pooled "
                "between-subject two-group GLM."
            )
        else:
            columns = ["Intercept"]
            roles = {"Intercept": "intercept"}
            X = np.ones((n_pairs, 1), dtype=np.float64)
            contrast = np.array([1.0], dtype=np.float64)
            design_kind = "paired"
            model_label = "Paired t-test (within-subject differences)"
            model_note = (
                f"Paired within-subject test on ({target_label} − {baseline_label}) "
                "differences; one row per paired subject and the design matrix is the "
                "intercept. Not a pooled two-group between-subject GLM."
            )
        diag = analyze_design_diagnostics(
            design_kind=design_kind,
            unit_of_observation=unit,
            X=X,
            names=columns,
            column_roles=roles,
            contrast=contrast,
            focus_contrast=contrast_label,
            sites=arrays.get("sites"),
            design_note=model_note,
        )
        if arrays.get("group1") is not None and arrays.get("group2") is not None:
            qc_source_Y = np.concatenate([arrays["group1"], arrays["group2"]], axis=0)
    elif test_type == "glm":
        if question_choice == "Continuous Predictor" and not interest_var:
            return _preview_failure(
                "Continuous Predictor requires at least one numeric phenotype column.",
                model_label="GLM (continuous predictor)",
            )
        if arrays.get("interest") is None:
            return _preview_failure("GLM design is missing its predictor of interest.")
        interest_vec = np.asarray(arrays["interest"], dtype=np.float64).reshape(-1, 1)
        n = int(interest_vec.shape[0])
        if n == 0:
            return _preview_failure("No observations remain for the selected GLM design.")
        blocks = [np.ones((n, 1), dtype=np.float64)]
        columns = ["Intercept"]
        roles = {"Intercept": "intercept"}
        conf_names = [str(c) for c in confound_vars]
        conf_arr = arrays.get("confounds")
        if conf_arr is not None and conf_names:
            conf_arr = np.asarray(conf_arr, dtype=np.float64)
            if conf_arr.ndim == 1:
                conf_arr = conf_arr[:, np.newaxis]
            if conf_arr.shape[1] != len(conf_names):
                return _preview_failure(
                    "GLM covariate columns do not match the selected nuisance covariates."
                )
            blocks.append(conf_arr)
            columns.extend(conf_names)
            for name in conf_names:
                roles[name] = "confound"
        sites_arr = arrays.get("sites")
        add_site_dummies = (
            site_col is not None
            and harmonization_choice in ("combat_site_dummies_glm", "site_dummies_glm")
            and sites_arr is not None
            and len(np.unique(np.asarray(sites_arr))) >= 2
        )
        if add_site_dummies:
            site_arr = np.asarray(sites_arr)
            sd = _site_dummies(site_arr)
            if sd.shape[1] > 0:
                blocks.append(sd)
                for level in np.unique(site_arr)[1:]:
                    name = f"site[{level}]"
                    columns.append(name)
                    roles[name] = "site_dummy"
        blocks.append(interest_vec)
        X = np.hstack(blocks)
        if question_choice == "Group Difference":
            interest_label = "Group"
            contrast_label = f"{_group_display_label(target_group)} − {_group_display_label(ref_group)}"
            ref_label = _group_display_label(ref_group)
            tgt_label = _group_display_label(target_group)
            model_label = (
                "GLM (covariate-adjusted)"
                if (conf_names or add_site_dummies)
                else "GLM (pooled residual variance)"
            )
            model_note = (
                f"GLM on the group indicator ({tgt_label} = 1, {ref_label} = 0)"
                + (
                    " adjusted for the selected covariates/site dummies"
                    if (conf_names or add_site_dummies)
                    else ""
                )
                + "; pooled residual variance."
            )
            analysis_df = arrays.get("analysis_df")
            if analysis_df is not None and group_col in analysis_df.columns:
                raw_labels = [str(v) for v in analysis_df[group_col].tolist()]
                row_labels = raw_labels
                counts = analysis_df[group_col].astype(str).value_counts(dropna=False)
                sample_counts = {str(k): int(v) for k, v in counts.items()}
                row_groups = []
                for run in _row_groups_from_labels(raw_labels, formatter=_group_display_label):
                    row_groups.append({
                        "label": f"{run['label']} · n = {run['count']}",
                        "start": run["start"],
                        "count": run["count"],
                    })
            else:
                row_labels = None
                row_groups = [{"label": f"Observations · n = {n}", "start": 0, "count": n}]
                sample_counts = {"Observations": n}
        else:
            interest_label = str(interest_var)
            contrast_label = f"{interest_var} (per 1 unit)"
            model_label = "GLM (continuous predictor)"
            model_note = (
                f"GLM per 1-unit increase in {interest_var}"
                + (" adjusted for the selected covariates/site dummies" if (conf_names or add_site_dummies) else "")
                + "; pooled residual variance."
            )
            row_labels = None
            row_groups = [{"label": f"Subjects · n = {n}", "start": 0, "count": n}]
            sample_counts = {"Subjects": n}
        columns.append(interest_label)
        roles[interest_label] = "interest"
        contrast = np.zeros(X.shape[1], dtype=np.float64)
        contrast[-1] = 1.0
        design_kind = "glm"
        unit = "subject"
        diag = analyze_design_diagnostics(
            design_kind="glm",
            unit_of_observation="subject",
            X=X,
            names=columns,
            column_roles=roles,
            contrast=contrast,
            focus_contrast=contrast_label,
            sites=sites_arr,
            design_note=model_note,
            interest_name=interest_label,
            interest_values=np.asarray(interest_vec, dtype=np.float64).ravel(),
        )
        qc_source_Y = np.asarray(arrays.get("Y")) if arrays.get("Y") is not None else None
    else:
        return _preview_failure(f"Unsupported statistical path: {test_type!r}")

    # QC warnings use the active matrices of this design.
    if qc_source_Y is not None:
        warnings.extend(_connectivity_qc_warnings(qc_source_Y, roi_indices=None))

    rank = int(diag["matrix_rank"])
    n_columns = int(diag["n_columns"])
    design_residual_df = int(diag.get("design_residual_df", diag.get("residual_df", X.shape[0] - rank)))
    inference_df = diag.get("inference_df")
    inference_df_kind = diag.get("inference_df_kind")
    inference_df_note = diag.get("inference_df_note")
    is_welch = test_type == "two-sample" and var_equal is False
    if test_type in ("paired", "two-sample") and missing_policy == "available_case":
        if is_welch:
            inference_df_kind = "available_case_welch_satterthwaite"
            inference_df_note = (
                f"Available-case missing policy: per-edge valid subjects and Welch–Satterthwaite "
                f"df vary by edge; design residual df = {design_residual_df} describes only the "
                "complete design matrix."
            )
        else:
            inference_df_kind = "available_case_per_edge"
            inference_df_note = (
                f"Available-case missing policy: per-edge residual df varies with each edge's "
                f"valid subjects; design residual df = {design_residual_df} describes only the "
                "complete design matrix."
            )
        inference_df = None
    elif is_welch:
        inference_df_kind = "varying_welch_satterthwaite"
        inference_df = None
        inference_df_note = (
            f"Design-matrix residual df (n − rank) = {design_residual_df}. Welch's two-sample "
            "t-test uses separate variances and per-edge Welch–Satterthwaite degrees of "
            "freedom; there is no single pooled residual df."
        )
    for flag in diag.get("flags", []):
        if flag and flag not in warnings:
            warnings.append(str(flag))

    estimable_raw = diag.get("contrast_estimable")
    contrast_estimable = bool(estimable_raw) if isinstance(estimable_raw, (bool, np.bool_)) else None
    return {
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "design_kind": design_kind,
        "unit_of_observation": unit,
        "model_label": model_label,
        "model_note": model_note,
        "X": X,
        "columns": list(columns),
        "roles": roles,
        "contrast": contrast,
        "contrast_label": contrast_label,
        "contrast_estimable": contrast_estimable,
        "matrix_rank": rank,
        "n_columns": n_columns,
        "n_observations": int(X.shape[0]),
        "residual_df": design_residual_df,
        "inference_df": inference_df,
        "inference_df_kind": inference_df_kind,
        "inference_df_note": inference_df_note,
        "rank_deficient": bool(rank < n_columns),
        "row_labels": row_labels,
        "row_groups": row_groups,
        "sample_counts": sample_counts,
        "source_observations": source_observations,
        "n_design_dropped": int(arrays.get("n_dropped") or 0),
        "n_pairs_dropped_confound": int(arrays.get("n_pairs_dropped_confound") or 0),
        "flags": list(diag.get("flags") or []),
        "diagnostics": diag,
        "missing_policy": missing_policy,
    }


# ---------------------------------------------------------------------------
# Model draft resolver / Design form renderer


def _model_config(pheno_df, *, render: bool):
    cols = list(pheno_df.columns)
    is_synthetic = st.session_state.get("_synthetic_scenario_name") is not None
    is_abide = {"Diagnosis", "Age", "Motion_FD", "ADOS_TOTAL"} <= set(cols)
    recomm = _recommended_question(pheno_df)
    if is_synthetic:
        valid_choices = ["Group Difference"] if "group" in cols else ["Continuous Predictor"]
    elif is_abide:
        valid_choices = ["Group Difference", "Continuous Predictor"]
    else:
        valid_choices = ["Group Difference", "Paired Condition", "Continuous Predictor"]
    default_question = recomm if recomm in valid_choices else valid_choices[0]

    if render:
        st.markdown('<div class="da-section-title">Research question</div>', unsafe_allow_html=True)
        question_choice = st.selectbox(
            "Research question",
            valid_choices,
            index=valid_choices.index(default_question),
            format_func=_question_display,
            key=persistent_key(
                "design:select_your_analysis_question",
                scope="design",
                options=valid_choices,
            ),
            label_visibility="collapsed",
        )
    else:
        question_choice = _read_state(
            "design:select_your_analysis_question", default_question, valid_choices
        )

    subject_col = None
    condition_col = None
    baseline_val = None
    target_val = None
    group_col = None
    ref_group = None
    target_group = None
    adjust_covariates = False
    interest_var = None
    confound_vars: list[Any] = []
    paired_confound_cols: list[Any] = []
    site_col = None
    recipe_choice = "No site handling"
    harmonization_choice = None
    effective_recipe_choice = recipe_choice
    site_strategy_note = None
    var_equal = None
    test_type = None
    tested_tail = None
    tail_choice = None
    missing_policy = "raise"
    min_coverage = 0.8
    model_label = None
    model_error = None

    if question_choice == "Paired Condition":
        subject_candidates = [c for c in cols if str(c).lower() in ("subject", "subject_id", "sub", "id", "subj")]
        default_subject = subject_candidates[0] if subject_candidates else (cols[0] if cols else None)
        subject_col = _choice(
            "Subject ID Column (Required)",
            cols,
            "design:subject_id_column_required",
            default_subject,
            render=render,
        )
        condition_candidates = [c for c in cols if str(c).lower() in ("condition", "state", "task", "session")]
        default_condition = condition_candidates[0] if condition_candidates else (cols[0] if cols else None)
        condition_col = _choice(
            "Condition Column (Required)",
            cols,
            "design:condition_column_required",
            default_condition,
            render=render,
        )
        if condition_col is not None and condition_col in pheno_df.columns:
            unique_conds = list(pheno_df[condition_col].unique())
            default_baseline = unique_conds[0] if unique_conds else None
            default_target = unique_conds[1] if len(unique_conds) > 1 else default_baseline
            baseline_val = _choice(
                "Baseline Condition",
                unique_conds,
                "design:baseline_condition",
                default_baseline,
                render=render,
            )
            target_val = _choice(
                "Target Condition",
                unique_conds,
                "design:target_condition",
                default_target,
                render=render,
            )
        else:
            unique_conds = []
            model_error = "Condition column is not available in the phenotype table."
        # Effective site / paired confound selection (used for the model label
        # before the full covariates expander renders; the same state keys are
        # rendered there and returned values agree after rerun).
        if not is_synthetic and subject_col is not None and condition_col is not None:
            site_candidates = [c for c in cols if c not in (subject_col, condition_col)]
            site_options = [None] + site_candidates
            default_site = next((c for c in site_candidates if str(c).lower() == "site"), None)
            site_col = _read_state("design:acquisition_site_column_optional", default_site, site_options)
        else:
            site_col = None
        paired_confound_candidates = [
            c for c in cols
            if c not in (subject_col, condition_col, site_col)
            and pd.api.types.is_numeric_dtype(pheno_df[c])
        ]
        paired_confound_cols = _read_state(
            "design:paired_condition_specific_confounds",
            [],
            paired_confound_candidates,
            multiple=True,
        )
        model_label = (
            "GLM on paired differences (B − A)"
            if paired_confound_cols
            else "Paired t-test (within-subject differences)"
        )
        if render:
            st.selectbox(
                "Statistical model",
                [model_label],
                index=0,
                key=persistent_key("design:statistical_model_display", scope="design", options=[model_label]),
            )
        test_type = "paired"

    elif question_choice == "Group Difference":
        group_candidates = [c for c in cols if str(c).lower() in ("group", "dx", "diagnosis", "class", "label")]
        default_group = group_candidates[0] if group_candidates else (cols[0] if cols else None)
        pre_group_col = _read_state("design:group_column", default_group, cols) if cols else default_group
        if is_synthetic:
            assumed_group = pre_group_col if pre_group_col is not None else (group_candidates[0] if group_candidates else (cols[0] if cols else None))
            other_cols_pre = [c for c in cols if c not in (assumed_group, "subject_id", "subject", "sub_id")]
            forced_glm = bool(other_cols_pre)
            test_type = "glm" if forced_glm else "two-sample"
            adjust_covariates = forced_glm
            model_label = "GLM (covariate-adjusted)" if forced_glm else "Two-sample t-test"
            if render:
                st.selectbox(
                    "Statistical model",
                    [model_label],
                    index=0,
                    key=persistent_key("design:statistical_model_display", scope="design", options=[model_label]),
                )
        else:
            model_key = "design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff"
            default_glm = bool(is_abide)
            if render:
                model_flag = st.selectbox(
                    "Statistical model",
                    [False, True],
                    index=1 if default_glm else 0,
                    format_func=lambda value: "GLM (covariate-adjusted)" if value else "Two-sample t-test",
                    key=persistent_key(model_key, scope="design", options=[False, True]),
                    help=(
                        "Two-sample t-test compares independent group means. Choosing the "
                        "GLM allows nuisance covariates and site handling and uses a pooled "
                        "(Student) residual variance."
                    ),
                )
            else:
                model_flag = _read_state(model_key, default_glm, [False, True])
            adjust_covariates = bool(model_flag)
            test_type = "glm" if adjust_covariates else "two-sample"
            model_label = "GLM (covariate-adjusted)" if adjust_covariates else "Two-sample t-test"
        default_group = pre_group_col if pre_group_col is not None else (cols[0] if cols else None)
        if render:
            group_col = st.selectbox(
                "Group variable",
                cols,
                index=_index_of(default_group, cols),
                key=persistent_key("design:group_column", scope="design", options=cols),
            )
        else:
            group_col = _read_state("design:group_column", default_group, cols)
        if is_synthetic and group_col == "group":
            if render:
                st.caption(
                    "Synthetic data: generator groups are coded 0 and 1. The signal, if "
                    "nonzero, was introduced in Group 1 relative to Group 0."
                )
        unique_groups = list(pheno_df[group_col].unique()) if group_col in pheno_df.columns else []
        default_ref = unique_groups[0] if unique_groups else None
        default_target = unique_groups[1] if len(unique_groups) > 1 else default_ref
        if render:
            ref_col, target_col = st.columns(2)
            with ref_col:
                ref_group = _choice(
                    "Reference",
                    unique_groups,
                    "design:reference_group_baseline",
                    default_ref,
                    render=True,
                )
            with target_col:
                target_group = _choice(
                    "Target",
                    unique_groups,
                    "design:target_group_contrast",
                    default_target,
                    render=True,
                )
        else:
            ref_group = _read_state("design:reference_group_baseline", default_ref, unique_groups)
            target_group = _read_state("design:target_group_contrast", default_target, unique_groups)
        if test_type == "two-sample":
            variance_options = [
                "Equal: Student's t (pooled variance)",
                "Unequal: Welch's t",
            ]
            variance_choice = _radio(
                "Variances",
                variance_options,
                "design:group_variances",
                variance_options[0],
                render=render,
                horizontal=True,
                format_func=_variance_display,
            )
            var_equal = str(variance_choice).startswith("Equal")
        else:
            var_equal = None

    elif question_choice == "Continuous Predictor":
        model_label = "GLM (continuous predictor)"
        if render:
            st.selectbox(
                "Statistical model",
                [model_label],
                index=0,
                key=persistent_key("design:statistical_model_display", scope="design", options=[model_label]),
            )
        interest_candidates = di._numeric_covariate_candidates(pheno_df)
        if not interest_candidates:
            model_error = "Continuous Predictor requires at least one numeric phenotype column."
            if render:
                st.warning(model_error)
        else:
            interest_var = _choice(
                "Predictor of Interest",
                interest_candidates,
                "design:predictor_of_interest",
                interest_candidates[0],
                render=render,
            )
        test_type = "glm"

    else:
        model_error = f"Unsupported research question: {question_choice!r}"
        test_type = None

    # Hypothesis direction: two-sided default, one-sided must be prespecified.
    if test_type is not None:
        direction_labels_now = effect_direction_labels({
            "question_type": question_choice,
            "target_group": target_group,
            "reference_group": ref_group,
            "target_condition": target_val,
            "baseline_condition": baseline_val,
            "interest_var": interest_var,
        })
        tail_options = {
            "Two-sided (either direction)": None,
            f"One-sided: {direction_labels_now['positive']}": "positive",
            f"One-sided: {direction_labels_now['negative']}": "negative",
        }
        tail_choice = _choice(
            "Hypothesis",
            list(tail_options),
            "design:hypothesis_direction",
            "Two-sided (either direction)",
            render=render,
            format_func=lambda value: "Two-sided" if value.startswith("Two-sided") else value,
        )
        tested_tail = tail_options[tail_choice]

    expander_ctx = (
        st.expander("Covariates and site effects", expanded=False)
        if render
        else nullcontext()
    )
    with expander_ctx:
        if question_choice == "Paired Condition":
            if not is_synthetic and subject_col is not None and condition_col is not None:
                site_candidates = [c for c in cols if c not in (subject_col, condition_col)]
                site_options = [None] + site_candidates
                default_site = next((c for c in site_candidates if str(c).lower() == "site"), None)
                site_col = _choice(
                    "Acquisition Site Column (Optional)",
                    site_options,
                    "design:acquisition_site_column_optional",
                    default_site,
                    render=render,
                )
            else:
                site_col = None
            paired_confound_candidates = [
                c for c in cols
                if c not in (subject_col, condition_col, site_col)
                and pd.api.types.is_numeric_dtype(pheno_df[c])
            ]
            paired_confound_cols = _multi(
                "Condition-specific confounds (value may differ between conditions)",
                paired_confound_candidates,
                "design:paired_condition_specific_confounds",
                [],
                render=render,
                help=(
                    "Columns measured once per condition (e.g. condition-level mean motion). "
                    "The within-subject difference is tested while partialling out that "
                    "subject's B − A confound difference; the difference is computed inside "
                    "the analysis engine, never here."
                ),
            )
            if render and paired_confound_cols:
                st.caption(
                    "B - A of the selected columns is computed by the engine. Both condition "
                    "rows of a subject must carry a value; a missing value excludes that "
                    "subject's pair before the run with a warning."
                )
            if not is_synthetic and site_col is not None:
                recipe_choice = "Paired within-subject + site blocks"
                effective_recipe_choice = recipe_choice
                harmonization_choice = None
                site_strategy_note = (
                    "Site labels are verified to be constant within each subject and recorded "
                    "in provenance. Within-subject sign-flip permutations are stratum-invariant "
                    "by construction; subject-constant additive site effects cancel in "
                    "differences, though arbitrary site × condition interactions are not "
                    "automatically controlled."
                )
                if render:
                    st.caption(
                        "Strategy selected: Paired within-subject + site blocks (site verified "
                        "per subject; additive site effects cancel in differences)."
                    )
            else:
                recipe_choice = "Paired within-subject"
                effective_recipe_choice = recipe_choice
                harmonization_choice = None
                site_strategy_note = None
                if render:
                    st.caption(
                        "Strategy selected: Paired within-subject (subject-constant site effects "
                        "cancel in differences; no ComBat needed)."
                    )
            if render and baseline_val is not None and target_val is not None:
                st.caption(
                    f"Contrast direction: positive = {target_val} > {baseline_val}; "
                    f"negative = {baseline_val} > {target_val}."
                )
            if paired_confound_cols:
                model_label = "GLM on paired differences (B − A)"

        elif question_choice == "Group Difference":
            if is_synthetic:
                site_col = None
                if test_type == "glm":
                    other_cols = [
                        c for c in cols
                        if c not in (group_col, "subject_id", "subject", "sub_id")
                    ]
                    confound_vars = _multi(
                        "Nuisance Covariates",
                        other_cols,
                        "design:nuisance_covariates_3",
                        other_cols,
                        render=render,
                    )
                else:
                    confound_vars = []
                    if render:
                        st.caption("No additional covariates or site columns for this synthetic dataset.")
                recipe_choice = "No site handling"
                effective_recipe_choice = recipe_choice
                harmonization_choice = None
                site_strategy_note = None
            else:
                if adjust_covariates:
                    confound_candidates = di._numeric_covariate_candidates(pheno_df, exclude=[group_col])
                    default_confounds = (
                        di._default_abide_confound_vars(confound_candidates) if is_abide else []
                    )
                    confound_vars = _multi(
                        "Nuisance Covariates",
                        confound_candidates,
                        "design:nuisance_covariates_2",
                        default_confounds,
                        render=render,
                    )
                    site_candidates = [c for c in cols if c not in [group_col] + list(confound_vars)]
                    site_options = [None] + site_candidates
                    default_site = next((c for c in site_candidates if str(c).lower() == "site"), None)
                    site_col = _choice(
                        "Acquisition Site Column (Optional)",
                        site_options,
                        "design:acquisition_site_column_optional_2",
                        default_site,
                        render=render,
                    )
                else:
                    confound_vars = []
                    site_candidates = [c for c in cols if c != group_col]
                    site_options = [None] + site_candidates
                    site_col = _choice(
                        "Acquisition Site Column (Optional)",
                        site_options,
                        "design:acquisition_site_column_optional_3",
                        None,
                        render=render,
                    )
                if site_col is None:
                    recipe_choice = "No site handling"
                    effective_recipe_choice = recipe_choice
                    harmonization_choice = None
                    site_strategy_note = None
                    if render:
                        st.caption("Strategy selected: No site handling (single-site or pre-harmonized dataset).")
                else:
                    recipe_choice = _choice(
                        "Select site handling recipe:",
                        ["ComBat + site-aware GLM", "Site-aware GLM", "ComBat-only", "No site handling"],
                        "design:select_site_handling_recipe",
                        "ComBat + site-aware GLM",
                        render=render,
                    )
                    effective_recipe_choice, harmonization_choice, site_strategy_note = di._resolve_site_strategy(
                        recipe_choice,
                        test_type,
                        confound_vars,
                    )
                    if render and site_strategy_note:
                        st.caption(site_strategy_note)

        elif question_choice == "Continuous Predictor":
            if interest_var:
                confound_candidates = di._numeric_covariate_candidates(pheno_df, exclude=[interest_var])
            else:
                confound_candidates = []
            confound_vars = _multi(
                "Nuisance Covariates",
                confound_candidates,
                "design:nuisance_covariates",
                [],
                render=render,
            )
            if not is_synthetic:
                site_candidates = [
                    c for c in cols
                    if c not in [interest_var] + list(confound_vars)
                    and str(c).lower() not in ("subject", "subject_id", "sub", "id", "subj", "session")
                ]
                site_options = [None] + site_candidates
                site_col = _choice(
                    "Acquisition Site Column (Optional)",
                    site_options,
                    "design:acquisition_site_column_optional_4",
                    None,
                    render=render,
                )
            else:
                site_col = None
            if site_col is None:
                recipe_choice = "No site handling"
                effective_recipe_choice = recipe_choice
                harmonization_choice = None
                site_strategy_note = None
                if render:
                    st.caption("Strategy selected: No site handling.")
            else:
                recipe_choice = _choice(
                    "Select site handling recipe:",
                    ["ComBat + site-aware GLM", "Site-aware GLM", "ComBat-only", "No site handling"],
                    "design:select_site_handling_recipe",
                    "ComBat + site-aware GLM",
                    render=render,
                )
                effective_recipe_choice, harmonization_choice, site_strategy_note = di._resolve_site_strategy(
                    recipe_choice,
                    test_type,
                    confound_vars,
                )
                if render and site_strategy_note:
                    st.caption(site_strategy_note)

    missing_ctx = st.expander("Missing observations", expanded=False) if render else nullcontext()
    with missing_ctx:
        if render:
            st.caption(
                "Missing values in required design fields (subject, condition, group, site, "
                "selected covariates) exclude those rows before the run with a warning. "
                "This control concerns only missing (NaN) connectivity values in the matrices."
            )
        if test_type in ("paired", "two-sample"):
            missing_options = [
                "Complete-case (stop on any NaN)",
                "Available-case (test each edge on its available subjects)",
            ]
            missing_choice = _radio(
                "Missing connectivity policy",
                missing_options,
                "design:missing_connectivity_policy",
                missing_options[0],
                render=render,
                horizontal=True,
                help=(
                    "Complete-case is the engine default (missing='raise'): any missing "
                    "connectivity value stops the run. Available-case fits each edge on the "
                    "subjects with a finite value there; the tested n varies per edge and adds "
                    "no new statistical correction."
                ),
            )
            missing_policy = "available_case" if str(missing_choice).startswith("Available") else "raise"
            if missing_policy == "available_case":
                if render:
                    min_coverage = float(st.number_input(
                        "Minimum edge coverage (share of subjects with a finite value)",
                        min_value=0.5,
                        max_value=1.0,
                        value=float(_read_state("design:minimum_edge_coverage", 0.8)),
                        step=0.05,
                        key=persistent_key("design:minimum_edge_coverage", scope="design"),
                        help=(
                            "Engine default 0.8. Edges below this coverage are not tested at all "
                            "(their p-values are NaN and they are reported as untested); the "
                            "coverage rule is a reporting decision, not an additional statistical correction."
                        ),
                    ))
                else:
                    try:
                        min_coverage = float(_read_state("design:minimum_edge_coverage", 0.8))
                    except (TypeError, ValueError):
                        min_coverage = 0.8
            else:
                min_coverage = 0.8
        else:
            missing_policy = "raise"
            min_coverage = 0.8
            if render:
                st.caption(
                    "GLM design: missing connectivity stops the run (engine default "
                    "`missing='raise'`). No policy switch is offered for this path."
                )

    cfg = {
        "question_choice": question_choice,
        "test_type": test_type,
        "subject_col": subject_col,
        "condition_col": condition_col,
        "baseline_val": baseline_val,
        "target_val": target_val,
        "group_col": group_col,
        "ref_group": ref_group,
        "target_group": target_group,
        "adjust_covariates": adjust_covariates,
        "interest_var": interest_var,
        "confound_vars": list(confound_vars or []),
        "paired_confound_cols": list(paired_confound_cols or []),
        "site_col": site_col,
        "recipe_choice": recipe_choice,
        "effective_recipe_choice": effective_recipe_choice,
        "harmonization_choice": harmonization_choice,
        "site_strategy_note": site_strategy_note,
        "tail_choice": tail_choice,
        "tested_tail": tested_tail,
        "var_equal": var_equal,
        "missing_policy": missing_policy,
        "min_coverage": min_coverage,
        "model_label": model_label,
        "model_error": model_error,
        "is_synthetic": is_synthetic,
    }
    return cfg


# ---------------------------------------------------------------------------
# Design preview rendering


def _residual_df_display(preview):
    kind = preview.get("inference_df_kind")
    if kind == "shared_design_residual_df" and preview.get("inference_df") is not None:
        return str(preview["inference_df"])
    if kind in ("varying_welch_satterthwaite", "available_case_welch_satterthwaite"):
        return "per edge (Welch)"
    if kind == "available_case_per_edge":
        return "per edge"
    if preview.get("residual_df") is not None and kind is None:
        return str(preview["residual_df"])
    return "—"


def _matrix_col_width(n_cols):
    return 58 if n_cols <= 3 else 40


def _matrix_label_text(name):
    """Column label with break hints so it wraps at natural points inside a 40–58 px cell.

    A break is allowed after "_" and "[" ("Motion_/FD", "site[/KKI]"); a piece wider than six
    characters gets a balanced hyphenated break ("Inter-/cept") instead of the browser's
    arbitrary split ("Interc/ept") or an overflow into the neighbouring label.
    """
    out = []
    for part in re.split(r"([_\[])", str(name)):
        if part in ("_", "["):
            out.append(part + "\u200b")
        elif len(part) > 6:
            pieces = -(-len(part) // 6)
            size = -(-len(part) // pieces)
            out.append("-\u200b".join(part[i:i + size] for i in range(0, len(part), size)))
        else:
            out.append(part)
    return "".join(out)


def _matrix_column_flags(preview):
    """True for each column whose finite values are all 0/1 (binary)."""
    X = np.asarray(preview["X"], dtype=np.float64)
    flags = []
    for j in range(X.shape[1]):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        flags.append(
            bool(
                finite.size > 0
                and all(np.isclose(v, 0.0) or np.isclose(v, 1.0) for v in finite)
            )
        )
    return flags


def _render_matrix_title_html(preview):
    """Matrix title with a compact colour key scoped to actual column kinds."""
    flags = _matrix_column_flags(preview)
    has_binary = any(flags)
    has_continuous = any(not flag for flag in flags)
    parts = []
    if has_binary:
        parts.append(
            '<span class="mx-key-group">'
            '<span class="mx-key-label">binary columns</span>'
            '<span class="mx-key-item"><span class="mx-swatch mx-zero" aria-hidden="true"></span>= 0</span>'
            '<span class="mx-key-item"><span class="mx-swatch mx-one" aria-hidden="true"></span>= 1</span>'
            '</span>'
        )
    if has_continuous:
        parts.append(
            '<span class="mx-key-item">'
            '<span class="mx-swatch mx-cont" aria-hidden="true"></span>'
            'continuous: shade scaled within each column'
            '</span>'
        )
    key_html = (
        '<div class="mx-key" role="note" aria-label="Matrix colour key">'
        + "".join(parts)
        + '</div>'
        if parts
        else ""
    )
    return (
        '<div class="design-matrix-head">'
        '<div class="design-matrix-title">Design matrix X</div>'
        f"{key_html}"
        "</div>"
    )


def _render_matrix_html(preview):
    X = preview["X"]
    columns = preview["columns"]
    n_rows, n_cols = X.shape
    max_render_rows = 600
    shown_rows = min(n_rows, max_render_rows)
    col_width = _matrix_col_width(n_cols)
    row_height = max(3.5, min(10.0, (290.0 - (shown_rows - 1)) / max(shown_rows, 1)))
    grid_width = n_cols * col_width + max(0, n_cols - 1) + 2  # tracks + 1px gaps + 1px border x2
    flags = _matrix_column_flags(preview)
    # Column-wise palette rules
    styles = []
    titles = []
    for j in range(n_cols):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        is_binary = flags[j]
        lo = float(np.min(finite)) if finite.size else 0.0
        hi = float(np.max(finite)) if finite.size else 1.0
        col_styles = []
        col_titles = []
        for i in range(shown_rows):
            value = col[i]
            if not np.isfinite(value):
                style = "mx-na"
            elif is_binary:
                style = "mx-one" if np.isclose(value, 1.0) else "mx-zero"
            else:
                frac = 0.0 if hi <= lo else (float(value) - lo) / (hi - lo)
                frac = min(max(frac, 0.0), 1.0)
                shade = int(round(225 - 170 * frac))
                style = f"background: rgb({shade}, {shade + 10 if shade < 250 else 250}, 255);"
            col_styles.append(style)
            col_titles.append(f"{columns[j]} = {_format_value(value)}")
        styles.append(col_styles)
        titles.append(col_titles)

    columns_html = "".join(
        f'<div class="mx-col-label">{escape(_matrix_label_text(name))}</div>' for name in columns
    )
    # Build row grid as one CSS grid to avoid nested rows.
    cell_list = []
    for i in range(shown_rows):
        for j in range(n_cols):
            style = styles[j][i]
            if style.startswith("mx-"):
                cls = f"mx-cell {style}"
                extra = ""
            else:
                cls = "mx-cell mx-cont"
                extra = f' style="{style}"'
            cell_list.append(f'<div class="{cls}"{extra} title="{escape(titles[j][i])}"></div>')
    grid_style = (
        f"width: {grid_width}px; box-sizing: border-box;"
        f"grid-template-columns: repeat({n_cols}, {col_width}px);"
        f"grid-auto-rows: {row_height:.2f}px;"
    )
    # Brackets occupy the same CSS grid rows as the data rows (grid-row spans),
    # so uneven groups and wrapped headings cannot shift their vertical extents.
    groups = preview.get("row_groups") or []
    brackets_html = ""
    if shown_rows == n_rows and groups and len(groups) <= 12:
        parts = []
        cumulative = 0
        for group in groups:
            try:
                count = int(group.get("count", 0))
            except (TypeError, ValueError):
                count = 0
            if count <= 0:
                continue
            raw_start = group.get("start")
            try:
                start = int(raw_start) if raw_start is not None else cumulative
            except (TypeError, ValueError):
                start = cumulative
            if start < 0:
                start = cumulative
            if start >= shown_rows:
                cumulative = start + count
                continue
            span = min(count, shown_rows - start)
            parts.append(
                f'<div class="mx-group" data-start="{start}" data-count="{span}" '
                f'style="grid-row: {start + 1} / span {span};">'
                '<span class="mx-bracket"></span>'
                f'<span class="mx-group-label">{escape(str(group.get("label", "")))}</span>'
                "</div>"
            )
            cumulative = start + span
        if parts:
            brackets_html = (
                f'<div class="mx-brackets" style="grid-template-rows: repeat({shown_rows}, {row_height:.2f}px);">'
                + "".join(parts)
                + "</div>"
            )
    truncated_html = ""
    if shown_rows < n_rows:
        truncated_html = (
            f'<div class="mx-truncated">Showing the first {shown_rows} of {n_rows} rows; '
            "all rows enter the model, rank, df and estimability computations.</div>"
        )
    panel_columns = f"{grid_width}px auto" if brackets_html else f"{grid_width}px"
    panel_style = (
        f"--mx-grid-width: {grid_width}px; grid-template-columns: {panel_columns};"
        + (" column-gap: .45rem;" if brackets_html else "")
    )
    return (
        '<div class="design-matrix-layout">'
        f'<div class="mx-panel" style="{panel_style}">'
        f'<div class="mx-columns" style="grid-template-columns: repeat({n_cols}, {col_width}px);">'
        f"{columns_html}</div>"
        f'<div class="mx-grid" style="{grid_style}">'
        + "".join(cell_list)
        + "</div>"
        + brackets_html
        + _render_contrast_html(preview)
        + "</div>"
        "</div>"
        + truncated_html
    )


def _render_contrast_html(preview):
    columns = preview["columns"]
    contrast = preview["contrast"]
    n_cols = len(columns)
    col_width = _matrix_col_width(n_cols)
    grid_width = n_cols * col_width + max(0, n_cols - 1) + 2
    values = "".join(
        f'<div class="contrast-cell" title="{escape(str(columns[j]))} = {_format_value(contrast[j])}">'
        f"{escape(_format_value(contrast[j]))}</div>"
        for j in range(n_cols)
    )
    estimable = preview.get("contrast_estimable")
    if estimable is True:
        badge = '<span class="da-badge ok">✓ Contrast estimable</span>'
    elif estimable is False:
        badge = '<span class="da-badge bad">✕ Contrast not estimable</span>'
    else:
        badge = '<span class="da-badge neutral">Estimability unavailable</span>'
    return (
        '<div class="design-contrast">'
        '<div class="contrast-title">Contrast c</div>'
        f'<div class="contrast-grid" style="width: {grid_width}px; box-sizing: border-box; grid-template-columns: repeat({n_cols}, {col_width}px);">'
        f"{values}</div>"
        '<div class="contrast-footer">'
        f'<span class="contrast-label">{escape(str(preview.get("contrast_label") or ""))}</span>'
        f"{badge}"
        "</div>"
        "</div>"
    )


def _render_design_preview(preview):
    if not preview.get("ok"):
        st.markdown(
            '<div class="design-preview-head"><span class="dp-title">Design preview</span>'
            '<span class="da-badge bad">Unavailable</span></div>',
            unsafe_allow_html=True,
        )
        for message in preview.get("errors") or ["Design preview is unavailable."]:
            st.error(message)
        return

    rank = preview["matrix_rank"]
    n_columns = preview["n_columns"]
    if preview.get("rank_deficient") or rank < n_columns:
        rank_badge = f'<span class="da-badge warn">⚠ Rank deficient ({rank} / {n_columns})</span>'
    else:
        rank_badge = '<span class="da-badge ok">✓ Full rank</span>'
    st.markdown(
        '<div class="design-preview-head">'
        '<span class="dp-title">Design preview</span>'
        f"{rank_badge}</div>",
        unsafe_allow_html=True,
    )
    metrics_html = (
        '<div class="design-metrics">'
        f'<div class="dm-item"><span class="dm-label">Observations</span>'
        f'<span class="dm-value">{preview["n_observations"]}</span></div>'
        f'<div class="dm-item"><span class="dm-label">Rank</span>'
        f'<span class="dm-value">{rank} / {n_columns}</span></div>'
        f'<div class="dm-item"><span class="dm-label">Residual df</span>'
        f'<span class="dm-value">{escape(_residual_df_display(preview))}</span></div>'
        "</div>"
    )
    st.markdown(metrics_html, unsafe_allow_html=True)

    if preview.get("design_kind") in ("paired", "paired_glm"):
        st.caption(preview["model_note"])
    elif preview.get("inference_df_kind") in (
        "varying_welch_satterthwaite",
        "available_case_welch_satterthwaite",
    ):
        st.caption(preview["model_note"])
    elif preview.get("design_kind") == "glm":
        st.caption(preview["model_note"])
    if preview.get("inference_df_note") and (
        preview.get("inference_df_kind") not in (None, "shared_design_residual_df")
    ):
        st.caption(preview["inference_df_note"])

    st.markdown(
        _render_matrix_title_html(preview),
        unsafe_allow_html=True,
    )
    st.markdown(_render_matrix_html(preview), unsafe_allow_html=True)

    if preview.get("design_kind") in ("paired", "paired_glm"):
        st.caption(
            "Paired design verified: one row per paired subject; condition order follows the "
            "baseline condition and the target condition is matched one-to-one by subject ID."
        )
    for warning in preview.get("warnings") or []:
        st.warning(warning)
    for flag in preview.get("flags") or []:
        if flag and flag not in (preview.get("warnings") or []):
            st.caption(f"Design diagnostic: {flag}")


# ---------------------------------------------------------------------------
# Design page


def _cancel_running_job_if_design_changed(cfg):
    """Cancel a running job whose design draft no longer matches its launch."""
    task = st.session_state.get("inference_task")
    if getattr(task, "status", "") != "running":
        return
    launch = getattr(task, "launch_signature", None)
    if not isinstance(launch, Mapping) or not launch:
        return
    data = st.session_state.get("connectivity_data")
    current = di._run_signature(
        loaded_settings_hash=st.session_state.get("loaded_settings_hash"),
        atlas_signature=st.session_state.get(
            "loaded_atlas_signature", st.session_state.get("active_atlas_signature")
        ),
        data_id=id(data),
        data_shape=getattr(data, "shape", None),
        data_dtype=getattr(data, "dtype", None),
        roi_indices=st.session_state.get("roi_indices"),
        data_kind=st.session_state.get("connectivity_data_kind"),
        test_type=cfg.get("test_type"),
        question_choice=cfg.get("question_choice"),
        group_col=cfg.get("group_col"),
        reference_group=cfg.get("ref_group"),
        target_group=cfg.get("target_group"),
        interest_var=cfg.get("interest_var"),
        condition_col=cfg.get("condition_col"),
        subject_col=cfg.get("subject_col"),
        baseline_condition=cfg.get("baseline_val"),
        target_condition=cfg.get("target_val"),
        confounds=tuple(cfg.get("confound_vars") or ()),
        condition_confounds=tuple(cfg.get("paired_confound_cols") or ()),
        site_col=cfg.get("site_col"),
        tested_tail=cfg.get("tested_tail"),
        var_equal=cfg.get("var_equal"),
        two_tailed=(cfg.get("tested_tail") is None),
        harmonization=cfg.get("harmonization_choice"),
        site_recipe=cfg.get("recipe_choice"),
        effective_site_recipe=cfg.get("effective_recipe_choice"),
        phenotype=di._phenotype_fingerprint(st.session_state.get("pheno_df")),
        preprocessing=st.session_state.get("dataset_preprocessing"),
        fisher_history=st.session_state.get("dataset_fisher_history"),
    )
    changed = [key for key, value in current.items() if key in launch and launch[key] != value]
    if changed:
        task.request_cancel("the loaded data or design changed while this run was active")


def _render_design_view(base_atlas, tabs_list):
    _render_page_header("Design")
    _render_dataset_load_notes()
    if st.session_state.get("connectivity_data") is None or st.session_state.get("pheno_df") is None:
        if st.session_state.get("inference_result") is not None:
            render_restored_workspace_notice()
            st.info(
                "This restored workspace contains finished results without subject-level data. "
                "Load the dataset in the Data step to configure or re-run inference."
            )
        else:
            st.info("Load a dataset to configure your analysis.")
        go_to_step("Load data", DATA_TAB, key="design_load_data")
        return

    pheno_df = st.session_state.pheno_df
    col_left, col_right = st.columns([0.42, 0.58], gap="medium")
    with col_left:
        cfg = _model_config(pheno_df, render=True)
    with col_right:
        preview = build_live_design_preview(
            st.session_state.connectivity_data,
            pheno_df,
            question_choice=cfg["question_choice"],
            test_type=cfg["test_type"],
            var_equal=cfg["var_equal"],
            group_col=cfg["group_col"],
            ref_group=cfg["ref_group"],
            target_group=cfg["target_group"],
            interest_var=cfg["interest_var"],
            confound_vars=cfg["confound_vars"],
            site_col=cfg["site_col"],
            condition_col=cfg["condition_col"],
            subject_col=cfg["subject_col"],
            baseline_val=cfg["baseline_val"],
            target_val=cfg["target_val"],
            paired_confound_cols=cfg["paired_confound_cols"],
            harmonization_choice=cfg["harmonization_choice"],
            missing_policy=cfg["missing_policy"],
            min_coverage=cfg["min_coverage"],
            roi_indices=st.session_state.get("roi_indices"),
        )
        _cancel_running_job_if_design_changed(cfg)
        _render_design_preview(preview)
        with st.expander("Advanced: pre-launch QC & diagnostics", expanded=False):
            st.caption(
                f"Source observations: {preview.get('source_observations', 0)} · "
                f"Excluded for missing design fields: {preview.get('n_design_dropped', 0)} · "
                f"Pairs excluded for missing condition confounds: {preview.get('n_pairs_dropped_confound', 0)}"
            )
            if preview.get("ok"):
                st.caption(
                    "Design matrix rows follow the design-array builder used at launch; the "
                    "preview never runs inference and does not modify data or completed results."
                )
                diag = preview.get("diagnostics") or {}
                if diag.get("inference_df_note"):
                    st.caption(diag["inference_df_note"])
            else:
                st.caption("No matrix or degrees of freedom are shown for an invalid design.")

    with st.container(key="design_actions"):
        left_col, spacer_col, right_col = st.columns([0.20, 0.54, 0.26])
        with left_col:
            if st.button("← Back to Data", key="design_back_data", width="stretch"):
                st.session_state.next_tab = tabs_list[0]
                st.rerun()
        with right_col:
            if st.button(
                "Continue to Analysis →",
                key="design_continue_analysis",
                type="primary",
                width="stretch",
            ):
                st.session_state.next_tab = tabs_list[2]
                st.rerun()


# ---------------------------------------------------------------------------
# Analysis page


def _draft_plan_for_analysis(cfg, *, operator_choice, alpha, n_perms, seed_val, use_mp,
                             n_processes, acceleration_choice, op_kwargs, edge_mask_plan,
                             primary_cell_decl, launch_atlas, use_sc_prior, sc_net_labels,
                             missing_design_rows_dropped):
    draft_net_labels = None
    draft_net_source = "atlas_networks"
    if operator_choice in ("ni_tfnbs", "fbc_tfnbs", "cnbs"):
        if use_sc_prior and sc_net_labels is not None:
            draft_net_labels = list(sc_net_labels)
            draft_net_source = "sc_prior"
        elif launch_atlas is not None and atlas_has_networks(launch_atlas):
            draft_net_labels = launch_atlas.network_index().tolist()
            draft_net_source = "atlas_networks"
    return build_draft_run_plan(
        question_choice=cfg["question_choice"],
        design_family=cfg["test_type"],
        method=operator_choice,
        alpha=alpha,
        n_permutations=n_perms,
        seed=seed_val,
        data_kind=st.session_state.get("connectivity_data_kind"),
        group_col=cfg["group_col"],
        reference_group=cfg["ref_group"],
        target_group=cfg["target_group"],
        interest_var=cfg["interest_var"],
        subject_col=cfg["subject_col"],
        condition_col=cfg["condition_col"],
        baseline_condition=cfg["baseline_val"],
        target_condition=cfg["target_val"],
        confound_vars=cfg["confound_vars"],
        site_col=cfg["site_col"],
        site_recipe=cfg["effective_recipe_choice"],
        harmonize=cfg["harmonization_choice"],
        tested_tail=cfg["tested_tail"],
        var_equal=cfg["var_equal"] if cfg["var_equal"] is not None else True,
        use_mp=use_mp,
        n_processes=n_processes,
        acceleration=acceleration_choice,
        missing_policy=cfg["missing_policy"],
        min_coverage=cfg["min_coverage"],
        operator_kwargs=op_kwargs,
        edge_mask_facts=edge_mask_plan,
        primary_cell=primary_cell_decl,
        roi_indices=st.session_state.get("roi_indices"),
        net_labels=draft_net_labels,
        net_labels_source=draft_net_source,
        condition_confound_cols=cfg["paired_confound_cols"],
        preprocessing=st.session_state.get("dataset_preprocessing"),
        fisher_history=st.session_state.get("dataset_fisher_history"),
        design_facts={"missing_design_rows_dropped": int(missing_design_rows_dropped or 0)},
    )


def _contrast_label_for_cfg(cfg):
    question = cfg["question_choice"]
    if question == "Paired Condition":
        return f"{cfg['target_val']} − {cfg['baseline_val']}"
    if question == "Group Difference":
        return (
            f"{_group_display_label(cfg['target_group'])} − "
            f"{_group_display_label(cfg['ref_group'])}"
        )
    return f"{cfg['interest_var']} (per 1 unit)"


def _model_label_for_cfg(cfg):
    test_type = cfg["test_type"]
    if test_type == "paired":
        if cfg["paired_confound_cols"]:
            return "GLM on paired differences (B − A)"
        return "Paired t-test (within-subject differences)"
    if test_type == "two-sample":
        return "Two-sample t-test"
    if cfg["question_choice"] == "Continuous Predictor":
        return "GLM (continuous predictor)"
    if cfg["confound_vars"] or cfg["site_col"] is not None:
        return "GLM (covariate-adjusted)" if cfg["confound_vars"] else "GLM (pooled residual variance)"
    return "GLM (pooled residual variance)"


def _render_run_summary_html(
    cfg, *, ready, operator_choice, tested_tail, n_perms, alpha, direction_labels, resolution_facts=None
):
    if ready:
        badge = '<span class="da-badge ok">✓ Ready to run</span>'
    else:
        badge = '<span class="da-badge bad">Needs attention</span>'
    hypothesis = (
        "Two-sided"
        if tested_tail is None
        else f"One-sided: {direction_labels.get(tested_tail, tested_tail)}"
    )
    correction = _METHOD_CORRECTION.get(operator_choice, "Max-statistic FWER")
    unit = _METHOD_UNIT.get(operator_choice, "Edge")
    if resolution_facts is None:
        resolution_facts = _method_resolution_facts(
            operator_choice, n_perms=n_perms, alpha=alpha
        )
    rows = [
        ("Model", _model_label_for_cfg(cfg)),
        ("Contrast", _contrast_label_for_cfg(cfg)),
        ("Hypothesis", hypothesis),
        ("Method", _METHOD_LABELS.get(operator_choice, operator_choice)),
        ("Inference unit", unit),
        ("Correction", correction),
        ("Permutations", resolution_facts["permutations_label"]),
        ("Minimum p", resolution_facts["min_p_label"]),
    ]
    body = "".join(
        f'<div class="rs-row"><span class="rs-label">{escape(label)}</span>'
        f'<span class="rs-value">{escape(str(value))}</span></div>'
        for label, value in rows
    )
    return (
        '<div class="run-summary-head"><span class="rs-title">Run summary</span>'
        f"{badge}</div>"
        f'<div class="run-summary-body">{body}</div>'
    )


def _render_analysis_view(base_atlas, tabs_list):
    _render_page_header("Analysis")
    _render_dataset_load_notes()
    if st.session_state.get("connectivity_data") is None or st.session_state.get("pheno_df") is None:
        if st.session_state.get("inference_result") is not None:
            render_restored_workspace_notice()
            st.info(
                "This restored workspace contains finished results without subject-level data. "
                "Load the dataset in the Data step to configure or re-run inference."
            )
        else:
            st.info("Load a dataset to configure your analysis.")
        go_to_step("Load data", DATA_TAB, key="design_load_data")
        return

    pheno_df = st.session_state.pheno_df
    cfg = _model_config(pheno_df, render=False)
    question_choice = cfg["question_choice"]
    test_type = cfg["test_type"]
    subject_col = cfg["subject_col"]
    condition_col = cfg["condition_col"]
    baseline_val = cfg["baseline_val"]
    target_val = cfg["target_val"]
    group_col = cfg["group_col"]
    ref_group = cfg["ref_group"]
    target_group = cfg["target_group"]
    interest_var = cfg["interest_var"]
    confound_vars = cfg["confound_vars"]
    paired_confound_cols = cfg["paired_confound_cols"]
    site_col = cfg["site_col"]
    recipe_choice = cfg["recipe_choice"]
    harmonization_choice = cfg["harmonization_choice"]
    effective_recipe_choice = cfg["effective_recipe_choice"]
    tested_tail = cfg["tested_tail"]
    var_equal = cfg["var_equal"]
    missing_policy = cfg["missing_policy"]
    min_coverage = cfg["min_coverage"]

    # Initialize inference variables in outer scope (mirrors original flow).
    operator_choice = "tfnbs"
    n_perms = DEFAULT_N_PERMUTATIONS
    seed_val = 42
    use_mp = True
    n_processes = None
    acceleration_choice = "none" if DEFAULT_ACCELERATION is None else DEFAULT_ACCELERATION
    op_kwargs: dict[str, Any] = {}
    comp_kwargs: dict[str, Any] = {}
    run_sensitivity = False
    comp_method = None
    sc_prior_path = None
    grid_e_values = None
    grid_h_values = None
    primary_cell_decl = None
    edge_mask_plan = None
    edge_mask_plan_error = None
    edge_mask_array = None
    motion_qc_enabled = False
    motion_qc_fd_col = None
    alpha = 0.05
    profile_choice = _PROFILE_OPTIONS[0]

    col_left, col_right = st.columns([0.47, 0.53], gap="medium")
    with col_left:
        st.markdown('<div class="da-section-title">Inference settings</div>', unsafe_allow_html=True)
        profile_choice = st.selectbox(
            "Method",
            _PROFILE_OPTIONS,
            index=0,
            format_func=_profile_display,
            key=persistent_key("design:select_method_profile", scope="design", options=_PROFILE_OPTIONS),
        )
        if "FBC-TFNBS" in profile_choice:
            sub_method = st.radio(
                "Choose specific block method:",
                ["fbc_tfnbs", "cnbs"],
                horizontal=True,
                key=persistent_key("design:choose_specific_block_method", scope="design"),
            )
            operator_choice = sub_method
        elif "NI-TFNBS" in profile_choice:
            operator_choice = "ni_tfnbs"
        elif "TFNBS" in profile_choice:
            operator_choice = "tfnbs"
        elif "NBS" in profile_choice:
            operator_choice = "nbs"
        elif "t-stat" in profile_choice:
            operator_choice = "tstat"
        else:
            operator_choice = "bh_fdr"
        st.caption(_METHOD_DESCRIPTIONS.get(operator_choice, ""))

        integration_options = ["exact", "right-grid"]
        default_integration = (
            "exact" if DEFAULT_N_THRESHOLDS_PERMUTATION is None else "right-grid"
        )
        default_n_grid = (
            50 if DEFAULT_N_THRESHOLDS_PERMUTATION is None else int(DEFAULT_N_THRESHOLDS_PERMUTATION)
        )
        nbs_stat_options = ["extent", "intensity"]

        # E and H are the primary, visible method parameters in the approved layout.
        if operator_choice in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
            e_col, h_col = st.columns(2)
            with e_col:
                e_exp = st.number_input(
                    "E",
                    0.1,
                    2.0,
                    float(DEFAULT_EXTENT_EXPONENT),
                    0.05,
                    format="%.2f",
                    key=persistent_key("design:extent_exponent_e", scope="design"),
                )
            with h_col:
                h_exp = st.number_input(
                    "H",
                    1.0,
                    5.0,
                    float(DEFAULT_HEIGHT_EXPONENT),
                    0.1,
                    format="%.2f",
                    key=persistent_key("design:height_exponent_h", scope="design"),
                )
            op_kwargs["e"] = e_exp
            op_kwargs["h"] = h_exp

        budget_options = [
            "Quick check (100 permutations)",
            "Exploratory (1000 permutations)",
            "Manuscript (5000 permutations)",
            "Custom",
        ]
        budget_choice = st.radio(
            "Permutation budget",
            budget_options,
            index=1,
            horizontal=True,
            format_func=_budget_display,
            key=persistent_key(
                "design:permutation_budget_preset", scope="design", options=budget_options
            ),
        )
        budget_map = {
            "Quick check (100 permutations)": 100,
            "Exploratory (1000 permutations)": DEFAULT_N_PERMUTATIONS,
            "Manuscript (5000 permutations)": 5000,
        }
        if budget_choice == "Custom":
            n_perms = int(st.number_input(
                "Number of Permutations (B)",
                10,
                10000,
                int(DEFAULT_N_PERMUTATIONS),
                100,
                key=persistent_key("design:number_of_permutations_b", scope="design"),
            ))
        else:
            n_perms = int(budget_map.get(budget_choice, DEFAULT_N_PERMUTATIONS))
        if operator_choice in ("bh_fdr", "bonferroni"):
            st.caption(
                "Parametric method: the permutation budget is not used by the selected test."
            )

        alpha_options = [0.001, 0.01, 0.05, 0.1]
        alpha = st.selectbox(
            "Significance level",
            alpha_options,
            index=2,
            format_func=lambda value: f"{value:g}",
            key=persistent_key("design:significance_level_alpha", scope="design", options=alpha_options),
        )
        if tested_tail is None:
            st.caption(
                "Two-sided family: α is shared by both directions — detections in either "
                "direction are FWER-controlled at α jointly."
            )
        else:
            st.caption(
                f"One-sided family ({tested_tail}): α applies to the tested direction only; "
                "the other direction is not tested."
            )

        with st.expander("Sensitivity analysis", expanded=False):
            run_sensitivity = st.checkbox(
                "Include Sensitivity Companion Analysis",
                value=False,
                help="Run both the chosen method and a companion baseline method sequentially to compare results in Tab 3.",
                key=persistent_key("design:include_sensitivity_companion_analysis", scope="design"),
            )
            if run_sensitivity:
                all_methods = {
                    "tfnbs": "TFNBS (Threshold-Free NBS)",
                    "ni_tfnbs": "NI-TFNBS (Network-Informed TFNBS)",
                    "fbc_tfnbs": "FBC-TFNBS (Louvain Prior TFNBS)",
                    "cnbs": "CNBS (Constrained NBS)",
                    "nbs": "NBS (Classic Network-Based Statistic)",
                    "tstat": "TSTAT (Max-t statistic max-permutation)",
                    "bh_fdr": "FDR (Benjamini-Hochberg False Discovery Rate)",
                }
                comp_options = [key for key in all_methods if key != operator_choice]
                companion_map = {
                    "tfnbs": "tstat",
                    "ni_tfnbs": "tstat",
                    "fbc_tfnbs": "tfnbs",
                    "cnbs": "tfnbs",
                    "nbs": "tfnbs",
                    "tstat": "tfnbs",
                    "bh_fdr": "tfnbs",
                }
                default_comp = companion_map.get(operator_choice, comp_options[0])
                default_idx = comp_options.index(default_comp) if default_comp in comp_options else 0
                comp_method = st.selectbox(
                    "Select Companion Baseline Method:",
                    comp_options,
                    index=default_idx,
                    format_func=lambda value: all_methods[value],
                    help="The baseline method to run sequentially alongside your primary method for comparison.",
                    key=persistent_key(
                        "design:select_companion_baseline_method", scope="design", options=comp_options
                    ),
                )
                with st.container(border=True):
                    st.markdown("**Companion Method Parameters**")
                    if comp_method in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
                        comp_e = st.number_input(
                            "Companion Extent exponent (E)",
                            0.1,
                            2.0,
                            float(DEFAULT_EXTENT_EXPONENT),
                            0.05,
                            key=persistent_key("comp_e", scope="design"),
                        )
                        comp_h = st.number_input(
                            "Companion Height exponent (H)",
                            1.0,
                            5.0,
                            float(DEFAULT_HEIGHT_EXPONENT),
                            0.1,
                            key=persistent_key("comp_h", scope="design"),
                        )
                        comp_integration = st.selectbox(
                            "Companion integration",
                            integration_options,
                            index=integration_options.index(default_integration),
                            key=persistent_key("comp_integration", scope="design", options=integration_options),
                        )
                        comp_n = (
                            st.number_input(
                                "Companion Integration steps (n)",
                                1,
                                10000,
                                default_n_grid,
                                1,
                                key=persistent_key("comp_n", scope="design"),
                            )
                            if comp_integration == "right-grid"
                            else DEFAULT_N_THRESHOLDS_PERMUTATION
                        )
                        comp_start = st.number_input(
                            "Companion start threshold (t)",
                            0.0,
                            100.0,
                            float(DEFAULT_START_THRESHOLD),
                            0.05,
                            key=persistent_key("comp_start", scope="design"),
                        )
                        comp_kwargs["e"] = comp_e
                        comp_kwargs["h"] = comp_h
                        comp_kwargs["n"] = comp_n
                        comp_kwargs["start_thres"] = comp_start
                        if comp_method == "fbc_tfnbs":
                            comp_m_min = st.number_input(
                                "Companion Minimum block size (m_min)",
                                1,
                                100,
                                int(DEFAULT_MIN_CLUSTER_SIZE),
                                1,
                                key=persistent_key("comp_m_min", scope="design"),
                            )
                            comp_kwargs["min_cluster_size"] = comp_m_min
                        elif comp_method == "ni_tfnbs":
                            comp_ni_norm = st.selectbox(
                                "Companion Normalization",
                                ["sqrt", "none"],
                                index=0,
                                key=persistent_key("comp_ni_norm", scope="design"),
                            )
                            comp_kwargs["normalization"] = comp_ni_norm
                    elif comp_method == "nbs":
                        comp_tau = st.number_input(
                            "Companion Cluster-forming threshold (tau)",
                            0.0,
                            10.0,
                            float(DEFAULT_NBS_THRESHOLD),
                            0.1,
                            key=persistent_key("comp_tau", scope="design"),
                        )
                        comp_kwargs["threshold"] = comp_tau
                        comp_nbs_stat = st.selectbox(
                            "Companion NBS statistic",
                            nbs_stat_options,
                            index=nbs_stat_options.index(DEFAULT_NBS_STAT),
                            key=persistent_key("comp_nbs_stat", scope="design", options=nbs_stat_options),
                        )
                        comp_kwargs["nbs_stat"] = comp_nbs_stat

            from conninfpy.interpret.motion_qc import FD_COLUMN_CANDIDATES, detect_fd_column

            motion_qc_enabled = st.checkbox(
                "Add descriptive motion / QC–FC side-car (computed before inference)",
                value=False,
                key=persistent_key(di.MOTION_QC_WIDGET, scope="design"),
                help=(
                    "Opt-in, descriptive only: Spearman associations of edge values with mean "
                    "framewise displacement (per edge and per subject), NaN/negative edge shares "
                    "with denominators, and (with known atlas coordinates) a distance association. "
                    "No p-values, no subjects/edges excluded, and the inference result is "
                    "bit-identical with it on or off."
                ),
            )
            if motion_qc_enabled:
                auto_label = "auto-detect (" + " / ".join(FD_COLUMN_CANDIDATES) + ")"
                fd_options = [auto_label] + di._motion_qc_fd_candidates(pheno_df)
                fd_choice = st.selectbox(
                    "FD column (mean framewise displacement, mm)",
                    fd_options,
                    index=0,
                    key=persistent_key(di.MOTION_QC_FD_WIDGET, scope="design", options=fd_options),
                )
                motion_qc_fd_col = None if fd_choice == auto_label else fd_choice
                if detect_fd_column(pheno_df) is None and motion_qc_fd_col is None:
                    st.caption(
                        "No Motion_FD / func_mean_fd column found: the diagnostic will be saved "
                        "with an explicit `fd_unavailable` reason and no FD is invented."
                    )
                else:
                    st.caption(
                        "FD is taken from the phenotype column in millimetres; the Power vs "
                        "Jenkinson convention is not guessed and no FD is recomputed from ROI time series."
                    )

                preview_key = di._motion_qc_preview_key(
                    test_type, question_choice, motion_qc_fd_col,
                    group_col, ref_group, target_group, interest_var,
                    condition_col, baseline_val, target_val, subject_col,
                    st.session_state.get("loaded_settings_hash"),
                    tuple(st.session_state.get("roi_indices") or ()),
                    tuple(paired_confound_cols or ()),
                )
                preview_col1, preview_col2 = st.columns([1, 1])
                compute_preview = preview_col1.button(
                    "Compute motion / QC–FC preview (no inference)",
                    key="motion_qc_preview_btn",
                    width="stretch",
                )
                if compute_preview:
                    try:
                        from conninfpy.interpret.report import motion_qc_markdown

                        Y_prev = st.session_state.connectivity_data.copy()
                        atlas_prev = active_analysis_atlas(base_atlas)
                        if st.session_state.get("roi_indices") is not None:
                            roi_prev = st.session_state.roi_indices
                            Y_prev = Y_prev[:, roi_prev][:, :, roi_prev]
                            atlas_prev = st.session_state.sub_atlas
                        prev_arrays = di._build_design_arrays(
                            Y_prev,
                            st.session_state.pheno_df,
                            test_type=test_type,
                            question_choice=question_choice,
                            group_col=group_col,
                            ref_group=ref_group,
                            target_group=target_group,
                            interest_var=interest_var,
                            confound_vars=confound_vars,
                            site_col=site_col,
                            condition_col=condition_col,
                            subject_col=subject_col,
                            baseline_val=baseline_val,
                            target_val=target_val,
                            paired_confound_cols=paired_confound_cols,
                            require_paired_bijection=(test_type == "paired"),
                        )
                        if prev_arrays["n_dropped"] > 0:
                            st.warning(
                                f"⚠️ **Missing Data Excluded:** {prev_arrays['n_dropped']} "
                                "subject(s) would be dropped for the selected model variables."
                            )
                        if prev_arrays.get("n_pairs_dropped_confound"):
                            st.warning(
                                "⚠️ **Pairs excluded for missing condition-specific confounds:** "
                                f"{prev_arrays['n_pairs_dropped_confound']} subject pair(s) would be excluded."
                            )
                        prev_fd_col = motion_qc_fd_col or detect_fd_column(prev_arrays["pheno_filtered"])
                        prev_spec = di._motion_qc_spec_from_arrays(
                            prev_arrays,
                            test_type=test_type,
                            question_choice=question_choice,
                            fd_col=prev_fd_col,
                            subject_col=subject_col,
                            group_col=group_col,
                            ref_group=ref_group,
                            target_group=target_group,
                            baseline_val=baseline_val,
                            target_val=target_val,
                        )
                        prev_scale = {"correlation": "r", "fisher_z": "z"}.get(
                            st.session_state.get("connectivity_data_kind")
                        )
                        prev_preview = di._motion_qc_preview(
                            prev_spec,
                            test_type,
                            prev_arrays["Y"] if test_type != "two-sample" else None,
                            prev_arrays["group1"],
                            prev_arrays["group2"],
                            atlas=atlas_prev,
                            scale=prev_scale,
                        )
                        st.session_state["motion_qc_preview"] = prev_preview
                        st.session_state["motion_qc_preview_key"] = preview_key
                    except Exception as exc:
                        st.warning(f"Motion / QC–FC preview could not be computed: {exc}")

                cached_preview = st.session_state.get("motion_qc_preview")
                cached_key = st.session_state.get("motion_qc_preview_key")
                if cached_preview is not None and cached_key == preview_key:
                    from conninfpy.interpret.report import motion_qc_markdown

                    with st.expander(
                        "Motion / QC–FC preview (descriptive; computed before any inference)",
                        expanded=True,
                    ):
                        st.caption(
                            "Computed from the rows this design would analyse, without running "
                            "inference; the same diagnostic is saved with the result."
                        )
                        st.markdown(motion_qc_markdown(cached_preview))
                elif cached_preview is not None:
                    st.caption(
                        "A stored motion/QC–FC preview belongs to a different design; "
                        "compute it again to see the current one."
                    )

        with st.expander("Execution options", expanded=False):
            accel_options = ["none", "gpd", "gamma"]
            default_accel = "none" if DEFAULT_ACCELERATION is None else DEFAULT_ACCELERATION
            acceleration_choice = st.selectbox(
                "Tail Acceleration",
                accel_options,
                index=accel_options.index(default_accel),
                key=persistent_key("design:tail_acceleration", scope="design", options=accel_options),
            )
            use_mp = st.checkbox(
                "Parallel Execution (Multiprocessing)",
                value=True,
                key=persistent_key("design:parallel_execution_multiprocessing", scope="design"),
            )
            worker_options = ["auto", "1", "2", "4", "8"]
            workers_choice = st.selectbox(
                "Worker Processes",
                worker_options,
                index=0,
                key=persistent_key("design:worker_processes", scope="design", options=worker_options),
                help=(
                    "auto = available CPUs, capped at the number of planned permutations. "
                    "Each pool worker uses one BLAS/OpenMP thread. The run plan records the "
                    "requested value and the engine-resolved worker count."
                ),
            )
            n_processes = None if workers_choice == "auto" else int(workers_choice)
            st.caption(
                "Resource measurements come only from the small bounded local benchmark "
                "recorded in the NETSTAT-27 evidence note (<=24 observations, <=64 permutations, "
                "<=2 workers); they are not universal limits. For large runs use the CLI "
                "(`conninfpy run`) and set n_processes explicitly."
            )
            seed_val = int(st.number_input(
                "Random Seed",
                1,
                10000,
                42,
                key=persistent_key("design:random_seed", scope="design"),
            ))

            st.markdown("**Method parameters**")
            if operator_choice in ("tfnbs", "ni_tfnbs", "fbc_tfnbs"):
                integration = st.selectbox(
                    "Integration",
                    integration_options,
                    index=integration_options.index(default_integration),
                    key=persistent_key("design:integration_mode", scope="design", options=integration_options),
                )
                n_steps = (
                    st.number_input(
                        "Integration steps (n)",
                        1,
                        10000,
                        default_n_grid,
                        1,
                        key=persistent_key("design:integration_steps_n", scope="design"),
                    )
                    if integration == "right-grid"
                    else DEFAULT_N_THRESHOLDS_PERMUTATION
                )
                start = st.number_input(
                    "Start threshold (t)",
                    0.0,
                    100.0,
                    float(DEFAULT_START_THRESHOLD),
                    0.05,
                    key=persistent_key("design:start_threshold", scope="design"),
                )
                op_kwargs["n"] = n_steps
                op_kwargs["start_thres"] = start
                grid_enabled = st.checkbox(
                    "E/H sensitivity grid (descriptive)",
                    value=False,
                    key=persistent_key("design:eh_sensitivity_grid", scope="design"),
                    help=(
                        "Evaluate several (E, H) cells in one run. The engine pairs the two "
                        "lists element-wise, so they must have the same length. Only the cell "
                        "declared as primary BEFORE the run carries the confirmatory claim; "
                        "every other cell is descriptive sensitivity."
                    ),
                )
                if grid_enabled:
                    grid_e_text = st.text_input(
                        "Extent exponents (E), comma-separated",
                        value=f"{float(e_exp):g}, {min(2.0, float(e_exp) + 0.5):g}",
                        key=persistent_key("design:eh_grid_e_values", scope="design"),
                    )
                    grid_h_text = st.text_input(
                        "Height exponents (H), comma-separated",
                        value=f"{float(h_exp):g}, {min(5.0, float(h_exp) + 1.0):g}",
                        key=persistent_key("design:eh_grid_h_values", scope="design"),
                    )
                    e_values, e_err = di._parse_float_list(grid_e_text)
                    h_values, h_err = di._parse_float_list(grid_h_text)
                    grid_errors = [err for err in (e_err, h_err) if err]
                    if not grid_errors:
                        grid_errors = di._validate_eh_grid(
                            e_values, h_values, (0.1, 2.0), (1.0, 5.0)
                        )
                    for err in grid_errors:
                        st.error(f"❌ **E/H grid:** {err}")
                    if not grid_errors:
                        cell_labels = [
                            f"Cell {k}: E={e:g}, H={h:g}"
                            for k, (e, h) in enumerate(zip(e_values, h_values, strict=True))
                        ]
                        default_primary = next(
                            (
                                k for k, (e, h) in enumerate(zip(e_values, h_values, strict=True))
                                if np.isclose(e, float(e_exp))
                                and np.isclose(h, float(h_exp))
                            ),
                            0,
                        )
                        primary_label = st.selectbox(
                            "Declared primary cell (fixed before the run)",
                            cell_labels,
                            index=default_primary,
                            key=persistent_key(
                                "design:eh_grid_primary_cell", scope="design", options=cell_labels
                            ),
                        )
                        primary_idx = cell_labels.index(primary_label)
                        op_kwargs["e"] = [float(v) for v in e_values]
                        op_kwargs["h"] = [float(v) for v in h_values]
                        grid_e_values = [float(v) for v in e_values]
                        grid_h_values = [float(v) for v in h_values]
                        primary_cell_decl = {
                            "e": float(e_values[primary_idx]),
                            "h": float(h_values[primary_idx]),
                            "param_idx": int(primary_idx),
                            "selection": "declared_before_run",
                        }
                        st.caption(
                            "Descriptive sensitivity only: the grid does not create a corrected "
                            "family-wise conclusion. Only the declared primary cell carries the "
                            "confirmatory claim; the other cells are sensitivity analyses and a "
                            "cell chosen after seeing the results cannot be reported as the primary "
                            "result. No p-based automatic selection is performed."
                        )
                    st.caption("The companion method keeps its own scalar E/H.")
                if operator_choice == "fbc_tfnbs":
                    m_min = st.number_input(
                        "Minimum block size (m_min)",
                        1,
                        100,
                        int(DEFAULT_MIN_CLUSTER_SIZE),
                        1,
                        key=persistent_key("design:minimum_block_size_m_min", scope="design"),
                    )
                    op_kwargs["min_cluster_size"] = m_min
                elif operator_choice == "ni_tfnbs":
                    ni_norm = st.selectbox(
                        "Normalization",
                        ["sqrt", "none"],
                        index=0,
                        key=persistent_key("design:normalization", scope="design"),
                    )
                    op_kwargs["normalization"] = ni_norm
            elif operator_choice == "nbs":
                tau = st.number_input(
                    "Cluster-forming threshold (tau)",
                    0.0,
                    10.0,
                    float(DEFAULT_NBS_THRESHOLD),
                    0.1,
                    key=persistent_key("design:cluster_forming_threshold_tau", scope="design"),
                )
                op_kwargs["threshold"] = tau
                nbs_stat = st.selectbox(
                    "NBS statistic",
                    nbs_stat_options,
                    index=nbs_stat_options.index(DEFAULT_NBS_STAT),
                    key=persistent_key("design:nbs_statistic", scope="design", options=nbs_stat_options),
                )
                op_kwargs["nbs_stat"] = nbs_stat

            if operator_choice in ("ni_tfnbs", "fbc_tfnbs", "cnbs"):
                if is_public_mode():
                    st.caption("Server paths for SC priors are disabled in public mode.")
                else:
                    sc_prior_path = st.text_input(
                        "SC Prior Matrix (.npy) (Overrides Atlas)",
                        value="",
                        help=(
                            "Supply an empirical structural connectivity matrix to derive "
                            "data-driven Louvain communities instead of using fixed atlas networks."
                        ),
                        key=persistent_key(
                            "design:sc_prior_matrix_npy_overrides_atlas", scope="design"
                        ),
                    )

            st.markdown("**Tested edge family (optional)**")
            st.caption(
                "A boolean N×N mask restricts which edges enter the tested family: the "
                "permutation max-statistic is then calibrated on those edges only. It is not "
                "an ROI subset and not an SC community label vector."
            )
            edge_mask_upload = st.file_uploader(
                "Edge family mask (.npy)", type=["npy"], key="design:edge_family_mask_upload"
            )
            if edge_mask_upload is not None:
                try:
                    candidate_mask = np.load(
                        io.BytesIO(edge_mask_upload.getvalue()), allow_pickle=False
                    )
                except Exception as exc:
                    st.error(f"❌ **Edge mask:** the file is not a readable .npy array ({exc}).")
                else:
                    st.session_state["design:edge_mask_array"] = np.asarray(candidate_mask)
                    st.session_state["design:edge_mask_source"] = getattr(
                        edge_mask_upload, "name", "upload.npy"
                    )
                    persistent_key("design:edge_mask_array", scope="design")
                    persistent_key("design:edge_mask_source", scope="design")
            retained_mask = st.session_state.get("design:edge_mask_array")
            if retained_mask is not None:
                retained_arr = np.asarray(retained_mask)
                try:
                    retained_facts = di._edge_mask_metadata(
                        retained_arr, st.session_state.get("design:edge_mask_source")
                    )
                except ValueError as exc:
                    st.error(
                        f"❌ **Edge family mask:** {exc}. The stored mask is not a "
                        "tested-family mask; the run is blocked until it is replaced or removed."
                    )
                else:
                    st.caption(
                        "Retained mask "
                        f"`{st.session_state.get('design:edge_mask_source')}` — shape "
                        f"{retained_facts['shape'][0]}×{retained_facts['shape'][1]}, "
                        f"{retained_facts['eligible_edges']} eligible edges, sha256 "
                        f"{retained_facts['sha256'][:16]}…"
                    )
                if st.button("Remove retained edge mask", key="design:edge_mask_clear"):
                    st.session_state.pop("design:edge_mask_array", None)
                    st.session_state.pop("design:edge_mask_source", None)
                    st.rerun()


    # ------------------------------------------------------------------
    # Right column: run summary, validation, export and status
    # ------------------------------------------------------------------
    with col_right:
        is_fisher_z = data_is_fisher_z()
        if is_fisher_z:
            clip_note = st.session_state.get("last_fisher_clip_note")
            if clip_note:
                st.warning(clip_note)
        else:
            st.warning(
                "⚠️ **Input scale: raw correlation.** Inference runs on the correlations as "
                "loaded; no Fisher z is applied automatically. Fisher r-to-z is usually "
                "recommended (it stabilises the variance); apply it here to analyse z values."
            )
            if st.button("⚡ Apply Fisher-z now", key="apply_fisher_z_btn"):
                try:
                    from conninfpy import fisher_r_to_z
                    from conninfpy._prepare import make_fisher_entry
                    z, fisher_report = fisher_r_to_z(
                        st.session_state.connectivity_data,
                        clip_r=0.9999,
                        return_report=True,
                    )
                except ValueError as exc:
                    st.error(f"Fisher r-to-z not applied: {exc}")
                else:
                    st.session_state.connectivity_data = z
                    st.session_state.connectivity_data_kind = "fisher_z"
                    clear_downstream_results()
                    st.session_state["last_fisher_clip_note"] = fisher_clip_note(fisher_report)
                    st.session_state["dataset_fisher_history"] = [make_fisher_entry(
                        stage="app_design_button", scope="dataset_in_memory", report=fisher_report
                    )]
                    st.success("Fisher r-to-z transform applied to dataset in-memory!")
                    st.rerun()

        summary_head_slot = st.container()
        summary_body_slot = st.container()
        validation_box = st.container()

        est_str = "N/A"
        if st.session_state.connectivity_data is not None:
            N_sub = st.session_state.connectivity_data.shape[0]
            V_nodes = st.session_state.connectivity_data.shape[1]
            est_str = di._estimate_runtime_range(
                n_subjects=N_sub,
                n_nodes=V_nodes,
                n_permutations=n_perms,
                test_type=test_type,
                method=operator_choice,
                use_mp=use_mp,
                run_sensitivity=run_sensitivity,
            )

        prelaunch_summary = di._build_prelaunch_design_qc_summary(
            pheno_df,
            st.session_state.connectivity_data,
            question_choice=question_choice,
            test_type=test_type,
            group_col=group_col,
            ref_group=ref_group,
            target_group=target_group,
            interest_var=interest_var,
            subject_col=subject_col,
            condition_col=condition_col,
            baseline_val=baseline_val,
            target_val=target_val,
            confound_vars=confound_vars,
            site_col=site_col,
            harmonization_choice=harmonization_choice,
            roi_indices=st.session_state.get("roi_indices"),
        )
        from conninfpy._shared.preflight import preflight_facts

        selected_levels = (
            [baseline_val, target_val]
            if test_type == "paired"
            else [ref_group, target_group]
            if question_choice == "Group Difference"
            else []
        )
        model_design = {
            "type": test_type,
            "condition": condition_col,
            "levels": selected_levels,
            "interest": group_col if test_type == "glm" and question_choice == "Group Difference" else interest_var,
            "interest_reference": ref_group if test_type == "glm" and question_choice == "Group Difference" else None,
            "confounds": confound_vars,
            "sites": site_col,
        }
        samples = prelaunch_summary["sample_counts"]
        used = (
            samples.get("Paired Subjects")
            if test_type == "paired"
            else samples.get("Total in Contrast", samples.get("Subjects", prelaunch_summary["n_complete_rows"]))
        )
        id_col = subject_col or next(
            (c for c in pheno_df.columns if str(c).lower() in ("subject_id", "participant_id", "sub_id", "id")),
            None,
        )
        ids = pheno_df[id_col].tolist() if id_col and id_col in pheno_df else None
        snapshot = st.session_state.get("dataset_preflight_before_cleanup")
        dataset_facts = SimpleNamespace(
            pheno=pheno_df,
            subject_ids=ids,
            condition_column=condition_col,
            provenance={"preflight_before_cleanup": snapshot},
        )
        fact_summary = {
            "n_subjects_in_data": len(pheno_df),
            "n_subjects_used": used,
            "n_pairs_used": used if test_type == "paired" else None,
            "n_dropped": (
                (len(pheno_df) - 2 * used)
                if test_type == "paired" and used is not None
                else len(pheno_df) - (used or 0)
            ),
            "n_regions": st.session_state.connectivity_data.shape[-1],
        }
        shared_check = preflight_facts(
            dataset_facts,
            {"design": model_design, "inference": {"method": operator_choice}, "alpha": alpha},
            fact_summary,
            active_analysis_atlas(base_atlas),
        )
        prelaunch_summary["shared_preflight"] = shared_check

        # Live preview validation (also feeds the Summary badge).
        preview = build_live_design_preview(
            st.session_state.connectivity_data,
            pheno_df,
            question_choice=question_choice,
            test_type=test_type,
            var_equal=var_equal,
            group_col=group_col,
            ref_group=ref_group,
            target_group=target_group,
            interest_var=interest_var,
            confound_vars=confound_vars,
            site_col=site_col,
            condition_col=condition_col,
            subject_col=subject_col,
            baseline_val=baseline_val,
            target_val=target_val,
            paired_confound_cols=paired_confound_cols,
            harmonization_choice=harmonization_choice,
            missing_policy=missing_policy,
            min_coverage=min_coverage,
            roi_indices=st.session_state.get("roi_indices"),
        )

        has_blocking_errors = False
        with validation_box:
            if cfg.get("model_error"):
                st.error(f"❌ **Design:** {cfg['model_error']}")
                has_blocking_errors = True
            if not preview.get("ok"):
                for message in preview.get("errors") or []:
                    st.error(f"❌ **Design:** {message}")
                has_blocking_errors = True
            elif preview.get("contrast_estimable") is False:
                st.error(
                    "❌ **Contrast not estimable:** the selected contrast is not estimable from "
                    "the current design matrix (rank-deficient or aliased). Adjust the model "
                    "in Design before running."
                )
                has_blocking_errors = True
            for message in prelaunch_summary.get("warnings", []):
                st.warning(message)
            if shared_check["errors"]:
                for error in shared_check["errors"]:
                    st.error(f"❌ **Preflight:** {error}")
            for message in preview.get("warnings", []):
                if message not in prelaunch_summary.get("warnings", []):
                    st.warning(message)

            if question_choice == "Paired Condition" and subject_col is None:
                st.error("❌ **Subject Column Required:** A subject ID column must be selected for paired condition contrasts.")
                has_blocking_errors = True

            if test_type == "paired" and subject_col and condition_col:
                precheck_cols = [c for c in (condition_col, subject_col, site_col) if c]
                frame_precheck = pheno_df.dropna(subset=precheck_cols)
                paired_problems = di._paired_design_violations(
                    frame_precheck, condition_col, subject_col, baseline_val, target_val
                )
                if paired_problems:
                    st.error(
                        "❌ **Paired design is not a one-to-one subject match:** "
                        + " | ".join(paired_problems)
                        + " Nothing is dropped or matched by row position; fix the "
                        "subject IDs before running."
                    )
                    has_blocking_errors = True
                else:
                    n_verified_pairs = int((frame_precheck[condition_col] == baseline_val).sum())
                    st.caption(
                        f"Paired design verified: {n_verified_pairs} subject(s) measured in both "
                        f"{baseline_val!r} and {target_val!r}; condition A order is preserved and "
                        "condition B is matched by subject ID."
                    )

            atlas = active_analysis_atlas(base_atlas)
            data_nodes = (
                st.session_state.connectivity_data.shape[1]
                if st.session_state.connectivity_data is not None
                else None
            )
            analysis_nodes = (
                len(st.session_state.roi_indices)
                if st.session_state.roi_indices is not None
                else data_nodes
            )
            if atlas is not None and st.session_state.connectivity_data is not None:
                if len(atlas) != analysis_nodes:
                    st.error(
                        f"❌ **Atlas/Data Mismatch:** Active data has {analysis_nodes} analysis ROIs, "
                        f"but atlas metadata has {len(atlas)} rows."
                    )
                    has_blocking_errors = True

            if st.session_state.get("design:edge_mask_array") is not None:
                from conninfpy.stats.pairwise import _check_edge_mask

                try:
                    validated_mask = _check_edge_mask(
                        np.asarray(st.session_state["design:edge_mask_array"]),
                        int(analysis_nodes) if analysis_nodes else 0,
                    )
                except Exception as exc:
                    st.error(
                        "❌ **Edge family mask:** "
                        f"{exc} The mask must be a boolean symmetric N×N array for the "
                        f"{analysis_nodes} analysis ROIs."
                    )
                    has_blocking_errors = True
                else:
                    edge_mask_plan = di._edge_mask_metadata(
                        validated_mask, st.session_state.get("design:edge_mask_source")
                    )
                    if operator_choice not in ("tfnbs", "ni_tfnbs", "nbs", "tstat"):
                        st.error(
                            "❌ **Edge family mask:** the engine supports a tested-edge "
                            f"family only for TFNBS, NI-TFNBS, NBS and t-stat; not for `{operator_choice}`."
                        )
                        has_blocking_errors = True
                    elif missing_policy == "available_case":
                        st.error(
                            "❌ **Edge family mask + available-case:** the engine rejects "
                            "a tested-family mask combined with available-case missing "
                            "handling. Choose complete-case or run without the mask."
                        )
                        has_blocking_errors = True
                    elif test_type == "glm" or (test_type == "paired" and paired_confound_cols):
                        st.error(
                            "❌ **Edge family mask + GLM design:** the GLM route (covariates, "
                            "or paired condition-specific confounds) has no edge-mask support in "
                            "the engine. Run the mask with the paired or two-sample contrast, or without covariates."
                        )
                        has_blocking_errors = True
                    else:
                        edge_mask_array = validated_mask
                        st.info(
                            "✅ **Tested edge family:** "
                            f"{edge_mask_plan['eligible_edges']} of "
                            f"{int(analysis_nodes) * (int(analysis_nodes) - 1) // 2} edges are "
                            "eligible; the family-wise correction applies to them only."
                        )

            use_sc_prior = False
            sc_net_labels = None
            if operator_choice in ("ni_tfnbs", "fbc_tfnbs", "cnbs"):
                if sc_prior_path:
                    try:
                        sc = np.load(sc_prior_path)
                        import networkx as nx
                        W_pos = np.where(sc > 0, sc, 0.0)
                        G = nx.from_numpy_array(W_pos)
                        communities = nx.community.louvain_communities(G, weight="weight", seed=seed_val)
                        sc_net_labels = np.empty(sc.shape[0], dtype=np.int_)
                        for idx, comm in enumerate(communities):
                            for node in comm:
                                sc_net_labels[node] = idx
                        use_sc_prior = True
                    except Exception as exc:
                        st.error(f"❌ **SC Prior Error:** Failed to process SC matrix. {exc}")
                        has_blocking_errors = True
                if not use_sc_prior:
                    if not atlas_has_networks(atlas):
                        st.error(
                            "❌ **Network Labels Required:** Selected network-informed method "
                            "requires an atlas with valid network labels, or a valid SC Prior Matrix."
                        )
                        has_blocking_errors = True

            if run_sensitivity and comp_method in ("ni_tfnbs", "fbc_tfnbs", "cnbs"):
                if not use_sc_prior and not atlas_has_networks(atlas):
                    st.error(
                        "❌ **Companion Method Requires Networks:** Choose a non-network-informed "
                        "companion, provide atlas networks, or provide an SC Prior Matrix."
                    )
                    has_blocking_errors = True

            if site_col is not None and recipe_choice == "No site handling":
                st.warning(
                    "⚠️ **Uncorrected Sites:** Scanner site variable exists, but no site handling "
                    "was chosen. Results may contain site confounds."
                )

            # Retained mask metadata (invalid retained masks were reported above).
            if st.session_state.get("design:edge_mask_array") is not None and edge_mask_plan_error is None:
                if "design:edge_mask_array" in st.session_state and edge_mask_array is None:
                    try:
                        edge_mask_plan = di._edge_mask_metadata(
                            st.session_state["design:edge_mask_array"],
                            st.session_state.get("design:edge_mask_source"),
                        )
                    except ValueError as exc:
                        edge_mask_plan_error = str(exc)
                        edge_mask_plan = None
            if edge_mask_plan_error is not None and st.session_state.get("design:edge_mask_array") is not None:
                # Ensure the validation message is always present.
                if "square 2-D" in str(edge_mask_plan_error):
                    st.error(
                        "❌ **Edge family mask:** " + str(edge_mask_plan_error)
                        + ". The stored mask is not a tested-family mask; the run is blocked until it is replaced or removed."
                    )
                has_blocking_errors = True
            if st.session_state.get("design:edge_mask_array") is not None:
                if edge_mask_plan_error is not None:
                    st.markdown(
                        "**Tested edge family:** invalid retained mask — "
                        + str(edge_mask_plan_error)
                    )
                elif edge_mask_plan:
                    st.markdown(
                        "**Tested edge family:** edge family mask: "
                        f"{edge_mask_plan['eligible_edges']} eligible edges, sha256 "
                        f"{edge_mask_plan['sha256'][:12]}…"
                    )
                else:
                    st.markdown("**Tested edge family:** not validated — see errors above")

            run_enabled = not has_blocking_errors and not shared_check["errors"]

            launch_atlas = active_analysis_atlas(base_atlas)
            if st.session_state.get("roi_indices") is not None:
                launch_atlas = st.session_state.sub_atlas
            if edge_mask_array is not None:
                op_kwargs["edge_mask"] = edge_mask_array
            if operator_choice in ("ni_tfnbs", "fbc_tfnbs", "cnbs"):
                if use_sc_prior:
                    op_kwargs["net_labels"] = sc_net_labels
                elif launch_atlas is not None and atlas_has_networks(launch_atlas):
                    op_kwargs["net_labels"] = launch_atlas.network_index()
            final_op_kwargs = di._normalize_fact(op_kwargs)
            final_comp_kwargs = di._normalize_fact(comp_kwargs)
            cnbs_labels_for_resolution = (
                op_kwargs.get("net_labels") if operator_choice == "cnbs" else None
            )
            resolution_facts = _method_resolution_facts(
                operator_choice,
                n_perms=n_perms,
                alpha=alpha,
                acceleration=acceleration_choice,
                net_labels=cnbs_labels_for_resolution,
                n_nodes=analysis_nodes,
                missing_policy=missing_policy,
                data_qc_ok=not any(
                    ("Constant ROI" in str(w) or "Connectivity contains NaN" in str(w))
                    for w in (preview.get("warnings") or [])
                ),
            )
            for resolution_warning in resolution_facts["warnings"]:
                st.warning(resolution_warning)
            signature_phenotype = di._phenotype_fingerprint(st.session_state.get("pheno_df"))
            if "inference_task" not in st.session_state:
                st.session_state.inference_task = di.InferenceTask()
            task = st.session_state.inference_task
            _signature_data = st.session_state.get("connectivity_data")
            _signature_mask = st.session_state.get("design:edge_mask_array")
            job_signature = di._run_signature(
                loaded_settings_hash=st.session_state.get("loaded_settings_hash"),
                atlas_signature=st.session_state.get(
                    "loaded_atlas_signature", st.session_state.get("active_atlas_signature")
                ),
                data_id=id(_signature_data),
                data_shape=getattr(_signature_data, "shape", None),
                data_dtype=getattr(_signature_data, "dtype", None),
                roi_indices=st.session_state.get("roi_indices"),
                data_kind=st.session_state.get("connectivity_data_kind"),
                test_type=test_type,
                question_choice=question_choice,
                group_col=group_col,
                reference_group=ref_group,
                target_group=target_group,
                interest_var=interest_var,
                condition_col=condition_col,
                subject_col=subject_col,
                baseline_condition=baseline_val,
                target_condition=target_val,
                confounds=tuple(confound_vars or ()),
                condition_confounds=tuple(paired_confound_cols or ()),
                site_col=site_col,
                tested_tail=tested_tail,
                var_equal=var_equal,
                two_tailed=(tested_tail is None),
                method=operator_choice,
                acceleration=acceleration_choice,
                harmonization=harmonization_choice,
                site_recipe=recipe_choice,
                run_sensitivity=bool(run_sensitivity),
                comp_method=comp_method,
                grid_e=grid_e_values,
                grid_h=grid_h_values,
                primary_cell=primary_cell_decl,
                edge_mask=_signature_mask,
                edge_mask_plan=edge_mask_plan,
                missing_policy=missing_policy,
                min_coverage=min_coverage,
                n_permutations=n_perms,
                seed=seed_val,
                use_mp=bool(use_mp),
                n_processes=n_processes,
                motion_qc_enabled=bool(motion_qc_enabled),
                motion_qc_fd_col=motion_qc_fd_col,
                alpha=alpha,
                preprocessing=st.session_state.get("dataset_preprocessing"),
                fisher_history=st.session_state.get("dataset_fisher_history"),
                effective_site_recipe=effective_recipe_choice,
                use_sc_prior=bool(use_sc_prior),
                sc_prior_path=sc_prior_path,
                sc_net_labels=di._normalize_fact(sc_net_labels),
                phenotype=signature_phenotype,
                final_op_kwargs=final_op_kwargs,
                final_comp_kwargs=final_comp_kwargs,
            )
            di._invalidate_superseded_task(task, job_signature)

            draft_plan = _draft_plan_for_analysis(
                cfg,
                operator_choice=operator_choice,
                alpha=alpha,
                n_perms=n_perms,
                seed_val=seed_val,
                use_mp=use_mp,
                n_processes=n_processes,
                acceleration_choice=acceleration_choice,
                op_kwargs=final_op_kwargs,
                edge_mask_plan=edge_mask_plan,
                primary_cell_decl=primary_cell_decl,
                launch_atlas=launch_atlas,
                use_sc_prior=use_sc_prior,
                sc_net_labels=sc_net_labels,
                missing_design_rows_dropped=shared_check.get("design_dropped"),
            )
            export_plan = build_analyze_export_plan(
                draft_plan,
                st.session_state.get("dataset_info") or {},
                edge_family_mask=edge_mask_array,
                preflight=shared_check,
                connectivity_qc=prelaunch_summary.get("connectivity_qc"),
                public_mode=is_public_mode(),
            )
            render_cli_export_panel(
                export_plan,
                key_prefix="step2_preview",
                title="CLI and YAML export",
                expanded=False,
            )

            # Visible summary fields must match the draft plan / configuration export.
            direction_labels = effect_direction_labels({
                "question_type": question_choice,
                "target_group": target_group,
                "reference_group": ref_group,
                "target_condition": target_val,
                "baseline_condition": baseline_val,
                "interest_var": interest_var,
            })
            summary_head_slot.markdown(
                _render_run_summary_html(
                    cfg,
                    ready=run_enabled,
                    operator_choice=operator_choice,
                    tested_tail=tested_tail,
                    n_perms=n_perms,
                    alpha=alpha,
                    direction_labels=direction_labels,
                    resolution_facts=resolution_facts,
                ).split('<div class="run-summary-body">')[0],
                unsafe_allow_html=True,
            )
            for message in preview.get("warnings") or []:
                if "collinearity" in message.lower():
                    summary_head_slot.caption(f"⚠ {message}")
            body_html = _render_run_summary_html(
                cfg,
                ready=run_enabled,
                operator_choice=operator_choice,
                tested_tail=tested_tail,
                n_perms=n_perms,
                alpha=alpha,
                direction_labels=direction_labels,
                resolution_facts=resolution_facts,
            )
            summary_body_slot.markdown(body_html[body_html.index('<div class="run-summary-body">'):], unsafe_allow_html=True)
            caption_parts = list(resolution_facts["captions"])
            if not resolution_facts["parametric"]:
                caption_parts.append(f"rough runtime estimate: {est_str}")
            if preview.get("residual_df") is not None:
                caption_parts.append(f"design residual df = {preview.get('residual_df')}")
            if caption_parts:
                summary_body_slot.caption(" · ".join(caption_parts))
            if preview.get("inference_df_note"):
                summary_body_slot.caption(f"Degrees of freedom: {preview['inference_df_note']}")

        status_area = st.container()

    # Persistent action row: Back, Run and completed-results navigation.
    with st.container(key="analysis_actions"):
        back_col, spacer_col, run_col, results_col = st.columns([0.20, 0.36, 0.22, 0.22])
        with back_col:
            if st.button("← Back to Design", key="analysis_back_to_design", width="stretch"):
                st.session_state.next_tab = tabs_list[1]
                st.rerun()
        run_action = run_col
        results_action = results_col

    # ------------------------------------------------------------------
    # Task status, export/run handlers (copied launch semantics)
    # ------------------------------------------------------------------
    if task.status == "running":
        run_action.button(
            "⏳ Inference running…",
            disabled=True,
            key="run_inference_running",
            width="stretch",
        )
        if run_action.button(
            "⏹ Cancel run",
            key="cancel_inference_btn",
            width="stretch",
            help="Stop at the next permutation chunk boundary. No partial result is produced.",
        ):
            task.request_cancel("cancelled by the user")
            st.rerun()

        def render_running_status():
            current_task = st.session_state.inference_task
            if current_task.status != "running":
                if hasattr(st, "fragment"):
                    st.rerun(scope="app")
                st.rerun()
            st.info(f"⏳ **Status:** {current_task.progress_message}")
            done = int(getattr(current_task, "progress_done", 0) or 0)
            total = int(getattr(current_task, "progress_total", 0) or 0)
            stage = getattr(current_task, "progress_stage", None)
            if total > 0:
                st.progress(
                    min(1.0, done / total),
                    text=(
                        f"Completed permutations: {done} of {total}"
                        + (f" — stage: {stage}" if stage else "")
                    ),
                )
            elif di._task_cancel_requested(current_task):
                st.warning("Cancelling at the next permutation chunk boundary…")
            else:
                st.caption(
                    "Completed permutations: 0 — no permutation loop has started yet "
                    "(preparing data/design)."
                )
            st.markdown(f"""
            **Estimated remaining time:** `{est_str}`

            *   Permutations are running in the background; the count above advances at chunk
                boundaries, so it is a lower bound between updates.
            *   You can switch to other tabs while the job runs.
            *   This status checks automatically every 2 seconds.
            """)

        with status_area:
            st.fragment(run_every=2.0)(render_running_status)()
    elif task.status in ("cancelled", "invalidated"):
        status_area.warning(
            "⏹ **Inference cancelled.** "
            f"Reason: {task.cancel_reason or 'cancelled by the user'}. "
            "The run stopped at a permutation chunk boundary: no p-values, no edges and no "
            "analysis result were produced from the incomplete null distribution, so nothing "
            "can be saved or exported for this run. The previous completed result (if any) "
            "was cleared when this run started and is not restored."
        )
        if run_action.button(
            "Configure new run",
            key="run_inf_new_button",
            width="stretch",
        ):
            task.status = "idle"
            task.cancel_reason = None
            st.rerun()
    elif task.status in ("success", "failed"):
        if task.status == "success":
            status_area.info(f"Inference run complete. Current status: **{task.status.upper()}**")
        else:
            di._render_failed_inference(task)
            if st.button("Reset & Try Again", key="reset_failed_inf_task"):
                task.status = "idle"
                st.rerun()
        if run_action.button(
            "Configure new run",
            key="run_inf_new_button",
            width="stretch",
        ):
            task.status = "idle"
            task.cancel_reason = None
            st.rerun()
    else:
        if not run_enabled:
            status_area.warning(
                "Review the highlighted design, atlas or method settings before running inference."
            )
        if task.status == "idle" and st.session_state.inference_result is not None:
            status_area.info(
                "Completed results are preserved with their original run settings. "
                "Editing this draft does not change their exports or Visualize handoff."
            )
        btn_label = (
            "🚀 Run Multi-Method Inference (Primary + Companion)"
            if run_sensitivity
            else "Run analysis"
        )
        if run_action.button(
            btn_label,
            type="primary",
            disabled=not run_enabled,
            key="run_inference_btn",
            width="stretch",
            help=None if run_enabled else "Review the highlighted design, atlas or method settings before running inference.",
        ):
            try:
                Y = st.session_state.connectivity_data.copy()
                atlas = launch_atlas
                if st.session_state.roi_indices is not None:
                    roi_idx = st.session_state.roi_indices
                    Y = Y[:, roi_idx][:, :, roi_idx]
                pheno_df_run = st.session_state.pheno_df
                arrays = di._build_design_arrays(
                    Y,
                    pheno_df_run,
                    test_type=test_type,
                    question_choice=question_choice,
                    group_col=group_col,
                    ref_group=ref_group,
                    target_group=target_group,
                    interest_var=interest_var,
                    confound_vars=confound_vars,
                    site_col=site_col,
                    condition_col=condition_col,
                    subject_col=subject_col,
                    baseline_val=baseline_val,
                    target_val=target_val,
                    paired_confound_cols=paired_confound_cols,
                    require_paired_bijection=(test_type == "paired"),
                )
                if arrays["n_dropped"] > 0:
                    st.warning(
                        f"⚠️ **Missing Data Excluded:** Automatically dropped {arrays['n_dropped']} "
                        "subject(s) due to missing (`NaN`) values in selected model variables."
                    )
                if arrays.get("n_pairs_dropped_confound"):
                    st.warning(
                        "⚠️ **Pairs excluded for missing condition-specific confounds:** "
                        f"{arrays['n_pairs_dropped_confound']} subject pair(s) have no value for "
                        "the selected condition-specific confound column(s) in one of the two "
                        "conditions, so both rows were excluded before the run."
                    )
                Y_run = arrays["Y"]
                pheno_run = arrays["pheno_filtered"]
                interest = arrays["interest"]
                confounds = arrays["confounds"]
                group1 = arrays["group1"]
                group2 = arrays["group2"]
                sites = arrays["sites"]
                ids_group1 = arrays["ids_group1"]
                ids_group2 = arrays["ids_group2"]
                confounds_group1 = arrays["confounds_group1"]
                confounds_group2 = arrays["confounds_group2"]
                if di._normalize_fact(op_kwargs) != final_op_kwargs:
                    raise RuntimeError(
                        "op_kwargs changed after the launch signature was built; build the "
                        "signature from the final worker kwargs"
                    )
                if di._normalize_fact(comp_kwargs) != final_comp_kwargs:
                    raise RuntimeError(
                        "comp_kwargs changed after the launch signature was built; build the "
                        "signature from the final worker kwargs"
                    )
                design_facts = {
                    "n_paired_subjects": (int(group1.shape[0]) if test_type == "paired" else None),
                    "paired_subject_order": (
                        "condition A (baseline) phenotype order; condition B matched one-to-one by subject ID"
                        if test_type == "paired"
                        else None
                    ),
                    "condition_confound_cols": (
                        list(arrays.get("condition_confound_cols") or []) or None
                    ),
                    "n_pairs_dropped_confound": int(arrays.get("n_pairs_dropped_confound") or 0),
                    "missing_design_rows_dropped": int(arrays["n_dropped"]),
                    "sensitivity_grid": (
                        {
                            "e": [float(v) for v in grid_e_values],
                            "h": [float(v) for v in grid_h_values],
                            "n_cells": int(len(grid_e_values)),
                        }
                        if (grid_e_values and grid_h_values)
                        else None
                    ),
                }
                annotation_atlas = atlas_for_annotation(atlas, Y_run.shape[1])

                motion_qc_spec = None
                if motion_qc_enabled:
                    try:
                        fd_col = motion_qc_fd_col or detect_fd_column(pheno_run)
                        spec = di._motion_qc_spec_from_arrays(
                            arrays,
                            test_type=test_type,
                            question_choice=question_choice,
                            fd_col=fd_col,
                            subject_col=subject_col,
                            group_col=group_col,
                            ref_group=ref_group,
                            target_group=target_group,
                            baseline_val=baseline_val,
                            target_val=target_val,
                        )
                        native_scale = {"correlation": "r", "fisher_z": "z"}.get(
                            st.session_state.get("connectivity_data_kind")
                        )
                        preview_motion = di._motion_qc_preview(
                            spec,
                            test_type,
                            Y_run if test_type != "two-sample" else None,
                            group1,
                            group2,
                            atlas=atlas,
                            scale=native_scale,
                        )
                        motion_qc_spec = spec
                        st.session_state["motion_qc_preview"] = preview_motion
                        preview_key = di._motion_qc_preview_key(
                            test_type, question_choice, motion_qc_fd_col,
                            group_col, ref_group, target_group, interest_var,
                            condition_col, baseline_val, target_val, subject_col,
                            st.session_state.get("loaded_settings_hash"),
                            tuple(st.session_state.get("roi_indices") or ()),
                            tuple(paired_confound_cols or ()),
                        )
                        st.session_state["motion_qc_preview_key"] = preview_key
                    except Exception as exc:
                        st.warning(
                            f"Motion / QC–FC side-car could not be computed; the analysis will run without it: {exc}"
                        )
                        motion_qc_spec = None
                        st.session_state.pop("motion_qc_preview", None)
                        st.session_state.pop("motion_qc_preview_key", None)

                previous_task = task
                if getattr(previous_task, "status", "") == "running":
                    previous_task.request_cancel("superseded by a new run")
                task = di.InferenceTask()
                st.session_state.inference_task = task
                st.session_state["inference_generation"] = (
                    int(st.session_state.get("inference_generation", 0)) + 1
                )
                task.generation = int(st.session_state["inference_generation"])
                task.launch_signature = job_signature
                task.status = "running"
                task.progress_message = "Starting background inference thread..."
                st.session_state.inference_result = None
                st.session_state.edges_df = None
                st.session_state.companion_inference_result = None
                st.session_state.companion_edges_df = None
                st.session_state.companion_method = None
                st.session_state.run_plan = None
                st.session_state.annotation = None
                st.session_state.evidence_packet = None
                reset_widget_scopes("results", "annotation")
                t = threading.Thread(
                    target=di._run_inference_background,
                    kwargs=dict(
                        task=task,
                        Y=Y_run,
                        interest=interest,
                        confounds=confounds,
                        group1=group1,
                        group2=group2,
                        test_type=test_type,
                        sites=sites,
                        harmonization_choice=harmonization_choice,
                        operator_choice=operator_choice,
                        n_perms=n_perms,
                        seed_val=seed_val,
                        use_mp=use_mp,
                        acceleration_choice=acceleration_choice,
                        op_kwargs=op_kwargs,
                        run_sensitivity=run_sensitivity,
                        comp_method=comp_method,
                        comp_kwargs=comp_kwargs,
                        sc_net_labels=sc_net_labels,
                        use_sc_prior=use_sc_prior,
                        atlas=atlas,
                        annotation_atlas=annotation_atlas,
                        alpha=alpha,
                        question_choice=question_choice,
                        loaded_settings_hash=st.session_state.get("loaded_settings_hash"),
                        recipe_choice=recipe_choice,
                        effective_recipe_choice=effective_recipe_choice,
                        group_col=group_col,
                        ref_group=ref_group,
                        target_group=target_group,
                        interest_var=interest_var,
                        subject_col=subject_col,
                        condition_col=condition_col,
                        baseline_val=baseline_val,
                        target_val=target_val,
                        confound_vars=confound_vars,
                        site_col=site_col,
                        active_atlas_signature=st.session_state.get(
                            "loaded_atlas_signature", st.session_state.get("active_atlas_signature")
                        ),
                        data_kind=st.session_state.get("connectivity_data_kind"),
                        tested_tail=tested_tail,
                        var_equal=var_equal,
                        preprocessing=st.session_state.get("dataset_preprocessing"),
                        fisher_history=st.session_state.get("dataset_fisher_history"),
                        roi_indices=st.session_state.get("roi_indices"),
                        motion_qc=motion_qc_spec,
                        ids_group1=ids_group1 if test_type == "paired" else None,
                        ids_group2=ids_group2 if test_type == "paired" else None,
                        confounds_group1=confounds_group1,
                        confounds_group2=confounds_group2,
                        missing_policy=missing_policy,
                        min_coverage=min_coverage,
                        edge_mask_plan=edge_mask_plan,
                        primary_cell=primary_cell_decl,
                        design_facts=design_facts,
                        n_processes=n_processes,
                    ),
                )
                t.daemon = True
                t.start()
                st.rerun()
            except Exception as exc:
                if is_public_mode():
                    st.error("Failed to start background analysis. Check your inputs and try again.")
                else:
                    st.error(f"Failed to start background thread: {exc}")
                    st.exception(exc)

    # Publish finished background task results (same generation guards as before).
    if task.status == "success":
        current = st.session_state.get("inference_task") is task
        task_generation = int(getattr(task, "generation", 0))
        same_generation = (
            int(getattr(task, "finished_generation", task_generation)) == task_generation
            and int(st.session_state.get("inference_generation", task_generation)) == task_generation
        )
        if (
            current
            and same_generation
            and not di._task_cancel_requested(task)
            and st.session_state.inference_result is None
            and getattr(task, "result", None) is not None
        ):
            st.session_state.inference_result = task.result
            st.session_state.edges_df = task.edges
            st.session_state.companion_inference_result = task.comp_result
            st.session_state.companion_edges_df = task.comp_edges
            st.session_state.companion_method = (task.run_plan or {}).get("companion_method")
            st.session_state.run_plan = task.run_plan
            status_area.success("🎉 Connectivity inference completed successfully!")
            st.session_state.next_tab = tabs_list[3]
            st.rerun()

    if st.session_state.inference_result is not None and task.status != "running":
        with results_action:
            if st.button("Continue to Results →", key="design_continue_results", width="stretch"):
                st.session_state.next_tab = tabs_list[3]
                st.rerun()


def render_design_inference_view(base_atlas, tabs_list, *, analysis_only=False):
    """Render the approved Design or Analysis desktop page from one shared draft."""
    if analysis_only:
        _render_analysis_view(base_atlas, tabs_list)
    else:
        _render_design_view(base_atlas, tabs_list)
