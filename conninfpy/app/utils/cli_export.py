"""Accurate CLI command and replayable YAML export helpers for the Streamlit app.

Builds honest ``conninfpy compare`` and ``conninfpy run analysis.yaml``
exports from either the current Design draft or a finished run's ``run_plan``.
Never fabricates runnable commands for in-memory
uploads, synthetic datasets, missing disk paths, or unsupported flag
combinations.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import yaml

from conninfpy.app.utils.archive_export import build_replay_config
from conninfpy.app.utils.helpers import PROJECT_ROOT
from conninfpy.defaults import (
    DEFAULT_EXTENT_EXPONENT,
    DEFAULT_HEIGHT_EXPONENT,
    DEFAULT_MIN_CLUSTER_SIZE,
    DEFAULT_N_THRESHOLDS_PERMUTATION,
    DEFAULT_NBS_STAT,
    DEFAULT_NBS_THRESHOLD,
    DEFAULT_START_THRESHOLD,
)

_ALLOWED_COMPARE_METHODS = frozenset({
    "tfnbs",
    "ni_tfnbs",
    "fbc_tfnbs",
    "cnbs",
    "nbs",
    "tstat",
    "bh_fdr",
})

_COMPARE_METHOD_DEFAULTS: dict[str, dict[str, Any]] = {
    "tfnbs": {
        "e": float(DEFAULT_EXTENT_EXPONENT),
        "h": float(DEFAULT_HEIGHT_EXPONENT),
        "n": int(DEFAULT_N_THRESHOLDS_PERMUTATION) if DEFAULT_N_THRESHOLDS_PERMUTATION is not None else None,
        "start_thres": float(DEFAULT_START_THRESHOLD),
    },
    "ni_tfnbs": {
        "e": float(DEFAULT_EXTENT_EXPONENT),
        "h": float(DEFAULT_HEIGHT_EXPONENT),
        "n": int(DEFAULT_N_THRESHOLDS_PERMUTATION) if DEFAULT_N_THRESHOLDS_PERMUTATION is not None else None,
        "start_thres": float(DEFAULT_START_THRESHOLD),
        "normalization": "sqrt",
    },
    "fbc_tfnbs": {
        "e": float(DEFAULT_EXTENT_EXPONENT),
        "h": float(DEFAULT_HEIGHT_EXPONENT),
        "n": int(DEFAULT_N_THRESHOLDS_PERMUTATION) if DEFAULT_N_THRESHOLDS_PERMUTATION is not None else None,
        "start_thres": float(DEFAULT_START_THRESHOLD),
        "min_cluster_size": int(DEFAULT_MIN_CLUSTER_SIZE),
    },
    "cnbs": {},
    "nbs": {
        "threshold": float(DEFAULT_NBS_THRESHOLD),
        "nbs_stat": str(DEFAULT_NBS_STAT),
    },
    "tstat": {},
    "bh_fdr": {},
}


@dataclass(frozen=True)
class AnalyzeExportPlan:
    """Structured export summary for a Design draft or completed Results run."""

    yaml_status: str
    yaml_command: Optional[str]
    analysis_yaml: Optional[str]
    yaml_config: Optional[dict[str, Any]]
    yaml_reasons: list[str] = field(default_factory=list)
    yaml_prerequisites: list[dict[str, Any]] = field(default_factory=list)
    compare_status: str = "unavailable"
    compare_command: Optional[str] = None
    compare_argv: Optional[list[str]] = None
    compare_reasons: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def build_draft_run_plan(
    *,
    question_choice: str,
    design_family: str,
    method: str,
    alpha: float,
    n_permutations: int,
    seed: int,
    data_kind: Optional[str],
    group_col: Optional[str] = None,
    reference_group: Optional[str] = None,
    target_group: Optional[str] = None,
    interest_var: Optional[str] = None,
    subject_col: Optional[str] = None,
    condition_col: Optional[str] = None,
    baseline_condition: Optional[str] = None,
    target_condition: Optional[str] = None,
    confound_vars: Optional[Sequence[str]] = None,
    site_col: Optional[str] = None,
    site_recipe: Optional[str] = None,
    harmonize: Optional[str] = None,
    tested_tail: Optional[str] = None,
    var_equal: bool = True,
    use_mp: bool = True,
    n_processes: Optional[int] = None,
    acceleration: Optional[str] = None,
    missing_policy: str = "raise",
    min_coverage: Optional[float] = None,
    operator_kwargs: Optional[Mapping[str, Any]] = None,
    edge_mask_facts: Optional[Mapping[str, Any]] = None,
    primary_cell: Optional[Mapping[str, Any]] = None,
    roi_indices: Optional[Sequence[int]] = None,
    net_labels: Optional[Sequence[Any]] = None,
    net_labels_source: str = "atlas_networks",
    condition_confound_cols: Optional[Sequence[str]] = None,
    preprocessing: Optional[Mapping[str, Any]] = None,
    fisher_history: Optional[Sequence[Mapping[str, Any]]] = None,
    design_facts: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Assemble a ``run_plan`` dictionary from the live Design draft."""
    input_kind = {"correlation": "r", "fisher_z": "z"}.get(str(data_kind or ""))
    clean_op_kwargs = {
        k: (v.tolist() if hasattr(v, "tolist") else v)
        for k, v in dict(operator_kwargs or {}).items()
        if k != "edge_mask"
    }
    accel_norm = None if acceleration in (None, "", "none") else str(acceleration)
    return {
        "question_type": question_choice,
        "alpha": float(alpha),
        "design_family": design_family,
        "method": method,
        "n_permutations": int(n_permutations),
        "site_recipe": site_recipe,
        "effective_site_recipe": site_recipe,
        "harmonize": harmonize,
        "group_col": group_col,
        "reference_group": reference_group,
        "target_group": target_group,
        "interest_var": interest_var,
        "subject_col": subject_col,
        "condition_col": condition_col,
        "baseline_condition": baseline_condition,
        "target_condition": target_condition,
        "confound_vars": list(confound_vars or []),
        "site_col": site_col,
        "data_kind": data_kind,
        "input": input_kind,
        "analysis_scale": {"r": "correlation", "z": "fisher_z"}.get(input_kind or ""),
        "preprocessing": dict(preprocessing) if isinstance(preprocessing, Mapping) else None,
        "fisher_history": list(fisher_history or []),
        "fisher": {
            "upstream": list(fisher_history or []),
        } if fisher_history else None,
        "tail_policy": f"one-sided-{tested_tail}" if tested_tail else "two-sided",
        "tested_tail": tested_tail,
        "tail_selection": "prespecified" if tested_tail else None,
        "two_tailed": tested_tail is None,
        "seed": int(seed),
        "use_mp": bool(use_mp),
        "n_processes_requested": n_processes,
        "acceleration": accel_norm,
        "var_equal": bool(var_equal),
        "t_statistic": "student" if var_equal else "welch",
        "condition_confound_cols": list(condition_confound_cols or []) or None,
        "missing_policy": str(missing_policy or "raise"),
        "min_coverage": float(min_coverage) if missing_policy == "available_case" and min_coverage is not None else None,
        "edge_mask": dict(edge_mask_facts) if isinstance(edge_mask_facts, Mapping) else None,
        "primary_cell": dict(primary_cell) if isinstance(primary_cell, Mapping) else None,
        "r_to_z": False,
        "roi_indices": list(roi_indices) if roi_indices is not None else None,
        "net_labels": (
            {"source": net_labels_source, "labels": [int(x) for x in net_labels]}
            if net_labels is not None
            else None
        ),
        "operator_kwargs": clean_op_kwargs,
        "design_facts": dict(design_facts) if isinstance(design_facts, Mapping) else {},
    }


def _redact_public_paths(obj: Any, project_root: Path) -> Any:
    """Keep repo-relative paths clean while hiding server host paths in public mode."""
    root_resolved = project_root.resolve()
    if isinstance(obj, dict):
        return {k: _redact_public_paths(v, root_resolved) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_public_paths(v, root_resolved) for v in obj]
    if isinstance(obj, str):
        p = Path(obj)
        if p.is_absolute():
            try:
                return str(p.resolve().relative_to(root_resolved))
            except ValueError:
                return p.name
    return obj


def _values_match(actual: Any, default: Any) -> bool:
    if isinstance(actual, (list, tuple, np.ndarray)) or isinstance(default, (list, tuple, np.ndarray)):
        return False
    if isinstance(actual, (int, float)) and isinstance(default, (int, float)):
        return bool(np.isclose(float(actual), float(default), rtol=1e-9, atol=1e-12))
    return actual == default


def _format_contrast_summary(run_plan: Mapping[str, Any]) -> str:
    family = str(run_plan.get("design_family") or "")
    tail = run_plan.get("tested_tail")
    tail_label = f"one-sided ({tail})" if tail else "two-sided"
    if family == "paired":
        tgt = run_plan.get("target_condition")
        ref = run_plan.get("baseline_condition")
        cond = run_plan.get("condition_col") or "condition"
        return f"Paired ({cond}): {tgt} - {ref} [{tail_label}]"
    if family == "two-sample" or (family == "glm" and run_plan.get("question_type") == "Group Difference"):
        tgt = run_plan.get("target_group")
        ref = run_plan.get("reference_group")
        grp = run_plan.get("group_col") or "group"
        return f"Group ({grp}): {tgt} - {ref} [{tail_label}]"
    if family == "glm":
        iv = run_plan.get("interest_var")
        return f"Continuous GLM ({iv}) [{tail_label}]"
    if family == "one-sample":
        return f"One-sample vs 0 [{tail_label}]"
    return f"{family or 'unknown'} [{tail_label}]"


def _evaluate_compare_equivalence(
    run_plan: Mapping[str, Any],
    dataset_info: Mapping[str, Any],
    *,
    project_root: Path,
    public_mode: bool,
    out_dir: str,
) -> tuple[str, Optional[str], Optional[list[str]], list[str]]:
    """Return ``(status, command, argv, reasons)`` for ``conninfpy compare``."""
    reasons: list[str] = []
    if public_mode:
        reasons.append("Public mode disables host filesystem CLI paths; use local mode for CLI execution.")
        return "unavailable", None, None, reasons

    mode = str(dataset_info.get("mode") or "")
    if mode in ("Upload data", "Generate Synthetic Dataset"):
        reasons.append(f"{mode} has no directory of per-observation matrices on disk.")
        return "unavailable", None, None, reasons

    provenance = dataset_info.get("loader_provenance") or {}
    if not isinstance(provenance, Mapping):
        provenance = {}

    dir_path_raw = provenance.get("dir_path")
    pheno_path_raw = provenance.get("pheno_path") or provenance.get("pheno_csv_path")
    if not dir_path_raw or not pheno_path_raw:
        reasons.append(
            "conninfpy compare requires a directory of per-observation square connectivity matrices "
            "plus a phenotype table (--data DIR --pheno FILE); this source uses a bundled stack, "
            "timeseries loader, or manifest without a matrix directory."
        )
        return "unavailable", None, None, reasons

    data_dir = Path(str(dir_path_raw))
    if not data_dir.is_absolute():
        data_dir = (project_root / data_dir).resolve()
    pheno_file = Path(str(pheno_path_raw))
    if not pheno_file.is_absolute():
        pheno_file = (project_root / pheno_file).resolve()

    if not data_dir.is_dir():
        reasons.append(f"Matrix directory {str(data_dir)!r} is missing on disk.")
    if not pheno_file.is_file():
        reasons.append(f"Phenotype table {str(pheno_file)!r} is missing on disk.")
    if reasons:
        return "unavailable", None, None, reasons

    # Check preprocessing / Fisher / operator flags unsupported by `compare`
    conn_prov = provenance.get("connectivity") or {}
    if isinstance(conn_prov, Mapping) and conn_prov.get("kind") in (
        "correlation",
        "partial_correlation",
        "spearman",
    ):
        reasons.append(
            f"Dataset was constructed from timeseries ({conn_prov.get('kind')}); "
            "conninfpy compare expects precomputed connectivity matrices."
        )

    fisher_history = run_plan.get("fisher_history") or []
    if fisher_history:
        reasons.append(
            "An in-app Fisher r-to-z transform was applied; conninfpy compare reads "
            "raw/Fisher-z matrices directly without an upstream transform step (use analysis.yaml)."
        )

    method = str(run_plan.get("method") or "")
    if method not in _ALLOWED_COMPARE_METHODS:
        reasons.append(f"Inference method {method!r} is not supported by conninfpy compare.")

    if run_plan.get("roi_indices") is not None:
        reasons.append("ROI subsetting is configured; conninfpy compare analyzes all ROIs in the matrix files.")
    if isinstance(run_plan.get("edge_mask"), Mapping):
        reasons.append("A tested-family edge mask is active; conninfpy compare has no --edge-mask flag (use analysis.yaml).")
    if isinstance(run_plan.get("primary_cell"), Mapping):
        reasons.append("An (E, H) sensitivity grid is active; conninfpy compare runs scalar defaults only (use analysis.yaml).")
    if str(run_plan.get("missing_policy") or "raise") == "available_case":
        reasons.append("Available-case missing connectivity handling is active; conninfpy compare requires complete matrices (use analysis.yaml).")
    if run_plan.get("acceleration") not in (None, "", "none"):
        reasons.append("Tail acceleration is enabled; conninfpy compare does not expose --acceleration (use analysis.yaml).")
    if run_plan.get("var_equal") is False:
        reasons.append("Welch unequal-variance t-statistic is selected; conninfpy compare uses pooled/Student variance (use analysis.yaml).")

    op_kwargs = dict(run_plan.get("operator_kwargs") or {})
    defaults = _COMPARE_METHOD_DEFAULTS.get(method, {})
    for key, val in op_kwargs.items():
        if key == "net_labels":
            if val is not None:
                reasons.append("Custom network prior labels are active; use analysis.yaml.")
            continue
        if key not in defaults or not _values_match(val, defaults[key]):
            reasons.append(
                f"Custom operator parameter {key}={val!r} differs from conninfpy compare defaults (use analysis.yaml)."
            )

    design_facts = run_plan.get("design_facts") or {}
    if isinstance(design_facts, Mapping) and design_facts.get("condition_confound_cols"):
        reasons.append("Condition-specific paired confounds require analysis.yaml.")

    family = str(run_plan.get("design_family") or "")
    question = str(run_plan.get("question_type") or "")
    confound_vars = [str(c) for c in (run_plan.get("confound_vars") or []) if str(c).strip()]
    site_col = run_plan.get("site_col")
    harmonize = run_plan.get("harmonize")

    argv: list[str] = [
        "compare",
        "--data",
        str(data_dir),
        "--pheno",
        str(pheno_file),
        "--out",
        str(out_dir),
    ]

    if family == "one-sample":
        reasons.append("One-sample test against zero is not offered by conninfpy compare (use analysis.yaml).")
    elif family == "paired":
        cond_col = run_plan.get("condition_col")
        subj_col = run_plan.get("subject_col")
        tgt = run_plan.get("target_condition")
        ref = run_plan.get("baseline_condition")
        file_col = provenance.get("file_col")
        id_col = provenance.get("id_col")
        if not (cond_col and subj_col and tgt is not None and ref is not None):
            reasons.append("Paired condition/subject columns or contrast levels are incomplete.")
        elif not file_col and not (id_col and id_col != subj_col):
            reasons.append(
                "Paired conninfpy compare requires an explicit observation key (--file-col or scan-level --id-col)."
            )
        else:
            argv.extend([
                "--paired",
                "--condition",
                str(cond_col),
                "--subject-col",
                str(subj_col),
                "--contrast",
                f"{tgt}-{ref}",
            ])
            if file_col:
                argv.extend(["--file-col", str(file_col)])
            elif id_col:
                argv.extend(["--id-col", str(id_col)])
    elif family == "two-sample" or (family == "glm" and question == "Group Difference"):
        grp_col = run_plan.get("group_col")
        tgt = run_plan.get("target_group")
        ref = run_plan.get("reference_group")
        if not (grp_col and tgt is not None and ref is not None):
            reasons.append("Group column or contrast levels are incomplete.")
        else:
            argv.extend(["--group", str(grp_col), "--contrast", f"{tgt}-{ref}"])
    elif family == "glm":
        interest_var = run_plan.get("interest_var")
        if not interest_var:
            reasons.append("Continuous predictor column is incomplete.")
        else:
            argv.extend(["--interest", str(interest_var)])
    else:
        reasons.append(f"Unsupported design family {family!r} for conninfpy compare.")

    if confound_vars:
        argv.extend(["--confounds", *confound_vars])

    if site_col:
        argv.extend(["--sites", str(site_col)])
        effective_harmonize = harmonize or "strata_only"
        if family == "paired" and harmonize not in (None, "strata_only"):
            reasons.append(f"Paired compare only supports harmonize='strata_only' (got {harmonize!r}).")
        elif family != "paired":
            if effective_harmonize in ("combat_only", "combat_site_dummies_glm") and not confound_vars:
                reasons.append(f"conninfpy compare requires --confounds with --harmonize {effective_harmonize}.")
            if effective_harmonize == "strata_only" and (confound_vars or (family == "glm" and question != "Group Difference")):
                reasons.append("conninfpy compare does not allow strata_only with continuous predictors or confounds.")
        argv.extend(["--harmonize", str(effective_harmonize)])

    input_kind = run_plan.get("input")
    if input_kind == "r":
        argv.extend(["--kind", "correlation"])
    elif input_kind == "z":
        argv.extend(["--kind", "fisher_z"])

    pattern = provenance.get("pattern")
    if isinstance(pattern, str) and pattern.strip():
        argv.extend(["--pattern", pattern.strip()])
    if provenance.get("file_col") and family != "paired":
        argv.extend(["--file-col", str(provenance["file_col"])])
    elif provenance.get("id_col") and family != "paired":
        argv.extend(["--id-col", str(provenance["id_col"])])

    matching = provenance.get("matching") or {}
    if isinstance(matching, Mapping) and (
        int(matching.get("n_dropped_unmatched_files") or 0) > 0
        or int(matching.get("n_dropped_unmatched_pheno") or 0) > 0
    ):
        argv.append("--drop-unmatched")

    if isinstance(design_facts, Mapping) and int(design_facts.get("missing_design_rows_dropped") or 0) > 0:
        argv.append("--drop-missing")

    argv.extend([
        "--method",
        method,
        "--n-permutations",
        str(int(run_plan.get("n_permutations") or 1000)),
        "--alpha",
        f"{float(run_plan.get('alpha') or 0.05):g}",
    ])
    if run_plan.get("seed") is not None:
        argv.extend(["--seed", str(int(run_plan["seed"]))])
    if run_plan.get("tested_tail") in ("positive", "negative"):
        argv.extend(["--tested-tail", str(run_plan["tested_tail"])])
    if run_plan.get("use_mp") is False:
        argv.append("--no-mp")
    elif run_plan.get("n_processes_requested") is not None:
        argv.extend(["--n-jobs", str(int(run_plan["n_processes_requested"]))])

    if reasons:
        return "unavailable", None, None, reasons

    return "equivalent", f"conninfpy {shlex.join(argv)}", argv, []


def build_analyze_export_plan(
    run_plan: Mapping[str, Any],
    dataset_info: Mapping[str, Any],
    *,
    result: Any = None,
    project_root: Optional[Path] = None,
    edge_family_mask: Optional[np.ndarray] = None,
    preflight: Optional[Mapping[str, Any]] = None,
    connectivity_qc: Optional[Mapping[str, Any]] = None,
    public_mode: bool = False,
    out_dir: str = "results_cli",
) -> AnalyzeExportPlan:
    """Build exact CLI and ``analysis.yaml`` artifacts for a draft or completed run."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    has_edge_mask = isinstance(run_plan.get("edge_mask"), Mapping)
    replay = build_replay_config(
        run_plan,
        dataset_info,
        project_root=root,
        result=result,
        edge_mask_bundled=False if has_edge_mask else None,
        edge_mask_bundle_problem=(
            "standalone CLI/YAML export does not bundle arrays/edge_family_mask.npy"
            if has_edge_mask
            else None
        ),
    )
    yaml_status = str(replay.get("status") or "not-replayable")
    yaml_reasons = [str(r) for r in (replay.get("reasons") or [])]
    yaml_prereqs = list(replay.get("prerequisites") or [])
    yaml_config = replay.get("config")

    if public_mode and isinstance(yaml_config, dict):
        yaml_config = _redact_public_paths(yaml_config, root)
        yaml_prereqs = _redact_public_paths(yaml_prereqs, root)

    if yaml_status == "replayable" and isinstance(yaml_config, Mapping):
        yaml_text = yaml.safe_dump(dict(yaml_config), sort_keys=False)
        yaml_command: Optional[str] = f"conninfpy run analysis.yaml --out {shlex.quote(str(out_dir))}"
    else:
        yaml_text = (
            yaml.safe_dump(dict(yaml_config), sort_keys=False)
            if isinstance(yaml_config, Mapping)
            else None
        )
        yaml_command = None
        if public_mode and str(dataset_info.get("mode") or "") == "Upload data":
            if not yaml_reasons:
                yaml_reasons.append(
                    "In-memory uploads cannot be exported as a runnable server-side CLI command."
                )

    compare_status, compare_command, compare_argv, compare_reasons = _evaluate_compare_equivalence(
        run_plan,
        dataset_info,
        project_root=root,
        public_mode=public_mode,
        out_dir=out_dir,
    )

    provenance = dataset_info.get("loader_provenance") or {}
    if not isinstance(provenance, Mapping):
        provenance = {}
    paths_summary: dict[str, Any] = {}
    for key in ("manifest_file", "source"):
        val = dataset_info.get(key)
        if isinstance(val, str) and val.strip():
            paths_summary[key] = val
    for key in ("data_path", "dir_path", "pheno_path", "pheno_csv_path", "atlas_metadata", "atlas"):
        val = provenance.get(key)
        if isinstance(val, (str, Path)) and str(val).strip():
            paths_summary[key] = str(val)
    if public_mode:
        paths_summary = _redact_public_paths(paths_summary, root)

    design_facts = run_plan.get("design_facts") or {}
    preflight_map: Mapping[str, Any] = preflight if isinstance(preflight, Mapping) else {}
    exclusions_summary = {
        "source_observations": (
            int(preflight_map["source_observations"])
            if preflight_map.get("source_observations") is not None
            else None
        ),
        "removed_missing_connectivity": (
            int(preflight_map["removed_missing_connectivity"])
            if preflight_map.get("removed_missing_connectivity") is not None
            else 0
        ),
        "design_dropped": (
            int(design_facts.get("missing_design_rows_dropped") or 0)
            if isinstance(design_facts, Mapping)
            else 0
        ),
        "n_pairs_dropped_confound": (
            int(design_facts.get("n_pairs_dropped_confound") or 0)
            if isinstance(design_facts, Mapping)
            else 0
        ),
        "constant_rois": list((connectivity_qc or {}).get("constant_rois") or []),
        "roi_indices": run_plan.get("roi_indices"),
    }

    summary = {
        "data_source": {
            "name": dataset_info.get("name"),
            "mode": dataset_info.get("mode"),
            "dataset_choice": dataset_info.get("dataset_choice"),
            "cohort": dataset_info.get("cohort"),
        },
        "paths": paths_summary,
        "exclusions": exclusions_summary,
        "contrast": _format_contrast_summary(run_plan),
        "covariates": (
            list(run_plan.get("condition_confound_cols") or [])
            if run_plan.get("design_family") == "paired"
            else list(run_plan.get("confound_vars") or [])
        ),
        "site_policy": (
            f"column={run_plan.get('site_col')}, recipe={run_plan.get('effective_site_recipe') or run_plan.get('site_recipe') or 'unspecified'}, harmonize={run_plan.get('harmonize') or 'strata_only'}"
            if run_plan.get("site_col")
            else "Single-site / none"
        ),
        "inference_method": run_plan.get("method"),
        "alpha": run_plan.get("alpha"),
        "n_permutations": run_plan.get("n_permutations"),
        "missing_policy": run_plan.get("missing_policy") or "raise",
        "seed": run_plan.get("seed"),
    }

    return AnalyzeExportPlan(
        yaml_status=yaml_status,
        yaml_command=yaml_command,
        analysis_yaml=yaml_text,
        yaml_config=dict(yaml_config) if isinstance(yaml_config, Mapping) else None,
        yaml_reasons=yaml_reasons,
        yaml_prerequisites=yaml_prereqs,
        compare_status=compare_status,
        compare_command=compare_command,
        compare_argv=compare_argv,
        compare_reasons=compare_reasons,
        summary=summary,
    )
