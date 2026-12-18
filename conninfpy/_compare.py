"""Single-command ``conninfpy compare`` workflow adapter.

Validates directory-based connectivity matrices and phenotype tables with
strict one-to-one alignment, explicit exclusions, unambiguous contrast
resolution, explicit site policy, dry-run inspection, replayable
``manifest.yaml`` + ``analysis.yaml`` emission, and optional per-tail
``NETSTAT-96`` connectogram plotting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, cast

import numpy as np
import pandas as pd
import yaml


SUPPORTED_MODES = ("group", "paired", "interest")
SUPPORTED_HARMONIZE = (
    "site_dummies_glm",
    "combat_site_dummies_glm",
    "combat_only",
    "strata_only",
)
SUPPORTED_KINDS = ("auto", "correlation", "fisher_z")
SUPPORTED_PHENO_SUFFIXES = (".csv", ".tsv", ".xlsx", ".xls")
MATRIX_EXTENSIONS = ("*.npy", "*.tsv", "*.csv")

_SUPPORTED_PLOT_METHOD_CONTRACTS: dict[str, tuple[str, frozenset[str], str]] = {
    "tfnbs": ("edge", frozenset({"permutation_max"}), "adjusted"),
    "ni_tfnbs": ("edge", frozenset({"permutation_max"}), "adjusted"),
    "fbc_tfnbs": ("edge", frozenset({"permutation_max"}), "adjusted"),
    "tstat": ("edge", frozenset({"permutation_max"}), "adjusted"),
    "bonferroni": ("edge", frozenset({"bonferroni"}), "adjusted"),
    "bh_fdr": ("edge", frozenset({"bh_fdr"}), "adjusted"),
    "bh_fdr_perm": ("edge", frozenset({"bh_fdr"}), "adjusted"),
    "nbs": ("component", frozenset({"permutation_max"}), "adjusted"),
    "cnbs": ("block", frozenset({"bonferroni", "bh", "bh_fdr"}), "adjusted"),
}


def _yaml_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to native YAML-serializable Python scalars."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _parse_confounds(raw: Sequence[str] | None) -> list[str]:
    """Normalize repeated/comma-separated confound names while preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for item in raw or ():
        for part in str(item).split(","):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def _detect_matrix_pattern(
    data_dir: Path,
    pheno_path: Path,
    atlas_spec: str | None,
) -> str:
    """Auto-detect a single matrix extension in ``data_dir`` or fail clearly."""
    from conninfpy.cli import ConfigError

    pheno_abs = pheno_path.resolve()
    atlas_abs = None
    if atlas_spec and Path(atlas_spec).exists():
        atlas_abs = Path(atlas_spec).resolve()

    found: dict[str, list[Path]] = {}
    for pattern in MATRIX_EXTENSIONS:
        matches: list[Path] = []
        direct = sorted(data_dir.glob(pattern))
        candidates = direct if direct else sorted(data_dir.rglob(pattern))
        for p in candidates:
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp == pheno_abs:
                continue
            if atlas_abs is not None and rp == atlas_abs:
                continue
            if p.name.lower() in ("participants.tsv", "participants.csv"):
                continue
            matches.append(p)
        if matches:
            found[pattern] = matches

    if len(found) > 1:
        exts = ", ".join(f"{k} ({len(v)})" for k, v in found.items())
        raise ConfigError(
            f"Multiple matrix file types found in '{data_dir}': {exts}. "
            "Pass --pattern explicitly to choose one."
        )
    if not found:
        npz_hits = list(data_dir.glob("*.npz")) + list(data_dir.rglob("*.npz"))
        if npz_hits:
            raise ConfigError(
                f"No per-observation *.npy, *.tsv, or *.csv matrices found in '{data_dir}'; "
                "3D stack formats (.npz) are not supported by 'compare' "
                "(use 'conninfpy init-manifest' + 'conninfpy run')."
            )
        raise ConfigError(
            f"No supported connectivity matrix files (*.npy, *.tsv, *.csv) found in '{data_dir}'."
        )
    return next(iter(found))


def _resolve_binary_contrast(
    contrast: str,
    observed_levels: Sequence[Any],
    column_name: str,
) -> tuple[Any, Any]:
    """Resolve ``TARGET-REF`` uniquely against the 2 observed non-missing levels."""
    from conninfpy.cli import ConfigError

    if len(observed_levels) < 2:
        raise ConfigError(
            f"Column {column_name!r} has only {len(observed_levels)} observed level(s) "
            f"({list(observed_levels)}); exactly 2 levels are required."
        )
    if len(observed_levels) > 2:
        sample = ", ".join(repr(x) for x in observed_levels[:8])
        raise ConfigError(
            f"Column {column_name!r} has {len(observed_levels)} observed levels ({sample}); "
            "expected exactly 2 levels (unwanted extra level)."
        )

    raw_contrast = str(contrast).strip()
    if not raw_contrast or "-" not in raw_contrast:
        raise ConfigError(
            f"Invalid --contrast {contrast!r}; expected 'TARGET-REF' using observed levels "
            f"{list(observed_levels)}."
        )

    def _tokens(val: Any) -> list[str]:
        toks = [str(val)]
        if isinstance(val, (int, float, np.integer, np.floating)) and float(val).is_integer():
            itok = str(int(val))
            if itok not in toks:
                toks.append(itok)
        return toks

    v0, v1 = observed_levels[0], observed_levels[1]
    orderings = ((v0, v1), (v1, v0))

    exact_matches: list[tuple[Any, Any]] = []
    spaced_matches: list[tuple[Any, Any]] = []
    for target, ref in orderings:
        if any(
            raw_contrast == f"{t_tok}-{r_tok}"
            for t_tok in _tokens(target)
            for r_tok in _tokens(ref)
        ):
            exact_matches.append((target, ref))
        elif any(
            raw_contrast == f"{t_tok} - {r_tok}"
            for t_tok in _tokens(target)
            for r_tok in _tokens(ref)
        ):
            spaced_matches.append((target, ref))

    matches = exact_matches if exact_matches else spaced_matches
    if len(matches) > 1:
        raise ConfigError(
            f"Ambiguous --contrast {contrast!r} for observed levels {list(observed_levels)}; "
            "multiple target/reference splits match."
        )
    if not matches:
        raise ConfigError(
            f"Contrast {contrast!r} does not match observed levels {list(observed_levels)} "
            f"of column {column_name!r}. Expected '{v0}-{v1}' or '{v1}-{v0}'."
        )
    return matches[0]


def _detect_data_kind(data: np.ndarray, requested_kind: str) -> Literal["correlation", "fisher_z"]:
    """Detect or verify matrix scale (correlation vs fisher_z)."""
    from conninfpy.cli import ConfigError

    if requested_kind in ("correlation", "fisher_z"):
        return cast(Literal["correlation", "fisher_z"], requested_kind)
    n = data.shape[1]
    diag_idx = np.arange(n)
    diag = data[:, diag_idx, diag_idx]
    off_mask = ~np.eye(n, dtype=bool)
    offdiag = data[:, off_mask]

    if np.allclose(diag, 1.0, atol=1e-3) and np.all(np.abs(offdiag) <= 1.0 + 1e-4):
        return "correlation"
    if np.any(np.abs(offdiag) > 1.0 + 1e-4):
        return "fisher_z"
    raise ConfigError(
        "Cannot unambiguously auto-detect matrix scale (--kind auto): diagonal is not 1 "
        "and all off-diagonal values lie within [-1, 1]. Pass --kind correlation or --kind fisher_z."
    )


def _atlas_path_if_file(atlas_spec: str | None) -> str | None:
    if not atlas_spec:
        return None
    p = Path(atlas_spec)
    return str(p.resolve()) if p.exists() else None


def _resolve_atlas_spec(atlas_spec: str | None) -> str | None:
    if not atlas_spec:
        return None
    p = Path(atlas_spec)
    if p.exists():
        return str(p.resolve())
    from conninfpy.atlas.resources import resolve_builtin_atlas_name

    canonical = resolve_builtin_atlas_name(atlas_spec)
    if canonical is not None:
        return canonical
    return str(atlas_spec)


def _site_policy_description(
    sites: str | None,
    harmonize: str | None,
    *,
    mode: str,
) -> str:
    if not sites:
        return "none"
    if mode == "paired":
        return (
            f"{sites} (harmonize=strata_only; subject-constant additive site effects "
            "cancel in target-reference difference, ComBat off)"
        )
    if harmonize == "strata_only":
        return f"{sites} (harmonize=strata_only; site-stratified permutations, no ComBat, no site dummies)"
    if harmonize == "site_dummies_glm":
        return f"{sites} (harmonize=site_dummies_glm; fixed-effect site dummies + site-stratified permutations, ComBat off)"
    if harmonize == "combat_site_dummies_glm":
        return f"{sites} (harmonize=combat_site_dummies_glm; ComBat + fixed-effect site dummies + site-stratified permutations)"
    if harmonize == "combat_only":
        return f"{sites} (harmonize=combat_only; ComBat + site-stratified permutations)"
    return f"{sites} (harmonize={harmonize})"


def _resolve_plot_provenance(
    prov: Mapping[str, Any],
    analysis_cfg: Mapping[str, Any],
    tested_tail: str | None,
) -> tuple[float, str, str, str]:
    """Verify saved provenance fields (alpha, inference_unit, correction, p_type)."""
    from conninfpy.cli import ConfigError

    if "alpha" not in prov or prov["alpha"] is None:
        raise ConfigError(
            "Saved provenance.json is missing required 'alpha' metadata; cannot verify --plot threshold."
        )
    try:
        alpha = float(prov["alpha"])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid alpha in provenance.json: {prov['alpha']!r}.") from exc
    if not np.isfinite(alpha) or not (0.0 < alpha <= 1.0):
        raise ConfigError(f"Out-of-range alpha in provenance.json: {alpha!r}.")

    cfg_alpha = analysis_cfg.get("alpha")
    if cfg_alpha is not None and not np.isclose(alpha, float(cfg_alpha), rtol=0.0, atol=1e-12):
        raise ConfigError(
            f"Provenance alpha ({alpha!r}) disagrees with analysis config alpha ({float(cfg_alpha)!r})."
        )

    results = prov.get("results")
    entry: Mapping[str, Any] | None = None
    if isinstance(results, Mapping) and results:
        cand = results.get("result") or next(iter(results.values()), None)
        if isinstance(cand, Mapping):
            entry = cand
    elif isinstance(results, list) and results and isinstance(results[0], Mapping):
        entry = results[0]
    if not entry:
        raise ConfigError(
            "Saved provenance.json is missing 'results' metadata; cannot verify inference_unit/correction for --plot."
        )

    method_saved = str(entry.get("method") or "").strip().lower()
    expected_method = str((analysis_cfg.get("inference") or {}).get("method") or "").strip().lower()
    if expected_method and method_saved and method_saved != expected_method:
        raise ConfigError(
            f"Provenance method {method_saved!r} disagrees with analysis config method {expected_method!r}."
        )

    saved_tail = entry.get("tested_tail")
    if tested_tail in ("positive", "negative") and saved_tail in ("positive", "negative"):
        if str(saved_tail) != tested_tail:
            raise ConfigError(
                f"Provenance tested_tail {saved_tail!r} disagrees with requested tail {tested_tail!r}."
            )

    raw_unit = entry.get("inference_unit")
    inference_unit = (
        str(raw_unit).strip() if raw_unit is not None and str(raw_unit).strip() else "unknown"
    )
    raw_corr = entry.get("correction")
    correction = (
        str(raw_corr).strip() if raw_corr is not None and str(raw_corr).strip() else "unknown"
    )
    raw_p_type = entry.get("p_type")
    explicit_p_type = (
        str(raw_p_type).strip().lower()
        if raw_p_type is not None and str(raw_p_type).strip()
        else None
    )

    if method_saved in _SUPPORTED_PLOT_METHOD_CONTRACTS:
        exp_unit, exp_corrs, exp_p_type = _SUPPORTED_PLOT_METHOD_CONTRACTS[method_saved]
        if inference_unit != exp_unit:
            raise ConfigError(
                f"Provenance inference_unit {inference_unit!r} does not match supported method "
                f"{method_saved!r} (expected {exp_unit!r})."
            )
        if correction not in exp_corrs:
            raise ConfigError(
                f"Provenance correction {correction!r} does not match supported method "
                f"{method_saved!r} (expected one of {sorted(exp_corrs)})."
            )
        if explicit_p_type is not None and explicit_p_type != exp_p_type:
            raise ConfigError(
                f"Provenance p_type {explicit_p_type!r} does not match supported method "
                f"{method_saved!r} (expected {exp_p_type!r})."
            )
        p_type = exp_p_type
    else:
        # Unknown or raw/uncorrected methods: never assume 'edge' or 'adjusted'.
        if explicit_p_type in ("raw", "adjusted", "unknown"):
            p_type = explicit_p_type
        elif method_saved in ("raw", "uncorrected") or correction.lower() in (
            "raw",
            "uncorrected",
            "none",
        ):
            p_type = "raw"
        else:
            p_type = "unknown"

    return alpha, inference_unit, correction, p_type


def _format_tail_direction_label(
    tail: str,
    *,
    mode: str,
    contrast_desc: str,
    target_val: Any = None,
    ref_val: Any = None,
    interest_col: str | None = None,
) -> str:
    """Format tail direction label without conflating continuous slopes with group contrasts."""
    if mode == "interest":
        pred = interest_col or "predictor"
        if tail == "positive":
            return f"Direction: {tail} (+ slope; higher {pred} -> higher connectivity)"
        return f"Direction: {tail} (- slope; higher {pred} -> lower connectivity)"
    if target_val is not None and ref_val is not None:
        rel = f"{target_val} > {ref_val} (+)" if tail == "positive" else f"{target_val} < {ref_val} (-)"
    else:
        rel = "positive (+)" if tail == "positive" else "negative (-)"
    return f"Direction: {tail} ({rel}; {contrast_desc})"


def _render_compare_plots(
    out_dir: Path,
    analysis_cfg: Mapping[str, Any],
    atlas_obj: Any,
    contrast_desc: str,
    tested_tail: str | None,
    *,
    mode: str = "group",
    target_val: Any = None,
    ref_val: Any = None,
    interest_col: str | None = None,
) -> list[Path]:
    """Plot each tested tail separately via the shared NETSTAT-96 external path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from conninfpy.cli import ConfigError
    from conninfpy.plot.external import (
        plot_external_connectogram,
        prepare_external_connectogram,
    )

    pvals_path = out_dir / "pvals.npz"
    prov_path = out_dir / "provenance.json"
    if not pvals_path.is_file() or not prov_path.is_file():
        raise ConfigError(
            "Cannot render --plot connectograms: expected pvals.npz and provenance.json in output directory."
        )

    pvals = np.load(pvals_path)
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    alpha, inference_unit, correction, p_type = _resolve_plot_provenance(
        prov, analysis_cfg, tested_tail
    )

    if tested_tail in ("positive", "negative"):
        tails: tuple[str, ...] = (tested_tail,)
    else:
        tails = ("positive", "negative")

    n_regions = int(np.asarray(pvals[tails[0]]).shape[0])
    native_bna = (
        atlas_obj is not None
        and "brainnetome" in str(getattr(atlas_obj, "source", "")).lower()
        and getattr(atlas_obj, "label_ids", None) is not None
        and len(atlas_obj.label_ids) == n_regions
    )

    rois_df: pd.DataFrame | None = None
    roi_ids = None
    plot_atlas = None
    if native_bna:
        roi_ids = [str(x) for x in atlas_obj.label_ids]
        plot_atlas = atlas_obj
    elif atlas_obj is not None:
        if len(atlas_obj.labels) != n_regions:
            raise ConfigError(
                f"Atlas has {len(atlas_obj.labels)} regions but matrices are {n_regions}x{n_regions}; "
                "cannot render --plot."
            )
        raw_ids = (
            [str(x) for x in atlas_obj.label_ids]
            if getattr(atlas_obj, "label_ids", None) is not None
            else [f"roi_{i + 1}" for i in range(n_regions)]
        )
        rois_dict: dict[str, Any] = {
            "roi_id": raw_ids,
            "roi_name": [str(x) for x in atlas_obj.labels],
            "network": [str(x) for x in atlas_obj.networks],
        }
        if getattr(atlas_obj, "hemisphere", None) is not None:
            hemis = [str(h).strip() for h in atlas_obj.hemisphere]
            if all(h.upper() in ("L", "R", "M") for h in hemis):
                rois_dict["hemisphere"] = hemis
        rois_df = pd.DataFrame(rois_dict)
    else:
        # Minimal explicit ROI identities without inventing coordinates or BNA projections.
        rois_df = pd.DataFrame(
            {
                "roi_id": [f"roi_{i + 1}" for i in range(n_regions)],
                "roi_name": [f"ROI_{i + 1}" for i in range(n_regions)],
            }
        )

    written: list[Path] = []
    for tail in tails:
        if tail not in pvals:
            raise ConfigError(f"Missing {tail!r} p-value matrix in {pvals_path}.")
        # Pass the unmodified p-value map directly to the shared validator so
        # any asymmetry or threshold discrepancy fails loudly instead of being masked.
        mat = np.asarray(pvals[tail], dtype=float)

        data = prepare_external_connectogram(
            mat,
            matrix_type="pvalue",
            roi_ids=roi_ids,
            atlas=plot_atlas,
            rois=rois_df,
            alpha=alpha,
            p_type=p_type,
            inference_unit=inference_unit,
            correction=f"{correction}; tail={tail}",
            project_to="none" if not native_bna else None,
        )
        ax = plot_external_connectogram(data)
        dir_line = _format_tail_direction_label(
            tail,
            mode=mode,
            contrast_desc=contrast_desc,
            target_val=target_val,
            ref_val=ref_val,
            interest_col=interest_col,
        )
        cur_title = ax.get_title()
        ax.set_title(f"{cur_title}\n{dir_line}", pad=14)
        fig_path = out_dir / f"connectogram_{tail}.png"
        edges_path = out_dir / f"connectogram_{tail}_edges.csv"
        nodes_path = out_dir / f"connectogram_{tail}_nodes.csv"
        ax.figure.savefig(fig_path, bbox_inches="tight", dpi=200)
        plt.close(ax.figure)
        data.edges.to_csv(edges_path, index=False)
        data.nodes.to_csv(nodes_path, index=False)
        written.extend([fig_path, edges_path, nodes_path])
    return written


def compare_command(
    *,
    data_dir: str | Path,
    pheno_path: str | Path,
    out_dir: str | Path | None = None,
    group: str | None = None,
    paired: bool = False,
    condition: str | None = None,
    contrast: str | None = None,
    interest: str | None = None,
    confounds: Sequence[str] | None = None,
    sites: str | None = None,
    harmonize: str | None = None,
    id_col: str | None = None,
    file_col: str | None = None,
    subject_col: str | None = None,
    pattern: str | None = None,
    sep: str = ",",
    header: bool = False,
    kind: str = "auto",
    atlas: str | None = None,
    method: str = "tfnbs",
    n_permutations: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
    tested_tail: str | None = None,
    use_mp: bool | None = None,
    n_processes: int | None = None,
    drop_unmatched: bool = False,
    drop_missing: bool = False,
    dry_run: bool = False,
    force: bool = False,
    plot: bool = False,
) -> dict[str, Any]:
    """Validate inputs, resolve design, optionally dry-run, or run & save reproducible bundle."""
    from conninfpy._cli_tools import _design_matrix_for_qc, _format_model_summary
    from conninfpy._shared.preflight import preflight_facts
    from conninfpy.cli import ConfigError, _atlas, build_analysis, run
    from conninfpy.harmonize.diagnostics import design_diagnostics
    from conninfpy.loaders.builtins import ConnectivityMatrixLoader
    from conninfpy.loaders.validation import validate_loaded_dataset

    data_path = Path(data_dir)
    pheno_file = Path(pheno_path)

    if not data_path.exists():
        raise ConfigError(f"Data directory not found: '{data_path}'.")
    if not data_path.is_dir():
        raise ConfigError(
            f"--data must be a directory of per-observation square connectivity matrices, "
            f"got '{data_path}'. 3D stack formats are not supported in 'compare' "
            "(use 'conninfpy init-manifest' + 'conninfpy run')."
        )
    if not pheno_file.is_file():
        raise ConfigError(f"Phenotype table not found: '{pheno_file}'.")
    if pheno_file.suffix.lower() not in SUPPORTED_PHENO_SUFFIXES:
        raise ConfigError(
            f"Unsupported phenotype file format {pheno_file.suffix!r}; "
            f"expected one of {SUPPORTED_PHENO_SUFFIXES}."
        )

    out_path = Path(out_dir) if out_dir is not None else None
    if not dry_run:
        if out_path is None:
            raise ConfigError("--out is required unless --dry-run is specified.")
        if not force and out_path.exists():
            if out_path.is_file() or (out_path.is_dir() and any(out_path.iterdir())):
                raise ConfigError(
                    f"Output directory '{out_path}' already exists and is not empty; "
                    "pass --force to overwrite."
                )

    n_modes = int(bool(group)) + int(bool(paired)) + int(bool(interest))
    if n_modes != 1:
        raise ConfigError(
            "Specify exactly one comparison mode: --group, --paired, or --interest."
        )
    mode = "group" if group else ("paired" if paired else "interest")

    if kind not in SUPPORTED_KINDS:
        raise ConfigError(f"--kind must be one of {SUPPORTED_KINDS}; got {kind!r}.")
    if n_permutations < 1:
        raise ConfigError("--n-permutations must be >= 1.")
    if not (0 < float(alpha) < 1):
        raise ConfigError("--alpha must be strictly between 0 and 1.")
    if n_processes is not None and n_processes < 1:
        raise ConfigError("--n-jobs / --n-processes must be >= 1.")
    if use_mp is False and n_processes is not None and n_processes > 1:
        raise ConfigError("--no-mp cannot be combined with --n-jobs > 1.")
    if tested_tail is not None and tested_tail not in ("positive", "negative"):
        raise ConfigError("--tested-tail must be 'positive' or 'negative'.")

    confound_list = _parse_confounds(confounds)

    if mode in ("group", "paired") and not contrast:
        raise ConfigError(f"--contrast TARGET-REF is required with --{mode}.")
    if mode == "interest" and contrast is not None:
        raise ConfigError("--contrast is not valid with continuous --interest.")

    if mode == "paired":
        if not condition:
            raise ConfigError("--condition is required with --paired.")
        if not subject_col:
            raise ConfigError("--subject-col is required with --paired.")
        if file_col and id_col:
            raise ConfigError("Pass either --file-col or --id-col, not both.")
        if not file_col and not id_col:
            raise ConfigError(
                "Paired long data requires an explicit one-to-one observation key: "
                "pass --file-col or an observation-unique --id-col distinct from --subject-col."
            )
        if id_col and id_col == subject_col:
            raise ConfigError(
                f"--id-col ({id_col!r}) must be distinct from participant --subject-col "
                f"({subject_col!r}) in --paired mode; use --file-col or a scan-level ID column."
            )
    else:
        if condition is not None:
            raise ConfigError("--condition is only valid with --paired.")
        if subject_col is not None:
            raise ConfigError(
                "--subject-col is only valid with --paired (use --id-col for cross-sectional matching)."
            )
        if file_col and id_col:
            raise ConfigError("Pass either --file-col or --id-col, not both.")

    if harmonize is not None:
        if harmonize not in SUPPORTED_HARMONIZE:
            raise ConfigError(
                f"--harmonize must be one of {SUPPORTED_HARMONIZE}; got {harmonize!r}."
            )
        if not sites:
            raise ConfigError("--harmonize requires --sites.")

    resolved_harmonize: str | None = None
    if sites:
        if mode == "paired":
            if harmonize is None:
                resolved_harmonize = "strata_only"
            elif harmonize != "strata_only":
                raise ConfigError(
                    "--paired computes within-subject differences where additive site offsets cancel; "
                    f"--harmonize {harmonize!r} is not supported (only 'strata_only' is valid)."
                )
            else:
                resolved_harmonize = "strata_only"
        else:
            resolved_harmonize = harmonize or "site_dummies_glm"
            if resolved_harmonize in ("combat_only", "combat_site_dummies_glm") and not confound_list:
                raise ConfigError(
                    f"--harmonize {resolved_harmonize} requires --confounds so ComBat preserves covariates."
                )
            if resolved_harmonize == "strata_only" and (mode == "interest" or confound_list):
                raise ConfigError(
                    "--harmonize strata_only is only supported for unadjusted --group comparisons; "
                    "use site_dummies_glm with continuous --interest or --confounds."
                )

    role_cols = [
        c for c in (group, condition, subject_col, interest, sites, id_col, file_col) if c
    ]
    overlap_conf = [c for c in confound_list if c in role_cols]
    if overlap_conf:
        raise ConfigError(
            f"Column(s) {overlap_conf} cannot be passed both as --confounds and as another design/ID role."
        )
    if sites and sites in [c for c in (group, condition, subject_col, interest) if c]:
        raise ConfigError(f"--sites column {sites!r} conflicts with another design role column.")
    if mode == "paired" and condition == subject_col:
        raise ConfigError("--condition and --subject-col must be distinct columns.")

    atlas_resolved = _resolve_atlas_spec(atlas)
    atlas_file = _atlas_path_if_file(atlas)
    resolved_pattern = pattern or _detect_matrix_pattern(
        data_path.resolve(), pheno_file.resolve(), atlas_file
    )

    # Disable regex subject extraction whenever observation-level keys are used
    # (file_col or paired distinct id_col), so e.g. sub-01_ses-open never collapses to "01".
    use_subject_regex: str | None
    if file_col or (mode == "paired" and id_col):
        use_subject_regex = None
    else:
        use_subject_regex = r"sub-([^_/.]+)"

    loader = ConnectivityMatrixLoader(
        dir_path=str(data_path.resolve()),
        pheno_path=str(pheno_file.resolve()),
        atlas=atlas_file,
        data_kind="correlation",
        pattern=resolved_pattern,
        sep=sep,
        header=True if header else None,
        subject_regex=use_subject_regex,
        id_col=id_col,
        file_col=file_col,
        subject_col=subject_col,
        strict_ids=True,
        drop_unmatched=drop_unmatched,
        condition_col=condition,
    )
    try:
        dataset = loader.load()
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise ConfigError(str(exc)) from exc

    if not np.isfinite(dataset.data).all():
        n_bad = int((~np.isfinite(dataset.data)).any(axis=(1, 2)).sum())
        raise ConfigError(
            f"{n_bad} connectivity matrix file(s) contain NaN or Inf values; "
            "clean matrices before running 'compare'."
        )

    resolved_kind = _detect_data_kind(np.asarray(dataset.data), kind)
    dataset.data_kind = resolved_kind

    pheno = dataset.pheno.reset_index(drop=True)
    required_cols = (
        [c for c in (group, condition, subject_col, interest, sites) if c]
        + confound_list
    )
    missing_cols = [c for c in required_cols if c not in pheno.columns]
    if missing_cols:
        avail = ", ".join(str(c) for c in pheno.columns) or "(none)"
        raise ConfigError(
            f"Missing design column(s) {missing_cols} in '{pheno_file.name}'; "
            f"available columns: {avail}."
        )

    missing_counts = {
        c: int(pheno[c].isna().sum()) for c in required_cols if pheno[c].isna().any()
    }
    n_dropped_missing = 0
    if missing_counts:
        if mode == "paired":
            raise ConfigError(
                f"Paired design rejects missing values in design columns: {missing_counts}."
            )
        if not drop_missing:
            raise ConfigError(
                f"Missing values found in design columns ({missing_counts}). "
                "Pass --drop-missing to explicitly exclude incomplete observations."
            )
        keep_mask = pheno[required_cols].notna().all(axis=1).to_numpy()
        n_dropped_missing = int((~keep_mask).sum())
        pheno_work = pheno.loc[keep_mask].reset_index(drop=True)
        if len(pheno_work) == 0:
            raise ConfigError(
                "No complete observations remain after --drop-missing exclusions."
            )
    else:
        pheno_work = pheno

    design_cfg: dict[str, Any]
    contrast_desc: str
    target_val: Any = None
    ref_val: Any = None

    if mode == "group":
        assert group is not None and contrast is not None
        obs_levels = pd.unique(pheno_work[group].dropna()).tolist()
        target_val, ref_val = _resolve_binary_contrast(contrast, obs_levels, group)
        n_target = int((pheno_work[group] == target_val).sum())
        n_ref = int((pheno_work[group] == ref_val).sum())
        if n_target < 2 or n_ref < 2:
            raise ConfigError(
                f"Group {group!r} needs >= 2 observations per level; got "
                f"{target_val!r}={n_target}, {ref_val!r}={n_ref}."
            )
        contrast_desc = f"{group}: {target_val} - {ref_val} (positive = {target_val} > {ref_val}; ref={ref_val})"
        use_glm = bool(confound_list) or (
            sites is not None and resolved_harmonize != "strata_only"
        )
        if use_glm:
            design_cfg = {
                "type": "glm",
                "interest": group,
                "interest_reference": _yaml_scalar(ref_val),
            }
            if confound_list:
                design_cfg["confounds"] = confound_list
            if sites:
                design_cfg["sites"] = sites
                design_cfg["harmonize"] = resolved_harmonize
        else:
            design_cfg = {
                "type": "two-sample",
                "group": group,
                "levels": [_yaml_scalar(ref_val), _yaml_scalar(target_val)],
            }
            if sites:
                design_cfg["sites"] = sites
    elif mode == "paired":
        assert condition is not None and subject_col is not None and contrast is not None
        obs_levels = pd.unique(pheno_work[condition].dropna()).tolist()
        target_val, ref_val = _resolve_binary_contrast(contrast, obs_levels, condition)

        # Enforce unique (subject, condition) and complete pairs.
        pair_dups = pheno_work.duplicated(subset=[subject_col, condition], keep=False)
        if pair_dups.any():
            dup_subjs = sorted(set(pheno_work.loc[pair_dups, subject_col].astype(str)))
            raise ConfigError(
                f"Duplicate ({subject_col!r}, {condition!r}) rows for participant(s): "
                f"{', '.join(dup_subjs[:5])}."
            )
        subj_counts = pheno_work.groupby(subject_col, sort=False)[condition].nunique()
        incomplete = subj_counts[subj_counts != 2]
        if len(incomplete):
            bad_subjs = [str(s) for s in incomplete.index[:5]]
            raise ConfigError(
                f"Incomplete pair(s) in {subject_col!r}/{condition!r} for {len(incomplete)} "
                f"participant(s) (e.g. {', '.join(bad_subjs)}); all participants must have both "
                f"{target_val!r} and {ref_val!r}."
            )
        if len(subj_counts) < 2:
            raise ConfigError(
                f"Paired design needs >= 2 complete participant pairs; got {len(subj_counts)}."
            )

        if confound_list:
            sub_ref = pheno_work[pheno_work[condition] == ref_val].set_index(subject_col)
            sub_tgt = pheno_work[pheno_work[condition] == target_val].set_index(subject_col)
            sub_tgt = sub_tgt.loc[sub_ref.index]
            for c in confound_list:
                if not pd.api.types.is_numeric_dtype(pheno_work[c]):
                    raise ConfigError(
                        f"Paired confound {c!r} must be numeric and vary across {condition!r}."
                    )
                diffs = (
                    pd.to_numeric(sub_tgt[c], errors="raise").to_numpy(dtype=float)
                    - pd.to_numeric(sub_ref[c], errors="raise").to_numpy(dtype=float)
                )
                if np.allclose(diffs, 0.0):
                    raise ConfigError(
                        f"Paired confound {c!r} is constant within every participant across "
                        f"{condition!r}; subject-constant covariates cancel in paired differences."
                    )

        if sites:
            site_per_subj = pheno_work.groupby(subject_col, sort=False)[sites].nunique()
            changing = site_per_subj[site_per_subj > 1]
            if len(changing):
                raise ConfigError(
                    f"Participant(s) {[str(x) for x in changing.index[:5]]} change {sites!r} "
                    "across paired conditions."
                )

        contrast_desc = (
            f"{condition}: {target_val} - {ref_val} within {subject_col} "
            f"(positive = {target_val} > {ref_val}; ref={ref_val})"
        )
        design_cfg = {
            "type": "paired",
            "subject": subject_col,
            "condition": condition,
            "levels": [_yaml_scalar(ref_val), _yaml_scalar(target_val)],
        }
        if confound_list:
            design_cfg["confounds"] = confound_list
        if sites:
            design_cfg["sites"] = sites
    else:
        assert interest is not None
        if not pd.api.types.is_numeric_dtype(pheno_work[interest]):
            raise ConfigError(
                f"Continuous --interest column {interest!r} must be numeric; "
                "for categorical binary groups use --group and --contrast."
            )
        vals = pd.to_numeric(pheno_work[interest], errors="raise").to_numpy(dtype=float)
        if pheno_work[interest].nunique() < 2 or float(np.std(vals)) == 0.0:
            raise ConfigError(
                f"Predictor {interest!r} is constant across observations after exclusions."
            )
        if len(pheno_work) < 3:
            raise ConfigError(
                f"GLM with --interest needs >= 3 observations; got {len(pheno_work)}."
            )
        contrast_desc = f"{interest} (positive = higher {interest})"
        design_cfg = {"type": "glm", "interest": interest}
        if confound_list:
            design_cfg["confounds"] = confound_list
        if sites:
            design_cfg["sites"] = sites
            design_cfg["harmonize"] = resolved_harmonize

    if sites:
        site_counts = pheno_work[sites].astype(str).value_counts().to_dict()
        if len(site_counts) < 2:
            raise ConfigError(
                f"--sites column {sites!r} has only {len(site_counts)} observed level(s); "
                "need >= 2 sites."
            )
        if resolved_harmonize in ("combat_only", "combat_site_dummies_glm"):
            small_sites = [k for k, v in site_counts.items() if v < 2]
            if small_sites:
                raise ConfigError(
                    f"ComBat harmonization ({resolved_harmonize}) requires >= 2 observations per site; "
                    f"single-observation site(s): {small_sites}."
                )
        if mode == "group":
            assert group is not None
            per_site_levels = pheno_work.groupby(sites, sort=False)[group].nunique()
            if int((per_site_levels > 1).sum()) == 0:
                raise ConfigError(
                    f"Group {group!r} is completely confounded with --sites {sites!r} "
                    "(every site contains only a single group level)."
                )

    inference_cfg: dict[str, Any] = {
        "method": str(method),
        "n_permutations": int(n_permutations),
    }
    if tested_tail is not None:
        inference_cfg["tested_tail"] = tested_tail
    else:
        inference_cfg["two_tailed"] = True
    if seed is not None:
        inference_cfg["rng"] = int(seed)
    if use_mp is not None:
        inference_cfg["use_mp"] = bool(use_mp)
    if n_processes is not None:
        inference_cfg["n_processes"] = int(n_processes)

    manifest_params: dict[str, Any] = {
        "pattern": resolved_pattern,
        "data_kind": resolved_kind,
        "strict_ids": True,
        "drop_unmatched": bool(drop_unmatched),
        "subject_regex": use_subject_regex,
    }
    if sep != ",":
        manifest_params["sep"] = sep
    if header:
        manifest_params["header"] = True
    if id_col:
        manifest_params["id_col"] = id_col
    if file_col:
        manifest_params["file_col"] = file_col
    if subject_col:
        manifest_params["subject_col"] = subject_col
    if condition:
        manifest_params["condition_col"] = condition

    manifest_paths: dict[str, str] = {
        "dir_path": str(data_path.resolve()),
        "pheno_path": str(pheno_file.resolve()),
    }
    if atlas_file is not None:
        manifest_paths["atlas"] = atlas_file

    manifest_dict: dict[str, Any] = {
        "schema_version": 1,
        "name": f"compare_{mode}",
        "loader": "ConnectivityMatrixLoader",
        "paths": manifest_paths,
        "params": manifest_params,
    }

    analysis_dict: dict[str, Any] = {
        "data": "manifest.yaml",
        "output": "replay",
        "design": design_cfg,
        "inference": inference_cfg,
        "alpha": float(alpha),
    }
    if atlas_resolved is not None:
        analysis_dict["atlas"] = atlas_resolved

    # Revalidate full pipeline config in memory before writing any files.
    validation = validate_loaded_dataset(dataset, check_inference_ready=False)
    kwargs, summary = build_analysis(dataset, analysis_dict)
    base_dir = out_path.resolve() if out_path is not None else data_path.resolve()
    atlas_obj = _atlas(
        atlas_resolved,
        dataset,
        base_dir,
        summary["n_regions"],
        lut_spec=None,
    )
    preflight = preflight_facts(dataset, analysis_dict, summary, atlas_obj)
    if preflight["errors"]:
        raise ConfigError("Preflight failed: " + "; ".join(preflight["errors"]))
    if validation.errors:
        raise ConfigError("Dataset validation failed: " + "; ".join(validation.errors))

    X_qc, col_names_qc, balance_qc = _design_matrix_for_qc(dataset, analysis_dict, kwargs)
    dd_line = "not applicable"
    if X_qc is not None:
        dd = design_diagnostics(X_qc, names=col_names_qc)
        if dd["rank_deficient"]:
            raise ConfigError(
                "Design matrix is rank-deficient / confounded "
                f"(rank={dd['matrix_rank']}/{X_qc.shape[1]}; flags={dd['flags']})."
            )
        preflight["warnings"].extend(dd["flags"])
        dd_line = (
            f"rank={dd['matrix_rank']}/{X_qc.shape[1]}, "
            f"cond={dd['condition_number']:.2f}, "
            f"cond_std={dd['condition_number_standardized']:.2f}, "
            f"vif_max={dd['vif_max']:.2f}"
        )

    matching_info = (dataset.provenance or {}).get("matching", {})
    atlas_label = atlas_resolved or getattr(atlas_obj, "source", None) or "none"
    site_desc = _site_policy_description(sites, resolved_harmonize, mode=mode)
    model_summary = _format_model_summary(
        analysis_dict, kwargs, harmonize_strategy=balance_qc.get("harmonize_strategy")
    )

    if dry_run:
        target_display = str(out_path) if out_path is not None else "<OUT_DIR>"
        print("conninfpy compare — dry-run (no permutations run, no files written)")
        print(f"  preflight:     {preflight['status']}")
        print(f"  mode:          {mode} ({summary['design']})")
        if model_summary:
            print(f"  model:         {model_summary}")
        print(f"  contrast:      {contrast_desc}")
        if summary["design"] == "paired":
            print(
                f"  sample:        {summary['n_scans_in_data']} matched scans -> "
                f"{summary['n_pairs_used']} complete pairs ({summary['n_dropped']} dropped)"
            )
        else:
            print(
                f"  sample:        {summary['n_subjects_used']}/{matching_info.get('n_matched', len(pheno))} "
                "matched observations used"
            )
        print(
            "  exclusions:    "
            f"unmatched_files={matching_info.get('n_dropped_unmatched_files', 0)}, "
            f"unmatched_pheno={matching_info.get('n_dropped_unmatched_pheno', 0)}, "
            f"missing_design={n_dropped_missing}"
        )
        print(f"  site_policy:   {site_desc}")
        print(f"  regions:       {summary['n_regions']} (scale={resolved_kind})")
        print(f"  atlas:         {atlas_label}")
        print(f"  method:        {method} (unit={preflight['inference_unit']}, alpha={alpha})")
        print(f"  permutations:  {n_permutations}")
        print(f"  seed:          {seed if seed is not None else 'none'}")
        print(f"  design_diag:   {dd_line}")
        for w in preflight["warnings"] + validation.warnings + (dataset.warnings or []):
            print(f"  WARNING:       {w}")
        print(f"  replay:        conninfpy run {target_display}/analysis.yaml --out <fresh_out_dir>")
        return {
            "dry_run": True,
            "manifest": manifest_dict,
            "analysis": analysis_dict,
            "matching": matching_info,
            "n_dropped_missing": n_dropped_missing,
            "summary": summary,
            "preflight": preflight,
        }

    assert out_path is not None
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.yaml"
    analysis_path = out_path / "analysis.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8")
    analysis_path.write_text(yaml.safe_dump(analysis_dict, sort_keys=False), encoding="utf-8")

    result = run(
        analysis_path,
        out_dir=out_path,
        force=True,
        n_permutations=n_permutations,
        use_mp=use_mp,
        n_processes=n_processes,
        method=method,
        seed=seed,
        atlas=atlas_resolved,
    )

    plot_files: list[Path] = []
    if plot:
        plot_files = _render_compare_plots(
            out_path,
            analysis_dict,
            atlas_obj,
            contrast_desc,
            tested_tail,
            mode=mode,
            target_val=target_val,
            ref_val=ref_val,
            interest_col=interest,
        )

    print(f"  contrast:      {contrast_desc}")
    print(f"  site_policy:   {site_desc}")
    print(
        "  exclusions:    "
        f"unmatched_files={matching_info.get('n_dropped_unmatched_files', 0)}, "
        f"unmatched_pheno={matching_info.get('n_dropped_unmatched_pheno', 0)}, "
        f"missing_design={n_dropped_missing}"
    )
    if plot_files:
        print(f"  plots:         {', '.join(p.name for p in plot_files)}")
    print(f"  replay:        conninfpy run {analysis_path} --out <fresh_out_dir>")
    return {
        "dry_run": False,
        "out": out_path,
        "manifest_path": manifest_path,
        "analysis_path": analysis_path,
        "plot_files": plot_files,
        "matching": matching_info,
        "n_dropped_missing": n_dropped_missing,
        "result": result,
    }


def compare_from_args(args: Any) -> dict[str, Any]:
    """Dispatch helper from parsed ``argparse.Namespace`` to :func:`compare_command`."""
    use_mp: bool | None = None
    if getattr(args, "no_mp", False):
        use_mp = False
    elif getattr(args, "n_jobs", None) is not None and args.n_jobs > 1:
        use_mp = True

    return compare_command(
        data_dir=args.data,
        pheno_path=args.pheno,
        out_dir=args.out,
        group=args.group,
        paired=args.paired,
        condition=args.condition,
        contrast=args.contrast,
        interest=args.interest,
        confounds=args.confounds,
        sites=args.sites,
        harmonize=args.harmonize,
        id_col=args.id_col,
        file_col=args.file_col,
        subject_col=args.subject_col,
        pattern=args.pattern,
        sep=args.sep,
        header=args.header,
        kind=args.kind,
        atlas=args.atlas,
        method=args.method,
        n_permutations=args.n_permutations,
        alpha=args.alpha,
        seed=args.seed,
        tested_tail=args.tested_tail,
        use_mp=use_mp,
        n_processes=args.n_jobs,
        drop_unmatched=args.drop_unmatched,
        drop_missing=args.drop_missing,
        dry_run=args.dry_run,
        force=args.force,
        plot=args.plot,
    )
