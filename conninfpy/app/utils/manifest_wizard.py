"""Folder inspection and DatasetManifest v1 builder helpers for the Streamlit app."""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
import yaml

from conninfpy._cli_tools import (
    _infer_matrix_kind,
    _inspect_tabular_sample,
    _rel_manifest_path,
    init_manifest,
)
from conninfpy.loaders.builtins import SUBJECT_REGEX

ChecklistStatus = Literal["ok", "warning", "error"]


@dataclass
class ChecklistItem:
    """Single readiness check item for folder inspection."""

    label: str
    status: ChecklistStatus
    detail: str
    guidance: Optional[str] = None


@dataclass
class FolderInspectionResult:
    """Result of inspecting a study data folder and preparing a DatasetManifest."""

    folder_exists: bool
    detected_loader: Optional[str] = None
    data_kind: Optional[str] = None
    n_subjects: int = 0
    n_rois: Optional[int] = None
    bold_files: list[str] = field(default_factory=list)
    confound_files: list[str] = field(default_factory=list)
    pheno_path: Optional[str] = None
    atlas_image_path: Optional[str] = None
    atlas_metadata: Optional[str] = None
    nilearn_available: bool = False
    ready_for_manifest: bool = False
    checklist: list[ChecklistItem] = field(default_factory=list)
    manifest_yaml: Optional[str] = None
    manifest_dict: Optional[dict[str, Any]] = None
    source_root: Optional[str] = None
    file_records: list[dict[str, Any]] = field(default_factory=list)
    pheno_records: list[dict[str, Any]] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    unmatched_pheno_ids: list[str] = field(default_factory=list)
    required_confirmations: list[str] = field(default_factory=list)
    atlas_evidence: list[str] = field(default_factory=list)
    transient: bool = False


def _auto_detect_pheno(data_dir: Path, explicit_pheno: Optional[str]) -> tuple[Optional[Path], bool, Optional[str]]:
    """Resolve explicit or auto-detected phenotype table.

    Returns ``(resolved_path, was_explicit, error_message)``.
    """
    if explicit_pheno and explicit_pheno.strip():
        p = Path(explicit_pheno.strip()).expanduser()
        if p.is_file():
            return p.resolve(), True, None
        return None, True, f"Phenotype file not found: {p}"

    candidates = [
        data_dir / "participants.tsv",
        data_dir / "participants.csv",
        data_dir / "pheno.tsv",
        data_dir / "pheno.csv",
        data_dir.parent / "participants.tsv",
        data_dir.parent / "participants.csv",
        data_dir.parent.parent / "participants.tsv",
        data_dir.parent.parent / "participants.csv",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve(), False, None
    return None, False, None


def _extract_data_subject_ids(files: list[Path]) -> list[str]:
    """Subject IDs the directory loaders will extract from file names."""
    ids: list[str] = []
    for p in files:
        m = re.search(SUBJECT_REGEX, p.name)
        ids.append(m.group(1) if m else p.stem)
    return ids


def _check_subject_id_column(resolved_pheno: Path, checklist: list[ChecklistItem]) -> bool:
    """Verify the phenotype table carries a recognized subject ID column.

    Returns False when it does not: the loaders would ignore the whole table
    at load time, so manifest preparation stops with an actionable error.
    """
    from conninfpy.loaders.builtins import (
        _SUBJECT_ID_CANDIDATES,
        _match_subject_id_column,
        _read_pheno_table,
    )

    try:
        pheno_df = _read_pheno_table(resolved_pheno)
    except Exception as exc:
        checklist.append(
            ChecklistItem(
                label="Subject ID column",
                status="error",
                detail=f"Could not read `{resolved_pheno.name}`: {exc}",
                guidance="Check the file encoding and format (CSV / TSV / XLSX).",
            )
        )
        return False
    id_col = _match_subject_id_column(pheno_df)
    if id_col is None:
        cols = ", ".join(str(c) for c in pheno_df.columns) or "(no columns)"
        accepted = ", ".join(f"`{c}`" for c in _SUBJECT_ID_CANDIDATES)
        checklist.append(
            ChecklistItem(
                label="Subject ID column",
                status="error",
                detail=f"`{resolved_pheno.name}` has no recognized subject ID column. Columns found: {cols}.",
                guidance=(
                    f"Rename one column to one of (case-insensitive): {accepted}. "
                    "Otherwise the whole table is ignored when the manifest loads."
                ),
            )
        )
        return False
    checklist.append(
        ChecklistItem(label="Subject ID column", status="ok", detail=f"`{id_col}` in `{resolved_pheno.name}`.")
    )
    return True


def _pheno_checklist_items(
    resolved_pheno: Optional[Path],
    pheno_explicit: bool,
    pheno_err: Optional[str],
    checklist: list[ChecklistItem],
) -> bool:
    """Append the phenotype-table checklist items (existence + subject ID column).

    Returns False when the table cannot be joined by subject ID; manifest
    preparation should stop in that case.
    """
    if pheno_err:
        checklist.append(
            ChecklistItem(
                label="Phenotype table",
                status="warning",
                detail=pheno_err,
                guidance=(
                    "Provide a valid `participants.tsv` / `pheno.csv` with `participant_id` or `subject_id` "
                    "(plus group/age/covariates; BIDS `n/a` values are supported), or leave blank if using group subfolders."
                ),
            )
        )
        return True
    if resolved_pheno is None:
        checklist.append(
            ChecklistItem(
                label="Phenotype table",
                status="warning",
                detail="No `participants.tsv` or `pheno.csv` found.",
                guidance=(
                    "Expected columns: `participant_id` or `subject_id` plus group/age/covariates "
                    "(BIDS `n/a` supported). Optional if data are organized into group subfolders."
                ),
            )
        )
        return True
    src = "provided" if pheno_explicit else "auto-detected"
    checklist.append(
        ChecklistItem(
            label="Phenotype table",
            status="ok",
            detail=f"{resolved_pheno.name} ({src})",
        )
    )
    return _check_subject_id_column(resolved_pheno, checklist)


def _check_pheno_alignment(
    resolved_pheno: Optional[Path], data_ids: list[str], checklist: list[ChecklistItem]
) -> None:
    """Warn when phenotype rows and data subjects do not line up."""
    if resolved_pheno is None:
        return
    from conninfpy.loaders.builtins import _align_pheno_ids, _match_subject_id_column, _read_pheno_table

    try:
        pheno_df = _read_pheno_table(resolved_pheno)
    except Exception:
        return
    id_col = _match_subject_id_column(pheno_df)
    if id_col is None:
        return
    data_ids = [str(i) for i in data_ids]
    aligned = _align_pheno_ids(pd.Series(data_ids, dtype=object), pheno_df[id_col])
    data_set = set(data_ids)
    ext_set = set(aligned)
    missing = [i for i in data_ids if i not in ext_set]
    if missing:
        sample = ", ".join(missing[:5])
        checklist.append(
            ChecklistItem(
                label="Phenotype alignment",
                status="warning",
                detail=f"{len(missing)} data subject(s) have no row in `{resolved_pheno.name}` (e.g. {sample}).",
                guidance="Add a row for every subject, or their phenotype columns stay missing after load.",
            )
        )
    extra = sorted(ext_set - data_set)
    if extra:
        sample = ", ".join(extra[:5])
        checklist.append(
            ChecklistItem(
                label="Phenotype alignment",
                status="warning",
                detail=f"{len(extra)} phenotype row(s) match no data subject (e.g. {sample}).",
                guidance="Check the ID values — unmatched rows are ignored when the manifest loads.",
            )
        )


def _check_pheno_row_count(
    resolved_pheno: Optional[Path], n_subjects: int, checklist: list[ChecklistItem]
) -> None:
    """Warn when a single-stack phenotype table has a different row count."""
    if resolved_pheno is None:
        return
    from conninfpy.loaders.builtins import _read_pheno_table

    try:
        n_rows = len(_read_pheno_table(resolved_pheno))
    except Exception:
        return
    if n_rows != n_subjects:
        checklist.append(
            ChecklistItem(
                label="Phenotype alignment",
                status="warning",
                detail=f"`{resolved_pheno.name}` has {n_rows} row(s) for {n_subjects} subject(s) in the data file.",
                guidance="A 3D array file pairs phenotype rows with array slices by order; the counts must match.",
            )
        )


def _check_bna_cache(use_builtin_bna: bool, checklist: list[ChecklistItem]) -> None:
    """Warn when the built-in BNA-246 atlas was requested but is not prepared."""
    if not use_builtin_bna:
        return
    from conninfpy.atlas.resources import atlas_resource_available

    if atlas_resource_available("bna246.csv") and atlas_resource_available("bna246_hierarchy.csv"):
        return
    checklist.append(
        ChecklistItem(
            label="BNA-246 atlas cache",
            status="warning",
            detail=(
                "Built-in Brainnetome-246 was selected but `bna246.csv` / `bna246_hierarchy.csv` "
                "are not in the atlas cache."
            ),
            guidance=(
                "Prepare it in Data (Atlas metadata → Prepare BNA-246 atlas) or run "
                "`conninfpy download-atlases --accept-licenses`. The manual is in the Workspace "
                "Documentation tab."
            ),
        )
    )


def _inspect_data_file(
    data_file: Path,
    *,
    pheno_path: Optional[str] = None,
    use_builtin_bna: bool = False,
    dataset_name: Optional[str] = None,
    out_manifest_path: Optional[str | Path] = None,
    nilearn_ok: bool = False,
) -> FolderInspectionResult:
    """Inspect a single 3D NumPy file (.npy/.npz) and prepare a NumpyLoader manifest."""
    checklist: list[ChecklistItem] = []
    resolved = data_file.resolve()
    base_dir = Path(out_manifest_path).resolve().parent if out_manifest_path is not None else None

    checklist.append(ChecklistItem(label="Data file", status="ok", detail=str(resolved)))

    resolved_pheno, pheno_explicit, pheno_err = _auto_detect_pheno(resolved.parent, pheno_path)
    if not _pheno_checklist_items(resolved_pheno, pheno_explicit, pheno_err, checklist):
        return FolderInspectionResult(
            folder_exists=True,
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            nilearn_available=nilearn_ok,
            ready_for_manifest=False,
            checklist=checklist,
        )

    def _fail(label: str, detail: str, guidance: str) -> FolderInspectionResult:
        checklist.append(ChecklistItem(label=label, status="error", detail=detail, guidance=guidance))
        return FolderInspectionResult(
            folder_exists=True,
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            nilearn_available=nilearn_ok,
            ready_for_manifest=False,
            checklist=checklist,
        )

    if resolved.suffix.lower() not in (".npy", ".npz"):
        return _fail(
            "Data file format",
            f"Unsupported file type `{resolved.suffix}`; expected `.npy` or `.npz`.",
            "Point at a folder of per-subject files instead, or save the array as a pickle-free `.npy`.",
        )

    try:
        loaded = np.load(resolved, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded:
                arr = np.asarray(loaded[loaded.files[0]])
        else:
            arr = np.asarray(loaded)
    except Exception as exc:
        return _fail(
            "Data file format",
            f"Could not read `{resolved.name}`: {exc}",
            "The file must hold a pickle-free NumPy array — a 3D stack of matrices or time series.",
        )

    if arr.ndim != 3:
        return _fail(
            "Data file format",
            f"Expected a 3D array `(subjects, …, ROIs)` in `{resolved.name}`, got shape {arr.shape}.",
            "A single file holds the whole stack: `(n_subjects, N, N)` matrices or `(n_subjects, T, N)` time series.",
        )

    n_subjects = int(arr.shape[0])
    n_rois = int(arr.shape[2])
    data_kind = "timeseries" if arr.shape[1] != arr.shape[2] else _infer_matrix_kind(arr[0])
    checklist.append(
        ChecklistItem(
            label="Data file format",
            status="ok",
            detail=f"3D array, {n_subjects} subject(s), {n_rois} ROIs (`{data_kind}`).",
        )
    )
    _check_pheno_row_count(resolved_pheno, n_subjects, checklist)
    _check_bna_cache(use_builtin_bna, checklist)

    atlas_arg: Optional[str] = "bna246.csv" if use_builtin_bna else None
    manifest_yaml = init_manifest(
        data_file=resolved,
        pheno_path=resolved_pheno,
        out_path=None,
        kind="auto",
        atlas=atlas_arg,
        name=(dataset_name or "").strip() or resolved.stem,
    )
    manifest_dict = yaml.safe_load(manifest_yaml)
    if out_manifest_path is not None and isinstance(manifest_dict, dict):
        # Re-relativize paths if out_manifest_path was specified without writing to disk yet
        paths_block = manifest_dict.get("paths", {})
        if "data_path" in paths_block:
            paths_block["data_path"] = _rel_manifest_path(resolved, base_dir)
        if "pheno_path" in paths_block and resolved_pheno is not None:
            paths_block["pheno_path"] = _rel_manifest_path(resolved_pheno, base_dir)
        manifest_yaml = yaml.safe_dump(manifest_dict, sort_keys=False)

    return FolderInspectionResult(
        folder_exists=True,
        detected_loader="NumpyLoader",
        data_kind=data_kind,
        n_subjects=n_subjects,
        n_rois=n_rois,
        pheno_path=str(resolved_pheno) if resolved_pheno else None,
        atlas_metadata="BUILTIN:bna246.csv" if use_builtin_bna else None,
        nilearn_available=nilearn_ok,
        ready_for_manifest=True,
        checklist=checklist,
        manifest_yaml=manifest_yaml,
        manifest_dict=manifest_dict,
    )


def inspect_and_prepare_manifest(
    data_dir: str | Path,
    *,
    pheno_path: Optional[str] = None,
    atlas_image_path: Optional[str] = None,
    use_builtin_bna: bool = False,
    dataset_name: Optional[str] = None,
    out_manifest_path: Optional[str | Path] = None,
) -> FolderInspectionResult:
    """Inspect a study folder and generate a v1 ``DatasetManifest`` YAML when possible."""
    from conninfpy.app.utils.helpers import require_local_paths
    require_local_paths()
    checklist: list[ChecklistItem] = []
    nilearn_ok = importlib.util.find_spec("nilearn") is not None

    raw_dir = str(data_dir or "").strip()
    if not raw_dir:
        checklist.append(
            ChecklistItem(
                label="Data folder",
                status="error",
                detail="No data path provided.",
                guidance=(
                    "Enter a path to an fMRIPrep derivatives directory, a folder of `.npy`/`.csv`/`.tsv` "
                    "files, or a single 3D `.npy`/`.npz` array file."
                ),
            )
        )
        return FolderInspectionResult(folder_exists=False, nilearn_available=nilearn_ok, checklist=checklist)

    dd_p = Path(raw_dir).expanduser()
    if dd_p.is_file():
        return _inspect_data_file(
            dd_p,
            pheno_path=pheno_path,
            use_builtin_bna=use_builtin_bna,
            dataset_name=dataset_name,
            out_manifest_path=out_manifest_path,
            nilearn_ok=nilearn_ok,
        )
    if not dd_p.is_dir():
        checklist.append(
            ChecklistItem(
                label="Data folder",
                status="error",
                detail=f"Path not found: {dd_p}",
                guidance=(
                    "Verify the path exists on disk (a data folder or a single 3D `.npy`/`.npz` file), or run "
                    "`python examples/fmriprep_nilearn/run_fmriprep_workflow.py --synthetic` "
                    "to generate a small synthetic fMRIPrep layout for testing."
                ),
            )
        )
        return FolderInspectionResult(folder_exists=False, nilearn_available=nilearn_ok, checklist=checklist)

    dd_resolved = dd_p.resolve()
    checklist.append(ChecklistItem(label="Data folder", status="ok", detail=str(dd_resolved)))

    base_dir = Path(out_manifest_path).resolve().parent if out_manifest_path is not None else None
    resolved_pheno, pheno_explicit, pheno_err = _auto_detect_pheno(dd_resolved, pheno_path)
    if not _pheno_checklist_items(resolved_pheno, pheno_explicit, pheno_err, checklist):
        return FolderInspectionResult(
            folder_exists=True,
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            nilearn_available=nilearn_ok,
            ready_for_manifest=False,
            checklist=checklist,
        )

    # 1. Check for fMRIPrep derivatives
    bold_files = sorted(dd_resolved.rglob("*desc-preproc_bold.nii.gz"))
    if bold_files:
        confound_files = sorted(dd_resolved.rglob("*confounds*.tsv"))
        checklist.append(
            ChecklistItem(
                label="fMRIPrep BOLD files",
                status="ok",
                detail=f"Found {len(bold_files)} `*_desc-preproc_bold.nii.gz` file(s).",
            )
        )
        if confound_files and len(confound_files) >= len(bold_files):
            checklist.append(
                ChecklistItem(
                    label="fMRIPrep confounds",
                    status="ok",
                    detail=f"Found {len(confound_files)} confound TSV file(s).",
                )
            )
        elif confound_files:
            checklist.append(
                ChecklistItem(
                    label="fMRIPrep confounds",
                    status="warning",
                    detail=f"Found {len(confound_files)} confound TSV(s) for {len(bold_files)} BOLD file(s).",
                    guidance=(
                        "Some subjects may be missing `*_desc-confounds_timeseries.tsv` next to their BOLD file "
                        "under `sub-*/func/`."
                    ),
                )
            )
        else:
            checklist.append(
                ChecklistItem(
                    label="fMRIPrep confounds",
                    status="warning",
                    detail="No `*_desc-confounds_timeseries.tsv` files found.",
                    guidance=(
                        "Expected BIDS derivatives layout: `sub-*/func/*_desc-preproc_bold.nii.gz` and "
                        "`*_desc-confounds_timeseries.tsv`. For a quick test layout, run "
                        "`python examples/fmriprep_nilearn/run_fmriprep_workflow.py --synthetic`."
                    ),
                )
            )

        if resolved_pheno is not None:
            _check_pheno_alignment(resolved_pheno, _extract_data_subject_ids(bold_files), checklist)
        _check_bna_cache(use_builtin_bna, checklist)

        # Atlas NIfTI resolution for fMRIPrep
        atlas_img_ref: Optional[str] = None
        atlas_meta_ref: Optional[str] = None
        n_rois: Optional[int] = None
        raw_atlas = str(atlas_image_path or "").strip()

        if use_builtin_bna:
            atlas_img_ref = "BUILTIN:bna_246_2mm"
            atlas_meta_ref = "BUILTIN:bna246.csv"
            n_rois = 246
            checklist.append(
                ChecklistItem(
                    label="Volumetric atlas NIfTI",
                    status="ok",
                    detail="Using built-in Brainnetome-246 (`BUILTIN:bna_246_2mm` + `BUILTIN:bna246.csv`).",
                )
            )
        elif raw_atlas:
            if raw_atlas.startswith("BUILTIN:"):
                atlas_img_ref = raw_atlas
                if raw_atlas == "BUILTIN:bna_246_2mm":
                    atlas_meta_ref = "BUILTIN:bna246.csv"
                    n_rois = 246
                checklist.append(ChecklistItem(label="Volumetric atlas NIfTI", status="ok", detail=raw_atlas))
            else:
                ap = Path(raw_atlas).expanduser()
                if ap.is_file():
                    atlas_img_ref = _rel_manifest_path(ap.resolve(), base_dir)
                    checklist.append(
                        ChecklistItem(label="Volumetric atlas NIfTI", status="ok", detail=str(ap.resolve()))
                    )
                else:
                    checklist.append(
                        ChecklistItem(
                            label="Volumetric atlas NIfTI",
                            status="error",
                            detail=f"Atlas NIfTI not found: {ap}",
                            guidance=(
                                "Check the NIfTI path, select built-in `BUILTIN:bna_246_2mm`, or fetch "
                                "Schaefer-100 / Craddock-200 via `nilearn.datasets.fetch_atlas_schaefer_2018()` / "
                                "`fetch_atlas_craddock_2012()` (see `examples/fmriprep_nilearn/`)."
                            ),
                        )
                    )
        else:
            atlas_img_ref = "BUILTIN:bna_246_2mm"
            atlas_meta_ref = "BUILTIN:bna246.csv"
            n_rois = 246
            checklist.append(
                ChecklistItem(
                    label="Volumetric atlas NIfTI",
                    status="warning",
                    detail="No custom atlas NIfTI provided; defaulting to `BUILTIN:bna_246_2mm` (`BUILTIN:bna246.csv`).",
                    guidance=(
                        "You can use the built-in Brainnetome-246 atlas right away, or provide a custom 3D parcel "
                        "NIfTI fetched via `nilearn.datasets.fetch_atlas_schaefer_2018()` / "
                        "`fetch_atlas_craddock_2012()` (see `examples/fmriprep_nilearn/`)."
                    ),
                )
            )

        if not nilearn_ok:
            checklist.append(
                ChecklistItem(
                    label="nilearn dependency",
                    status="warning",
                    detail="`nilearn` is not installed in this environment (required for fMRIPrep ROI extraction).",
                    guidance='Install with `pip install "conninfpy[app]"` or `pip install nilearn`.',
                )
            )
        else:
            checklist.append(
                ChecklistItem(label="nilearn dependency", status="ok", detail="`nilearn` is available.")
            )

        has_atlas_error = any(c.label == "Volumetric atlas NIfTI" and c.status == "error" for c in checklist)
        if has_atlas_error or atlas_img_ref is None:
            return FolderInspectionResult(
                folder_exists=True,
                detected_loader="FmriprepDerivativesLoader",
                data_kind="timeseries",
                n_subjects=len(bold_files),
                bold_files=[str(p) for p in bold_files],
                confound_files=[str(p) for p in confound_files],
                pheno_path=str(resolved_pheno) if resolved_pheno else None,
                nilearn_available=nilearn_ok,
                ready_for_manifest=False,
                checklist=checklist,
            )

        paths: dict[str, Any] = {
            "derivatives_dir": _rel_manifest_path(dd_resolved, base_dir),
        }
        if resolved_pheno is not None:
            paths["pheno_path"] = _rel_manifest_path(resolved_pheno, base_dir)
        paths["atlas_image_path"] = atlas_img_ref
        if atlas_meta_ref is not None:
            paths["atlas_metadata"] = atlas_meta_ref

        checks: dict[str, Any] = {"expected_data_kind": "timeseries"}
        if n_rois is not None:
            checks["expected_rois"] = n_rois

        manifest_dict: dict[str, Any] = {
            "schema_version": 1,
            "name": (dataset_name or "").strip() or dd_resolved.name,
            "loader": "FmriprepDerivativesLoader",
            "paths": paths,
            "params": {
                "bold_pattern": "sub-*/func/*desc-preproc_bold.nii.gz",
                "confounds_pattern": "sub-*/func/*desc-confounds_timeseries.tsv",
                "subject_regex": SUBJECT_REGEX,
                "denoising": {
                    "strategy": 4,
                    "n_compcor": 10,
                    "use_GSR": False,
                },
            },
            "checks": checks,
        }
        header = (
            "# ConnInfPy dataset manifest (loader=FmriprepDerivativesLoader)\n"
            f"# Detected: bold_files={len(bold_files)}, confounds={len(confound_files)}\n"
        )
        manifest_yaml = header + yaml.safe_dump(manifest_dict, sort_keys=False)

        return FolderInspectionResult(
            folder_exists=True,
            detected_loader="FmriprepDerivativesLoader",
            data_kind="timeseries",
            n_subjects=len(bold_files),
            n_rois=n_rois,
            bold_files=[str(p) for p in bold_files],
            confound_files=[str(p) for p in confound_files],
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            atlas_image_path=atlas_img_ref,
            atlas_metadata=atlas_meta_ref,
            nilearn_available=nilearn_ok,
            ready_for_manifest=True,
            checklist=checklist,
            manifest_yaml=manifest_yaml,
            manifest_dict=manifest_dict,
        )

    # 2. Check for connectivity matrices or timeseries files (.npy, .tsv, .csv)
    pheno_abs = resolved_pheno.resolve() if resolved_pheno is not None else None
    chosen_ext: Optional[str] = None
    matched_files: list[Path] = []
    for ext in (".npy", ".tsv", ".csv"):
        cands = sorted(dd_resolved.glob(f"*{ext}"))
        if not cands:
            cands = sorted(dd_resolved.rglob(f"*{ext}"))
        cands = [
            p
            for p in cands
            if (pheno_abs is None or p.resolve() != pheno_abs)
            and p.name.lower() not in ("participants.tsv", "participants.csv", "pheno.tsv", "pheno.csv")
        ]
        if cands:
            chosen_ext = ext
            matched_files = cands
            break

    if not matched_files or chosen_ext is None:
        checklist.append(
            ChecklistItem(
                label="Data files",
                status="error",
                detail=f"No supported neuroimaging files found in {dd_resolved}.",
                guidance=(
                    "Expected either fMRIPrep derivatives (`sub-*/func/*_desc-preproc_bold.nii.gz` & "
                    "`*_desc-confounds_timeseries.tsv`) or per-subject `.npy` / `.csv` / `.tsv` connectivity "
                    "matrices or ROI time series. To generate a synthetic fMRIPrep test folder, run "
                    "`python examples/fmriprep_nilearn/run_fmriprep_workflow.py --synthetic`."
                ),
            )
        )
        return FolderInspectionResult(
            folder_exists=True,
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            nilearn_available=nilearn_ok,
            ready_for_manifest=False,
            checklist=checklist,
        )

    sample = matched_files[0]
    try:
        if chosen_ext == ".npy":
            arr = np.asarray(np.load(sample), dtype=np.float64)
        else:
            sep = "\t" if chosen_ext == ".tsv" else ","
            arr, _ = _inspect_tabular_sample(sample, sep=sep)
    except Exception as exc:
        checklist.append(
            ChecklistItem(
                label="Data files",
                status="error",
                detail=f"Could not parse sample file `{sample.name}`: {exc}",
                guidance="Ensure each `.npy`, `.csv`, or `.tsv` file contains a numeric 2D array (ROIs×ROIs or T×ROIs).",
            )
        )
        return FolderInspectionResult(
            folder_exists=True,
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            nilearn_available=nilearn_ok,
            ready_for_manifest=False,
            checklist=checklist,
        )

    if arr.ndim != 2:
        checklist.append(
            ChecklistItem(
                label="Data files",
                status="error",
                detail=f"Expected a 2D array in `{sample.name}`, got shape {arr.shape}.",
                guidance="Per-subject files should be 2D: `(ROIs, ROIs)` for matrices or `(timepoints, ROIs)` for time series.",
            )
        )
        return FolderInspectionResult(
            folder_exists=True,
            pheno_path=str(resolved_pheno) if resolved_pheno else None,
            nilearn_available=nilearn_ok,
            ready_for_manifest=False,
            checklist=checklist,
        )

    n_rois = int(arr.shape[1])
    is_square = arr.shape[0] == arr.shape[1]
    is_sym = is_square and bool(np.allclose(arr, arr.T, atol=1e-4, equal_nan=True))
    if is_square and is_sym:
        detected_loader = "ConnectivityMatrixLoader"
        data_kind = _infer_matrix_kind(arr)
    else:
        detected_loader = "TimeseriesDirectoryLoader"
        data_kind = "timeseries"

    checklist.append(
        ChecklistItem(
            label="Data files",
            status="ok",
            detail=f"Found {len(matched_files)} `{chosen_ext}` file(s) ({detected_loader}, {n_rois} ROIs, `{data_kind}`).",
        )
    )

    _check_pheno_alignment(resolved_pheno, _extract_data_subject_ids(matched_files), checklist)
    _check_bna_cache(use_builtin_bna, checklist)

    atlas_arg: Optional[str] = "bna246.csv" if use_builtin_bna else None
    manifest_yaml = init_manifest(
        data_dir=dd_resolved,
        pheno_path=resolved_pheno,
        out_path=None,
        kind="auto",
        atlas=atlas_arg,
        name=(dataset_name or "").strip() or dd_resolved.name,
    )
    # Strip the init_manifest stdout print side-effect? init_manifest prints only when out_path is None,
    # which is harmless, and returns the YAML string.
    manifest_dict = yaml.safe_load(manifest_yaml)
    if out_manifest_path is not None and isinstance(manifest_dict, dict):
        # Re-relativize paths if out_manifest_path was specified without writing to disk yet
        paths_block = manifest_dict.get("paths", {})
        if "dir_path" in paths_block:
            paths_block["dir_path"] = _rel_manifest_path(dd_resolved, base_dir)
        if "pheno_path" in paths_block and resolved_pheno is not None:
            paths_block["pheno_path"] = _rel_manifest_path(resolved_pheno, base_dir)
        manifest_yaml = yaml.safe_dump(manifest_dict, sort_keys=False)

    return FolderInspectionResult(
        folder_exists=True,
        detected_loader=detected_loader,
        data_kind=data_kind,
        n_subjects=len(matched_files),
        n_rois=n_rois,
        pheno_path=str(resolved_pheno) if resolved_pheno else None,
        atlas_metadata="BUILTIN:bna246.csv" if use_builtin_bna else None,
        nilearn_available=nilearn_ok,
        ready_for_manifest=True,
        checklist=checklist,
        manifest_yaml=manifest_yaml,
        manifest_dict=manifest_dict,
    )
