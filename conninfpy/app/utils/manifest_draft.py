"""Strict, in-memory study inspection and manifest drafts for the local app."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from conninfpy._cli_tools import _infer_matrix_kind, _inspect_tabular_sample
from conninfpy.app.utils.manifest_wizard import (
    ChecklistItem,
    FolderInspectionResult,
    _auto_detect_pheno,
    _check_bna_cache,
    _extract_data_subject_ids,
    _pheno_checklist_items,
)
from conninfpy.atlas.metadata import AtlasInfo
from conninfpy.loaders.base import DatasetPreview
from conninfpy.loaders.builtins import (
    SUBJECT_REGEX,
    _match_subject_id_column,
    _read_pheno_table,
    _strict_observation_policy,
    _strip_sub_prefix,
)
from conninfpy.loaders.manifest import ManifestLoader


def dump_manifest_yaml(data: dict[str, Any]) -> str:
    return yaml.safe_dump(data, sort_keys=False)


def parse_manifest_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("The manifest must be a YAML mapping.")
    return data


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        import os

        return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def _result(
    root: Path,
    checklist: list[ChecklistItem],
    **kwargs: Any,
) -> FolderInspectionResult:
    manifest_dict = kwargs.pop("manifest_dict", None)
    return FolderInspectionResult(
        folder_exists=True,
        checklist=checklist,
        source_root=str(root),
        manifest_dict=manifest_dict,
        manifest_yaml=dump_manifest_yaml(manifest_dict) if manifest_dict else None,
        **kwargs,
    )


def _nifti_shape(path: Path) -> tuple[int, ...]:
    import nibabel as nib

    image = nib.load(path)
    return tuple(int(v) for v in getattr(image, "shape"))


def _array_shape(path: Path) -> tuple[tuple[int, ...], np.ndarray | None, bool | None]:
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        return tuple(int(v) for v in array.shape), None, None
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != 1:
                raise ValueError(f"NPZ file must contain exactly one array: {path.name}.")
            array = np.asarray(archive[archive.files[0]])
        return tuple(int(v) for v in array.shape), array, None
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    array, has_header = _inspect_tabular_sample(path, sep=sep)
    return tuple(int(v) for v in array.shape), array, has_header


def _atlas_details(
    *,
    root: Path,
    checklist: list[ChecklistItem],
    use_builtin_bna: bool,
    atlas_metadata_path: str | None,
    atlas_image_path: str | None,
    require_image: bool,
) -> tuple[str | None, str | None, int | None, list[str]]:
    metadata_ref: str | None = None
    image_ref: str | None = None
    n_rois: int | None = None
    evidence: list[str] = []
    if use_builtin_bna:
        metadata_ref = "BUILTIN:bna246.csv"
        image_ref = "BUILTIN:bna_246_2mm" if require_image else None
        n_rois = 246
        evidence.append("User explicitly selected Brainnetome-246; identity is not inferred from ROI count.")
        _check_bna_cache(True, checklist)
    elif atlas_metadata_path:
        path = Path(atlas_metadata_path).expanduser().resolve()
        try:
            atlas = AtlasInfo.from_csv(path)
        except Exception as exc:
            checklist.append(ChecklistItem("Atlas metadata", "error", f"Cannot read {path}: {exc}"))
        else:
            metadata_ref = _relative(path, root)
            n_rois = len(atlas)
            ids = None if atlas.label_ids is None else atlas.label_ids.tolist()
            evidence.append(f"Atlas CSV: {path.name}; {len(atlas)} rows; ROI IDs: {ids[:5] if ids else 'not supplied'}.")
            checklist.append(ChecklistItem("Atlas metadata", "ok", evidence[-1]))
    if require_image and not use_builtin_bna:
        if not atlas_image_path:
            checklist.append(ChecklistItem(
                "Atlas label image",
                "error",
                "A label NIfTI is required for fMRI extraction; no atlas was selected automatically.",
                "Choose an atlas image and, when available, its label table, or explicitly select built-in Brainnetome-246.",
            ))
        else:
            path = Path(atlas_image_path).expanduser().resolve()
            if not path.is_file():
                checklist.append(ChecklistItem("Atlas label image", "error", f"Atlas NIfTI not found: {path}"))
            else:
                try:
                    shape = _nifti_shape(path)
                except Exception as exc:
                    checklist.append(ChecklistItem("Atlas label image", "error", f"Cannot read {path.name}: {exc}"))
                else:
                    if len(shape) != 3:
                        checklist.append(ChecklistItem("Atlas label image", "error", f"Expected a 3D label image, got {shape}."))
                    image_ref = _relative(path, root)
                    evidence.append(f"Label image: {path.name}; shape {shape}. Region count alone does not establish identity.")
                    checklist.append(ChecklistItem("Atlas label image", "ok", evidence[-1]))
    return metadata_ref, image_ref, n_rois, evidence


def _pheno_review(
    pheno_path: Path | None,
    data_ids: list[str],
    files: list[str],
    checklist: list[ChecklistItem],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    if pheno_path is None:
        return [], [], []
    frame = _read_pheno_table(pheno_path)
    id_col = _match_subject_id_column(frame)
    if id_col is None:
        return [], [], []
    pheno_ids = [str(v) for v in frame[id_col].tolist()]
    exact = set(pheno_ids)
    stripped: dict[str, list[str]] = {}
    for value in pheno_ids:
        stripped.setdefault(_strip_sub_prefix(value), []).append(value)
    records: list[dict[str, Any]] = []
    for index, (data_id, filename) in enumerate(zip(data_ids, files, strict=True)):
        if data_id in exact:
            suggested = data_id
            status = "exact"
        else:
            candidates = stripped.get(_strip_sub_prefix(data_id), [])
            suggested = candidates[0] if len(candidates) == 1 else ""
            status = "correction" if suggested else ("ambiguous" if candidates else "missing")
        records.append({
            "include": True,
            "observation": index,
            "file": filename,
            "data_id": data_id,
            "pheno_id": suggested,
            "match": status,
        })
    used = {row["pheno_id"] for row in records if row["pheno_id"]}
    extra = sorted(set(pheno_ids) - used)
    conditions: list[str] = []
    for column in ("condition", "group"):
        if column in frame:
            conditions.extend(str(v) for v in frame[column].dropna().unique().tolist())
    if any(row["match"] != "exact" for row in records) or extra:
        checklist.append(ChecklistItem(
            "Phenotype review",
            "warning",
            "Exact, corrected, missing, and extra IDs are listed below. Corrections apply only after review; strict loading never strips prefixes implicitly.",
        ))
    else:
        checklist.append(ChecklistItem("Phenotype review", "ok", f"All {len(records)} observation IDs match exactly."))
    return records, sorted(set(conditions)), extra


def _base_manifest(
    name: str,
    loader: str,
    paths: dict[str, Any],
    params: dict[str, Any],
    checks: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": name,
        "loader": loader,
        "paths": paths,
        "params": {"strict_import": True, **params},
        "checks": checks,
    }


def inspect_study_draft(
    data_path: str | Path,
    *,
    pheno_path: str | None = None,
    atlas_image_path: str | None = None,
    atlas_metadata_path: str | None = None,
    use_builtin_bna: bool = False,
    dataset_name: str | None = None,
    transient: bool = False,
) -> FolderInspectionResult:
    """Inspect every selected observation and build a source-root-relative manifest draft."""
    from conninfpy.app.utils.helpers import require_local_paths

    require_local_paths()
    checklist: list[ChecklistItem] = []
    raw = str(data_path or "").strip()
    if not raw:
        return FolderInspectionResult(folder_exists=False, checklist=[ChecklistItem("Study", "error", "No study path provided.")])
    source = Path(raw).expanduser().resolve()
    if not source.exists():
        return FolderInspectionResult(folder_exists=False, checklist=[ChecklistItem("Study", "error", f"Path not found: {source}")])
    root = source.parent if source.is_file() else source
    resolved_pheno, _, pheno_error = _auto_detect_pheno(root, pheno_path)
    if not _pheno_checklist_items(resolved_pheno, bool(pheno_path), pheno_error, checklist):
        return _result(root, checklist, transient=transient)

    if source.is_file():
        return _inspect_stack(
            source,
            root,
            resolved_pheno,
            checklist,
            use_builtin_bna=use_builtin_bna,
            atlas_metadata_path=atlas_metadata_path,
            dataset_name=dataset_name,
            transient=transient,
        )

    bold_files = sorted(source.rglob("*desc-preproc_bold.nii.gz"))
    if bold_files:
        return _inspect_fmriprep(
            source,
            root,
            bold_files,
            resolved_pheno,
            checklist,
            use_builtin_bna=use_builtin_bna,
            atlas_image_path=atlas_image_path,
            atlas_metadata_path=atlas_metadata_path,
            dataset_name=dataset_name,
            transient=transient,
        )

    atlas_image = Path(atlas_image_path).expanduser().resolve() if atlas_image_path else None
    nifti_files = sorted({*source.rglob("*.nii"), *source.rglob("*.nii.gz")})
    nifti_files = [path for path in nifti_files if atlas_image is None or path.resolve() != atlas_image]
    if nifti_files:
        return _inspect_nifti(
            source,
            root,
            nifti_files,
            resolved_pheno,
            checklist,
            use_builtin_bna=use_builtin_bna,
            atlas_image_path=atlas_image_path,
            atlas_metadata_path=atlas_metadata_path,
            dataset_name=dataset_name,
            transient=transient,
        )

    pheno_abs = resolved_pheno.resolve() if resolved_pheno else None
    atlas_abs = Path(atlas_metadata_path).expanduser().resolve() if atlas_metadata_path else None
    candidates: list[Path] = []
    for extension in (".npy", ".tsv", ".csv"):
        candidates = sorted(source.rglob(f"*{extension}"))
        candidates = [
            path for path in candidates
            if (pheno_abs is None or path.resolve() != pheno_abs)
            and (atlas_abs is None or path.resolve() != atlas_abs)
            and path.name.lower() not in {"participants.tsv", "participants.csv", "pheno.tsv", "pheno.csv"}
            and "confounds" not in path.name.lower()
        ]
        if candidates:
            break
    if not candidates:
        checklist.append(ChecklistItem(
            "Data files",
            "error",
            "No supported matrices, regional time series, or preprocessed fMRI files found.",
            "Use a folder of 2D .npy/.csv/.tsv files, a 3D NumPy stack, NIfTI images, or fMRIPrep derivatives.",
        ))
        return _result(root, checklist, transient=transient)
    return _inspect_directory_arrays(
        source,
        root,
        candidates,
        resolved_pheno,
        checklist,
        use_builtin_bna=use_builtin_bna,
        atlas_metadata_path=atlas_metadata_path,
        dataset_name=dataset_name,
        transient=transient,
    )


def _inspect_stack(
    source: Path,
    root: Path,
    pheno_path: Path | None,
    checklist: list[ChecklistItem],
    **kwargs: Any,
) -> FolderInspectionResult:
    try:
        shape, array, _ = _array_shape(source)
    except Exception as exc:
        checklist.append(ChecklistItem("Data file", "error", f"Cannot read {source.name}: {exc}"))
        return _result(root, checklist, transient=kwargs["transient"])
    if len(shape) != 3:
        checklist.append(ChecklistItem("Data file", "error", f"Expected a 3D stack, got {shape}."))
        return _result(root, checklist, transient=kwargs["transient"])
    data_kind = "timeseries" if shape[1] != shape[2] else _infer_matrix_kind(np.asarray(array[0]) if array is not None else np.asarray(np.load(source, mmap_mode="r")[0]))
    metadata_ref, _, atlas_rois, evidence = _atlas_details(
        root=root,
        checklist=checklist,
        use_builtin_bna=kwargs["use_builtin_bna"],
        atlas_metadata_path=kwargs["atlas_metadata_path"],
        atlas_image_path=None,
        require_image=False,
    )
    if atlas_rois is not None and atlas_rois != shape[2]:
        checklist.append(ChecklistItem("Atlas dimensions", "error", f"Atlas has {atlas_rois} ROIs but the stack has {shape[2]}."))
    paths: dict[str, Any] = {"data_path": _relative(source, root)}
    if pheno_path:
        paths["pheno_path"] = _relative(pheno_path, root)
    if metadata_ref:
        paths["atlas_metadata"] = metadata_ref
    params: dict[str, Any] = {"data_kind": data_kind, "strict_ids": True}
    records: list[dict[str, Any]] = []
    extra: list[str] = []
    conditions: list[str] = []
    if pheno_path:
        frame = _read_pheno_table(pheno_path)
        id_col = _match_subject_id_column(frame)
        if id_col:
            if len(frame) != shape[0]:
                checklist.append(ChecklistItem("Stack order", "error", f"{len(frame)} phenotype rows for {shape[0]} array slices."))
            ids = [str(v) for v in frame[id_col].tolist()]
            for index, value in enumerate(ids):
                records.append({"include": True, "observation": index, "file": f"slice {index}", "data_id": value, "pheno_id": value, "match": "row order"})
            for column in ("condition", "group"):
                if column in frame:
                    conditions.extend(str(v) for v in frame[column].dropna().unique().tolist())
    checklist.append(ChecklistItem("Stack order", "warning", "Phenotype rows pair with array slices by row order; confirm the displayed order before loading."))
    manifest = _base_manifest(
        kwargs["dataset_name"] or source.stem,
        "NumpyLoader",
        paths,
        params,
        {"expected_rois": shape[2], "expected_data_kind": data_kind},
    )
    file_record = {"file": _relative(source, root), "shape": list(shape), "data_id": "", "role": "stack"}
    return _result(
        root,
        checklist,
        detected_loader="NumpyLoader",
        data_kind=data_kind,
        n_subjects=shape[0],
        n_rois=shape[2],
        pheno_path=str(pheno_path) if pheno_path else None,
        atlas_metadata=metadata_ref,
        ready_for_manifest=not any(item.status == "error" for item in checklist),
        manifest_dict=manifest,
        file_records=[file_record],
        pheno_records=records,
        conditions=sorted(set(conditions)),
        unmatched_pheno_ids=extra,
        required_confirmations=["atlas", "stack_order"],
        atlas_evidence=evidence,
        transient=kwargs["transient"],
    )


def _inspect_directory_arrays(
    source: Path,
    root: Path,
    files: list[Path],
    pheno_path: Path | None,
    checklist: list[ChecklistItem],
    **kwargs: Any,
) -> FolderInspectionResult:
    records: list[dict[str, Any]] = []
    shapes: list[tuple[int, ...]] = []
    has_header: bool | None = None
    sample_matrix: np.ndarray | None = None
    for path in files:
        try:
            shape, array, header = _array_shape(path)
        except Exception as exc:
            checklist.append(ChecklistItem("Data file", "error", f"{path.name}: {exc}"))
            continue
        shapes.append(shape)
        if len(shape) != 2:
            checklist.append(ChecklistItem("Data dimensions", "error", f"{path.name}: expected 2D, got {shape}."))
        if array is not None and sample_matrix is None:
            sample_matrix = array
            has_header = header
        records.append({"file": _relative(path, root), "shape": list(shape), "data_id": _extract_data_subject_ids([path])[0], "role": "observation"})
    if len(shapes) != len(files) or any(len(shape) != 2 for shape in shapes):
        return _result(root, checklist, file_records=records, transient=kwargs["transient"])
    roi_counts = {shape[1] for shape in shapes}
    if len(roi_counts) != 1:
        checklist.append(ChecklistItem("ROI dimensions", "error", f"Inconsistent ROI counts: {sorted(roi_counts)}."))
    is_matrix = all(shape[0] == shape[1] for shape in shapes)
    if is_matrix and sample_matrix is not None:
        is_matrix = bool(np.allclose(sample_matrix, sample_matrix.T, atol=1e-4, equal_nan=True))
    loader = "ConnectivityMatrixLoader" if is_matrix else "TimeseriesDirectoryLoader"
    data_kind = _infer_matrix_kind(sample_matrix) if is_matrix and sample_matrix is not None else "timeseries"
    if is_matrix:
        for path in files:
            _, array, _ = _array_shape(path)
            if array is None:
                array = np.asarray(np.load(path, allow_pickle=False))
            if not np.allclose(array, array.T, atol=1e-4, equal_nan=True):
                checklist.append(ChecklistItem("Matrix symmetry", "error", f"{path.name} is not symmetric."))
    metadata_ref, _, atlas_rois, evidence = _atlas_details(
        root=root,
        checklist=checklist,
        use_builtin_bna=kwargs["use_builtin_bna"],
        atlas_metadata_path=kwargs["atlas_metadata_path"],
        atlas_image_path=None,
        require_image=False,
    )
    n_rois = next(iter(roi_counts))
    if atlas_rois is not None and atlas_rois != n_rois:
        checklist.append(ChecklistItem("Atlas dimensions", "error", f"Atlas has {atlas_rois} ROIs but data have {n_rois}."))
    ids = [str(record["data_id"]) for record in records]
    pheno_records, conditions, extra = _pheno_review(pheno_path, ids, [str(r["file"]) for r in records], checklist)
    paths: dict[str, Any] = {"dir_path": ".", "file_paths": [str(r["file"]) for r in records]}
    if pheno_path:
        paths["pheno_path"] = _relative(pheno_path, root)
    params: dict[str, Any] = {
        "pattern": f"*{files[0].suffix}",
        "subject_regex": SUBJECT_REGEX,
        "strict_ids": True,
        "strict_exact_ids": True,
    }
    if not is_matrix:
        params.pop("strict_exact_ids")
    if data_kind:
        params["data_kind"] = data_kind
    if has_header is not None:
        params["header"] = bool(has_header)
        params["sep"] = "\t" if files[0].suffix.lower() == ".tsv" else ","
    if metadata_ref:
        paths["atlas" if is_matrix or loader == "TimeseriesDirectoryLoader" else "atlas_metadata"] = metadata_ref
    manifest = _base_manifest(
        kwargs["dataset_name"] or source.name,
        loader,
        paths,
        params,
        {"expected_rois": n_rois, "expected_data_kind": data_kind},
    )
    checklist.append(ChecklistItem("Data files", "ok", f"Inspected all {len(files)} files as {loader}; shapes are shown below."))
    return _result(
        root,
        checklist,
        detected_loader=loader,
        data_kind=data_kind,
        n_subjects=len(files),
        n_rois=n_rois,
        pheno_path=str(pheno_path) if pheno_path else None,
        atlas_metadata=metadata_ref,
        ready_for_manifest=not any(item.status == "error" for item in checklist),
        manifest_dict=manifest,
        file_records=records,
        pheno_records=pheno_records,
        conditions=conditions,
        unmatched_pheno_ids=extra,
        required_confirmations=["atlas"],
        atlas_evidence=evidence,
        transient=kwargs["transient"],
    )


def _inspect_nifti(
    source: Path,
    root: Path,
    files: list[Path],
    pheno_path: Path | None,
    checklist: list[ChecklistItem],
    **kwargs: Any,
) -> FolderInspectionResult:
    records: list[dict[str, Any]] = []
    for path in files:
        try:
            shape = _nifti_shape(path)
        except Exception as exc:
            checklist.append(ChecklistItem("NIfTI", "error", f"{path.name}: {exc}"))
            continue
        if len(shape) != 4:
            checklist.append(ChecklistItem("NIfTI dimensions", "error", f"{path.name}: expected 4D preprocessed fMRI, got {shape}."))
        records.append({"file": _relative(path, root), "shape": list(shape), "data_id": _extract_data_subject_ids([path])[0], "role": "preprocessed fMRI"})
    metadata_ref, image_ref, atlas_rois, evidence = _atlas_details(
        root=root,
        checklist=checklist,
        use_builtin_bna=kwargs["use_builtin_bna"],
        atlas_metadata_path=kwargs["atlas_metadata_path"],
        atlas_image_path=kwargs["atlas_image_path"],
        require_image=True,
    )
    ids = [str(record["data_id"]) for record in records]
    pheno_records, conditions, extra = _pheno_review(pheno_path, ids, [str(r["file"]) for r in records], checklist)
    paths: dict[str, Any] = {"dir_path": ".", "file_paths": [str(r["file"]) for r in records]}
    if pheno_path:
        paths["pheno_path"] = _relative(pheno_path, root)
    if image_ref:
        paths["atlas_image_path"] = image_ref
    if metadata_ref:
        paths["atlas_metadata"] = metadata_ref
    params = {"strict_ids": True, "subject_regex": SUBJECT_REGEX, "file_pattern": "*.nii*"}
    checks: dict[str, Any] = {"expected_data_kind": "timeseries"}
    if atlas_rois is not None:
        checks["expected_rois"] = atlas_rois
    manifest = _base_manifest(kwargs["dataset_name"] or source.name, "NiftiDirectoryLoader", paths, params, checks)
    return _result(
        root,
        checklist,
        detected_loader="NiftiDirectoryLoader",
        data_kind="timeseries",
        n_subjects=len(files),
        n_rois=atlas_rois,
        pheno_path=str(pheno_path) if pheno_path else None,
        atlas_image_path=image_ref,
        atlas_metadata=metadata_ref,
        ready_for_manifest=not any(item.status == "error" for item in checklist),
        manifest_dict=manifest,
        file_records=records,
        pheno_records=pheno_records,
        conditions=conditions,
        unmatched_pheno_ids=extra,
        required_confirmations=["atlas"],
        atlas_evidence=evidence,
        transient=kwargs["transient"],
    )


def _inspect_fmriprep(
    source: Path,
    root: Path,
    files: list[Path],
    pheno_path: Path | None,
    checklist: list[ChecklistItem],
    **kwargs: Any,
) -> FolderInspectionResult:
    confounds = sorted(source.rglob("*confounds*.tsv"))
    records: list[dict[str, Any]] = []
    conditions: list[str] = []
    missing = False
    ambiguous = False
    for path in files:
        shape = _nifti_shape(path)
        prefix = path.name.split("_desc-")[0]
        candidates = [cf for cf in confounds if cf.parent == path.parent and cf.name.startswith(prefix)]
        if not candidates:
            subject_match = re.search(SUBJECT_REGEX, path.name)
            if subject_match:
                candidates = [cf for cf in confounds if cf.parent == path.parent and f"sub-{subject_match.group(1)}" in cf.name]
        pair = _relative(candidates[0], root) if len(candidates) == 1 else ""
        missing |= not candidates
        ambiguous |= len(candidates) > 1
        task = re.search(r"task-([^_]+)", path.name)
        run = re.search(r"run-([^_]+)", path.name)
        if task:
            conditions.append(task.group(1))
        records.append({
            "file": _relative(path, root),
            "shape": list(shape),
            "data_id": _extract_data_subject_ids([path])[0],
            "role": "fMRIPrep BOLD",
            "pair": pair,
            "pair_candidates": [_relative(cf, root) for cf in candidates],
            "condition": "/".join(v for v in [task.group(1) if task else "", run.group(1) if run else ""] if v),
        })
    if missing:
        checklist.append(ChecklistItem("BOLD–confound pairing", "warning", "Some BOLD files have no confound table; exclude them or explicitly accept unregressed extraction."))
    if ambiguous:
        checklist.append(ChecklistItem("BOLD–confound pairing", "warning", "Some BOLD files have multiple candidate confound tables; select exactly one in the pairing review."))
    metadata_ref, image_ref, atlas_rois, evidence = _atlas_details(
        root=root,
        checklist=checklist,
        use_builtin_bna=kwargs["use_builtin_bna"],
        atlas_metadata_path=kwargs["atlas_metadata_path"],
        atlas_image_path=kwargs["atlas_image_path"],
        require_image=True,
    )
    ids = [str(record["data_id"]) for record in records]
    pheno_records, pheno_conditions, extra = _pheno_review(pheno_path, ids, [str(r["file"]) for r in records], checklist)
    paths: dict[str, Any] = {
        "derivatives_dir": ".",
        "file_pairs": [{"bold": str(r["file"]), "confounds": r["pair"] or None} for r in records],
    }
    if pheno_path:
        paths["pheno_path"] = _relative(pheno_path, root)
    if image_ref:
        paths["atlas_image_path"] = image_ref
    if metadata_ref:
        paths["atlas_metadata"] = metadata_ref
    params = {
        "strict_ids": True,
        "subject_regex": SUBJECT_REGEX,
        "denoising": {"strategy": 4, "n_compcor": 10, "use_GSR": False},
    }
    checks: dict[str, Any] = {"expected_data_kind": "timeseries"}
    if atlas_rois is not None:
        checks["expected_rois"] = atlas_rois
    manifest = _base_manifest(kwargs["dataset_name"] or source.name, "FmriprepDerivativesLoader", paths, params, checks)
    confirmations = ["atlas", "pairing"]
    if missing:
        confirmations.append("missing_confounds")
    return _result(
        root,
        checklist,
        detected_loader="FmriprepDerivativesLoader",
        data_kind="timeseries",
        n_subjects=len(files),
        n_rois=atlas_rois,
        bold_files=[str(path) for path in files],
        confound_files=[str(path) for path in confounds],
        pheno_path=str(pheno_path) if pheno_path else None,
        atlas_image_path=image_ref,
        atlas_metadata=metadata_ref,
        ready_for_manifest=not any(item.status == "error" for item in checklist),
        manifest_dict=manifest,
        file_records=records,
        pheno_records=pheno_records,
        conditions=sorted(set(conditions + pheno_conditions)),
        unmatched_pheno_ids=extra,
        required_confirmations=confirmations,
        atlas_evidence=evidence,
        transient=kwargs["transient"],
    )


def apply_review_to_manifest(
    inspection: FolderInspectionResult,
    manifest: dict[str, Any],
    review_rows: list[dict[str, Any]],
    *,
    pair_rows: dict[str, str] | None = None,
    exclude_unmatched: bool = False,
) -> dict[str, Any]:
    """Apply explicit UI decisions to a deep-copied manifest draft."""
    import copy

    updated = copy.deepcopy(manifest)
    params = updated.setdefault("params", {})
    paths = updated.setdefault("paths", {})
    loader = updated.get("loader")
    if loader == "NumpyLoader":
        excluded = [int(row["observation"]) for row in review_rows if not row.get("include", True)]
        corrections = {
            str(row["data_id"]): str(row["pheno_id"]).strip()
            for row in review_rows
            if row.get("include", True) and str(row.get("pheno_id", "")).strip() != str(row["data_id"])
        }
        if any(row.get("include", True) and not str(row.get("pheno_id", "")).strip() for row in review_rows):
            raise ValueError("Every retained stack observation needs a non-empty reviewed ID.")
        params["exclude_observations"] = excluded
        params["id_corrections"] = corrections
        return updated

    by_file = {str(row["file"]): row for row in review_rows}
    included = [str(record["file"]) for record in inspection.file_records if by_file.get(str(record["file"]), {}).get("include", True)]
    excluded_files = [str(record["file"]) for record in inspection.file_records if str(record["file"]) not in included]
    if not included:
        raise ValueError("At least one observation must remain after explicit exclusions.")
    file_corrections: dict[str, str] = {}
    reviewed_ids: list[str] = []
    for record in inspection.file_records:
        filename = str(record["file"])
        if filename not in included:
            continue
        row = by_file.get(filename, {})
        reviewed = str(row.get("pheno_id", "")).strip()
        if inspection.pheno_path and not reviewed:
            raise ValueError(f"Retained observation {filename} has no reviewed phenotype ID.")
        original = str(record["data_id"])
        corrected = reviewed or original
        reviewed_ids.append(corrected)
        if corrected != original:
            file_corrections[original] = corrected
    duplicates = sorted({value for value in reviewed_ids if reviewed_ids.count(value) > 1})
    if duplicates:
        raise ValueError(f"Reviewed IDs must be unique: {duplicates}.")
    params["id_corrections"] = file_corrections
    params["exclude_files"] = excluded_files
    params["drop_unmatched"] = bool(exclude_unmatched)
    if loader == "FmriprepDerivativesLoader":
        pairs = []
        for record in inspection.file_records:
            filename = str(record["file"])
            selected = (pair_rows or {}).get(filename, str(record.get("pair", "")))
            candidates = list(record.get("pair_candidates") or [])
            if selected and selected not in candidates:
                raise ValueError(f"Selected confound for {filename} is not one of the reviewed candidates.")
            pairs.append({"bold": filename, "confounds": selected or None})
        paths["file_pairs"] = pairs
    elif "file_paths" in paths:
        paths["file_paths"] = [str(record["file"]) for record in inspection.file_records]
    return updated


def _strict_preflight(loader: ManifestLoader) -> None:
    target = loader.target_loader
    params = loader.manifest.params
    if not params.get("strict_import"):
        return
    corrections = params.get("id_corrections") or {}
    drop_unmatched = bool(params.get("drop_unmatched"))
    pheno_path = loader.resolved_paths.get("pheno_path")
    if isinstance(target, __import__("conninfpy.loaders.builtins", fromlist=["NumpyLoader"]).NumpyLoader):
        shape = target.preview().n_observations
        if target.pheno_path and shape is not None:
            frame = _read_pheno_table(target.pheno_path)
            if len(frame) != shape:
                raise ValueError("Strict stack import requires one phenotype row per array slice.")
        return
    if isinstance(target, __import__("conninfpy.loaders.builtins", fromlist=["ConnectivityMatrixLoader"]).ConnectivityMatrixLoader):
        files = target._get_dir_files()
        ids = [target._extract_subject_id(path) for path in files]
    elif isinstance(target, __import__("conninfpy.loaders.builtins", fromlist=["FmriprepDerivativesLoader"]).FmriprepDerivativesLoader):
        pairs = target._get_files(target.derivatives_dir)
        files = [pair[0] for pair in pairs]
        ids = []
        for path in files:
            match = re.search(target.subject_regex, Path(path).name)
            ids.append(match.group(1) if match else Path(path).name.split(".")[0])
    elif isinstance(target, __import__("conninfpy.loaders.builtins", fromlist=["NiftiDirectoryLoader"]).NiftiDirectoryLoader):
        files = target._get_files()
        ids = []
        for path in files:
            match = re.search(target.subject_regex or "", Path(path).name)
            ids.append(match.group(1) if match else Path(path).name.split(".")[0])
    else:
        groups = target._get_all_files()
        files = next(iter(groups.values()))
        ids = []
        for path in files:
            match = re.search(target.subject_regex, Path(path).name)
            ids.append(match.group(1) if match else Path(path).name.split(".")[0])
    _strict_observation_policy(ids, pheno_path, id_corrections=corrections, drop_unmatched=drop_unmatched)


def validate_manifest_draft(data: dict[str, Any], *, source_root: str | Path) -> tuple[ManifestLoader, DatasetPreview]:
    """Construct and cheaply preflight a draft without saving YAML or extracting fMRI."""
    if data.get("schema_version") != 1:
        raise ValueError("Only dataset manifest schema_version 1 is supported.")
    loader = ManifestLoader.from_dict(data, source_root=source_root)
    if not loader.source_root.is_dir():
        raise ValueError(f"Manifest source root is not a directory: {loader.source_root}")
    params = loader.manifest.params
    if params.get("strict_import"):
        if not (params.get("atlas_order_confirmed") or params.get("allow_unlabeled_rois")):
            raise ValueError("Resolve atlas metadata and ROI order, or explicitly continue with unlabeled ROI indices.")
        if params.get("atlas_order_confirmed") and params.get("allow_unlabeled_rois"):
            raise ValueError("Choose either confirmed atlas order or unlabeled ROIs, not both.")
        if loader.manifest.loader == "NumpyLoader" and loader.resolved_paths.get("pheno_path") and not params.get("stack_order_confirmed"):
            raise ValueError("Confirm phenotype-row to array-slice order before loading a stack.")
        if loader.manifest.loader == "ConnectivityMatrixLoader" and not params.get("strict_exact_ids"):
            raise ValueError("Strict matrix drafts must disable implicit sub- prefix matching.")
        if loader.manifest.loader == "FmriprepDerivativesLoader":
            configured_pairs = loader.resolved_paths.get("file_pairs")
            if not configured_pairs:
                raise ValueError("Strict fMRIPrep drafts require explicit BOLD–confound pairs.")
            target = loader.target_loader
            retained_pairs = target._get_files(target.derivatives_dir)
            if any(not confounds for _, confounds in retained_pairs) and not params.get("missing_confounds_accepted"):
                raise ValueError("Accept unregressed extraction explicitly for every unpaired BOLD, or assign confounds.")
    _strict_preflight(loader)
    preview = loader.preview()
    if preview.warnings and any("not found" in warning.lower() for warning in preview.warnings):
        raise ValueError("; ".join(preview.warnings))
    atlas_path = loader.resolved_paths.get("atlas") or loader.resolved_paths.get("atlas_metadata")
    if atlas_path and str(atlas_path).endswith(".csv"):
        atlas = AtlasInfo.from_csv(atlas_path)
        if preview.n_rois is not None and len(atlas) != preview.n_rois:
            raise ValueError(f"Atlas has {len(atlas)} rows but the data preview has {preview.n_rois} ROIs.")
        order = params.get("atlas_order_ids")
        if order is not None:
            available = [] if atlas.label_ids is None else [int(v) for v in atlas.label_ids.tolist()]
            if len(order) != len(available) or set(order) != set(available):
                raise ValueError("atlas_order_ids must contain every atlas ROI ID exactly once.")
    return loader, preview
