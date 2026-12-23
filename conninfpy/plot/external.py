"""Connectograms from externally computed p-values or binary adjacency, without inference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, cast

import numpy as np
import pandas as pd

# Publication layout of the Brainnetome circle (``_plot_bna_external``).
# ``label_fontsize`` is the size in points of the selected ROI labels on the 28-inch
# reference figure (clamped to a readable band); the outer rings keep only a modest
# hierarchy above it so the inner labels stay the readable element. All values are
# multiplied by the figure scale.
_SUB_DEFAULT = 15.0
_SUB_MIN = 10.0
_SUB_MAX = 22.0
_GYRUS_GAIN = 1.3
_GYRUS_MIN = 14.0
_GYRUS_MAX = 30.0
_LOBE_GAIN = 1.65
_LOBE_MIN = 22.0
_LOBE_MAX = 38.0
_SUB_STAGGER_STEP = 0.03
_SUB_STAGGER_MAX_STEPS = 6
# Bump when the static layout changes so cached publication images are not reused.
PUBLICATION_LAYOUT_VERSION = 3


@dataclass
class ExternalConnectogram:
    nodes: pd.DataFrame
    edges: pd.DataFrame
    alpha: float | None
    p_type: str
    inference_unit: str
    mode: str = "custom"
    regions: object = None
    projection_method: str = ""
    matrix_type: str = "pvalue"
    correction: str = "unknown"
    provenance: dict[str, Any] | None = None


@dataclass(frozen=True)
class MatrixDetection:
    """What a headerless matrix looks like, before anything is interpreted.

    ``kind`` is one of ``binary`` (confident 0/1 adjacency), ``pvalue``
    (fractional values inside [0, 1]), ``ambiguous`` (0/1 values that could be
    either adjacency or p-values, or binary values with missing cells),
    ``weighted`` (values that are neither 0/1 nor inside [0, 1]: correlations,
    weights, t statistics) or ``invalid`` (not square, non-finite, one-sided
    missing cells, asymmetric).
    """

    kind: str
    suggested: str | None
    requires_confirmation: bool
    reason: str
    n: int
    n_missing: int
    symmetric: bool
    diagonal: str


def detect_matrix_kind(matrix: Any) -> MatrixDetection:
    """Classify a headerless matrix without interpreting it.

    The result is a suggestion for the interface only: p-values are never
    assumed from fractional values, and a correlation or weight matrix is
    reported as unsupported instead of being read as probabilities.
    """
    try:
        arr = np.asarray(matrix, dtype=float)
    except (ValueError, TypeError):
        return MatrixDetection("invalid", None, True, "the matrix contains non-numeric values", 0, 0, False, "other")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        return MatrixDetection(
            "invalid", None, True,
            f"the matrix must be a nonempty square N×N array; got {arr.shape}",
            0, 0, False, "other",
        )
    n = len(arr)
    diag = np.diagonal(arr)
    finite_diag = diag[np.isfinite(diag)]
    if len(finite_diag) and np.all(finite_diag == 0):
        diagonal = "zero"
    elif len(finite_diag) and np.all(finite_diag == 1):
        diagonal = "one"
    elif len(finite_diag) == 0:
        diagonal = "missing"
    else:
        diagonal = "other"
    n_missing = 0
    symmetric = True
    binary = True
    in_unit = True
    for i in range(n):
        for j in range(i + 1, n):
            a, b = arr[i, j], arr[j, i]
            if np.isnan(a) and np.isnan(b):
                n_missing += 1
                continue
            if not (np.isfinite(a) and np.isfinite(b)):
                return MatrixDetection(
                    "invalid", None, True,
                    f"pair ({i + 1}, {j + 1}) has a non-finite value or a missing cell on one side only",
                    n, n_missing, False, diagonal,
                )
            if not np.isclose(a, b, rtol=0.0, atol=1e-12):
                symmetric = False
            if a not in (0.0, 1.0) or b not in (0.0, 1.0):
                binary = False
            if not (0 <= a <= 1 and 0 <= b <= 1):
                in_unit = False
    if not symmetric:
        return MatrixDetection(
            "invalid", None, True,
            "the matrix is not symmetric: mirrored cells differ", n, n_missing, False, diagonal,
        )
    if binary:
        if n_missing:
            return MatrixDetection(
                "ambiguous", "pvalue", True,
                f"values are 0/1 with {n_missing} missing pair(s); binary adjacency does not accept missing "
                "cells, p-values do",
                n, n_missing, True, diagonal,
            )
        if diagonal == "zero":
            return MatrixDetection(
                "binary", "adjacency", False,
                "all off-diagonal values are 0 or 1 and the diagonal is 0: binary adjacency",
                n, 0, True, diagonal,
            )
        return MatrixDetection(
            "ambiguous", "adjacency", True,
            f"all off-diagonal values are 0 or 1, but the diagonal is {diagonal}: this is either binary "
            "adjacency with self-loops or a p-value matrix with p = 0 or 1 everywhere",
            n, 0, True, diagonal,
        )
    if in_unit:
        return MatrixDetection(
            "pvalue", "pvalue", True,
            "values lie in [0, 1] and are not all 0/1: consistent with p-values, but also with bounded weights "
            "such as connection strengths",
            n, n_missing, True, diagonal,
        )
    return MatrixDetection(
        "weighted", None, True,
        "values outside [0, 1] or negative: this is a weighted matrix (correlation, effect or strength), "
        "which this view cannot draw",
        n, n_missing, True, diagonal,
    )


def _strip_nii_suffix(path_or_name: Any, fallback: str) -> str:
    if path_or_name is None:
        return fallback
    name = Path(str(path_or_name)).name
    low = name.lower()
    if low.endswith(".nii.gz"):
        return name[:-7]
    if low.endswith(".nii"):
        return name[:-4]
    return Path(name).stem or fallback


def _normalize_external_inference_unit(inference_unit: Any) -> str:
    """Return an explicit nonblank inference unit, defaulting omitted/blank to ``'edges'``."""
    if inference_unit is None:
        return "edges"
    text = str(inference_unit).strip()
    return text or "edges"


def _validate_matrix(
    matrix: Any,
    *,
    matrix_type: str,
    alpha: float | None,
    p_type: str,
    inference_unit: str | None,
) -> tuple[np.ndarray, float | None, str]:
    if matrix_type not in ("pvalue", "adjacency"):
        raise ValueError("matrix_type must be 'pvalue' or 'adjacency'")
    _ = _normalize_external_inference_unit(inference_unit)
    label = "p matrix" if matrix_type == "pvalue" else "adjacency matrix"
    try:
        arr = np.asarray(matrix, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must contain numeric values") from exc
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"{label} must be a nonempty square N×N matrix; got {arr.shape}")
    n = len(arr)
    if matrix_type == "pvalue":
        if alpha is None or not np.isfinite(alpha) or not 0 < float(alpha) <= 1:
            raise ValueError("alpha must be finite and in (0, 1]")
        if p_type not in ("raw", "adjusted", "unknown"):
            raise ValueError("p_type must be raw, adjusted or unknown")
        eff_alpha = float(alpha)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = arr[i, j], arr[j, i]
                if np.isnan(a) and np.isnan(b):
                    continue
                if not np.isfinite(a) or not np.isfinite(b) or not (0 <= a <= 1 and 0 <= b <= 1):
                    raise ValueError(
                        f"invalid p value at pair ({i + 1}, {j + 1}): values must be finite and in [0, 1], or both NaN"
                    )
                if (a < eff_alpha) != (b < eff_alpha) or not np.isclose(a, b, rtol=0.0, atol=1e-12):
                    raise ValueError(f"p matrix is asymmetric at pair ({i + 1}, {j + 1}): {a} versus {b}")
        return arr, eff_alpha, p_type

    if p_type not in ("unknown", "not_applicable"):
        raise ValueError("p_type cannot be set to raw or adjusted for binary adjacency matrices")
    for i in range(n):
        for j in range(i + 1, n):
            a, b = arr[i, j], arr[j, i]
            if not np.isfinite(a) or not np.isfinite(b) or a not in (0.0, 1.0) or b not in (0.0, 1.0):
                raise ValueError(
                    f"invalid adjacency value at pair ({i + 1}, {j + 1}): values must be binary 0 or 1"
                )
            if a != b:
                raise ValueError(f"adjacency matrix is asymmetric at pair ({i + 1}, {j + 1}): {a} versus {b}")
    return arr, None, "not_applicable"


def _extract_table_labels(table: pd.DataFrame, *, required: bool) -> list[str] | None:
    has_name = "roi_name" in table
    has_label = "label" in table
    if not has_name and not has_label:
        if required:
            raise ValueError("table must include roi_name or label column")
        return None
    if has_name and table["roi_name"].isna().any():
        raise ValueError("ROI names must not be missing")
    if has_label and table["label"].isna().any():
        raise ValueError("ROI labels must not be missing")
    if has_name and has_label:
        names = table["roi_name"].map(str).str.strip().tolist()
        labels = table["label"].map(str).str.strip().tolist()
        for i, (nm, lb) in enumerate(zip(names, labels, strict=True)):
            if nm != lb:
                raise ValueError(f"conflicting roi_name ({nm!r}) and label ({lb!r}) at row {i + 1}")
        out = labels
    elif has_label:
        out = table["label"].map(str).str.strip().tolist()
    else:
        out = table["roi_name"].map(str).str.strip().tolist()
    if any(not x for x in out):
        raise ValueError("ROI labels/names must not be empty")
    return out


def _apply_annotations(nodes: pd.DataFrame, annotations: Any) -> pd.DataFrame:
    ann_df = pd.DataFrame(annotations).copy().reset_index(drop=True)
    if "roi_id" not in ann_df:
        raise ValueError("annotations must have a roi_id column")
    if ann_df["roi_id"].isna().any():
        raise ValueError("annotations roi_id values must not be missing")
    ann_df["roi_id"] = ann_df["roi_id"].map(str).str.strip()
    if (ann_df["roi_id"] == "").any() or ann_df["roi_id"].duplicated().any():
        raise ValueError("annotations roi_id values must be nonempty and unique")
    indexed = ann_df.set_index("roi_id")
    missing = [rid for rid in nodes["id"] if rid not in indexed.index]
    if missing:
        raise ValueError(f"annotations missing ROI IDs: {', '.join(missing[:5])}")
    matched = indexed.loc[nodes["id"].tolist()].reset_index(drop=True)
    for col in matched.columns:
        if col in ("id",):
            continue
        series = matched[col]
        if col in ("label", "roi_name", "group", "hemisphere", "network", "color"):
            if series.isna().any() or (series.map(str).str.strip() == "").any():
                raise ValueError(f"annotations column {col!r} has missing or empty values")
    override_labels = _extract_table_labels(matched, required=False)
    out = nodes.copy()
    if override_labels is not None:
        out["label"] = override_labels
    for col in matched.columns:
        if col not in ("roi_id", "roi_name", "id", "label"):
            out[col] = matched[col].map(lambda v: v.strip() if isinstance(v, str) else v).to_numpy()
    return out


def _load_nifti(obj: Any):
    import nibabel as nib

    if isinstance(obj, (str, bytes)) or hasattr(obj, "__fspath__"):
        try:
            return nib.load(str(obj))
        except Exception as exc:
            raise ValueError(f"cannot read NIfTI file {obj!r}: {exc}") from exc
    return obj


def _fov_bounds(image: Any) -> tuple[np.ndarray, np.ndarray]:
    from itertools import product
    import nibabel as nib

    corners = np.array(list(product(*[(0, dim - 1) for dim in image.shape[:3]])), dtype=float)
    world = nib.affines.apply_affine(image.affine, corners)
    return world.min(axis=0), world.max(axis=0)


def _validate_3d_nifti(img: Any, kind: str) -> None:
    if len(img.shape) != 3 or not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-12:
        raise ValueError(f"{kind} needs a finite nonsingular 3D affine")


def _extract_binary_mask_support(img: Any, idx: int) -> tuple[np.ndarray, np.ndarray]:
    _validate_3d_nifti(img, f"mask #{idx + 1}")
    raw = np.asarray(img.dataobj)
    if raw.ndim != 3 or not np.isfinite(raw).all() or not np.all((raw == 0) | (raw == 1)):
        raise ValueError(f"mask #{idx + 1} must be a binary 3D NIfTI with values in {{0, 1}}")
    ijk = np.argwhere(raw == 1)
    if len(ijk) == 0:
        raise ValueError(f"mask #{idx + 1} is empty (no nonzero voxels)")
    world = (np.c_[ijk, np.ones(len(ijk))] @ np.asarray(img.affine, float).T)[:, :3]
    return world, world.mean(axis=0)


def _validate_parcellation_labels(img: Any, parcel_ids: Sequence[int]) -> list[int]:
    _validate_3d_nifti(img, "parcellation")
    raw = np.asarray(img.dataobj)
    if raw.ndim != 3 or not np.isfinite(raw).all() or not np.allclose(raw, np.rint(raw)):
        raise ValueError("parcellation must be a finite 3D integer label image")
    data = np.rint(raw).astype(np.int64)
    present = set(np.unique(data[data > 0]).tolist())
    counts = []
    for value in parcel_ids:
        if int(value) not in present:
            raise ValueError(f"parcel label {value} is absent from parcellation.")
        counts.append(int(np.count_nonzero(data == int(value))))
    return counts


def _annotate_supports_against_bna(
    supports: list[np.ndarray],
    centres: np.ndarray,
    *,
    reference: Any,
    names: list[str],
    space: str,
    purity: float = 0.8,
    min_coverage: float = 0.5,
    min_weight: float = 0.2,
) -> tuple[pd.DataFrame, np.ndarray]:
    from conninfpy.interpret.annotate import _APPROX_SPACES, _EXACT_SPACES, _describe

    if space in _APPROX_SPACES:
        raise ValueError(
            f"space={space!r} is an approximate space, not MNI152NLin6Asym; label projection requires MNI152NLin6Asym"
        )
    if space not in _EXACT_SPACES:
        raise ValueError(f"space must be one of {sorted(_EXACT_SPACES)}; got {space!r}.")
    n = len(supports)
    n_ref = reference.n_regions
    weights = np.zeros((n, n_ref))
    has_pm = reference._membership_matrix() is not None
    membership = np.zeros((n, n_ref)) if has_pm else None
    for r, world in enumerate(supports):
        if len(world):
            lab = reference.labels_at(world)
            counts = np.bincount(lab, minlength=n_ref + 1)
            weights[r] = counts[1 : n_ref + 1] / len(world)
            if has_pm and membership is not None:
                membership[r] = reference.membership(world)
    regions = reference.regions
    rows = []
    for r in range(n):
        rows.append(
            _describe(
                r,
                names[r],
                centres[r],
                supports[r],
                weights[r],
                None if membership is None else membership[r],
                regions,
                reference,
                "parcel",
                0.0,
                space,
                purity,
                min_coverage,
                min_weight,
                None,
            )
        )
    return pd.DataFrame(rows), weights


def prepare_external_connectogram(
    p_matrix,
    *,
    matrix_type="pvalue",
    roi_ids=None,
    atlas=None,
    coordinates=None,
    space=None,
    radius_mm=None,
    alpha=0.05,
    p_type="unknown",
    inference_unit="edges",
    correction="unknown",
    reference=None,
    rois=None,
    annotations=None,
    masks=None,
    project_to=None,
    cerebellum=None,
    parcellation=None,
    rois_base_dir=None,
    provenance=None,
):
    """Validate matrix and identities and select significant or present pairs.

    Supports either ``matrix_type='pvalue'`` (strict ``p < alpha``) or
    ``matrix_type='adjacency'`` (binary symmetric ``0/1`` presence only).
    ROI identity/geometry may come from native atlas IDs, an ROI table CSV,
    MNI sphere coordinates, individual binary ``.nii/.nii.gz`` masks, or a
    3D multilabel NIfTI parcellation, with optional ``annotations`` keyed by
    ``roi_id`` and optional ``project_to='bna'``.

    ``cerebellum='anatom'`` adds the SUIT cerebellar regions to a
    ``project_to='bna'`` projection; Brainnetome itself has none, so
    cerebellar input is otherwise unassigned. It needs the SUIT atlas in the
    local cache (``conninfpy download-atlases --atlas suit``).
    """
    mat, eff_alpha, eff_p_type = _validate_matrix(
        p_matrix,
        matrix_type=matrix_type,
        alpha=alpha,
        p_type=p_type,
        inference_unit=inference_unit,
    )
    n = len(mat)
    eff_correction = str(correction).strip() or "unknown"

    if project_to not in (None, "bna", "none"):
        raise ValueError("project_to must be 'bna' or 'none'")
    if atlas is not None and project_to == "bna":
        raise ValueError("atlas and project_to are mutually exclusive")

    n_primary = sum(x is not None for x in (roi_ids, coordinates, rois))
    if n_primary > 1:
        raise ValueError("provide at most one of roi_ids, coordinates or rois")
    if n_primary == 0 and masks is None:
        raise ValueError("provide one of roi_ids, coordinates, rois or masks")

    if masks is not None and (roi_ids is not None or coordinates is not None or parcellation is not None or atlas is not None):
        raise ValueError("masks cannot be combined with roi_ids, coordinates, parcellation or atlas")

    table = None
    mask_sources = list(masks) if masks is not None else None
    if mask_sources is not None and len(mask_sources) != n:
        raise ValueError(f"expected {n} binary masks, got {len(mask_sources)}")

    mode = "custom"
    regions = None
    projection_method = ""
    native = atlas is not None and "brainnetome" in str(getattr(atlas, "source", "")).lower()

    effective_project_to: str | None
    if coordinates is not None and project_to is None:
        effective_project_to = "bna"  # preserve coordinate API default
    else:
        effective_project_to = "bna" if project_to == "bna" else None

    if parcellation is not None and roi_ids is None and rois is None:
        raise ValueError("parcellation requires roi_ids or rois to match voxel label IDs")

    if rois is not None:
        table = pd.DataFrame(rois).copy().reset_index(drop=True)
        if "roi_id" not in table or len(table) != n:
            raise ValueError(f"rois must have {n} rows and a roi_id column")
        if table["roi_id"].isna().any():
            raise ValueError("ROI IDs must not be missing")
        ids = table["roi_id"].map(str).str.strip().tolist()
        if "mask_path" in table:
            if mask_sources is not None:
                raise ValueError("provide either masks or mask_path column in rois, not both")
            if table["mask_path"].isna().any() or (table["mask_path"].map(str).str.strip() == "").any():
                raise ValueError("mask_path entries in rois must not be empty")
            raw_paths = table["mask_path"].map(str).str.strip().tolist()
            if rois_base_dir is not None:
                base = Path(rois_base_dir)
                mask_sources = [str(base / p) if not Path(p).is_absolute() else p for p in raw_paths]
            else:
                mask_sources = raw_paths
        explicit_labels = _extract_table_labels(table, required=False)
        if explicit_labels is not None:
            labels = explicit_labels
        elif native:
            lookup = {str(v): str(name) for v, name in zip(atlas.label_ids, atlas.labels, strict=True)}
            labels = [lookup.get(x, x) for x in ids]
        elif mask_sources is not None:
            labels = [
                _strip_nii_suffix(m.get_filename() if hasattr(m, "get_filename") else m, ids[i])
                for i, m in enumerate(mask_sources)
            ]
        elif parcellation is not None:
            labels = ids.copy()
        elif annotations is not None:
            labels = ids.copy()  # validated after _apply_annotations ensures label exists
        else:
            raise ValueError(f"rois must have {n} rows and columns roi_id, roi_name (or label)")
    elif mask_sources is not None:
        ids = [
            _strip_nii_suffix(
                m.get_filename() if hasattr(m, "get_filename") and not isinstance(m, (str, Path)) else m,
                f"mask_{i + 1}",
            )
            for i, m in enumerate(mask_sources)
        ]
        labels = ids.copy()
    elif coordinates is not None:
        table = pd.DataFrame(coordinates).copy().reset_index(drop=True)
        if len(table) != n:
            raise ValueError(f"coordinates must have {n} rows")
        if "roi_id" in table:
            if table["roi_id"].isna().any():
                raise ValueError("ROI IDs in coordinates must not be missing")
            ids = table["roi_id"].map(str).str.strip().tolist()
        else:
            ids = [f"seed_{i + 1}" for i in range(n)]
        inline_labels = _extract_table_labels(table, required=False)
        labels = inline_labels if inline_labels is not None else [f"seed_{i + 1}" for i in range(n)]
    else:
        ids = [str(x).strip() for x in roi_ids]
        if parcellation is not None and atlas is None:
            labels = ids.copy()
        else:
            if atlas is None or atlas.label_ids is None:
                raise ValueError("selected atlas must provide native label IDs")
            lookup = {str(v): str(name) for v, name in zip(atlas.label_ids, atlas.labels, strict=True)}
            for i, rid in enumerate(ids):
                if rid not in lookup:
                    raise ValueError(f"ROI ID {rid!r} at line {i + 1} is absent from the selected atlas")
            labels = [lookup[x] for x in ids]

    if len(ids) != n:
        raise ValueError(f"expected {n} ROI IDs, got {len(ids)}")
    if any(not x for x in ids) or len(set(ids)) != n:
        raise ValueError("ROI IDs must be nonempty and unique")

    nodes = pd.DataFrame({"id": ids, "label": labels})
    if table is not None:
        for col in table.columns:
            if col not in ("roi_id", "roi_name", "id", "label", "mask_path"):
                nodes[col] = table[col].to_numpy()
    if annotations is not None:
        nodes = _apply_annotations(nodes, annotations)
    elif rois is not None and table is not None and not native and mask_sources is None and parcellation is None:
        if "roi_name" not in table and "label" not in table:
            raise ValueError("rois must include roi_name/label or annotations must provide labels")

    if atlas is not None and rois is not None and not native:
        raise ValueError("--rois with --atlas currently supports only bna")

    if native:
        if space is not None or radius_mm is not None or parcellation is not None or reference is not None or cerebellum is not None or mask_sources is not None:
            raise ValueError("native BNA does not use spatial projection parameters")
        from conninfpy.atlas.resources import read_bna_hierarchy

        regions = read_bna_hierarchy()
        try:
            bna_ids = [int(x) for x in ids]
        except ValueError as exc:
            raise ValueError("native BNA ROI IDs must be integers 1-246") from exc
        if any(str(i) != rid or i not in regions.index for i, rid in zip(bna_ids, ids, strict=True)):
            raise ValueError("native BNA ROI IDs must be integers 1-246")
        mode = "native"
        nodes["bna_id"] = bna_ids
        for column in ("name", "hemisphere", "lobe", "gyrus", "yeo7"):
            nodes["bna_" + column] = regions.loc[bna_ids, column].to_numpy()
    elif effective_project_to == "bna":
        if not space:
            raise ValueError("projection requires an explicit MNI space")
        if reference is not None and cerebellum is not None:
            raise ValueError("pass either reference or cerebellum, not both")
        if reference is None:
            from tempfile import TemporaryDirectory
            from conninfpy.atlas.brainnetome import BrainnetomeReference

            with TemporaryDirectory() as empty:
                reference = BrainnetomeReference.load(
                    data_dir=empty, cache_dir=empty, profiles=False, cerebellum=cerebellum
                )

        if mask_sources is not None:
            if parcellation is not None or radius_mm is not None:
                raise ValueError("masks are mutually exclusive with parcellation and sphere radius")
            ref_low, ref_high = _fov_bounds(reference.label_image)
            supports: list[np.ndarray] = []
            centres = np.zeros((n, 3), dtype=float)
            resampled_any = False
            grids: list[str] = []
            affines: list[str] = []
            n_vox: list[int] = []
            for idx, m_src in enumerate(mask_sources):
                img = _load_nifti(m_src)
                world, centre = _extract_binary_mask_support(img, idx)
                src_low, src_high = _fov_bounds(img)
                if np.any(np.minimum(src_high, ref_high) <= np.maximum(src_low, ref_low)):
                    raise ValueError(f"mask #{idx + 1} and Brainnetome fields of view do not overlap")
                if img.shape != reference.label_image.shape or not np.allclose(
                    img.affine, reference.label_image.affine, atol=1e-5, rtol=0
                ):
                    resampled_any = True
                supports.append(world)
                centres[idx] = centre
                grids.append(str(tuple(img.shape)))
                affines.append(np.array2string(img.affine, precision=5, separator=",", max_line_width=1000))
                n_vox.append(len(world))
            info, weights = _annotate_supports_against_bna(
                supports, centres, reference=reference, names=ids, space=space
            )
            projection_method = "mask overlap (nearest-neighbour BNA sampling at source voxel centres)"
            nodes["n_voxels"] = n_vox
            nodes["resampled"] = resampled_any
            nodes["source_grid"] = grids
            nodes["source_affine"] = affines
            nodes["bna_grid"] = str(tuple(reference.label_image.shape))
            nodes["bna_affine"] = np.array2string(
                reference.label_image.affine, precision=5, separator=",", max_line_width=1000
            )
        elif parcellation is not None:
            if radius_mm is not None or (table is not None and ("radius_mm" in table or any(c in table for c in ("x", "y", "z")))):
                raise ValueError("parcellation and sphere coordinates/radii are mutually exclusive")
            if space != "MNI152NLin6Asym":
                raise ValueError("label projection requires explicitly aligned MNI152NLin6Asym")
            from conninfpy.interpret.annotate import annotate_rois

            img = _load_nifti(parcellation)
            _validate_3d_nifti(img, "parcellation")
            src_low, src_high = _fov_bounds(img)
            ref_low, ref_high = _fov_bounds(reference.label_image)
            if np.any(np.minimum(src_high, ref_high) <= np.maximum(src_low, ref_low)):
                raise ValueError("parcellation and Brainnetome fields of view do not overlap")
            resampled = img.shape != reference.label_image.shape or not np.allclose(
                img.affine, reference.label_image.affine, atol=1e-5, rtol=0
            )
            try:
                parcel_ids = [int(v) for v in ids]
            except ValueError as exc:
                raise ValueError("parcellation roi_id values must be integer voxel labels") from exc
            if any(str(v) != rid or v <= 0 for v, rid in zip(parcel_ids, ids, strict=True)):
                raise ValueError("parcellation roi_id values must be positive integer voxel labels")
            ann = annotate_rois(
                reference=reference,
                names=ids,
                space=space,
                support="parcel",
                parcel_image=img,
                parcel_labels=parcel_ids,
            )
            info = ann.table.reset_index(drop=True)
            weights = ann.weights
            projection_method = "label overlap (nearest-neighbour BNA sampling at source voxel centres)"
            nodes["n_voxels"] = info["n_voxels"].to_numpy()
            nodes["resampled"] = resampled
            nodes["source_grid"] = str(tuple(img.shape))
            nodes["source_affine"] = np.array2string(img.affine, precision=5, separator=",", max_line_width=1000)
            nodes["bna_grid"] = str(tuple(reference.label_image.shape))
            nodes["bna_affine"] = np.array2string(
                reference.label_image.affine, precision=5, separator=",", max_line_width=1000
            )
        else:
            if table is None or len(table) != n or not all(c in table for c in ("x", "y", "z")):
                raise ValueError(f"coordinates must have {n} rows and x,y,z columns")
            if ("radius_mm" in table) == (radius_mm is not None):
                raise ValueError("provide exactly one radius: radius_mm column or scalar radius_mm")
            try:
                xyz = table[["x", "y", "z"]].to_numpy(dtype=float)
                radii = np.asarray(table["radius_mm"] if radius_mm is None else [radius_mm] * n, dtype=float)
            except (ValueError, TypeError) as exc:
                raise ValueError("coordinates and radii must be numeric") from exc
            if not np.isfinite(xyz).all():
                row, col = np.argwhere(~np.isfinite(xyz))[0]
                raise ValueError(f"coordinate {['x', 'y', 'z'][col]} at row {row + 1} must be finite")
            if not np.isfinite(radii).all() or (radii <= 0).any():
                row = np.flatnonzero(~np.isfinite(radii) | (radii <= 0))[0]
                raise ValueError(f"radius_mm at row {row + 1} must be positive and finite")
            from conninfpy.interpret.annotate import annotate_rois

            ann = annotate_rois(
                xyz, reference=reference, names=ids, space=space, support="sphere", radius_mm=radii.tolist()
            )
            info = ann.table.reset_index(drop=True)
            weights = ann.weights
            projection_method = "sphere approximation"

        mode, regions = "projection", reference.regions
        nodes["coverage"] = info["coverage"].to_numpy()
        nodes["projection_level"] = info["level"].to_numpy()
        nodes["projection_label"] = info["assigned"].fillna("unassigned").to_numpy()
        nodes["ambiguous"] = (info["level"] != "subregion").to_numpy()
        nodes["projection_method"] = projection_method
        nodes["projection_space"] = space
        assigned = (info["level"] != "unassigned").to_numpy() & (weights.sum(axis=1) > 0)
        nodes["bna_id"] = [int(np.argmax(w)) + 1 if ok else None for w, ok in zip(weights, assigned, strict=True)]
        for column in ("name", "hemisphere", "lobe", "gyrus", "yeo7"):
            nodes["bna_" + column] = [regions.at[int(v), column] if pd.notna(v) else None for v in nodes["bna_id"]]
    else:
        # Original ROI mode (custom): must remain independent of BNA resources.
        if reference is not None or cerebellum is not None:
            raise ValueError("reference and cerebellum are only valid with projection")
        if mask_sources is not None:
            if parcellation is not None or radius_mm is not None:
                raise ValueError("masks are mutually exclusive with parcellation and sphere radius")
            n_vox = []
            for idx, m_src in enumerate(mask_sources):
                img = _load_nifti(m_src)
                world, _ = _extract_binary_mask_support(img, idx)
                n_vox.append(len(world))
            nodes["n_voxels"] = n_vox
        elif parcellation is not None:
            if radius_mm is not None or (table is not None and ("radius_mm" in table or any(c in table for c in ("x", "y", "z")))):
                raise ValueError("parcellation and sphere coordinates/radii are mutually exclusive")
            try:
                parcel_ids = [int(v) for v in ids]
            except ValueError as exc:
                raise ValueError("parcellation roi_id values must be integer voxel labels") from exc
            if any(str(v) != rid or v <= 0 for v, rid in zip(parcel_ids, ids, strict=True)):
                raise ValueError("parcellation roi_id values must be positive integer voxel labels")
            img = _load_nifti(parcellation)
            nodes["n_voxels"] = _validate_parcellation_labels(img, parcel_ids)
        elif coordinates is not None:
            assert table is not None  # set from coordinates above
            if not all(c in table for c in ("x", "y", "z")):
                raise ValueError(f"coordinates must have {n} rows and x,y,z columns")
            if ("radius_mm" in table) == (radius_mm is not None):
                raise ValueError("provide exactly one radius: radius_mm column or scalar radius_mm")
            try:
                xyz = table[["x", "y", "z"]].to_numpy(dtype=float)
                radii = np.asarray(table["radius_mm"] if radius_mm is None else [radius_mm] * n, dtype=float)
            except (ValueError, TypeError) as exc:
                raise ValueError("coordinates and radii must be numeric") from exc
            if not np.isfinite(xyz).all() or not np.isfinite(radii).all() or (radii <= 0).any():
                raise ValueError("coordinates and radius_mm must be finite and positive")
        elif space is not None or radius_mm is not None:
            raise ValueError("space and radius are only valid with projection or spatial coordinates")

    if n >= 80:
        # Short unique circle labels have an explicit mapping in the node table.
        nodes.insert(1, "plot_id", [f"#{i + 1}" for i in range(n)])

    if matrix_type == "pvalue":
        records = [
            (ids[i], ids[j], float(0.5 * (mat[i, j] + mat[j, i])))
            for i in range(n)
            for j in range(i + 1, n)
            if np.isfinite(mat[i, j]) and mat[i, j] < eff_alpha
        ]
        edges = pd.DataFrame(records, columns=["roi_i", "roi_j", "p"])
    else:
        records = [
            (ids[i], ids[j], 1)
            for i in range(n)
            for j in range(i + 1, n)
            if int(mat[i, j]) == 1
        ]
        edges = pd.DataFrame(records, columns=["roi_i", "roi_j", "adjacency"])

    return ExternalConnectogram(
        nodes=nodes,
        edges=edges,
        alpha=eff_alpha,
        p_type=eff_p_type,
        inference_unit=_normalize_external_inference_unit(inference_unit),
        mode=mode,
        regions=regions,
        projection_method=projection_method,
        matrix_type=matrix_type,
        correction=eff_correction,
        provenance=dict(provenance) if provenance else None,
    )


def has_cerebellum(data: Any) -> bool:
    """True when the regions were projected onto Brainnetome plus the SUIT cerebellum."""
    regions = getattr(data, "regions", None)
    return (
        isinstance(regions, pd.DataFrame)
        and "atlas_source" in regions.columns
        and bool((regions["atlas_source"] == "SUIT").any())
    )


def preview_external_connectogram(data: ExternalConnectogram) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a pre-render mapping table (preserving matrix order) and summary metadata."""
    deg: dict[str, int] = {rid: 0 for rid in data.nodes["id"]}
    for row in data.edges.itertuples(index=False):
        deg[row.roi_i] = deg.get(row.roi_i, 0) + 1
        deg[row.roi_j] = deg.get(row.roi_j, 0) + 1

    cols = ["id", "label"]
    for extra in (
        "plot_id",
        "group",
        "hemisphere",
        "network",
        "n_voxels",
        "bna_id",
        "bna_name",
        "projection_label",
        "projection_level",
        "coverage",
        "ambiguous",
    ):
        if extra in data.nodes.columns:
            cols.append(extra)
    table = data.nodes[cols].copy()
    table.insert(0, "matrix_index", np.arange(len(table), dtype=int))
    table["n_selected_edges"] = [deg.get(rid, 0) for rid in data.nodes["id"]]

    summary: dict[str, Any] = {
        "mode": data.mode,
        "matrix_type": data.matrix_type,
        "n_rois": int(len(data.nodes)),
        "n_edges": int(len(data.edges)),
        "n_isolates": int(sum(1 for rid in data.nodes["id"] if deg.get(rid, 0) == 0)),
        "alpha": data.alpha,
        "p_type": data.p_type,
        "inference_unit": data.inference_unit,
        "correction": data.correction,
        "projection_method": data.projection_method or None,
        "provenance": data.provenance,
    }
    if data.mode in ("native", "projection") and "bna_id" in data.nodes:
        valid = data.nodes["bna_id"].notna()
        summary["n_placed"] = int(valid.sum())
        if "coverage" in data.nodes:
            summary["mean_coverage"] = float(data.nodes["coverage"].to_numpy(dtype=float).mean())
        if "ambiguous" in data.nodes:
            summary["n_ambiguous"] = int(data.nodes["ambiguous"].sum())
    return table, summary


def format_mapping_preview(data: ExternalConnectogram, *, max_rows: int | None = None) -> str:
    """Format human-readable pre-render ROI mapping preview for CLI output."""
    table, summary = preview_external_connectogram(data)
    lines = [
        f"Mode: {summary['mode']} | Matrix: {summary['matrix_type']} | ROIs: {summary['n_rois']} | Selected pairs: {summary['n_edges']}",
    ]
    if summary["matrix_type"] == "pvalue":
        lines.append(
            f"Threshold: p < {summary['alpha']:g} ({summary['p_type']}) | Inference unit: {summary['inference_unit']} | Correction: {summary['correction']}"
        )
    else:
        lines.append(
            f"Binary adjacency (presence only) | Inference unit: {summary['inference_unit']} | Correction: {summary['correction']}"
        )
    if "n_placed" in summary:
        extra = f"Placed in BNA: {summary['n_placed']}/{summary['n_rois']}"
        if "mean_coverage" in summary:
            extra += f" | Mean coverage: {summary['mean_coverage']:.1%}"
        if "n_ambiguous" in summary:
            extra += f" | Ambiguous/unassigned: {summary['n_ambiguous']}"
        lines.append(extra)
    shown = table if max_rows is None else table.head(max_rows)
    lines.append(shown.to_string(index=False))
    if max_rows is not None and len(table) > max_rows:
        lines.append(f"... ({len(table) - max_rows} more rows)")
    return "\n".join(lines)


def _header_text(data: ExternalConnectogram) -> str:
    corr = f"; {data.correction}" if data.correction and data.correction != "unknown" else ""
    if data.matrix_type == "adjacency":
        return f"External binary adjacency (presence only); inference unit: {data.inference_unit}{corr}"
    return f"External p < {data.alpha:g} ({data.p_type}); inference unit: {data.inference_unit}{corr}"


def _connected_node_ids(data: ExternalConnectogram) -> set[str]:
    ids: set[str] = set()
    for row in data.edges.itertuples(index=False):
        ids.add(str(row.roi_i))
        ids.add(str(row.roi_j))
    return ids


def _text_obb_px(artist, renderer) -> np.ndarray | None:
    """True oriented bounding box (4x2 display px) for a potentially rotated text artist."""
    if not artist.get_visible() or not artist.get_text().strip():
        return None
    bbox = artist.get_window_extent(renderer=renderer)
    if bbox.width <= 0 and bbox.height <= 0:
        return None
    rot = float(artist.get_rotation()) % 360.0
    if abs(rot) < 1e-3 or abs(rot - 90.0) < 1e-3 or abs(rot - 180.0) < 1e-3 or abs(rot - 270.0) < 1e-3:
        return np.array(
            [[bbox.x0, bbox.y0], [bbox.x1, bbox.y0], [bbox.x1, bbox.y1], [bbox.x0, bbox.y1]],
            dtype=float,
        )
    artist.set_rotation(0.0)
    unrot = artist.get_window_extent(renderer=renderer)
    artist.set_rotation(rot)
    cx = (bbox.x0 + bbox.x1) / 2.0
    cy = (bbox.y0 + bbox.y1) / 2.0
    w, h = float(unrot.width), float(unrot.height)
    rad = np.deg2rad(rot)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    dx = np.array([-w / 2.0, w / 2.0, w / 2.0, -w / 2.0])
    dy = np.array([-h / 2.0, -h / 2.0, h / 2.0, h / 2.0])
    return np.column_stack([cx + dx * c - dy * s, cy + dx * s + dy * c])


def _aabb(poly: np.ndarray, pad: float) -> tuple[float, float, float, float]:
    return (
        float(poly[:, 0].min()) - pad,
        float(poly[:, 0].max()) + pad,
        float(poly[:, 1].min()) - pad,
        float(poly[:, 1].max()) + pad,
    )


def _obbs_overlap(p1: np.ndarray, p2: np.ndarray, pad: float = 1.5) -> bool:
    """Separating-axis overlap test for two 4x2 oriented rectangles (in px)."""
    # Cheap axis-aligned broad phase first: most candidate pairs are far apart.
    a0, a1, b0, b1 = _aabb(p1, pad)
    c0, c1, d0, d1 = _aabb(p2, 0.0)
    if a1 <= c0 or c1 <= a0 or b1 <= d0 or d1 <= b0:
        return False
    for poly in (p1, p2):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=float)
            norm = float(np.hypot(axis[0], axis[1]))
            if norm <= 1e-9:
                continue
            axis /= norm
            proj1 = poly @ axis if poly is p1 else p1 @ axis
            proj2 = p2 @ axis if poly is p1 else poly @ axis
            if proj1.max() + pad <= proj2.min() or proj2.max() + pad <= proj1.min():
                return False
    return True


def _max_radial_reach(ax, texts, default_r: float) -> float:
    """Measure max true oriented radial reach (in data units) of visible text artists."""
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    reach = default_r
    for artist in texts:
        obb = _text_obb_px(artist, renderer)
        if obb is None:
            continue
        corners = inv.transform(obb)
        reach = max(reach, float(np.hypot(corners[:, 0], corners[:, 1]).max()))
    return reach


def _scale_text_radius(texts, old_r: float, new_r: float) -> None:
    factor = new_r / old_r
    for artist in texts:
        x, y = artist.get_position()
        artist.set_position((x * factor, y * factor))


def _set_text_radius(texts, r_target: float) -> None:
    for artist in texts:
        x, y = artist.get_position()
        r = float(np.hypot(x, y))
        if r > 1e-6:
            artist.set_position((x * r_target / r, y * r_target / r))


def _ring_radial_reach(ax, texts, default_r: float, *, quantile: float = 1.0) -> float:
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    reaches = []
    for artist in texts:
        obb = _text_obb_px(artist, renderer)
        if obb is None:
            continue
        corners = inv.transform(obb)
        reaches.append(float(np.hypot(corners[:, 0], corners[:, 1]).max()))
    if not reaches:
        return default_r
    return max(default_r, float(np.quantile(reaches, quantile)))


def _pava_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Closest non-decreasing sequence to ``y`` in least squares (pool adjacent violators)."""
    vals: list[float] = []
    counts: list[int] = []
    members: list[list[int]] = []
    for i, v in enumerate(np.asarray(y, dtype=float)):
        vals.append(float(v))
        counts.append(1)
        members.append([i])
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            total = counts[-2] + counts[-1]
            vals[-2] = (vals[-2] * counts[-2] + vals[-1] * counts[-1]) / total
            counts[-2] = total
            members[-2] = members[-2] + members[-1]
            vals.pop()
            counts.pop()
            members.pop()
    out = np.empty(len(y), dtype=float)
    for v, ids in zip(vals, members, strict=True):
        for i in ids:
            out[i] = v
    return out


def _spread_ring_angles(ax, meta, r_ring: float, *, pad_px: float = 3.0, rotate: bool = True):
    """Give radial labels a uniform minimum angular separation, using the free space next to them.

    ``meta`` is a list of ``(artist, original_angle_rad, on_right)``. The labels stay on one
    ring (no radial drift); each anchor angle moves as little as possible so that no two
    neighbours touch, and the caller draws a short leader back to the original angle.
    """
    renderer = ax.figure.canvas.get_renderer()
    trans = ax.transData
    px_per_unit = float(np.hypot(*(np.asarray(trans.transform((1.0, 0.0))) - np.asarray(trans.transform((0.0, 0.0))))))
    items = []
    for artist, ang, on_right in meta:
        obb = _text_obb_px(artist, renderer)
        thick = 0.0
        if obb is not None:
            thick = min(
                float(np.hypot(*(obb[1] - obb[0]))),
                float(np.hypot(*(obb[2] - obb[1]))),
            )
        a = float(np.degrees(ang))
        if a < -90.0:
            a += 360.0
        items.append((np.deg2rad(a), thick, artist, on_right))
    if not items:
        return []
    items.sort(key=lambda it: it[0])
    angs = np.array([it[0] for it in items])
    thick_arr = np.array([it[1] for it in items])
    if len(items) > 1 and px_per_unit > 0:
        gaps = ((thick_arr[:-1] + thick_arr[1:]) / 2.0 + pad_px) / (r_ring * px_per_unit)
        cum = np.concatenate([[0.0], np.cumsum(gaps)])
        new = _pava_nondecreasing(angs - cum) + cum
    else:
        new = angs
    leaders: list[tuple[float, float]] = []
    for (ang, _thick, artist, on_right), q in zip(items, new, strict=True):
        deg = float(np.degrees(q))
        artist.set_position((r_ring * np.cos(q), r_ring * np.sin(q)))
        if rotate:
            artist.set_rotation(deg if on_right else deg - 180.0)
        if abs(q - ang) > 1e-6:
            leaders.append((ang, float(q)))
    return leaders


def _stagger_ring_collisions(
    ax,
    texts,
    base_r: float,
    *,
    obstacles=(),
    step: float = 0.14,
    max_steps: int = 10,
    pad: float = 3.5,
    draw_leaders: bool = False,
) -> list[tuple[float, float, float]]:
    """Nudge colliding adjacent labels radially outward so enlarged labels stay readable.

    The transform is fixed while this runs, so each artist's oriented box is measured once and
    then translated analytically; no canvas draw happens per step.
    """
    renderer = ax.figure.canvas.get_renderer()
    trans = ax.transData
    placed: list[np.ndarray] = [
        obb for obs in obstacles if (obb := _text_obb_px(obs, renderer)) is not None
    ]
    leaders: list[tuple[float, float, float]] = []
    for artist in texts:
        obb = _text_obb_px(artist, renderer)
        if obb is None:
            continue
        x0, y0 = artist.get_position()
        r0 = float(np.hypot(x0, y0))
        if r0 <= 1e-6:
            placed.append(obb)
            continue
        ux, uy = x0 / r0, y0 / r0
        p0 = np.asarray(trans.transform((x0, y0)), dtype=float)
        steps = 0
        while any(_obbs_overlap(obb, prev, pad=pad) for prev in placed) and steps < max_steps:
            steps += 1
            r_new = r0 + steps * step
            p_new = np.asarray(trans.transform((ux * r_new, uy * r_new)), dtype=float)
            obb = obb + (p_new - p0)
            p0 = p_new
        if steps > 0:
            artist.set_position((ux * (r0 + steps * step), uy * (r0 + steps * step)))
            leaders.append((ux, uy, r0 + steps * step))
        if obb is not None:
            placed.append(obb)
    if draw_leaders:
        for ux, uy, r_final in leaders:
            ax.plot(
                [ux * (base_r - 0.012), ux * (r_final - 0.015)],
                [uy * (base_r - 0.012), uy * (r_final - 0.015)],
                color="#B0B0B0",
                lw=0.75,
                zorder=1,
            )
    return leaders


def _short_bna_label(name: str, hemisphere: str = "") -> str:
    """Compact Brainnetome label without numeric ID prefix or trailing _L/_R."""
    text = str(name).strip()
    if ": " in text:
        head, rest = text.split(": ", 1)
        if head.strip().isdigit():
            text = rest.strip()
    hemi = str(hemisphere).strip().upper()
    if hemi in ("L", "R") and text.endswith("_" + hemi):
        return text[:-2]
    if text.endswith(("_L", "_R")):
        return text[:-2]
    return text


def _plot_bna_external(data: ExternalConnectogram, ax=None, *, label_fontsize=None, connected_only=False):
    """Use the same anatomical scaffold as signed Brainnetome connectograms."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import PathPatch, Wedge
    from matplotlib.path import Path
    from conninfpy.plot.connectograms import (
        _YEO7_COLORS,
        _connectogram_layout,
        _draw_bna_scaffold,
        _network_key,
        _side_angle,
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(28, 28), facecolor="white")
    ax.set_aspect("equal")
    ax.axis("off")
    scale = max(0.32, float(min(ax.figure.get_size_inches())) / 28.0)
    base_fs = float(label_fontsize) if label_fontsize is not None else _SUB_DEFAULT
    # The selected ROI labels are the primary readable element of the publication figure, so
    # ``label_fontsize`` is their size in points on the reference figure (no discount). Gyri and
    # lobes keep only a modest hierarchy above them; narrow colliding rings stagger radially.
    sub_fs = float(np.clip(base_fs, _SUB_MIN, _SUB_MAX)) * scale
    unselected_fs = max(3.2 * scale, min(5.0 * scale, sub_fs * 0.28))
    gyrus_fs = float(np.clip(sub_fs / scale * _GYRUS_GAIN, _GYRUS_MIN, _GYRUS_MAX)) * scale
    lobe_fs = float(np.clip(sub_fs / scale * _LOBE_GAIN, _LOBE_MIN, _LOBE_MAX)) * scale
    title_fs = float(np.clip(base_fs * 0.9 + 8.0, 16.0, 26.0)) * scale
    legend_fs = float(np.clip(base_fs * 0.6 + 8.0, 12.0, 20.0)) * scale
    footer_fs = float(np.clip(base_fs * 0.55 + 8.0, 11.0, 16.0)) * scale

    lay = _connectogram_layout(data.regions)
    selected = np.zeros(len(lay), dtype=bool)
    valid = data.nodes["bna_id"].notna()
    draw_nodes = data.nodes[valid]
    if connected_only:
        connected = _connected_node_ids(data)
        draw_nodes = draw_nodes[draw_nodes["id"].isin(connected)]
    for value in draw_nodes["bna_id"]:
        selected[int(value) - 1] = True

    r_gyrus_init = 1.09
    r_lobe_init = 1.24
    _draw_bna_scaffold(
        ax,
        lay,
        selected,
        "subregion",
        sub_fontsize=unselected_fs,
        gyrus_fontsize=gyrus_fs,
        lobe_fontsize=lobe_fs,
        r_gyrus=r_gyrus_init,
        r_lobe=r_lobe_init,
    )
    n_sub = len(lay)
    n_gyri = int(lay.groupby(["gyrus", "hemisphere"], sort=False).ngroups)
    n_lobes = int(lay.groupby(["lobe", "hemisphere"], sort=False).ngroups)
    sub_texts = ax.texts[:n_sub]
    gyrus_texts = ax.texts[n_sub : n_sub + n_gyri]
    lobe_texts = ax.texts[n_sub + n_gyri : n_sub + n_gyri + n_lobes]
    for g_label in gyrus_texts:
        g_label.set_fontweight("normal")
        g_label.set_color("#1E1E1E")
    for l_label in lobe_texts:
        l_label.set_color("#111111")

    # An explicit label size asks for readable labels of the selected regions (up to 80);
    # without one the historical rule applies (labels only for at most 20 regions).
    n_selected = int(selected.sum())
    show_labels = n_selected <= 20 or (label_fontsize is not None and n_selected <= 80)
    sub_meta = []
    if show_labels:
        for label, (rid, region) in zip(sub_texts, lay.iterrows(), strict=True):
            if selected[int(rid) - 1]:
                label.set_text(_short_bna_label(region["name"], region["hemisphere"]))
                label.set_fontsize(sub_fs)
                label.set_fontweight("bold")
                label.set_color("#111111")
                x, y = label.get_position()
                sub_meta.append((label, float(np.arctan2(y, x)), label.get_ha() == "left"))
            else:
                # Non-input atlas sectors keep only their pale sector, never grey text labels.
                label.set_text("")
                label.set_visible(False)
    else:
        for label in sub_texts:
            label.set_text("")
            label.set_visible(False)
    r_sub = 1.015
    gyrus_meta = []
    for t in gyrus_texts:
        x, y = t.get_position()
        gyrus_meta.append((t, float(np.arctan2(y, x)), t.get_ha() == "left"))
    lobe_meta = []
    for t in lobe_texts:
        x, y = t.get_position()
        lobe_meta.append((t, float(np.arctan2(y, x)), True))
    _ = lobe_meta

    # Node positions, the footer note and its padding do not depend on the label rings, so they
    # are settled first: the label layout then runs with the final axes geometry and cannot be
    # invalidated by the footer changing the data scale afterwards.
    positions = {}
    grouped = draw_nodes.groupby("bna_id", sort=False)
    for bid, group in grouped:
        region = lay.loc[int(bid)]
        for k, rid in enumerate(group["id"]):
            fraction = (k + 1) / (len(group) + 1)
            angle = np.deg2rad(_side_angle(region.s0 + (region.s1 - region.s0) * fraction, region.hemisphere))
            positions[rid] = np.array([0.85 * np.cos(angle), 0.85 * np.sin(angle)])
    visible = sum(
        1
        for row in data.edges.itertuples(index=False)
        if row.roi_i in positions and row.roi_j in positions
    )
    note = f"{visible} of {len(data.edges)} selected source pairs drawn; each line is one input pair.\nNo aggregation or new statistical test."
    if connected_only:
        note += f"\nConnected-only view: {len(draw_nodes)} of {int(valid.sum())} placed regions have at least one pair."
    if not show_labels:
        note += "\nRegion labels are omitted above 80 selected regions; the node table lists every region."
    if data.mode == "projection":
        cov = data.nodes["coverage"].to_numpy(dtype=float)
        if "label overlap" in data.projection_method:
            method = "Label sampling at source voxel centres"
        elif "mask overlap" in data.projection_method:
            method = "Mask sampling at source voxel centres"
        else:
            method = data.projection_method
        note += (
            f"\n{method}: {int(valid.sum())}/{len(data.nodes)} ROIs placed; "
            f"mean coverage {cov.mean():.1%}; {int(data.nodes['ambiguous'].sum())} ambiguous/unassigned."
            f"\nDominant {'BNA/SUIT' if has_cerebellum(data) else 'BNA'} region shown; coincident projections may overlap. See node/edge tables."
        )
    else:
        note += f"\n{int(valid.sum())} input BNA regions selected; pale regions were not selected."
    n_lines = note.count("\n") + 1
    footer_pad = max(0.24, 0.14 + 0.045 * n_lines * (footer_fs / 14.0))

    lim = 1.25
    state: dict[str, Any] = {}

    def _layout_pass(lim: float) -> float:
        """Place every ring for the given half-extent and return the half-extent it needs."""
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim - footer_pad, lim + 0.02)
        # Equal aspect adjusts the axes box at draw time; apply it now so every extent measured
        # in this pass uses the same data scale as the rendered figure.
        ax.apply_aspect()
        for artist, ang, on_right in sub_meta:
            artist.set_position((r_sub * np.cos(ang), r_sub * np.sin(ang)))
            deg = float(np.degrees(ang))
            artist.set_rotation(deg if on_right else deg - 180.0)
        state["sub_leaders"] = _spread_ring_angles(ax, sub_meta, r_sub) if show_labels else []
        q_sub_r = _ring_radial_reach(ax, sub_texts, 1.02, quantile=0.88) if show_labels else 1.015
        r_gyrus = max(1.06, q_sub_r + 0.035)
        _set_text_radius(gyrus_texts, r_gyrus)
        for artist, ang, on_right in gyrus_meta:
            deg = float(np.degrees(ang))
            artist.set_rotation(deg if on_right else deg - 180.0)
        state["gyrus_leaders"] = _spread_ring_angles(ax, gyrus_meta, r_gyrus, pad_px=4.0)
        if show_labels:
            _stagger_ring_collisions(
                ax,
                gyrus_texts,
                r_gyrus,
                obstacles=[t for t in sub_texts if t.get_visible()],
                step=0.07,
                max_steps=6,
                draw_leaders=False,
            )
        # Anchor the lobe ring just outside the main gyrus band; the gyrus ring spreads its
        # anchor angles, the lobe ring still steps outward when a lobe meets a gyrus.
        main_gyrus_r = _ring_radial_reach(ax, gyrus_texts, r_gyrus + 0.04, quantile=0.90)
        r_lobe = max(1.18, main_gyrus_r + 0.05)
        _set_text_radius(lobe_texts, r_lobe)
        state["lobe_leaders"] = _stagger_ring_collisions(
            ax,
            lobe_texts,
            r_lobe,
            obstacles=gyrus_texts,
            step=0.12,
            max_steps=14,
            draw_leaders=False,
        )
        state["r_gyrus"] = r_gyrus
        state["r_lobe"] = r_lobe
        max_lobe_r = _max_radial_reach(ax, lobe_texts, r_lobe + 0.04)
        return max(r_lobe + 0.06, max_lobe_r + 0.03)

    settled = False
    for _ in range(8):
        new_lim = _layout_pass(lim)
        if abs(new_lim - lim) <= 0.005:
            settled = True
            break
        lim = new_lim
    if not settled:
        # The extent was still moving: re-run once so the final geometry is the one that was
        # measured, otherwise the last change would invalidate the placement.
        _layout_pass(lim)
    sub_leaders = state["sub_leaders"]
    gyrus_leaders = state["gyrus_leaders"]
    lobe_leaders = state["lobe_leaders"]
    r_gyrus = state["r_gyrus"]
    r_lobe = state["r_lobe"]
    for ang, q in sub_leaders:
        ax.plot(
            [1.0 * np.cos(ang), r_sub * np.cos(q)],
            [1.0 * np.sin(ang), r_sub * np.sin(q)],
            color="#BEBEBE",
            lw=0.6,
            zorder=1,
        )
    for ang, q in gyrus_leaders:
        ax.plot(
            [0.945 * np.cos(ang), (r_gyrus - 0.006) * np.cos(q)],
            [0.945 * np.sin(ang), (r_gyrus - 0.006) * np.sin(q)],
            color="#B0B0B0",
            lw=0.75,
            zorder=1,
        )
    for ux, uy, r_final in lobe_leaders:
        ax.plot(
            [ux * (r_lobe - 0.012), ux * (r_final - 0.015)],
            [uy * (r_lobe - 0.012), uy * (r_final - 0.015)],
            color="#B0B0B0",
            lw=0.75,
            zorder=1,
        )
    ax.set_xlim(-lim, lim)

    regions = cast(pd.DataFrame, data.regions)
    present = []
    for rid, r in lay.iterrows():
        network = _network_key(regions.at[rid, "yeo7"])
        if network not in present:
            present.append(network)
        a0, a1 = sorted((_side_angle(r.s0, r.hemisphere), _side_angle(r.s1, r.hemisphere)))
        ax.add_patch(
            Wedge(
                (0, 0),
                0.895,
                a0,
                a1,
                width=0.03,
                lw=0,
                facecolor=_YEO7_COLORS.get(network, "#9A9A9A"),
                alpha=1 if selected[int(rid) - 1] else 0.30,
            )
        )
    for rid, point in positions.items():
        marker = ax.plot(point[0], point[1], "o", color="#1b1b1b", markersize=3.2, zorder=5)[0]
        marker.set_gid(f"node:{rid}")
    for row in data.edges.itertuples(index=False):
        if row.roi_i not in positions or row.roi_j not in positions:
            continue
        p0, p2 = positions[row.roi_i], positions[row.roi_j]
        if np.linalg.norm(p0 - p2) < 0.02:
            center = 0.68 * (p0 + p2) / 2
        else:
            center = (p0 + p2) * 0.12
        patch = PathPatch(
            Path([p0, center, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
            fill=False,
            color="#28587c",
            alpha=0.68,
            lw=1.1,
        )
        patch.set_gid(f"edge:{row.roi_i}|{row.roi_j}")
        ax.add_patch(patch)
    ax.set_title(_header_text(data), fontsize=title_fs, pad=18 * scale)
    handles = [Line2D([0], [0], color=_YEO7_COLORS.get(n, "#9A9A9A"), lw=4.5 * scale) for n in present]
    ax.legend(
        handles,
        present,
        loc="upper right",
        bbox_to_anchor=(0.01, 1.0),
        fontsize=legend_fs,
        frameon=False,
        title="BNA network division",
        title_fontsize=legend_fs + 1.5 * scale,
    )
    ax.set_ylim(-lim - footer_pad, lim + 0.02)
    ax.text(0, -lim - footer_pad * 0.52, note, ha="center", va="center", fontsize=footer_fs, color="#444")
    return ax


def _custom_hemisphere_angles(nodes: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Order custom ROIs cleanly, mirroring L/R hemispheres when hemisphere labels exist."""
    n = len(nodes)
    has_hemi = "hemisphere" in nodes and set(nodes["hemisphere"].dropna().astype(str).str.upper()).issubset({"L", "R", "M"})
    if has_hemi:
        work = nodes.copy()
        work["_h_up"] = work["hemisphere"].fillna("M").astype(str).str.upper()
        group_cols = [c for c in ("group", "network", "id") if c in work]
        right = work[work["_h_up"] == "R"].sort_values(group_cols, kind="stable", na_position="last")
        mid = work[work["_h_up"] == "M"].sort_values(group_cols, kind="stable", na_position="last")
        left = work[work["_h_up"] == "L"].sort_values(group_cols, kind="stable", na_position="last")
        ordered = pd.concat([right, mid, left], ignore_index=True).drop(columns=["_h_up"])
        # Clockwise from top on right half, mirrored on left half for L/R symmetry.
        n_r = len(right) + len(mid)
        n_l = len(left)
        angles_list: list[Any] = []
        if n_r:
            angles_list.extend(np.linspace(np.pi / 2 - np.pi / max(n, 4), -np.pi / 2 + np.pi / max(n, 4), n_r))
        if n_l:
            angles_list.extend(np.linspace(-np.pi / 2 - np.pi / max(n, 4), -3 * np.pi / 2 + np.pi / max(n, 4), n_l))
        return ordered, np.asarray(angles_list, dtype=float)
    order_columns = [c for c in ("hemisphere", "group", "network", "id") if c in nodes]
    ordered = nodes.sort_values(order_columns, kind="stable", na_position="last").reset_index(drop=True) if order_columns else nodes.copy()
    angles = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return ordered, angles


def plot_external_connectogram(
    data: ExternalConnectogram,
    *,
    ax=None,
    label_fontsize: float | None = None,
    connected_only: bool = False,
):
    """Draw one unsigned chord per selected pair, retaining source identities.

    ``label_fontsize`` overrides the default label size; ``connected_only``
    leaves regions without any selected pair out of the drawn circle (the node
    and edge tables always keep every region).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    if data.mode in ("native", "projection"):
        return _plot_bna_external(data, ax=ax, label_fontsize=label_fontsize, connected_only=connected_only)

    source_nodes = data.nodes
    if connected_only:
        connected = _connected_node_ids(data)
        source_nodes = data.nodes[data.nodes["id"].isin(connected)].reset_index(drop=True)
    n = len(source_nodes)
    large = n >= 80
    radial = n >= 24
    annotated = any(c in source_nodes for c in ("hemisphere", "network", "group", "color"))
    if ax is None:
        if large:
            side = max(16, 28 * n / 246)
        elif radial:
            side = max(14, 0.28 * n)
        else:
            side = 12 if annotated else 9
        _, ax = plt.subplots(figsize=(side, side), facecolor="white")

    nodes, angles = (
        _custom_hemisphere_angles(source_nodes)
        if annotated
        else (source_nodes.copy().reset_index(drop=True), np.pi / 2 - 2 * np.pi * np.arange(n) / n)
    )
    xy = np.column_stack((np.cos(angles), np.sin(angles)))
    positions = dict(zip(nodes["id"], xy, strict=True))
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="#888888", lw=0.8))

    if annotated:
        from matplotlib.colors import is_color_like
        from matplotlib.lines import Line2D
        from matplotlib.patches import Wedge

        ring_col = "network" if "network" in nodes else ("group" if "group" in nodes else None)
        keys = nodes[ring_col].fillna("unassigned").astype(str) if ring_col else pd.Series(["unassigned"] * n)
        palette = {key: plt.get_cmap("tab20")(i % 20) for i, key in enumerate(dict.fromkeys(keys))}
        step = 360.0 / max(n, 1)
        for i, row in nodes.iterrows():
            explicit = row.get("color")
            color = explicit if pd.notna(explicit) and str(explicit).strip() else palette[keys.iloc[i]]
            if not is_color_like(color):
                raise ValueError(f"invalid color for ROI {row['id']!r}: {color!r}")
            center = np.degrees(angles[i])
            ax.add_patch(
                Wedge(
                    (0, 0),
                    1.035,
                    center - step * 0.45,
                    center + step * 0.45,
                    width=0.055,
                    facecolor=color,
                    edgecolor="white",
                    lw=0.8,
                )
            )
        if ring_col is not None:
            legend_kwargs: dict[str, Any] = dict(
                title="Network" if ring_col == "network" else "Group",
                frameon=False,
                fontsize=8,
            )
            if radial:
                legend_kwargs["loc"] = "upper right"
                legend_kwargs["bbox_to_anchor"] = (-0.01, 1.0)
            else:
                legend_kwargs["loc"] = "upper left"
            ax.legend(
                [Line2D([0], [0], color=palette[k], lw=4) for k in palette],
                list(palette),
                **legend_kwargs,
            )

    for row in data.edges.itertuples(index=False):
        p0, p2 = positions[row.roi_i], positions[row.roi_j]
        center = (p0 + p2) * 0.12 if np.linalg.norm(p0 - p2) >= 0.02 else (0, 0)
        path = Path([p0, center, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        patch = PathPatch(path, fill=False, color="#345b79", alpha=0.7, lw=1.0)
        patch.set_gid(f"edge:{row.roi_i}|{row.roi_j}")
        ax.add_patch(patch)

    max_radial_len = 0
    for i, row in nodes.iterrows():
        x, y = xy[i]
        marker = ax.plot(x, y, "o", color="#333333", markersize=3, zorder=5)[0]
        marker.set_gid(f"node:{row['id']}")
        if radial:
            angle = np.degrees(angles[i]) % 360
            left = 90 < angle < 270
            label_txt = (
                row["plot_id"]
                if large
                else (f"{row['id']}: {row['label']}" if str(row["id"]) != str(row["label"]) else str(row["label"]))
            )
            max_radial_len = max(max_radial_len, len(str(label_txt)))
            label_artist = ax.text(
                x * 1.08,
                y * 1.08,
                label_txt,
                fontsize=float(label_fontsize) if label_fontsize else (7 if large else 6.5),
                rotation=(angle + 180) % 360 if left else angle,
                rotation_mode="anchor",
                ha="right" if left else "left",
                va="center",
            )
            label_artist.set_gid(f"nodelabel:{row['id']}")
        else:
            suffix = " | ".join(
                str(row[c])
                for c in ("hemisphere", "group", "network")
                if c in nodes and pd.notna(row[c]) and str(row[c]).strip()
            )
            text = f"{row['id']}: {row['label']}" if str(row["id"]) != str(row["label"]) else str(row["label"])
            if suffix:
                text += f"\n{suffix}"
            label_artist = ax.text(
                x * 1.12,
                y * 1.12,
                text,
                fontsize=float(label_fontsize) if label_fontsize else (8 if annotated else 7),
                ha="left" if x >= 0 else "right",
                va="center",
            )
            label_artist.set_gid(f"nodelabel:{row['id']}")

    count_text = f"{len(data.edges)} selected pairs" if len(data.edges) else "No pairs selected"
    if connected_only and len(source_nodes) != len(data.nodes):
        count_text += f" · {len(data.nodes) - len(source_nodes)} regions without pairs left out"
    ax.set_aspect("equal")
    ax.axis("off")
    side = float(min(ax.figure.get_size_inches()))
    if radial:
        eff_fs = float(label_fontsize) if label_fontsize else (7.0 if large else 6.5)
        lim = 1.15 + max(0.32, min(1.25, 0.0175 * max_radial_len * max(1.0, eff_fs / 7.0)))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim - 0.18, lim + 0.06)
        radial_texts = [t for t in ax.texts]
        max_r = _max_radial_reach(ax, radial_texts, 1.15)
        lim = max(lim, max_r + 0.08)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim - 0.18, lim + 0.06)
        title_fs = max(12.0, min(22.0, side * 0.9))
        footer_fs = max(8.5, min(15.0, side * 0.6))
        ax.set_title(f"{_header_text(data)}\n{count_text}", fontsize=title_fs, pad=14)
        footer_y = -lim - 0.09
    else:
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.38, 1.32)
        footer_fs = 8.0
        ax.set_title(f"{_header_text(data)}\n{count_text}", pad=10)
        footer_y = -1.30
    footer_parts = ["Original ROI layout (no BNA projection); each line is one input pair."]
    if "coverage" in data.nodes:
        cov = data.nodes["coverage"].to_numpy(dtype=float)
        footer_parts.append(
            f"Brainnetome coverage: {np.count_nonzero(cov > 0)}/{n} seeds overlap; mean labelled fraction {cov.mean():.1%}."
        )
    ax.text(0, footer_y, " ".join(footer_parts), ha="center", va="center", fontsize=footer_fs, color="#444444")
    return ax


def read_external_files(matrix_file, *, ids_file=None, coordinates_file=None, atlas_spec=None, annotations_file=None):
    """Read external matrix, IDs, coordinates, atlas spec, and optional annotations."""
    from types import SimpleNamespace
    from conninfpy.atlas import AtlasInfo

    try:
        matrix = _read_p_matrix(matrix_file)
        coordinates = pd.read_csv(coordinates_file) if coordinates_file is not None else None
        annotations = (
            pd.read_csv(annotations_file, dtype={"roi_id": str}, keep_default_na=True)
            if annotations_file is not None
            else None
        )
        if ids_file is None:
            ids = None
        elif isinstance(ids_file, (str, Path)):
            ids = Path(ids_file).read_text(encoding="utf-8-sig").splitlines()
        else:
            ids_file.seek(0)
            ids = ids_file.read().decode("utf-8-sig").splitlines()
        atlas: Any = None
        if atlas_spec is not None:
            from conninfpy.atlas.resources import resolve_builtin_atlas_name

            spec_path = Path(atlas_spec) if isinstance(atlas_spec, (str, Path)) else None
            canonical = (
                resolve_builtin_atlas_name(atlas_spec)
                if isinstance(atlas_spec, str) and not (spec_path is not None and spec_path.exists())
                else None
            )
            if canonical is not None:
                atlas = getattr(AtlasInfo, canonical)()
            else:
                table = pd.read_csv(atlas_spec, dtype=str, keep_default_na=False)
                id_col = "roi_id" if "roi_id" in table else "id"
                if id_col not in table or "name" not in table:
                    raise ValueError("atlas table needs roi_id (or id) and name columns")
                table[id_col] = table[id_col].str.strip()
                if table[id_col].duplicated().any() or (table[id_col] == "").any():
                    raise ValueError("atlas IDs must be unique and nonempty")
                atlas = SimpleNamespace(label_ids=table[id_col].tolist(), labels=table["name"].tolist())
    except (pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"cannot read input file: {exc}") from exc
    if annotations_file is not None:
        return matrix, ids, coordinates, atlas, annotations
    return matrix, ids, coordinates, atlas


def _read_p_matrix(source):
    """Read rectangular CSV without padding short records; empty cells mean NaN."""
    import csv
    import io

    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig")
    else:
        source.seek(0)
        content = source.read()
        text = content.decode("utf-8-sig") if isinstance(content, bytes) else content.lstrip("\ufeff")
    rows = []
    width = None
    try:
        for row_number, row in enumerate(csv.reader(io.StringIO(text, newline=""), strict=True), 1):
            if width is None:
                width = len(row)
            if len(row) != width:
                raise ValueError(f"p matrix row {row_number} has {len(row)} columns; expected {width}")
            values = []
            for col_number, value in enumerate(row, 1):
                try:
                    values.append(float(value) if value.strip() else np.nan)
                except ValueError as exc:
                    raise ValueError(f"p matrix row {row_number}, column {col_number} is not numeric: {value!r}") from exc
            rows.append(values)
    except csv.Error as exc:
        raise ValueError(f"invalid p matrix CSV: {exc}") from exc
    return np.asarray(rows, dtype=float)
