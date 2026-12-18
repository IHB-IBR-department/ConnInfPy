"""Offline sensitivity scenario: BNA-246 label sampling with and without a template warp.

What this is
------------
A *scenario*, not a validation. The local BNA-246 1 mm label image is treated
as if it lived in ``MNI152NLin6Asym`` (a provisional assumption: the file
header does not name a template version), and the same coordinate spheres are
annotated twice on one and the same target grid (``MNI152NLin2009cAsym`` 1 mm
by default):

* ``identity`` -- ``SimpleITK.Resample`` of the source labels onto the target
  grid with an identity transform, i.e. physical coordinates are kept and only
  nearest-neighbour sampling happens (what the current approximate lookup does
  when coordinates are declared in another MNI variant);
* ``warped`` -- the same resampling with the local TemplateFlow *forward* image
  composite (``tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5``),
  which in ITK is a **target-to-source pull transform in physical LPS space**.

Both scenarios use ``sitk.Resample(source, target, transform,
sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)``. Images are read with
``sitk.ReadImage`` on their native grids; nothing derived from a RAS affine is
fed into ITK. Arrays are converted from ITK's ``z, y, x`` order to ``x, y, z``
for the ConnInfPy side, and the target grid's ITK geometry is converted once
from LPS to a RAS affine for :mod:`conninfpy.interpret.annotate`.

Support, radii, ROI order, ROI ids and the annotation rules are held fixed:
both scenarios call :func:`conninfpy.interpret.annotate.annotate_rois` with its
default thresholds on a reference whose label image is that scenario's label
volume on the target grid. Only the labels differ.

Limits
------
* Agreement between the scenarios does not validate the source template
  identity and says nothing about connectivity estimates.
* Nearest-neighbour label interpolation only; labels are never blended.
* Probabilistic membership maps and BrainMap profiles are not used: they are
  not warped here, so ``profile_status`` reads ``profiles unavailable``.
* Everything is read from local paths. Nothing is downloaded, installed,
  distributed or written outside ``--out-dir``.

CLI (all paths local)::

    python scripts/compare_bna_templates.py \\
        --coordinates ~/conninfpy_data/walkthrough/visualization/coordinates.csv \\
        --labels ~/conninfpy_data/atlases/BN_Atlas_246_1mm.nii.gz \\
        --target <MNI152NLin2009cAsym 1 mm reference image> \\
        --transform <tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5> \\
        --out-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_SPACE = "MNI152NLin2009cAsym"
DEFAULT_EXPECT_ROIS = 57

SCENARIO_CAVEATS = (
    "Scenario only: the source template of the BNA label image is a provisional "
    "assumption (MNI152NLin6Asym), not verified from the files.",
    "The coordinate spheres are the illustrative stand-ins of the walkthrough "
    "fixture (per-row radii unchanged); their original extraction template is unverified.",
    "Both scenarios are annotated on the same target grid with the same support, "
    "radii, ROI order, ROI ids and ConnInfPy annotation defaults; only label "
    "sampling differs.",
    "Nearest-neighbour label interpolation only; no registration of the "
    "coordinate spheres themselves.",
    "The TemplateFlow forward image composite is used as an ITK target-to-source "
    "pull transform in physical LPS space; its direction is taken as given, not verified.",
    "Agreement between identity and warped sampling does not validate template "
    "identity and implies nothing about connectivity estimates.",
    "Probabilistic membership maps and BrainMap profiles are excluded (not warped).",
    "Nothing here authorises redistribution of atlas data or derived labels.",
)

REQUIRED_REGION_COLUMNS = ("name", "hemisphere", "gyrus", "lobe", "structure",
                           "yeo7", "yeo17", "description")


# ----------------------------------------------------------------------
# Local inputs
# ----------------------------------------------------------------------
def local_path(value: Any, what: str) -> Path:
    """Resolve a CLI path that must be an existing local file (never a URL)."""
    text = str(value)
    if "://" in text:
        raise ValueError(f"{what} must be a local path, not a URL: {text!r}")
    path = Path(text).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found (local files only): {path}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_coordinates(path: Path, *, expect_rois: int = DEFAULT_EXPECT_ROIS) -> pd.DataFrame:
    """Read the ROI coordinate table in input order.

    ``roi_id`` is kept as a string (it is an identifier, not a quantity) and the
    per-row ``radius_mm`` is used unchanged.
    """
    table = pd.read_csv(path, dtype={"roi_id": str})
    missing = [c for c in ("x", "y", "z") if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: coordinate table needs columns {missing}")
    if "radius_mm" not in table.columns:
        raise ValueError(f"{path}: coordinate table needs a radius_mm column (radii are used unchanged)")
    if expect_rois and len(table) != expect_rois:
        raise ValueError(f"{path}: expected {expect_rois} coordinate spheres, got {len(table)}")
    coords = table[["x", "y", "z"]].to_numpy(dtype=np.float64)
    radii = table["radius_mm"].to_numpy(dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError(f"{path}: coordinates must be finite")
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError(f"{path}: radius_mm must be positive and finite")
    if "roi_id" in table.columns:
        ids = table["roi_id"].astype(str)
    elif "roi_name" in table.columns:
        ids = table["roi_name"].astype(str)
    else:
        ids = pd.Series([f"ROI_{i + 1:03d}" for i in range(len(table))])
    if ids.duplicated().any():
        raise ValueError(f"{path}: roi ids must be unique")
    return pd.DataFrame({
        "roi_index": np.arange(len(table)),
        "roi_id": ids.to_numpy(),
        "x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2],
        "radius_mm": radii,
    })


def load_regions(path: Optional[Path] = None) -> Any:
    """BNA hierarchy table indexed by ``roi_id``.

    With no path the ConnInfPy lookup is used; it reads the SHA-256-verified
    local cache and raises with instructions instead of downloading.
    """
    if path is not None:
        regions = pd.read_csv(path).set_index("roi_id")
    else:
        from conninfpy.atlas.resources import read_bna_hierarchy

        regions = read_bna_hierarchy()
    missing = [c for c in REQUIRED_REGION_COLUMNS if c not in regions.columns]
    if missing:
        raise ValueError(f"hierarchy table needs columns {missing}")
    return regions


# ----------------------------------------------------------------------
# SimpleITK (lazy import), native grids, no RAS into ITK
# ----------------------------------------------------------------------
def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "SimpleITK is required by this script and is not importable "
            f"({exc}). No install is attempted; make it importable (PYTHONPATH) and rerun."
        ) from exc
    return sitk


def read_image(path: Path) -> Any:
    """Read an image on its native grid with ``sitk.ReadImage``."""
    return _sitk().ReadImage(str(path))


def read_transform(path: Path) -> Any:
    return _sitk().ReadTransform(str(path))


def identity_transform() -> Any:
    sitk = _sitk()
    return sitk.Transform(3, sitk.sitkIdentity)


def resample_to_target(source: Any, target: Any, transform: Any) -> Any:
    """Nearest-neighbour resampling of ``source`` onto ``target``'s grid."""
    sitk = _sitk()
    return sitk.Resample(source, target, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)


def labels_xyz(image: Any) -> np.ndarray:
    """Integer label array in ``x, y, z`` order (ITK arrays are ``z, y, x``)."""
    sitk = _sitk()
    array = np.asarray(sitk.GetArrayFromImage(image))
    if array.ndim != 3:
        raise ValueError(f"expected a 3-D label image, got shape {array.shape}")
    if not np.allclose(array, np.rint(array)):
        raise ValueError("label image must hold integer values")
    return np.transpose(np.rint(array).astype(np.int64), (2, 1, 0))


def geometry(image: Any) -> dict[str, Any]:
    return {
        "size": [int(s) for s in image.GetSize()],
        "origin_lps": [float(v) for v in image.GetOrigin()],
        "spacing": [float(v) for v in image.GetSpacing()],
        "direction_lps": [float(v) for v in image.GetDirection()],
    }


def ras_affine(image: Any) -> np.ndarray:
    """Voxel-to-RAS affine of an ITK image (ITK physical space is LPS)."""
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = direction @ np.diag(np.asarray(image.GetSpacing(), dtype=np.float64))
    affine[:3, 3] = np.asarray(image.GetOrigin(), dtype=np.float64)
    affine[:2, :] *= -1.0  # LPS -> RAS: negate the x and y rows
    return affine


def verify_labels(volume: np.ndarray, source_labels: np.ndarray, target: Any,
                  regions: Any, what: str) -> dict[str, Any]:
    """Shape, label-integrity and hierarchy checks of a resampled label volume."""
    size = tuple(int(s) for s in target.GetSize())
    if volume.shape != size:
        raise ValueError(f"{what}: label volume shape {volume.shape} does not match the "
                         f"target grid {size}")
    values = np.unique(volume)
    source_values = np.unique(source_labels)
    stray = np.setdiff1d(values, np.r_[source_values, 0])
    if stray.size:
        raise ValueError(f"{what}: labels absent from the source image: {stray[:10].tolist()}")
    labelled = values[values > 0]
    index = np.asarray(regions.index, dtype=np.int64)
    unknown = np.setdiff1d(labelled, index)
    if unknown.size:
        raise ValueError(f"{what}: labels missing from the hierarchy table: {unknown[:10].tolist()}")
    return {
        "shape": list(volume.shape),
        "matches_target_grid": True,
        "labels_subset_of_source": True,
        "labels_in_hierarchy": True,
        "n_labelled": int((volume > 0).sum()),
        "n_labels": int(labelled.size),
    }


def label_qc(identity: np.ndarray, warped: np.ndarray) -> dict[str, Any]:
    """Aggregate agreement of the two label volumes on the shared target grid."""
    if identity.shape != warped.shape:
        raise ValueError("identity and warped label volumes must share the target grid")
    id_lab = identity > 0
    wa_lab = warped > 0
    both = id_lab & wa_lab
    changed = both & (identity != warped)
    out = {
        "n_target_voxels": int(identity.size),
        "n_labelled_identity": int(id_lab.sum()),
        "n_labelled_warped": int(wa_lab.sum()),
        "n_labelled_both": int(both.sum()),
        "n_label_changed": int(changed.sum()),
        "label_changed_fraction_of_both": (float(changed.sum() / both.sum()) if both.any() else 0.0),
        "n_lost_in_warp": int((id_lab & ~wa_lab).sum()),
        "n_gained_in_warp": int((~id_lab & wa_lab).sum()),
        "n_labels_identity": int(np.unique(identity[id_lab]).size),
        "n_labels_warped": int(np.unique(warped[wa_lab]).size),
    }
    if changed.any():
        pairs = (pd.DataFrame({"identity": identity[changed], "warped": warped[changed]})
                 .groupby(["identity", "warped"]).size().rename("n").reset_index()
                 .sort_values("n", ascending=False).head(10))
        out["top_changed_pairs"] = [
            {"identity": int(a), "warped": int(b), "n_voxels": int(n)}
            for a, b, n in zip(pairs["identity"], pairs["warped"], pairs["n"], strict=True)
        ]
    return out


# ----------------------------------------------------------------------
# Annotation with the existing ConnInfPy rules
# ----------------------------------------------------------------------
def build_reference(labels: np.ndarray, affine: np.ndarray, regions: Any,
                    provenance: Optional[dict[str, Any]] = None) -> Any:
    """A BrainnetomeReference whose label image is ``labels`` on the target grid.

    Profiles and probabilistic maps are deliberately left out (they are not
    warped here); only the hierarchy table and the label volume are carried.
    """
    import nibabel as nib

    from conninfpy.atlas.brainnetome import BrainnetomeReference

    image = nib.Nifti1Image(labels.astype(np.uint8), np.asarray(affine, float))
    return BrainnetomeReference(
        regions=regions,
        label_image=image,
        data_dir=None,
        profiles=None,
        provenance=dict(provenance or {}),
    )


def annotate_on_grid(labels: np.ndarray, affine: np.ndarray, coords: pd.DataFrame,
                     regions: Any, *, space: str = DEFAULT_SPACE) -> pd.DataFrame:
    """Annotate the coordinate spheres exactly as ``external.py`` does for spheres.

    ``ambiguous`` follows ``conninfpy/plot/external.py`` (``level != "subregion"``,
    which includes ``unassigned``); ``unassigned`` is reported separately.
    """
    from conninfpy.interpret.annotate import annotate_rois

    ref = build_reference(labels, affine, regions)
    rois = annotate_rois(
        coords[["x", "y", "z"]].to_numpy(float),
        reference=ref,
        names=coords["roi_id"].tolist(),
        space=space,
        support="sphere",
        radius_mm=coords["radius_mm"].to_numpy(float).tolist(),
    )
    info = rois.table.reset_index(drop=True)
    weights = np.asarray(rois.weights, dtype=float)
    assigned = (info["level"] != "unassigned").to_numpy() & (weights.sum(axis=1) > 0)
    out = pd.DataFrame({
        "roi_index": coords["roi_index"].to_numpy(),
        "roi_id": coords["roi_id"].to_numpy(),
        "x": info["x"], "y": info["y"], "z": info["z"],
        "radius_mm": info["radius_mm"],
        "n_voxels": info["n_voxels"],
        "coverage": info["coverage"],
        "level": info["level"],
        "assigned": info["assigned"].fillna("unassigned"),
        "region": info["region"],
        "region_purity": info["region_purity"],
        "bna_id": pd.Series([int(np.argmax(w)) + 1 if ok else None
                             for w, ok in zip(weights, assigned, strict=True)], dtype=object),
        "dominant_id": [int(np.argmax(w)) + 1 if w.sum() > 0 else 0 for w in weights],
        "dominant_share": [float(w.max()) if w.sum() > 0 else 0.0 for w in weights],
        "dominant_tie": [bool(w.sum() > 0 and (w == w.max()).sum() > 1) for w in weights],
        "hemisphere": info["hemisphere"],
        "structure": info["structure"],
        "ambiguous": (info["level"] != "subregion").to_numpy(),
        "unassigned": (info["level"] == "unassigned").to_numpy(),
        "regions": info["regions"],
        "flags": info["flags"],
    })
    return out


def compare_scenarios(identity: pd.DataFrame, warped: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-ROI comparison table and aggregate counts of the two scenarios."""
    if len(identity) != len(warped):
        raise ValueError("scenarios must describe the same ROIs")
    if not (identity["roi_id"].to_numpy() == warped["roi_id"].to_numpy()).all():
        raise ValueError("scenarios must describe the same ROIs in the same order")
    out = pd.DataFrame({
        "roi_index": identity["roi_index"].to_numpy(),
        "roi_id": identity["roi_id"].to_numpy(),
        "x": identity["x"].to_numpy(), "y": identity["y"].to_numpy(), "z": identity["z"].to_numpy(),
        "radius_mm": identity["radius_mm"].to_numpy(),
        "n_voxels_identity": identity["n_voxels"].to_numpy(),
        "n_voxels_warped": warped["n_voxels"].to_numpy(),
        "bna_id_identity": identity["bna_id"].to_numpy(),
        "bna_id_warped": warped["bna_id"].to_numpy(),
        "dominant_id_identity": identity["dominant_id"].to_numpy(),
        "dominant_id_warped": warped["dominant_id"].to_numpy(),
        "dominant_share_identity": identity["dominant_share"].to_numpy(),
        "dominant_share_warped": warped["dominant_share"].to_numpy(),
        "dominant_tie_identity": identity["dominant_tie"].to_numpy(),
        "dominant_tie_warped": warped["dominant_tie"].to_numpy(),
        "level_identity": identity["level"].to_numpy(),
        "level_warped": warped["level"].to_numpy(),
        "assigned_identity": identity["assigned"].to_numpy(),
        "assigned_warped": warped["assigned"].to_numpy(),
        "coverage_identity": identity["coverage"].to_numpy(),
        "coverage_warped": warped["coverage"].to_numpy(),
        "ambiguous_identity": identity["ambiguous"].to_numpy(),
        "ambiguous_warped": warped["ambiguous"].to_numpy(),
        "unassigned_identity": identity["unassigned"].to_numpy(),
        "unassigned_warped": warped["unassigned"].to_numpy(),
    })
    def _id_key(values):
        return np.array([-1 if pd.isna(v) else int(v) for v in values], dtype=np.int64)

    out["id_changed"] = _id_key(out["bna_id_identity"]) != _id_key(out["bna_id_warped"])
    out["level_changed"] = out["level_identity"] != out["level_warped"]
    out["assigned_changed"] = out["assigned_identity"] != out["assigned_warped"]
    out["coverage_delta"] = out["coverage_warped"] - out["coverage_identity"]
    out["ambiguous_changed"] = out["ambiguous_identity"] != out["ambiguous_warped"]
    out["unassigned_changed"] = out["unassigned_identity"] != out["unassigned_warped"]
    out["support_changed"] = out["n_voxels_identity"] != out["n_voxels_warped"]

    delta = out["coverage_delta"].to_numpy(float)
    changed_mask = (out["id_changed"] | out["level_changed"] | out["assigned_changed"]
                    | out["ambiguous_changed"] | out["unassigned_changed"]
                    | (out["coverage_delta"].abs() > 1e-9))
    aggregate = {
        "n_rois": int(len(out)),
        "n_id_changed": int(out["id_changed"].sum()),
        "n_level_changed": int(out["level_changed"].sum()),
        "n_assigned_changed": int(out["assigned_changed"].sum()),
        "n_support_changed": int(out["support_changed"].sum()),
        "n_ambiguous_identity": int(out["ambiguous_identity"].sum()),
        "n_ambiguous_warped": int(out["ambiguous_warped"].sum()),
        "n_ambiguous_changed": int(out["ambiguous_changed"].sum()),
        "n_unassigned_identity": int(out["unassigned_identity"].sum()),
        "n_unassigned_warped": int(out["unassigned_warped"].sum()),
        "n_unassigned_changed": int(out["unassigned_changed"].sum()),
        "n_became_unassigned": int((~out["unassigned_identity"] & out["unassigned_warped"]).sum()),
        "n_became_assigned": int((out["unassigned_identity"] & ~out["unassigned_warped"]).sum()),
        "n_became_ambiguous": int((~out["ambiguous_identity"] & out["ambiguous_warped"]).sum()),
        "n_became_unambiguous": int((out["ambiguous_identity"] & ~out["ambiguous_warped"]).sum()),
        "coverage_mean_identity": float(out["coverage_identity"].mean()),
        "coverage_mean_warped": float(out["coverage_warped"].mean()),
        "coverage_abs_delta_mean": float(np.abs(delta).mean()),
        "coverage_abs_delta_median": float(np.median(np.abs(delta))),
        "coverage_abs_delta_max": float(np.abs(delta).max()),
        "changed_rois": out.loc[changed_mask, "roi_id"].tolist(),
    }
    return out, aggregate


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coordinates", required=True, help="local CSV with roi_id, x, y, z, radius_mm")
    parser.add_argument("--labels", required=True, help="local BNA label image (source grid)")
    parser.add_argument("--target", required=True, help="local target reference image defining the grid")
    parser.add_argument("--transform", required=True,
                        help="local TemplateFlow forward image composite (ITK target-to-source pull)")
    parser.add_argument("--regions-csv", help="local BNA hierarchy CSV (default: ConnInfPy local lookup)")
    parser.add_argument("--space", default=DEFAULT_SPACE, help="declared template of the coordinates")
    parser.add_argument("--expect-rois", type=int, default=DEFAULT_EXPECT_ROIS,
                        help="required number of coordinate spheres (0 disables the check)")
    parser.add_argument("--out-dir", help="local directory for roi_comparison.csv and summary.json")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    coords_path = local_path(args.coordinates, "--coordinates")
    labels_path = local_path(args.labels, "--labels")
    target_path = local_path(args.target, "--target")
    transform_path = local_path(args.transform, "--transform")
    regions_path = local_path(args.regions_csv, "--regions-csv") if args.regions_csv else None

    coords = load_coordinates(coords_path, expect_rois=args.expect_rois)
    regions = load_regions(regions_path)
    source = read_image(labels_path)
    target = read_image(target_path)
    transform = read_transform(transform_path)
    source_labels = labels_xyz(source)

    identity_image = resample_to_target(source, target, identity_transform())
    warped_image = resample_to_target(source, target, transform)
    identity_volume = labels_xyz(identity_image)
    warped_volume = labels_xyz(warped_image)
    affine = ras_affine(target)

    inputs = {
        "coordinates": {"path": str(coords_path), "sha256": sha256_file(coords_path),
                        "n_rois": int(len(coords))},
        "labels": {"path": str(labels_path), "sha256": sha256_file(labels_path),
                   **geometry(source)},
        "target": {"path": str(target_path), "sha256": sha256_file(target_path),
                   **geometry(target)},
        "transform": {"path": str(transform_path), "sha256": sha256_file(transform_path),
                      "name": transform.GetName(),
                      "dimension": int(transform.GetDimension())},
    }
    if regions_path is not None:
        inputs["regions_csv"] = {"path": str(regions_path), "sha256": sha256_file(regions_path)}

    identity_table = annotate_on_grid(identity_volume, affine, coords, regions, space=args.space)
    warped_table = annotate_on_grid(warped_volume, affine, coords, regions, space=args.space)
    comparison, aggregate = compare_scenarios(identity_table, warped_table)
    return {
        "space": args.space,
        "settings": {"interpolator": "sitkNearestNeighbor", "label_interpolation": "nearest-neighbour", "output_pixel_type": "sitkUInt16",
                     "transform": "TemplateFlow forward image composite (ITK pull, LPS)",
                     "annotation": "annotate_rois defaults"},
        "inputs": inputs,
        "verification": {
            "source": verify_labels(source_labels, source_labels, source, regions, "source"),
            "identity": verify_labels(identity_volume, source_labels, target, regions, "identity"),
            "warped": verify_labels(warped_volume, source_labels, target, regions, "warped"),
            "hierarchy_rows": int(len(regions)),
        },
        "label_qc": label_qc(identity_volume, warped_volume),
        "aggregate": aggregate,
        "roi_comparison": comparison.to_dict(orient="records"),
        "caveats": list(SCENARIO_CAVEATS),
    }


def format_summary(result: dict[str, Any]) -> str:
    lines = [f"scenario: identity vs warped label sampling on the {result['space']} target grid"]
    for key in ("coordinates", "labels", "target", "transform", "regions_csv"):
        if key in result["inputs"]:
            lines.append(f"input {key}: {result['inputs'][key]['path']} "
                         f"sha256={result['inputs'][key]['sha256'][:16]}...")
    agg = result["aggregate"]
    lines.append(
        "ROIs {n_rois}: BNA id changed {n_id_changed}, level changed {n_level_changed}, "
        "coverage mean {coverage_mean_identity:.4f} -> {coverage_mean_warped:.4f} "
        "(max |delta| {coverage_abs_delta_max:.4f}), support changed {n_support_changed}".format(**agg))
    lines.append(
        "ambiguous {n_ambiguous_identity} -> {n_ambiguous_warped} (changed {n_ambiguous_changed}); "
        "unassigned {n_unassigned_identity} -> {n_unassigned_warped} (changed {n_unassigned_changed})".format(**agg))
    qc = result["label_qc"]
    lines.append(
        f"label QC: labelled {qc['n_labelled_identity']} -> {qc['n_labelled_warped']}, "
        f"changed {qc['n_label_changed']} of {qc['n_labelled_both']} shared voxels")
    lines.append("caveats: " + "; ".join(result["caveats"]))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = run(args)
    if args.out_dir:
        if "://" in str(args.out_dir):
            raise ValueError("--out-dir must be a local directory")
        out_dir = Path(args.out_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result["roi_comparison"]).to_csv(out_dir / "roi_comparison.csv", index=False)
        (out_dir / "summary.json").write_text(json.dumps(result, indent=2, default=str))
    print(format_summary(result))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
