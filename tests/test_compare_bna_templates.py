"""Synthetic tests for ``scripts/compare_bna_templates.py``.

No real atlas, coordinate or template file is read: every image, hierarchy
table, coordinate table and transform is built here and written to ``tmp_path``.
SimpleITK is exercised for real (a synthetic non-identity translation written
with ``sitk.WriteTransform`` and read back with ``sitk.ReadTransform``); the
module is skipped when SimpleITK is not importable.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sitk = pytest.importorskip("SimpleITK")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "compare_bna_templates.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("compare_bna_templates", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load_script()

REGIONS = pd.DataFrame(
    {
        "roi_id": [1, 2, 3, 4],
        "name": ["A_L", "A_R", "B_R", "C_R"],
        "hemisphere": ["L", "R", "R", "R"],
        "gyrus": ["gA", "gA", "gB", "gC"],
        "lobe": ["lA", "lA", "lB", "lC"],
        "structure": ["cortex"] * 4,
        "yeo7": ["Y1", "Y1", "Y2", "Y3"],
        "yeo17": ["Y1", "Y1", "Y2", "Y3"],
        "description": ["d1", "d2", "d3", "d4"],
    }
).set_index("roi_id")

SRC_SHAPE = (10, 10, 10)
SRC_AFFINE = np.array([[1.0, 0, 0, -5], [0, 1.0, 0, -5], [0, 0, 1.0, -5], [0, 0, 0, 1]])
TGT_SHAPE = (12, 12, 12)
TGT_AFFINE = np.array([[1.0, 0, 0, -6], [0, 1.0, 0, -6], [0, 0, 1.0, -6], [0, 0, 0, 1]])


# ----------------------------------------------------------------------
# Synthetic ITK inputs
# ----------------------------------------------------------------------
def _sitk_from_ras(array_xyz, affine_ras):
    """Build an ITK image whose RAS affine is ``affine_ras`` (test-side helper)."""
    lps = np.asarray(affine_ras, dtype=float).copy()
    lps[:2, :] *= -1.0
    spacing = np.linalg.norm(lps[:3, :3], axis=0)
    direction = lps[:3, :3] / spacing
    image = sitk.GetImageFromArray(np.transpose(np.asarray(array_xyz), (2, 1, 0)).astype(np.uint16))
    image.SetSpacing(tuple(float(v) for v in spacing))
    image.SetOrigin(tuple(float(v) for v in lps[:3, 3]))
    image.SetDirection(tuple(float(v) for v in direction.ravel()))
    return image


def _label_by_x(affine, shape, shift=0.0):
    """Labels 1 / 3 / 4 in three x bands (all voxels labelled)."""
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
    world = np.c_[grid, np.ones(len(grid))] @ np.asarray(affine, float).T[:, :3]
    x = world[:, 0] - shift
    lab = np.where(x < -1, 1, np.where(x < 1, 3, 4))
    return lab.reshape(shape).astype(np.int64)


def _itk_oracle(source, target, transform, source_xyz):
    """Expected labels on the target grid, computed with ITK's own point mapping."""
    expected = np.zeros(mod.labels_xyz(target).shape, dtype=np.int64)
    src_shape = source.GetSize()
    for idx in np.indices(expected.shape).reshape(3, -1).T:
        point = target.TransformIndexToPhysicalPoint(tuple(int(v) for v in idx))
        mapped = transform.TransformPoint(point)
        try:
            s_idx = source.TransformPhysicalPointToIndex(mapped)
        except RuntimeError:
            continue
        if all(0 <= s_idx[d] < src_shape[d] for d in range(3)):
            expected[tuple(idx)] = source_xyz[s_idx]
    return expected


def _coords(rows, ids):
    """Coordinate table in input order; ``ids`` are kept as strings."""
    return pd.DataFrame(
        [{"roi_index": i, "roi_id": str(rid), "x": x, "y": y, "z": z, "radius_mm": r}
         for i, (rid, (x, y, z, r)) in enumerate(zip(ids, rows, strict=True))]
    )


def _write_inputs(tmp_path, shift=(2.0, 0.0, 0.0)):
    source_xyz = _label_by_x(SRC_AFFINE, SRC_SHAPE)
    source = _sitk_from_ras(source_xyz, SRC_AFFINE)
    target = _sitk_from_ras(np.zeros(TGT_SHAPE, dtype=np.uint16), TGT_AFFINE)
    labels_path = tmp_path / "labels.nii.gz"
    target_path = tmp_path / "target.nii.gz"
    transform_path = tmp_path / "xfm.tfm"
    sitk.WriteImage(source, str(labels_path))
    sitk.WriteImage(target, str(target_path))
    sitk.WriteTransform(sitk.TranslationTransform(3, tuple(float(v) for v in shift)),
                        str(transform_path))
    return labels_path, target_path, transform_path, source_xyz


# ----------------------------------------------------------------------
# Local inputs and geometry
# ----------------------------------------------------------------------
def test_local_path_rejects_urls_and_missing_files(tmp_path):
    with pytest.raises(ValueError):
        mod.local_path("https://example.org/x.h5", "--transform")
    with pytest.raises(FileNotFoundError):
        mod.local_path(tmp_path / "nope.nii.gz", "--labels")
    real = tmp_path / "file.txt"
    real.write_text("x")
    assert mod.local_path(real, "--labels") == real


def test_coordinates_keep_string_ids_order_and_radii(tmp_path):
    path = tmp_path / "coords.csv"
    pd.DataFrame({
        "roi_id": ["106", "11", "12"],
        "x": [1.0, 2.0, 3.0], "y": [0.0, 0.0, 0.0], "z": [0.0, 0.0, 0.0],
        "radius_mm": [5.0, 4.0, 6.0],
    }).to_csv(path, index=False)
    table = mod.load_coordinates(path, expect_rois=3)
    assert table["roi_id"].tolist() == ["106", "11", "12"]
    assert table["roi_id"].dtype == object
    assert table["radius_mm"].tolist() == [5.0, 4.0, 6.0]
    assert table["roi_index"].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="expected 57"):
        mod.load_coordinates(path)
    no_radius = tmp_path / "plain.csv"
    pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]}).to_csv(no_radius, index=False)
    with pytest.raises(ValueError, match="radius_mm"):
        mod.load_coordinates(no_radius, expect_rois=1)


def test_regions_lookup_requires_the_rule_columns(tmp_path):
    path = tmp_path / "regions.csv"
    REGIONS.reset_index().to_csv(path, index=False)
    regions = mod.load_regions(path)
    assert list(regions.index) == [1, 2, 3, 4]
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"roi_id": [1], "name": ["A"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="hierarchy table needs columns"):
        mod.load_regions(bad)


def test_ras_affine_round_trips_and_arrays_are_xyz():
    array = _label_by_x(TGT_AFFINE, TGT_SHAPE)
    image = _sitk_from_ras(array, TGT_AFFINE)
    assert np.allclose(mod.ras_affine(image), TGT_AFFINE)
    assert np.array_equal(mod.labels_xyz(image), array)
    for idx in ((0, 0, 0), (3, 4, 5), (11, 11, 11)):
        point = image.TransformIndexToPhysicalPoint(idx)
        world = mod.ras_affine(image) @ np.r_[idx, 1.0]
        assert np.allclose(world[:3], (-point[0], -point[1], point[2]))
    assert mod.geometry(image)["size"] == list(TGT_SHAPE)


# ----------------------------------------------------------------------
# Resampling
# ----------------------------------------------------------------------
def test_identity_resample_keeps_physical_coordinates(tmp_path):
    labels_path, target_path, _, source_xyz = _write_inputs(tmp_path)
    source = mod.read_image(labels_path)
    target = mod.read_image(target_path)
    out = mod.resample_to_target(source, target, mod.identity_transform())
    assert out.GetSize() == target.GetSize()
    assert out.GetPixelID() == sitk.sitkUInt16
    volume = mod.labels_xyz(out)
    assert volume.shape == TGT_SHAPE
    assert np.array_equal(volume, _itk_oracle(source, target, mod.identity_transform(), source_xyz))
    # target voxel (i, j, k) is world (i - 6, ...) = source voxel (i - 1, ...)
    assert volume[6, 6, 6] == source_xyz[5, 5, 5]
    assert volume[0, 6, 6] == 0  # outside the source field of view
    assert set(np.unique(volume)) <= set(np.unique(source_xyz)) | {0}


def test_warped_resample_with_nonidentity_translation(tmp_path):
    labels_path, target_path, transform_path, source_xyz = _write_inputs(tmp_path, shift=(2.0, 0.0, 0.0))
    source = mod.read_image(labels_path)
    target = mod.read_image(target_path)
    transform = mod.read_transform(transform_path)
    identity_volume = mod.labels_xyz(
        mod.resample_to_target(source, target, mod.identity_transform()))
    warped_image = mod.resample_to_target(source, target, transform)
    warped = mod.labels_xyz(warped_image)
    assert warped.shape == TGT_SHAPE
    assert warped_image.GetPixelID() == sitk.sitkUInt16
    assert np.array_equal(warped, _itk_oracle(source, target, transform, source_xyz))
    assert not np.array_equal(warped, identity_volume)  # the transform is not the identity
    assert set(np.unique(warped)) <= set(np.unique(source_xyz)) | {0}
    qc = mod.label_qc(identity_volume, warped)
    assert qc["n_label_changed"] > 0
    assert 0 < qc["label_changed_fraction_of_both"] <= 1
    assert qc["top_changed_pairs"]


def test_verify_labels_rejects_stray_labels_and_wrong_shape(tmp_path):
    _, target_path, _, source_xyz = _write_inputs(tmp_path)
    target = mod.read_image(target_path)
    good = np.zeros(TGT_SHAPE, dtype=np.int64)
    good[0, 0, 0] = 1
    report = mod.verify_labels(good, source_xyz, target, REGIONS, "identity")
    assert report["matches_target_grid"] and report["labels_subset_of_source"]
    assert report["labels_in_hierarchy"] and report["n_labels"] == 1
    stray = good.copy()
    stray[1, 1, 1] = 9
    with pytest.raises(ValueError, match="absent from the source image"):
        mod.verify_labels(stray, source_xyz, target, REGIONS, "warped")
    with pytest.raises(ValueError, match="does not match the target grid"):
        mod.verify_labels(good[:3], source_xyz, target, REGIONS, "warped")
    with pytest.raises(ValueError, match="missing from the hierarchy"):
        mod.verify_labels(np.full(TGT_SHAPE, 7, dtype=np.int64), np.full(SRC_SHAPE, 7, np.int64),
                          target, REGIONS, "warped")


# ----------------------------------------------------------------------
# Annotation and comparison
# ----------------------------------------------------------------------
def test_annotation_matches_external_ambiguity_rule():
    volume = _label_by_x(TGT_AFFINE, TGT_SHAPE)
    coords = _coords([(-4.0, 0.0, 0.0, 1.5), (0.0, 0.0, 0.0, 3.0)], ids=["a", "b"])
    table = mod.annotate_on_grid(volume, TGT_AFFINE, coords, REGIONS)
    assert table["roi_id"].tolist() == ["a", "b"]
    assert table.loc[0, "level"] == "subregion"
    assert table.loc[0, "assigned"] == "A_L"
    assert table.loc[0, "bna_id"] == 1
    assert table.loc[0, "coverage"] == pytest.approx(1.0)
    assert not table.loc[0, "ambiguous"] and not table.loc[0, "unassigned"]
    assert table.loc[1, "level"] == "mixed"
    assert table.loc[1, "ambiguous"] and not table.loc[1, "unassigned"]
    # external.py: ambiguous is level != "subregion" for every row
    assert (table["ambiguous"] == (table["level"] != "subregion")).all()


def test_unassigned_is_counted_separately_and_still_ambiguous():
    volume = np.zeros(TGT_SHAPE, dtype=np.int64)
    volume[0:2] = 1
    coords = _coords([(3.0, 3.0, 3.0, 1.5), (-5.0, -5.0, -5.0, 1.0)], ids=["bg", "in"])
    table = mod.annotate_on_grid(volume, TGT_AFFINE, coords, REGIONS)
    assert table.loc[0, "level"] == "unassigned"
    assert table.loc[0, "unassigned"] and table.loc[0, "ambiguous"]
    assert pd.isna(table.loc[0, "bna_id"]) and table.loc[0, "dominant_id"] == 0
    assert table.loc[0, "coverage"] == 0.0
    assert "mostly unlabelled" in table.loc[0, "flags"]
    assert table.loc[1, "coverage"] > 0.5
    assert not table.loc[1, "unassigned"] and not table.loc[1, "ambiguous"]


def test_compare_scenarios_reports_changes_on_identical_support(tmp_path):
    labels_path, target_path, transform_path, _ = _write_inputs(tmp_path, shift=(2.0, 0.0, 0.0))
    source = mod.read_image(labels_path)
    target = mod.read_image(target_path)
    identity_volume = mod.labels_xyz(mod.resample_to_target(source, target, mod.identity_transform()))
    warped_volume = mod.labels_xyz(
        mod.resample_to_target(source, target, mod.read_transform(transform_path)))
    coords = _coords([(-4.0, 0.0, 0.0, 2.0), (0.0, 0.0, 0.0, 2.0),
                      (4.0, 0.0, 0.0, 2.0)], ids=["r1", "r2", "r3"])
    identity = mod.annotate_on_grid(identity_volume, mod.ras_affine(target), coords, REGIONS)
    warped = mod.annotate_on_grid(warped_volume, mod.ras_affine(target), coords, REGIONS)
    comparison, aggregate = mod.compare_scenarios(identity, warped)
    assert aggregate["n_rois"] == 3
    assert aggregate["n_id_changed"] >= 1
    assert aggregate["n_level_changed"] >= 1
    assert aggregate["n_support_changed"] == 0
    assert comparison["n_voxels_identity"].tolist() == comparison["n_voxels_warped"].tolist()
    assert comparison["roi_id"].tolist() == ["r1", "r2", "r3"]
    assert comparison["id_changed"].any()
    assert aggregate["changed_rois"]
    with pytest.raises(ValueError):
        mod.compare_scenarios(identity, warped.iloc[:1])


# ----------------------------------------------------------------------
# CLI and static guarantees
# ----------------------------------------------------------------------
def test_cli_writes_report(tmp_path, capsys):
    labels_path, target_path, transform_path, _ = _write_inputs(tmp_path, shift=(2.0, 0.0, 0.0))
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({
        "roi_id": [str(100 + i) for i in range(57)],
        "x": rng.uniform(-3, 3, 57), "y": rng.uniform(-3, 3, 57), "z": rng.uniform(-3, 3, 57),
        "radius_mm": np.full(57, 2.0),
    })
    coords_path = tmp_path / "coordinates.csv"
    rows.to_csv(coords_path, index=False)
    regions_path = tmp_path / "regions.csv"
    REGIONS.reset_index().to_csv(regions_path, index=False)
    out_dir = tmp_path / "out"
    code = mod.main([
        "--coordinates", str(coords_path), "--labels", str(labels_path),
        "--target", str(target_path), "--transform", str(transform_path),
        "--regions-csv", str(regions_path), "--out-dir", str(out_dir),
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "identity vs warped" in printed and "caveats:" in printed
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["aggregate"]["n_rois"] == 57
    assert summary["aggregate"]["n_support_changed"] == 0
    assert set(summary["inputs"]) == {"coordinates", "labels", "target", "transform", "regions_csv"}
    assert all(len(v["sha256"]) == 64 for v in summary["inputs"].values())
    assert summary["inputs"]["transform"]["name"]
    assert summary["verification"]["identity"]["matches_target_grid"]
    assert summary["verification"]["warped"]["labels_subset_of_source"]
    assert summary["verification"]["hierarchy_rows"] == 4
    assert summary["label_qc"]["n_target_voxels"] == int(np.prod(TGT_SHAPE))
    table = pd.read_csv(out_dir / "roi_comparison.csv", dtype={"roi_id": str})
    assert len(table) == 57
    assert table["roi_id"].tolist() == rows["roi_id"].tolist()
    for column in ("bna_id_identity", "bna_id_warped", "level_identity", "level_warped",
                   "coverage_identity", "coverage_warped", "ambiguous_identity",
                   "unassigned_warped", "id_changed", "dominant_tie_warped"):
        assert column in table.columns


def test_script_imports_no_network_modules():
    tree = ast.parse(SCRIPT.read_text())
    imported = set()
    for node in tree.body:  # module level only: SimpleITK is imported inside functions
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"urllib", "requests", "http", "socket", "templateflow", "httpx"}
    assert "SimpleITK" not in imported  # imported lazily inside functions
