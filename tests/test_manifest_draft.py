from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from conninfpy.app.utils.manifest_draft import (
    apply_review_to_manifest,
    dump_manifest_yaml,
    inspect_study_draft,
    validate_manifest_draft,
)
from conninfpy.loaders.manifest import ManifestLoader


def _matrix(seed: int, n_rois: int = 3, value: float | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    array = np.clip((rng.standard_normal((n_rois, n_rois)) + 0.2) / 2, -0.9, 0.9)
    array = (array + array.T) / 2
    np.fill_diagonal(array, 1.0)
    if value is not None:
        array[0, 1] = array[1, 0] = value
    return array


def _matrix_study(tmp_path: Path, ids: tuple[str, ...] = ("01", "02", "03")) -> Path:
    study = tmp_path / "study"
    study.mkdir()
    for index, subject in enumerate(ids):
        np.save(study / f"sub-{subject}.npy", _matrix(index, value=0.1 * (index + 1)))
    return study


def _ready(inspection, rows=None, **kwargs):
    manifest = apply_review_to_manifest(
        inspection,
        inspection.manifest_dict,
        inspection.pheno_records if rows is None else rows,
        **kwargs,
    )
    manifest["params"]["allow_unlabeled_rois"] = True
    return manifest


def test_matrix_draft_stable_root_round_trip_and_direct_load(tmp_path: Path) -> None:
    study = _matrix_study(tmp_path)
    pd.DataFrame({"participant_id": ["sub-01", "sub-02", "sub-03"], "group": [0, 0, 1]}).to_csv(
        study / "participants.tsv", sep="\t", index=False
    )
    inspection = inspect_study_draft(study)
    assert inspection.ready_for_manifest
    assert inspection.detected_loader == "ConnectivityMatrixLoader"
    assert len(inspection.file_records) == 3
    assert all(row["match"] == "correction" for row in inspection.pheno_records)
    rows = [dict(row) for row in inspection.pheno_records]
    manifest = _ready(inspection, rows)
    assert manifest["paths"]["dir_path"] == "."
    assert manifest["params"]["id_corrections"] == {"01": "sub-01", "02": "sub-02", "03": "sub-03"}

    loader, preview = validate_manifest_draft(manifest, source_root=study)
    assert preview.n_observations == 3
    loaded = loader.load()
    assert loaded.subject_ids == ["sub-01", "sub-02", "sub-03"]
    assert loaded.pheno["group"].tolist() == [0, 0, 1]
    assert loaded.provenance["matching"]["exact_ids"] is True

    manifest_path = study / "manifest.yaml"
    manifest_path.write_text(dump_manifest_yaml(manifest), encoding="utf-8")
    from_disk = ManifestLoader(str(manifest_path)).load()
    np.testing.assert_array_equal(from_disk.data, loaded.data)
    assert from_disk.subject_ids == loaded.subject_ids
    assert yaml.safe_load(manifest_path.read_text(encoding="utf-8")) == manifest


def test_ambiguous_ids_require_review_and_named_exclusions_reach_data(tmp_path: Path) -> None:
    study = _matrix_study(tmp_path)
    pd.DataFrame({"participant_id": ["sub-01", "sub-02", "sub-09"], "group": [0, 0, 1]}).to_csv(
        study / "participants.tsv", sep="\t", index=False
    )
    inspection = inspect_study_draft(study)
    unresolved = inspection.manifest_dict.copy()
    unresolved["params"]["allow_unlabeled_rois"] = True
    with pytest.raises(ValueError, match="Strict ID matching failed"):
        validate_manifest_draft(unresolved, source_root=study)

    rows = [dict(row) for row in inspection.pheno_records]
    rows[2]["include"] = False
    rows[2]["pheno_id"] = ""
    manifest = apply_review_to_manifest(
        inspection, inspection.manifest_dict, rows, exclude_unmatched=True
    )
    manifest["params"]["allow_unlabeled_rois"] = True
    assert manifest["params"]["exclude_files"] == ["sub-03.npy"]
    loader, _ = validate_manifest_draft(manifest, source_root=study)
    loaded = loader.load()
    assert loaded.subject_ids == ["sub-01", "sub-02"]
    assert loaded.data.shape[0] == 2
    assert loaded.provenance["matching"]["n_dropped_unmatched_pheno"] == 1
    np.testing.assert_allclose(loaded.data[1, 0, 1], 0.2)


def test_atlas_order_reorders_metadata_not_matrix_data(tmp_path: Path) -> None:
    study = _matrix_study(tmp_path, ("01",))
    pd.DataFrame({"subject_id": ["01"]}).to_csv(study / "pheno.csv", index=False)
    pd.DataFrame({
        "roi_id": [2, 1, 3],
        "name": ["second", "first", "third"],
        "network": ["B", "A", "C"],
    }).to_csv(study / "atlas.csv", index=False)
    inspection = inspect_study_draft(study, atlas_metadata_path=str(study / "atlas.csv"))
    manifest = apply_review_to_manifest(inspection, inspection.manifest_dict, inspection.pheno_records)
    manifest["params"].update(atlas_order_confirmed=True, atlas_order_ids=[1, 2, 3])
    loaded, _ = validate_manifest_draft(manifest, source_root=study)
    dataset = loaded.load()
    assert dataset.atlas.labels == ["first", "second", "third"]
    assert dataset.atlas.label_ids.tolist() == [1, 2, 3]
    np.testing.assert_array_equal(dataset.data[0], _matrix(0, value=0.1))


def test_stack_review_excludes_slices_and_renames_ids(tmp_path: Path) -> None:
    path = tmp_path / "stack.npy"
    np.save(path, np.stack([_matrix(0), _matrix(1), _matrix(2)]))
    pd.DataFrame({"subject_id": ["a", "b", "c"]}).to_csv(tmp_path / "pheno.csv", index=False)
    inspection = inspect_study_draft(path)
    rows = [dict(row) for row in inspection.pheno_records]
    rows[0]["pheno_id"] = "renamed"
    rows[1]["include"] = False
    manifest = apply_review_to_manifest(inspection, inspection.manifest_dict, rows)
    manifest["params"].update(allow_unlabeled_rois=True, stack_order_confirmed=True)
    dataset, _ = validate_manifest_draft(manifest, source_root=tmp_path)
    loaded = dataset.load()
    assert loaded.subject_ids == ["renamed", "c"]
    assert loaded.data.shape[0] == 2
    assert loaded.provenance["strict_import"]["excluded_observations"] == [1]


def test_fmriprep_and_generic_nifti_inspection_use_headers_and_explicit_pairs(tmp_path: Path) -> None:
    nib = pytest.importorskip("nibabel")
    study = tmp_path / "derivatives"
    func = study / "sub-01" / "func"
    func.mkdir(parents=True)
    bold = func / "sub-01_task-rest_desc-preproc_bold.nii.gz"
    image = nib.Nifti1Image(np.zeros((2, 2, 2, 5), dtype=np.float32), np.eye(4))
    nib.save(image, bold)
    (func / "sub-01_task-rest_desc-confounds_timeseries.tsv").write_text("trans_x\n0\n", encoding="utf-8")
    atlas_path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), np.eye(4)), atlas_path)
    labels = tmp_path / "labels.csv"
    labels.write_text("roi_id,name,network\n1,whole,brain\n", encoding="utf-8")

    inspection = inspect_study_draft(
        study, atlas_image_path=str(atlas_path), atlas_metadata_path=str(labels)
    )
    assert inspection.detected_loader == "FmriprepDerivativesLoader"
    assert inspection.file_records[0]["shape"] == [2, 2, 2, 5]
    assert inspection.file_records[0]["pair"] == "sub-01/func/sub-01_task-rest_desc-confounds_timeseries.tsv"
    review = [{"file": "sub-01/func/sub-01_task-rest_desc-preproc_bold.nii.gz", "data_id": "01", "include": True, "pheno_id": ""}]
    manifest = apply_review_to_manifest(inspection, inspection.manifest_dict, review)
    manifest["params"]["atlas_order_confirmed"] = True
    loader, _ = validate_manifest_draft(manifest, source_root=study)
    assert loader.target_loader.file_pairs[0]["confounds"].endswith("desc-confounds_timeseries.tsv")

    generic = tmp_path / "generic"
    generic.mkdir()
    nib.save(image, generic / "sub-01_bold.nii.gz")
    generic_inspection = inspect_study_draft(
        generic, atlas_image_path=str(atlas_path), atlas_metadata_path=str(labels)
    )
    assert generic_inspection.detected_loader == "NiftiDirectoryLoader"
    assert generic_inspection.file_records[0]["shape"] == [2, 2, 2, 5]


def test_atlas_is_never_inferred_from_region_count(tmp_path: Path) -> None:
    study = _matrix_study(tmp_path, ("01",))
    inspection = inspect_study_draft(study)
    assert inspection.manifest_dict["paths"].get("atlas") is None
    with pytest.raises(ValueError, match="Resolve atlas metadata"):
        validate_manifest_draft(inspection.manifest_dict, source_root=study)


def test_regional_timeseries_review_reaches_loaded_observations(tmp_path: Path) -> None:
    study = tmp_path / "timeseries"
    study.mkdir()
    first = np.arange(12, dtype=float).reshape(6, 2)
    second = first + 100
    np.save(study / "sub-01.npy", first)
    np.save(study / "sub-02.npy", second)
    pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "age": [20, 30]}).to_csv(
        study / "participants.tsv", sep="\t", index=False
    )

    inspection = inspect_study_draft(study)
    assert inspection.detected_loader == "TimeseriesDirectoryLoader"
    rows = [dict(row) for row in inspection.pheno_records]
    rows[1]["include"] = False
    manifest = apply_review_to_manifest(
        inspection, inspection.manifest_dict, rows, exclude_unmatched=True
    )
    manifest["params"]["allow_unlabeled_rois"] = True
    loader, _ = validate_manifest_draft(manifest, source_root=study)
    loaded = loader.load()

    assert loaded.subject_ids == ["sub-01"]
    assert loaded.pheno["age"].tolist() == [20]
    assert loaded.provenance["excluded_files"] == ["sub-02.npy"]
    np.testing.assert_array_equal(loaded.data[0], first)


def test_fmriprep_selected_pair_and_exclusions_reach_load(monkeypatch, tmp_path: Path) -> None:
    nib = pytest.importorskip("nibabel")
    pytest.importorskip("nilearn")
    import conninfpy.loaders.builtins as builtins

    study = tmp_path / "derivatives"
    image = nib.Nifti1Image(np.zeros((2, 2, 2, 4), dtype=np.float32), np.eye(4))
    for subject in ("01", "02"):
        func = study / f"sub-{subject}" / "func"
        func.mkdir(parents=True)
        nib.save(image, func / f"sub-{subject}_task-rest_desc-preproc_bold.nii.gz")
        (func / f"sub-{subject}_task-rest_desc-confounds_timeseries.tsv").write_text(
            "trans_x\n0\n", encoding="utf-8"
        )
    selected = study / "sub-01" / "func" / "sub-01_task-rest_run-2_desc-confounds_timeseries.tsv"
    selected.write_text("trans_x\n1\n", encoding="utf-8")
    atlas_path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), np.eye(4)), atlas_path)
    labels = tmp_path / "labels.csv"
    labels.write_text("roi_id,name,network\n1,whole,brain\n", encoding="utf-8")
    pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "age": [20, 30]}).to_csv(
        study / "participants.tsv", sep="\t", index=False
    )

    inspection = inspect_study_draft(
        study, atlas_image_path=str(atlas_path), atlas_metadata_path=str(labels)
    )
    first_file = inspection.file_records[0]["file"]
    assert len(inspection.file_records[0]["pair_candidates"]) == 2
    rows = [dict(row) for row in inspection.pheno_records]
    rows[1]["include"] = False
    selected_relative = selected.relative_to(study).as_posix()
    manifest = apply_review_to_manifest(
        inspection,
        inspection.manifest_dict,
        rows,
        pair_rows={first_file: selected_relative},
        exclude_unmatched=True,
    )
    manifest["params"].update(atlas_order_confirmed=True, cache_dir=str(tmp_path / "cache"))

    confound_calls = []
    masker_calls = []
    regressors = pd.DataFrame({"trans_x": [0.0, 1.0, 2.0]})

    def fake_confounds(bold, strategy, n_compcor, use_gsr, *, confounds_path=None):
        confound_calls.append((bold, confounds_path))
        return regressors, np.array([0, 1, 2])

    class FakeMasker:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit_transform(self, bold, confounds=None, sample_mask=None):
            masker_calls.append((bold, confounds, sample_mask))
            return np.array([[1.0], [2.0], [3.0]])

    monkeypatch.setattr(builtins, "build_fmriprep_confounds", fake_confounds)
    monkeypatch.setattr("nilearn.maskers.NiftiLabelsMasker", FakeMasker)
    loader, _ = validate_manifest_draft(manifest, source_root=study)
    loaded = loader.load()

    assert confound_calls[0][0].endswith("sub-01_task-rest_desc-preproc_bold.nii.gz")
    assert confound_calls[0][1] == str(selected)
    assert masker_calls[0][1] is regressors
    assert loaded.subject_ids == ["sub-01"]
    assert loaded.pheno["age"].tolist() == [20]
    assert loaded.provenance["excluded_files"] == [
        "sub-02/func/sub-02_task-rest_desc-preproc_bold.nii.gz"
    ]
    np.testing.assert_array_equal(loaded.data, np.array([[[1.0], [2.0], [3.0]]]))


def test_explicit_fmriprep_confounds_read_the_selected_table(tmp_path: Path) -> None:
    pytest.importorskip("nilearn")
    from conninfpy.loaders.builtins import build_fmriprep_confounds

    basic = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
    columns = basic + [f"{name}_derivative1" for name in basic]
    columns += [f"{name}_power2" for name in basic]
    columns += [f"{name}_derivative1_power2" for name in basic]
    frame = pd.DataFrame({name: np.arange(4, dtype=float) + index for index, name in enumerate(columns)})
    selected = tmp_path / "reviewed-confounds.tsv"
    frame.to_csv(selected, sep="\t", index=False)

    regressors, _ = build_fmriprep_confounds(
        str(tmp_path / "not-used-for-pairing.nii.gz"), strategy=1, confounds_path=str(selected)
    )
    np.testing.assert_allclose(regressors["trans_x"], frame["trans_x"] - frame["trans_x"].mean())
    np.testing.assert_allclose(regressors["rot_z_power2"], frame["rot_z_power2"] - frame["rot_z_power2"].mean())
