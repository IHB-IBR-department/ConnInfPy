from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from conninfpy.app.utils.study_catalog import (
    apply_design_widget_values,
    design_widget_values,
    discover_study_catalog,
    prepare_abide_connectivity,
)
from conninfpy.loaders.manifest import ManifestLoader

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py"


@pytest.fixture(autouse=True)
def _mock_builtin_bna(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "bna246.csv"
    ids = list(range(1, 247))
    pd.DataFrame({
        "id": ids,
        "name": [f"BNA_{roi}" for roi in ids],
        "network": [f"Network_{roi % 3}" for roi in ids],
        "x": [float(roi) for roi in ids],
        "y": [float(roi + 1000) for roi in ids],
        "z": [float(roi + 2000) for roi in ids],
        "hemisphere": ["L" if roi % 2 else "R" for roi in ids],
    }).to_csv(path, index=False)
    from conninfpy.atlas import resources

    real_builtin = resources.builtin_atlas_path

    def resolve(token: str):
        return path if token == "bna246.csv" else real_builtin(token)

    monkeypatch.setattr(resources, "builtin_atlas_path", resolve)


def _series(n_time: int, seed: int, n_rois: int = 4, constant: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    time = np.arange(n_time, dtype=float)
    values = rng.normal(size=(n_time, n_rois)) + np.linspace(0.0, 1.0, n_rois) * time[:, None]
    if constant:
        values[:, -1] = 3.0
    return values


def _analysis(data: str, design: dict) -> str:
    return yaml.safe_dump({
        "data": data,
        "design": design,
        "inference": {"method": "tfnbs", "n_permutations": 1000, "rng": 42},
        "output": "output/not-run",
    }, sort_keys=False)


def _write_abide(root: Path, n_subjects: int = 4, constant: bool = False) -> None:
    root.mkdir(parents=True)
    (root / "timeseries").mkdir()
    ids = ["participant-0002", "participant-0001", "participant-0004", "participant-0003"][:n_subjects]
    diagnoses = ["ASD", "HC", "ASD", "HC"][:n_subjects]
    pd.DataFrame({
        "subject_id": ids,
        "diagnosis": diagnoses,
        "age": [20.0 + index for index in range(n_subjects)],
        "sex": [1, 2, 1, 2][:n_subjects],
        "mean_fd": np.linspace(0.1, 0.2, n_subjects),
        "site": ["A", "A", "B", "B"][:n_subjects],
        "complete_case": [True] * n_subjects,
        "covariate_complete": [True] * n_subjects,
    }).to_csv(root / "phenotypes.csv", index=False)
    for index, subject_id in enumerate(ids):
        np.save(
            root / "timeseries" / f"{subject_id}.npy",
            _series(8 + index, 100 + index, n_rois=3, constant=constant and index == 1),
        )
    (root / "manifest.yaml").write_text(yaml.safe_dump({
        "schema_version": 1,
        "name": "ABIDE I PCP CC200 corrected Fisher z",
        "loader": "NumpyLoader",
        "paths": {"data_path": "connectivity_z.npy", "pheno_path": "phenotypes.csv"},
        "params": {"data_kind": "fisher_z", "missing": "drop_subjects"},
        "checks": {"expected_rois": 3},
    }, sort_keys=False), encoding="utf-8")
    (root / "analysis_diagnosis.yaml").write_text(_analysis("manifest.yaml", {
        "type": "two-sample", "group": "diagnosis", "levels": ["HC", "ASD"],
    }), encoding="utf-8")
    (root / "analysis_age.yaml").write_text(_analysis("manifest.yaml", {
        "type": "glm",
        "interest": "age",
        "confounds": ["sex", "mean_fd"],
        "sites": "site",
    }), encoding="utf-8")


def _write_open_close(
    root: Path,
    site: str,
    atlas_token: str,
    *,
    n_rois: int | None = None,
    keep_rois: list[int] | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    ids = ["sub-02", "sub-01"]
    stem = "brainnetome" if atlas_token == "Brainnetome" else "schaefer200"
    n_rois = n_rois or (246 if atlas_token == "Brainnetome" else 200)
    keep_rois = keep_rois or [1, 2, 4]
    (root / f"subject_order_{stem}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    open_data = np.stack([_series(7, 200, n_rois), _series(7, 201, n_rois)])
    close_ec1 = np.stack([_series(7, 202, n_rois), _series(7, 203, n_rois)])
    close_ec2 = np.stack([_series(7, 204, n_rois), _series(7, 205, n_rois)]) + 2.0
    close_data = np.stack([close_ec1, close_ec2], axis=-1) if site == "china" else close_ec1
    np.save(root / f"{site}_open_{atlas_token}_strategy-4_GSR.npy", open_data)
    np.save(root / f"{site}_close_{atlas_token}_strategy-4_GSR.npy", close_data)
    manifest_name = f"manifest_{stem}.yaml"
    analysis_name = f"analysis_{stem}.yaml"
    manifest = {
        "schema_version": 1,
        "name": f"{site} {atlas_token} GSR",
        "loader": "ConditionTimeseriesArrayLoader",
        "paths": {"data_dir": ".", "subject_order_path": f"subject_order_{stem}.txt"},
        "params": {
            "site": site,
            "conditions": ["open", "close"],
            "atlas_token": atlas_token,
            "gsr": "GSR",
            "file_template": f"{site}_{{condition}}_{atlas_token}_strategy-4_GSR.npy",
            "keep_rois": keep_rois,
            "close_session_policy": "first",
        },
        "checks": {"expected_rois": len(keep_rois)},
    }
    (root / manifest_name).write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (root / analysis_name).write_text(_analysis(manifest_name, {
        "type": "paired",
        "subject": "subject_id",
        "condition": "condition",
        "levels": ["open", "close"],
    }), encoding="utf-8")


def _bundle(root: Path) -> Path:
    _write_abide(root / "abide_1")
    _write_open_close(root / "china_open_close", "china", "Brainnetome")
    _write_open_close(root / "ihb_open_close", "ihb", "Brainnetome")
    _write_open_close(root / "ihb_open_close", "ihb", "Schaefer200")
    return root


def _open_catalog(path: Path) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(radio for radio in app.radio if radio.label == "What would you like to do?").set_value("ConnInfPy data").run()
    next(
        field for field in app.text_input
        if field.label == "Extracted ConnInfPy bundle root or study folder"
    ).set_value(str(path)).run()
    assert not app.exception
    return app


def _select_analysis(app: AppTest, value: str) -> None:
    next(select for select in app.selectbox if select.label == "Analysis").set_value(value).run()
    assert not app.exception


def _load_and_continue(app: AppTest) -> None:
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    app.button(key="btn_continue_to_design").click().run()
    assert not app.exception


def test_catalogue_discovers_root_study_and_exact_available_combinations(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    catalog = discover_study_catalog(root)
    assert [variant.key for variant in catalog.variants] == [
        "abide_1:CC200",
        "china_open_close:Brainnetome-246",
        "ihb_open_close:Brainnetome-246",
        "ihb_open_close:Schaefer-200",
    ]
    assert [len(variant.presets) for variant in catalog.variants] == [2, 1, 1, 1]
    abide, china, ihb_bna, ihb_schaefer = catalog.variants
    assert abide.preparation_required
    assert abide.presets[0].contrast == "ASD − HC"
    assert china.presets[0].contrast == "close − open"
    assert "EC1" in china.pairing.session_detail
    assert "Positional pairing" in china.pairing.assumption
    assert ihb_bna.atlas != ihb_schaefer.atlas

    direct = discover_study_catalog(root / "ihb_open_close")
    assert {variant.atlas for variant in direct.variants} == {"Brainnetome-246", "Schaefer-200"}

    (root / "ihb_open_close" / "analysis_schaefer200.yaml").unlink()
    changed = discover_study_catalog(root)
    schaefer = next(variant for variant in changed.variants if variant.key == "ihb_open_close:Schaefer-200")
    assert schaefer.presets == ()
    assert len(next(variant for variant in changed.variants if variant.key == "ihb_open_close:Brainnetome-246").presets) == 1


@pytest.mark.parametrize("variant_key", [
    "abide_1:CC200",
    "china_open_close:Brainnetome-246",
    "ihb_open_close:Brainnetome-246",
    "ihb_open_close:Schaefer-200",
])
def test_every_catalogue_variant_loads_through_shared_manifest(tmp_path: Path, variant_key: str) -> None:
    root = _bundle(tmp_path / "bundle")
    variant = next(item for item in discover_study_catalog(root).variants if item.key == variant_key)
    if variant.preparation_required:
        prepare_abide_connectivity(variant)
    loaded = ManifestLoader(str(variant.manifest_path)).load()
    assert loaded.data.shape == (variant.n_observations, variant.n_rois, variant.n_rois)
    assert len(loaded.pheno) == variant.n_observations
    if variant.pairing:
        assert loaded.pheno["condition"].tolist() == ["open", "open", "close", "close"]
        assert loaded.pheno["subject_id"].tolist() == ["sub-02", "sub-01", "sub-02", "sub-01"]


def test_missing_files_and_conflicting_order_evidence_block_readiness(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    (root / "china_open_close" / "china_open_Brainnetome_strategy-4_GSR.npy").unlink()
    china = next(
        variant for variant in discover_study_catalog(root).variants
        if variant.key == "china_open_close:Brainnetome-246"
    )
    assert not china.loadable
    assert any("Missing open data file" in issue for issue in china.issues)

    other = root / "ihb_open_close" / "subject_order_schaefer200.txt"
    other.write_text("sub-01\nsub-02\n", encoding="utf-8")
    ihb = discover_study_catalog(root / "ihb_open_close")
    assert all(not variant.loadable for variant in ihb.variants)
    assert all(any("Conflicting subject-order evidence" in issue for issue in variant.issues) for variant in ihb.variants)

    (root / "abide_1" / "timeseries" / "participant-0001.npy").unlink()
    abide = discover_study_catalog(root / "abide_1").variants[0]
    assert not abide.loadable
    assert not abide.preparation_required
    assert any("Missing 1 ABIDE time-series files" in issue for issue in abide.issues)


def test_preset_handoff_matches_bundled_designs_and_custom_clears_unrendered_values(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    abide = discover_study_catalog(root / "abide_1").variants[0]
    diagnosis, age = abide.presets
    diagnosis_values = design_widget_values(diagnosis)
    assert diagnosis_values["design:reference_group_baseline"] == "HC"
    assert diagnosis_values["design:target_group_contrast"] == "ASD"
    assert diagnosis_values["design:group_variances"] == "Unequal: Welch's t"
    assert not diagnosis_values["design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff"]
    age_values = design_widget_values(age)
    assert age_values["design:predictor_of_interest"] == "age"
    assert age_values["design:nuisance_covariates"] == ["sex", "mean_fd"]
    assert age_values["design:acquisition_site_column_optional_4"] == "site"
    assert age_values["design:select_site_handling_recipe"] == "ComBat + site-aware GLM"
    assert age_values["design:random_seed"] == 42

    state = {"design:target_condition": "stale", "unrelated": "keep"}
    apply_design_widget_values(state, age)
    assert state["design:predictor_of_interest"] == "age"
    apply_design_widget_values(state, None)
    assert state["unrelated"] == "keep"
    assert "design:predictor_of_interest" not in state
    assert "design:target_condition" not in state
    assert "design:nuisance_covariates" not in state


def test_prepare_abide_matches_independent_transform_and_phenotype_order(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    variant = discover_study_catalog(root / "abide_1").variants[0]
    progress = []
    result = prepare_abide_connectivity(variant, progress=lambda done, total: progress.append((done, total)))
    actual = np.load(result.output_path, allow_pickle=False)
    pheno = pd.read_csv(root / "abide_1" / "phenotypes.csv")
    for index, subject_id in enumerate(pheno["subject_id"]):
        series = np.load(root / "abide_1" / "timeseries" / f"{subject_id}.npy")
        expected = np.arctanh(np.clip(np.corrcoef(series, rowvar=False), -0.999, 0.999))
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_allclose(actual[index], expected, atol=1e-14)
    assert np.all(np.diagonal(actual, axis1=1, axis2=2) == 0)
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert not list((root / "abide_1").glob(".connectivity_z.*"))
    assert discover_study_catalog(root / "abide_1").variants[0].loadable

    before = result.output_path.read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare_abide_connectivity(variant)
    assert result.output_path.read_bytes() == before


def test_failed_abide_preparation_leaves_no_ready_or_partial_file(tmp_path: Path, monkeypatch) -> None:
    root = _bundle(tmp_path / "bundle")
    variant = discover_study_catalog(root / "abide_1").variants[0]
    from conninfpy import connectivity

    real_compute = connectivity.compute_connectivity
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted fixture")
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(connectivity, "compute_connectivity", fail_second)
    with pytest.raises(RuntimeError, match="interrupted fixture"):
        prepare_abide_connectivity(variant)
    assert not (root / "abide_1" / "connectivity_z.npy").exists()
    assert not list((root / "abide_1").glob(".connectivity_z.*"))

    existing = root / "abide_1" / "connectivity_z.npy"
    existing.write_bytes(b"valid existing data must survive")
    with pytest.raises(FileExistsError):
        prepare_abide_connectivity(variant)
    assert existing.read_bytes() == b"valid existing data must survive"


def test_abide_app_prepares_and_applies_diagnosis_age_then_clean_custom(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    app = _open_catalog(root)
    assert any("connectivity_z.npy is not included" in warning.value for warning in app.warning)
    assert app.button(key="load_dataset_btn").disabled
    next(button for button in app.button if button.label == "Prepare ABIDE connectivity").click().run()
    assert not app.exception
    assert (root / "abide_1" / "connectivity_z.npy").is_file()
    assert not app.button(key="load_dataset_btn").disabled
    _load_and_continue(app)
    assert app.session_state["design:select_your_analysis_question"] == "Group Difference"
    assert app.session_state["design:reference_group_baseline"] == "HC"
    assert app.session_state["design:target_group_contrast"] == "ASD"
    assert app.session_state["design:group_variances"] == "Unequal: Welch's t"
    assert app.session_state.dataset_info["analysis_preset"] == "diagnosis"
    assert app.session_state.dataset_info["source_files"]["analysis_file"]["is_file"]

    app.button(key="design_back_data").click().run()
    _select_analysis(app, "preset:age")
    _load_and_continue(app)
    assert app.session_state["design:select_your_analysis_question"] == "Continuous Predictor"
    assert app.session_state["design:predictor_of_interest"] == "age"
    assert app.session_state["design:nuisance_covariates"] == ["sex", "mean_fd"]
    assert app.session_state["design:acquisition_site_column_optional_4"] == "site"
    assert app.session_state["design:select_site_handling_recipe"] == "ComBat + site-aware GLM"

    app.button(key="design_back_data").click().run()
    _select_analysis(app, "custom")
    _load_and_continue(app)
    assert app.session_state["catalog_design_handoff"]["preset"] == "Custom design"
    assert app.session_state["design:select_your_analysis_question"] == "Group Difference"
    assert "design:predictor_of_interest" not in app.session_state
    assert app.session_state["design:acquisition_site_column_optional_3"] is None


def test_china_app_preview_load_uses_ec1_and_close_minus_open(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    app = _open_catalog(root)
    next(select for select in app.selectbox if select.label == "Study and atlas").set_value(
        "china_open_close:Brainnetome-246"
    ).run()
    text = "\n".join(item.value for item in app.markdown)
    captions = "\n".join(item.value for item in app.caption)
    infos = "\n".join(item.value for item in app.info)
    assert "close − open" in text
    assert "EC1" in captions
    assert "Positional pairing" in infos
    _load_and_continue(app)
    assert app.session_state["design:baseline_condition"] == "open"
    assert app.session_state["design:target_condition"] == "close"
    assert app.session_state.pheno_df["subject_id"].tolist() == ["sub-02", "sub-01", "sub-02", "sub-01"]
    assert app.session_state.dataset_info["pairing_assumption"].startswith("Positional pairing")

    study = root / "china_open_close"
    open_data = np.load(study / "china_open_Brainnetome_strategy-4_GSR.npy")
    close_data = np.load(study / "china_close_Brainnetome_strategy-4_GSR.npy")[..., 0]
    from conninfpy._shared.arrays import fisher_r_to_z
    from conninfpy.connectivity import compute_connectivity

    expected = compute_connectivity([*open_data, *close_data], shrinkage=None)
    for matrix in expected:
        np.fill_diagonal(matrix, 0.0)
    expected = fisher_r_to_z(expected)
    keep = [0, 1, 3]
    expected = expected[:, keep, :][:, :, keep]
    np.testing.assert_allclose(app.session_state.connectivity_data, expected)


def test_cloud_catalogue_guides_to_local_import_without_server_paths(monkeypatch) -> None:
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(radio for radio in app.radio if radio.label == "What would you like to do?").set_value("ConnInfPy data").run()
    assert not app.exception
    assert any("available only in the local app" in info.value for info in app.info)
    assert not any(field.label == "Extracted ConnInfPy bundle root or study folder" for field in app.text_input)
    assert not any(select.label in {"Study and atlas", "Analysis"} for select in app.selectbox)
    next(radio for radio in app.radio if radio.label == "What would you like to do?").set_value("Try an example").run()
    next(radio for radio in app.radio if radio.label == "Select Ingestion Method").set_value("Built-in data").run()
    template = next(select for select in app.selectbox if select.label == "Select Template Structure")
    assert set(template.options) == {"ABIDE-mini", "OpenClose"}
