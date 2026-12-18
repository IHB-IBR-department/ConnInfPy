"""AppTest coverage for the approved desktop Data source row and paired preview.

Routes: Synthetic, Built-in demos, Conninfpy Zenodo example, Import data and Open
manifest. The paired Open/Close preview is checked against distinguishable synthetic
time series. Every study bundle is written to a temporary directory; no real
catalogue or participant data is read.
"""

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import matplotlib

matplotlib.use("Agg")  # headless: the Data step plots the active dataset in AppTest's worker thread

import matplotlib.pyplot as plt

from conninfpy.app.components import data_ingestion
from conninfpy.app.components.data_ingestion import (
    DATA_SOURCE_CHOICES,
    DATA_SOURCE_DEMOS,
    DATA_SOURCE_IMPORT,
    DATA_SOURCE_KEY,
    DATA_SOURCE_SYNTHETIC,
    DATA_SOURCE_ZENODO,
    _legacy_data_source,
    paired_condition_mean_figure,
    paired_condition_means,
)
from conninfpy.app.utils.workspace_io import build_workspace_archive
from conninfpy.loaders.base import DatasetPreview

pytest.importorskip("streamlit")
import streamlit as st
from streamlit.testing.v1 import AppTest


REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"
SOURCE_LABEL = "Data source"
FOLDER_LABEL = "Extracted ConnInfPy bundle root or study folder"
PREVIEW_TITLE = "Mean connectivity by condition"


@pytest.fixture(autouse=True)
def _mock_builtin_bna(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stand in for the license-gated Brainnetome metadata with a temporary table."""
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


def _series(n_time: int, seed: int, n_rois: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    time = np.arange(n_time, dtype=float)
    return rng.normal(size=(n_time, n_rois)) + np.linspace(0.0, 1.0, n_rois) * time[:, None]


def _distinguishable_series(seed: int, n_time: int, n_rois: int, condition: str) -> np.ndarray:
    """Synthetic time series whose correlation pattern depends on the condition."""
    rng = np.random.default_rng(seed)
    series = rng.normal(size=(n_time, n_rois))
    noise = rng.normal(scale=0.45, size=(n_time, 40))
    first, second = rng.normal(size=(2, n_time))
    if condition == "open":
        # ROIs 1-20 share one signal; ROIs 41-60 share its opposite.
        series[:, 0:20] = first[:, None] + noise[:, 0:20]
        series[:, 40:60] = -first[:, None] + noise[:, 20:40]
    else:
        # Close moves the pattern to ROIs 21-40 and 61-80.
        series[:, 20:40] = second[:, None] + noise[:, 0:20]
        series[:, 60:80] = -second[:, None] + noise[:, 20:40]
    return series


def _paired_preset(manifest_name: str) -> str:
    return yaml.safe_dump({
        "data": manifest_name,
        "design": {"type": "paired", "subject": "subject_id", "condition": "condition", "levels": ["open", "close"]},
        "inference": {"method": "tfnbs", "n_permutations": 1000, "rng": 42},
        "output": "output/not-run",
    }, sort_keys=False)


def _write_open_close(root: Path, site: str, atlas_token: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stem = "brainnetome" if atlas_token == "Brainnetome" else "schaefer200"
    n_rois = 246 if atlas_token == "Brainnetome" else 200
    keep_rois = [1, 2, 4]
    (root / f"subject_order_{stem}.txt").write_text("sub-02\nsub-01\n", encoding="utf-8")
    np.save(root / f"{site}_open_{atlas_token}_strategy-4_GSR.npy", np.stack([_series(7, 200, n_rois), _series(7, 201, n_rois)]))
    np.save(root / f"{site}_close_{atlas_token}_strategy-4_GSR.npy", np.stack([_series(7, 202, n_rois), _series(7, 203, n_rois)]))
    manifest_name = f"manifest_{stem}.yaml"
    (root / manifest_name).write_text(yaml.safe_dump({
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
    }, sort_keys=False), encoding="utf-8")
    (root / f"analysis_{stem}.yaml").write_text(_paired_preset(manifest_name), encoding="utf-8")


def _write_synthetic_open_close(root: Path, *, n_rois: int = 200, n_time: int = 60) -> Path:
    """IHB Schaefer-200 route with distinguishable synthetic Open and Close series.

    Every declared ROI is kept, so the active atlas is the full Schaefer-200 table;
    only the time series are synthetic.
    """
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "open": [_distinguishable_series(300, n_time, n_rois, "open"), _distinguishable_series(301, n_time, n_rois, "open")],
        "close": [_distinguishable_series(302, n_time, n_rois, "close"), _distinguishable_series(303, n_time, n_rois, "close")],
    }
    for condition, stack in files.items():
        np.save(root / f"ihb_{condition}_Schaefer200_strategy-4_GSR.npy", np.stack(stack))
    (root / "subject_order_schaefer200.txt").write_text("sub-02\nsub-01\n", encoding="utf-8")
    manifest_name = "manifest_schaefer200.yaml"
    (root / manifest_name).write_text(yaml.safe_dump({
        "schema_version": 1,
        "name": "Synthetic Open–Close example (no participants) · Schaefer-200",
        "loader": "ConditionTimeseriesArrayLoader",
        "paths": {"data_dir": ".", "subject_order_path": "subject_order_schaefer200.txt"},
        "params": {
            "site": "ihb",
            "conditions": ["open", "close"],
            "atlas_token": "Schaefer200",
            "gsr": "GSR",
            "file_template": "ihb_{condition}_Schaefer200_strategy-4_GSR.npy",
            "keep_rois": list(range(1, n_rois + 1)),
            "close_session_policy": "first",
        },
        "preprocessing": {"requested": {"correlation": "pearson", "fisher_z": True}},
        "checks": {"expected_rois": n_rois},
    }, sort_keys=False), encoding="utf-8")
    (root / "analysis_schaefer200.yaml").write_text(_paired_preset(manifest_name), encoding="utf-8")
    return root


def _bundle(root: Path) -> Path:
    """One study with two atlases."""
    _write_open_close(root / "ihb_open_close", "ihb", "Brainnetome")
    _write_open_close(root / "ihb_open_close", "ihb", "Schaefer200")
    return root


def _multi_bundle(root: Path) -> Path:
    """Two studies; IHB is not first, so a default would never select it."""
    _write_open_close(root / "china_open_close", "china", "Brainnetome")
    _bundle(root)
    return root


def _source(app: AppTest):
    return next(radio for radio in app.radio if radio.label == SOURCE_LABEL)


def _select(app: AppTest, label: str):
    return next(select for select in app.selectbox if select.label == label)


def _open_zenodo(app: AppTest, root: Path) -> None:
    _source(app).set_value("Conninfpy Zenodo example").run()
    assert not app.exception
    next(t for t in app.text_input if t.label == FOLDER_LABEL).set_value(str(root)).run()
    assert not app.exception


def _titles(app: AppTest) -> list[str]:
    return [m.value for m in app.markdown if PREVIEW_TITLE in m.value]


def _archive(state) -> bytes:
    archive, _ = build_workspace_archive(state, include_data=False, project_root=REPO)
    return archive


def _paired_values():
    """Six observations of three subjects: Open and Close differ in sign on two edges."""
    open_pattern = np.array([[0, .8, 0, 0], [.8, 0, 0, 0], [0, 0, 0, -.7], [0, 0, -.7, 0]])
    close_pattern = np.array([[0, -.8, 0, 0], [-.8, 0, 0, 0], [0, 0, 0, .7], [0, 0, .7, 0]])
    rng = np.random.default_rng(7)
    values = np.stack(
        [open_pattern * (1 + 0.1 * i) + rng.normal(scale=0.01, size=(4, 4)) for i in range(3)]
        + [close_pattern * (1 + 0.1 * i) + rng.normal(scale=0.01, size=(4, 4)) for i in range(3)]
    )
    pheno = pd.DataFrame({
        "subject_id": ["s1", "s2", "s3"] * 2,
        "condition": ["open"] * 3 + ["close"] * 3,
    })
    return values, pheno


@pytest.mark.parametrize(
    ("section", "method", "internal", "expected"),
    [
        ("Your data", "Dataset Manifest (data.yaml)", False, DATA_SOURCE_IMPORT),
        (None, "Dataset Manifest (data.yaml)", False, DATA_SOURCE_IMPORT),
        (None, "Upload data", False, DATA_SOURCE_IMPORT),
        (None, None, True, DATA_SOURCE_IMPORT),
        ("ConnInfPy data", "Generate Synthetic Dataset", False, DATA_SOURCE_ZENODO),
        (None, "Example manifests (datasets/)", False, DATA_SOURCE_ZENODO),
        ("Try an example", "Built-in data", False, DATA_SOURCE_DEMOS),
        ("Try an example", "Generate Synthetic Dataset", False, DATA_SOURCE_SYNTHETIC),
        (None, None, False, DATA_SOURCE_SYNTHETIC),
    ],
)
def test_legacy_section_and_method_map_to_the_data_source_row(section, method, internal, expected):
    assert _legacy_data_source(section, method, internal) == expected
    assert list(DATA_SOURCE_CHOICES) == [
        "Synthetic", "Built-in demos", "Conninfpy Zenodo example", "Import data",
    ]


def test_paired_condition_means_map_conditions_and_require_a_paired_sample():
    values, pheno = _paired_values()
    pairing = paired_condition_means(values, pheno)
    assert pairing["levels"] == ["open", "close"]
    assert pairing["subject_column"] == "subject_id"
    assert [rows.tolist() for rows in pairing["indices"]] == [[0, 1, 2], [3, 4, 5]]
    assert pairing["n_subjects"] == 3
    open_mean, close_mean = pairing["means"]
    np.testing.assert_allclose(open_mean, values[[0, 1, 2]].mean(axis=0))
    np.testing.assert_allclose(close_mean, values[[3, 4, 5]].mean(axis=0))
    # Distinguishable: the same edges flip sign between conditions.
    assert open_mean[0, 1] > 0.5 and close_mean[0, 1] < -0.5
    assert open_mean[2, 3] < -0.5 and close_mean[2, 3] > 0.5

    # The mapping follows labels, not row order.
    order = [0, 3, 1, 4, 2, 5]
    shuffled = paired_condition_means(values[order], pheno.iloc[order].reset_index(drop=True))
    np.testing.assert_allclose(shuffled["means"][0], open_mean)
    np.testing.assert_allclose(shuffled["means"][1], close_mean)

    assert paired_condition_means(values, None) is None
    assert paired_condition_means(None, pheno) is None
    # Independent groups: every subject appears in only one condition.
    independent = pheno.assign(subject_id=[f"s{i}" for i in range(6)])
    assert paired_condition_means(values, independent) is None
    # A subject missing from one condition is not a paired sample.
    unmatched = pheno.assign(subject_id=["s1", "s2", "s3", "s1", "s2", "s4"])
    assert paired_condition_means(values, unmatched) is None
    # A subject repeated inside one condition.
    repeated = pheno.assign(subject_id=["s1", "s2", "s1", "s1", "s2", "s3"])
    assert paired_condition_means(values, repeated) is None
    # Three conditions, no subject column, a group column only, a length mismatch.
    three = pheno.assign(condition=["open", "open", "close", "close", "rest", "rest"])
    assert paired_condition_means(values, three) is None
    assert paired_condition_means(values, pheno.drop(columns=["subject_id"])) is None
    assert paired_condition_means(values, pheno.rename(columns={"condition": "group"})) is None
    assert paired_condition_means(values[:5], pheno) is None


def test_paired_condition_mean_figure_shares_scale_and_reports_true_units():
    values, pheno = _paired_values()
    off_diagonal = ~np.eye(4, dtype=bool)
    expected_max = max(np.abs(values[[0, 1, 2]].mean(axis=0))[off_diagonal].max(), np.abs(values[[3, 4, 5]].mean(axis=0))[off_diagonal].max())

    for data_kind, unit, expected in (
        ("fisher_z", None, "Fisher z"),
        ("correlation", None, "correlation r"),
        ("correlation", "Spearman ρ", "Spearman ρ"),
    ):
        fig, meta = paired_condition_mean_figure(values, pheno, data_kind, unit=unit)
        try:
            assert meta["unit"] == expected
            assert meta["levels"] == ["open", "close"] and meta["n"] == [3, 3]
            assert meta["vmin"] == -meta["vmax"]
            assert meta["vmax"] == pytest.approx(expected_max)
            first, second = meta["images"]
            assert first.norm is second.norm is meta["norm"]
            assert first.get_cmap().name == second.get_cmap().name == "RdBu_r"
            # Same ROI order in both panels; self-connections drawn as zero.
            assert first.get_array().shape == second.get_array().shape == (4, 4)
            np.testing.assert_allclose(np.diag(first.get_array()), 0.0)
            np.testing.assert_allclose(np.diag(second.get_array()), 0.0)
            np.testing.assert_allclose(first.get_array()[off_diagonal], values[[0, 1, 2]].mean(axis=0)[off_diagonal])
            np.testing.assert_allclose(second.get_array()[off_diagonal], values[[3, 4, 5]].mean(axis=0)[off_diagonal])
            assert [axis.get_title() for axis in fig.axes[:2]] == ["Open · n = 3", "Close · n = 3"]
            assert fig.axes[2].get_ylabel() == expected
        finally:
            plt.close(fig)

    assert paired_condition_mean_figure(values, pheno.assign(condition=["a"] * 6), "fisher_z") == (None, None)


def test_data_source_row_has_the_approved_options():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    source = _source(app)
    assert source.options == ["Synthetic", "Built-in demos", "Conninfpy Zenodo example", "Import data"]
    assert source.value == "Synthetic"
    assert not any(radio.label in {"What would you like to do?", "Select Ingestion Method"} for radio in app.radio)
    shortcut = app.button(key="data_existing_manifest_shortcut")
    assert shortcut.label == "Open manifest"
    assert any(m.value == "### Data" for m in app.markdown)
    assert any(b.key == "generate_dataset_btn" for b in app.button)
    assert app.session_state["data:select_data_section"] == "Try an example"
    assert app.session_state["data:select_ingestion_method"] == "Generate Synthetic Dataset"


def test_built_in_demos_route_loads_a_demo_dataset():
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _source(app).set_value("Built-in demos").run()
    assert not app.exception
    assert any(m.value == "##### Built-in demos" for m in app.markdown)
    picker = _select(app, "Select Template Structure")
    assert "NBS-Schizophrenia" in picker.options
    picker.set_value("NBS-Schizophrenia").run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (27, 74, 74)
    assert app.session_state.dataset_info["mode"] == "Built-in data"
    assert _source(app).value == "Built-in demos"


def test_built_in_demos_is_hidden_without_demo_files(monkeypatch):
    real_is_file = Path.is_file

    def is_file(self: Path) -> bool:
        return False if "datasets/demo" in self.as_posix() else real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    assert _source(app).options == ["Synthetic", "Conninfpy Zenodo example", "Import data"]
    assert any("ship with a repository checkout only" in c.value for c in app.caption)
    assert not any(s.label == "Select Template Structure" for s in app.selectbox)


def test_absent_demos_local_and_cloud_keep_the_other_routes(monkeypatch, tmp_path: Path):
    real_is_file = Path.is_file

    def is_file(self: Path) -> bool:
        return False if "datasets/demo" in self.as_posix() else real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    root = _write_synthetic_open_close(tmp_path / "bundle")
    local = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not local.exception
    assert _source(local).options == ["Synthetic", "Conninfpy Zenodo example", "Import data"]
    _open_zenodo(local, root)
    local.button(key="load_dataset_btn").click().run()
    assert not local.exception
    assert local.session_state.connectivity_data.shape == (4, 200, 200)

    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    cloud = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not cloud.exception
    assert _source(cloud).options == ["Synthetic", "Conninfpy Zenodo example", "Import data"]
    assert not any(b.key == "data_existing_manifest_shortcut" for b in cloud.button)
    _source(cloud).set_value("Conninfpy Zenodo example").run()
    assert any("available only in the local app" in i.value for i in cloud.info)
    _source(cloud).set_value("Import data").run()
    assert not cloud.exception
    assert not any(t.label == "Path to your manifest.yaml" for t in cloud.text_input)
    assert len(cloud.get("file_uploader")) >= 1


def test_open_manifest_selects_import_data():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    app.button(key="data_existing_manifest_shortcut").click().run()
    assert not app.exception
    assert _source(app).value == "Import data"
    path_input = next(t for t in app.text_input if t.label == "Path to your manifest.yaml")
    assert path_input.value == ""
    assert any(b.key == "btn_inspect_folder_manifest" for b in app.button)
    assert any(m.value == "##### Import from manifest" for m in app.markdown)
    assert app.session_state["data:select_data_section"] == "Your data"


def test_restored_own_data_state_selects_import_data():
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["data:select_ingestion_method"] = "Dataset Manifest (data.yaml)"
    app.run()
    assert not app.exception
    assert _source(app).value == "Import data"
    assert any(t.label == "Path to your manifest.yaml" for t in app.text_input)


def test_legacy_section_and_method_select_the_source_in_the_app():
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["data:select_data_section"] = "ConnInfPy data"
    app.run()
    assert not app.exception
    assert _source(app).value == "Conninfpy Zenodo example"
    other = AppTest.from_file(str(APP), default_timeout=120)
    other.session_state["data:select_data_section"] = "Try an example"
    other.session_state["data:select_ingestion_method"] = "Built-in data"
    other.run()
    assert not other.exception
    assert _source(other).value == "Built-in demos"
    assert any(s.label == "Select Template Structure" for s in other.selectbox)


def test_zenodo_example_exposes_study_atlas_and_preset_beside_active_dataset(tmp_path: Path):
    root = _bundle(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _source(app).set_value("Conninfpy Zenodo example").run()
    assert not app.exception
    assert any(m.value == "##### Study selection" for m in app.markdown)
    assert any(s.label == "Select Example Manifest (.yaml)" for s in app.selectbox)
    next(t for t in app.text_input if t.label == FOLDER_LABEL).set_value(str(root)).run()
    assert not app.exception
    assert _select(app, "Study").options == ["IHB Open–Close"]
    atlas = _select(app, "Atlas")
    assert atlas.options == ["Brainnetome-246", "Schaefer-200"]
    assert atlas.value == "ihb_open_close:Brainnetome-246"
    assert _select(app, "Analysis").options == ["Open–Close (close − open)", "Custom design (clean editable draft)"]
    # Pairing and preset facts stay available before loading, one click away.
    assert any(e.label == "Pairing and preset details" for e in app.get("expander"))
    assert any("Positional pairing" in i.value for i in app.info)

    atlas.set_value("ihb_open_close:Schaefer-200").run()
    assert not app.exception
    assert _select(app, "Atlas").value == "ihb_open_close:Schaefer-200"
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (4, 3, 3)
    assert app.session_state.pheno_df["subject_id"].tolist() == ["sub-02", "sub-01", "sub-02", "sub-01"]
    # Selection controls stay beside the validated active dataset.
    assert _select(app, "Atlas").value == "ihb_open_close:Schaefer-200"
    assert any("Active dataset" in m.value for m in app.markdown)
    app.button(key="btn_continue_to_design").click().run()
    assert not app.exception
    assert app.session_state["design:baseline_condition"] == "open"
    assert app.session_state["design:target_condition"] == "close"


def test_paired_preview_uses_active_data_and_ignores_the_draft(tmp_path: Path):
    root = _write_synthetic_open_close(tmp_path / "bundle")
    _write_open_close(root, "ihb", "Brainnetome")  # a second atlas to change the draft
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _open_zenodo(app, root)
    _select(app, "Atlas").set_value("ihb_open_close:Schaefer-200").run()
    assert not app.exception
    assert not _titles(app)

    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    data = app.session_state.connectivity_data
    assert data.shape == (4, 200, 200)
    assert app.session_state.connectivity_data_kind == "fisher_z"
    assert _titles(app) == ["**Mean connectivity by condition (Fisher z)**"]
    assert any("Preprocessing options" in e.label for e in app.get("expander"))
    pheno = app.session_state.pheno_df
    open_rows = np.flatnonzero((pheno["condition"] == "open").to_numpy())
    close_rows = np.flatnonzero((pheno["condition"] == "close").to_numpy())
    assert sorted(pheno["subject_id"].iloc[open_rows]) == sorted(pheno["subject_id"].iloc[close_rows])
    fig, meta = paired_condition_mean_figure(data, pheno, app.session_state.connectivity_data_kind)
    plt.close(fig)
    np.testing.assert_allclose(meta["means"][0], data[open_rows].mean(axis=0))
    np.testing.assert_allclose(meta["means"][1], data[close_rows].mean(axis=0))
    def block(mean, row_block, column_block):
        return float(mean[row_block * 20:(row_block + 1) * 20, column_block * 20:(column_block + 1) * 20].mean())

    open_mean, close_mean = meta["means"]
    # Open: ROIs 1-20 and 41-60 co-activate with opposite sign. Close: ROIs 21-40 and 61-80.
    assert block(open_mean, 0, 0) > 0.8 and abs(block(close_mean, 0, 0)) < 0.25
    assert block(open_mean, 2, 2) > 0.8 and abs(block(close_mean, 2, 2)) < 0.25
    assert block(open_mean, 0, 2) < -0.8
    assert block(close_mean, 1, 1) > 0.8 and abs(block(open_mean, 1, 1)) < 0.25
    assert block(close_mean, 3, 3) > 0.8 and abs(block(open_mean, 3, 3)) < 0.25
    assert block(close_mean, 1, 3) < -0.8
    assert meta["unit"] == "Fisher z"

    # A changed draft (other atlas, other manifest) leaves the active preview untouched.
    _select(app, "Atlas").set_value("ihb_open_close:Brainnetome-246").run()
    assert not app.exception
    assert app.session_state.connectivity_data is data
    assert _titles(app) == ["**Mean connectivity by condition (Fisher z)**"]
    fig, after = paired_condition_mean_figure(app.session_state.connectivity_data, app.session_state.pheno_df, "fisher_z")
    plt.close(fig)
    np.testing.assert_array_equal(after["means"][0], meta["means"][0])
    np.testing.assert_array_equal(after["means"][1], meta["means"][1])

    # True units: the same source loaded without the transform is reported as r.
    _select(app, "Atlas").set_value("ihb_open_close:Schaefer-200").run()
    next(c for c in app.checkbox if c.label == "Fisher r-to-z transform").set_value(False).run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data_kind == "correlation"
    assert _titles(app) == ["**Mean connectivity by condition (correlation r)**"]


def test_paired_preview_is_not_invented_for_other_designs():
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _source(app).set_value("Built-in demos").run()
    _select(app, "Select Template Structure").set_value("NBS-Schizophrenia").run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert paired_condition_means(app.session_state.connectivity_data, app.session_state.pheno_df) is None
    assert not _titles(app)
    # Advanced inspection of the active matrices is still offered.
    assert any("Inspect connectivity matrices" in e.label for e in app.get("expander"))


def test_restored_variant_without_study_keeps_its_study_and_preset(tmp_path: Path):
    """Only the variant was stored before the Study control existed; IHB is not first."""
    root = _multi_bundle(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=300)
    app.session_state["data:study_catalog_variant"] = "ihb_open_close:Schaefer-200"
    app.run()
    assert not app.exception
    _open_zenodo(app, root)
    assert _select(app, "Study").value == "ihb_open_close"
    assert _select(app, "Atlas").value == "ihb_open_close:Schaefer-200"
    analysis = _select(app, "Analysis")
    assert analysis.options == ["Open–Close (close − open)", "Custom design (clean editable draft)"]
    assert analysis.value == "preset:paired"
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (4, 3, 3)
    app.button(key="btn_continue_to_design").click().run()
    assert not app.exception
    assert app.session_state["design:baseline_condition"] == "open"
    assert app.session_state["design:target_condition"] == "close"


def test_switching_studies_returns_to_the_last_atlas_used_in_each_study(tmp_path: Path):
    root = _multi_bundle(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    _open_zenodo(app, root)
    assert _select(app, "Study").value == "china_open_close"
    assert _select(app, "Atlas").value == "china_open_close:Brainnetome-246"
    _select(app, "Study").set_value("ihb_open_close").run()
    assert not app.exception
    assert _select(app, "Atlas").value == "ihb_open_close:Brainnetome-246"
    _select(app, "Atlas").set_value("ihb_open_close:Schaefer-200").run()
    app.run()
    assert not app.exception
    assert _select(app, "Atlas").value == "ihb_open_close:Schaefer-200"
    _select(app, "Study").set_value("china_open_close").run()
    assert not app.exception
    assert _select(app, "Atlas").value == "china_open_close:Brainnetome-246"
    _select(app, "Study").set_value("ihb_open_close").run()
    assert not app.exception
    assert _select(app, "Atlas").value == "ihb_open_close:Schaefer-200"


def test_saved_workspace_restores_source_study_atlas_and_preset(tmp_path: Path):
    root = _multi_bundle(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    _open_zenodo(app, root)
    _select(app, "Study").set_value("ihb_open_close").run()
    _select(app, "Atlas").set_value("ihb_open_close:Schaefer-200").run()
    restored = AppTest.from_file(str(APP), default_timeout=120)
    restored.session_state["_pending_workspace_restore"] = _archive(app.session_state)
    restored.run()
    assert not restored.exception
    assert _source(restored).value == "Conninfpy Zenodo example"
    assert next(t for t in restored.text_input if t.label == FOLDER_LABEL).value == str(root)
    assert _select(restored, "Study").value == "ihb_open_close"
    assert _select(restored, "Atlas").value == "ihb_open_close:Schaefer-200"
    assert _select(restored, "Analysis").value == "preset:paired"

    # An archive written by the earlier two-radio UI: section/method pair and variant only.
    old_state = dict(app.session_state)
    registry = {
        key: scope for key, scope in old_state["_workspace_widget_keys"].items()
        if key not in {DATA_SOURCE_KEY, "data:study_catalog_study"}
    }
    registry["data:select_data_section"] = "data"
    old_state["_workspace_widget_keys"] = registry
    for key in (DATA_SOURCE_KEY, "data:study_catalog_study"):
        old_state.pop(key, None)
    old_state["data:select_data_section"] = "ConnInfPy data"
    legacy = AppTest.from_file(str(APP), default_timeout=120)
    legacy.session_state["_pending_workspace_restore"] = _archive(old_state)
    legacy.run()
    assert not legacy.exception
    assert _source(legacy).value == "Conninfpy Zenodo example"
    assert _select(legacy, "Study").value == "ihb_open_close"
    assert _select(legacy, "Atlas").value == "ihb_open_close:Schaefer-200"


def test_public_mode_keeps_deployment_restrictions(monkeypatch):
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not any(b.key == "data_existing_manifest_shortcut" for b in app.button)

    _source(app).set_value("Conninfpy Zenodo example").run()
    assert not app.exception
    assert any("available only in the local app" in info.value for info in app.info)
    assert not any(t.label == FOLDER_LABEL for t in app.text_input)
    assert not any(s.label in {"Study", "Atlas", "Analysis"} for s in app.selectbox)
    assert not any(b.key == "load_dataset_btn" for b in app.button)

    _source(app).set_value("Import data").run()
    assert not app.exception
    assert not any(t.label == "Path to your manifest.yaml" for t in app.text_input)
    assert any(m.value == "##### Upload data" for m in app.markdown)

    _source(app).set_value("Built-in demos").run()
    assert not app.exception
    assert _select(app, "Select Template Structure").options == ["ABIDE-mini", "OpenClose"]


class _InternalLoader:
    name = "InternalFixtureLoader"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def preview(self):
        return DatasetPreview(2, 2, 2, None, "correlation", None, None, ["a", "b"], 1, 0.1)


def test_lab_templates_stay_behind_explicit_opt_in_under_import_data(monkeypatch):
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    monkeypatch.setattr(
        data_ingestion,
        "load_custom_datasets",
        lambda: {"Internal template": {"loader": "InternalFixtureLoader", "params": {}}},
    )
    monkeypatch.setitem(data_ingestion.LOADER_CLASSES, "InternalFixtureLoader", _InternalLoader)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    _source(app).set_value("Built-in demos").run()
    assert "Internal template" not in _select(app, "Select Template Structure").options
    app.button(key="data_existing_manifest_shortcut").click().run()
    assert not app.exception
    opt_in = next(c for c in app.checkbox if c.label == "Use an internal lab template")
    opt_in.set_value(True).run()
    assert not app.exception
    assert _select(app, "Select Template Structure").options == ["Internal template"]
    assert any(m.value == "##### Internal Lab Templates" for m in app.markdown)
    assert _source(app).value == "Import data"


def test_import_data_manifest_path_loads():
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _source(app).set_value("Import data").run()
    next(t for t in app.text_input if t.label == "Path to your manifest.yaml").set_value(
        "datasets/nbs_schizophrenia.yaml"
    ).run()
    assert not app.exception
    assert not app.error
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (27, 74, 74)
    assert app.session_state.dataset_info["manifest_file"].endswith("nbs_schizophrenia.yaml")
    assert app.session_state.dataset_info["mode"] == "Dataset Manifest (data.yaml)"


def test_zenodo_example_loads_a_repository_example_manifest():
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _source(app).set_value("Conninfpy Zenodo example").run()
    assert not app.exception
    picker = _select(app, "Select Example Manifest (.yaml)")
    assert "datasets/nbs_schizophrenia.yaml" in picker.options
    picker.set_value("datasets/nbs_schizophrenia.yaml").run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (27, 74, 74)


def test_paired_figure_alt_names_conditions_units_and_limits_only_where_supported():
    values, pheno = _paired_values()
    fig, meta = paired_condition_mean_figure(values, pheno, "fisher_z")
    plt.close(fig)
    alt = data_ingestion._paired_preview_alt(meta)
    for expected in ("open", "close", "Fisher z", f"{meta['vmin']:.2g}", f"{meta['vmax']:.2g}"):
        assert expected in alt
    # An older st.pyplot must not receive `alt` as an unknown keyword.
    assert data_ingestion._pyplot_kwargs(lambda fig, **kwargs: None, alt) == {}
    declared = "alt" in inspect.signature(st.pyplot).parameters
    assert data_ingestion._pyplot_kwargs(st.pyplot, alt) == ({"alt": alt} if declared else {})
    assert declared, "the project requires Streamlit >= 1.64, which declares alt on st.pyplot"


def test_paired_preview_passes_alt_to_the_installed_pyplot(tmp_path: Path, monkeypatch):
    import functools

    real = st.pyplot
    seen = []

    @functools.wraps(real)
    def recorder(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(st, "pyplot", recorder)
    root = _write_synthetic_open_close(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _open_zenodo(app, root)
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    calls = [kwargs for kwargs in seen if "width" in kwargs]
    assert len(calls) == 1
    assert "open" in calls[0]["alt"] and "close" in calls[0]["alt"] and "Fisher z" in calls[0]["alt"]


def test_catalog_summary_caption_keeps_the_pairing_limitation_to_one_line():
    paired = SimpleNamespace(n_observations=4, n_subjects=2, n_rois=200, pairing=object())
    assert data_ingestion._catalog_summary_caption(paired) == (
        "4 observations · 2 subjects · 200 retained ROIs · Positional pairing · IDs from order file only"
    )
    two_sample = SimpleNamespace(n_observations=27, n_subjects=27, n_rois=74, pairing=None)
    assert data_ingestion._catalog_summary_caption(two_sample) == "27 observations · 27 subjects · 74 retained ROIs"
    unknown = SimpleNamespace(n_observations=None, n_subjects=None, n_rois=None, pairing=None)
    assert data_ingestion._catalog_summary_caption(unknown) == "Unknown observations · Unknown subjects · Unknown retained ROIs"


def test_actions_follow_validation_and_the_settings_hash(tmp_path: Path):
    root = _write_synthetic_open_close(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    # No loader: Import data without a manifest path holds a disabled Load button; Continue does not exist.
    _source(app).set_value("Import data").run()
    assert not app.exception
    load = app.button(key="load_dataset_btn")
    assert load.disabled and load.label == "Load, Preprocess & Validate Data"
    assert not any(b.key == "btn_continue_to_design" for b in app.button)

    _source(app).set_value("Conninfpy Zenodo example").run()
    assert not app.exception
    # Without a folder the repository example is the route: its picker is open in the essential area.
    assert [e.proto.expanded for e in app.get("expander") if e.label == "Or use a repository example manifest"] == [True]

    # An invalid folder is reported and keeps Load disabled.
    folder = next(t for t in app.text_input if t.label == FOLDER_LABEL)
    folder.set_value(str(tmp_path / "missing")).run()
    assert not app.exception
    assert any("Catalogue folder not found" in e.value for e in app.error)
    assert app.button(key="load_dataset_btn").disabled
    empty = tmp_path / "empty"
    empty.mkdir()
    folder.set_value(str(empty)).run()
    assert not app.exception
    assert any("No recognized ConnInfPy study" in e.value for e in app.error)
    assert app.button(key="load_dataset_btn").disabled

    # A valid selection enables Load; the limitation stays visible in one line, details collapsed.
    folder.set_value(str(root)).run()
    assert not app.exception and not app.error
    assert not app.button(key="load_dataset_btn").disabled
    line = next(c for c in app.caption if c.value.startswith("4 observations · 2 subjects · 200 retained ROIs"))
    assert line.value.endswith("Positional pairing · IDs from order file only")
    details = next(e for e in app.get("expander") if e.label == "Pairing and preset details")
    assert details.proto.expanded is False
    assert [e.proto.expanded for e in app.get("expander") if e.label == "Or use a repository example manifest"] == [False]
    assert not any(b.key == "btn_continue_to_design" for b in app.button)

    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (4, 200, 200)
    assert app.button(key="btn_continue_to_design").label == "Continue to Design →"
    summary = next(c for c in app.caption if c.value.startswith("Manifest parsed successfully · Next load: "))
    assert summary.value == "Manifest parsed successfully · Next load: Pearson correlation, Fisher r-to-z, covariance shrinkage auto."
    assert not any("Manifest parsed successfully" in s.value for s in app.success)

    # A changed draft withdraws Continue, says why, and keeps the active dataset.
    _select(app, "Analysis").set_value("custom").run()
    assert not app.exception
    assert not any(b.key == "btn_continue_to_design" for b in app.button)
    assert any("changed the settings" in i.value for i in app.info)
    assert app.session_state.connectivity_data.shape == (4, 200, 200)
    assert _titles(app) == ["**Mean connectivity by condition (Fisher z)**"]

    # The loaded draft again: Continue returns to its slot and opens Design.
    _select(app, "Analysis").set_value("preset:paired").run()
    assert not app.exception
    app.button(key="btn_continue_to_design").click().run()
    assert not app.exception
    assert app.session_state["design:baseline_condition"] == "open"
    assert app.session_state["design:target_condition"] == "close"


def test_invalid_folder_after_a_load_keeps_the_active_dataset_with_a_disabled_load(tmp_path: Path):
    root = _write_synthetic_open_close(tmp_path / "bundle")
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _open_zenodo(app, root)
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    next(t for t in app.text_input if t.label == FOLDER_LABEL).set_value(str(tmp_path / "missing")).run()
    assert not app.exception
    assert any("Catalogue folder not found" in e.value for e in app.error)
    assert app.session_state.connectivity_data.shape == (4, 200, 200)
    # The action slot shows the disabled button; the active dataset keeps its card and preview.
    assert app.button(key="load_dataset_btn").disabled
    assert not any(b.key == "btn_continue_to_design" for b in app.button)
    assert any("changed the settings" in i.value for i in app.info)
    assert _titles(app) == ["**Mean connectivity by condition (Fisher z)**"]
    assert any("Active dataset" in m.value for m in app.markdown)


def test_invalid_manifest_path_reports_the_error_and_keeps_load_disabled():
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    _source(app).set_value("Import data").run()
    assert not app.exception
    assert app.button(key="load_dataset_btn").disabled
    path = next(t for t in app.text_input if t.label == "Path to your manifest.yaml")
    path.set_value("no_such_directory/manifest.yaml").run()
    assert not app.exception
    assert any("Error parsing manifest" in e.value for e in app.error)
    assert app.button(key="load_dataset_btn").disabled
    assert not any(b.key == "btn_continue_to_design" for b in app.button)
    path.set_value("datasets/nbs_schizophrenia.yaml").run()
    assert not app.exception and not app.error
    assert not app.button(key="load_dataset_btn").disabled
