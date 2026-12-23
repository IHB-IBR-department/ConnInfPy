from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from conninfpy.atlas import AtlasInfo
from conninfpy.loaders.manifest import ManifestLoader

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from tests.test_downloaded_study_catalog import (
    _open_catalog,
    _write_abide,
    _write_open_close,
)

APP = Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py"
BNA_KEEP = [roi for roi in range(1, 247) if roi not in {101, 102, 109, 118}]
SCHAEFER_KEEP = pd.read_csv(
    Path(__file__).resolve().parents[1] / "datasets/demo/open_close/schaefer_labels.csv"
)["id"].astype(int).tolist()


def _write_atlas(path: Path, ids: list[int], *, prefix: str = "ROI") -> None:
    pd.DataFrame({
        "id": ids,
        "name": [f"{prefix}_{roi}" for roi in ids],
        "network": [f"Network_{roi % 3}" for roi in ids],
        "x": [float(roi) for roi in ids],
        "y": [float(roi + 1000) for roi in ids],
        "z": [float(roi + 2000) for roi in ids],
        "hemisphere": ["L" if roi % 2 else "R" for roi in ids],
    }).to_csv(path, index=False)


def _mock_bna(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    path = root / "mock_bna246.csv"
    _write_atlas(path, list(range(1, 247)), prefix="BNA")
    from conninfpy.atlas import resources

    real_builtin = resources.builtin_atlas_path

    def resolve(token: str):
        if token == "bna246.csv":
            return path
        return real_builtin(token)

    monkeypatch.setattr(resources, "builtin_atlas_path", resolve)
    return path


def _acceptance_bundle(root: Path) -> Path:
    _write_abide(root / "abide_1")
    _write_open_close(root / "china_open_close", "china", "Brainnetome", keep_rois=BNA_KEEP)
    _write_open_close(root / "ihb_open_close", "ihb", "Brainnetome", keep_rois=BNA_KEEP)
    _write_open_close(
        root / "ihb_open_close", "ihb", "Schaefer200", keep_rois=SCHAEFER_KEEP
    )
    return root


def _assert_active_dataset_summary(app: AppTest) -> None:
    name = app.session_state.dataset_info["name"]
    assert any(
        'class="analysis-context"' in item.value and name in item.value
        for item in app.markdown
    )


def _select_variant(app: AppTest, variant_key: str) -> None:
    """Choose the study first: the Atlas control lists only that study's atlases."""
    next(select for select in app.selectbox if select.label == "Study").set_value(
        variant_key.split(":")[0]
    ).run()
    next(select for select in app.selectbox if select.label == "Atlas").set_value(variant_key).run()


def _load_and_reach_analysis(app: AppTest, variant_key: str) -> None:
    _select_variant(app, variant_key)
    prepare = [button for button in app.button if button.label == "Prepare ABIDE connectivity"]
    if prepare:
        prepare[0].click().run()
    assert not app.button(key="load_dataset_btn").disabled
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    _assert_active_dataset_summary(app)
    assert any(item.key == "workspace_save_download" for item in app.download_button)
    app.button(key="btn_continue_to_design").click().run()
    assert app.session_state.active_tab == "2. Design"
    _assert_active_dataset_summary(app)
    app.button(key="design_continue_analysis").click().run()
    assert app.session_state.active_tab == "3. Analysis"
    _assert_active_dataset_summary(app)
    app.button(key="nav_step_4").click().run()
    assert app.session_state.active_tab == "4. Results"
    # Results without a run is gated: it points back to the design step instead of a summary.
    assert any("Configure and run an analysis" in item.value for item in app.info)
    app.button(key="nav_step_3").click().run()
    assert app.session_state.active_tab == "3. Analysis"


def _assert_no_atlas_mismatch(app: AppTest) -> None:
    assert not any("Atlas/Data Mismatch" in item.value for item in app.error)


@pytest.mark.parametrize("variant_key,expected_rois", [
    ("abide_1:CC200", None),
    ("china_open_close:Brainnetome-246", 242),
    ("ihb_open_close:Brainnetome-246", 242),
    ("ihb_open_close:Schaefer-200", 182),
])
def test_no_sidebar_catalogue_variants_reach_analysis_with_exact_atlas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant_key: str,
    expected_rois: int | None,
) -> None:
    _mock_bna(monkeypatch, tmp_path)
    root = _acceptance_bundle(tmp_path / "bundle")
    app = _open_catalog(root)
    assert not app.sidebar.radio
    _select_variant(app, variant_key)
    if expected_rois is not None:
        assert any(
            f"{expected_rois}/" in item.value and "excluded ROI IDs" in item.value
            for item in app.caption
        )
        assert any("Review retained and excluded ROI correspondence" in item.label for item in app.expander)
    _load_and_reach_analysis(app, variant_key)
    _assert_no_atlas_mismatch(app)
    atlas = app.session_state.dataset_atlas
    if expected_rois is None:
        assert atlas is None
        assert app.session_state.loaded_reference_atlas is None
    else:
        assert atlas is not None and len(atlas) == expected_rois
        assert app.session_state.loaded_reference_atlas is None
        if "Brainnetome" in variant_key:
            assert atlas.label_ids.tolist() == BNA_KEEP
            assert atlas.labels == [f"BNA_{roi}" for roi in BNA_KEEP]
            assert atlas.networks == [f"Network_{roi % 3}" for roi in BNA_KEEP]
            np.testing.assert_array_equal(atlas.coords[:, 0], np.asarray(BNA_KEEP, dtype=float))
        else:
            assert atlas.label_ids.tolist() == SCHAEFER_KEEP


def test_manifest_order_and_keep_filter_data_and_all_metadata_exactly_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = tmp_path / "ihb_open_close"
    _write_open_close(study, "ihb", "Schaefer200", keep_rois=SCHAEFER_KEEP)
    manifest = yaml.safe_load((study / "manifest_schaefer200.yaml").read_text(encoding="utf-8"))
    manifest["paths"]["atlas_metadata"] = "BUILTIN:schaefer200"
    manifest["metadata"] = {"atlas_id": "schaefer_200_yeo7"}
    data_order = list(range(2, 201)) + [1]
    manifest["params"]["atlas_order_ids"] = data_order
    retained_ids = [data_order[position - 1] for position in SCHAEFER_KEEP]
    excluded_ids = [
        roi for position, roi in enumerate(data_order, start=1)
        if position not in SCHAEFER_KEEP
    ]

    from conninfpy.loaders import manifest as module

    calls = 0
    real_filter = module.filter_dataset_rois

    def counted_filter(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_filter(*args, **kwargs)

    monkeypatch.setattr(module, "filter_dataset_rois", counted_filter)
    loader = ManifestLoader.from_dict(manifest, source_root=study)
    preflight = loader.atlas_preflight()
    assert preflight.retained_ids == retained_ids
    assert preflight.excluded_ids == excluded_ids
    assert calls == 0
    loaded = loader.load()
    assert calls == 1

    open_data = np.load(study / "ihb_open_Schaefer200_strategy-4_GSR.npy")
    close_data = np.load(study / "ihb_close_Schaefer200_strategy-4_GSR.npy")
    from conninfpy.connectivity import compute_connectivity

    expected = compute_connectivity([*open_data, *close_data], shrinkage=None)
    keep = np.asarray(SCHAEFER_KEEP) - 1
    expected = expected[:, keep, :][:, :, keep]
    np.testing.assert_allclose(loaded.data, expected)

    full_atlas = AtlasInfo.schaefer_200_yeo7()
    full_ids = [int(value) for value in full_atlas.label_ids.tolist()]
    indices = [full_ids.index(roi) for roi in retained_ids]
    assert loaded.atlas.label_ids.tolist() == retained_ids
    assert loaded.atlas.labels == [full_atlas.labels[index] for index in indices]
    assert loaded.atlas.networks == [full_atlas.networks[index] for index in indices]
    np.testing.assert_array_equal(loaded.atlas.coords, full_atlas.coords[indices])
    assert loaded.atlas.hemisphere == [full_atlas.hemisphere[index] for index in indices]
    assert loaded.provenance["atlas_resolution"]["excluded_ids"] == excluded_ids

    invalid = ManifestLoader.from_dict(
        {**manifest, "params": {**manifest["params"], "keep_rois": [1, 201]}},
        source_root=study,
    )
    with pytest.raises(ValueError, match="No ROIs were dropped silently"):
        invalid.load()


def test_same_row_count_does_not_accept_incompatible_declared_atlas(tmp_path: Path) -> None:
    study = tmp_path / "ihb_open_close"
    _write_open_close(study, "ihb", "Schaefer200", keep_rois=SCHAEFER_KEEP)
    _write_atlas(study / "wrong.csv", list(range(1, 201)), prefix="Wrong")
    manifest = yaml.safe_load((study / "manifest_schaefer200.yaml").read_text(encoding="utf-8"))
    manifest["paths"]["atlas_metadata"] = "wrong.csv"
    manifest["metadata"] = {"atlas_id": "schaefer_200_yeo7"}
    loader = ManifestLoader.from_dict(manifest, source_root=study)
    with pytest.raises(ValueError, match="Equal row counts do not establish atlas identity"):
        loader.load()


def test_missing_brainnetome_blocks_then_unlabeled_and_mock_installation_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bna_path = _mock_bna(monkeypatch, tmp_path)
    available = False
    from conninfpy.atlas import resources
    real_builtin = resources.builtin_atlas_path

    def resolve(token: str):
        if token == "bna246.csv":
            return bna_path if available else None
        return real_builtin(token)

    monkeypatch.setattr(resources, "builtin_atlas_path", resolve)
    root = _acceptance_bundle(tmp_path / "bundle")
    app = _open_catalog(root)
    variant = "china_open_close:Brainnetome-246"
    _select_variant(app, variant)
    assert any("unavailable" in item.value for item in app.error)
    assert app.button(key="load_dataset_btn").disabled
    app.radio(key="atlas_mode").set_value("No atlas metadata").run()
    _load_and_reach_analysis(app, variant)
    assert app.session_state.dataset_atlas is None
    assert app.session_state.loaded_reference_atlas is None
    _assert_no_atlas_mismatch(app)

    app.button(key="nav_step_1").click().run()
    available = True
    app.run()
    app.radio(key="atlas_mode").set_value("Dataset metadata").run()
    assert any("242/246 ROIs retained" in item.value for item in app.caption)
    _load_and_reach_analysis(app, variant)
    assert app.session_state.dataset_atlas.label_ids.tolist() == BNA_KEEP
    _assert_no_atlas_mismatch(app)


def test_dataset_switching_clears_previous_atlas_and_unlabeled_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_bna(monkeypatch, tmp_path)
    root = _acceptance_bundle(tmp_path / "bundle")
    app = _open_catalog(root)
    china = "china_open_close:Brainnetome-246"
    _load_and_reach_analysis(app, china)
    assert app.session_state.dataset_atlas.label_ids.tolist() == BNA_KEEP

    app.button(key="nav_step_1").click().run()
    schaefer = "ihb_open_close:Schaefer-200"
    _select_variant(app, schaefer)
    assert app.radio(key="atlas_mode").value == "Dataset metadata"
    assert any("182/200 ROIs retained" in item.value for item in app.caption)
    _load_and_reach_analysis(app, schaefer)
    assert app.session_state.dataset_atlas.label_ids.tolist() == SCHAEFER_KEEP

    app.button(key="nav_step_1").click().run()
    _load_and_reach_analysis(app, "abide_1:CC200")
    assert app.session_state.dataset_atlas is None
    assert app.session_state.loaded_reference_atlas is None
    _assert_no_atlas_mismatch(app)

    app.button(key="nav_step_1").click().run()
    _load_and_reach_analysis(app, china)
    assert app.session_state.dataset_atlas.label_ids.tolist() == BNA_KEEP


def test_main_screen_controls_do_not_require_sidebar() -> None:
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.sidebar.radio
    assert not app.sidebar.get("file_uploader")
    assert app.radio(key="atlas_mode").value == "Bundled atlas"
    assert any(item.key == "workspace_restore_upload" for item in app.get("file_uploader"))
    app.button(key="nav_docs_btn").click().run()
    assert app.session_state.active_tab == "6. Workspace Documentation"
    app.button(key="docs_back_to_analyze_btn").click().run()
    assert not app.exception
