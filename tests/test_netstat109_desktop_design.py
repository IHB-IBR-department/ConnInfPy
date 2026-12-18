"""NETSTAT-109 desktop layout, toolbar, banner and shared-scale regressions.

The screenshots and graphical abstract are durable evidence in the project vault;
these tests pin the implementation-level contracts exercised by that evidence.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from conninfpy.app.components.data_ingestion import synthetic_group_mean_figure
from conninfpy.app.utils import helpers, workspace

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"
BANNER_PNG = REPO / "conninfpy" / "app" / "assets" / "conninf_workflow_banner_strip.png"


def _run_default(monkeypatch):
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    return app


def test_desktop_toolbar_exposes_entries_and_sidebar_is_absent(monkeypatch):
    app = _run_default(monkeypatch)
    buttons = {button.key: button.label for button in app.button}
    assert buttons["nav_entry_analyze"] == "Analyze"
    assert buttons["nav_entry_visualize"] == "Visualize"
    assert buttons["nav_docs_btn"] == "Help"
    assert {"nav_step_1", "nav_step_2", "nav_step_3", "nav_step_4"} <= set(buttons)
    assert app.sidebar.radio == []
    assert app.sidebar.button == []
    assert app.sidebar.checkbox == []
    assert app.sidebar.get("file_uploader") == []

    source = APP.read_text(encoding="utf-8")
    assert 'initial_sidebar_state="collapsed"' in source
    assert "st.sidebar" not in source
    assert "st.sidebar" not in (REPO / "conninfpy/app/utils/atlas_prepare.py").read_text(encoding="utf-8")
    assert 'data_source_bar' in (REPO / "conninfpy/app/components/data_ingestion.py").read_text(encoding="utf-8")


def test_step_navigation_marks_active_and_completed_states(monkeypatch):
    app = _run_default(monkeypatch)
    assert next(b for b in app.button if b.key == "nav_step_1").label == "1. Data"
    next(r for r in app.radio if r.label == "Data source").set_value("Built-in demos").run()
    app.radio(key="atlas_mode").set_value("No atlas metadata").run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert "✓" in next(b for b in app.button if b.key == "nav_step_1").label
    # The action buttons are distinct from the four navigation tabs.
    assert next(b for b in app.button if b.key == "nav_step_2").label == "2. Design"
    app.button(key="nav_step_2").click().run()
    assert not app.exception
    assert app.session_state.active_tab == "2. Design"
    assert "✓" in next(b for b in app.button if b.key == "nav_step_1").label
    assert next(b for b in app.button if b.key == "nav_step_2").label == "2. Design"


def test_synthetic_mean_matrices_share_actual_normalization_and_actual_group_labels():
    values = np.zeros((5, 4, 4), dtype=float)
    values[0] = np.array([
        [0.0, 0.2, -0.1, 0.4],
        [0.2, 0.0, 0.3, -0.2],
        [-0.1, 0.3, 0.0, 0.15],
        [0.4, -0.2, 0.15, 0.0],
    ])
    values[1] = values[0] * 0.5
    values[2] = -values[0] * 0.25
    values[3] = values[0] * 0.75
    values[4] = values[0] * 0.1
    pheno = pd.DataFrame({"group": [2, 2, 2, 7, 7]})

    fig, meta = synthetic_group_mean_figure(values, pheno, "fisher_z")
    assert fig is not None and meta is not None
    try:
        image_a, image_b = meta["images"]
        # Actual normalization is shared, independent of how many colorbars exist.
        assert image_a.norm is image_b.norm
        np.testing.assert_allclose(
            image_a.cmap(np.linspace(0.0, 1.0, 256)),
            image_b.cmap(np.linspace(0.0, 1.0, 256)),
        )
        np.testing.assert_allclose(image_a.get_clim(), image_b.get_clim())
        np.testing.assert_allclose(image_a.get_clim(), (-meta["vmax"], meta["vmax"]))
        assert meta["vmin"] == -meta["vmax"] and meta["vmax"] >= 0.5
        assert len(fig.axes) == 3  # two matrices + one shared colorbar axis
        assert meta["colorbar"].mappable is image_b
        # Identical scalar values map to identical RGBA in both panels.
        for scalar in (-0.25, 0.0, 0.2):
            assert image_a.to_rgba(scalar) == image_b.to_rgba(scalar)
        assert image_a.to_rgba(0.2) != image_a.to_rgba(-0.2)
        # Titles and group counts follow the phenotype coding, not a hard-coded 0/1 label.
        assert meta["groups"] == [{"code": 2, "n": 3}, {"code": 7, "n": 2}]
        assert meta["axes"][0].get_title() == "Group 2 · n = 3"
        assert meta["axes"][1].get_title() == "Group 7 · n = 2"
        assert meta["colorbar"].ax.get_ylabel() == "Fisher z"
    finally:
        plt.close(fig)


def test_synthetic_mean_matrices_label_correlation_scale():
    values = np.zeros((2, 3, 3), dtype=float)
    values[0, 0, 1] = values[0, 1, 0] = 0.3
    values[1, 1, 2] = values[1, 2, 1] = -0.2
    pheno = pd.DataFrame({"group": [0, 1]})
    fig, meta = synthetic_group_mean_figure(values, pheno, "correlation")
    try:
        assert meta["unit"] == "correlation r"
        assert meta["colorbar"].ax.get_ylabel() == "correlation r"
        assert meta["groups"] == [{"code": 0, "n": 1}, {"code": 1, "n": 1}]
    finally:
        plt.close(fig)


def test_synthetic_generation_follows_all_settings_and_continue_requires_validation(monkeypatch):
    app = _run_default(monkeypatch)
    assert next(b for b in app.button if b.key == "generate_dataset_btn").label == "Generate Synthetic Dataset"
    assert not any(b.key == "btn_continue_to_design" for b in app.button)
    app.radio(key="atlas_mode").set_value("No atlas metadata").run()
    next(n for n in app.number_input if n.label == "Number of ROIs / Nodes").set_value(10).run()
    next(n for n in app.number_input if n.label == "Group 0 size").set_value(10).run()
    next(n for n in app.number_input if n.label == "Group 1 size").set_value(20).run()
    app.button(key="generate_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (30, 10, 10)
    assert app.session_state.pheno_df["group"].value_counts().to_dict() == {1: 20, 0: 10}
    assert any("Mean connectivity (Fisher z)" in m.value for m in app.markdown)
    assert any("Signal is introduced in Group 1 relative to Group 0" in c.value for c in app.caption)
    assert not any("Group 2" in c.value for c in app.caption)
    assert app.button(key="btn_continue_to_design").label == "Continue to Design →"
    assert app.button(key="generate_dataset_btn").label == "↻ Generate again"

    # A changed draft is visible as a draft and no longer offers Continue to Design.
    next(n for n in app.number_input if n.label == "Group 1 size").set_value(25).run()
    assert app.session_state.current_settings_hash != app.session_state.loaded_settings_hash
    assert not any(b.key == "btn_continue_to_design" for b in app.button)
    assert app.button(key="generate_dataset_btn").label == "↻ Generate with new settings"
    assert any("Draft differs from the active dataset" in c.value for c in app.caption)
    assert app.session_state.connectivity_data.shape == (30, 10, 10)

    app.button(key="generate_dataset_btn").click().run()
    assert not app.exception
    assert app.button(key="btn_continue_to_design").label == "Continue to Design →"
    app.button(key="btn_continue_to_design").click().run()
    assert not app.exception
    assert app.session_state.active_tab == "2. Design"


def test_atlas_preparation_consent_and_readiness_are_inline(monkeypatch, tmp_path):
    monkeypatch.setenv("CONNINFPY_ATLAS_DIR", str(tmp_path / "empty_atlases"))
    app = _run_default(monkeypatch)
    assert app.sidebar.checkbox == []
    assert app.sidebar.button == []
    assert any(c.key == "atlas_license_accepted" for c in app.checkbox)
    assert any(b.key == "btn_bna_download" for b in app.button)
    assert any(b.key == "btn_bna_from_local" for b in app.button)
    assert any(e.label == "Atlas metadata for the next load" for e in app.expander)
    assert any(e.label == "Atlas readiness checklist" for e in app.expander)
    assert "sidebar" not in helpers.HELP_TEXT["atlas_preparation"].lower()
    assert "Data" in helpers.HELP_TEXT["atlas_preparation"]


def test_banner_packages_original_strip_pixels_with_accessible_alt(monkeypatch):
    from PIL import Image

    assert BANNER_PNG.is_file()
    asset = Image.open(BANNER_PNG).convert("RGB")
    assert asset.size == (1536, 210)
    assert np.asarray(asset).sum() > 0
    assert hashlib.sha256(np.asarray(asset, dtype=np.uint8).tobytes()).hexdigest() == (
        "36e65842aa3cf9003170e92d2c00b7f5b9c43f5916d7d3d6b4d5d95d4fed6356"
    )
    data = base64.b64decode(workspace._workflow_banner_data())
    assert data == BANNER_PNG.read_bytes()
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "app/assets/*.png" in pyproject
    assert "app/assets/*.svg" not in pyproject
    assert not (REPO / "conninfpy" / "app" / "assets" / "conninf_pipeline_banner.svg").exists()
    assert not (REPO / "conninfpy" / "app" / "assets" / "conninf_pipeline_banner.png").exists()

    app = _run_default(monkeypatch)
    banner_markup = [
        m.value for m in app.markdown
        if "workspace-banner" in m.value and "data:image/png;base64," in m.value
    ]
    assert len(banner_markup) == 1
    markup = banner_markup[0]
    assert 'alt="ConnInfPy workflow illustration' in markup
    for term in ("brain", "connectivity matrices", "connectogram"):
        assert term in markup
    assert "app-brand" not in markup  # toolbar stays separate from artwork


def test_visualize_keeps_toolbar_and_has_no_workspace_uploader(monkeypatch):
    app = _run_default(monkeypatch)
    app.button(key="nav_entry_visualize").click().run()
    assert not app.exception
    assert app.session_state.entry_mode == "Visualize"
    labels = {b.key: b.label for b in app.button}
    assert labels["nav_entry_analyze"] == "Analyze"
    assert labels["nav_entry_visualize"] == "Visualize"
    assert labels["nav_docs_btn"] == "Help"
    assert not any(key.startswith("nav_step_") for key in labels)
    assert app.sidebar.radio == []
    assert app.sidebar.get("file_uploader") == []
    assert not any(u.key == "workspace_restore_upload" for u in app.get("file_uploader"))
    assert any("1 · Matrix" in m.value for m in app.markdown)
    assert not app.subheader
