"""Shared desktop navigation and density regressions for NETSTAT-112."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from conninfpy.atlas import AtlasInfo

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"


def _stack(n=8, regions=4):
    rng = np.random.default_rng(112)
    values = rng.normal(size=(n, regions, regions))
    values = (values + values.transpose(0, 2, 1)) / 2
    for matrix in values:
        np.fill_diagonal(matrix, 0)
    return values


def _app(active_tab="3. Analysis", extra=None):
    values = _stack()
    atlas = AtlasInfo(
        labels=[f"ROI{i}" for i in range(values.shape[-1])],
        networks=["Vis"] * values.shape[-1],
        coords=np.column_stack([np.arange(values.shape[-1]) * 15.0, np.zeros(values.shape[-1]), np.zeros(values.shape[-1])]),
    )
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state.connectivity_data = values
    app.session_state.connectivity_data_kind = "fisher_z"
    app.session_state.pheno_df = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(len(values))],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    app.session_state.dataset_info = {"name": "Layout fixture", "n_subjects": 8, "atlas": "Fixture atlas"}
    app.session_state.loaded_reference_atlas = atlas
    app.session_state.loaded_atlas_signature = "fixture"
    app.session_state.loaded_settings_hash = "fixture"
    app.session_state.active_tab = active_tab
    for key, value in (extra or {}).items():
        app.session_state[key] = value
    return app


def test_full_banner_is_limited_to_initial_data():
    initial = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not initial.exception
    assert any('<header class="workspace-banner">' in item.value for item in initial.markdown)

    initial.button(key="nav_entry_visualize").click().run()
    assert not initial.exception
    assert not any('<header class="workspace-banner">' in item.value for item in initial.markdown)

    analysis = _app().run()
    assert not analysis.exception
    assert not any('<header class="workspace-banner">' in item.value for item in analysis.markdown)


def test_dataset_advisories_keep_compact_conclusions_and_complete_details():
    descriptive = (
        "Observed empirical distributions of n_valid_tr differ by group_interest "
        "(autism: mean=163.9, range=78–236, healthy_control: mean=151.6, range=78–236); "
        "this is descriptive, not a significance test. Inspect the distributions and "
        "consider this diagnostic as a covariate when appropriate."
    )
    removed = "Removed 1 observation(s) with missing connectivity (ROI 82 in 1)."
    app = _app(extra={"dataset_load_notes": [descriptive, removed]}).run()

    assert not app.exception
    visible = "\n".join(item.value for item in app.markdown)
    assert "Descriptive diagnostic, not a significance test: n_valid_tr differ by group_interest." in visible
    assert "Removed 1 observation(s) with missing connectivity." in visible
    details = next(item for item in app.expander if item.label == "Dataset diagnostic details")
    assert details.proto.expanded is False
    info = "\n".join(item.value for item in app.info)
    assert descriptive in info
    assert removed in info


def test_completed_run_and_results_navigation_share_the_analysis_action_row():
    app = _app(extra={"inference_result": "completed-result", "edges_df": pd.DataFrame()}).run()
    assert not app.exception
    app.session_state.inference_task.status = "success"
    app.session_state.inference_task.finished_generation = app.session_state.inference_task.generation
    app.run()

    assert not app.exception
    assert len([item for item in app.button if item.key == "run_inf_new_button"]) == 1
    assert app.button(key="run_inf_new_button").label == "Configure new run"
    assert len([item for item in app.button if item.key == "design_continue_results"]) == 1
    assert len([item for item in app.button if item.key == "analysis_back_to_design"]) == 1


def test_persistent_action_rows_are_scoped_and_have_a_narrow_screen_fallback():
    source = APP.read_text(encoding="utf-8")
    for key in ("data_actions", "design_actions", "analysis_actions", "results_actions"):
        assert f".st-key-{key}" in source
    assert "position: fixed" in source
    assert '[data-testid="stAppViewContainer"]:has(:is(' in source
    assert "height: calc(100dvh - 4rem)" in source
    assert "height: 4rem; box-sizing: border-box" in source
    assert "scroll-padding-top: 3rem" in source
    assert "scroll-margin-bottom: 1rem; scroll-margin-top: 3rem" in source
    assert "position: static" in source
    assert '.st-key-workspace_navigation' in source
    assert '[data-testid="stLayoutWrapper"]:has(> .st-key-workspace_navigation)' in source
    assert "position: sticky" in source

    components = REPO / "conninfpy" / "app" / "components"
    assert 'key="data_actions"' in (components / "data_ingestion.py").read_text(encoding="utf-8")
    design = (components / "design_views.py").read_text(encoding="utf-8")
    assert 'key="design_actions"' in design
    assert 'key="analysis_actions"' in design
    assert 'key="results_actions"' in (components / "inference_results.py").read_text(encoding="utf-8")
