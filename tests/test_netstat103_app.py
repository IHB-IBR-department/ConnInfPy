"""Analyze navigation, dataset selection, and completed-run lineage regressions."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from conninfpy.app.components import data_ingestion
from conninfpy.app.utils.cli_export import build_analyze_export_plan
from conninfpy.app.utils.workspace import ANALYSIS_TAB, DESIGN_TAB, RESULTS_TAB
from conninfpy.loaders.base import DatasetPreview
from conninfpy.results import InferenceResult

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"


class _InternalLoader:
    name = "InternalFixtureLoader"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def preview(self):
        return DatasetPreview(2, 2, 2, None, "correlation", None, None, ["a", "b"], 1, 0.1)


def _source(app, value):
    next(r for r in app.radio if r.label == "Data source").set_value(value).run()


def _load_abide():
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    next(r for r in app.radio if r.label == "Data source").set_value("Built-in demos").run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.dataset_info["name"] == "ABIDE-mini"
    return app


def test_dataset_categories_hide_lab_templates_except_explicit_internal_access(monkeypatch):
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    monkeypatch.setattr(
        data_ingestion,
        "load_custom_datasets",
        lambda: {"Internal template": {"loader": "InternalFixtureLoader", "params": {}}},
    )
    monkeypatch.setitem(data_ingestion.LOADER_CLASSES, "InternalFixtureLoader", _InternalLoader)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    source = next(r for r in app.radio if r.label == "Data source")
    assert source.options == ["Synthetic", "Built-in demos", "Conninfpy Zenodo example", "Import data"]
    source.set_value("Built-in demos").run()
    picker = next(s for s in app.selectbox if s.label == "Select Template Structure")
    assert "Internal template" not in picker.options
    assert {"ABIDE-mini", "OpenClose", "NBS-Schizophrenia"} <= set(picker.options)

    app.button(key="data_existing_manifest_shortcut").click().run()
    assert any(t.label == "Path to your manifest.yaml" for t in app.text_input)
    opt_in = next(c for c in app.checkbox if c.label == "Use an internal lab template")
    opt_in.set_value(True).run()
    assert not app.exception
    internal = next(s for s in app.selectbox if s.label == "Select Template Structure")
    assert internal.options == ["Internal template"]


def test_cloud_dataset_choices_and_empty_catalogue_have_no_lab_or_manifest_actions(monkeypatch):
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(r for r in app.radio if r.label == "Data source").set_value("Built-in demos").run()
    picker = next(s for s in app.selectbox if s.label == "Select Template Structure")
    assert picker.options == ["ABIDE-mini", "OpenClose"]
    assert not any(b.key == "data_existing_manifest_shortcut" for b in app.button)

    _source(app, "Conninfpy Zenodo example")
    assert not app.exception
    assert not any(b.key == "load_dataset_btn" for b in app.button)
    assert any("local app" in i.value and "manifest" in i.value for i in app.info)
    _source(app, "Import data")
    assert not app.exception
    assert app.get("file_uploader")
    assert not any("Internal template" in s.options for s in app.selectbox)


def test_stale_result_hides_details_exports_and_visualize_handoff():
    p = np.ones((4, 4))
    result = InferenceResult(p, p.copy(), method="tstat", tested_tail="positive")
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state.connectivity_data = np.zeros((4, 4, 4))
    app.session_state.pheno_df = pd.DataFrame({"subject_id": list("abcd"), "group": [0, 0, 1, 1]})
    app.session_state.inference_result = result
    app.session_state.edges_df = pd.DataFrame()
    app.session_state.loaded_settings_hash = "replacement-data"
    app.session_state.loaded_atlas_signature = "replacement-atlas"
    app.session_state.run_plan = {
        "method": "tstat",
        "alpha": 0.05,
        "tested_tail": "positive",
        "loaded_settings_hash": "original-data",
        "active_atlas_signature": "original-atlas",
    }
    app.session_state.active_tab = RESULTS_TAB
    app.run()
    assert not app.exception
    assert any("not current" in w.value for w in app.warning)
    assert not any(b.key == "results_open_in_visualize" for b in app.button)
    assert not any(d.key == "archive_export_download" for d in app.get("download_button"))


def test_abide_example_run_export_draft_edit_and_visualize_handoff():
    app = _load_abide()
    app.button(key="btn_continue_to_design").click().run()
    assert app.session_state.active_tab == DESIGN_TAB
    assert not any(b.key == "run_inference_btn" for b in app.button)
    # Model controls live on Design; inference controls live on Analysis.
    next(
        s for s in app.selectbox
        if s.key == "design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff"
    ).set_value(False).run()
    direction = app.selectbox(key="design:hypothesis_direction")
    one_sided = next(o for o in direction.options if o.startswith("One-sided:"))
    direction.set_value(one_sided).run()
    app.button(key="design_continue_analysis").click().run()
    assert app.session_state.active_tab == ANALYSIS_TAB
    assert not app.exception
    next(s for s in app.selectbox if s.key == "design:select_method_profile").set_value(
        "Diagnostic baseline (t-stat max-permutation)"
    ).run()
    next(r for r in app.radio if r.label == "Permutation budget").set_value("Custom").run()
    next(n for n in app.number_input if n.label == "Number of Permutations (B)").set_value(10).run()
    next(c for c in app.checkbox if c.label == "Parallel Execution (Multiprocessing)").set_value(False).run()
    app.button(key="run_inference_btn").click().run()

    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        task = app.session_state.inference_task
        if task.status == "failed":
            raise AssertionError(task.error)
        if app.session_state.active_tab == RESULTS_TAB:
            break
        time.sleep(0.1)
        app.run()
    assert app.session_state.active_tab == RESULTS_TAB
    assert not app.exception
    result = app.session_state.inference_result
    completed_plan = app.session_state.run_plan
    assert result is not None
    assert completed_plan["method"] == "tstat"
    assert completed_plan["n_permutations"] == 10
    assert completed_plan["alpha"] == 0.05
    assert completed_plan["tested_tail"] in {"positive", "negative"}

    app.button(key="nav_step_3").click().run()
    assert not app.exception
    assert app.session_state.active_tab == ANALYSIS_TAB
    next(s for s in app.selectbox if s.key == "design:significance_level_alpha").set_value(0.1).run()
    assert app.session_state.inference_result is result
    assert app.session_state.run_plan is completed_plan
    assert completed_plan["alpha"] == 0.05
    app.button(key="nav_step_4").click().run()
    assert not app.exception
    # Results and exports keep the completed run's α (0.05), not the edited draft (0.1).
    assert any("Detections at α = 0.05" in c.value for c in app.caption)

    export = build_analyze_export_plan(
        app.session_state.run_plan,
        app.session_state.dataset_info,
        result=result,
        project_root=REPO,
        public_mode=False,
    )
    assert export.yaml_status == "replayable", export.yaml_reasons
    assert export.yaml_config["alpha"] == 0.05
    assert export.yaml_config["inference"]["n_permutations"] == 10
    assert export.yaml_config["inference"]["tested_tail"] == completed_plan["tested_tail"]
    assert any(d.key == "step3_results_yaml_dl" for d in app.get("download_button"))

    handoff_button = app.button(key="results_open_in_visualize")
    assert handoff_button.disabled is False
    handoff_button.click().run()
    assert not app.exception
    assert app.session_state.entry_mode == "Visualize"
    handoff = app.session_state.visualize_handoff
    assert handoff["alpha"] == 0.05
    assert handoff["provenance"]["method"] == "TSTAT"
    assert set(handoff["tails"]) == {completed_plan["tested_tail"]}
