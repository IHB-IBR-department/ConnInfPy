"""Local study draft inspection, validation, and Design handoff regressions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from conninfpy.app.components import data_ingestion
from conninfpy.app.utils.workspace import DESIGN_TAB

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"


def _matrix(value: float) -> np.ndarray:
    array = np.full((3, 3), 0.1)
    array[0, 1] = array[1, 0] = value
    np.fill_diagonal(array, 1.0)
    return array


def _study(tmp_path: Path) -> Path:
    study = tmp_path / "study"
    study.mkdir()
    for index, subject in enumerate(("01", "02")):
        np.save(study / f"sub-{subject}.npy", _matrix(0.2 + index * 0.1))
    pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "group": [0, 1]}).to_csv(
        study / "participants.tsv", sep="\t", index=False
    )
    return study


def _open_your_data() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(r for r in app.radio if r.label == "What would you like to do?").set_value("Your data").run()
    return app


def _inspect_path(app: AppTest, study: Path) -> None:
    next(t for t in app.text_input if t.label == "Study folder or 3D NumPy file path").set_value(str(study)).run()
    app.button(key="btn_inspect_folder_manifest").click().run()
    assert not app.exception


def _apply_and_validate(app: AppTest) -> None:
    next(c for c in app.checkbox if c.label == "Continue without atlas labels; use ROI indices only").set_value(True).run()
    next(b for b in app.button if b.label == "Apply review decisions to draft").click().run()
    assert not app.exception
    next(b for b in app.button if b.label == "Revalidate draft").click().run()
    assert app.session_state["wizard_draft_loader"] is not None, [error.value for error in app.error]
    assert not app.exception


def test_local_draft_edits_invalidate_validation_and_load_reaches_design_without_yaml(tmp_path: Path, monkeypatch) -> None:
    real_data_editor = data_ingestion.st.data_editor
    replayed_edits = {}

    def data_editor_with_state(frame, *args, **kwargs):
        """Apply edits that Streamlit 1.65 AppTest cannot replay."""
        edited = real_data_editor(frame, *args, **kwargs)
        key = kwargs.get("key")
        state = data_ingestion.st.session_state.get(key) if key else None
        replayed_edits.update((state or {}).get("edited_rows", {}))
        for row, changes in replayed_edits.items():
            for column, value in changes.items():
                edited.loc[int(row), column] = value
        return edited

    monkeypatch.setattr(data_ingestion.st, "data_editor", data_editor_with_state)
    study = _study(tmp_path)
    before = {path.name: path.read_bytes() for path in study.iterdir()}
    app = _open_your_data()
    _inspect_path(app, study)
    assert app.session_state["wizard_draft_inspection"].detected_loader == "ConnectivityMatrixLoader"
    assert len(app.session_state["wizard_draft_inspection"].file_records) == 2
    _apply_and_validate(app)
    assert not (study / "manifest.yaml").exists()

    editor = next(t for t in app.text_area if t.label.startswith("Manifest YAML"))
    editor.set_value(editor.value + "\n# review edit invalidates validation\n").run()
    assert any("Revalidation is required" in warning.value for warning in app.warning)
    assert app.button(key="load_dataset_btn").disabled
    next(b for b in app.button if b.label == "Revalidate draft").click().run()
    assert app.session_state["wizard_draft_loader"] is not None

    editors = app.get("data_editor")
    review = editors[0] if editors else next(
        element for element in app.get("dataframe")
        if element.key and element.key.startswith("wizard_id_review_")
    )
    app.session_state[review.key] = {"edited_rows": {1: {"include": False}}, "added_rows": [], "deleted_rows": []}
    app.run()
    assert any("Revalidation is required" in warning.value for warning in app.warning)
    assert app.button(key="load_dataset_btn").disabled
    next(b for b in app.button if b.label == "Revalidate draft").click().run()
    assert app.session_state["wizard_draft_loader"] is None
    assert any("Apply the current review decisions" in error.value for error in app.error)
    app.session_state[review.key] = {"edited_rows": {1: {"include": True}}, "added_rows": [], "deleted_rows": []}
    app.run()
    next(b for b in app.button if b.label == "Revalidate draft").click().run()

    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (2, 3, 3)
    assert app.session_state.pheno_df["participant_id"].tolist() == ["sub-01", "sub-02"]
    info = app.session_state.dataset_info
    assert info["manifest_source_root"] == str(study)
    assert info["manifest_data"]["params"]["id_corrections"] == {"01": "sub-01", "02": "sub-02"}
    assert info["manifest_file"] is None
    assert info["transient_source"] is False
    assert not (study / "manifest.yaml").exists()
    assert {path.name: path.read_bytes() for path in study.iterdir()} == before

    app.button(key="btn_continue_to_design").click().run()
    assert not app.exception
    assert app.session_state.active_tab == DESIGN_TAB


def test_picker_discloses_transient_staging_cleans_replacement_and_redacts_paths(monkeypatch, tmp_path: Path) -> None:
    study = _study(tmp_path)
    files = [
        SimpleNamespace(name=path.name, getvalue=lambda path=path: path.read_bytes())
        for path in sorted(study.iterdir())
    ]
    original_uploader = data_ingestion.st.file_uploader
    monkeypatch.setattr(
        data_ingestion.st,
        "file_uploader",
        lambda label, *args, **kwargs: files if label == "Study files" else original_uploader(label, *args, **kwargs),
    )
    app = _open_your_data()
    next(r for r in app.radio if r.label == "Study input").set_value("Choose files").run()
    assert any("copies selected bytes" in warning.value for warning in app.warning)
    app.button(key="btn_inspect_folder_manifest").click().run()
    assert not app.exception
    first_root = Path(app.session_state["wizard_draft_inspection"].source_root)
    assert first_root.is_dir()
    app.button(key="btn_inspect_folder_manifest").click().run()
    assert not first_root.exists()
    assert app.session_state["wizard_draft_inspection"].transient is True
    assert not any(
        element.label == "Download source-root manifest.yaml"
        for element in app.get("download_button")
    )
    _apply_and_validate(app)
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    info = app.session_state.dataset_info
    assert info["transient_source"] is True
    assert info["manifest_source_root"] is None
    assert "transient" in info["source"].lower()
    assert str(app.session_state["wizard_draft_inspection"].source_root) not in str(info)
    assert "<session-staged>" in str(info["loader_provenance"])


def test_public_your_data_has_no_study_picker_or_server_paths(monkeypatch) -> None:
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(r for r in app.radio if r.label == "What would you like to do?").set_value("Your data").run()
    assert not app.exception
    assert not any(r.label == "Study input" for r in app.radio)
    assert not any("Study folder" in t.label or "phenotype file path" in t.label for t in app.text_input)
    assert not any(b.key == "btn_inspect_folder_manifest" for b in app.button)
