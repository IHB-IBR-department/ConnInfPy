"""AppTest coverage for the examples / own-data split, the NBS example and the BNA-246 prepare section."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py")


def test_data_tab_two_top_level_sections():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    section = next(r for r in app.radio if r.label == "What would you like to do?")
    assert section.options == ["Explore examples", "Use my own data"]
    mode = next(r for r in app.radio if r.label == "Select Ingestion Method")
    assert "Generate Synthetic Dataset" in mode.options
    assert "Example manifests (datasets/)" in mode.options
    assert "Dataset Manifest (data.yaml)" not in mode.options
    section.set_value("Use my own data").run()
    assert not app.exception
    # Own data renders the manifest path input directly, without a method radio.
    assert not any(r.label == "Select Ingestion Method" for r in app.radio)
    path_input = next(t for t in app.text_input if t.label == "Path to your manifest.yaml")
    assert path_input.value == ""
    assert any(b.key == "btn_inspect_folder_manifest" for b in app.button)


def test_own_data_manifest_path_loads():
    app = AppTest.from_file(APP, default_timeout=300).run()
    assert not app.exception
    next(r for r in app.radio if r.label == "What would you like to do?").set_value("Use my own data").run()
    next(t for t in app.text_input if t.label == "Path to your manifest.yaml").set_value("datasets/nbs_schizophrenia.yaml").run()
    assert not app.exception
    assert not app.error
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (27, 74, 74)
    assert app.session_state.dataset_info["manifest_file"].endswith("nbs_schizophrenia.yaml")


def test_example_manifest_option_loads():
    app = AppTest.from_file(APP, default_timeout=300).run()
    next(r for r in app.radio if r.label == "Select Ingestion Method").set_value("Example manifests (datasets/)").run()
    assert not app.exception
    picker = next(s for s in app.selectbox if s.label == "Select Example Manifest (.yaml)")
    assert "datasets/nbs_schizophrenia.yaml" in picker.options
    picker.set_value("datasets/nbs_schizophrenia.yaml").run()
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (27, 74, 74)


def test_restored_own_data_mode_selects_own_data_section():
    """A stored own-data ingestion method (e.g. a restored workspace) keeps its section."""
    app = AppTest.from_file(APP, default_timeout=120)
    # Simulate a restored older workspace: the ingestion method is stored, the
    # section radio (newer than the archive) is not.
    app.session_state["data:select_ingestion_method"] = "Dataset Manifest (data.yaml)"
    app.run()
    assert not app.exception
    section = next(r for r in app.radio if r.label == "What would you like to do?")
    assert section.value == "Use my own data"
    assert any(t.label == "Path to your manifest.yaml" for t in app.text_input)


def test_nbs_schizophrenia_example_loads():
    app = AppTest.from_file(APP, default_timeout=300).run()
    assert not app.exception
    next(r for r in app.radio if r.label == "Select Ingestion Method").set_value("Built-in data").run()
    picker = next(s for s in app.selectbox if s.label == "Select Template Structure")
    assert "NBS-Schizophrenia" in picker.options
    picker.set_value("NBS-Schizophrenia").run()
    assert not app.exception
    app.button(key="load_dataset_btn").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data.shape == (27, 74, 74)
    assert app.session_state.dataset_info["dataset_choice"] == "NBS-Schizophrenia"


def test_atlas_prepare_section_local_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("CONNINFPY_ATLAS_DIR", str(tmp_path / "empty_atlases"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert any(c.key == "atlas_license_accepted" for c in app.checkbox)
    assert any(b.key == "btn_bna_download" for b in app.button)
    assert any(b.key == "btn_bna_from_local" for b in app.button)


def test_atlas_prepare_section_hidden_in_public_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("CONNINFPY_ATLAS_DIR", str(tmp_path / "empty_atlases"))
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert not any(c.key == "atlas_license_accepted" for c in app.checkbox)
    assert not any(b.key == "btn_bna_download" for b in app.button)
