"""Visualize workspace: inputs, validation, auto-rendering, handoff and public mode."""
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from conninfpy.app.components.visualize_workspace import (
    _SOURCE_ATLAS_IDS,
    _SOURCE_MASKS,
    _SOURCE_PARCELLATION,
    _SOURCE_ROI_TABLE,
    _SOURCE_SPHERES,
    _TARGET_BNA,
)
from conninfpy.app.utils.visualize_handoff import build_visualize_handoff, handoff_block_reason
from conninfpy.plot.external import detect_matrix_kind

APP = Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py"
N = 57
N_EDGES = 85


class NamedBytes(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name


def _example():
    """A 57-region example with exactly 85 pairs, as binary adjacency and as p-values."""
    rng = np.random.default_rng(7)
    adj = np.zeros((N, N), dtype=float)
    pairs = set()
    while len(pairs) < N_EDGES:
        i, j = sorted(rng.choice(N, size=2, replace=False).tolist())
        if i == j:
            continue
        pairs.add((i, j))
    for i, j in sorted(pairs):
        adj[i, j] = adj[j, i] = 1.0
    pvals = np.ones((N, N), dtype=float)
    pvals[adj == 1] = 0.01
    pvals[adj == 0] = 0.6
    ids = [str(v) for v in rng.permutation(np.arange(1, 247))[:N]]
    rois = pd.DataFrame(
        {
            "roi_id": ids,
            "roi_name": [f"{rid}_masked" for rid in ids],
            "group": ["Frontal" if k % 2 == 0 else "Parietal" for k in range(N)],
            "hemisphere": ["L" if k % 2 == 0 else "R" for k in range(N)],
        }
    )
    return adj, pvals, ids, rois


def _csv_bytes(frame):
    return NamedBytes(frame.to_csv(index=False).encode("utf-8"), "rois.csv")


def _matrix_bytes(matrix, name="matrix.csv"):
    text = "\n".join(",".join(f"{v:g}" for v in row) for row in np.asarray(matrix))
    return NamedBytes(text.encode("utf-8"), name)


def _app(uploads=None, **state):
    at = AppTest.from_file(str(APP), default_timeout=240)
    at.session_state["entry_mode"] = "Visualize"
    at.session_state["_visualize_uploads"] = dict(uploads or {})
    for key, value in state.items():
        at.session_state[key] = value
    return at


def _run(at):
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _confirm_interpretation(at, value="pvalue"):
    radios = [r for r in at.radio if r.label == "Confirm interpretation"]
    assert len(radios) == 1 and radios[0].value is None
    radios[0].set_value(value).run()
    assert not at.exception
    return at


def _order_checkbox(at):
    boxes = [c for c in at.checkbox if c.label.startswith("I confirm these")]
    assert len(boxes) == 1
    return boxes[0]


def _confirm_order(at):
    box = _order_checkbox(at)
    assert box.value is False
    box.set_value(True).run()
    assert not at.exception
    return at


def _texts(at):
    return [e.value for e in at.caption] + [e.value for e in at.info] + [e.value for e in at.warning]


def _make_nifti(arr, affine=None):
    import nibabel as nib

    if affine is None:
        affine = np.array(
            [[-2.0, 0, 0, 90.0], [0, 2.0, 0, -126.0], [0, 0, 2.0, -72.0], [0, 0, 0, 1.0]]
        )
    return nib.Nifti1Image(arr, affine)


def _nifti_bytes(arr, name):
    return NamedBytes(gzip.compress(_make_nifti(arr).to_bytes()), name)


def test_binary_example_renders_one_interactive_circle_without_preview_or_draw():
    adj, _pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(adj, "adjacency.csv"), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert [e.value for e in at.error] == []
    assert any("57 regions · 85 selected pairs" in t for t in _texts(at))
    assert any("original regions" in t for t in _texts(at))
    # one interactive circle by default; the static figure and its controls stay behind the export control
    assert {b.label for b in at.download_button} == {"Nodes CSV", "Pairs CSV", "Interactive HTML"}
    assert not any(b.label in ("Preview ROI mapping", "Draw external connectogram") for b in at.button)
    assert len(at.image) == 0
    assert not any(s.label == "Label size (pt)" for s in at.slider)
    assert not any(c.label == "Connected regions only" for c in at.checkbox)
    assert "_visualize_publication_figure" not in at.session_state
    html_default = at.session_state["_visualize_explorer_html"][1]
    assert 'id="cog"' in html_default and "Connectogram" in html_default
    at.checkbox(key="vz_prepare_figure").set_value(True).run()
    assert not at.exception
    assert len(at.image) == 1
    assert {b.label for b in at.download_button} == {"PNG", "SVG", "Nodes CSV", "Pairs CSV", "Interactive HTML"}
    figure = at.session_state["_visualize_publication_figure"][1]
    assert figure["display"].startswith(b"\x89PNG") and figure["png"].startswith(b"\x89PNG")
    assert figure["svg"].lstrip().startswith(b"<?xml")
    data = at.session_state["visualize_result"]
    assert len(data.nodes) == N and len(data.edges) == N_EDGES
    assert data.mode == "custom" and data.matrix_type == "adjacency"
    html = at.session_state["_visualize_explorer_html"][1]
    assert html.startswith("<!doctype html>") and 'id="viz-data"' in html
    assert "https://" not in html and "<script src" not in html


def test_pvalues_need_confirmation_and_select_the_same_pairs():
    adj, pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(pvals, "pvalues.csv"), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert any("ambiguous" in w.value.lower() for w in at.warning)
    assert "visualize_result" not in at.session_state
    _confirm_interpretation(at, "pvalue")
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert len(data.edges) == N_EDGES and data.matrix_type == "pvalue" and data.alpha == 0.05
    assert any("p < 0.05" in t for t in _texts(at))
    binary_pairs = {
        tuple(sorted(p)) for p in at.session_state["visualize_result"].edges[["roi_i", "roi_j"]].to_numpy()
    }
    assert len(binary_pairs) == N_EDGES and all(len(p) == 2 for p in binary_pairs)


def test_threshold_is_strict_and_editable():
    _adj, pvals, _ids, rois = _example()
    pvals[0, 1] = pvals[1, 0] = 0.05  # exact equality must not be selected
    at = _run(_app({"vz_matrix": _matrix_bytes(pvals), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    _confirm_interpretation(at, "pvalue")
    at.number_input(key="vz_alpha").set_value(0.05).run()
    strict = at.session_state["visualize_result"]
    at.number_input(key="vz_alpha").set_value(0.051).run()
    loose = at.session_state["visualize_result"]
    assert len(loose.edges) >= len(strict.edges)
    assert ("1", "2") not in {tuple(sorted(p)) for p in strict.edges[["roi_i", "roi_j"]].to_numpy()}


def test_correlation_matrix_is_never_read_as_probabilities():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(12, 12))
    corr = np.clip((a + a.T) / 2, -0.95, 0.95)
    np.fill_diagonal(corr, 1.0)
    ids = [str(i + 1) for i in range(12)]
    rois = pd.DataFrame({"roi_id": ids, "roi_name": [f"r{i}" for i in ids]})
    at = _run(_app({"vz_matrix": _matrix_bytes(corr), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert any("weighted" in e.value for e in at.error)
    assert "visualize_result" not in at.session_state
    assert detect_matrix_kind(corr).kind == "weighted"


def test_wrong_roi_row_count_is_reported():
    adj, _pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_rois": _csv_bytes(rois.iloc[:56])}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert any("57 rows" in e.value for e in at.error)
    assert "visualize_result" not in at.session_state


def test_asymmetric_matrix_is_rejected():
    adj, _pvals, _ids, rois = _example()
    adj[0, 1], adj[1, 0] = 1.0, 0.0
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert any("not symmetric" in e.value for e in at.error)


def test_changing_inputs_clears_stale_results():
    adj, _pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    first = at.session_state["visualize_result"]
    assert len(first.edges) == N_EDGES
    smaller = adj[:20, :20].copy()
    at.session_state["_visualize_uploads"] = {
        "vz_matrix": _matrix_bytes(smaller),
        "vz_rois": _csv_bytes(rois.iloc[:20].reset_index(drop=True)),
    }
    at.run()
    assert not at.exception
    second = at.session_state["visualize_result"]
    assert second is not first and len(second.nodes) == 20
    assert len(second.edges) == int(smaller.sum() // 2)


def test_native_brainnetome_ids_are_exact_and_separate_from_projection():
    from conninfpy.atlas.resources import atlas_resource_available

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")
    adj, _pvals, ids, _rois = _example()
    ids_file = NamedBytes(("\n".join(ids) + "\n").encode("utf-8"), "brainnetome_ids.txt")
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_ids": ids_file}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ATLAS_IDS).run()
    assert not at.exception
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert data.mode == "native" and len(data.nodes) == N and len(data.edges) == N_EDGES
    assert data.nodes["id"].tolist() == ids
    assert any("native Brainnetome 246" in t for t in _texts(at))
    assert "Brainnetome 246" in [s.value for s in at.selectbox if s.label == "Atlas of the IDs"]


def test_masks_from_folder_are_sorted_and_validated(tmp_path):
    m1 = np.zeros((8, 8, 8), dtype=np.uint8)
    m1[1:3, 1:3, 1:3] = 1
    m2 = np.zeros((8, 8, 8), dtype=np.uint8)
    m2[4:6, 4:6, 4:6] = 1
    _make_nifti(m1).to_filename(tmp_path / "roi_00_left.nii.gz")
    _make_nifti(m2).to_filename(tmp_path / "roi_01_right.nii.gz")
    matrix = np.array([[0, 1], [1, 0]], dtype=float)
    at = _run(_app({"vz_matrix": _matrix_bytes(matrix)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    at.radio(key="vz_masks_way").set_value("Folder on this machine").run()
    at.text_input(key="vz_masks_folder").set_value(str(tmp_path)).run()
    assert not at.exception
    assert "visualize_result" not in at.session_state
    assert any("matrix order" in i.value for i in at.info)
    _confirm_order(at)
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert data.nodes["id"].tolist() == ["roi_00_left", "roi_01_right"]
    assert data.nodes["n_voxels"].tolist() == [8, 8]
    assert list(data.edges.itertuples(index=False, name=None)) == [("roi_00_left", "roi_01_right", 1)]


def test_parcellation_folder_needs_an_explicit_choice(tmp_path):
    img = np.zeros((8, 8, 8), dtype=np.uint8)
    img[1:3, 1:3, 1:3] = 1
    img[4:6, 4:6, 4:6] = 2
    _make_nifti(img).to_filename(tmp_path / "a_parcellation.nii.gz")
    _make_nifti(img).to_filename(tmp_path / "b_parcellation.nii.gz")
    pd.DataFrame({"roi_id": [1, 2], "name": ["Left", "Right"]}).to_csv(tmp_path / "labels.csv", index=False)
    matrix = np.array([[0, 1], [1, 0]], dtype=float)
    at = _run(_app({"vz_matrix": _matrix_bytes(matrix)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_PARCELLATION).run()
    at.radio(key="vz_parcellation_way").set_value("Folder on this machine").run()
    at.text_input(key="vz_parcellation_folder").set_value(str(tmp_path)).run()
    assert not at.exception
    assert "visualize_result" not in at.session_state
    assert any("choose the parcellation image" in i.value.lower() for i in at.info)
    at.selectbox(key="vz_parcel_pick").set_value("b_parcellation.nii.gz").run()
    assert not at.exception
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert data.nodes["id"].tolist() == ["1", "2"]
    assert data.nodes["label"].tolist() == ["Left", "Right"]
    assert data.nodes["n_voxels"].tolist() == [8, 8]


def test_projection_never_guesses_the_mni_space(tmp_path):
    m = np.zeros((8, 8, 8), dtype=np.uint8)
    m[1:3, 1:3, 1:3] = 1
    _make_nifti(m).to_filename(tmp_path / "roi_00.nii.gz")
    matrix = np.array([[0]], dtype=float)
    at = _run(_app({"vz_matrix": _matrix_bytes(matrix)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    at.radio(key="vz_target").set_value(_TARGET_BNA).run()
    at.radio(key="vz_masks_way").set_value("Folder on this machine").run()
    at.text_input(key="vz_masks_folder").set_value(str(tmp_path)).run()
    assert not at.exception
    _confirm_order(at)
    assert any("Select the MNI space" in e.value for e in at.error)
    assert "visualize_result" not in at.session_state


def test_public_mode_blocks_uploads_but_shows_a_handoff(monkeypatch):
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    adj, _pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_rois": _csv_bytes(rois)}))
    assert any("disabled in public mode" in i.value for i in at.info)
    assert "visualize_result" not in at.session_state
    assert not at.get("file_uploader")


def _edge_result(method="tfnbs", **kwargs):
    from conninfpy.results import InferenceResult

    n = 6
    p = np.ones((n, n))
    p[0, 1] = p[1, 0] = 0.004
    q = np.ones((n, n))
    kwargs.setdefault("tested_tail", "positive")
    return InferenceResult(p, q, method=method, n_permutations=100, **kwargs)


def _two_sided_edge_result():
    from conninfpy.results import InferenceResult

    n = 6
    positive = np.ones((n, n))
    positive[0, 1] = positive[1, 0] = 0.004
    positive[2, 3] = positive[3, 2] = 0.02
    negative = np.ones((n, n))
    negative[1, 2] = negative[2, 1] = 0.01
    return InferenceResult(
        positive, negative, method="tfnbs", n_permutations=100, two_tailed=True, tested_tail=None
    )


def test_handoff_carries_provenance_and_refuses_misleading_statistics():
    res = _edge_result()
    handoff = build_visualize_handoff(
        res, atlas=None, alpha=0.05, contrast_name="two_sample_tfnbs", method_name="tfnbs", run_id=1
    )
    assert handoff["tails"].keys() == {"positive"}
    assert handoff["provenance"]["source"] == "Analyze"
    assert handoff["provenance"]["alpha"] == 0.05
    assert handoff["roi_ids"] == [str(i + 1) for i in range(6)]

    component = _edge_result(method="nbs")
    assert component.inference_unit == "component"
    assert "component" in handoff_block_reason(component)
    with pytest.raises(ValueError):
        build_visualize_handoff(
            component, atlas=None, alpha=0.05, contrast_name="c", method_name="cnbs", run_id=2
        )
    two_sided = _two_sided_edge_result()
    assert handoff_block_reason(two_sided) is None


def test_analyze_handoff_renders_in_visualize_with_inference_facts():
    res = _edge_result()
    handoff = build_visualize_handoff(
        res, atlas=None, alpha=0.05, contrast_name="two_sample_tfnbs", method_name="tfnbs", run_id=3
    )
    at = _run(_app(visualize_handoff=handoff))
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert len(data.nodes) == 6 and len(data.edges) == 1
    assert data.matrix_type == "pvalue" and data.p_type == "adjusted"
    assert data.provenance["source"] == "Analyze" and data.provenance["tail"] == "positive"
    assert any("From Analyze: two_sample_tfnbs" in t for t in _texts(at))
    details = next(item for item in at.expander if item.label == "Run and direction details")
    assert any("Corrected p-values as computed by the run." in t for t in _texts(details))
    at.selectbox(key="vz_handoff_source").set_value("My files").run()
    assert not at.exception
    assert "visualize_handoff" not in at.session_state


def test_two_sided_handoff_keeps_joint_alpha_both_directions_and_original_p_values():
    res = _two_sided_edge_result()
    handoff = build_visualize_handoff(
        res, atlas=None, alpha=0.05, contrast_name="two_sample_tfnbs", method_name="tfnbs", run_id=11
    )
    assert set(handoff["tails"]) == {"positive", "negative"}
    np.testing.assert_array_equal(handoff["tails"]["positive"], res["positive"])
    np.testing.assert_array_equal(handoff["tails"]["negative"], res["negative"])
    assert handoff["alpha"] == 0.05
    assert handoff["provenance"]["contrast"] == "two_sample_tfnbs"
    assert handoff["provenance"]["alpha"] == 0.05
    assert handoff["provenance"]["tail_policy"] == "two-sided"
    assert handoff["provenance"]["tested_tail"] is None
    expected_counts = res.n_significant(alpha=0.05)
    assert expected_counts == {"positive": 2, "negative": 1}

    at = _run(_app(visualize_handoff=handoff))
    assert [e.value for e in at.error] == []
    positive = at.session_state["visualize_result"]
    assert len(positive.edges) == expected_counts["positive"]
    assert sorted(positive.edges["p"].tolist()) == [0.004, 0.02]
    assert positive.provenance["tail"] == "positive"
    assert positive.provenance["tail_policy"] == "two-sided"
    assert positive.alpha == 0.05 and positive.p_type == "adjusted"
    texts = _texts(at)
    assert any("joint α = 0.05" in t and "two-sided family" in t for t in texts)
    assert any("positive 2 and negative 1" in t and "one direction at a time" in t for t in texts)

    direction = [s for s in at.selectbox if s.key == "vz_handoff_tail"][0]
    assert direction.label == "Direction filter (two-sided family)"
    assert direction.options == ["positive", "negative"]
    direction.set_value("negative").run()
    assert not at.exception
    negative = at.session_state["visualize_result"]
    assert len(negative.edges) == expected_counts["negative"]
    assert negative.edges["p"].tolist() == [0.01]
    assert negative.provenance["tail"] == "negative"
    assert negative.provenance["tail_policy"] == "two-sided"
    assert negative.alpha == 0.05
    assert np.array_equal(handoff["tails"]["positive"], res["positive"])
    assert np.array_equal(handoff["tails"]["negative"], res["negative"])


def test_results_page_offers_two_sided_handoff_without_one_sided_reinterpretation():
    from streamlit.testing.v1 import AppTest as _AppTest

    def _page():
        import numpy as np
        import streamlit as st
        from conninfpy.app.components.inference_results import _render_visualize_handoff
        from conninfpy.results import InferenceResult

        positive = np.ones((6, 6))
        positive[0, 1] = positive[1, 0] = 0.004
        negative = np.ones((6, 6))
        negative[1, 2] = negative[2, 1] = 0.01
        st.session_state["inference_result"] = InferenceResult(
            positive,
            negative,
            method="tfnbs",
            n_permutations=100,
            two_tailed=True,
            tested_tail=None,
        )
        st.session_state["run_plan"] = {"alpha": 0.05, "method": "tfnbs"}
        _render_visualize_handoff(None)

    at = _AppTest.from_function(_page).run()
    assert not at.exception
    button = at.button(key="results_open_in_visualize")
    assert button.disabled is False
    button.click().run()
    assert not at.exception
    assert at.session_state["entry_mode"] == "Visualize"
    handoff = at.session_state["visualize_handoff"]
    assert set(handoff["tails"]) == {"positive", "negative"}
    assert handoff["provenance"]["tail_policy"] == "two-sided"
    assert handoff["provenance"]["method"] == "TFNBS" and handoff["alpha"] == 0.05


def test_results_page_offers_the_handoff_button_and_switches_mode():
    from streamlit.testing.v1 import AppTest as _AppTest

    def _page():
        import numpy as np
        import streamlit as st
        from conninfpy.app.components.inference_results import _render_visualize_handoff
        from conninfpy.results import InferenceResult

        p = np.ones((6, 6))
        p[0, 1] = p[1, 0] = 0.004
        st.session_state["inference_result"] = InferenceResult(
            p, np.ones((6, 6)), method="tfnbs", n_permutations=100, tested_tail="positive"
        )
        st.session_state["run_plan"] = {"alpha": 0.05, "method": "tfnbs"}
        _render_visualize_handoff(None)

    at = _AppTest.from_function(_page).run()
    assert not at.exception
    button = at.button(key="results_open_in_visualize")
    assert button.disabled is False
    button.click().run()
    assert not at.exception
    assert at.session_state["entry_mode"] == "Visualize"
    handoff = at.session_state["visualize_handoff"]
    assert handoff["provenance"]["method"] == "TFNBS" and handoff["alpha"] == 0.05


def test_blocked_handoff_explains_why():
    from streamlit.testing.v1 import AppTest as _AppTest

    def _blocked_page():
        import numpy as np
        import streamlit as st
        from conninfpy.app.components.inference_results import _render_visualize_handoff
        from conninfpy.results import InferenceResult

        p = np.ones((6, 6))
        st.session_state["inference_result"] = InferenceResult(p, p.copy(), method="nbs", n_permutations=100)
        st.session_state["run_plan"] = {"alpha": 0.05, "method": "nbs"}
        _render_visualize_handoff(None)

    at2 = _AppTest.from_function(_blocked_page).run()
    assert not at2.exception
    assert at2.button(key="results_open_in_visualize").disabled is True
    assert any("component" in c.value for c in at2.caption)


def test_directory_picker_is_detected_and_falls_back_on_older_streamlit():
    from conninfpy.app.components import visualize_workspace as ui

    assert ui._directory_upload_supported() is True

    class OldStreamlit:
        @staticmethod
        def file_uploader(label, type=None, accept_multiple_files=False, key=None, **kwargs):
            return None

    original = ui.st
    try:
        ui.st = OldStreamlit
        assert ui._directory_upload_supported() is False
    finally:
        ui.st = original


def test_masks_folder_picker_sorts_relative_paths_and_needs_order_confirmation():
    m1 = np.zeros((8, 8, 8), dtype=np.uint8)
    m1[1:3, 1:3, 1:3] = 1
    m2 = np.zeros((8, 8, 8), dtype=np.uint8)
    m2[4:6, 4:6, 4:6] = 1
    picked = [
        _nifti_bytes(m2, "masks/roi_01_right.nii.gz"),
        NamedBytes(b"not an image", "masks/readme.txt"),
        _nifti_bytes(m1, "masks/roi_00_left.nii.gz"),
    ]
    matrix = np.array([[0, 1], [1, 0]], dtype=float)
    at = _run(_app({"vz_matrix": _matrix_bytes(matrix), "vz_masks_dir": picked}))
    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    at.radio(key="vz_masks_way").set_value("Select folder").run()
    assert not at.exception
    assert "visualize_result" not in at.session_state
    assert any("matrix order" in i.value for i in at.info)
    assert any("2 file(s) in name order: roi_00_left.nii.gz … roi_01_right.nii.gz" in c.value for c in at.caption)
    _confirm_order(at)
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert data.nodes["id"].tolist() == ["roi_00_left", "roi_01_right"]
    assert data.nodes["n_voxels"].tolist() == [8, 8]


def test_folder_picker_rejects_ambiguous_duplicate_names():
    m = np.zeros((8, 8, 8), dtype=np.uint8)
    m[1:3, 1:3, 1:3] = 1
    picked = [_nifti_bytes(m, "a/roi.nii.gz"), _nifti_bytes(m, "b/roi.nii.gz")]
    matrix = np.array([[0, 1], [1, 0]], dtype=float)
    at = _run(_app({"vz_matrix": _matrix_bytes(matrix), "vz_masks_dir": picked}))
    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    at.radio(key="vz_masks_way").set_value("Select folder").run()
    assert not at.exception
    assert any("share the name roi.nii.gz" in e.value for e in at.error)
    assert "visualize_result" not in at.session_state
    repeated = [_nifti_bytes(m, "masks/roi.nii.gz"), _nifti_bytes(m, "masks/roi.nii.gz")]
    at.session_state["_visualize_uploads"] = {"vz_matrix": _matrix_bytes(matrix), "vz_masks_dir": repeated}
    at.run()
    assert not at.exception
    assert any("same file more than once" in e.value for e in at.error)


def test_parcellation_folder_picker_uses_folder_table_or_companion_file():
    img = np.zeros((8, 8, 8), dtype=np.uint8)
    img[1:3, 1:3, 1:3] = 1
    img[4:6, 4:6, 4:6] = 2
    image = _nifti_bytes(img, "study/parcellation.nii.gz")
    folder_table = NamedBytes(b"roi_id,name\n1,Left\n2,Right\n", "study/labels.csv")
    companion = NamedBytes(b"roi_id,roi_name\n1,First\n2,Second\n", "companion.csv")
    matrix = np.array([[0, 1], [1, 0]], dtype=float)

    at = _run(_app({"vz_matrix": _matrix_bytes(matrix), "vz_parcel_dir": [image, folder_table]}))
    at.selectbox(key="vz_source").set_value(_SOURCE_PARCELLATION).run()
    at.radio(key="vz_parcellation_way").set_value("Select folder").run()
    assert not at.exception
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert data.nodes["label"].tolist() == ["Left", "Right"]

    at2 = _run(
        _app(
            {
                "vz_matrix": _matrix_bytes(matrix),
                "vz_parcel_dir": [image],
                "vz_rois": companion,
            }
        )
    )
    at2.selectbox(key="vz_source").set_value(_SOURCE_PARCELLATION).run()
    at2.radio(key="vz_parcellation_way").set_value("Select folder").run()
    assert not at2.exception
    assert [e.value for e in at2.error] == []
    data2 = at2.session_state["visualize_result"]
    assert data2.nodes["label"].tolist() == ["First", "Second"]
    assert data2.nodes["n_voxels"].tolist() == [8, 8]


def test_interpretation_consent_does_not_carry_over_to_another_matrix():
    _adj, pvals, _ids, rois = _example()
    other = pvals.copy()
    other[0, 1] = other[1, 0] = 0.002
    other[2, 3] = other[3, 2] = 0.001
    at = _run(_app({"vz_matrix": _matrix_bytes(pvals), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    _confirm_interpretation(at, "pvalue")
    first = at.session_state["visualize_result"]
    assert len(first.edges) == N_EDGES

    at.session_state["_visualize_uploads"] = {
        "vz_matrix": _matrix_bytes(other),
        "vz_rois": _csv_bytes(rois),
    }
    at.run()
    assert not at.exception
    assert "visualize_result" not in at.session_state
    assert any("ambiguous" in w.value.lower() for w in at.warning)
    radios = [r for r in at.radio if r.label == "Confirm interpretation"]
    assert len(radios) == 1 and radios[0].value is None
    assert not any(str(k).startswith("vz_confirmation_") and k != radios[0].key for k in at.session_state.keys())

    _confirm_interpretation(at, "pvalue")
    second = at.session_state["visualize_result"]
    upper = np.triu_indices(len(other), 1)
    expected = int((other[upper] < 0.05).sum())
    assert second is not first and len(second.edges) == expected and expected > len(first.edges)


def test_order_confirmation_is_bound_to_files_and_matrix():
    m1 = np.zeros((8, 8, 8), dtype=np.uint8)
    m1[1:3, 1:3, 1:3] = 1
    m2 = np.zeros((8, 8, 8), dtype=np.uint8)
    m2[4:6, 4:6, 4:6] = 1
    folder_a = [_nifti_bytes(m1, "masks/roi_00_left.nii.gz"), _nifti_bytes(m2, "masks/roi_01_right.nii.gz")]
    folder_b = [_nifti_bytes(m1, "masks/roi_00_left.nii.gz"), _nifti_bytes(m1, "masks/roi_01_right.nii.gz")]
    matrix = np.array([[0, 1], [1, 0]], dtype=float)
    other_matrix = np.array([[0, 0], [0, 0]], dtype=float)  # same shape, different contents

    def _uploads(folder, matrix_bytes):
        return {"vz_matrix": matrix_bytes, "vz_masks_dir": list(folder)}

    at = _run(_app(_uploads(folder_a, _matrix_bytes(matrix, "a.csv"))))
    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    at.radio(key="vz_masks_way").set_value("Select folder").run()
    _confirm_order(at)
    first = at.session_state["visualize_result"]
    assert first.nodes["n_voxels"].tolist() == [8, 8]

    # another folder with the same number of files asks again
    at.session_state["_visualize_uploads"] = _uploads(folder_b, _matrix_bytes(matrix, "a.csv"))
    at.run()
    assert not at.exception
    assert "visualize_result" not in at.session_state
    assert _order_checkbox(at).value is False
    _confirm_order(at)
    second = at.session_state["visualize_result"]
    assert second.nodes["n_voxels"].tolist() == [8, 8]

    # another matrix with the same folder asks again
    at.session_state["_visualize_uploads"] = _uploads(folder_b, _matrix_bytes(other_matrix, "b.csv"))
    at.run()
    assert not at.exception
    assert "visualize_result" not in at.session_state
    assert _order_checkbox(at).value is False
    assert not any(str(k).startswith("vz_masks_order_ok_") and k != _order_checkbox(at).key for k in at.session_state.keys())


def test_single_circle_is_full_width_and_can_be_enlarged():
    adj, _pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert "vz_explorer_expand" not in at.session_state
    assert len(at.image) == 0  # no static plot on the default canvas
    assert any(b.label == "Enlarge" for b in at.button)
    # the interactive document is built once for the current inputs
    assert at.session_state["_visualize_explorer_html"][0][0] == id(at.session_state["visualize_result"])
    assert not any("Hover a sector" in c.value for c in at.caption)
    help_expanders = [e for e in at.expander if e.label == "How to read and interact"]
    assert len(help_expanders) == 1
    assert any("hover any sector" in m.value.lower() for m in help_expanders[0].markdown)
    # connected-only belongs to the publication export and keeps every region in the exported tables
    at.checkbox(key="vz_prepare_figure").set_value(True).run()
    at.checkbox(key="vz_connected_only").set_value(True).run()
    assert not at.exception
    data = at.session_state["visualize_result"]
    assert len(data.nodes) == N and len(data.edges) == N_EDGES


def test_matrix_first_then_roi_upload_uses_neutral_guidance_not_error():
    from conninfpy.atlas.resources import atlas_resource_available

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")
    adj, _pvals, ids, rois = _example()
    # 1. Atlas IDs mode with only adjacency.csv uploaded: no red error, inline guidance instead
    at = _run(_app({"vz_matrix": _matrix_bytes(adj, "adjacency.csv")}))
    assert [e.value for e in at.error] == []
    assert any("ROI IDs file" in i.value for i in at.info)
    assert "visualize_result" not in at.session_state

    # 2. Other missing region sources also wait calmly without a red error
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert [e.value for e in at.error] == []
    assert any("ROI table CSV" in i.value for i in at.info)

    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    assert [e.value for e in at.error] == []
    assert any("mask files" in i.value for i in at.info)

    # 3. Switching back to Atlas IDs and supplying brainnetome_ids.txt renders normally
    ids_file = NamedBytes(("\n".join(ids) + "\n").encode("utf-8"), "brainnetome_ids.txt")
    at.session_state["_visualize_uploads"] = {
        "vz_matrix": _matrix_bytes(adj, "adjacency.csv"),
        "vz_ids": ids_file,
    }
    at.selectbox(key="vz_source").set_value(_SOURCE_ATLAS_IDS).run()
    assert not at.exception
    assert [e.value for e in at.error] == []
    data = at.session_state["visualize_result"]
    assert data.mode == "native" and len(data.nodes) == N and len(data.edges) == N_EDGES

    # 4. ROI table path also renders cleanly with Enlarge explorer control present
    at2 = _run(_app({"vz_matrix": _matrix_bytes(adj, "adjacency.csv"), "vz_rois": _csv_bytes(rois)}))
    at2.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert any(b.label == "Enlarge" for b in at2.button)


def test_walkthrough_example_hints_appear_in_help_tooltips():
    at = _run(_app())
    upload_helps = [u.proto.help for u in at.get("file_uploader")]
    assert any("adjacency.csv" in h and "pvalues.csv" in h for h in upload_helps)
    assert any("brainnetome_ids.txt" in h for h in upload_helps)
    assert any("annotations.csv" in h for h in upload_helps)
    source_help = at.selectbox(key="vz_source").proto.help
    for expected in ("brainnetome_ids.txt", "rois.csv", "coordinates.csv", "masks/", "parcellation.nii.gz"):
        assert expected in source_help

    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert any("rois.csv" in u.proto.help for u in at.get("file_uploader"))

    at.selectbox(key="vz_source").set_value(_SOURCE_SPHERES).run()
    assert any("coordinates.csv" in u.proto.help for u in at.get("file_uploader"))

    at.selectbox(key="vz_source").set_value(_SOURCE_MASKS).run()
    assert any("masks/" in u.proto.help for u in at.get("file_uploader"))

    at.selectbox(key="vz_source").set_value(_SOURCE_PARCELLATION).run()
    parcel_helps = [u.proto.help for u in at.get("file_uploader")]
    assert any("parcellation.nii.gz" in h for h in parcel_helps)
    assert any("rois.csv" in h for h in parcel_helps)


def test_publication_label_slider_depends_on_mode_and_clamps_stale_state():
    from conninfpy.atlas.resources import atlas_resource_available

    adj, _pvals, ids, rois = _example()
    # Generic custom mode: 4-16 default 8 step 0.5, key vz_label_size, neutral help
    at = _run(_app({"vz_matrix": _matrix_bytes(adj, "adjacency.csv"), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    at.checkbox(key="vz_prepare_figure").set_value(True).run()
    assert not at.exception
    slider_custom = [s for s in at.slider if s.key == "vz_label_size"][0]
    assert slider_custom.label == "Label size (pt)"
    assert slider_custom.proto.min == 4.0 and slider_custom.proto.max == 16.0
    assert slider_custom.value == 8.0 and slider_custom.proto.step == 0.5
    assert "selected ROI" not in slider_custom.proto.help

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")

    # Switch to native Brainnetome mode with pre-seeded stale out-of-range state on vz_bna_label_size
    ids_file = NamedBytes(("\n".join(ids) + "\n").encode("utf-8"), "brainnetome_ids.txt")
    at.session_state["vz_bna_label_size"] = 20.0
    at.session_state["_visualize_uploads"] = {
        "vz_matrix": _matrix_bytes(adj, "adjacency.csv"),
        "vz_ids": ids_file,
    }
    at.selectbox(key="vz_source").set_value(_SOURCE_ATLAS_IDS).run()
    assert not at.exception
    slider_bna = [s for s in at.slider if s.key == "vz_bna_label_size"][0]
    assert slider_bna.label == "Selected ROI label size (pt)"
    assert slider_bna.proto.min == 14.0 and slider_bna.proto.max == 16.0
    assert slider_bna.value == 16.0  # clamped cleanly instead of crashing or keeping 20.0
    assert at.session_state["_visualize_publication_figure"][0][1] == "native"


def test_upload_ui_defaults_inference_unit_to_edges_and_preserves_explicit():
    adj, _pvals, _ids, rois = _example()
    at = _run(_app({"vz_matrix": _matrix_bytes(adj), "vz_rois": _csv_bytes(rois)}))
    at.selectbox(key="vz_source").set_value(_SOURCE_ROI_TABLE).run()
    assert not at.exception
    assert at.text_input(key="vz_unit").value == "edges"
    assert at.session_state["visualize_result"].inference_unit == "edges"
    assert at.session_state["visualize_result"].correction == "unknown"

    # Setting correction note must never infer inference_unit; blank unit still defaults to "edges"
    at.text_input(key="vz_correction").set_value("NBS FWE").run()
    at.text_input(key="vz_unit").set_value("   ").run()
    assert at.session_state["visualize_result"].inference_unit == "edges"
    assert at.session_state["visualize_result"].correction == "NBS FWE"

    # Every explicit nonblank unit including "unknown" and "edge" is preserved verbatim
    for explicit in ("edge", "component", "block", "unknown"):
        at.text_input(key="vz_unit").set_value(explicit).run()
        assert at.session_state["visualize_result"].inference_unit == explicit


def _bna_handoff_setup(atlas=None, *, n=246):
    from conninfpy.atlas import AtlasInfo
    from conninfpy.results import InferenceResult

    if atlas is None:
        atlas = AtlasInfo.bna_246()
    positive = np.ones((n, n), dtype=float)
    positive[0, 1] = positive[1, 0] = 0.004
    negative = np.ones((n, n), dtype=float)
    if n > 3:
        negative[2, 3] = negative[3, 2] = 0.01
    elif n > 1:
        negative[0, 1] = negative[1, 0] = 0.01
    result = InferenceResult(
        positive, negative, method="tfnbs", n_permutations=100, two_tailed=True, tested_tail=None
    )
    return result, positive, negative


def test_handoff_recognizes_verified_bna_metadata_in_matrix_order_with_both_directions():
    import dataclasses

    from conninfpy.atlas import AtlasInfo, atlas_resource_available
    from conninfpy.app.components.visualize_workspace import _prepare_handoff
    from conninfpy.plot.explorer import explorer_payload

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")
    base = AtlasInfo.bna_246()
    order = np.random.default_rng(13).permutation(len(base))
    atlas = dataclasses.replace(
        base,
        labels=[base.labels[i] for i in order],
        networks=[base.networks[i] for i in order],
        hemisphere=[base.hemisphere[i] for i in order],
        label_ids=base.label_ids[order],
        source="local/cache/rois.csv",  # no "brainnetome" in the source string
    )
    result, positive, negative = _bna_handoff_setup(atlas)
    handoff = build_visualize_handoff(
        result, atlas=atlas, alpha=0.05, contrast_name="two_sample_tfnbs", method_name="tfnbs", run_id=21
    )
    expected_ids = [str(int(v)) for v in base.label_ids[order]]
    expected_labels = [base.labels[i] for i in order]
    assert handoff["native"] is True
    assert handoff["roi_ids"] == expected_ids
    assert handoff["roi_labels"] == expected_labels
    assert set(handoff["tails"]) == {"positive", "negative"}
    np.testing.assert_array_equal(handoff["tails"]["positive"], positive)
    np.testing.assert_array_equal(handoff["tails"]["negative"], negative)
    assert handoff["alpha"] == 0.05
    assert handoff["provenance"]["tail_policy"] == "two-sided"

    matrices = {}
    for tail in ("positive", "negative"):
        matrix_inputs = {
            "matrix": handoff["tails"][tail],
            "alpha": handoff["alpha"],
            "unit": handoff["inference_unit"],
            "correction": handoff["correction"],
            "provenance": dict(handoff["provenance"], tail=tail),
        }
        data = _prepare_handoff(matrix_inputs, handoff)
        assert data.mode == "native"
        assert data.nodes["id"].tolist() == expected_ids
        assert data.nodes["label"].tolist() == expected_labels
        assert data.alpha == 0.05
        matrices[tail] = data
    assert matrices["positive"].edges["p"].tolist() == [0.004]
    assert matrices["negative"].edges["p"].tolist() == [0.01]

    payload = explorer_payload(matrices["positive"])
    assert payload["scaffold"] is True
    assert [node["id"] for node in payload["nodes"]] == expected_ids
    assert [node["full"] for node in payload["nodes"]] == expected_labels
    lobes = {node["lobe"] for node in payload["nodes"]}
    assert lobes == {"Frontal", "Insular", "Limbic", "Occipital", "Parietal", "Subcortical", "Temporal"}
    assert not any(parcel["kind"] == "atlas" for parcel in payload["parcels"])
    assert all(parcel.get("gyrus") for parcel in payload["parcels"])
    assert all(parcel.get("gyrus_name") for parcel in payload["parcels"])


def test_handoff_recognizes_names_only_bna_metadata_by_package_names():
    import dataclasses

    from conninfpy.atlas import AtlasInfo, atlas_resource_available

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")
    base = AtlasInfo.bna_246()
    order = np.arange(len(base))[::-1]
    atlas = dataclasses.replace(
        base,
        labels=[base.labels[i] for i in order],
        networks=[base.networks[i] for i in order],
        hemisphere=[base.hemisphere[i] for i in order],
        label_ids=None,
        source="custom.csv",
    )
    result, _positive, _negative = _bna_handoff_setup(atlas)
    handoff = build_visualize_handoff(
        result, atlas=atlas, alpha=0.05, contrast_name="two_sample_tfnbs", method_name="tfnbs", run_id=22
    )
    assert handoff["native"] is True
    assert handoff["roi_ids"] == [str(int(v)) for v in base.label_ids[order]]
    assert handoff["roi_labels"] == [base.labels[i] for i in order]


def test_handoff_recognizes_packaged_bna_csv_with_default_source():
    import dataclasses

    from conninfpy.atlas import AtlasInfo, atlas_resource_available, atlas_resource_path

    if not atlas_resource_available("bna246.csv") or not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome resources not in the local atlas cache")
    atlas = AtlasInfo.from_csv(atlas_resource_path("bna246.csv"))
    assert "brainnetome" not in str(atlas.source).lower()
    result, _positive, _negative = _bna_handoff_setup(atlas, n=len(atlas))
    handoff = build_visualize_handoff(
        result, atlas=atlas, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=29
    )
    assert handoff["native"] is True
    assert handoff["roi_ids"] == [str(int(v)) for v in atlas.label_ids]
    assert handoff["roi_labels"] == atlas.labels

    order = [200, 1, 56, 246]
    subset = dataclasses.replace(
        atlas,
        labels=[atlas.labels[i - 1] for i in order],
        networks=[atlas.networks[i - 1] for i in order],
        hemisphere=[atlas.hemisphere[i - 1] for i in order],
        coords=atlas.coords[[i - 1 for i in order]],
        label_ids=atlas.label_ids[[i - 1 for i in order]],
        source="subset.csv",
    )
    sub_result, _p, _q = _bna_handoff_setup(subset, n=len(order))
    handoff = build_visualize_handoff(
        sub_result, atlas=subset, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=30
    )
    assert handoff["native"] is True
    assert handoff["roi_ids"] == [str(i) for i in order]
    assert handoff["roi_labels"] == subset.labels
    from conninfpy.app.components.visualize_workspace import _prepare_handoff
    from conninfpy.plot.explorer import explorer_payload

    matrix_inputs = {
        "matrix": handoff["tails"]["positive"],
        "alpha": handoff["alpha"],
        "unit": handoff["inference_unit"],
        "correction": handoff["correction"],
        "provenance": dict(handoff["provenance"], tail="positive"),
    }
    data = _prepare_handoff(matrix_inputs, handoff)
    payload = explorer_payload(data)
    assert payload["scaffold"] is True
    assert [node["id"] for node in payload["nodes"]] == [str(i) for i in order]
    assert sum(1 for parcel in payload["parcels"] if parcel["kind"] == "atlas") == 242


def test_handoff_rejects_fractional_bna_id_truncation():
    from conninfpy.atlas import atlas_resource_available

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")

    class FakeAtlas:
        def __init__(self, label_ids):
            self.labels = ["A8m_L", "A8m_R"]
            self.networks = ["Frontal", "Frontal"]
            self.hemisphere = ["L", "R"]
            self.label_ids = np.asarray(label_ids, dtype=object)
            self.source = "Brainnetome Atlas"

        def __len__(self):
            return len(self.labels)

    result, _p, _q = _bna_handoff_setup(FakeAtlas([1, 2]), n=2)
    for bad_ids in ([1.5, 2], ["1.5", 2], [1.2, 2]):
        handoff = build_visualize_handoff(
            result, atlas=FakeAtlas(bad_ids), alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=31
        )
        assert handoff["native"] is False
    good = build_visualize_handoff(
        result, atlas=FakeAtlas([1, 2]), alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=32
    )
    assert good["native"] is True


def test_handoff_never_infers_bna_from_size_source_or_partial_matching_metadata():
    import dataclasses

    from conninfpy.atlas import AtlasInfo, atlas_resource_available

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")
    base = AtlasInfo.bna_246()
    result, _positive, _negative = _bna_handoff_setup(base, n=len(base))

    generic = dataclasses.replace(
        base,
        labels=[f"Region_{i + 1}" for i in range(len(base))],
        source="Brainnetome Atlas 246",  # loose source alone is not evidence
    )
    handoff = build_visualize_handoff(
        result, atlas=generic, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=23
    )
    assert handoff["native"] is False

    swapped = list(base.labels)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    mismatched = dataclasses.replace(base, labels=swapped, source="Fan et al. Brainnetome Atlas")
    handoff = build_visualize_handoff(
        result, atlas=mismatched, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=24
    )
    assert handoff["native"] is False

    wrong_hemi = list(base.hemisphere)
    wrong_hemi[0], wrong_hemi[1] = wrong_hemi[1], wrong_hemi[0]
    bad_hemi = dataclasses.replace(base, hemisphere=wrong_hemi)
    handoff = build_visualize_handoff(
        result, atlas=bad_hemi, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=25
    )
    assert handoff["native"] is False

    # Names-only partial rows are still only a partial name match.
    subset = dataclasses.replace(
        base,
        labels=base.labels[:57],
        networks=base.networks[:57],
        hemisphere=base.hemisphere[:57],
        coords=base.coords[:57],
        label_ids=None,
        source="Brainnetome Atlas",
    )
    sub_result, _p, _q = _bna_handoff_setup(subset, n=57)
    handoff = build_visualize_handoff(
        sub_result, atlas=subset, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=26
    )
    assert handoff["native"] is False


def test_handoff_missing_bna_resources_fall_back_safely(monkeypatch):
    from conninfpy.atlas import AtlasInfo, atlas_resource_available

    if not atlas_resource_available("bna246_hierarchy.csv"):
        pytest.skip("Brainnetome hierarchy not in the local atlas cache")
    base = AtlasInfo.bna_246()
    result, _positive, _negative = _bna_handoff_setup(base)

    monkeypatch.setattr("conninfpy.atlas.atlas_resource_available", lambda name: False)
    handoff = build_visualize_handoff(
        result, atlas=base, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=27
    )
    assert handoff["native"] is False
    assert handoff["roi_ids"] == [str(int(v)) for v in base.label_ids]
    assert handoff["roi_labels"] == base.labels

    monkeypatch.setattr("conninfpy.atlas.atlas_resource_available", lambda name: True)

    def _fail():
        raise OSError("missing packaged hierarchy")

    monkeypatch.setattr("conninfpy.atlas.read_bna_hierarchy", _fail)
    handoff = build_visualize_handoff(
        result, atlas=base, alpha=0.05, contrast_name="c", method_name="tfnbs", run_id=28
    )
    assert handoff["native"] is False
