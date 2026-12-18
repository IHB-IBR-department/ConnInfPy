"""Focused NETSTAT-111 Visualize handoff regressions with synthetic results."""
import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from conninfpy.app.components import visualize_workspace as workspace
from conninfpy.app.utils.visualize_handoff import build_visualize_handoff, handoff_block_reason
from conninfpy.results import InferenceResult

APP = Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py"


class SyntheticAtlas:
    labels = ["Left frontal", "Right frontal", "Left parietal", "Right parietal"]
    networks = ["Frontal", "Frontal", "Parietal", "Parietal"]
    hemisphere = ["L", "R", "L", "R"]
    label_ids = None

    def __len__(self):
        return len(self.labels)


def handoff(*, zero=False):
    positive = np.ones((4, 4))
    if not zero:
        positive[0, 1] = positive[1, 0] = 0.004
        positive[2, 3] = positive[3, 2] = 0.02
    negative = np.ones((4, 4))
    if not zero:
        negative[0, 2] = negative[2, 0] = 0.01
    result = InferenceResult(
        positive,
        negative,
        method="tstat",
        n_permutations=99,
        two_tailed=True,
        tested_tail=None,
    )
    return build_visualize_handoff(
        result,
        atlas=SyntheticAtlas(),
        alpha=0.05,
        contrast_name="synthetic contrast",
        method_name="tstat",
        run_id=111,
    )


def run_handoff(value):
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["entry_mode"] = "Visualize"
    at.session_state["visualize_handoff"] = value
    at.run()
    assert not at.exception, [item.message for item in at.exception]
    return at


def payload(at):
    html = at.session_state["_visualize_explorer_html"][1]
    return json.loads(html.split('id="viz-data">', 1)[1].split("</script>", 1)[0])


def test_handoff_label_mode_updates_cache_figure_and_download_source():
    at = run_handoff(handoff())
    selector = at.selectbox(key="vz_handoff_label_mode")
    assert selector.value == "Compact"
    assert payload(at)["label_mode"] == "compact"

    expected = {"Original": "original", "ROI ID": "roi_id", "None": "none", "Compact": "compact"}
    for label, mode in expected.items():
        previous_key = at.session_state["_visualize_explorer_html"][0]
        at.selectbox(key="vz_handoff_label_mode").set_value(label).run()
        assert not at.exception
        cache_key, html = at.session_state["_visualize_explorer_html"]
        current = payload(at)
        assert mode in cache_key and cache_key != previous_key
        assert current["label_mode"] == mode
        assert current["nodes"][0]["label"] == current["nodes"][0]["labels"][mode]
        assert html == at.session_state["_visualize_explorer_html"][1]
        assert 'if (window !== window.top)' in html


def test_network_connected_only_zero_and_reset_keep_counts_consistent():
    at = run_handoff(handoff())
    assert len(at.session_state["visualize_result"].edges) == 2
    at.selectbox(key="vz_handoff_network").set_value("Frontal").run()
    assert not at.exception
    data = at.session_state["visualize_result"]
    assert len(data.edges) == 2
    assert len(payload(at)["edges"]) == 1
    assert len(payload(at)["nodes"]) == 2
    assert any(item.value == "#### 1 selected edges" for item in at.markdown)
    assert len(payload(at)["edges"]) == 1 and len(payload(at)["nodes"]) == 2

    at.checkbox(key="vz_handoff_connected_only").uncheck().run()
    assert not at.exception
    assert len(payload(at)["nodes"]) == 4
    at.number_input(key="vz_handoff_alpha").set_value(0.001).run()
    assert not at.exception
    assert payload(at)["edges"] == []
    assert any("0 selected edges" in item.value for item in at.markdown)
    assert any("No pair is selected" in item.value for item in at.info)

    at.button(key="vz_reset_filters").click().run()
    assert not at.exception
    assert at.selectbox(key="vz_handoff_network").value == "All networks"
    assert at.selectbox(key="vz_handoff_label_mode").value == "Compact"
    assert at.checkbox(key="vz_handoff_connected_only").value is True
    assert at.number_input(key="vz_handoff_alpha").value == 0.05
    assert len(payload(at)["edges"]) == 2


def test_zero_result_handoff_retains_provenance_and_regions_without_edges():
    at = run_handoff(handoff(zero=True))
    current = payload(at)
    data = at.session_state["visualize_result"]
    assert current["edges"] == [] and len(current["nodes"]) == 4
    assert current["title"].endswith("p < 0.05")
    assert data.provenance["contrast"] == "synthetic contrast"
    assert data.provenance["method"] == "TSTAT"
    assert data.provenance["tail"] == "positive"
    assert data.provenance["tail_policy"] == "two-sided"
    assert any("No pair is selected" in item.value for item in at.info)


def test_new_run_id_resets_threshold_and_selection_without_changing_provenance():
    at = run_handoff(handoff())
    assert len(payload(at)["edges"]) == 2
    assert at.number_input(key="vz_handoff_alpha").value == 0.05

    second = handoff(zero=True)
    second["id"] = 112
    second["alpha"] = 0.001
    second["provenance"]["alpha"] = 0.001
    at.session_state["visualize_handoff"] = second
    at.run()
    assert not at.exception
    assert at.number_input(key="vz_handoff_alpha").value == 0.001
    assert payload(at)["edges"] == []
    assert payload(at)["title"].endswith("p < 0.001")
    data = at.session_state["visualize_result"]
    assert data.alpha == 0.001 and data.provenance["alpha"] == 0.001
    assert data.provenance["contrast"] == "synthetic contrast"
    assert data.provenance["method"] == "TSTAT"


@pytest.mark.parametrize("method,unit", [("nbs", "component"), ("cnbs", "block")])
def test_component_results_are_not_relabelled_as_independent_edge_findings(method, unit):
    matrix = np.ones((4, 4))
    matrix[0, 1] = matrix[1, 0] = 0.004
    result = InferenceResult(matrix, matrix.copy(), method=method, n_permutations=99)
    reason = handoff_block_reason(result)
    assert unit in reason
    assert "not to single edges" in reason
    with pytest.raises(ValueError, match="not to single edges"):
        build_visualize_handoff(
            result,
            atlas=None,
            alpha=0.05,
            contrast_name="synthetic",
            method_name=method,
            run_id=111,
        )


def test_iframe_has_a_specific_accessible_name(monkeypatch):
    calls = {}

    def iframe(html, *, height, alt):
        calls.update(html=html, height=height, alt=alt)

    monkeypatch.setattr(workspace.st, "iframe", iframe)
    workspace._embed_html("<html></html>", 600, alt="Connectogram with 2 selected edges")
    assert calls == {
        "html": "<html></html>",
        "height": 600,
        "alt": "Connectogram with 2 selected edges",
    }


@pytest.mark.parametrize(
    "plan,expected",
    [
        ({"question_type": "Group Difference", "target_group": 1, "reference_group": 0}, "Group 1 − Group 0"),
        ({"question_type": "Group Difference", "target_group": 0, "reference_group": 1}, "Group 0 − Group 1"),
        ({"question_type": "Paired Condition", "target_condition": "close", "baseline_condition": "open"}, "close − open"),
        ({"question_type": "Continuous Predictor", "interest_var": "age"}, "age"),
    ],
)
def test_results_handoff_uses_completed_run_contrast(plan, expected):
    def results_page():
        import numpy as np
        import streamlit as st
        from conninfpy.app.components.inference_results import _render_visualize_handoff
        from conninfpy.results import InferenceResult

        positive = np.ones((4, 4))
        positive[0, 1] = positive[1, 0] = 0.004
        negative = np.ones((4, 4))
        negative[1, 2] = negative[2, 1] = 0.01
        st.session_state["inference_result"] = InferenceResult(
            positive, negative, method="tstat", n_permutations=99, two_tailed=True, tested_tail=None
        )
        st.session_state["run_plan"] = dict(st.session_state["test_plan"], method="tstat", alpha=0.025)
        _render_visualize_handoff(None)

    at = AppTest.from_function(results_page)
    at.session_state["test_plan"] = plan
    at.run()
    assert not at.exception
    at.button(key="results_open_in_visualize").click().run()
    assert not at.exception
    handed_off = at.session_state["visualize_handoff"]
    assert handed_off["provenance"]["contrast"] == expected
    assert handed_off["provenance"]["method"] == "TSTAT"
    assert handed_off["alpha"] == handed_off["provenance"]["alpha"] == 0.025
    assert handed_off["provenance"]["tail_policy"] == "two-sided"
    assert handed_off["provenance"]["tested_tail"] is None

    visual = run_handoff(handed_off)
    assert visual.selectbox(key="vz_handoff_contrast").value == expected
    assert visual.number_input(key="vz_handoff_alpha").value == 0.025
    assert any(f"Contrast: {expected}" in note for note in payload(visual)["notes"])
    visual.selectbox(key="vz_handoff_tail").set_value("negative").run()
    assert not visual.exception
    current = visual.session_state["visualize_result"]
    assert current.provenance["tail"] == "negative"
    assert current.provenance["alpha"] == 0.025
    assert current.edges["p"].tolist() == [0.01]
    export_html = visual.session_state["_visualize_explorer_html"][1]
    export_notes = json.loads(export_html.split('id="viz-data">', 1)[1].split("</script>", 1)[0])["notes"]
    assert "Tail: negative" in export_notes and "Alpha: 0.025" in export_notes
    assert f"Contrast: {expected}" in export_notes


def test_handoff_state_uses_the_same_completed_run_contrast():
    def results_page():
        import numpy as np
        import streamlit as st
        from conninfpy.app.components.inference_results import _handoff_state
        from conninfpy.results import InferenceResult

        p = np.ones((4, 4))
        p[0, 1] = p[1, 0] = 0.004
        st.session_state["inference_result"] = InferenceResult(p, p.copy(), method="tstat", n_permutations=99)
        st.session_state["run_plan"] = {
            "question_type": "Group Difference", "target_group": 1, "reference_group": 0,
            "method": "tstat", "alpha": 0.05,
        }
        st.session_state["checked_handoff"], _reason = _handoff_state(None)

    at = AppTest.from_function(results_page).run()
    assert not at.exception
    assert at.session_state["checked_handoff"]["provenance"]["contrast"] == "Group 1 − Group 0"


def test_display_threshold_is_strict_and_does_not_change_original_run_alpha():
    positive = np.ones((4, 4))
    positive[0, 1] = positive[1, 0] = 0.05
    positive[0, 2] = positive[2, 0] = 0.049
    result = InferenceResult(positive, positive.copy(), method="tstat", n_permutations=99, tested_tail="positive")
    handed_off = build_visualize_handoff(
        result, atlas=SyntheticAtlas(), alpha=0.05, contrast_name="Group 1 − Group 0",
        method_name="tstat", run_id=113,
    )
    at = run_handoff(handed_off)
    current = at.session_state["visualize_result"]
    assert current.edges["p"].tolist() == [0.049]
    assert current.alpha == 0.05 and current.provenance["alpha"] == 0.05
    assert current.provenance["tested_tail"] == "positive"
    assert "excludes equality" in current.provenance["note"]

    at.number_input(key="vz_handoff_alpha").set_value(0.049).run()
    assert not at.exception
    current = at.session_state["visualize_result"]
    assert current.edges.empty and current.alpha == 0.049
    assert current.provenance["alpha"] == 0.05
    assert handed_off["alpha"] == handed_off["provenance"]["alpha"] == 0.05
    assert any("strict p < display threshold" in note for note in payload(at)["notes"])
