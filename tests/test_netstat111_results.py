"""Focused synthetic regressions for the NETSTAT-111 Results overview."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conninfpy.app.components import inference_results as results_view
from conninfpy.results import InferenceResult


def _result(method="tfnbs", *, detected=True, correction=None):
    n = 6
    positive = np.ones((n, n))
    negative = np.ones((n, n))
    stat = np.zeros((n, n))
    if detected:
        positive[0, 1] = positive[1, 0] = 0.01
        positive[2, 3] = positive[3, 2] = 0.02
        negative[4, 5] = negative[5, 4] = 0.03
        stat[0, 1] = stat[1, 0] = 4.0
        stat[2, 3] = stat[3, 2] = 3.0
        stat[4, 5] = stat[5, 4] = -3.5
    else:
        stat = np.arange(n * n, dtype=float).reshape(n, n) / 20
        stat = (stat + stat.T) / 2
        np.fill_diagonal(stat, 0)
    kwargs = {}
    if method == "cnbs":
        kwargs["block_report"] = {
            "correction": correction or "bonferroni",
            "node_labels": [0, 0, 1, 1, 2, 2],
            "blocks": [],
        }
    return InferenceResult(
        positive,
        negative,
        method=method,
        n_permutations=499,
        stat_positive=np.maximum(stat, 0),
        stat_negative=np.maximum(-stat, 0),
        two_tailed=True,
        **kwargs,
    )


def _meta(unit="edge", omnibus=False):
    return {
        "inference_unit": unit,
        "is_omnibus": omnibus,
        "stat_symbol": "F" if omnibus else "t",
        "inference_unit_note": f"Inference unit: {unit}.",
    }


@pytest.mark.parametrize(
    "method,correction,expected",
    [
        ("tfnbs", None, "Max-statistic FWER"),
        ("nbs", None, "Max-component FWER"),
        ("cnbs", "bonferroni", "Bonferroni FWER across blocks"),
        ("cnbs", "bh", "Benjamini–Hochberg FDR across blocks"),
        ("bh_fdr", None, "Benjamini–Hochberg FDR"),
        ("bh_fdr_perm", None, "Permutation BH-FDR"),
        ("bonferroni", None, "Bonferroni FWER"),
    ],
)
def test_summary_line_uses_method_specific_correction(monkeypatch, method, correction, expected):
    result = _result(method, correction=correction)
    monkeypatch.setattr(results_view, "dataset_summary", lambda: {"name": "Synthetic"})
    monkeypatch.setattr(results_view, "current_contrast_name", lambda: "Group 1 − Group 0")
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.05)
    plan = {"method": method, "question_type": "Group Difference", "target_group": 1, "reference_group": 0}
    line = results_view._results_summary_line(None, method.upper(), {}, result=result, run_plan=plan)
    assert expected in line
    assert "Group 1 − Group 0" in line


def test_summary_line_does_not_read_later_design_drafts(monkeypatch):
    result = _result("tfnbs")
    monkeypatch.setattr(results_view, "dataset_summary", lambda: {"name": "Synthetic"})
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.01)
    plan = {"method": "tfnbs", "question_type": "Group Difference", "target_group": 1, "reference_group": 0}
    line = results_view._results_summary_line(None, "TFNBS", {}, result=result, run_plan=plan)
    assert "Group 1 − Group 0" in line
    assert "α = 0.01" in line


def test_overview_counts_edge_direction_and_zero(monkeypatch):
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta())
    result = _result()
    edges = result.significant_edges(alpha=0.05)
    counts = results_view._overview_counts(result, edges, 0.05)
    assert counts == {
        "label": "Significant edges", "total": 3, "positive": 2,
        "negative": 1, "permutations": 499, "unit": "edge",
    }
    zero = results_view._overview_counts(_result(detected=False), pd.DataFrame(), 0.05)
    assert zero["total"] == 0 and zero["positive"] == 0 and zero["negative"] == 0


def test_overview_counts_native_components_not_member_edges(monkeypatch):
    result = _result("nbs")
    labels = np.zeros((6, 6), dtype=int)
    labels[0, 1] = labels[1, 0] = 1
    labels[0, 2] = labels[2, 0] = 1
    labels[1, 2] = labels[2, 1] = 1
    result.component_report = {
        "components": [
            {"tail": "positive", "component_id": 1, "p_fwer": 0.01},
            {"tail": "negative", "component_id": 1, "p_fwer": 0.20},
        ]
    }
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta("component"))
    monkeypatch.setattr(results_view, "recorded_native_detection_count", lambda *args: 1)
    counts = results_view._overview_counts(result, pd.DataFrame({"edge": [1, 2, 3]}), 0.05)
    assert counts["label"] == "Significant components"
    assert counts["total"] == 1 and counts["positive"] == 1 and counts["negative"] == 0


def test_overview_counts_cnbs_uses_saved_block_report(monkeypatch):
    result = _result("cnbs", correction="bh")
    result.block_report["blocks"] = [
        {"network_a": 0, "network_b": 1, "p_two_sided": 0.02, "mean_stat": 3.0},
        {"network_a": 1, "network_b": 2, "p_two_sided": 0.04, "mean_stat": -2.0},
        {"network_a": 0, "network_b": 2, "p_two_sided": 0.30, "mean_stat": 1.0},
    ]
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta("block"))
    monkeypatch.setattr(results_view, "recorded_native_detection_count", lambda *args: 2)
    counts = results_view._overview_counts(result, pd.DataFrame(), 0.05)
    assert counts["total"] == 2 and counts["positive"] == 1 and counts["negative"] == 1


def test_zero_detection_interpretation_is_not_evidence_of_absence():
    result = _result(detected=False)
    message = results_view._zero_detection_message(result, {"total": 0, "unit": "edge"})
    assert "not evidence that no effect exists" in message
    assert "α = 0.05" in message
    assert results_view._zero_detection_message(result, {"total": 2, "unit": "edge"}) is None


def test_overview_figure_distinguishes_native_unit_member_edges(monkeypatch):
    result = _result("nbs")
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta("component"))
    monkeypatch.setattr(results_view, "_active_atlas", lambda atlas: None)
    fig, info = results_view._build_overview_figure(result, None, "NBS", 0.05)
    try:
        assert fig.axes[1].get_title() == "Edges in significant components"
        assert info["n_significant"] == 3
    finally:
        plt.close(fig)


@pytest.mark.parametrize("method", ["bh_fdr", "bonferroni"])
def test_parametric_overview_has_no_permutation_claim(monkeypatch, method):
    result = _result(method, detected=False)
    result.n_permutations = 0
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta())
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.05)
    counts = results_view._overview_counts(result, pd.DataFrame(), 0.05)
    assert counts["permutations"] == "Parametric"

    markdown = []
    monkeypatch.setattr(results_view.st, "markdown", lambda text, **kwargs: markdown.append(text))
    results_view._render_overview_cards(counts)
    assert "Test" in markdown[0] and "Parametric" in markdown[0]
    assert "Permutations" not in markdown[0]

    captions = []
    monkeypatch.setattr(results_view.st, "caption", lambda text, *args, **kwargs: captions.append(text))
    results_view._render_one_sentence_summary(result, pd.DataFrame(), method.upper(), {
        "positive": "Group 1 > Group 0", "negative": "Group 0 > Group 1",
    }, compact=True)
    assert "parametric" in captions[0]
    assert "permutation" not in captions[0].lower()

    message = results_view._zero_detection_message(result, counts)
    assert "parametric model assumptions" in message
    assert "permutation" not in message.lower()
    assert "resolution" not in message.lower()


def test_permutation_bh_fdr_retains_budget_and_grid_floor(monkeypatch):
    result = _result("bh_fdr_perm", detected=False)
    result.n_permutations = 99
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta())
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.001)
    counts = results_view._overview_counts(result, pd.DataFrame(), 0.001)
    assert counts["permutations"] == 99
    message = results_view._zero_detection_message(result, counts)
    assert "Permutation BH-FDR" in message
    assert "below the smallest attainable corrected p-value" in message
    assert "0.01" in message and "B = 99" in message


def test_accelerated_zero_does_not_claim_simple_grid_floor(monkeypatch):
    result = _result("tfnbs", detected=False)
    result.n_permutations = 99
    result.acceleration = "gpd"
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.001)
    message = results_view._zero_detection_message(result, {"total": 0, "unit": "edge"})
    assert "not evidence that no effect exists" in message
    assert "below the smallest attainable" not in message


def test_cnbs_bonferroni_zero_states_block_correction_floor(monkeypatch):
    result = _result("cnbs", detected=False, correction="bonferroni")
    result.n_permutations = 9
    result.block_report["n_blocks_tested"] = 6
    result.block_report["blocks"] = [{}] * 6
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.01)
    message = results_view._zero_detection_message(result, {"total": 0, "unit": "block"})
    assert "Bonferroni correction" in message
    assert "unadjusted block p" in message
    assert "no corrected block detection is attainable" in message
    assert "component" not in message


@pytest.mark.parametrize("correction", ["bh", "bonferroni"])
def test_cnbs_zero_testable_blocks_are_not_zero_significant_blocks(monkeypatch, correction):
    result = _result("cnbs", detected=False, correction=correction)
    result.n_permutations = 99
    result.block_report.update(
        n_blocks_tested=0,
        blocks=[{"p_pos": np.nan, "p_neg": np.nan}] * 6,
    )
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.05)
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta("block"))
    monkeypatch.setattr(results_view, "recorded_native_detection_count", lambda *args: 0)

    assert results_view._cnbs_tested_block_count(result) == 0
    assert results_view._permutation_floor_note(result, 0.05, "block") is None
    counts = results_view._overview_counts(result, pd.DataFrame(), 0.05)
    assert counts["label"] == "Testable blocks"
    assert counts["total"] == 0 and counts["no_testable"] is True
    assert counts["positive"] == counts["negative"] == "—"
    message = results_view._zero_detection_message(result, counts)
    assert "No testable blocks" in message and "no block-level hypothesis tests" in message
    assert "No significant blocks" not in message
    assert "component" not in message and "edge-level hypothesis" not in message

    captions = []
    monkeypatch.setattr(results_view.st, "caption", lambda text, *args, **kwargs: captions.append(text))
    results_view._render_one_sentence_summary(result, pd.DataFrame(), "CNBS", {}, compact=True)
    assert "0 testable blocks" in captions[0]
    assert "0 significant" not in captions[0]


@pytest.mark.parametrize("finite_count", [0, 2, 6])
def test_cnbs_missing_tested_count_uses_only_finite_block_data(monkeypatch, finite_count):
    result = _result("cnbs", detected=False, correction="bonferroni")
    result.n_permutations = 9
    result.block_report["blocks"] = [
        {
            "p_positive_uncorrected": 0.2 if index < finite_count else np.nan,
            "p_negative_uncorrected": 0.3 if index < finite_count else np.nan,
        }
        for index in range(6)
    ]
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.01)
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta("block"))
    monkeypatch.setattr(results_view, "recorded_native_detection_count", lambda *args: 0)

    assert results_view._cnbs_tested_block_count(result) == finite_count
    counts = results_view._overview_counts(result, pd.DataFrame(), 0.01)
    floor = results_view._permutation_floor_note(result, 0.01, "block")
    if finite_count == 0:
        assert counts["label"] == "Testable blocks" and counts["no_testable"] is True
        assert floor is None
    else:
        assert counts["label"] == "Significant blocks" and counts["no_testable"] is False
        assert f"{finite_count} tested blocks" in floor
        if finite_count == 2:
            assert "6 tested blocks" not in floor


def test_cnbs_unknown_tested_count_omits_exact_floor_and_parametric_behavior(monkeypatch):
    result = _result("cnbs", detected=False, correction="bonferroni")
    result.n_permutations = 9
    result.block_report["blocks"] = [{}] * 6
    monkeypatch.setattr(results_view, "_run_alpha", lambda: 0.01)
    monkeypatch.setattr(results_view, "describe_result_scale_and_stat", lambda *args: _meta("block"))
    monkeypatch.setattr(results_view, "recorded_native_detection_count", lambda *args: 0)

    assert results_view._cnbs_tested_block_count(result) is None
    assert results_view._permutation_floor_note(result, 0.01, "block") is None
    counts = results_view._overview_counts(result, pd.DataFrame(), 0.01)
    assert counts["label"] == "Significant blocks" and counts["no_testable"] is False
    message = results_view._zero_detection_message(result, counts)
    assert "No significant blocks" in message and "No testable blocks" not in message
    assert "tested blocks, Bonferroni" not in message

    for method in ("bh_fdr", "bonferroni"):
        parametric = _result(method, detected=False)
        parametric.n_permutations = 0
        assert results_view._permutation_floor_note(parametric, 0.001, "edge") is None


@pytest.mark.parametrize("correction", ["bh", "bonferroni"])
def test_cnbs_no_testable_figure_title_and_alt_match_overview(monkeypatch, correction):
    result = _result("cnbs", detected=False, correction=correction)
    result.block_report.update(
        n_blocks_tested=0,
        blocks=[{"p_pos": np.nan, "p_neg": np.nan}] * 6,
    )
    monkeypatch.setattr(results_view, "_active_atlas", lambda atlas: None)
    fig, _ = results_view._build_overview_figure(result, None, "cNBS", 0.05)
    try:
        assert fig.axes[1].get_title() == "No testable blocks"
        assert "significant" not in fig.axes[1].get_title().lower()
        alt = results_view._overview_figure_alt({"no_testable": True})
        assert "no testable cNBS blocks" in alt and "corrected detections" not in alt
    finally:
        plt.close(fig)
    assert results_view._overview_figure_alt({"no_testable": False}) == (
        "Connectivity statistics and corrected detections"
    )


@pytest.mark.parametrize("correction", ["bh", "bonferroni"])
def test_cnbs_fallback_requires_complete_interpretable_declared_family(correction):
    result = _result("cnbs", detected=False, correction=correction)
    result.n_permutations = 9
    finite_row = {"p_positive": 0.5, "p_negative": 0.5}
    result.block_report.update(n_blocks=6, blocks=[finite_row] + [{}] * 5)
    assert results_view._cnbs_tested_block_count(result) is None
    assert results_view._permutation_floor_note(result, 0.01, "block") is None

    result.block_report["blocks"] = [finite_row] * 5
    assert results_view._cnbs_tested_block_count(result) is None
    assert results_view._permutation_floor_note(result, 0.01, "block") is None

    result.block_report["blocks"] = [
        {"p_positive": np.nan, "p_negative": np.nan}
    ] * 6
    assert results_view._cnbs_tested_block_count(result) == 0
    assert results_view._permutation_floor_note(result, 0.01, "block") is None

    result.block_report["blocks"] = [finite_row] * 6
    assert results_view._cnbs_tested_block_count(result) == 6
    assert results_view._permutation_floor_note(result, 0.01, "block") is not None
