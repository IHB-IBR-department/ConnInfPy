"""NETSTAT-111 stage 1: Design/Analysis boundary, live preview and truthful resolution."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from conninfpy.atlas import AtlasInfo
from conninfpy.app.components import design_inference as di
from conninfpy.app.components import design_views as dv

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"


def _stack(n=8, N=4, seed=5):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, N, N))
    Y = (Y + Y.transpose(0, 2, 1)) / 2.0
    for i in range(n):
        np.fill_diagonal(Y[i], 0.0)
    return Y


def _atlas(N=4, networks=None):
    return AtlasInfo(
        labels=[f"ROI{i}" for i in range(N)],
        networks=list(networks or ["Vis"] * N),
        coords=np.column_stack([np.arange(N) * 15.0, np.zeros(N), np.zeros(N)]),
    )


def _app(pheno, Y, *, active_tab="2. Design", extra=None, atlas=None):
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.session_state.connectivity_data = Y
    app.session_state.connectivity_data_kind = "fisher_z"
    app.session_state.pheno_df = pheno
    app.session_state.loaded_reference_atlas = atlas or _atlas(Y.shape[-1])
    app.session_state.loaded_atlas_signature = "fixture"
    app.session_state.loaded_settings_hash = "fixture"
    app.session_state.active_tab = active_tab
    for key, value in (extra or {}).items():
        app.session_state[key] = value
    return app.run()


def _summary_html(app):
    matches = [
        m.value for m in app.markdown
        if '<div class="run-summary-head">' in m.value
        or '<div class="run-summary-body">' in m.value
    ]
    assert matches, "run summary not rendered"
    return "\n".join(matches)


def _preview_blocks(app):
    return [m.value for m in app.markdown if '<div class="design-matrix-layout">' in m.value]


# ---------------------------------------------------------------------------
# 1. Live model-derived design preview


def test_preview_two_sample_matches_actual_design_after_exclusions_and_reversal():
    Y = _stack(8, 4, seed=3)
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, np.nan, 1, 1, 1, 1],
    })
    preview = dv.build_live_design_preview(
        Y, pheno,
        question_choice="Group Difference", test_type="two-sample", var_equal=True,
        group_col="group", ref_group=0, target_group=1,
    )
    assert preview["ok"] and preview["errors"] == []
    assert preview["n_observations"] == 7
    assert preview["n_design_dropped"] == 1
    assert preview["columns"] == ["Intercept", "Group"]
    assert preview["contrast"].tolist() == [0.0, 1.0]
    assert preview["contrast_label"] == "Group 1 − Group 0"
    assert preview["matrix_rank"] == 2 and preview["residual_df"] == 5
    assert preview["contrast_estimable"] is True
    assert preview["inference_df_kind"] == "shared_design_residual_df"
    assert preview["inference_df"] == 5
    X = preview["X"]
    # Reference rows first (zeros), target rows second (ones), matching _build_design_arrays.
    arrays = di._build_design_arrays(
        Y, pheno,
        test_type="two-sample", question_choice="Group Difference",
        group_col="group", ref_group=0, target_group=1,
    )
    n1, n2 = arrays["group1"].shape[0], arrays["group2"].shape[0]
    assert n1 == 3 and n2 == 4
    np.testing.assert_array_equal(X[:, 0], np.ones(7))
    np.testing.assert_array_equal(X[:, 1], [0.0] * 3 + [1.0] * 4)
    assert preview["row_groups"][0]["label"] == "Group 0 · n = 3"
    assert preview["row_groups"][1]["label"] == "Group 1 · n = 4"

    reversed_preview = dv.build_live_design_preview(
        Y, pheno,
        question_choice="Group Difference", test_type="two-sample", var_equal=True,
        group_col="group", ref_group=1, target_group=0,
    )
    assert reversed_preview["ok"]
    assert reversed_preview["contrast_label"] == "Group 0 − Group 1"
    assert reversed_preview["contrast"].tolist() == [0.0, 1.0]
    assert reversed_preview["row_groups"][0]["label"] == "Group 1 · n = 4"
    assert reversed_preview["row_groups"][1]["label"] == "Group 0 · n = 3"
    np.testing.assert_array_equal(
        reversed_preview["X"][:, 1], [0.0] * 4 + [1.0] * 3
    )


def test_preview_welch_paired_and_covariate_models_are_distinct():
    Y = _stack(8, 4, seed=7)
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
        "age": [21.0, 25.0, 30.0, 33.0, 22.0, 27.0, 31.0, 36.0],
    })
    welch = dv.build_live_design_preview(
        Y, pheno,
        question_choice="Group Difference", test_type="two-sample", var_equal=False,
        group_col="group", ref_group=0, target_group=1,
    )
    assert welch["ok"]
    assert welch["inference_df_kind"] == "varying_welch_satterthwaite"
    assert welch["inference_df"] is None
    assert welch["residual_df"] == 6  # design matrix n - rank, not a pooled test df
    assert "Welch" in welch["model_note"] and "pooled" in welch["model_note"]
    assert welch["contrast_estimable"] is True

    # Covariate-adjusted GLM group contrast: [Intercept, age, Group].
    glm = dv.build_live_design_preview(
        Y, pheno,
        question_choice="Group Difference", test_type="glm",
        group_col="group", ref_group=0, target_group=1, confound_vars=["age"],
    )
    assert glm["ok"]
    assert glm["design_kind"] == "glm"
    assert glm["columns"] == ["Intercept", "age", "Group"]
    assert glm["contrast"].tolist() == [0.0, 0.0, 1.0]
    assert glm["contrast_label"] == "Group 1 − Group 0"
    assert glm["matrix_rank"] == 3 and glm["residual_df"] == 5
    assert glm["contrast_estimable"] is True

    # Continuous predictor: slope of age adjusted for sex.
    pheno["sex"] = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    cont = dv.build_live_design_preview(
        Y, pheno,
        question_choice="Continuous Predictor", test_type="glm",
        interest_var="age", confound_vars=["sex"],
    )
    assert cont["ok"]
    assert cont["columns"] == ["Intercept", "sex", "age"]
    assert cont["contrast"].tolist() == [0.0, 0.0, 1.0]
    assert cont["contrast_label"] == "age (per 1 unit)"
    assert cont["residual_df"] == 5

    # Paired differences: one row per subject, intercept only, not a 2N pooled matrix.
    pair_pheno = pd.DataFrame({
        "subject_id": ["s0", "s1", "s2", "s0", "s1", "s2"],
        "condition": ["rest", "rest", "rest", "task", "task", "task"],
        "motion": [0.1, 0.2, 0.3, 0.5, 0.9, 1.00],
    }).iloc[[3, 0, 4, 1, 5, 2]].reset_index(drop=True)
    paired = dv.build_live_design_preview(
        Y[:6], pair_pheno,
        question_choice="Paired Condition", test_type="paired",
        subject_col="subject_id", condition_col="condition",
        baseline_val="rest", target_val="task",
    )
    assert paired["ok"]
    assert paired["design_kind"] == "paired"
    assert paired["unit_of_observation"] == "subject_pair_difference"
    assert paired["X"].shape == (3, 1)
    np.testing.assert_array_equal(paired["X"][:, 0], np.ones(3))
    assert paired["contrast"].tolist() == [1.0]
    assert paired["contrast_label"] == "task − rest"
    assert paired["residual_df"] == 2
    assert paired["n_observations"] == 3
    assert "Pooled" not in paired["contrast_label"]
    assert not any("Constant non-intercept" in w for w in paired["warnings"])

    # Pair with condition-specific confound differences (varying deltas -> estimable).
    paired_glm = dv.build_live_design_preview(
        Y[:6], pair_pheno,
        question_choice="Paired Condition", test_type="paired",
        subject_col="subject_id", condition_col="condition",
        baseline_val="rest", target_val="task",
        paired_confound_cols=["motion"],
    )
    assert paired_glm["ok"]
    assert paired_glm["design_kind"] == "paired_glm"
    assert paired_glm["columns"] == ["Intercept", "Δmotion"]
    assert paired_glm["contrast"].tolist() == [1.0, 0.0]
    # baseline-order subjects: s0,s1,s2 -> deltas .4, .7, .7 -> rank 2, n=3 -> df 1
    assert paired_glm["matrix_rank"] == 2 and paired_glm["residual_df"] == 1
    assert paired_glm["row_labels"] == ["s0", "s1", "s2"]

    # Invalid paired match: no matrix or df is invented.
    broken = pair_pheno.iloc[:-1].copy()
    invalid = dv.build_live_design_preview(
        Y[:5], broken,
        question_choice="Paired Condition", test_type="paired",
        subject_col="subject_id", condition_col="condition",
        baseline_val="rest", target_val="task",
    )
    assert invalid["ok"] is False
    assert invalid["X"] is None and invalid["residual_df"] is None
    assert invalid["contrast_estimable"] is None
    assert any("one-to-one" in msg for msg in invalid["errors"])


def test_preview_reports_non_estimable_contrast_without_blocking_matrix_disclosure():
    Y = _stack(8, 4, seed=11)
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "age": [3.0] * 8,
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    preview = dv.build_live_design_preview(
        Y, pheno,
        question_choice="Continuous Predictor", test_type="glm",
        interest_var="age", confound_vars=[],
    )
    assert preview["ok"]
    assert preview["contrast_estimable"] is False
    assert preview["matrix_rank"] == 1 and preview["rank_deficient"] is True
    assert any("not estimable" in warning for warning in preview["warnings"])


def test_matrix_alignment_key_and_bracket_row_spans():
    Y = _stack(6, 4, seed=41)
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(6)],
        "group": [0, 0, 1, 1, 1, 1],
        "age": [21.0, 22.0, 23.0, 24.0, 25.0, 26.0],
    })
    preview = dv.build_live_design_preview(
        Y, pheno, question_choice="Group Difference", test_type="two-sample",
        var_equal=True, group_col="group", ref_group=0, target_group=1,
    )
    html = dv._render_matrix_html(preview)
    title = dv._render_matrix_title_html(preview)
    assert 'class="design-matrix-head"' in title and 'class="mx-key"' in title
    assert "binary columns" in title and "= 0" in title and "= 1" in title
    assert "continuous: shade scaled within each column" not in title
    # Shared panel: matrix, contrast and brackets use one grid geometry.
    assert 'class="mx-panel"' in html and '--mx-grid-width: 119px' in html
    assert "grid-template-columns: 119px auto" in html
    assert html.count("width: 119px; box-sizing: border-box;") == 2
    assert html.index('class="design-contrast"') > html.index('class="mx-grid"')
    assert 'class="mx-brackets"' in html and "grid-template-rows: repeat(6," in html
    assert 'data-start="0" data-count="2" style="grid-row: 1 / span 2;"' in html
    assert 'data-start="2" data-count="4" style="grid-row: 3 / span 4;"' in html
    assert 'title="Group = 1"' in html  # exact hover values retained

    # Continuous columns get their own key note; binary 0/1 stays scoped.
    glm = dv.build_live_design_preview(
        Y, pheno, question_choice="Group Difference", test_type="glm",
        group_col="group", ref_group=0, target_group=1, confound_vars=["age"],
    )
    glm_title = dv._render_matrix_title_html(glm)
    assert "binary columns" in glm_title
    assert "continuous: shade scaled within each column" in glm_title
    glm_html = dv._render_matrix_html(glm)
    assert "width: 178px; box-sizing: border-box;" in glm_html  # 3 cols * 58 + gaps + border
    assert 'title="age = 21"' in glm_html

    # Wide models keep their own scroll container; no independent centering.
    wide_pheno = pheno.copy()
    for k in range(8):
        wide_pheno[f"cov{k}"] = np.linspace(0.0, 1.0, len(pheno)) + k
    wide = dv.build_live_design_preview(
        Y, wide_pheno, question_choice="Group Difference", test_type="glm",
        group_col="group", ref_group=0, target_group=1,
        confound_vars=[f"cov{k}" for k in range(8)],
    )
    wide_html = dv._render_matrix_html(wide)
    expected_width = 10 * 40 + 9 + 2
    assert f"--mx-grid-width: {expected_width}px" in wide_html
    assert f"grid-template-columns: {expected_width}px auto" in wide_html
    css = (REPO / "conninfpy" / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "margin-bottom: .15rem; max-height: 520px; overflow: auto;" in css
    assert "width: max-content; margin: 0 auto;" in css
    assert "grid-column: 2; grid-row: 2;" in css


# ---------------------------------------------------------------------------
# 2. Method-specific resolution / alpha truthfulness


def test_resolution_facts_are_parametric_aware_and_avoid_zero_rounding():
    parametric = dv._method_resolution_facts(
        "bh_fdr", n_perms=1000, alpha=0.05
    )
    assert parametric["parametric"] is True
    assert parametric["permutations_label"] == "Not used (parametric)"
    assert "t-distribution" in parametric["min_p_label"]
    assert "1/(B+1)" not in " ".join(parametric["captions"])
    assert "rough runtime" not in " ".join(parametric["captions"])
    assert parametric["warnings"] == []

    exact = dv._method_resolution_facts("tfnbs", n_perms=10, alpha=0.05)
    assert exact["min_p_label"] == "≈ 0.09091"
    assert any("no detection is attainable" in w and "0.05" in w for w in exact["warnings"])
    exact_alpha = dv._method_resolution_facts("tfnbs", n_perms=10, alpha=0.1)
    assert exact_alpha["warnings"] == []

    accelerated = dv._method_resolution_facts(
        "tfnbs", n_perms=10, alpha=0.05, acceleration="gpd"
    )
    assert "GPD" in accelerated["min_p_label"]
    assert "approximate" in accelerated["min_p_label"]
    assert "approximate" in " ".join(accelerated["captions"]).lower()
    assert accelerated["warnings"] and "approximate GPD tail" in accelerated["warnings"][0]

    # 1/(10000+1) must not be displayed as 0.0000.
    small = dv._method_resolution_facts("tfnbs", n_perms=10000, alpha=1e-4)
    assert "0.0000" not in small["min_p_label"]
    assert "0.0000" not in " ".join(small["captions"])
    assert "9.999e-05" in small["min_p_label"]


def test_resolution_facts_cnbs_uses_actual_testable_blocks_not_nominal_k():
    import warnings

    from conninfpy.enhance.nbs import cnbs_blocks
    from conninfpy.stats._cnbs import block_p_values

    labels = np.array([0, 0, 1, 1, 2])  # network 2 is a singleton: no within block
    assert dv._count_testable_cnbs_blocks(labels, 5) == 5  # nominal k(k+1)/2 = 6
    assert cnbs_blocks(labels, 5).n_blocks == 5
    # The engine's corrected p-values multiply by the number of tested blocks
    # (finite observed block statistics), not by the nominal K.
    obs = np.array([8.5, 4.0, 2.0, 1.0, 0.5])
    null = np.tile(np.arange(9.0)[:, None], (1, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = block_p_values(
            {"positive": obs, "negative": -obs},
            {"positive": null, "negative": -null},
            labels, 5, correction="bonferroni",
        )
    assert report["n_blocks"] == 5 and report["n_blocks_tested"] == 5
    assert report["blocks"][0]["p_positive_uncorrected"] == pytest.approx(0.1)
    assert report["blocks"][0]["p_positive"] == pytest.approx(0.5)  # 5 x raw, not nominal 6
    # An untestable (NaN) block lowers the engine-tested count; the UI reports
    # m unknown for available-case/QC rather than claiming the nominal K.
    obs_nan = obs.copy()
    obs_nan[0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report_nan = block_p_values(
            {"positive": obs_nan, "negative": -obs_nan},
            {"positive": null, "negative": -null},
            labels, 5, correction="bonferroni",
        )
    assert report_nan["n_blocks"] == 5 and report_nan["n_blocks_tested"] == 4
    facts = dv._method_resolution_facts(
        "cnbs", n_perms=9, alpha=0.05, net_labels=labels, n_nodes=5
    )
    assert facts["tested_blocks"] == 5
    assert facts["raw_floor"] == pytest.approx(0.1)
    assert facts["adjusted_floor"] == pytest.approx(0.5)
    assert "raw ≈ 0.1" in facts["min_p_label"]
    assert "Bonferroni floor ≈ 0.5" in facts["min_p_label"]
    assert "(5 blocks)" in facts["min_p_label"]
    caption = " ".join(facts["captions"])
    assert "not nominal K" in caption and "5 actual testable blocks" in caption
    assert facts["warnings"] and "0.5" in facts["warnings"][0] and "0.05" in facts["warnings"][0]

    # Selected alpha is what is verified, not a hardcoded 0.05.
    relaxed = dv._method_resolution_facts(
        "cnbs", n_perms=9, alpha=0.6, net_labels=labels, n_nodes=5
    )
    assert relaxed["warnings"] == []

    # Unknown testable block count (available-case): do not claim nominal K.
    unknown = dv._method_resolution_facts(
        "cnbs", n_perms=9, alpha=0.05, net_labels=labels, n_nodes=5,
        missing_policy="available_case",
    )
    assert unknown["tested_blocks"] is None and unknown["adjusted_floor"] is None
    assert "m unknown" in unknown["min_p_label"]
    assert "not nominal K" in " ".join(unknown["captions"])

    # Tail acceleration is explicitly not applied to cNBS.
    accel = dv._method_resolution_facts(
        "cnbs", n_perms=9, alpha=0.05, acceleration="gpd",
        net_labels=labels, n_nodes=5,
    )
    assert any("not applied to cNBS" in c for c in accel["captions"])


# ---------------------------------------------------------------------------
# 3. Page split, navigation, direct entry and state


def test_design_analysis_boundary_navigation_and_direct_entry():
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    Y = _stack(8, 4, seed=13)
    app = _app(pheno, Y, active_tab="2. Design")
    assert not app.exception
    # Design owns model editing only; no method/run controls here.
    keys = {s.key for s in app.selectbox}
    assert {"design:select_your_analysis_question", "design:group_column",
            "design:reference_group_baseline", "design:target_group_contrast",
            "design:hypothesis_direction"} <= keys
    assert "design:select_method_profile" not in keys
    assert not any(b.key == "run_inference_btn" for b in app.button)
    assert app.button(key="design_continue_analysis").label == "Continue to Analysis →"
    preview_md = "\n".join(m.value for m in app.markdown)
    assert "Design preview" in preview_md and "Full rank" in preview_md
    assert "Observations" in preview_md and "Rank" in preview_md and "Residual df" in preview_md
    assert "Group 1 − Group 0" in preview_md and "Contrast estimable" in preview_md
    assert len([b for b in _preview_blocks(app)[0].split('class="mx-cell')]) - 1 == 16

    # Analysis owns inference settings only and renders the same draft summary.
    app.button(key="design_continue_analysis").click().run()
    assert not app.exception and app.session_state.active_tab == "3. Analysis"
    keys = {s.key for s in app.selectbox}
    assert "design:select_method_profile" in keys
    assert "design:significance_level_alpha" in keys
    assert "design:group_column" not in keys
    assert "design:hypothesis_direction" not in keys
    assert any(n.label == "E" for n in app.number_input)
    assert any(n.label == "H" for n in app.number_input)
    assert any(b.key == "run_inference_btn" and b.label == "Run analysis" for b in app.button)
    summary = _summary_html(app)
    assert "Two-sample t-test" in summary
    assert "Group 1 − Group 0" in summary
    assert "TFNBS" in summary and "Edge" in summary and "Max-statistic FWER" in summary
    assert "1,000" in summary and "0.000999" in summary
    captions = "\n".join(c.value for c in app.caption)
    assert "1/(B+1)" in captions and "0.000999" in captions
    assert "Contrast: Group (group): 1 - 0 [two-sided]" in captions  # configuration export
    assert "Method: tfnbs" in captions and "Permutations: 1000" in captions

    # Route back and retained state.
    app.button(key="analysis_back_to_design").click().run()
    assert not app.exception and app.session_state.active_tab == "2. Design"
    assert next(s for s in app.selectbox if s.key == "design:group_column").value == "group"

    # Direct entry to Analysis initializes the same draft defaults.
    direct = _app(pheno, Y, active_tab="3. Analysis")
    assert not direct.exception
    assert "Ready to run" in _summary_html(direct)
    assert "Two-sample t-test" in _summary_html(direct)
    assert direct.button(key="run_inference_btn").label == "Run analysis"
    assert not any(s.key == "design:group_column" for s in direct.selectbox)


def test_contrast_reversal_and_pairing_in_design_ui():
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    Y = _stack(8, 4, seed=17)
    app = _app(pheno, Y, active_tab="2. Design")
    assert not app.exception
    # Reverse the contrast from the live controls.
    next(s for s in app.selectbox if s.key == "design:reference_group_baseline").set_value(1).run()
    next(s for s in app.selectbox if s.key == "design:target_group_contrast").set_value(0).run()
    assert not app.exception
    body = "\n".join(m.value for m in app.markdown)
    assert "Group 0 − Group 1" in body
    assert "Group 0 · n = 4" in body and "Group 1 · n = 4" in body
    assert "Contrast not estimable" not in body

    # Covariate model exposes the covariate in the live preview.
    cov_pheno = pheno.copy()
    cov_pheno["age"] = [21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0]
    app = _app(
        cov_pheno, Y, active_tab="2. Design",
        extra={"design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff": True,
               "design:nuisance_covariates_2": ["age"]},
    )
    assert not app.exception
    preview_md = "\n".join(m.value for m in app.markdown)
    # Long labels carry a balanced hyphenated break hint instead of an arbitrary mid-word split.
    assert '<div class="mx-col-label">Inter-\u200bcept</div>' in preview_md
    assert '<div class="mx-col-label">age</div>' in preview_md
    assert '<div class="mx-col-label">Group</div>' in preview_md
    model_box = next(
        s for s in app.selectbox
        if s.key == "design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff"
    )
    assert model_box.value is True
    assert "GLM on the group indicator" in "\n".join(c.value for c in app.caption)

    # Paired view shows differences, not a pooled two-group matrix.
    pair_pheno = pd.DataFrame({
        "subject_id": ["s0", "s1", "s2", "s0", "s1", "s2"],
        "condition": ["rest", "rest", "rest", "task", "task", "task"],
    }).iloc[[3, 0, 1, 4, 2, 5]].reset_index(drop=True)
    app = _app(
        pair_pheno, Y[:6], active_tab="2. Design",
        extra={
            "design:select_your_analysis_question": "Paired Condition",
            "design:baseline_condition": "rest",
            "design:target_condition": "task",
        },
    )
    assert not app.exception
    md = "\n".join(m.value for m in app.markdown)
    assert "Paired t-test (within-subject differences)" in "\n".join(s.value for s in app.selectbox if s.key == "design:statistical_model_display")
    assert "Intercept" in md and "Contrast c" in md
    assert "Paired subjects · n = 3" in md and "task − rest" in md
    caps = "\n".join(c.value for c in app.caption)
    assert "Paired design verified" in caps
    assert "not a pooled" in caps.lower()


# ---------------------------------------------------------------------------
# 4. Completed-run lineage, export/summary agreement and restore


def test_editing_draft_preserves_completed_run_summary_and_workspace_restore():
    from conninfpy.app.utils.workspace_io import build_workspace_archive, restore_workspace_archive

    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    Y = _stack(8, 4, seed=19)
    app = _app(
        pheno, Y, active_tab="3. Analysis",
        extra={
            "inference_result": "completed-result",
            "edges_df": pd.DataFrame(),
            "run_plan": {
                "method": "tfnbs", "alpha": 0.05, "n_permutations": 1000,
                "design_family": "two-sample", "reference_group": 0, "target_group": 1,
                "loaded_settings_hash": "fixture", "active_atlas_signature": "fixture",
                "question_type": "Group Difference",
            },
        },
    )
    assert not app.exception
    saved_plan = dict(app.session_state.run_plan)
    assert any("Completed results are preserved" in i.value for i in app.info)
    assert "Group 1 − Group 0" in _summary_html(app)

    # Edit the model draft in Design; completed run and run_plan stay untouched.
    app.button(key="analysis_back_to_design").click().run()
    next(s for s in app.selectbox if s.key == "design:reference_group_baseline").set_value(1).run()
    next(s for s in app.selectbox if s.key == "design:target_group_contrast").set_value(0).run()
    assert not app.exception
    assert app.session_state.inference_result == "completed-result"
    assert app.session_state.run_plan == saved_plan

    app.button(key="design_continue_analysis").click().run()
    assert not app.exception
    # The visible summary describes the edited draft; the completed run is intact.
    assert "Group 0 − Group 1" in _summary_html(app)
    assert app.session_state.run_plan == saved_plan
    assert app.session_state.inference_result == "completed-result"
    assert any("Completed results are preserved" in i.value for i in app.info)

    # Workspace round trip keeps the edited draft and the completed run separately.
    session = app.session_state
    keys = {
        "_workspace_widget_keys", "inference_result", "run_plan", "edges_df",
        "connectivity_data", "pheno_df", "dataset_info", "loaded_reference_atlas",
        "loaded_atlas_signature", "loaded_settings_hash", "active_tab",
    }
    try:
        keys.update(session["_workspace_widget_keys"])
    except (KeyError, AttributeError):
        pass
    state = {}
    for key in keys:
        try:
            state[key] = session[key]
        except (KeyError, AttributeError):
            continue
    ws_bytes, _ = build_workspace_archive(state, include_data=False)
    target = {}
    restore_workspace_archive(ws_bytes, target)
    assert target["run_plan"] == saved_plan
    assert target["inference_result"] == "completed-result"
    assert target["design:reference_group_baseline"] == 1
    assert target["design:target_group_contrast"] == 0


def test_run_summary_matches_executed_launch_kwargs_and_export_config():
    from conninfpy.app.utils.cli_export import build_analyze_export_plan, build_draft_run_plan

    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    Y = _stack(8, 4, seed=23)
    app = _app(pheno, Y, active_tab="3. Analysis")
    assert not app.exception
    summary = _summary_html(app)
    assert "Two-sample t-test" in summary and "Group 1 − Group 0" in summary
    assert "Two-sided" in summary and "TFNBS" in summary and "Edge" in summary
    assert "Max-statistic FWER" in summary and "1,000" in summary
    assert "0.000999" in summary

    captured = {}

    def fake_worker(**kwargs):
        captured.update(kwargs)

    with patch.object(di, "_run_inference_background", new=fake_worker):
        app.button(key="run_inference_btn").click().run()
    assert not app.exception
    assert captured, "launch did not call the worker"
    assert captured["test_type"] == "two-sample"
    assert captured["question_choice"] == "Group Difference"
    assert captured["operator_choice"] == "tfnbs"
    assert captured["n_perms"] == 1000
    assert captured["alpha"] == 0.05
    assert captured["tested_tail"] is None
    assert captured["var_equal"] is True
    assert captured["group1"].shape[0] == 4 and captured["group2"].shape[0] == 4

    # Draft plan and configuration export built from the same visible selections.
    plan = build_draft_run_plan(
        question_choice="Group Difference",
        design_family="two-sample",
        method="tfnbs",
        alpha=0.05,
        n_permutations=1000,
        seed=42,
        data_kind="fisher_z",
        group_col="group",
        reference_group=0,
        target_group=1,
        confound_vars=[],
        site_col=None,
        site_recipe="No site handling",
        harmonize=None,
        tested_tail=None,
        var_equal=True,
        use_mp=True,
        n_processes=None,
        acceleration="none",
        missing_policy="raise",
        min_coverage=0.8,
        operator_kwargs=captured["op_kwargs"],
        edge_mask_facts=None,
        primary_cell=None,
        roi_indices=None,
        net_labels=None,
        net_labels_source="atlas_networks",
        condition_confound_cols=[],
        preprocessing=None,
        fisher_history=[],
        design_facts={"missing_design_rows_dropped": 0},
    )
    export = build_analyze_export_plan(
        plan, {"mode": "fixture", "name": "fixture"}, public_mode=False
    )
    assert export.summary["inference_method"] == "tfnbs"
    assert export.summary["alpha"] == 0.05
    assert export.summary["n_permutations"] == 1000
    assert "1 - 0" in export.summary["contrast"]
    assert "two-sided" in export.summary["contrast"]
    captions = "\n".join(c.value for c in app.caption)
    assert "Contrast: Group (group): 1 - 0 [two-sided]" in captions
    assert "Method: tfnbs" in captions and "Permutations: 1000" in captions


def test_method_specific_summary_ui_for_bh_fdr_and_cnbs():
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(10)],
        "group": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
    })
    Y = _stack(10, 6, seed=29)
    atlas = _atlas(6, networks=["A", "A", "B", "B", "C", "D"])
    app = _app(
        pheno, Y, active_tab="3. Analysis", atlas=atlas,
        extra={"design:select_method_profile": "Fast edge-wise screen (BH-FDR)"},
    )
    assert not app.exception
    summary = _summary_html(app)
    assert "Not used (parametric)" in summary
    assert "t-distribution p-values" in summary
    captions = "\n".join(c.value for c in app.caption)
    assert "Parametric t-distribution p-values" in captions
    assert "1/(B+1)" not in captions
    assert "rough runtime" not in captions
    assert "permutation budget is not used" in captions

    # cNBS Bonferroni summary: raw grid vs adjusted floor with actual testable blocks.
    app = _app(
        pheno, Y, active_tab="3. Analysis", atlas=atlas,
        extra={
            "design:select_method_profile": "Diffuse block effect (FBC-TFNBS/cNBS)",
            "design:choose_specific_block_method": "cnbs",
            "design:permutation_budget_preset": "Custom",
            "design:number_of_permutations_b": 100,
            "design:significance_level_alpha": 0.05,
        },
    )
    assert not app.exception
    summary = _summary_html(app)
    # networks A,B,C,D with A has 2 nodes, B 2, C/D singleton -> present blocks = 8
    assert "raw" in summary and "Bonferroni floor" in summary and "(8 blocks)" in summary
    captions = "\n".join(c.value for c in app.caption)
    assert "actual testable blocks" in captions and "not nominal K" in captions
    warnings = "\n".join(w.value for w in app.warning)
    assert "cNBS Bonferroni-adjusted minimum attainable p" in warnings
    assert "selected α = 0.05" in warnings

    # Changing selected alpha to 0.1 clears the cNBS alpha warning.
    next(s for s in app.selectbox if s.key == "design:significance_level_alpha").set_value(0.1).run()
    assert not app.exception
    assert "selected α = 0.1" not in "\n".join(w.value for w in app.warning)
    assert "Bonferroni-adjusted minimum attainable p" not in "\n".join(w.value for w in app.warning)


def test_non_estimable_contrast_blocks_run_in_analysis():
    pheno = pd.DataFrame({
        "subject_id": [f"s{i}" for i in range(8)],
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
        "age": [3.0] * 8,
    })
    Y = _stack(8, 4, seed=31)
    app = _app(
        pheno, Y, active_tab="3. Analysis",
        extra={
            "design:select_your_analysis_question": "Continuous Predictor",
            "design:predictor_of_interest": "age",
            "design:nuisance_covariates": [],
        },
    )
    assert not app.exception
    assert any("Contrast not estimable" in e.value for e in app.error)
    run_button = next(b for b in app.button if b.key == "run_inference_btn")
    assert run_button.disabled is True
