"""Guided connectivity analysis workspace."""

from typing import Any, Mapping, cast

import streamlit as st

from conninfpy.app.components.data_ingestion import render_data_ingestion_view
from conninfpy.app.components.visualize_workspace import render_visualize_workspace
from conninfpy.app.components.design_inference import render_design_inference_view
from conninfpy.app.components.inference_results import render_inference_results_view
from conninfpy.app.components.workspace_docs import render_workspace_docs_view
from conninfpy.app.utils.helpers import PROJECT_ROOT
from conninfpy.app.utils.ui_state import persistent_key, retain_widget_state
from conninfpy.app.utils.workspace import (
    ANALYZE_TABS, DATA_TAB, DESIGN_TAB, ANALYSIS_TAB, RESULTS_TAB, ANNOTATION_TAB, DOCS_TAB,
    render_analysis_context, render_progress, render_workspace_banner,
)
from conninfpy.app.utils.workspace_io import (
    LEGACY_TAB_REDIRECTS,
    WorkspaceArchiveError,
    apply_pending_workspace_restore,
    build_workspace_archive,
    inspect_workspace_archive,
    workspace_filename,
)

st.set_page_config(
    page_title="ConnInfPy · Connectivity analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)
try:
    apply_pending_workspace_restore(st.session_state, project_root=PROJECT_ROOT)
except WorkspaceArchiveError as _ws_restore_exc:
    st.session_state["_workspace_restore_error"] = str(_ws_restore_exc)
retain_widget_state()

tabs_list = [*ANALYZE_TABS, DOCS_TAB]
for key in (
    "connectivity_data", "connectivity_data_kind", "pheno_df", "inference_result", "edges_df",
    "companion_inference_result", "companion_edges_df", "companion_method", "annotation",
    "evidence_packet", "sub_atlas", "dataset_atlas", "roi_indices",
):
    st.session_state.setdefault(key, None)
st.session_state.setdefault("entry_mode", "Analyze")
if st.session_state.get("entry_mode") not in ("Visualize", "Analyze"):
    st.session_state.entry_mode = "Analyze"
if st.session_state.get("next_tab") is not None:
    st.session_state.active_tab = st.session_state.pop("next_tab")
_raw_tab = st.session_state.get("active_tab")
if _raw_tab in LEGACY_TAB_REDIRECTS:
    st.session_state.active_tab = LEGACY_TAB_REDIRECTS[_raw_tab]
elif _raw_tab == ANNOTATION_TAB:
    st.session_state.active_tab = RESULTS_TAB
if st.session_state.get("active_tab") not in tabs_list:
    st.session_state.active_tab = DATA_TAB

st.markdown("""
<style>
    header[data-testid="stHeader"] { display: none; }
    [data-testid="stMainBlockContainer"] {
        padding: .25rem 1.75rem 1.25rem 1.75rem;
        max-width: 1560px;
        margin: 0 auto;
    }
    [data-testid="stMainBlockContainer"]:has(.st-key-design_view) {
        padding-bottom: .5rem;
    }
    [data-testid="stMain"] { padding-top: 0 !important; }
    [data-testid="stAppViewContainer"] { top: 0; }
    section[data-testid="stMain"] > div { padding-top: 0 !important; }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: .42rem !important; }
    .stApp { background: #ffffff; }
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stCaptionContainer"] { margin-bottom: 0 !important; }
    .st-key-app_toolbar {
        border-bottom: 1px solid #e2e8f0;
        padding: .05rem 0 .45rem;
        margin-bottom: .05rem;
    }
    .st-key-app_toolbar [data-testid="stHorizontalBlock"] { align-items: center; gap: .35rem; }
    .st-key-app_toolbar .stColumn { align-self: center; }
    .st-key-app_toolbar button {
        min-height: 2.05rem;
        padding: .25rem .65rem;
        border-radius: .45rem;
        font-size: .95rem;
    }
    .st-key-app_toolbar .st-key-nav_entry_analyze button,
    .st-key-app_toolbar .st-key-nav_entry_visualize button {
        background: transparent;
        border: none;
        box-shadow: none;
        color: #334155;
        font-weight: 550;
    }
    .st-key-app_toolbar .st-key-nav_entry_analyze button:hover,
    .st-key-app_toolbar .st-key-nav_entry_visualize button:hover {
        background: #f1f5f9;
        color: #0f172a;
    }
    .st-key-workspace_popover button,
    .st-key-nav_docs_btn button {
        background: white;
        border: 1px solid #cbd5e1;
        color: #0f172a;
        font-weight: 550;
    }
    .st-key-workspace_popover button:hover,
    .st-key-nav_docs_btn button:hover { background: #f8fafc; border-color: #94a3b8; color: #0f172a; }
    .app-brand {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -.02em;
        color: #0f172a;
        line-height: 1.2;
        white-space: nowrap;
        padding-top: .1rem;
    }
    .workspace-banner { width: 100%; margin: .15rem 0 .1rem; }
    .workspace-banner-art { width: 100%; }
    .workspace-banner-art img { display: block; width: 100%; height: auto; max-width: 100% !important; }
    .workspace-wordmark { display: none; font-size: 1.45rem; font-weight: 800; color: #0f172a; }
    .analysis-context {
        display: flex;
        flex-wrap: wrap;
        gap: .25rem .75rem;
        font-size: .78rem;
        color: #475569;
        margin: .1rem 0 .15rem;
    }
    .analysis-context span + span { border-left: 1px solid #cbd5e1; padding-left: .75rem; }
    .st-key-workspace_navigation {
        padding-bottom: 0;
        border-bottom: 1px solid #e2e8f0;
        margin-bottom: .05rem;
    }
    .st-key-workspace_navigation [data-testid="stHorizontalBlock"] { gap: .25rem; }
    .st-key-workspace_navigation .stColumn { align-items: flex-start; }
    .st-key-app_toolbar .stColumn { align-items: stretch; }
    :is(.st-key-nav_step_1, .st-key-nav_step_2, .st-key-nav_step_3, .st-key-nav_step_4) button {
        background: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        color: #334155;
        font-weight: 550;
        padding: .45rem .4rem;
        min-height: 2.1rem;
        box-shadow: none;
    }
    :is(.st-key-nav_step_1, .st-key-nav_step_2, .st-key-nav_step_3, .st-key-nav_step_4) button:hover {
        background: #f8fafc;
        color: #0f172a;
    }
    button:focus-visible, [role="button"]:focus-visible {
        outline: 2px solid #2563eb;
        outline-offset: 2px;
    }
    [data-testid="stBaseButton-primary"] {
        background: #b42318;
        border-color: #b42318;
        color: #ffffff;
    }
    [data-testid="stBaseButton-primary"]:hover {
        background: #8f1c13;
        border-color: #8f1c13;
        color: #ffffff;
    }
    [data-testid="stBaseButton-primary"]:focus-visible {
        outline: 3px solid #fca5a5;
        outline-offset: 2px;
    }
    .dataset-title { font-size: 1.24rem; font-weight: 750; color: #0f172a; margin: 0 0 .25rem; line-height: 1.25; }
    .dataset-summary {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: .3rem .85rem;
        color: #334155;
        font-size: .92rem;
        margin: 0;
        line-height: 1.45;
    }
    .dataset-badge {
        display: inline-flex;
        align-items: center;
        gap: .25rem;
        padding: .12rem .5rem;
        border-radius: 999px;
        font-weight: 650;
        font-size: .8rem;
    }
    .dataset-badge.ok { background: #ecfdf3; color: #166534; border: 1px solid #86efac; }
    .dataset-badge.warn { background: #fff7ed; color: #9a3412; border: 1px solid #fdba74; }
    .st-key-data_view h3, .st-key-visualize_view h3 {
        font-size: 1.55rem;
        font-weight: 750;
        margin: 0;
        padding: 0;
        letter-spacing: -.01em;
        color: #0f172a;
    }
    .st-key-data_view h5 { font-size: 1.08rem; font-weight: 700; margin: .1rem 0 .25rem; padding: 0; color: #0f172a; }
    .st-key-data_view [data-testid="stVerticalBlock"] { gap: .32rem; }
    .st-key-data_view [data-testid="stHorizontalBlock"] { gap: .9rem; }
    .st-key-data_view [data-baseweb="select"] > div { min-height: 2rem; font-size: .88rem; }
    .st-key-data_view label p, .st-key-data_view [data-testid="stWidgetLabel"] p { font-size: .875rem; margin-bottom: .15rem; line-height: 1.35; }
    .st-key-data_view [data-testid="stCaptionContainer"] p { font-size: .8rem; margin-bottom: 0; color: #475569; line-height: 1.4; }
    .st-key-data_view [data-baseweb="radio"] { margin: .1rem 0; }
    .st-key-data_view [data-baseweb="radio"] label p { font-size: .875rem; }
    .st-key-data_view [data-testid="stSlider"] { padding-top: .15rem; padding-bottom: .15rem; }
    .st-key-data_view [data-testid="stSliderThumbValue"] p { color: #b42318; }
    .st-key-data_view [data-testid="stCheckbox"] { margin-top: .1rem; margin-bottom: .1rem; }
    .st-key-data_view .st-key-data_source_bar {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: .65rem;
        padding: .3rem .75rem .2rem;
    }
    .st-key-data_view .st-key-data_source_bar [data-testid="stVerticalBlock"] { gap: .15rem; }
    .st-key-data_view .st-key-data_source_bar [data-testid="stWidgetLabel"] p { font-size: .78rem; color: #475569; }
    .st-key-data_view .st-key-data_source_bar [data-testid="stElementContainer"] { margin: 0 !important; }
    .st-key-data_view .st-key-data_source_bar [data-testid="stWidgetLabel"] { margin-bottom: 0 !important; padding-bottom: 0 !important; min-height: 0; }
    .st-key-data_view .st-key-data_source_bar [data-testid="stRadio"] { margin: 0 !important; }
    .st-key-data_view .st-key-data_source_bar [role="radiogroup"] { margin-bottom: 0 !important; }
    .st-key-data_view [role="radiogroup"] { margin-bottom: 0; flex-wrap: wrap; }
    .st-key-data_view [data-testid="stRadio"] { margin-bottom: .1rem; }
    .st-key-data_view .st-key-data_source_bar [data-testid="stRadio"] > div { padding-bottom: 0; }
    .st-key-data_view [data-testid="stExpander"] { margin: 0; }
    .st-key-data_view [data-testid="stExpander"] summary { padding: .3rem .55rem; font-size: .9rem; min-height: 2.1rem; }
    .st-key-data_view [data-testid="stExpander"] summary p { font-size: .9rem; }
    .st-key-data_view .st-key-synthetic_workspace {
        border-color: #e2e8f0;
        border-radius: .75rem;
        padding: .6rem .85rem .5rem;
        margin-top: .1rem;
    }
    .st-key-data_view .st-key-synthetic_workspace [data-testid="stVerticalBlock"] { gap: .45rem; }
    .st-key-data_view .st-key-active_dataset_preview [data-testid="stCaptionContainer"] p { margin: 0; }
    .st-key-data_view .st-key-generate_dataset_btn button:not(:disabled) {
        background: white;
        color: #1d4ed8;
        border: 1.5px solid #2563eb;
        border-radius: .45rem;
        min-height: 2.15rem;
        font-weight: 650;
    }
    .st-key-data_view .st-key-generate_dataset_btn button:not(:disabled):hover {
        background: #eff6ff;
        color: #1e40af;
        border-color: #1d4ed8;
    }
    .st-key-data_view .st-key-generate_dataset_btn button:focus-visible {
        outline: 3px solid #93c5fd;
        outline-offset: 2px;
    }
    .st-key-data_view .st-key-generate_dataset_btn button {
        border-radius: .45rem;
        min-height: 2.15rem;
        font-weight: 650;
    }
    .st-key-data_view .st-key-btn_continue_to_design button {
        background: #167345;
        color: white;
        border: 1px solid #167345;
        border-radius: .45rem;
        min-height: 2.15rem;
        font-weight: 650;
    }
    .st-key-data_view .st-key-btn_continue_to_design button:hover {
        background: #105a35;
        border-color: #105a35;
        color: white;
    }
    .st-key-data_view .st-key-btn_continue_to_design button:focus-visible {
        outline: 3px solid #85bfa0;
        outline-offset: 2px;
    }
    .custom-card { padding: 1rem; border-radius: .5rem; margin-bottom: 1rem; }
    :is(.st-key-results_view, .st-key-annotation_view) [data-testid="stDownloadButton"] button:not(:disabled) {
        background: #167345; color: white; border: 1px solid #167345;
    }
    :is(.st-key-results_view, .st-key-annotation_view) [data-testid="stDownloadButton"] button:not(:disabled):hover {
        background: #105a35; color: white; border-color: #105a35;
    }
    :is(.st-key-results_view, .st-key-annotation_view) [data-testid="stDownloadButton"] button:not(:disabled):focus-visible {
        outline: 3px solid #85bfa0; outline-offset: 2px;
    }
    .ro-run-line {
        font-size: .86rem; color: #334155; margin: .15rem 0 .35rem;
    }
    .ro-stat-row {
        display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .5rem; margin: .25rem 0 .55rem;
    }
    .ro-stat {
        display: flex; align-items: baseline; gap: .65rem; padding: .25rem .4rem;
        border-right: 1px solid #cbd5e1;
    }
    .ro-stat:last-child { border-right: none; }
    .ro-stat-label { font-size: .88rem; font-weight: 650; color: #334155; }
    .ro-stat-value { font-size: 1.55rem; font-weight: 800; color: #0f172a; font-variant-numeric: tabular-nums; }
    .st-key-results_open_in_visualize button {
        background: #167345; color: #ffffff; border: 1px solid #167345;
        border-radius: .45rem; min-height: 2.25rem; font-weight: 650;
    }
    .st-key-results_open_in_visualize button:hover {
        background: #105a35; border-color: #105a35; color: #ffffff;
    }
    .st-key-results_open_in_visualize button:disabled {
        background: #94a3b8; border-color: #94a3b8; color: #ffffff;
    }
    .st-key-results_back_to_analysis button {
        background: #ffffff; color: #0f172a; border: 1.5px solid #334155;
        border-radius: .45rem; min-height: 2.25rem; font-weight: 600;
    }
    .st-key-results_back_to_analysis button:hover {
        background: #f8fafc; border-color: #0f172a; color: #0f172a;
    }
    .st-key-archive_export_download button {
        background: #ffffff; color: #0f172a; border: 1px solid #94a3b8;
        border-radius: .45rem; min-height: 2.1rem; font-weight: 600;
    }
    .st-key-archive_export_download button:hover {
        background: #f8fafc; border-color: #334155; color: #0f172a;
    }
    .st-key-vz_fullscreen button {
        background: #ffffff; color: #0f172a; border: 1px solid #94a3b8;
        border-radius: .45rem; min-height: 2.1rem; font-weight: 600;
    }
    .st-key-vz_fullscreen button:hover { background: #f8fafc; border-color: #334155; color: #0f172a; }
    .st-key-vz_clear_handoff button {
        background: #ffffff; color: #0f172a; border: 1px solid #94a3b8;
        border-radius: .45rem; min-height: 2.1rem; font-weight: 600;
    }
    .st-key-vz_handoff_html button {
        background: #167345; color: #ffffff; border: 1px solid #167345;
        border-radius: .45rem; min-height: 2.25rem; font-weight: 650;
    }
    .st-key-vz_handoff_html button:hover {
        background: #105a35; border-color: #105a35; color: #ffffff;
    }
    .st-key-design_view, .st-key-analysis_view { color: #0f172a; }
    .st-key-design_view [data-testid="stVerticalBlock"] {
        gap: .28rem;
    }
    .st-key-analysis_view [data-testid="stVerticalBlock"] { gap: .3rem; }
    .st-key-design_view label p, .st-key-analysis_view label p {
        font-size: .88rem; font-weight: 600; color: #0f172a; margin-bottom: .1rem;
    }
    .st-key-design_view [data-baseweb="select"] > div,
    .st-key-analysis_view [data-baseweb="select"] > div {
        min-height: 2.1rem; font-size: .9rem;
    }
    .step-page-head {
        display: flex; align-items: center; gap: 1rem; flex-wrap: wrap;
        margin: .05rem 0 .2rem;
    }
    .step-page-head h2 {
        font-size: 1.65rem; font-weight: 800; letter-spacing: -.015em;
        color: #0f172a; margin: 0; padding: 0; line-height: 1.2;
        border-right: 1px solid #cbd5e1; padding-right: 1rem;
    }
    .step-page-head .analysis-context {
        margin: 0; font-size: .92rem; color: #334155; display: flex;
        flex-wrap: wrap; gap: .25rem .85rem; align-items: center;
    }
    .step-page-head .analysis-context span + span {
        border-left: 1px solid #cbd5e1; padding-left: .85rem;
    }
    .da-section-title {
        font-size: 1.25rem; font-weight: 750; color: #0f172a; margin: .05rem 0 .15rem;
    }
    .design-preview-head, .run-summary-head {
        display: flex; align-items: center; gap: .7rem; margin: .05rem 0 .2rem;
    }
    .dp-title, .rs-title { font-size: 1.25rem; font-weight: 750; color: #0f172a; }
    .da-badge {
        display: inline-flex; align-items: center; gap: .3rem;
        border-radius: 999px; padding: .12rem .55rem;
        font-size: .8rem; font-weight: 650; white-space: nowrap;
    }
    .da-badge.ok { background: #ecfdf3; color: #166534; border: 1px solid #86efac; }
    .da-badge.warn { background: #fff7ed; color: #9a3412; border: 1px solid #fdba74; }
    .da-badge.bad { background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; }
    .da-badge.neutral { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
    .design-metrics {
        display: flex; flex-wrap: wrap; gap: 1.4rem 2.4rem; margin: .35rem 0 .55rem;
    }
    .dm-item { display: flex; align-items: baseline; gap: .55rem; }
    .dm-label { font-size: .9rem; font-weight: 650; color: #1e293b; }
    .dm-value { font-size: 1.22rem; font-weight: 750; color: #0f172a; font-variant-numeric: tabular-nums; }
    .design-matrix-head {
        display: flex; align-items: center; justify-content: center;
        gap: .75rem; flex-wrap: wrap; margin: .35rem 0 .25rem;
    }
    .design-matrix-title, .contrast-title {
        text-align: center; font-size: 1.02rem; font-weight: 750; color: #0f172a;
        margin: .35rem 0 .25rem;
    }
    .design-matrix-head .design-matrix-title { margin: 0; }
    .mx-key {
        display: flex; align-items: center; justify-content: center;
        gap: .55rem; flex-wrap: wrap; font-size: .74rem; color: #475569;
    }
    .mx-key-group { display: inline-flex; align-items: center; gap: .35rem; }
    .mx-key-item { display: inline-flex; align-items: center; gap: .2rem; white-space: nowrap; }
    .mx-key-label { color: #64748b; }
    .mx-swatch {
        display: inline-block; width: 12px; height: 12px;
        border: 1px solid #64748b; box-sizing: border-box;
    }
    .mx-swatch.mx-zero { background: #ffffff; }
    .mx-swatch.mx-one { background: #2563eb; }
    .mx-swatch.mx-cont { background: linear-gradient(90deg, rgb(225, 235, 255), rgb(55, 65, 255)); }
    .design-matrix-layout {
        margin-bottom: .15rem; max-height: 520px; overflow: auto;
    }
    .mx-panel {
        display: grid; align-items: start; width: max-content; margin: 0 auto;
    }
    .mx-columns {
        grid-column: 1; grid-row: 1;
        display: grid; gap: 1px; margin-bottom: 3px;
        width: 100%; box-sizing: border-box; padding: 0 1px;
    }
    .mx-col-label {
        text-align: center; font-size: .78rem; color: #0f172a; font-weight: 650;
        line-height: 1.1; padding: 0 .15rem; box-sizing: border-box;
        /* Wrap only at the break hints the label carries; never split a word mid-character. */
        overflow-wrap: normal; word-break: normal;
    }
    .mx-grid {
        grid-column: 1; grid-row: 2;
        display: grid; gap: 1px; background: #e2e8f0; border: 1px solid #94a3b8;
    }
    .mx-cell { width: 100%; height: 100%; background: #ffffff; }
    .mx-zero { background: #ffffff; }
    .mx-one { background: #2563eb; }
    .mx-na { background: #f1f5f9; }
    .mx-brackets {
        grid-column: 2; grid-row: 2;
        display: grid; row-gap: 1px; padding: 1px 0; align-self: start;
    }
    .mx-group { display: flex; align-items: center; gap: .4rem; min-height: 0; }
    .mx-bracket {
        display: block; width: 9px; height: 100%;
        border-left: 1.5px solid #64748b; border-top: 1.5px solid #64748b;
        border-bottom: 1.5px solid #64748b; border-radius: 5px 0 0 5px;
        box-sizing: border-box; flex: 0 0 auto;
    }
    .mx-group-label { font-size: .78rem; color: #1e293b; white-space: nowrap; line-height: 1; }
    .mx-truncated { font-size: .76rem; color: #475569; text-align: center; margin-top: .2rem; }
    .design-contrast {
        grid-column: 1 / -1; grid-row: 3; margin-top: .35rem;
        display: flex; flex-direction: column; align-items: flex-start;
    }
    .contrast-title, .contrast-footer {
        position: relative; left: calc(var(--mx-grid-width, 100%) / 2);
        transform: translateX(-50%); width: max-content;
    }
    .contrast-title { margin: 0 0 .25rem; }
    .contrast-grid {
        display: grid; gap: 1px; margin: 0; padding: 0 1px; box-sizing: border-box;
    }
    .contrast-cell {
        border: 1px solid #64748b; background: #ffffff; text-align: center;
        font-size: .82rem; padding: .06rem .25rem; font-variant-numeric: tabular-nums;
        min-width: 34px; box-sizing: border-box; width: 100%;
    }
    .contrast-footer {
        display: flex; justify-content: center; align-items: center; gap: .7rem;
        margin-top: .45rem; flex-wrap: nowrap;
    }
    .contrast-label { font-size: .92rem; font-weight: 650; color: #0f172a; }
    .run-summary-body { border-top: 1px solid #e2e8f0; margin-top: .05rem; }
    .rs-row {
        display: grid; grid-template-columns: 38% 62%; gap: .5rem;
        padding: .24rem 0; border-bottom: 1px solid #e2e8f0; font-size: .9rem;
    }
    .rs-label { color: #334155; font-weight: 650; }
    .rs-value { color: #0f172a; }
    .st-key-design_continue_analysis button,
    .st-key-run_inference_btn button {
        background: #167345; color: #ffffff; border: 1px solid #167345;
        border-radius: .45rem; min-height: 2.25rem; font-weight: 650;
    }
    .st-key-design_continue_analysis button:hover,
    .st-key-run_inference_btn button:hover {
        background: #105a35; border-color: #105a35; color: #ffffff;
    }
    .st-key-design_continue_analysis button:disabled,
    .st-key-run_inference_btn button:disabled {
        background: #94a3b8; border-color: #94a3b8; color: #ffffff;
    }
    .st-key-design_back_data button,
    .st-key-analysis_back_to_design button {
        background: #ffffff; color: #0f172a; border: 1.5px solid #334155;
        border-radius: .45rem; min-height: 2.25rem; font-weight: 600;
    }
    .st-key-design_back_data button:hover,
    .st-key-analysis_back_to_design button:hover {
        background: #f8fafc; border-color: #0f172a; color: #0f172a;
    }
    .st-key-design_continue_results button {
        background: #167345; color: #ffffff; border: 1px solid #167345;
        border-radius: .45rem; min-height: 2.25rem; font-weight: 650;
    }
    [data-testid="stLayoutWrapper"]:has(> .st-key-workspace_navigation) {
        position: sticky; top: 0; z-index: 70; background: #ffffff;
    }
    .st-key-workspace_navigation { background: #ffffff; }
    .dataset-advisory-summary {
        color: #334155; font-size: .88rem; line-height: 1.4; padding: .12rem 0;
    }
    .st-key-dataset_load_advisories [data-testid="stVerticalBlock"] { gap: .1rem; }
    .st-key-dataset_load_advisories [data-testid="stExpander"] summary {
        min-height: 1.9rem; padding: .2rem .45rem;
    }
    [data-testid="stAppViewContainer"]:has(:is(.st-key-data_actions, .st-key-design_actions, .st-key-analysis_actions, .st-key-results_actions)) [data-testid="stMain"] {
        height: calc(100vh - 4rem); height: calc(100dvh - 4rem);
    }
    :is(.st-key-data_actions, .st-key-design_actions, .st-key-analysis_actions, .st-key-results_actions) {
        position: fixed; left: 50%; bottom: 0; transform: translateX(-50%);
        width: min(calc(100vw - 3.5rem), 1504px); height: 4rem; box-sizing: border-box; z-index: 80;
        padding: .45rem .65rem; background: rgba(255, 255, 255, .98);
        border: 1px solid #cbd5e1; border-radius: .55rem .55rem 0 0;
        box-shadow: 0 -3px 12px rgba(15, 23, 42, .08);
    }
    /* While a run is in progress the run column stacks the status and the cancel button: the bar
       needs a second row and the main area gives up the same space (desktop layout only). */
    @media (min-width: 901px) {
        [data-testid="stAppViewContainer"]:has(.st-key-analysis_actions .st-key-cancel_inference_btn) [data-testid="stMain"] {
            height: calc(100vh - 6.5rem); height: calc(100dvh - 6.5rem);
        }
        .st-key-analysis_actions:has(.st-key-cancel_inference_btn) { height: 6.5rem; }
    }
    :is(.st-key-data_actions, .st-key-design_actions, .st-key-analysis_actions, .st-key-results_actions) [data-testid="stVerticalBlock"] {
        gap: .15rem;
    }
    [data-testid="stMainBlockContainer"]:has(:is(.st-key-data_view, .st-key-design_view, .st-key-analysis_view, .st-key-results_view)) {
        padding-bottom: 1rem; scroll-padding-bottom: 1rem; scroll-padding-top: 3rem;
    }
    [data-testid="stMainBlockContainer"] :is(input, button, select, textarea, [tabindex]) {
        scroll-margin-bottom: 1rem; scroll-margin-top: 3rem;
    }
    @media (max-width: 1200px) {
        .st-key-data_view .st-key-synthetic_output_options [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: .25rem;
        }
        .st-key-data_view .st-key-synthetic_output_options [data-testid="stColumn"] {
            width: 100%;
            flex: 1 1 100%;
        }
        .st-key-visualize_view [data-testid="stVerticalBlock"]:has(> .st-key-vz_handoff_source) {
            gap: .1rem !important;
        }
        .st-key-visualize_view [data-testid="stVerticalBlock"]:has(> .st-key-vz_handoff_source) [data-testid="stWidgetLabel"] {
            margin-bottom: -.2rem;
        }
        .st-key-visualize_view [data-testid="stVerticalBlock"]:has(> .st-key-vz_handoff_source) [data-testid="stExpander"] summary {
            padding: .45rem .65rem;
        }
    }
    @media (max-width: 900px) {
        [data-testid="stAppViewContainer"]:has(:is(.st-key-data_actions, .st-key-design_actions, .st-key-analysis_actions, .st-key-results_actions)) [data-testid="stMain"] {
            height: 100%;
        }
        [data-testid="stMainBlockContainer"] { padding: .75rem .75rem 1.5rem; }
        [data-testid="stMainBlockContainer"]:has(:is(.st-key-data_view, .st-key-design_view, .st-key-analysis_view, .st-key-results_view)) {
            padding-bottom: 1.5rem;
        }
        :is(.st-key-data_actions, .st-key-design_actions, .st-key-analysis_actions, .st-key-results_actions) {
            position: static; transform: none; width: auto; height: auto; padding: .35rem 0;
            border: 0; border-top: 1px solid #e2e8f0; border-radius: 0; box-shadow: none;
        }
        .st-key-app_toolbar button { padding: .25rem .4rem; font-size: .85rem; }
        .app-brand { font-size: 1.2rem; }
        .workspace-banner-art { display: none; }
        .workspace-wordmark { display: block; }
    }
</style>
""", unsafe_allow_html=True)

_vis_active = st.session_state.entry_mode == "Visualize"
_ana_active = st.session_state.entry_mode == "Analyze"
_active_nav_css = []
if _ana_active:
    _active_nav_css.append(
        ".st-key-app_toolbar .st-key-nav_entry_analyze button {"
        " color: #1d4ed8; font-weight: 700; box-shadow: inset 0 -2px 0 #2563eb; }"
    )
if _vis_active:
    _active_nav_css.append(
        ".st-key-app_toolbar .st-key-nav_entry_visualize button {"
        " color: #1d4ed8; font-weight: 700; box-shadow: inset 0 -2px 0 #2563eb; }"
    )
if _active_nav_css:
    st.html("<style>" + "\n".join(_active_nav_css) + "</style>")


def _render_workspace_popover():
    has_saveable = (
        st.session_state.get("dataset_info") is not None
        or st.session_state.get("connectivity_data") is not None
        or st.session_state.get("inference_result") is not None
    )
    if has_saveable:
        include_data = st.checkbox(
            "Include subject data",
            value=False,
            key=persistent_key("workspace_include_data", scope="workspace_ui"),
            help="Off by default: saves results, atlas, annotation, annotation evidence, and UI state without subject-level matrices.",
        )
        reg = st.session_state.get("_workspace_widget_keys") or {}
        ui_sig = tuple(sorted((str(k), repr(st.session_state.get(k))) for k in reg))
        ws_memo = (
            "_workspace_zip_cache",
            id(st.session_state.get("dataset_info")),
            id(st.session_state.get("connectivity_data")),
            id(st.session_state.get("inference_result")),
            id(st.session_state.get("companion_inference_result")),
            id(st.session_state.get("annotation")),
            id(st.session_state.get("evidence_packet")),
            str(st.session_state.get("active_tab") or ""),
            bool(include_data),
            ui_sig,
        )
        if st.session_state.get("_workspace_zip_memo_key") != ws_memo:
            # st.session_state is a Mapping at runtime (SessionStateProxy in the stubs).
            ws_bytes, _ = build_workspace_archive(
                cast(Mapping[str, Any], st.session_state),
                include_data=bool(include_data),
                project_root=PROJECT_ROOT,
            )
            st.session_state["_workspace_zip_memo_key"] = ws_memo
            st.session_state["_workspace_zip_bytes"] = ws_bytes
        else:
            ws_bytes = st.session_state["_workspace_zip_bytes"]
        st.download_button(
            "Save workspace (.zip)",
            data=ws_bytes,
            file_name=workspace_filename(cast(Mapping[str, Any], st.session_state)),
            mime="application/zip",
            key="workspace_save_download",
            width="stretch",
            help=(
                "Pickle-free workspace archive (results, atlas, annotation, evidence and UI "
                "state, plus subject data when enabled). It never contains result_bundle.zip; the "
                "result bundle is only in the results-page Full Analysis Archive."
            ),
        )
    else:
        st.caption("Load data or results to save a workspace.")

    uploaded_ws = st.file_uploader(
        "Restore workspace (.zip)",
        type=["zip"],
        key="workspace_restore_upload",
        help="Accepts ConnInfPy workspace archives or unified analysis archives with a safe workspace/ layer.",
    )
    if uploaded_ws is not None:
        raw_ws_bytes = uploaded_ws.getvalue()
        try:
            insp = inspect_workspace_archive(raw_ws_bytes, project_root=PROJECT_ROOT)
            src_status = insp.source_verification["overall"]
            parts = [insp.summary.get("name") or "Workspace"]
            if insp.summary.get("method"):
                parts.append(str(insp.summary["method"]).upper())
            parts.append("with data" if insp.has_data else "results only")
            st.caption(f"{' · '.join(parts)} · source: {src_status}")
            if insp.legacy_unknowns:
                st.info("; ".join(insp.legacy_unknowns))
            if st.button("Restore workspace", key="workspace_apply_restore_btn", type="primary", width="stretch"):
                st.session_state["_pending_workspace_restore"] = raw_ws_bytes
                st.rerun()
        except WorkspaceArchiveError as exc:
            st.error(str(exc))


with st.container(key="app_toolbar"):
    brand_col, analyze_col, visualize_col, spacer_col, workspace_col, help_col = st.columns(
        [0.14, 0.085, 0.095, 0.49, 0.11, 0.08],
        vertical_alignment="center",
        gap="small",
    )
    with brand_col:
        st.markdown('<div class="app-brand">ConnInfPy</div>', unsafe_allow_html=True)
    with analyze_col:
        if st.button("Analyze", key="nav_entry_analyze", type="tertiary", width="stretch"):
            st.session_state.entry_mode = "Analyze"
            st.rerun()
    with visualize_col:
        if st.button("Visualize", key="nav_entry_visualize", type="tertiary", width="stretch"):
            st.session_state.entry_mode = "Visualize"
            st.rerun()
    with workspace_col:
        with workspace_col.popover("Workspace", key="workspace_popover", width="stretch"):
            if st.session_state.entry_mode == "Analyze":
                _render_workspace_popover()
            else:
                st.caption(
                    "Visualize works from the matrix you supply or a finished Analyze result. "
                    "Switch to Analyze to save or restore an analysis workspace."
                )
    with help_col:
        if st.button("Help", key="nav_docs_btn", width="stretch"):
            st.session_state.entry_mode = "Analyze"
            st.session_state.next_tab = DOCS_TAB
            st.rerun()

if st.session_state.get("_workspace_restore_error"):
    st.error(st.session_state.pop("_workspace_restore_error"))
if st.session_state.get("_workspace_restore_banner"):
    st.success(st.session_state.pop("_workspace_restore_banner"))

base_atlas = None
atlas_choice = "No atlas metadata"

if (
    st.session_state.entry_mode == "Analyze"
    and st.session_state.get("active_tab") == DATA_TAB
    and st.session_state.get("connectivity_data") is None
    and st.session_state.get("inference_result") is None
):
    render_workspace_banner()
if st.session_state.entry_mode == "Analyze" and st.session_state.get("active_tab") not in (DESIGN_TAB, ANALYSIS_TAB, RESULTS_TAB):
    render_analysis_context()

if st.session_state.entry_mode == "Visualize":
    with st.container(key="visualize_view"):
        render_visualize_workspace()
else:
    active_tab = st.session_state.active_tab
    with st.container(key="workspace_navigation"):
        render_progress(ANALYZE_TABS)
    if active_tab == DOCS_TAB:
        if st.button("← Back to Analyze", key="docs_back_to_analyze_btn"):
            back_tab = st.session_state.get("_last_analyze_tab")
            st.session_state.next_tab = back_tab if back_tab in ANALYZE_TABS else DATA_TAB
            st.rerun()
        render_workspace_docs_view()
    else:
        st.session_state["_last_analyze_tab"] = active_tab
        if active_tab == DATA_TAB:
            with st.container(key="data_view"):
                render_data_ingestion_view(base_atlas, atlas_choice, ANALYZE_TABS)
        elif active_tab == DESIGN_TAB:
            with st.container(key="design_view"):
                render_design_inference_view(base_atlas, ANALYZE_TABS)
        elif active_tab == ANALYSIS_TAB:
            with st.container(key="analysis_view"):
                render_design_inference_view(base_atlas, ANALYZE_TABS, analysis_only=True)
        else:
            with st.container(key="results_view"):
                render_inference_results_view(base_atlas)
