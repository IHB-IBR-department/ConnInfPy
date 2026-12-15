from typing import Any, Mapping, cast
"""Guided connectivity analysis workspace."""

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

st.set_page_config(page_title="ConnInfPy · Connectivity analysis", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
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
    [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; padding-bottom: 2rem; }
    .workspace-banner { width: 100%; margin-bottom: .2rem; }
    /* Show the artwork bounds (140, 235)-(2010, 500) of the 2172x724 source. */
    .workspace-banner-art { position: relative; width: 100%; aspect-ratio: 1870 / 265;
        overflow: hidden; }
    .workspace-banner-art img { position: absolute; display: block;
        width: 116.149733%; max-width: none !important; height: auto;
        left: -7.486631%; top: -88.679245%; }
    .workspace-wordmark { display: none; font-size: 1.55rem; font-weight: 700; }
    .analysis-context { display: flex; flex-wrap: wrap; gap: .35rem .9rem;
        font-size: .8rem; opacity: .72; margin-bottom: .1rem; }
    .analysis-context span + span { border-left: 1px solid rgba(128,128,128,.3); padding-left: .9rem; }
    .st-key-workspace_navigation { padding-bottom: .35rem; border-bottom: 1px solid rgba(128,128,128,.2); }
    .custom-card { padding: 1rem; border-radius: .5rem; margin-bottom: 1rem; }
    :is(.st-key-results_view, .st-key-annotation_view) [data-testid="stDownloadButton"] button:not(:disabled) {
        background: #167345; color: white; border: 1px solid #167345;
    }
    :is(.st-key-results_view, .st-key-annotation_view) [data-testid="stDownloadButton"] button:not(:disabled):hover {
        background: #105a35; color: white; border-color: #105a35;
    }
    :is(.st-key-results_view, .st-key-annotation_view) [data-testid="stDownloadButton"] button:focus-visible {
        outline: 3px solid #85bfa0; outline-offset: 2px;
    }
    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding-top: 4rem; }
        .analysis-context { gap: .35rem .6rem; }
        .analysis-context span + span { padding-left: .6rem; }
        .workspace-banner-art { display: none; }
        .workspace-wordmark { display: block; }
    }
</style>
""", unsafe_allow_html=True)


_, workspace_action, help_action = st.columns([0.68, 0.16, 0.16], vertical_alignment="center")
with help_action:
    if st.button("Help & documentation", key="nav_docs_btn", width="stretch"):
        st.session_state.entry_mode = "Analyze"
        st.session_state.next_tab = DOCS_TAB
        st.rerun()

if st.session_state.get("_workspace_restore_error"):
    st.error(st.session_state.pop("_workspace_restore_error"))
if st.session_state.get("_workspace_restore_banner"):
    st.success(st.session_state.pop("_workspace_restore_banner"))

base_atlas = None
atlas_choice = "No atlas metadata"
if st.session_state.entry_mode != "Analyze":
    st.caption(
        "Visualize draws connectograms from a matrix you supply, or from a finished Analyze result, "
        "without loading an analysis workspace. Switch to Analyze for dataset loading, atlas setup, "
        "statistical inference, and workspace save/restore."
    )
else:
    with workspace_action.popover("Workspace", width="stretch"):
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

render_workspace_banner()
if st.session_state.entry_mode == "Analyze":
    render_analysis_context()
with st.container(key="primary_entry_navigation"):
    col_vis, col_ana = st.columns(2)
    vis_active = st.session_state.entry_mode == "Visualize"
    ana_active = st.session_state.entry_mode == "Analyze"
    if col_vis.button(
        "Visualize",
        key="nav_entry_visualize",
        type="primary" if vis_active else "secondary",
        width="stretch",
    ):
        st.session_state.entry_mode = "Visualize"
        st.rerun()
    if col_ana.button(
        "Analyze",
        key="nav_entry_analyze",
        type="primary" if ana_active else "secondary",
        width="stretch",
    ):
        st.session_state.entry_mode = "Analyze"
        st.rerun()

if st.session_state.entry_mode == "Visualize":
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
            render_data_ingestion_view(base_atlas, atlas_choice, ANALYZE_TABS)
        elif active_tab == DESIGN_TAB:
            render_design_inference_view(base_atlas, ANALYZE_TABS)
        elif active_tab == ANALYSIS_TAB:
            render_design_inference_view(base_atlas, ANALYZE_TABS, analysis_only=True)
        else:
            with st.container(key="results_view"):
                render_inference_results_view(base_atlas)
