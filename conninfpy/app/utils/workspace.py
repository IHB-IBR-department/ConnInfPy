"""Presentation and navigation shared by the analysis steps."""

from datetime import datetime, timezone
import base64
from html import escape
from pathlib import Path

import streamlit as st


DATA_TAB = "1. Data Ingestion & Preprocessing"
DESIGN_TAB = "2. Design"
ANALYSIS_TAB = "3. Analysis"
RESULTS_TAB = "4. Results"
ANNOTATION_TAB = "4. Brainnetome Annotation"
DOCS_TAB = "6. Workspace Documentation"
ANALYZE_TABS = [DATA_TAB, DESIGN_TAB, ANALYSIS_TAB, RESULTS_TAB]


@st.cache_data(show_spinner=False)
def _workflow_banner_data():
    path = Path(__file__).resolve().parents[1] / "assets" / "conninf_workflow_banner_strip.png"
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render_workspace_banner():
    alt = (
        "ConnInfPy workflow illustration: a brain with three coloured regional signals leads to "
        "stacked connectivity matrices, a group design and contrast, an inference distribution "
        "with a shaded tail, and a circular connectogram."
    )
    st.markdown(
        '<header class="workspace-banner">'
        '<div class="workspace-banner-art">'
        f'<img src="data:image/png;base64,{_workflow_banner_data()}" alt="{alt}"></div>'
        '<span class="workspace-wordmark">ConnInfPy</span></header>',
        unsafe_allow_html=True,
    )


def go_to_step(label, tab, *, key, primary=True):
    if st.button(label, key=key, type="primary" if primary else "secondary"):
        st.session_state.entry_mode = "Analyze"
        st.session_state.next_tab = tab
        st.rerun()


def require_analysis_step(*, annotation=False, key):
    """Guide an empty view to its earliest missing prerequisite."""
    has_data = st.session_state.get("connectivity_data") is not None
    has_result = st.session_state.get("inference_result") is not None
    if not has_data and not has_result:
        st.info("Load a dataset to begin your analysis.")
        go_to_step("Load data", DATA_TAB, key=f"{key}_data")
        return False
    if not has_result:
        st.info("Your dataset is ready. Configure and run an analysis to see results.")
        go_to_step("Configure analysis", DESIGN_TAB, key=f"{key}_design")
        return False
    if annotation and st.session_state.get("evidence_packet") is None:
        if st.session_state.get("annotation") is not None:
            detected = st.session_state.annotation["detected"]
            st.info("There are no detected connections at the selected threshold." if detected.empty else "The detected connections have no usable annotation evidence. Review atlas coverage.")
            go_to_step("Review annotation", RESULTS_TAB, key=f"{key}_annotation")
        else:
            st.info("Annotate the detected connections before preparing a report.")
            go_to_step("Annotate connections", RESULTS_TAB, key=f"{key}_annotation")
        return False
    return True


def remember_dataset(*, name, source, atlas, mode, **details):
    """Capture provenance only after a successful explicit load/generation."""
    data = st.session_state.connectivity_data
    pheno = st.session_state.get("pheno_df")
    subjects = None
    if pheno is not None:
        id_col = next((c for c in ("subject_id", "subject", "participant_id") if c in pheno), None)
        if id_col:
            subjects = int(pheno[id_col].nunique())
    st.session_state.dataset_info = {
        "name": str(name), "source": str(source), "mode": mode,
        "observations": int(data.shape[0]), "subjects": subjects,
        "n_rois": int(data.shape[1]), "atlas": str(atlas),
        "data_kind": st.session_state.get("connectivity_data_kind"),
        "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **details,
    }


def atlas_display_name(atlas, fallback):
    """A short name from the loaded atlas's provenance, without long citations."""
    source = str(getattr(atlas, "source", None) or fallback)
    if "schaefer" in source.lower():
        return f"Schaefer-{len(atlas)}"
    if "brainnetome" in source.lower() or "bna" in source.lower():
        return f"Brainnetome-{len(atlas)}"
    if "/" in source:
        source = Path(source).stem
    return source.split(";")[0]


def dataset_summary():
    """Describe loaded arrays or restored results-only dataset metadata."""
    data = st.session_state.get("connectivity_data")
    raw_info = st.session_state.get("dataset_info")
    result = st.session_state.get("inference_result")
    if data is None and not raw_info and result is None:
        return None
    info = dict(raw_info or {})
    info.setdefault("name", "Loaded session dataset" if data is not None else "Results-only workspace")
    info.setdefault(
        "source",
        "Source details unavailable for this earlier session"
        if data is not None
        else "Results-only archive (subject data omitted)",
    )
    if data is not None:
        info.setdefault("observations", int(data.shape[0]))
        info.setdefault("n_rois", int(data.shape[1]))
    else:
        info.setdefault("observations", "—")
        if "n_rois" not in info and result is not None:
            from conninfpy.app.utils.result_views import unwrap_result
            inner = unwrap_result(result)
            first_arr = next(iter(inner.values())) if hasattr(inner, "values") and len(inner) else None
            info["n_rois"] = int(first_arr.shape[0]) if first_arr is not None else "—"
        else:
            info.setdefault("n_rois", "—")
    info.setdefault("atlas", "Dataset metadata")
    atlas = st.session_state.get("dataset_atlas")
    if atlas is None:
        atlas = st.session_state.get("loaded_reference_atlas")
    if atlas is not None:
        info["atlas"] = atlas_display_name(atlas, info["atlas"])
    return info


def render_dataset_card(*, include_details: bool = True):
    info = dataset_summary()
    if info is None:
        return
    results_only = (
        st.session_state.get("connectivity_data") is None
        and st.session_state.get("inference_result") is not None
    )
    status_label = "Restored workspace (results only)" if results_only else "Validated"
    status_class = "warn" if results_only else "ok"
    subjects = info.get("subjects")
    subject_text = f"<span>{escape(str(subjects))} subjects</span>" if subjects not in (None, "—") else ""
    st.markdown(
        f'<div class="dataset-title">Active dataset: {escape(str(info["name"]))}</div>'
        '<div class="dataset-summary">'
        f'<span class="dataset-badge {status_class}">{"!" if results_only else "✓"} {escape(status_label)}</span>'
        f'<span>{escape(str(info["observations"]))} observations</span>'
        f'<span>{escape(str(info["n_rois"]))} ROIs</span>'
        f'{subject_text}'
        f'<span>{escape(str(info["atlas"]))}</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    if include_details:
        render_dataset_preprocessing_details(info)


def render_dataset_preprocessing_details(info=None):
    """Render provenance and known/unknown preprocessing facts for the active dataset."""
    info = dataset_summary() if info is None else info
    if info is None:
        return
    record = st.session_state.get("dataset_preprocessing")
    from conninfpy.app.utils.helpers import describe_per_site_facts, describe_preprocessing_facts
    with st.expander("Preprocessing details (known / unknown)", expanded=False):
        st.caption(f"Source: {info['source']}")
        for label, value, source in describe_preprocessing_facts(record):
            st.markdown(f"- **{label}:** {value} — *{source}*")
        per_site = describe_per_site_facts(record)
        if per_site:
            st.markdown("Per-site facts (combined dataset; no common value is claimed):")
            for site, value, source in per_site:
                st.markdown(f"- **Site `{site}` GSR:** {value} — *{source}*")
        st.caption(
            "Only facts with an explicit recorded source are stated; everything else is "
            "unknown and is never inferred from the connectivity values."
        )


def render_data_table(frame, **kwargs):
    """Readable labels and numeric formats; original values stay in exports."""
    names = {
        "i_roi": "Source ROI", "j_roi": "Target ROI", "i_bna": "Source Brainnetome region",
        "j_bna": "Target Brainnetome region", "t_signed": "Signed t statistic",
        "p_positive": "Corrected p · positive", "p_negative": "Corrected p · negative",
        "distance_mm": "Distance (mm)", "domain": "BrainMap domain", "term": "BrainMap term",
        "n_detected_endpoint_rois": "Detected endpoint ROIs",
        "share_detected_endpoint_rois": "Share of detected endpoint ROIs",
        "n_all_rois": "All ROIs", "share_all_rois": "Share of all ROIs",
        "n_rois": "ROIs", "max_likelihood_ratio": "Maximum likelihood ratio",
    }
    config = {}
    for column in frame.columns:
        label = names.get(column, str(column).replace("_", " ").capitalize())
        if str(column).startswith("share_"):
            config[column] = st.column_config.NumberColumn(label, format="percent")
        elif str(column).startswith("p_"):
            config[column] = st.column_config.NumberColumn(label, format="%.4g")
        else:
            config[column] = label
    st.dataframe(frame, column_config=config, **kwargs)


def render_analysis_context():
    info = dataset_summary()
    if info is None:
        st.caption("Start by loading a demo, importing a manifest, or creating a synthetic dataset.")
        return
    roi_idx = st.session_state.get("roi_indices")
    n_rois = len(roi_idx) if roi_idx is not None else info["n_rois"]
    pieces = [info["name"], f"{info['observations']} observations", f"{n_rois} ROIs", info["atlas"]]
    plan = st.session_state.get("run_plan") or {}
    if plan:
        if plan.get("question_type") == "Group Difference":
            pieces.append(f"{plan.get('target_group')} − {plan.get('reference_group')}")
        elif plan.get("question_type") == "Paired Condition":
            pieces.append(f"{plan.get('target_condition')} − {plan.get('baseline_condition')}")
        elif plan.get("interest_var"):
            pieces.append(str(plan["interest_var"]))
        if plan.get("method"):
            pieces.append(str(plan["method"]).upper())
        if plan.get("alpha") is not None:
            pieces.append(f"α = {plan['alpha']:g}")
    st.markdown('<div class="analysis-context">' + "<span>" + "</span><span>".join(escape(p) for p in pieces) + "</span></div>", unsafe_allow_html=True)


def render_progress(tabs):
    """Render the guided four-step Analyze progress bar."""
    state = st.session_state
    task = state.get("inference_task")
    task_status = getattr(task, "status", "") if task is not None else ""
    running = task_status == "running"
    cancelled = task_status in ("cancelled", "invalidated")
    failed = task_status == "failed"
    loaded = state.get("connectivity_data") is not None
    complete = state.get("inference_result") is not None
    edges = state.get("edges_df")
    annotation = state.get("annotation")
    results_status = (
        (f"{len(edges)} detected connections" if edges is not None and not edges.empty else "No detections")
        + (" · Annotated" if annotation is not None else "")
        if complete
        else "Needs analysis"
    )
    analysis_status = (
        "Running" if running
        else "Completed" if complete
        else "Cancelled (no result)" if cancelled
        else "Failed" if failed
        else "Ready to run" if loaded
        else "Needs data"
    )
    step_meta = [
        ("Data", "Loaded" if loaded else ("Results-only (no data)" if complete else "No data"), loaded),
        ("Design", "Completed run settings preserved" if complete else "Ready" if loaded else "Needs data", complete),
        ("Analysis", analysis_status, complete),
        ("Results", results_status, complete),
    ]
    n_steps = min(len(tabs), len(step_meta))
    styles = []
    for index, (tab, (_title, _status, done)) in enumerate(zip(tabs[:n_steps], step_meta[:n_steps], strict=True), start=1):
        selector = f".st-key-workspace_navigation .st-key-nav_step_{index} button"
        if done:
            styles.append(f"{selector} {{ color: #166534; border-bottom-color: #86efac; }}")
        elif running and index == 3:
            styles.append(f"{selector} {{ color: #795800; border-bottom-color: #d5b65a; }}")
        if state.active_tab == tab:
            styles.append(f"{selector} {{ color: #1d4ed8; box-shadow: inset 0 -2px 0 #2563eb; font-weight: 700; }}")
    # Style-only HTML uses Streamlit's event container, adding no visible row.
    st.html("<style>" + "\n".join(styles) + "</style>")
    for index, (col, (title, status, done), tab) in enumerate(zip(st.columns(n_steps), step_meta[:n_steps], tabs[:n_steps], strict=True), start=1):
        with col:
            label = f"{'✓ ' if done else ''}{index}. {title}"
            if st.button(label, key=f"nav_step_{index}", width="content", help=status):
                state.entry_mode = "Analyze"
                state.next_tab = tab
                st.rerun()


def render_restored_workspace_notice():
    """Show honest source-verification status and results-only guidance for restored sessions."""
    verification = st.session_state.get("_workspace_source_verification")
    restored_meta = st.session_state.get("_workspace_restored_meta")
    if not verification and not restored_meta:
        return
    if verification:
        overall = verification.get("overall")
        msg = verification.get("message", "")
        counts = verification.get("counts") or {}
        malformed = int(counts.get("malformed") or 0) if isinstance(counts, dict) else 0
        if overall in ("missing", "stale"):
            st.warning(f"Workspace source status ({overall}): {msg}")
        elif overall == "unknown" and malformed:
            st.warning(f"Workspace source status (unknown, {malformed} malformed reference(s)): {msg}")
        elif overall == "unknown":
            st.info(f"Workspace source status (unknown): {msg}")
        else:
            st.caption(f"Workspace source status ({overall}): {msg}")
    if st.session_state.get("connectivity_data") is None and st.session_state.get("inference_result") is not None:
        st.caption(
            "This workspace was restored without subject-level connectivity matrices. "
            "Inference results, companion comparisons, Brainnetome annotation, annotation evidence, "
            "and archive exports remain available; load data in Step 1 (or save with subject data) to re-run inference."
        )
