"""Streamlit rendering for accurate CLI command and YAML exports."""

from __future__ import annotations

import streamlit as st

from conninfpy.app.utils.cli_export import AnalyzeExportPlan


def render_cli_export_panel(
    plan: AnalyzeExportPlan,
    *,
    key_prefix: str,
    title: str = "Export CLI / YAML",
    expanded: bool = False,
) -> None:
    """Render exact recorded run summary, ``conninfpy compare`` CLI, and ``analysis.yaml`` export."""
    with st.expander(title, expanded=expanded):
        s = plan.summary
        ex = s.get("exclusions") or {}
        paths = s.get("paths") or {}
        covariates = s.get("covariates") or []
        const_rois = ex.get("constant_rois") or []

        st.markdown("**Recorded Export Specification**")
        st.caption(
            f"Contrast: {s.get('contrast')} | Method: {s.get('inference_method')} | "
            f"α = {s.get('alpha')} | Permutations: {s.get('n_permutations')} | "
            f"Seed: {s.get('seed')} | Missing: {s.get('missing_policy')}"
        )
        st.caption(
            f"Covariates: {', '.join(covariates) if covariates else 'None'} | "
            f"Site policy: {s.get('site_policy')}"
        )
        excl_parts = []
        if ex.get("source_observations") is not None:
            excl_parts.append(f"source={ex['source_observations']}")
        excl_parts.append(f"missing_connectivity_removed={ex.get('removed_missing_connectivity', 0)}")
        excl_parts.append(f"design_dropped={ex.get('design_dropped', 0)}")
        if ex.get("n_pairs_dropped_confound"):
            excl_parts.append(f"pairs_dropped_confound={ex['n_pairs_dropped_confound']}")
        if ex.get("roi_indices") is not None:
            excl_parts.append(f"roi_subset={len(ex['roi_indices'])}")
        if const_rois:
            excl_parts.append(f"constant_rois={len(const_rois)}")
        st.caption("Exclusions & QC: " + ", ".join(excl_parts))
        if paths:
            path_bits = [f"{k}={v}" for k, v in paths.items()]
            st.caption("Paths: " + "; ".join(path_bits))

        st.markdown("**Direct CLI (`conninfpy compare`)**")
        if plan.compare_status == "equivalent" and plan.compare_command:
            st.code(plan.compare_command, language="bash")
            st.download_button(
                "Download compare command (.sh)",
                data=f"#!/usr/bin/env bash\nset -euo pipefail\n{plan.compare_command}\n",
                file_name=f"{key_prefix}_compare.sh",
                mime="text/x-shellscript",
                key=f"{key_prefix}_compare_sh",
            )
        else:
            reason_txt = "; ".join(plan.compare_reasons) if plan.compare_reasons else "No equivalent CLI command."
            st.info(f"`conninfpy compare` unavailable: {reason_txt}")

        st.markdown("**Replay Config (`analysis.yaml` / `conninfpy run`)**")
        if plan.yaml_status == "replayable" and plan.yaml_command and plan.analysis_yaml:
            st.code(plan.yaml_command, language="bash")
            st.download_button(
                "Download analysis.yaml",
                data=plan.analysis_yaml,
                file_name="analysis.yaml",
                mime="application/x-yaml",
                key=f"{key_prefix}_yaml_dl",
            )
            st.code(plan.analysis_yaml, language="yaml")
        else:
            reasons_txt = "; ".join(plan.yaml_reasons) if plan.yaml_reasons else f"Status: {plan.yaml_status}"
            st.info(f"Runnable `conninfpy run analysis.yaml` unavailable ({plan.yaml_status}): {reasons_txt}")
            for prereq in plan.yaml_prerequisites:
                detail = prereq.get("detail") or prereq.get("kind") or ""
                if detail:
                    st.caption(f"Prerequisite: {detail}")
            if plan.analysis_yaml:
                st.download_button(
                    "Download partial analysis.yaml (requires input/fixes)",
                    data=plan.analysis_yaml,
                    file_name="analysis_partial.yaml",
                    mime="application/x-yaml",
                    key=f"{key_prefix}_yaml_partial_dl",
                )
