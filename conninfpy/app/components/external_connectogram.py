"""Standalone visualisation of an externally supplied p or binary adjacency matrix."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from conninfpy.plot import (
    plot_external_connectogram,
    prepare_external_connectogram,
    preview_external_connectogram,
)
from conninfpy.plot.external import read_external_files

_PREVIEW_STATE_KEY = "external_preview_data"
_RESULT_STATE_KEY = "external_connectogram_data"
_SIGNATURE_STATE_KEY = "external_input_signature"
_UPLOADS_STATE_KEY = "_visualize_uploads"


def _keep_visualize_key(key: str) -> str:
    """Register Visualize widget keys for retention across entry/mode switches."""
    reg = dict(st.session_state.get("_workspace_widget_keys") or {})
    reg[key] = "visualize"
    st.session_state["_workspace_widget_keys"] = reg
    return key


def _visualize_file_uploader(label: str, *, key: str, **kwargs):
    """Upload widget that retains in-memory files across Visualize ↔ Analyze switches."""
    stored = dict(st.session_state.get(_UPLOADS_STATE_KEY) or {})

    def _remember():
        cur = dict(st.session_state.get(_UPLOADS_STATE_KEY) or {})
        val = st.session_state.get(key)
        if val:
            cur[key] = val
        else:
            cur.pop(key, None)
        st.session_state[_UPLOADS_STATE_KEY] = cur

    uploaded = st.file_uploader(label, key=key, on_change=_remember, **kwargs)
    if uploaded:
        stored[key] = uploaded
        st.session_state[_UPLOADS_STATE_KEY] = stored
        return uploaded
    saved = stored.get(key)
    if saved:
        if isinstance(saved, list):
            names = ", ".join(getattr(f, "name", "file") for f in saved)
            st.caption(f"Retained uploads ({len(saved)}): {names}")
        else:
            st.caption(f"Retained upload: {getattr(saved, 'name', 'file')}")
        if st.button("Remove retained file", key=f"remove_{key}"):
            stored.pop(key, None)
            st.session_state[_UPLOADS_STATE_KEY] = stored
            st.rerun()
    return saved or None


def _write_uploaded_nifti(uploaded_file, target_dir: Path) -> Path:
    name = Path(getattr(uploaded_file, "name", "volume.nii.gz")).name
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    raw = uploaded_file.read() if hasattr(uploaded_file, "read") else bytes(uploaded_file)
    dest = target_dir / name
    dest.write_bytes(raw)
    return dest


def _file_token(uploaded_file):
    if uploaded_file is None:
        return None
    name = getattr(uploaded_file, "name", None)
    if hasattr(uploaded_file, "getvalue"):
        raw = bytes(uploaded_file.getvalue())
    else:
        pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else None
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw = uploaded_file.read()
        if pos is not None and hasattr(uploaded_file, "seek"):
            uploaded_file.seek(pos)
    return (name, len(raw), hashlib.sha256(raw).hexdigest())


def render_external_connectogram(*, expanded: bool = False):
    with st.expander("Connectogram from an external matrix", expanded=expanded):
        st.caption(
            "No statistics or correction are calculated. Matrix rows and columns must use the same order."
        )
        matrix_kind = st.radio(
            "Matrix input",
            ["p-value matrix", "Binary 0/1 adjacency matrix"],
            horizontal=True,
            key=_keep_visualize_key("external_matrix_mode"),
        )
        matrix_type = "adjacency" if matrix_kind == "Binary 0/1 adjacency matrix" else "pvalue"
        matrix_file = _visualize_file_uploader("Headerless matrix CSV", type=["csv"], key="external_p")

        mode = st.radio(
            "ROI input",
            [
                "Atlas IDs",
                "ROI table CSV",
                "MNI sphere coordinates",
                "Binary NIfTI masks",
                "Multilabel NIfTI parcellation",
            ],
            horizontal=True,
            key=_keep_visualize_key("external_mode"),
        )

        ids_file = coords_file = rois_file = parcel_file = None
        mask_files = None
        choice = custom = None
        space = radius = None
        use_column = False
        project_bna = False

        if mode == "Atlas IDs":
            ids_file = _visualize_file_uploader("ROI IDs: one per line", type=["txt", "csv"], key="external_ids")
            choice = st.selectbox(
                "Atlas", ["Brainnetome 246", "Schaefer 200", "Custom label CSV"], key=_keep_visualize_key("external_atlas")
            )
            custom = (
                _visualize_file_uploader("Label table CSV: roi_id or id, name", type=["csv"], key="external_labels")
                if choice == "Custom label CSV"
                else None
            )
        elif mode == "ROI table CSV":
            rois_file = _visualize_file_uploader(
                "ROI table CSV (roi_id, roi_name/label, optional metadata)", type=["csv"], key="external_rois"
            )
        elif mode == "MNI sphere coordinates":
            coords_file = _visualize_file_uploader(
                "Coordinates CSV: x,y,z and optional radius_mm / inline annotations",
                type=["csv"],
                key="external_coords",
            )
            project_bna = st.checkbox("Project to Brainnetome", value=True, key=_keep_visualize_key("external_coords_project"))
            if project_bna:
                space = st.selectbox(
                    "MNI space",
                    ["MNI152NLin6Asym", "MNI152NLin2009cAsym", "MNI152"],
                    index=None,
                    placeholder="Select the coordinate space",
                    key=_keep_visualize_key("external_coords_space"),
                )
            use_column = st.checkbox("Use radius_mm column", key=_keep_visualize_key("external_radius_column"))
            radius = (
                None
                if use_column
                else st.number_input("Sphere radius (mm)", min_value=0.01, value=6.0, key=_keep_visualize_key("external_radius"))
            )
        elif mode == "Binary NIfTI masks":
            mask_files = _visualize_file_uploader(
                "Individual binary .nii/.nii.gz masks (in matrix order)",
                type=["nii", "gz"],
                accept_multiple_files=True,
                key="external_masks",
            )
            project_bna = st.checkbox("Project to Brainnetome", value=False, key=_keep_visualize_key("external_masks_project"))
            if project_bna:
                space = st.selectbox(
                    "MNI space",
                    ["MNI152NLin6Asym"],
                    index=None,
                    placeholder="Select the mask coordinate space",
                    key=_keep_visualize_key("external_masks_space"),
                )
        else:  # Multilabel NIfTI parcellation
            parcel_file = _visualize_file_uploader(
                "Multilabel 3D parcellation (.nii/.nii.gz)", type=["nii", "gz"], key="external_parcellation"
            )
            rois_file = _visualize_file_uploader(
                "ROI table CSV (optional if ROI IDs provided)", type=["csv"], key="external_rois"
            )
            ids_file = _visualize_file_uploader(
                "ROI voxel label IDs: one per line (optional if ROI table provided)",
                type=["txt", "csv"],
                key="external_ids",
            )
            project_bna = st.checkbox("Project to Brainnetome", value=False, key=_keep_visualize_key("external_parcel_project"))
            if project_bna:
                space = st.selectbox(
                    "MNI space",
                    ["MNI152NLin6Asym"],
                    index=None,
                    placeholder="Select the parcellation coordinate space",
                    key=_keep_visualize_key("external_parcel_space"),
                )

        annotations_file = _visualize_file_uploader(
            "Optional annotations CSV (keyed by roi_id)", type=["csv"], key="external_annotations"
        )

        if matrix_type == "pvalue":
            alpha = st.number_input(
                "p threshold (strictly less than)",
                min_value=0.000001,
                max_value=1.0,
                value=0.05,
                format="%.6f",
                key=_keep_visualize_key("external_alpha"),
            )
            p_type = st.selectbox("p-value type", ["unknown", "raw", "adjusted"], key=_keep_visualize_key("external_ptype"))
        else:
            alpha = None
            p_type = "not_applicable"
        unit = st.text_input("Inference unit", value="unknown", key=_keep_visualize_key("external_unit"))
        correction = st.text_input("Correction / method note", value="unknown", key=_keep_visualize_key("external_correction"))

        input_signature = (
            matrix_type,
            _file_token(matrix_file),
            mode,
            _file_token(ids_file),
            choice,
            _file_token(custom),
            _file_token(rois_file),
            _file_token(coords_file),
            bool(project_bna),
            space,
            bool(use_column),
            radius,
            tuple(_file_token(mf) for mf in mask_files) if mask_files else None,
            _file_token(parcel_file),
            _file_token(annotations_file),
            alpha,
            p_type,
            unit,
            correction,
        )
        if st.session_state.get(_SIGNATURE_STATE_KEY) != input_signature:
            st.session_state.pop(_PREVIEW_STATE_KEY, None)
            st.session_state.pop(_RESULT_STATE_KEY, None)
            st.session_state[_SIGNATURE_STATE_KEY] = input_signature

        preview_clicked = st.button("Preview ROI mapping", key="external_preview")
        draw_clicked = st.button("Draw external connectogram", key="external_draw")

        if preview_clicked or draw_clicked:
            try:
                if matrix_file is None:
                    raise ValueError("Provide the matrix CSV file.")
                atlas_spec = None
                if mode == "Atlas IDs":
                    if ids_file is None:
                        raise ValueError("Provide the ROI IDs file.")
                    if choice == "Custom label CSV":
                        if custom is None:
                            raise ValueError("Provide a custom label table.")
                        atlas_spec = custom
                    else:
                        atlas_spec = "bna" if choice == "Brainnetome 246" else "schaefer200"
                elif mode == "ROI table CSV" and rois_file is None:
                    raise ValueError("Provide the ROI table CSV file.")
                elif mode == "MNI sphere coordinates" and coords_file is None:
                    raise ValueError("Provide the coordinates CSV file.")
                elif mode == "Binary NIfTI masks" and not mask_files:
                    raise ValueError("Provide the binary NIfTI mask files.")
                elif mode == "Multilabel NIfTI parcellation":
                    if parcel_file is None or (rois_file is None and ids_file is None):
                        raise ValueError("Provide the multilabel parcellation and ROI table or IDs.")

                matrix_file.seek(0)
                if coords_file is not None:
                    coords_file.seek(0)
                if custom is not None and choice == "Custom label CSV":
                    custom.seek(0)
                if annotations_file is not None:
                    annotations_file.seek(0)
                    matrix, ids, coords, atlas, annotations = read_external_files(
                        matrix_file,
                        ids_file=ids_file,
                        coordinates_file=coords_file,
                        atlas_spec=atlas_spec,
                        annotations_file=annotations_file,
                    )
                else:
                    matrix, ids, coords, atlas = read_external_files(
                        matrix_file, ids_file=ids_file, coordinates_file=coords_file, atlas_spec=atlas_spec
                    )
                    annotations = None

                rois_df = None
                if rois_file is not None:
                    rois_file.seek(0)
                    rois_df = pd.read_csv(rois_file, dtype={"roi_id": str})

                if mode == "MNI sphere coordinates":
                    proj_arg = "bna" if project_bna else "none"
                elif mode in ("Binary NIfTI masks", "Multilabel NIfTI parcellation"):
                    proj_arg = "bna" if project_bna else None
                else:
                    proj_arg = None

                with TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    mask_paths = (
                        [_write_uploaded_nifti(mf, tmp_path) for mf in mask_files]
                        if mask_files
                        else None
                    )
                    parcel_path = (
                        _write_uploaded_nifti(parcel_file, tmp_path)
                        if parcel_file is not None
                        else None
                    )
                    prepared = prepare_external_connectogram(
                        matrix,
                        matrix_type=matrix_type,
                        roi_ids=ids,
                        atlas=atlas,
                        coordinates=coords,
                        space=space,
                        radius_mm=radius,
                        alpha=alpha,
                        p_type=p_type,
                        inference_unit=unit,
                        correction=correction,
                        rois=rois_df,
                        annotations=annotations,
                        masks=mask_paths,
                        project_to=proj_arg,
                        parcellation=parcel_path,
                    )
                st.session_state[_PREVIEW_STATE_KEY] = prepared
                if draw_clicked:
                    st.session_state[_RESULT_STATE_KEY] = prepared
                else:
                    st.session_state.pop(_RESULT_STATE_KEY, None)
            except (ValueError, OSError, UnicodeError) as exc:
                st.session_state.pop(_PREVIEW_STATE_KEY, None)
                st.session_state.pop(_RESULT_STATE_KEY, None)
                st.error(str(exc))

        preview_data = st.session_state.get(_PREVIEW_STATE_KEY) or st.session_state.get(_RESULT_STATE_KEY)
        if preview_data is not None:
            preview_df, summary = preview_external_connectogram(preview_data)
            st.caption(
                f"Mapping preview — mode: {summary['mode']}, matrix: {summary['matrix_type']}, "
                f"ROIs: {summary['n_rois']}, selected edges: {summary['n_edges']}"
            )
            st.dataframe(preview_df)

        data = st.session_state.get(_RESULT_STATE_KEY)
        if data is not None:
            ax = plot_external_connectogram(data)
            st.pyplot(ax.figure)
            png = io.BytesIO()
            ax.figure.savefig(png, format="png", bbox_inches="tight")
            svg = io.BytesIO()
            ax.figure.savefig(svg, format="svg", bbox_inches="tight")
            plt.close(ax.figure)
            st.dataframe(data.edges)
            st.download_button("Download PNG", png.getvalue(), "connectogram.png", "image/png", key="external_png")
            st.download_button("Download SVG", svg.getvalue(), "connectogram.svg", "image/svg+xml", key="external_svg")
            st.download_button(
                "Download pairs CSV", data.edges.to_csv(index=False), "connectogram_edges.csv", "text/csv", key="external_edges"
            )
            st.download_button(
                "Download nodes CSV", data.nodes.to_csv(index=False), "connectogram_nodes.csv", "text/csv", key="external_nodes"
            )
