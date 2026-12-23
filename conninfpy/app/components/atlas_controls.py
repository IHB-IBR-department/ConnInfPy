from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

from conninfpy.atlas import AtlasInfo
from conninfpy.atlas import resources as atlas_resources
from conninfpy.app.utils.atlas_prepare import render_atlas_prepare_ui
from conninfpy.app.utils.atlas_wizard import (
    custom_atlas_csv_template,
    inspect_atlas_readiness,
    load_custom_atlas_nifti,
)
from conninfpy.app.utils.helpers import (
    atlas_has_coords,
    atlas_has_networks,
    is_public_mode,
    load_custom_atlas_csv,
)
from conninfpy.app.utils.ui_state import persistent_file_uploader, persistent_key
from conninfpy.app.utils.workspace import atlas_display_name
from conninfpy.loaders.manifest import ManifestLoader


@st.cache_resource
def get_atlas(name: str) -> AtlasInfo:
    if name == "Schaefer-100 Yeo-7":
        return AtlasInfo.schaefer_100_yeo7()
    if name == "Schaefer-200 Yeo-7":
        return AtlasInfo.schaefer_200_yeo7()
    if name == "Schaefer-400 Yeo-7":
        return AtlasInfo.schaefer_400_yeo7()
    return AtlasInfo.bna_246()


def bundled_atlas_options() -> list[str]:
    options = ["Schaefer-100 Yeo-7", "Schaefer-200 Yeo-7", "Schaefer-400 Yeo-7"]
    if atlas_resources.atlas_resource_available("bna246.csv") and atlas_resources.atlas_resource_available("bna246_hierarchy.csv"):
        options.append("BNA-246")
    return options


def _direct_atlas_preflight(loader) -> SimpleNamespace:
    target = getattr(loader, "target_loader", loader)
    source = getattr(target, "atlas_metadata", None) or getattr(target, "atlas", None)
    atlas = None
    if isinstance(source, AtlasInfo):
        atlas = source
    elif source and str(source).lower().endswith(".csv"):
        path = Path(str(source)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Declared atlas metadata is unavailable: {source}.")
        atlas = AtlasInfo.from_csv(path)
    elif target.__class__.__name__ == "AbideSchaeferLoader":
        atlas = AtlasInfo.schaefer_100_yeo7()
    data_preview = loader.preview()
    data_rois = data_preview.n_rois
    if atlas is not None and data_rois is not None and len(atlas) != data_rois:
        raise ValueError(
            f"Declared atlas has {len(atlas)} rows, but the source data have {data_rois} ROIs."
        )
    n_rois = data_rois if data_rois is not None else (len(atlas) if atlas is not None else None)
    ids = atlas.label_ids.tolist() if atlas is not None and atlas.label_ids is not None else []
    return SimpleNamespace(
        full_atlas=atlas,
        atlas=atlas,
        source_rois=n_rois,
        retained_rois=n_rois,
        retained_ids=[int(value) for value in ids],
        excluded_ids=[],
    )


def _roi_correspondence(preflight, declared_name: str) -> None:
    atlas = preflight.full_atlas
    if atlas is None:
        return
    retained = set(preflight.retained_ids)
    rows = []
    for index, label in enumerate(atlas.labels):
        roi_id = (
            int(atlas.label_ids[index])
            if atlas.label_ids is not None else index + 1
        )
        rows.append({
            "ROI ID": roi_id,
            "Name": label,
            "Network": atlas.networks[index],
            "Status": "Retained" if roi_id in retained else "Excluded",
        })
    excluded = ", ".join(str(value) for value in preflight.excluded_ids) or "none"
    st.caption(
        f"{declared_name}: {preflight.retained_rois}/{len(atlas)} ROIs retained in data order; "
        f"excluded ROI IDs: {excluded}."
    )
    with st.expander("Review retained and excluded ROI correspondence", expanded=False):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_atlas_controls(loader=None, *, source_key: str = "synthetic"):
    """Render next-load atlas controls in Data and return atlas, label, and validity."""
    is_manifest = isinstance(loader, ManifestLoader)
    declared_name = "Dataset metadata"
    allow_unlabeled = False
    preflight = None
    preflight_error = None
    if loader is not None:
        try:
            if is_manifest:
                preflight = loader.atlas_preflight()
                declared_name = loader.declared_atlas_name or "Manifest atlas"
                allow_unlabeled = bool(loader.manifest.params.get("allow_unlabeled_rois"))
            else:
                preflight = _direct_atlas_preflight(loader)
                declared_name = preflight.atlas.source if preflight.atlas is not None else "Dataset metadata"
        except Exception as exc:
            preflight_error = str(exc)
            if is_manifest:
                declared_name = loader.declared_atlas_name or "Manifest atlas"
                allow_unlabeled = bool(loader.manifest.params.get("allow_unlabeled_rois"))

    has_dataset_atlas = preflight is not None and preflight.full_atlas is not None
    if preflight_error and loader is not None:
        has_dataset_atlas = True
    options = ["No atlas metadata", "Bundled atlas", "Custom atlas"]
    if has_dataset_atlas or allow_unlabeled:
        options.insert(0, "Dataset metadata")
    default_mode = "Dataset metadata" if has_dataset_atlas else "No atlas metadata"
    if loader is None and not st.session_state.get("atlas_mode"):
        default_mode = "Bundled atlas"
    if st.session_state.get("atlas_mode") == "Custom atlas CSV":
        st.session_state["atlas_mode"] = "Custom atlas"
    if st.session_state.get("_atlas_source_key") != source_key:
        st.session_state["_atlas_source_key"] = source_key
        st.session_state["atlas_mode"] = default_mode
        st.session_state.pop("atlas_correspondence_confirmed", None)
    st.session_state.setdefault("atlas_mode", default_mode)

    active = st.session_state.get("dataset_atlas") or st.session_state.get("loaded_reference_atlas")
    with st.expander("Atlas metadata for the next load", expanded=bool(preflight_error)):
        if active is not None:
            st.caption(
                f"Active analysis atlas: {atlas_display_name(active, 'loaded dataset')}. "
                "Changes here apply only when the next dataset is loaded."
            )
        atlas_mode = st.radio(
            "Atlas Metadata",
            options,
            key=persistent_key("atlas_mode", scope="atlas", options=options),
        )
        if "Dataset metadata" in options:
            st.caption(
                f"Declared dataset atlas: {declared_name}. "
                + ("The catalogue explicitly permits unlabeled ROI indices." if allow_unlabeled else "")
            )
        atlas_choice = atlas_mode
        base_atlas = None
        valid = True
        palette = None

        if atlas_mode == "Dataset metadata":
            if preflight_error:
                valid = False
                st.error(preflight_error)
                if "Brainnetome" in declared_name or "bna" in declared_name.lower():
                    st.info(
                        "Prepare the verified Brainnetome resources with "
                        "`conninfpy download-atlases --atlas bna --accept-licenses` (it downloads "
                        "the BrainMap profiles and lists the files to acquire by hand, with the "
                        "command that imports them), correct the declaration, "
                        "or explicitly choose No atlas metadata."
                    )
            elif preflight is not None:
                base_atlas = preflight.atlas
                atlas_choice = atlas_display_name(base_atlas, declared_name)
                _roi_correspondence(preflight, declared_name)
            elif allow_unlabeled:
                atlas_mode = "No atlas metadata"
                atlas_choice = atlas_mode
                st.info(f"{declared_name} has no verified ROI table in this distribution; using unlabeled ROI indices as declared.")
            else:
                valid = False
                st.error("No verified dataset atlas metadata is available.")
        elif atlas_mode == "Bundled atlas":
            atlas_options = bundled_atlas_options()
            atlas_choice = st.selectbox(
                "Reference Parcellation",
                atlas_options,
                key=persistent_key("atlas_choice", scope="atlas", options=atlas_options),
            )
            try:
                base_atlas = get_atlas(atlas_choice)
            except FileNotFoundError:
                valid = False
                st.error(
                    f"{atlas_choice} needs third-party atlas files that are not in the local cache. "
                    "Run `conninfpy download-atlases --accept-licenses` (the Brainnetome originals "
                    "are acquired by hand: the command lists them and the command that imports "
                    "them), or choose a bundled Schaefer atlas."
                )
            palette = {
                "Schaefer-100 Yeo-7": "yeo7_schaefer100_sidebar_palette.png",
                "Schaefer-200 Yeo-7": "yeo7_schaefer200_sidebar_palette.png",
                "Schaefer-400 Yeo-7": "yeo7_schaefer400_sidebar_palette.png",
                "BNA-246": "bna246_sidebar_palette.png",
            }.get(atlas_choice)
        elif atlas_mode == "Custom atlas":
            custom_format = st.radio(
                "Custom atlas format",
                ["ROI Table (CSV)", "3D Label Mask (NIfTI + optional LUT)"],
                key=persistent_key("custom_atlas_format", scope="atlas"),
            )
            custom_source = "Upload" if is_public_mode() else st.radio(
                "Custom atlas source", ["Path", "Upload"], horizontal=True,
                key=persistent_key("custom_atlas_source", scope="atlas"),
            )
            try:
                if custom_format == "ROI Table (CSV)":
                    if custom_source == "Path":
                        path = st.text_input("Atlas CSV path", key=persistent_key("custom_atlas_path", scope="atlas"))
                        if path:
                            base_atlas = load_custom_atlas_csv(path, source=f"Custom atlas: {path}")
                    else:
                        uploaded = persistent_file_uploader("Upload atlas CSV", type=["csv"], key="custom_atlas_upload")
                        if uploaded is not None:
                            uploaded.seek(0)
                            base_atlas = load_custom_atlas_csv(uploaded, source=f"Custom atlas: {uploaded.name}")
                    st.download_button(
                        "Download CSV template", data=custom_atlas_csv_template(),
                        file_name="custom_atlas_template.csv", mime="text/csv",
                        key="custom_atlas_template_download", width="stretch",
                    )
                else:
                    if custom_source == "Path":
                        nifti_path = st.text_input("3D label NIfTI path (.nii / .nii.gz)", key=persistent_key("custom_atlas_nifti_path", scope="atlas"))
                        lut_path = st.text_input("Optional LUT path (.csv / .tsv / .txt)", key=persistent_key("custom_atlas_lut_path", scope="atlas"))
                        if nifti_path:
                            base_atlas = load_custom_atlas_nifti(nifti_path, lut_path_or_buffer=lut_path or None, source=f"Custom NIfTI atlas: {nifti_path}")
                    else:
                        nifti_upload = persistent_file_uploader("Upload 3D label NIfTI", type=["nii", "gz"], key="custom_atlas_nifti_upload")
                        lut_upload = persistent_file_uploader("Upload optional LUT", type=["csv", "tsv", "txt", "lut"], key="custom_atlas_lut_upload")
                        if nifti_upload is not None:
                            base_atlas = load_custom_atlas_nifti(nifti_upload, lut_path_or_buffer=lut_upload, source=f"Custom NIfTI atlas: {nifti_upload.name}")
                if base_atlas is not None:
                    atlas_choice = f"Custom atlas ({len(base_atlas)} ROIs)"
                else:
                    valid = False
            except Exception as exc:
                valid = False
                st.error(f"Could not load custom atlas: {exc}")
            if base_atlas is not None:
                confirmed = st.checkbox(
                    "I confirm that these atlas rows match the data ROI IDs and order",
                    key=persistent_key("atlas_correspondence_confirmed", scope="atlas"),
                )
                valid = valid and confirmed
            with st.expander("Custom atlas format guide"):
                st.markdown(
                    "- **CSV table**: required `name`, `network`; optional `x, y, z`, `hemisphere`, `id`/`roi_id`. Rows must match matrix node order.\n"
                    "- **3D NIfTI mask**: integer labels (`0 = background`), with ROI order by ascending label ID; an optional LUT supplies names and networks.\n"
                    "- Region count alone never identifies an atlas. Review IDs, names, networks, coordinates and data order before loading."
                )

        if is_manifest:
            loader.set_atlas_disabled(atlas_mode != "Dataset metadata")
        if base_atlas is None:
            st.caption("Atlas metadata is optional for statistics. Network-aware methods and anatomical annotation require the corresponding metadata.")
        else:
            capabilities = [
                f"{len(base_atlas)} ROIs",
                "network labels" if atlas_has_networks(base_atlas) else "no network labels",
                "coordinates" if atlas_has_coords(base_atlas) else "no coordinates",
            ]
            st.caption(" · ".join(capabilities))
            n_nodes = preflight.retained_rois if preflight is not None else None
            readiness = inspect_atlas_readiness(base_atlas, n_nodes=n_nodes)
            if any(item.status == "error" for item in readiness):
                valid = False
            with st.expander("Atlas readiness checklist", expanded=any(item.status == "error" for item in readiness)):
                for item in readiness:
                    icon = {"ok": "✓", "warning": "!", "error": "✕"}[item.status]
                    st.markdown(f"**{icon} {item.label}** — {item.detail}")
                    if item.guidance and item.status != "ok":
                        st.caption(item.guidance)
        if palette:
            st.image(str(Path(__file__).resolve().parent.parent / "assets" / palette), width=360)
        render_atlas_prepare_ui()

    st.session_state.active_atlas_signature = "|".join([
        atlas_mode, atlas_choice, str(len(base_atlas)) if base_atlas is not None else "0",
        str(getattr(base_atlas, "source", "")) if base_atlas is not None else "",
    ])
    return base_atlas, atlas_choice, valid
