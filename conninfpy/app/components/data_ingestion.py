import io
import hashlib
import inspect
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import streamlit as st
from conninfpy.app.components.atlas_controls import render_atlas_controls
from conninfpy.app.utils.ui_state import persistent_key, persistent_file_uploader, reset_widget_scopes
from conninfpy.app.utils.workspace import (
    atlas_display_name, remember_dataset, render_dataset_card, render_dataset_preprocessing_details,
)

from conninfpy.loaders import (
    validate_loaded_dataset,
    NumpyLoader,
    AbideSchaeferLoader,
)
from conninfpy.loaders.manifest import drop_subjects_with_missing
from conninfpy.app.utils.lab_loaders import (
    ChinaCloseCloseLoader,
    MultiSiteOpenCloseLoader,
    OpenCloseLoader,
)
from conninfpy.sim.topologies import TopologyDatasetGenerator, list_scenarios

from conninfpy.app.utils.helpers import (
    LOADER_CLASSES,
    PROJECT_ROOT,
    is_public_mode,
    require_local_paths,
    atlas_has_networks,
    clear_downstream_results,
    fisher_clip_note,
    load_custom_datasets,
    make_sub_atlas,
    render_help,
    list_manifest_files,
    align_atlas_coordinates,
)
from conninfpy.app.utils.study_examples import STUDY_EXAMPLES, study_example_bytes
from conninfpy.app.utils.study_catalog import (
    apply_design_widget_values,
    discover_study_catalog,
    prepare_abide_connectivity,
)


# Approved desktop Data source row (2026-12-16): one segmented control routes to the four
# loaders. ``ingest_mode`` keeps the historical method names used by settings hashes,
# ``dataset_info`` and the Design handoff.
DATA_SOURCE_KEY = "data:select_data_source"
DATA_SOURCE_SYNTHETIC = "Synthetic"
DATA_SOURCE_DEMOS = "Built-in demos"
DATA_SOURCE_ZENODO = "Conninfpy Zenodo example"
DATA_SOURCE_IMPORT = "Import data"
DATA_SOURCE_CHOICES = (
    DATA_SOURCE_SYNTHETIC,
    DATA_SOURCE_DEMOS,
    DATA_SOURCE_ZENODO,
    DATA_SOURCE_IMPORT,
)

# Earlier two-level section state, kept in sync for restored workspaces.
_SECTION_EXAMPLES, _SECTION_ZENODO, _SECTION_IMPORT = "Try an example", "ConnInfPy data", "Your data"


def _legacy_data_source(section, method, use_internal_templates=False) -> str:
    """Map a stored section/method pair onto the Data source row."""
    if section not in (_SECTION_EXAMPLES, _SECTION_ZENODO, _SECTION_IMPORT):
        if use_internal_templates or method in ("Upload data", "Dataset Manifest (data.yaml)"):
            section = _SECTION_IMPORT
        elif method == "Example manifests (datasets/)":
            section = _SECTION_ZENODO
        else:
            section = _SECTION_EXAMPLES
    if section == _SECTION_ZENODO:
        return DATA_SOURCE_ZENODO
    if section == _SECTION_IMPORT:
        return DATA_SOURCE_IMPORT
    return DATA_SOURCE_DEMOS if method == "Built-in data" else DATA_SOURCE_SYNTHETIC


def _render_study_example_guidance():
    st.markdown("**Prepare your data**")
    st.caption(
        "Each ZIP is a synthetic format example, not research data. "
        "Extract it before selecting the documented folder in the local study importer."
    )
    if is_public_mode():
        st.caption("Public/Cloud import remains limited to uploaded 3D NumPy data; local folder paths are unavailable.")
    for example in STUDY_EXAMPLES:
        with st.expander(example.title, expanded=False):
            st.markdown(example.guidance)
            st.download_button(
                f"Download synthetic {example.key} example (.zip)",
                data=study_example_bytes(example),
                file_name=example.archive_name,
                mime="application/zip",
                key=f"study_example_download_{example.key}",
            )


def _demo_path(label, *, value, key):
    if is_public_mode():
        allowed = {
            "datasets/demo/ABIDE_mini/abide_mini.npz",
            "datasets/demo/ABIDE_mini/ABIDE1_Phenotypic_mini.csv",
            "datasets/demo/open_close/ihb_open_Schaefer200_strategy-4_GSR.npy",
            "datasets/demo/open_close/ihb_close_Schaefer200_strategy-4_GSR.npy",
            "datasets/demo/open_close/subject_order_ihb.txt",
            "datasets/demo/NBS_schizophrenia/nbs_schizophrenia.npy",
            "datasets/demo/NBS_schizophrenia/pheno.csv",
            "datasets/demo/NBS_schizophrenia/aal74_atlas.csv",
        }
        if value not in allowed:
            raise ValueError("Only built-in demo paths are allowed in public mode.")
        return str(PROJECT_ROOT / value)
    return st.text_input(label, value=value, key=key)


def _open_manifest(path, manifest_data=None):
    require_local_paths()
    from conninfpy.loaders.manifest import ManifestLoader
    if manifest_data is None:
        return ManifestLoader(path)
    loader = ManifestLoader.from_dict(manifest_data, source_root=Path(path).resolve().parent)
    loader.manifest_path = path
    loader.manifest.manifest_path = path
    return loader


def _resolve_manifest_input(path: str) -> str:
    """Resolve a pasted manifest path against the CWD, then the project root."""
    require_local_paths()
    p = Path(path.strip()).expanduser()
    if p.is_absolute() or p.is_file():
        return str(p)
    candidate = PROJECT_ROOT / p
    return str(candidate) if candidate.is_file() else str(p)


def _render_manifest_wizard():
    """Inspect, resolve, validate, and load a local in-memory study draft."""
    import tempfile
    from conninfpy.app.utils.manifest_draft import (
        apply_review_to_manifest,
        dump_manifest_yaml,
        inspect_study_draft,
        parse_manifest_yaml,
        validate_manifest_draft,
    )

    loader = None
    ts_required = False
    with st.expander("Import a study folder or file", expanded=True):
        input_method = st.radio(
            "Study input",
            ["Path on this machine", "Choose files", "Choose a folder"],
            horizontal=True,
            key="wizard_input_method",
            help="Direct paths inspect large studies in place. Pickers copy bytes into disclosed local session staging.",
        )
        picked_files = None
        data_path = ""
        if input_method == "Path on this machine":
            data_path = st.text_input(
                "Study folder or 3D NumPy file path",
                value="",
                placeholder="/path/to/study, /path/to/fmriprep, or /path/to/stack.npy",
                key=persistent_key("data:wizard_data_dir", scope="data"),
            )
            st.caption("Inspection reads this location in place; NumPy stacks use memory maps and NIfTI inspection reads headers.")
        else:
            st.warning(
                "The picker copies selected bytes to a local temporary folder for this session. "
                "It does not modify source files. Staging is replaced on a new inspection and cleaned up at session end; "
                "temporary paths are never offered as reusable manifest locations."
            )
            if input_method == "Choose files":
                picked_files = st.file_uploader(
                    "Study files",
                    type=["npy", "npz", "csv", "tsv", "nii", "gz"],
                    accept_multiple_files=True,
                    key="wizard_picked_files",
                )
            else:
                picked_files = st.file_uploader(
                    "Study folder",
                    type=["npy", "npz", "csv", "tsv", "nii", "gz"],
                    accept_multiple_files="directory",
                    key="wizard_picked_folder",
                )
        wiz_pheno_path = st.text_input(
            "Optional phenotype file path (participants.tsv / pheno.csv)",
            value="",
            key=persistent_key("data:wizard_pheno_path", scope="data"),
        )
        wiz_dataset_name = st.text_input(
            "Optional dataset name",
            value="",
            placeholder="My study",
            key=persistent_key("data:wizard_dataset_name", scope="data"),
        )
        wiz_use_bna = st.checkbox(
            "Explicitly use built-in Brainnetome-246 (BUILTIN:bna_246_2mm + BUILTIN:bna246.csv)",
            value=False,
            key=persistent_key("data:wizard_use_bna", scope="data"),
        )
        wiz_atlas_metadata = st.text_input(
            "Optional atlas metadata CSV path",
            value="",
            disabled=wiz_use_bna,
            key=persistent_key("data:wizard_atlas_metadata", scope="data"),
        )
        wiz_atlas_path = st.text_input(
            "Atlas label NIfTI path (required for fMRI extraction)",
            value="",
            disabled=wiz_use_bna,
            key=persistent_key("data:wizard_atlas_path", scope="data"),
        )

        if st.button("Inspect study", key="btn_inspect_folder_manifest"):
            previous_staging = st.session_state.pop("wizard_draft_staging", None)
            if previous_staging is not None:
                previous_staging.cleanup()
            staging = None
            inspect_path = data_path
            transient = False
            if input_method != "Path on this machine":
                if not picked_files:
                    st.error("Choose at least one supported file before inspection.")
                    st.stop()
                staging = tempfile.TemporaryDirectory(prefix="conninfpy-study-")
                root = Path(staging.name)
                try:
                    for uploaded in picked_files:
                        relative = Path(str(uploaded.name).replace("\\", "/"))
                        if relative.is_absolute() or ".." in relative.parts:
                            raise ValueError(f"Unsafe picked-file path: {relative}")
                        destination = root / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(uploaded.getvalue())
                except Exception:
                    staging.cleanup()
                    raise
                inspect_path = str(root)
                transient = True
                st.session_state["wizard_draft_staging"] = staging
            inspection = inspect_study_draft(
                inspect_path,
                pheno_path=wiz_pheno_path or None,
                atlas_image_path=None if wiz_use_bna else (wiz_atlas_path or None),
                atlas_metadata_path=None if wiz_use_bna else (wiz_atlas_metadata or None),
                use_builtin_bna=wiz_use_bna,
                dataset_name=wiz_dataset_name or None,
                transient=transient,
            )
            generation = int(st.session_state.get("wizard_draft_generation", 0)) + 1
            st.session_state["wizard_draft_generation"] = generation
            st.session_state["wizard_draft_inspection"] = inspection
            st.session_state["wizard_draft_yaml"] = inspection.manifest_yaml
            st.session_state["wizard_draft_applied_review_signature"] = None
            st.session_state["wizard_draft_validated_signature"] = None
            st.session_state["wizard_draft_loader"] = None
            st.rerun()

        inspection = st.session_state.get("wizard_draft_inspection")
        if inspection is None:
            return None, False
        generation = int(st.session_state.get("wizard_draft_generation", 0))
        st.markdown("**Inspection review**")
        st.write(
            f"Loader: `{inspection.detected_loader or 'unresolved'}` · observations: {inspection.n_subjects} · "
            f"ROIs: {inspection.n_rois or 'pending extraction'}"
        )
        if inspection.conditions:
            st.write(f"Conditions / groups detected: `{inspection.conditions}`")
        if inspection.transient:
            st.info("Source: session-staged copies. Load works in this session; reusable YAML export is disabled.")
        elif inspection.source_root:
            st.caption(f"Stable source root: `{inspection.source_root}`")
        for item in inspection.checklist:
            message = f"**{item.label}:** {item.detail}"
            if item.guidance:
                message += f"\n\n{item.guidance}"
            if item.status == "ok":
                st.success(message)
            elif item.status == "warning":
                st.warning(message)
            else:
                st.error(message)
        if inspection.file_records:
            st.dataframe(pd.DataFrame(inspection.file_records), width="stretch", hide_index=True)
        if inspection.atlas_evidence:
            st.markdown("**Atlas evidence**")
            for evidence in inspection.atlas_evidence:
                st.caption(evidence)
        if not inspection.ready_for_manifest or not inspection.manifest_dict:
            return None, False

        if inspection.pheno_records:
            initial_review = pd.DataFrame(inspection.pheno_records)
        else:
            initial_review = pd.DataFrame([
                {
                    "include": True,
                    "observation": index,
                    "file": record["file"],
                    "data_id": record["data_id"],
                    "pheno_id": "",
                    "match": "no phenotype table",
                }
                for index, record in enumerate(inspection.file_records)
            ])
        st.markdown("**ID and inclusion review**")
        st.caption(
            "Suggested `sub-` corrections are not applied until you review them. Retained IDs must be exact and unique; "
            "excluded files are named in the manifest and load provenance."
        )
        edited_review = st.data_editor(
            initial_review,
            key=f"wizard_id_review_{generation}",
            hide_index=True,
            width="stretch",
            disabled=["observation", "file", "data_id", "match"],
        )
        review_rows = edited_review.to_dict("records")
        pair_rows: dict[str, str] = {}
        if inspection.detected_loader == "FmriprepDerivativesLoader":
            st.markdown("**BOLD–confound pairing**")
            for record in inspection.file_records:
                options = ["", *list(record.get("pair_candidates") or [])]
                selected = str(record.get("pair") or "")
                pair_rows[str(record["file"])] = st.selectbox(
                    f"Confounds for `{record['file']}`",
                    options,
                    index=options.index(selected) if selected in options else 0,
                    format_func=lambda value: value or "No confound regression for this BOLD",
                    key=f"wizard_pair_{generation}_{record['file']}",
                )
        atlas_order = False
        if inspection.atlas_evidence:
            atlas_order = st.checkbox(
                "I confirm the atlas identity and the displayed ROI order",
                key=f"wizard_atlas_order_{generation}",
            )
        allow_unlabeled = st.checkbox(
            "Continue without atlas labels; use ROI indices only",
            key=f"wizard_allow_unlabeled_{generation}",
        )
        stack_order = False
        if "stack_order" in inspection.required_confirmations:
            stack_order = st.checkbox(
                "I confirm that phenotype rows pair with array slices in the displayed order",
                key=f"wizard_stack_order_{generation}",
            )
        missing_confounds = False
        if inspection.detected_loader == "FmriprepDerivativesLoader":
            missing_confounds = st.checkbox(
                "For any BOLD explicitly assigned no confound table, proceed without confound regression",
                key=f"wizard_missing_confounds_{generation}",
            )
        exclude_unmatched = False
        if inspection.unmatched_pheno_ids or any(row.get("match") in {"missing", "ambiguous"} for row in review_rows):
            exclude_unmatched = st.checkbox(
                "Explicitly exclude every unresolved data/phenotype row shown above",
                key=f"wizard_exclude_unmatched_{generation}",
            )
            if inspection.unmatched_pheno_ids:
                st.caption(f"Phenotype rows without reviewed data: `{inspection.unmatched_pheno_ids}`")

        review_signature_payload = repr([
            review_rows,
            sorted(pair_rows.items()),
            atlas_order,
            allow_unlabeled,
            stack_order,
            missing_confounds,
            exclude_unmatched,
        ]).encode("utf-8")
        current_review_signature = hashlib.sha256(review_signature_payload).hexdigest()
        current_yaml = st.session_state.get(f"wizard_yaml_editor_{generation}", inspection.manifest_yaml or "")
        if st.button("Apply review decisions to draft", key=f"wizard_apply_review_{generation}"):
            try:
                if atlas_order and allow_unlabeled:
                    raise ValueError("Choose confirmed atlas order or unlabeled ROIs, not both.")
                updated = apply_review_to_manifest(
                    inspection,
                    parse_manifest_yaml(current_yaml),
                    review_rows,
                    pair_rows=pair_rows,
                    exclude_unmatched=exclude_unmatched,
                )
                params = updated.setdefault("params", {})
                params.pop("atlas_order_confirmed", None)
                params.pop("allow_unlabeled_rois", None)
                params.pop("stack_order_confirmed", None)
                if atlas_order:
                    params["atlas_order_confirmed"] = True
                if allow_unlabeled:
                    params["allow_unlabeled_rois"] = True
                    params.pop("atlas_order_ids", None)
                    updated["paths"].pop("atlas", None)
                    updated["paths"].pop("atlas_metadata", None)
                if stack_order:
                    params["stack_order_confirmed"] = True
                if inspection.detected_loader == "FmriprepDerivativesLoader":
                    retained_files = {str(row["file"]) for row in review_rows if row.get("include", True)}
                    retained_pairs = [
                        pair for pair in updated["paths"].get("file_pairs", [])
                        if pair.get("bold") in retained_files
                    ]
                    if any(not pair.get("confounds") for pair in retained_pairs) and not missing_confounds:
                        raise ValueError("Resolve every BOLD–confound pair or explicitly accept unregressed extraction.")
                    params["missing_confounds_accepted"] = bool(missing_confounds)
                serialized = dump_manifest_yaml(updated)
                st.session_state["wizard_draft_yaml"] = serialized
                st.session_state[f"wizard_yaml_editor_{generation}"] = serialized
                st.session_state["wizard_draft_applied_review_signature"] = current_review_signature
                st.session_state["wizard_draft_validated_signature"] = None
                st.session_state["wizard_draft_loader"] = None
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        with st.expander("Advanced: view, edit, revalidate, and export the in-memory manifest", expanded=False):
            edited_yaml = st.text_area(
                "Manifest YAML (relative to the stable source root)",
                value=st.session_state.get("wizard_draft_yaml") or "",
                height=320,
                key=f"wizard_yaml_editor_{generation}",
            )
            current_yaml = edited_yaml
            if inspection.transient:
                st.caption("YAML export is unavailable for transient picker sources. Use a direct stable path to export reusable YAML.")
            else:
                st.download_button(
                    "Download source-root manifest.yaml",
                    data=current_yaml,
                    file_name="manifest.yaml",
                    mime="text/yaml",
                    key=f"wizard_download_manifest_{generation}",
                )
                st.caption("Store this YAML at the displayed source root, or adjust its relative paths before reuse.")
        signature_payload = repr([
            current_yaml,
            current_review_signature,
            inspection.source_root,
        ]).encode("utf-8")
        current_signature = hashlib.sha256(signature_payload).hexdigest()
        validated_signature = st.session_state.get("wizard_draft_validated_signature")
        if validated_signature and validated_signature != current_signature:
            st.warning("Draft or review decisions changed. Revalidation is required before loading.")
        if st.button("Revalidate draft", key=f"wizard_revalidate_{generation}"):
            try:
                if st.session_state.get("wizard_draft_applied_review_signature") != current_review_signature:
                    raise ValueError("Apply the current review decisions to the draft before revalidation.")
                candidate, _ = validate_manifest_draft(
                    parse_manifest_yaml(current_yaml), source_root=inspection.source_root
                )
                st.session_state["wizard_draft_loader"] = candidate
                st.session_state["wizard_draft_validated_signature"] = current_signature
                st.success("Draft validated in memory. No YAML file was saved or reloaded.")
            except Exception as exc:
                st.session_state["wizard_draft_loader"] = None
                st.session_state["wizard_draft_validated_signature"] = None
                st.error(f"Draft validation failed: {exc}")
        if st.session_state.get("wizard_draft_validated_signature") == current_signature:
            loader = st.session_state.get("wizard_draft_loader")
            if loader is not None:
                ts_required = loader.manifest.loader in {
                    "NiftiDirectoryLoader",
                    "CSVDirectoryLoader",
                    "FmriprepDerivativesLoader",
                    "TimeseriesDirectoryLoader",
                } or loader.manifest.params.get("data_kind") == "timeseries"
    return loader, ts_required


def _redact_demo_paths(value):
    if isinstance(value, str):
        return value.replace(str(PROJECT_ROOT), "<built-in>")
    if isinstance(value, dict):
        return {key: _redact_demo_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_demo_paths(item) for item in value]
    return value


def _redact_staging_paths(value, source_root):
    if isinstance(value, str):
        return value.replace(str(source_root), "<session-staged>")
    if isinstance(value, dict):
        return {key: _redact_staging_paths(item, source_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_staging_paths(item, source_root) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_staging_paths(item, source_root) for item in value)
    return value


class _UploadedNumpyLoader:
    name = "UploadedNumpyLoader"

    def __init__(self, data_bytes, name, data_kind, pheno_bytes=None):
        self.data_bytes = data_bytes
        self.filename = Path(name).name
        self.data_kind = data_kind
        self.pheno_bytes = pheno_bytes

    def load(self):
        from conninfpy.loaders.base import LoadedDataset
        data = np.load(io.BytesIO(self.data_bytes), allow_pickle=False)
        if not isinstance(data, np.ndarray) or data.ndim != 3 or data.dtype.kind not in "fiu":
            raise ValueError("Upload a numeric 3D .npy array.")
        if self.pheno_bytes:
            pheno = pd.read_csv(io.BytesIO(self.pheno_bytes))
            if len(pheno) != len(data):
                raise ValueError("Phenotype rows must match observations.")
        else:
            pheno = pd.DataFrame({"subject_id": [f"sub_{i:02d}" for i in range(len(data))]})
        if "subject_id" not in pheno:
            pheno["subject_id"] = [f"sub_{i:02d}" for i in range(len(data))]
        return LoadedDataset(data=data, pheno=pheno, data_kind=self.data_kind,
                             subject_ids=pheno["subject_id"].astype(str).tolist(),
                             provenance={"upload": self.filename})

    def preview(self):
        from conninfpy.loaders.base import DatasetPreview
        ds = self.load()
        n, t, r = ds.data.shape
        return DatasetPreview(n, n, r, t if self.data_kind == "timeseries" else None,
                              self.data_kind, None, None, ds.subject_ids[:5], 1,
                              len(self.data_bytes) / (1024 * 1024))

def _add_group_variance(values, added_percent, rng, *, time_points=30):
    """Add a percentage of the approximate Fisher-z sampling variance per edge."""
    if added_percent == 0.0:
        return values
    # For correlations from independent Gaussian time points, Var(atanh(r))
    # is approximately 1 / (T - 3), independently of the correlation strength.
    added_variance = (added_percent / 100.0) / (time_points - 3)
    rows, cols = np.triu_indices(values.shape[1], k=1)
    noise = rng.normal(0.0, np.sqrt(added_variance), size=(len(values), len(rows)))
    result = values.copy()
    result[:, rows, cols] += noise
    result[:, cols, rows] += noise
    return result


def synthetic_group_mean_figure(connectivity_data, pheno_df, data_kind):
    """Plot both observed group mean matrices with one shared color normalization.

    The two images use the same ``Normalize`` instance, colormap and symmetric
    limits derived from both matrices together. A single colorbar documents
    that shared scale; the returned metadata exposes the exact limits and image
    artists so tests can verify the mapping independently of colorbar count.
    """
    if pheno_df is None or "group" not in getattr(pheno_df, "columns", []):
        return None, None
    values = np.asarray(connectivity_data, dtype=float)
    if values.ndim != 3 or len(values) == 0:
        return None, None
    if len(pheno_df) != values.shape[0]:
        return None, None
    groups = sorted(pd.unique(pheno_df["group"].dropna()).tolist(), key=str)
    if len(groups) != 2:
        return None, None
    members = []
    for group in groups:
        indices = np.flatnonzero((pheno_df["group"] == group).to_numpy())
        if len(indices) == 0:
            return None, None
        members.append((group, indices, np.mean(values[indices], axis=0)))
    finite_max = max(
        (float(np.nanmax(np.abs(mean))) for _, _, mean in members if mean.size),
        default=0.0,
    )
    v_max = max(0.5, finite_max)
    norm = Normalize(vmin=-v_max, vmax=v_max)
    cmap = "RdBu_r"
    unit = "Fisher z" if data_kind == "fisher_z" else "correlation r"
    fig = plt.figure(figsize=(8.4, 3.05), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.055])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    images = []
    n_rois = values.shape[1]
    ticks = sorted({0, n_rois // 4, n_rois // 2, (3 * n_rois) // 4, max(0, n_rois - 1)})
    for axis, (group, indices, mean) in zip(axes, members, strict=True):
        image = axis.imshow(mean, cmap=cmap, norm=norm, interpolation="nearest")
        images.append(image)
        axis.set_title(f"Group {group} · n = {len(indices)}", fontsize=11)
        axis.set_xticks(ticks)
        axis.set_yticks(ticks)
        axis.tick_params(labelsize=8, length=2)
    colorbar_axis = fig.add_subplot(grid[0, 2])
    colorbar = fig.colorbar(images[1], cax=colorbar_axis)
    colorbar.set_label(unit, fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    metadata = {
        "groups": [
            {"code": group, "n": int(len(indices))}
            for group, indices, _ in members
        ],
        "unit": unit,
        "vmin": -v_max,
        "vmax": v_max,
        "norm": norm,
        "cmap": cmap,
        "images": images,
        "axes": axes,
        "colorbar": colorbar,
    }
    return fig, metadata


_PAIRED_SUBJECT_COLUMNS = ("subject_id", "subject", "participant_id")


def paired_condition_means(connectivity_data, pheno_df):
    """Per-condition mean matrices of an active two-condition paired dataset.

    Both means keep the ROI order of the active matrices and use the same
    participants: each subject must contribute exactly one observation to each of
    exactly two conditions. Any other layout (one condition, independent groups,
    unmatched or repeated subjects) returns ``None``, so no pair is invented.
    """
    if pheno_df is None or connectivity_data is None:
        return None
    values = np.asarray(connectivity_data, dtype=float)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1] != values.shape[2]:
        return None
    columns = list(getattr(pheno_df, "columns", []))
    if len(pheno_df) != values.shape[0] or "condition" not in columns:
        return None
    subject_column = next((column for column in _PAIRED_SUBJECT_COLUMNS if column in columns), None)
    if subject_column is None:
        return None
    conditions = pheno_df["condition"]
    if conditions.isna().any() or pheno_df[subject_column].isna().any():
        return None
    levels = list(dict.fromkeys(conditions.tolist()))
    if len(levels) != 2:
        return None
    indices, samples = [], []
    for level in levels:
        rows = np.flatnonzero((conditions == level).to_numpy())
        subjects = pheno_df.iloc[rows][subject_column].tolist()
        if len(set(subjects)) != len(subjects):
            return None
        indices.append(rows)
        samples.append(set(subjects))
    if samples[0] != samples[1]:
        return None
    return {
        "condition_column": "condition",
        "subject_column": subject_column,
        "levels": levels,
        "indices": indices,
        "n_subjects": len(samples[0]),
        "means": [np.mean(values[rows], axis=0) for rows in indices],
    }


def paired_condition_mean_figure(connectivity_data, pheno_df, data_kind, *, unit=None):
    """Plot the two condition means of a paired dataset on one shared symmetric scale.

    Both panels use the same ``Normalize`` instance, colormap and ROI order, and a
    single colorbar carries the units of the active matrices. Self-connections are
    excluded from the scale and drawn as zero. The returned metadata exposes the
    limits, norm and image artists so tests can check the mapping directly.
    """
    pairing = paired_condition_means(connectivity_data, pheno_df)
    if pairing is None:
        return None, None
    shown = []
    for mean in pairing["means"]:
        panel = np.array(mean, dtype=float, copy=True)
        np.fill_diagonal(panel, 0.0)
        shown.append(panel)
    off_diagonal = ~np.eye(shown[0].shape[0], dtype=bool)
    finite_max = max(
        (float(np.nanmax(np.abs(panel[off_diagonal]))) if off_diagonal.any() else 0.0 for panel in shown),
        default=0.0,
    )
    v_max = finite_max if np.isfinite(finite_max) and finite_max > 0 else 1.0
    norm = Normalize(vmin=-v_max, vmax=v_max)
    cmap = "RdBu_r"
    if unit is None:
        unit = "Fisher z" if data_kind == "fisher_z" else "correlation r"
    fig = plt.figure(figsize=(8.4, 2.5), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.055])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    n_rois = shown[0].shape[0]
    ticks = sorted({0, n_rois // 4, n_rois // 2, (3 * n_rois) // 4, max(0, n_rois - 1)})
    images = []
    for axis, level, rows, panel in zip(axes, pairing["levels"], pairing["indices"], shown, strict=True):
        image = axis.imshow(panel, cmap=cmap, norm=norm, interpolation="nearest")
        images.append(image)
        label = str(level)
        axis.set_title(f"{label[:1].upper() + label[1:]} · n = {len(rows)}", fontsize=11)
        axis.set_xticks(ticks)
        axis.set_yticks(ticks)
        axis.tick_params(labelsize=8, length=2)
    colorbar_axis = fig.add_subplot(grid[0, 2])
    colorbar = fig.colorbar(images[1], cax=colorbar_axis)
    colorbar.set_label(unit, fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    metadata = {
        "levels": list(pairing["levels"]),
        "n": [int(len(rows)) for rows in pairing["indices"]],
        "n_subjects": pairing["n_subjects"],
        "unit": unit,
        "vmin": -v_max,
        "vmax": v_max,
        "norm": norm,
        "cmap": cmap,
        "images": images,
        "means": pairing["means"],
    }
    return fig, metadata


def _active_connectivity_unit() -> str:
    """Units of the active matrices; Fisher z only after a recorded transform."""
    if st.session_state.get("connectivity_data_kind") == "fisher_z":
        return "Fisher z"
    kind = str(st.session_state.get("connectivity_estimator") or "").lower()
    method_fact = (st.session_state.get("dataset_preprocessing") or {}).get("connectivity_method")
    method = str(method_fact.get("value") if isinstance(method_fact, dict) else method_fact or "").lower()
    if "spearman" in kind or method == "spearman":
        return "Spearman ρ"
    if "partial" in kind or method == "partial":
        return "Partial correlation"
    return "correlation r"


def _pyplot_kwargs(pyplot, alt: str) -> dict:
    """Keyword arguments for a chart call: ``alt`` only where ``pyplot`` declares it.

    ``st.pyplot`` accepts ``alt`` from Streamlit 1.64. Older releases forward unknown
    keywords, so the parameter is detected rather than assumed.
    """
    try:
        accepts_alt = "alt" in inspect.signature(pyplot).parameters
    except (TypeError, ValueError):
        accepts_alt = False
    return {"alt": alt} if accepts_alt else {}


def _paired_preview_alt(meta) -> str:
    """Accessible name of the paired figure: both conditions, the unit and the shared limits."""
    first, second = (str(level) for level in meta["levels"])
    return (
        f"Mean connectivity matrices of the active dataset for the {first} and {second} conditions, "
        f"in {meta['unit']} on one symmetric scale from {meta['vmin']:.2g} to {meta['vmax']:.2g}; "
        "same ROI order in both panels."
    )


def _paired_preview_note(meta):
    st.caption(
        f"Active dataset: {meta['n_subjects']} participants with one observation per condition. "
        f"Common symmetric scale ±{meta['vmax']:.2g}, same ROI order, self-connections excluded. "
        "Draft changes do not alter it until the next load."
    )


def _render_active_dataset_actions():
    """Active dataset above a reserved action slot; the optional details follow the slot.

    The slot is returned for ``Continue to Design``, which is rendered once the settings
    hash is known at the end of the script.
    """
    render_dataset_card(include_details=False)
    for note in st.session_state.get("dataset_load_notes") or []:
        st.info(note)
    meta = _render_active_paired_preview()
    slot = st.empty()
    if meta is not None:
        _paired_preview_note(meta)
    render_dataset_preprocessing_details()
    return slot


def _catalog_summary_caption(variant) -> str:
    """One line under the preset: retained counts and, for a paired study, its pairing limitation."""
    counts = (
        f"{variant.n_observations or 'Unknown'} observations · "
        f"{variant.n_subjects or 'Unknown'} subjects · "
        f"{variant.n_rois or 'Unknown'} retained ROIs"
    )
    pairing = variant.pairing
    if pairing is None:
        return counts
    # The order file is the only source of subject IDs; the arrays carry none (study_catalog.py).
    return f"{counts} · Positional pairing · IDs from order file only"


def _render_pairing_and_preset_details(catalog_variant, catalog_preset):
    """Collapsed facts about the selected variant; the pairing limitation stays visible above."""
    with st.expander("Pairing and preset details", expanded=False):
        if catalog_variant.pairing:
            pairing = catalog_variant.pairing
            st.write(f"**Subject pairing:** {pairing.n_subjects} one-to-one positional pairs")
            st.caption(
                f"Condition order: {pairing.baseline}, {pairing.target}. "
                f"Order file: {pairing.order_source}. Sample IDs: {list(pairing.subject_ids_sample)}"
            )
            st.info(pairing.assumption)
            if pairing.session_detail:
                st.caption(pairing.session_detail)
        if catalog_preset:
            st.write(f"**Contrast direction:** {catalog_preset.contrast}")
            confounds = catalog_preset.design.get("confounds") or []
            if confounds:
                st.caption(f"Covariates: {', '.join(confounds)}")
            if catalog_preset.design.get("sites"):
                st.caption(f"Site column: {catalog_preset.design['sites']}")
            st.caption(
                f"Method: {catalog_preset.inference.get('method', 'tfnbs')} · "
                f"permutations: {catalog_preset.inference.get('n_permutations', 1000)} · "
                f"seed: {catalog_preset.inference.get('rng', 42)}"
            )
        elif catalog_variant.pairing:
            st.caption("Custom design does not inherit a preset. Choose the baseline and target in Design.")
        else:
            st.caption("Custom design does not inherit a preset; all Design controls are reset after loading.")


def _repository_example_picker(example_manifests, *, expanded: bool):
    """Repository example manifests; the only route while no catalogue folder is set."""
    with st.expander("Or use a repository example manifest", expanded=expanded):
        default_idx = 0
        if "datasets/abide_mini.yaml" in example_manifests:
            default_idx = example_manifests.index("datasets/abide_mini.yaml")
        return st.selectbox(
            "Select Example Manifest (.yaml)",
            example_manifests,
            index=default_idx,
            key=persistent_key('data:select_ingestion_manifest_file_yaml', scope='data', options=example_manifests),
        )


def _render_active_paired_preview():
    """Mean matrices per condition for the active paired dataset; never the draft.

    Returns the figure metadata, or ``None`` when the active dataset is not a paired design.
    """
    fig, meta = paired_condition_mean_figure(
        st.session_state.connectivity_data,
        st.session_state.pheno_df,
        st.session_state.get("connectivity_data_kind"),
        unit=_active_connectivity_unit(),
    )
    if fig is None:
        return None
    with st.container(key="active_paired_preview"):
        st.markdown(f"**Mean connectivity by condition ({meta['unit']})**")
        st.pyplot(fig, width="stretch", **_pyplot_kwargs(st.pyplot, _paired_preview_alt(meta)))
        plt.close(fig)
    return meta


def render_data_ingestion_view(base_atlas, atlas_choice, tabs_list):
    """Render the data-ingestion step (source selection, preview, validation)."""

    def _available_builtin_demos() -> list[str]:
        demos: list[str] = []
        if (PROJECT_ROOT / "datasets/demo/ABIDE_mini/abide_mini.npz").is_file():
            demos.append("ABIDE-mini")
        if (
            (PROJECT_ROOT / "datasets/demo/open_close/ihb_open_Schaefer200_strategy-4_GSR.npy").is_file()
            and (PROJECT_ROOT / "datasets/demo/open_close/ihb_close_Schaefer200_strategy-4_GSR.npy").is_file()
        ):
            demos.append("OpenClose")
        if (
            not is_public_mode()
            and (PROJECT_ROOT / "datasets/demo/NBS_schizophrenia/nbs_schizophrenia.npy").is_file()
            and (PROJECT_ROOT / "datasets/demo/NBS_schizophrenia/pheno.csv").is_file()
            and (PROJECT_ROOT / "datasets/demo/NBS_schizophrenia/aal74_atlas.csv").is_file()
        ):
            demos.append("NBS-Schizophrenia")
        return demos

    available_demos = _available_builtin_demos()
    example_manifests: list[str] = [] if is_public_mode() else list_manifest_files()
    custom_ds = {} if is_public_mode() else load_custom_datasets()
    use_internal_templates = False

    # The approved row; *Built-in demos* is offered only where the demo files exist.
    data_source_choices = [
        DATA_SOURCE_SYNTHETIC,
        *([DATA_SOURCE_DEMOS] if available_demos else []),
        DATA_SOURCE_ZENODO,
        DATA_SOURCE_IMPORT,
    ]

    if DATA_SOURCE_KEY not in st.session_state:
        # Older workspaces only carry the section/method pair.
        st.session_state[DATA_SOURCE_KEY] = _legacy_data_source(
            st.session_state.get("data:select_data_section"),
            st.session_state.get("data:select_ingestion_method"),
            st.session_state.get("data:use_internal_templates"),
        )
    with st.container(key="data_source_bar"):
        # One approved row: title, sources and the manifest shortcut.
        bar_title, bar_sources, bar_action = st.columns([0.075, 0.775, 0.15], vertical_alignment="center")
        # Declared before the row's widget so the shortcut updates state first.
        open_manifest_clicked = False
        if not is_public_mode():
            with bar_action:
                open_manifest_clicked = st.button(
                    "Open manifest", key="data_existing_manifest_shortcut", type="tertiary", width="stretch",
                    help="Open an existing manifest.yaml under Import data.",
                )
        if open_manifest_clicked:
            st.session_state[DATA_SOURCE_KEY] = DATA_SOURCE_IMPORT
            if st.session_state.get("data:use_internal_templates"):
                st.session_state["data:use_internal_templates"] = False
            st.rerun()
        with bar_title:
            st.markdown("### Data")
        with bar_sources:
            data_source = st.radio(
                "Data source",
                data_source_choices,
                horizontal=True,
                label_visibility="collapsed",
                key=persistent_key(DATA_SOURCE_KEY, scope="data", options=data_source_choices),
            )

    # The local catalogue hint shares the draft caption's row, so the two columns start higher.
    catalogue_hint = (
        "Open an extracted ConnInfPy study bundle or one study folder, or choose a repository example manifest. "
        "All routes use the same manifest loader."
        if data_source == DATA_SOURCE_ZENODO and not is_public_mode()
        else None
    )
    caption_col, help_col = st.columns([0.865, 0.135], vertical_alignment="center")
    with caption_col:
        st.caption(
            "Draft settings describe the next dataset. Your active dataset and results stay unchanged "
            "while you edit; a successful load or generation replaces the active dataset and clears its analysis results."
        )
        if catalogue_hint:
            st.caption(catalogue_hint)
    with help_col:
        render_help("data_source")

    if data_source == DATA_SOURCE_ZENODO:
        section_mode = _SECTION_ZENODO
    elif data_source == DATA_SOURCE_IMPORT:
        section_mode = _SECTION_IMPORT
    else:
        section_mode = _SECTION_EXAMPLES
    ingest_mode = None
    if data_source == DATA_SOURCE_SYNTHETIC:
        ingest_mode = "Generate Synthetic Dataset"
        if not available_demos:
            st.caption(
                "Built-in demos ship with a repository checkout only (not in the wheel); "
                "the synthetic generator works everywhere."
            )
    elif data_source == DATA_SOURCE_DEMOS:
        ingest_mode = "Built-in data"
    elif data_source == DATA_SOURCE_ZENODO:
        if is_public_mode():
            st.info(
                "Downloaded ConnInfPy study catalogues use local files and are available only in the local app. "
                "Open the app on the machine where the bundle is extracted, then choose Conninfpy Zenodo example "
                "to use the shared local manifest workflow. Cloud built-ins remain limited to ABIDE-mini and OpenClose."
            )
        else:
            ingest_mode = "Dataset Manifest (data.yaml)"
    elif data_source == DATA_SOURCE_IMPORT and is_public_mode():
        ingest_mode = "Upload data"
        st.info("Manifest and server-path imports are disabled in public mode. Upload data files instead.")
    elif data_source == DATA_SOURCE_IMPORT:
        ingest_mode = "Dataset Manifest (data.yaml)"
        if custom_ds:
            with st.expander("Internal lab access (local only)", expanded=False):
                st.caption(
                    "These templates require CONNINFPY_ENABLE_LOCAL_TEMPLATES and are not public dataset choices."
                )
                use_internal_templates = st.checkbox(
                    "Use an internal lab template",
                    key=persistent_key("data:use_internal_templates", scope="data"),
                )
                if use_internal_templates:
                    ingest_mode = "Built-in data"

    if section_mode == _SECTION_IMPORT:
        _render_study_example_guidance()

    # Legacy mirrors of the selected source for workspace restoration.
    st.session_state["data:select_data_section"] = section_mode
    if section_mode == _SECTION_EXAMPLES:
        st.session_state["data:select_ingestion_method"] = ingest_mode
    else:
        st.session_state.pop("data:select_ingestion_method", None)

    loader_instance = None
    preview = None
    drop_missing_subjects = False
    # Action slots and catalogue state, filled while the view renders.
    load_block = None
    continue_slot = None
    catalog_path = ""
    catalog_variant = None
    catalog_preset = None
    manifest_parsed = False
    ts_preprocess_required = False
    corr_type = "Pearson correlation"
    apply_fisher = False
    cohort = None
    atlas_valid = True

    # ----------------- LAYOUT GENERATION -----------------
    if ingest_mode == "Generate Synthetic Dataset":
        base_atlas, atlas_choice, atlas_valid = render_atlas_controls(source_key="synthetic")
        with st.container(key="synthetic_workspace", border=True):
            col_left, col_right = st.columns([0.36, 0.64], gap="medium")
            
            with col_left:
                settings_head = st.columns([0.62, 0.38], vertical_alignment="center")
                with settings_head[0]:
                    st.markdown("##### Simulation settings")
                with settings_head[1]:
                    render_help("synthetic_dataset")
                sim_type = st.radio("Simulation Paradigm", ["Two-Group Contrast", "Two-Group Contrast with Confound", "Continuous Covariate GLM"], key=persistent_key('data:simulation_paradigm', scope='data'))
                
                scenarios = list_scenarios()
                selected_scenario = st.selectbox("Select Target Scenario", scenarios, format_func=lambda name: name.replace("_", " ").capitalize(), key=persistent_key('data:select_target_scenario', scope='data', options=scenarios))

                if base_atlas is None:
                    manual_n_nodes = st.number_input("Number of ROIs / Nodes", 10, 500, 100, 10, key=persistent_key('data:number_of_rois_nodes', scope='data'))
                    manual_n_modules = st.number_input("Synthetic modules", 1, 50, 7, 1, key=persistent_key('data:synthetic_modules', scope='data'))
                else:
                    manual_n_nodes = len(base_atlas)
                    manual_n_modules = len(set(base_atlas.networks)) if atlas_has_networks(base_atlas) else 1
                
                if sim_type in ("Two-Group Contrast", "Two-Group Contrast with Confound"):
                    group_size_1, group_size_2 = st.columns(2)
                    with group_size_1:
                        n_group1 = st.number_input("Group 0 size", 10, 200, 30, 5, key=persistent_key('data:subjects_group_1', scope='data'))
                    with group_size_2:
                        n_group2 = st.number_input("Group 1 size", 10, 200, 30, 5, key=persistent_key('data:subjects_group_2', scope='data'))
                    with st.expander("Group variability", expanded=False):
                        st.caption("Added variance as a percentage of the approximate original Fisher-z sampling variance. 0% adds no noise; 100% adds approximately the original variance again.")
                        variance_g1 = st.number_input("Group 0 added variance (%)", 0, 500, 0, 10, key=persistent_key('data:variance_percent_group_1', scope='data'))
                        variance_g2 = st.number_input("Group 1 added variance (%)", 0, 500, 0, 10, key=persistent_key('data:variance_percent_group_2', scope='data'))
                        st.caption("The reference is 1 / (T − 3), an approximation for Gaussian time series (T = 30), not the observed variance of each edge.")
                        st.caption("Edgewise noise can produce matrices that are not valid correlation matrices.")

                if sim_type == "Two-Group Contrast":
                    effect_sz = st.slider("Signal of Interest (0.0 = Null)", 0.0, 1.0, 0.25, 0.05, key=persistent_key('data:signal_of_interest_0_0_null', scope='data'))
                    st.caption("Signal is introduced in Group 1 relative to Group 0 on the selected connections. Observed differences may vary.")
                elif sim_type == "Two-Group Contrast with Confound":
                    effect_sz = st.slider("Signal of Interest (0.0 = Null)", 0.0, 1.0, 0.25, 0.05, key=persistent_key('data:signal_of_interest_0_0_null_2', scope='data'))
                    st.caption("Signal is introduced in Group 1 relative to Group 0 on the selected connections. The confound can also affect group differences.")
                    confound_effect_sz = st.slider("Confound Effect Size", 0.0, 1.0, 0.15, 0.05, key=persistent_key('data:confound_effect_size', scope='data'))
                    interest_confound_corr = st.slider("Correlation (Signal vs Confound)", -0.9, 0.9, 0.3, 0.1, key=persistent_key('data:correlation_signal_vs_confound', scope='data'))
                    confound_scenario = st.selectbox("Confound Topology Scenario", scenarios, index=scenarios.index("between_modules_dense") if "between_modules_dense" in scenarios else 0, key=persistent_key('data:confound_topology_scenario', scope='data', options=scenarios))
                else:
                    n_subjects = st.number_input("Total Subjects", 20, 400, 60, 10, key=persistent_key('data:total_subjects', scope='data'))
                    effect_sz = st.slider("Signal of Interest (0.0 = Null)", 0.0, 1.0, 0.20, 0.05, key=persistent_key('data:signal_of_interest_0_0_null_3', scope='data'))
                    confound_effect_sz = st.slider("Confound Effect Size", 0.0, 1.0, 0.15, 0.05, key=persistent_key('data:confound_effect_size_2', scope='data'))
                    interest_confound_corr = st.slider("Correlation (Signal vs Confound)", -0.9, 0.9, 0.3, 0.1, key=persistent_key('data:correlation_signal_vs_confound_2', scope='data'))
                    confound_scenario = st.selectbox("Confound Topology Scenario", scenarios, index=scenarios.index("between_modules_dense") if "between_modules_dense" in scenarios else 0, key=persistent_key('data:confound_topology_scenario_2', scope='data', options=scenarios))

                with st.container(key="synthetic_output_options"):
                    synthetic_fisher_col, synthetic_seed_col = st.columns([0.52, 0.48], vertical_alignment="bottom")
                    with synthetic_fisher_col:
                        synthetic_fisher = st.checkbox("Apply Fisher r-to-z transform", value=True, help="Output Fisher-z matrices when selected; otherwise output correlations (r).", key=persistent_key('data:synthetic_fisher', scope='data'))
                    with synthetic_seed_col:
                        synthetic_seed = st.number_input(
                            "Random seed", min_value=0, max_value=999999, value=42, step=1,
                            help="The same seed and settings reproduce the same dataset. A different seed changes the simulated data and may change the affected connections.",
                            key=persistent_key('data:synthetic_seed', scope='data'),
                        )

                synthetic_settings = [st.session_state.get("active_atlas_signature", atlas_choice), ingest_mode, sim_type, selected_scenario, manual_n_nodes, manual_n_modules]
                if sim_type != "Continuous Covariate GLM":
                    synthetic_settings.extend([n_group1, n_group2, variance_g1, variance_g2])
                else:
                    synthetic_settings.append(n_subjects)
                synthetic_settings.append(effect_sz)
                if sim_type != "Two-Group Contrast":
                    synthetic_settings.extend([confound_effect_sz, interest_confound_corr, confound_scenario])
                synthetic_settings.append(synthetic_fisher)
                # Default 42 preserves signatures for datasets created before this control existed.
                if synthetic_seed != 42:
                    synthetic_settings.append(f"seed={synthetic_seed}")
                draft_signature = "|".join(str(part) for part in [*synthetic_settings, corr_type, apply_fisher])
                loaded_synthetic = (
                    st.session_state.connectivity_data is not None
                    and (st.session_state.get("dataset_info") or {}).get("mode") == ingest_mode
                )
                if loaded_synthetic:
                    generate_label = "↻ Generate again" if st.session_state.get("loaded_settings_hash") == draft_signature else "↻ Generate with new settings"
                    if st.session_state.get("loaded_settings_hash") == draft_signature:
                        draft_note = "Draft matches the active dataset."
                    else:
                        draft_note = "Draft differs from the active dataset; generating replaces it and clears results."
                else:
                    generate_label = "Generate Synthetic Dataset"
                    draft_note = "Successful generation replaces any active dataset and clears results."
                # Keep the generation action below every setting in the left panel.
                with st.container(key="generate_action_row"):
                    st.caption(draft_note)
                    generate_clicked = st.button(generate_label, type="primary", width="stretch", disabled=not atlas_valid, key="generate_dataset_btn", help="Generate a dataset with the current settings. A successful generation replaces the active dataset and clears its analysis results.")
                if generate_clicked:
                    # Use atlas dimensions when metadata is active; otherwise use explicit synthetic controls.
                    n_nodes = int(manual_n_nodes)
                    n_modules = int(manual_n_modules)
                    
                    gen = TopologyDatasetGenerator(n_nodes=n_nodes, n_modules=max(1, n_modules), seed=synthetic_seed)
                    noise_rng_g1 = np.random.default_rng(synthetic_seed + 1)
                    noise_rng_g2 = np.random.default_rng(synthetic_seed + 2)
                    
                    with st.spinner(f"Generating {sim_type} dataset..."):
                        if sim_type == "Two-Group Contrast":
                            ds = gen.generate(
                                selected_scenario,
                                effect_size=effect_sz,
                                n_samples_g1=n_group1,
                                n_samples_g2=n_group2
                            )
                            g1_z, g2_z = ds.fisher_z()
                            g1_z = _add_group_variance(g1_z, variance_g1, noise_rng_g1)
                            g2_z = _add_group_variance(g2_z, variance_g2, noise_rng_g2)
                            Y_z = np.concatenate([g1_z, g2_z], axis=0)
                            n_total = len(Y_z)
                            pheno = pd.DataFrame({
                                "subject_id": [f"sub_{i:02d}" for i in range(n_total)],
                                "group": [0]*len(ds.group1) + [1]*len(ds.group2)
                            })
                            effect_mask = ds.effect_mask
                            
                            confound_weights_val = None
                            empirical_corr = None
                        elif sim_type == "Two-Group Contrast with Confound":
                            base_ds = gen.generate(
                                selected_scenario,
                                effect_size=0.0,
                                n_samples_g1=n_group1,
                                n_samples_g2=n_group2,
                                time_points=30
                            )
                            g1_z, g2_z = base_ds.fisher_z()
                            g1_z = _add_group_variance(g1_z, variance_g1, noise_rng_g1)
                            g2_z = _add_group_variance(g2_z, variance_g2, noise_rng_g2)
                            Y_z = np.concatenate([g1_z, g2_z], axis=0)
                            n_total = len(Y_z)
                            
                            group_interest = np.concatenate([np.zeros(n_group1), np.ones(n_group2)])
                            signal_weights = np.abs(base_ds.effect_mask)
                            
                            if confound_scenario == selected_scenario:
                                confound_weights = signal_weights.copy()
                            else:
                                confound_ds = gen.generate(
                                    confound_scenario,
                                    effect_size=0.0,
                                    n_samples=n_total,
                                    time_points=30
                                )
                                confound_weights = np.abs(confound_ds.effect_mask)
                                
                            rng = np.random.default_rng(synthetic_seed)
                            def _zscore(x):
                                """Population z-score with a tiny std floor to avoid division by zero."""
                                return (x - x.mean()) / max(x.std(ddof=0), 1e-12)
                            
                            z_group = _zscore(group_interest)
                            confound_noise = _zscore(rng.standard_normal(n_total))
                            rho = float(np.clip(interest_confound_corr, -0.99, 0.99))
                            confound = _zscore(rho * z_group + np.sqrt(1.0 - rho**2) * confound_noise)
                            
                            if effect_sz != 0.0:
                                Y_z += effect_sz * group_interest[:, None, None] * signal_weights[None, :, :]
                            if confound_effect_sz != 0.0:
                                Y_z += confound_effect_sz * confound[:, None, None] * confound_weights[None, :, :]
                                
                            diag = np.arange(n_nodes)
                            Y_z[:, diag, diag] = 0.0
                            
                            pheno = pd.DataFrame({
                                "subject_id": [f"sub_{i:02d}" for i in range(n_total)],
                                "group": group_interest.astype(int),
                                "confounds": confound
                            })
                            effect_mask = base_ds.effect_mask
                            
                            confound_weights_val = confound_weights
                            empirical_corr = np.corrcoef(group_interest, confound)[0, 1]
                        else:
                            # Continuous Covariate GLM (matches glm_validation.py logic)
                            base_ds = gen.generate(
                                selected_scenario,
                                effect_size=0.0,
                                n_samples=n_subjects,
                                time_points=30
                            )
                            Y_z, _ = base_ds.fisher_z()
                            signal_weights = np.abs(base_ds.effect_mask)
                            
                            if confound_scenario == selected_scenario:
                                confound_weights = signal_weights.copy()
                            else:
                                confound_ds = gen.generate(
                                    confound_scenario,
                                    effect_size=0.0,
                                    n_samples=n_subjects,
                                    time_points=30
                                )
                                confound_weights = np.abs(confound_ds.effect_mask)
                            
                            rng = np.random.default_rng(synthetic_seed)
                            
                            def _zscore(x):
                                """Population z-score with a tiny std floor to avoid division by zero."""
                                return (x - x.mean()) / max(x.std(ddof=0), 1e-12)
                                
                            interest = _zscore(rng.standard_normal(n_subjects))
                            confound_noise = _zscore(rng.standard_normal(n_subjects))
                            rho = float(np.clip(interest_confound_corr, -0.99, 0.99))
                            confound = _zscore(rho * interest + np.sqrt(1.0 - rho**2) * confound_noise)
                            
                            if effect_sz != 0.0:
                                Y_z += effect_sz * interest[:, None, None] * signal_weights[None, :, :]
                            if confound_effect_sz != 0.0:
                                Y_z += confound_effect_sz * confound[:, None, None] * confound_weights[None, :, :]
                                
                            diag = np.arange(n_nodes)
                            Y_z[:, diag, diag] = 0.0
                            
                            n_total = n_subjects
                            pheno = pd.DataFrame({
                                "subject_id": [f"sub_{i:02d}" for i in range(n_total)],
                                "interest": interest,
                                "confounds": confound
                            })
                            effect_mask = base_ds.effect_mask
                            
                            confound_weights_val = confound_weights
                            empirical_corr = np.corrcoef(interest, confound)[0, 1]
                        
                        clear_downstream_results()
                        st.session_state.connectivity_data = Y_z if synthetic_fisher else np.tanh(Y_z)
                        st.session_state.connectivity_data_kind = "fisher_z" if synthetic_fisher else "correlation"
                        st.session_state["connectivity_estimator"] = None
                        st.session_state.pheno_df = pheno
                        # Synthetic ground truth: no real preprocessing facts exist.
                        st.session_state["dataset_preprocessing"] = None
                        st.session_state["last_fisher_clip_note"] = None
                        st.session_state["dataset_fisher_history"] = []
                        st.session_state["loaded_settings_hash"] = st.session_state.get("current_settings_hash")
                        st.session_state["_just_loaded_data"] = True
                        st.session_state.dataset_atlas = None
                        st.session_state.sub_atlas = None
                        st.session_state["_synthetic_effect_mask"] = effect_mask
                        st.session_state["_synthetic_scenario_name"] = selected_scenario
                        st.session_state["_synthetic_confound_name"] = confound_scenario if sim_type in ("Continuous Covariate GLM", "Two-Group Contrast with Confound") else None
                        st.session_state["_synthetic_confound_mask"] = confound_weights_val
                        st.session_state["_empirical_corr"] = empirical_corr
                        st.session_state["dataset_load_notes"] = []
                        st.session_state["dataset_preflight_before_cleanup"] = None
                        st.session_state.loaded_reference_atlas = base_atlas
                        st.session_state.loaded_atlas_signature = st.session_state.active_atlas_signature
                        remember_dataset(
                            name=selected_scenario.replace("_", " ").capitalize(),
                            source="Synthetic simulation", atlas=atlas_choice, mode=ingest_mode,
                            scenario=selected_scenario, fisher_z=synthetic_fisher, seed=synthetic_seed,
                            group_added_variance_percent=(variance_g1, variance_g2) if sim_type != "Continuous Covariate GLM" else None,
                            generation_parameters={
                                "simulation_paradigm": sim_type,
                                "scenario": selected_scenario,
                                "n_rois": int(n_nodes),
                                "n_modules": int(n_modules),
                                "n_subjects": int(n_total),
                                "subjects_group1": int(n_group1) if sim_type != "Continuous Covariate GLM" else None,
                                "subjects_group2": int(n_group2) if sim_type != "Continuous Covariate GLM" else None,
                                "signal_effect_size": float(effect_sz),
                                "confound_effect_size": float(confound_effect_sz) if sim_type != "Two-Group Contrast" else None,
                                "signal_confound_correlation": float(interest_confound_corr) if sim_type != "Two-Group Contrast" else None,
                                "confound_scenario": confound_scenario if sim_type != "Two-Group Contrast" else None,
                                "output_scale": "fisher_z" if synthetic_fisher else "correlation",
                                "atlas_signature": st.session_state.get("active_atlas_signature"),
                                "generator_seed": int(synthetic_seed),
                                "note": "generator inputs captured at generation time; the inference RNG seed is separate",
                            },
                        )
                        reset_widget_scopes("design", "results", "annotation")
                        
                    st.success(f"Synthetic dataset generated successfully with {selected_scenario} topology.")
                    st.rerun()

            with col_right:
                if st.session_state.connectivity_data is not None:
                    # Active dataset in session state (e.g. synthetic)
                    n_obs = st.session_state.connectivity_data.shape[0]
                    n_rois = st.session_state.connectivity_data.shape[1]
                    
                    render_dataset_card(include_details=False)
                    
                    with st.container(key="active_dataset_preview"):
                        pheno_df = st.session_state.pheno_df
                        if pheno_df is not None and "group" in pheno_df.columns:
                            group_fig, group_meta = synthetic_group_mean_figure(
                                st.session_state.connectivity_data, pheno_df,
                                st.session_state.get("connectivity_data_kind"),
                            )
                        else:
                            group_fig, group_meta = None, None
                        if group_fig is not None:
                            st.markdown(f"**Mean connectivity ({group_meta['unit']})**")
                            st.pyplot(group_fig, width="stretch")
                            plt.close(group_fig)
                            # Confound scatter plot for Two-Group Contrast with Confound
                            if st.session_state.get("_synthetic_confound_mask") is not None and "confounds" in pheno_df.columns:
                                c_mask = st.session_state["_synthetic_confound_mask"] > 0
                                c_mask_triu = np.triu(c_mask, 1)
                                if np.any(c_mask_triu):
                                    with st.expander("Confound relationship", expanded=False):
                                        sub_means_c = np.mean(st.session_state.connectivity_data[:, c_mask_triu], axis=1)
                                        fig2, ax_c = plt.subplots(figsize=(4, 3.5))
                                        ax_c.scatter(pheno_df["confounds"], sub_means_c, alpha=0.7, c='darkorange', edgecolors='none')
                                        ax_c.set_xlabel("Confound (x)")
                                        ax_c.set_ylabel("Mean Connectivity (Confound Mask)")
                                        ax_c.set_title("Confound vs. Brain Connectivity")
                                        z_c = np.polyfit(pheno_df["confounds"], sub_means_c, 1)
                                        p_c = np.poly1d(z_c)
                                        x_c_sort = np.sort(pheno_df["confounds"])
                                        ax_c.plot(x_c_sort, p_c(x_c_sort), "r--", alpha=0.8)
                                        ax_c.grid(True, alpha=0.3)
                                        plt.tight_layout()
                                        st.pyplot(fig2)
                                        plt.close(fig2)
                        elif pheno_df is not None and "interest" in pheno_df.columns:
                            st.markdown("**Covariate Relationships**")
                            # Plot Covariate Scatter Plots
                            if st.session_state.get("_synthetic_effect_mask") is not None:
                                mask = st.session_state["_synthetic_effect_mask"] > 0
                                mask_triu = np.triu(mask, 1)
                                
                                if np.any(mask_triu):
                                    # Mean connectivity in signal mask per subject
                                    sub_means_sig = np.mean(st.session_state.connectivity_data[:, mask_triu], axis=1)
                                    
                                    c_mask_triu = None
                                    if st.session_state.get("_synthetic_confound_mask") is not None:
                                        c_mask = st.session_state["_synthetic_confound_mask"] > 0
                                        c_mask_triu = np.triu(c_mask, 1)
                                    
                                    has_confound = c_mask_triu is not None and np.any(c_mask_triu)
                                    n_cols = 2 if has_confound else 1
                                    fig2, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 3.5), sharey=True, sharex=True)
                                    if n_cols == 1:
                                        axes = [axes]
                                        
                                    ax_s = axes[0]
                                    ax_s.scatter(pheno_df["interest"], sub_means_sig, alpha=0.7, c='royalblue', edgecolors='none')
                                    ax_s.set_xlabel("Signal of Interest (x)")
                                    ax_s.set_ylabel("Mean Connectivity (Signal Mask)")
                                    ax_s.set_title("Behavioral Covariate vs. Brain Connectivity")
                                    z_s = np.polyfit(pheno_df["interest"], sub_means_sig, 1)
                                    p_s = np.poly1d(z_s)
                                    x_sort = np.sort(pheno_df["interest"])
                                    ax_s.plot(x_sort, p_s(x_sort), "r--", alpha=0.8)
                                    ax_s.grid(True, alpha=0.3)
                                    
                                    if has_confound:
                                        sub_means_c = np.mean(st.session_state.connectivity_data[:, c_mask_triu], axis=1)
                                        ax_c = axes[1]
                                        ax_c.scatter(pheno_df["confounds"], sub_means_c, alpha=0.7, c='darkorange', edgecolors='none')
                                        ax_c.set_xlabel("Confound (x)")
                                        ax_c.set_title("Confound vs. Brain Connectivity")
                                        z_c = np.polyfit(pheno_df["confounds"], sub_means_c, 1)
                                        p_c = np.poly1d(z_c)
                                        x_c_sort = np.sort(pheno_df["confounds"])
                                        ax_c.plot(x_c_sort, p_c(x_c_sort), "r--", alpha=0.8)
                                        ax_c.grid(True, alpha=0.3)
                                            
                                    plt.tight_layout()
                                    st.pyplot(fig2)
                                    plt.close(fig2)
                        else:
                            st.markdown("**Example Correlation Matrix (Subject 0)**")
                            fig, ax = plt.subplots(figsize=(4, 4))
                            v_max = np.max(np.abs(st.session_state.connectivity_data[0]))
                            v_max = max(0.5, min(v_max, 2.0))
                            im = ax.imshow(st.session_state.connectivity_data[0], cmap="RdBu_r", vmin=-v_max, vmax=v_max)
                            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                            ax.set_title(f"Subject 0 ({'Fisher-z' if st.session_state.get('connectivity_data_kind') == 'fisher_z' else 'correlation r'})")
                            st.pyplot(fig)
                            plt.close(fig)
                    render_dataset_preprocessing_details()
                    if st.session_state.pheno_df is not None:
                        with st.expander("Phenotypic data", expanded=False):
                            st.dataframe(st.session_state.pheno_df.head(), width="stretch")
                    with st.expander("Synthetic ground truth summary", expanded=False):
                        if st.session_state.get("_synthetic_effect_mask") is not None:
                            overall_mean = np.mean(st.session_state.connectivity_data, axis=0)
                            mask = st.session_state["_synthetic_effect_mask"] > 0
                            mask_triu = np.triu(mask, 1)
                            non_mask_triu = np.triu(~mask, 1)
                            if np.any(mask_triu):
                                mean_in_sig = np.mean(overall_mean[mask_triu])
                                mean_out_sig = np.mean(overall_mean[non_mask_triu])
                                st.write(f"- **Mean Conn (Signal Edges):** `{mean_in_sig:.4f}`")
                                st.write(f"- **Mean Conn (Other Edges):** `{mean_out_sig:.4f}`")
                            if st.session_state.get("_synthetic_confound_mask") is not None:
                                c_mask = st.session_state["_synthetic_confound_mask"] > 0
                                c_mask_triu = np.triu(c_mask, 1)
                                if np.any(c_mask_triu):
                                    mean_in_c = np.mean(overall_mean[c_mask_triu])
                                    st.write(f"- **Mean Conn (Confound Edges):** `{mean_in_c:.4f}`")
                    if st.session_state.get("loaded_settings_hash") == draft_signature:
                        _lead, _continue = st.columns([0.58, 0.42], vertical_alignment="bottom")
                        with _continue:
                            if st.button("Continue to Design →", key="btn_continue_to_design", width="stretch"):
                                st.session_state.next_tab = tabs_list[1]
                                st.rerun()
                else:
                    st.info("**Active dataset** — No synthetic dataset generated yet. Configure draft settings on the left and click Generate Synthetic Dataset.")

    elif ingest_mode is not None:
        # Standard File/Directory Import or Built-in Templates
        col_left, col_right = st.columns([0.45, 0.55])
        
        with col_left:
            # ----------------- INGESTION MODE: BUILT-IN STRUCTURES -----------------
            if ingest_mode == "Built-in data":
                col_st, col_sh = st.columns([0.7, 0.3])
                with col_st:
                    st.markdown("##### Internal Lab Templates" if use_internal_templates else "##### Built-in demos")
                with col_sh:
                    render_help("built_in_demo")
                
                template_options = list(custom_ds) if use_internal_templates else (available_demos or ["ABIDE-mini", "OpenClose"])
                
                dataset_choice = st.selectbox(
                    "Select Template Structure",
                    template_options,
                    key=persistent_key('data:select_template_structure', scope='data', options=template_options),
                )
                
                if dataset_choice == "ABIDE-mini":
                    data_path = _demo_path(
                        "ABIDE-mini Archive Path (.npz or .npy)",
                        value="datasets/demo/ABIDE_mini/abide_mini.npz",
                        key=persistent_key('data:pickled_dict_path_npy', scope='data'),
                    )
                    pheno_path = _demo_path(
                        "Optional Phenotypic CSV Path (optional)",
                        value="datasets/demo/ABIDE_mini/ABIDE1_Phenotypic_mini.csv",
                        key=persistent_key('data:optional_phenotypic_csv_path_optional', scope='data'),
                    )
                    if data_path:
                        loader_instance = AbideSchaeferLoader(data_path, pheno_csv_path=pheno_path if pheno_path else None)
                        # Same policy as datasets/abide_mini.yaml (params.missing: drop_subjects):
                        # a subject with a region without signal has undefined correlations.
                        drop_missing_subjects = True
                        st.caption("Subjects with missing connectivity (a region without signal) are "
                                   "removed on loading and listed, as in `datasets/abide_mini.yaml`.")

                elif dataset_choice == "OpenClose":
                    cohort_col, cohort_help_col = st.columns([0.7, 0.3])
                    with cohort_col:
                        cohort = st.selectbox(
                            "Cohort",
                            (["IHB"] if is_public_mode() else ["IHB", "Both sites (IHB + China)", "China"]),
                            key=persistent_key('data:cohort', scope='data'),
                        )
                    with cohort_help_col:
                        render_help("openclose_multisite")
                    
                    if cohort == "Both sites (IHB + China)":
                        st.caption(
                            "Paired Open-Close observations are retained within each site; "
                            "the loaded phenotype table includes `site` for IHB and China."
                        )
                        ihb_open_path = _demo_path(
                            "IHB Open Condition Path (.npy)",
                            value="datasets/demo/open_close/ihb_open_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:ihb_open_condition_path_npy', scope='data'),
                        )
                        ihb_close_path = _demo_path(
                            "IHB Close Condition Path (.npy)",
                            value="datasets/demo/open_close/ihb_close_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:ihb_close_condition_path_npy', scope='data'),
                        )
                        ihb_sub_list = _demo_path(
                            "IHB Subject Order file (.txt)",
                            value="datasets/demo/open_close/subject_order_ihb.txt",
                            key=persistent_key('data:ihb_subject_order_file_txt', scope='data'),
                        )
                        china_open_path = _demo_path(
                            "China Open Condition Path (.npy)",
                            value="datasets/demo/open_close/china_open_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:china_open_condition_path_npy', scope='data'),
                        )
                        china_close_path = _demo_path(
                            "China Close Condition Path (.npy)",
                            value="datasets/demo/open_close/china_close_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:china_close_condition_path_npy', scope='data'),
                        )
                        china_sub_list = _demo_path(
                            "China Subject Order file (.txt)",
                            value="datasets/demo/open_close/subject_order_china.txt",
                            key=persistent_key('data:china_subject_order_file_txt', scope='data'),
                        )
                        if not (os.path.exists(china_open_path) and os.path.exists(china_close_path)):
                            st.info(
                                "Beijing EOEC (China) files are not bundled in the repository (CC BY-NC). "
                                "Download them via `datasets/demo/open_close/NOTICE_BEIJING_EOEC.txt` and "
                                "run `python scripts/prepare_china_open_close.py --source-dir <dir>`, or select `IHB`."
                            )
                        atlas = "datasets/demo/open_close/schaefer_labels.csv"
                        loader_instance = MultiSiteOpenCloseLoader(
                            {
                                "IHB": {
                                    "open_path": ihb_open_path,
                                    "close_path": ihb_close_path,
                                    "subject_list_path": ihb_sub_list,
                                },
                                "China": {
                                    "open_path": china_open_path,
                                    "close_path": china_close_path,
                                    "subject_list_path": china_sub_list,
                                },
                            },
                            atlas=atlas,
                            drop_missing_rois=True,
                        )
                    elif cohort == "IHB":
                        open_path = _demo_path(
                            "Open Condition Path (.npy)",
                            value="datasets/demo/open_close/ihb_open_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:open_condition_path_npy', scope='data'),
                        )
                        close_path = _demo_path(
                            "Close Condition Path (.npy)",
                            value="datasets/demo/open_close/ihb_close_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:close_condition_path_npy_2', scope='data'),
                        )
                        sub_list = _demo_path(
                            "Subject Order file (.txt)",
                            value="datasets/demo/open_close/subject_order_ihb.txt",
                            key=persistent_key('data:subject_order_file_txt_2', scope='data'),
                        )
                    else:
                        open_path = _demo_path(
                            "Open Condition Path (.npy)",
                            value="datasets/demo/open_close/china_open_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:open_condition_path_npy_2', scope='data'),
                        )
                        close_path = _demo_path(
                            "Close Condition Path (.npy)",
                            value="datasets/demo/open_close/china_close_Schaefer200_strategy-4_GSR.npy",
                            key=persistent_key('data:close_condition_path_npy_3', scope='data'),
                        )
                        sub_list = _demo_path(
                            "Subject Order file (.txt)",
                            value="datasets/demo/open_close/subject_order_china.txt",
                            key=persistent_key('data:subject_order_file_txt_3', scope='data'),
                        )
                        if not (os.path.exists(open_path) and os.path.exists(close_path)):
                            st.info(
                                "Beijing EOEC (China) files are not bundled in the repository (CC BY-NC). "
                                "Download them via `datasets/demo/open_close/NOTICE_BEIJING_EOEC.txt` and "
                                "run `python scripts/prepare_china_open_close.py --source-dir <dir>`, or select `IHB`."
                            )
                        
                    if cohort != "Both sites (IHB + China)":
                        atlas = str(PROJECT_ROOT / "datasets/demo/open_close/schaefer_labels.csv") if is_public_mode() else "datasets/demo/open_close/schaefer_labels.csv"
                    if cohort != "Both sites (IHB + China)" and open_path and close_path:
                        loader_instance = OpenCloseLoader(
                            open_path,
                            close_path,
                            subject_list_path=sub_list if sub_list else None,
                            atlas=atlas,
                            drop_missing_rois=True
                        )
                        
                elif dataset_choice == "China-CloseClose":
                    close_close_col, close_close_help_col = st.columns([0.7, 0.3])
                    with close_close_col:
                        st.caption("China test-retest null example")
                    with close_close_help_col:
                        render_help("china_close_close")
                    close_path = _demo_path(
                        "Close Condition Path (.npy)",
                        value="datasets/demo/open_close/china_close_Schaefer200_strategy-4_GSR.npy",
                        key=persistent_key('data:close_condition_path_npy', scope='data'),
                    )
                    sub_list = _demo_path(
                        "Subject Order file (.txt)",
                        value="datasets/demo/open_close/subject_order_china.txt",
                        key=persistent_key('data:subject_order_file_txt', scope='data'),
                    )
                    atlas = "datasets/demo/open_close/schaefer_labels.csv"
                    
                    if close_path:
                        loader_instance = ChinaCloseCloseLoader(
                            close_path,
                            subject_list_path=sub_list if sub_list else None,
                            atlas=atlas,
                            drop_missing_rois=True
                        )

                elif dataset_choice == "NBS-Schizophrenia":
                    nbs_col, nbs_help_col = st.columns([0.7, 0.3])
                    with nbs_col:
                        st.caption("MATLAB NBS example (Zalesky et al., 2010): 12 SZ vs 15 HC, AAL-74")
                    with nbs_help_col:
                        render_help("nbs_schizophrenia")
                    data_path = _demo_path(
                        "Connectivity matrices (.npy)",
                        value="datasets/demo/NBS_schizophrenia/nbs_schizophrenia.npy",
                        key=persistent_key('data:connectivity_matrices_npy', scope='data'),
                    )
                    pheno_path = _demo_path(
                        "Phenotype CSV",
                        value="datasets/demo/NBS_schizophrenia/pheno.csv",
                        key=persistent_key('data:phenotype_csv', scope='data'),
                    )
                    atlas = _demo_path(
                        "Atlas CSV",
                        value="datasets/demo/NBS_schizophrenia/aal74_atlas.csv",
                        key=persistent_key('data:atlas_csv', scope='data'),
                    )
                    if data_path:
                        # Raw wavelet correlations, analysed as loaded unless Fisher z is applied explicitly.
                        loader_instance = NumpyLoader(
                            data_path,
                            pheno_path=pheno_path or None,
                            data_kind="correlation",
                            atlas_metadata=atlas or None,
                        )

                elif dataset_choice in custom_ds:
                    cfg = custom_ds[dataset_choice]
                    loader_name = cfg.get("loader")
                    params = cfg.get("params", {})
                    
                    st.info(f"Custom registered template using `{loader_name}`")
                    
                    edited_params = {}
                    for key, val in params.items():
                        edited_params[key] = _demo_path(f"{key}", value=str(val), key=persistent_key(f'data:custom:{dataset_choice}:{key}', scope='data'))
                    
                    # Convert parameter values to python types (int, bool, None, str)
                    final_params = {}
                    for k, v in edited_params.items():
                        if v.lower() == "none":
                            final_params[k] = None
                        elif v.lower() == "true":
                            final_params[k] = True
                        elif v.lower() == "false":
                            final_params[k] = False
                        else:
                            try:
                                final_params[k] = int(v)
                            except ValueError:
                                final_params[k] = v
                    
                    if loader_name in LOADER_CLASSES:
                        try:
                            loader_instance = LOADER_CLASSES[loader_name](**final_params)
                            if loader_name in {"StressTimeseriesLoader", "ZerssenNiftiLoader", "CSVDirectoryLoader", "NiftiDirectoryLoader"} or (loader_name == "NumpyLoader" and final_params.get("data_kind") == "timeseries"):
                                ts_preprocess_required = True
                        except Exception as e:
                            st.error(f"Error instantiating custom loader: {e}")
                    else:
                        st.error(f"Loader class `{loader_name}` is not recognized.")

            elif ingest_mode == "Upload data" and is_public_mode():
                st.markdown("##### Upload data")
                uploaded_data = persistent_file_uploader("Upload 3D NumPy data (.npy)", type=["npy"], key="data:upload_numpy")
                uploaded_pheno = persistent_file_uploader("Upload phenotype table (.csv, optional)", type=["csv"], key="data:upload_pheno")
                upload_kind = st.selectbox("Uploaded data type", ["correlation", "fisher_z", "timeseries"], key="data:upload_kind")
                if uploaded_data is not None:
                    upload_bytes = uploaded_data.getvalue()
                    manifest_file = Path(uploaded_data.name).name
                    try:
                        loader_instance = _UploadedNumpyLoader(upload_bytes, manifest_file, upload_kind,
                            uploaded_pheno.getvalue() if uploaded_pheno is not None else None)
                        loader_instance.preview()
                    except (ValueError, TypeError, OSError) as exc:
                        loader_instance = None
                        st.error(f"Could not read uploaded data: {exc}")

            # ----------------- INGESTION MODE: DATASET MANIFEST -----------------
            elif ingest_mode == "Dataset Manifest (data.yaml)":
                col_mt, col_mh = st.columns([0.7, 0.3])
                with col_mt:
                    st.markdown("##### Study selection" if section_mode != "Your data" else "##### Import from manifest")
                with col_mh:
                    render_help("manifest_import")
                catalog_selection_key = None
                catalog_analysis_file = None
                if section_mode == "Your data":
                    manifest_file = st.text_input(
                        "Path to your manifest.yaml",
                        value="",
                        placeholder="C:/data/study/manifest.yaml",
                        key=persistent_key('data:own_manifest_path', scope='data'),
                    )
                    if manifest_file:
                        manifest_file = _resolve_manifest_input(manifest_file)
                    st.caption(
                        "Relative paths resolve from the working directory or the repository root; "
                        "paths inside the manifest resolve from the manifest's own folder."
                    )
                else:
                    catalog_path = st.text_input(
                        "Extracted ConnInfPy bundle root or study folder",
                        value="",
                        placeholder="/path/to/conninfpy-demo-v3 or /path/to/ihb_open_close",
                        key=persistent_key("data:study_catalog_path", scope="data"),
                    )
                    repository_manifest = None
                    if not catalog_path and example_manifests:
                        # With a folder set, the picker waits collapsed below the Load slot.
                        repository_manifest = _repository_example_picker(example_manifests, expanded=True)
                    manifest_file = repository_manifest or ""
                    if catalog_path:
                        manifest_file = ""
                        try:
                            catalog = discover_study_catalog(catalog_path)
                        except (OSError, ValueError) as exc:
                            st.error(str(exc))
                        else:
                            studies: dict[str, list] = {}
                            for variant in catalog.variants:
                                studies.setdefault(variant.study, []).append(variant)
                            catalog_variants = {variant.key: variant for variant in catalog.variants}
                            stored_variant = st.session_state.get("data:study_catalog_variant")
                            if st.session_state.get("data:study_catalog_study") not in studies and stored_variant in catalog_variants:
                                # Only the variant was stored before the Study control existed: a valid
                                # restored variant keeps its study instead of defaulting to the first one.
                                st.session_state["data:study_catalog_study"] = catalog_variants[stored_variant].study
                            study_key = st.selectbox(
                                "Study",
                                list(studies),
                                format_func=lambda key: studies[key][0].title,
                                key=persistent_key("data:study_catalog_study", scope="data", options=list(studies)),
                            )
                            variant_by_key = {variant.key: variant for variant in studies[study_key]}
                            if st.session_state.get("data:study_catalog_variant") not in variant_by_key:
                                # Another study or folder was chosen: return to the atlas last used in it,
                                # else its first atlas, before the Atlas widget exists.
                                last_variant = st.session_state.get(f"data:study_catalog_last:{study_key}")
                                st.session_state["data:study_catalog_variant"] = (
                                    last_variant if last_variant in variant_by_key else next(iter(variant_by_key))
                                )
                            variant_key = st.selectbox(
                                "Atlas",
                                list(variant_by_key),
                                format_func=lambda key: variant_by_key[key].atlas,
                                key=persistent_key("data:study_catalog_variant", scope="data", options=list(variant_by_key)),
                            )
                            st.session_state[f"data:study_catalog_last:{study_key}"] = variant_key
                            catalog_variant = variant_by_key[variant_key]
                            preset_by_key = {f"preset:{preset.key}": preset for preset in catalog_variant.presets}
                            analysis_options = [*preset_by_key, "custom"]
                            analysis_key = st.selectbox(
                                "Analysis",
                                analysis_options,
                                format_func=lambda key: preset_by_key[key].label if key in preset_by_key else "Custom design (clean editable draft)",
                                key=persistent_key(
                                    f"data:study_catalog_analysis:{variant_key}",
                                    scope="data",
                                    options=analysis_options,
                                ),
                            )
                            catalog_preset = preset_by_key.get(analysis_key)
                            catalog_selection_key = f"{variant_key}:{analysis_key}"
                            catalog_analysis_file = str(catalog_preset.path) if catalog_preset else None
                            manifest_file = str(catalog_variant.manifest_path)
                            st.caption(_catalog_summary_caption(catalog_variant))
                            for issue in catalog_variant.issues:
                                st.error(issue)
                            if catalog_variant.preparation_required:
                                st.warning(
                                    "ABIDE connectivity_z.npy is not included in the bundle. Prepare it once from the shipped time series. "
                                    "This uses ConnInfPy connectivity code, never the bundled Python script, and writes only after every subject succeeds."
                                )
                                if st.button("Prepare ABIDE connectivity", key=f"prepare_abide:{variant_key}", type="primary"):
                                    progress_bar = st.progress(0.0, text="Preparing ABIDE connectivity…")

                                    def _update_preparation(done, total):
                                        progress_bar.progress(done / total, text=f"Preparing ABIDE connectivity: {done}/{total} subjects")

                                    try:
                                        prepared = prepare_abide_connectivity(catalog_variant, progress=_update_preparation)
                                    except Exception as exc:
                                        progress_bar.empty()
                                        st.error(
                                            f"ABIDE preparation failed without publishing a partial matrix file: {exc}. "
                                            "Resolve the named input problem and retry; existing connectivity is never overwritten."
                                        )
                                    else:
                                        st.session_state["catalog_preparation_messages"] = prepared.warnings
                                        st.success(f"Prepared {prepared.n_subjects} ABIDE matrices in phenotype row order.")
                                        st.rerun()
                if manifest_file and (catalog_variant is None or catalog_variant.loadable):
                    try:
                        loader_instance = _open_manifest(
                            manifest_file,
                            catalog_variant.manifest if catalog_variant is not None else None,
                        )
                        
                        # Pre-populate preprocessing checkboxes from manifest
                        manifest = loader_instance.manifest
                        requested = manifest.preprocessing.get("requested", {})
                        if manifest.params.get("connectivity_kind") == "partial_correlation":
                            st.session_state["corr_type_pre"] = "Partial correlation"
                        elif manifest.params.get("connectivity_kind") == "correlation":
                            st.session_state["corr_type_pre"] = "Pearson correlation"

                        if "correlation" in requested:
                            val = requested["correlation"]
                            if val == "pearson":
                                st.session_state["corr_type_pre"] = "Pearson correlation"
                            elif val == "spearman":
                                st.session_state["corr_type_pre"] = "Spearman correlation"
                                
                        if "fisher_z" in requested:
                            st.session_state["apply_fisher_pre"] = requested["fisher_z"]
                            
                        if requested.get("extract_timeseries", False) or requested.get("correlation", None) is not None:
                            ts_preprocess_required = True
                        if manifest.loader in {"NiftiDirectoryLoader", "CSVDirectoryLoader", "FmriprepDerivativesLoader", "TimeseriesDirectoryLoader", "StressTimeseriesLoader", "ZerssenNiftiLoader"}:
                            ts_preprocess_required = True

                        delegated_loader = loader_instance.target_loader
                        matrix_options = getattr(delegated_loader, "matrix_options", lambda: [])()
                        if matrix_options:
                            option_by_key = {option["key"]: option for option in matrix_options}
                            default_key = delegated_loader.matrix_key
                            if default_key not in option_by_key:
                                default_key = next(iter(option_by_key))
                            selected_key = st.selectbox(
                                "Connectivity matrix",
                                list(option_by_key),
                                index=list(option_by_key).index(default_key),
                                format_func=lambda key: str(option_by_key[key]["label"]),
                                key=persistent_key(f"manifest_matrix_{manifest_file}", scope='data', options=list(option_by_key)),
                            )
                            selected = loader_instance.set_runtime_matrix_key(selected_key)
                            st.caption(
                                "Session override: "
                                f"`{selected['data_kind']}` input; validation expects "
                                f"{selected['n_rois']} ROIs. The YAML file is unchanged."
                            )
                            
                        manifest_parsed = True
                    except Exception as e:
                        st.error(f"Error parsing manifest: {e}")

                if section_mode == "Your data":
                    wizard_loader, wizard_ts = _render_manifest_wizard()
                    if wizard_loader is not None:
                        loader_instance = wizard_loader
                        manifest_file = f"in-memory:{st.session_state.get('wizard_draft_validated_signature')}"
                        if wizard_ts:
                            ts_preprocess_required = True
            if ingest_mode != "Generate Synthetic Dataset":
                source_detail = locals().get("catalog_selection_key") or locals().get("manifest_file")
                if ingest_mode == "Built-in data":
                    source_detail = f"{locals().get('dataset_choice')}:{locals().get('cohort')}"
                base_atlas, atlas_choice, atlas_valid = render_atlas_controls(
                    loader_instance,
                    source_key=f"{ingest_mode}:{source_detail or 'unselected'}",
                )

        # Right column: active dataset above its action slot, then the next-load preview
        with col_right:
            with st.container(border=True):
                if loader_instance is not None:
                    is_active_loaded_dataset = st.session_state.connectivity_data is not None
                    if is_active_loaded_dataset:
                        continue_slot = _render_active_dataset_actions()

                    with st.expander("Preview of the next load", expanded=not is_active_loaded_dataset):
                        preview = loader_instance.preview()
                    
                        delegated_loader = getattr(loader_instance, "target_loader", None)
                        if delegated_loader is not None:
                            st.markdown(
                                f"**Loader:** `{loader_instance.name}` "
                                f"-> `{delegated_loader.name}`"
                            )
                        else:
                            st.markdown(f"**Loader:** `{loader_instance.name}`")
                        st.write(f"- **Observations:** {preview.n_observations if preview.n_observations else 'Unknown'}")
                        st.write(f"- **Subjects:** {preview.n_subjects if preview.n_subjects else 'Unknown'}")
                        st.write(f"- **ROIs:** {preview.n_rois if preview.n_rois else 'Unknown'}")
                        st.write(f"- **Data Type:** `{preview.data_kind_guess}`")
                        if preview.atlas_guess:
                            st.write(f"- **Assumed Atlas:** `{preview.atlas_guess}`")
                        if preview.conditions:
                            st.write(f"- **Conditions/Groups:** `{preview.conditions}`")

                        st.write(f"- **Sample Subject IDs:** `{preview.subject_ids_sample}`")
                        st.write(f"- **File Count:** {preview.file_count if preview.file_count else 1}")
                        if preview.file_sizes_mb:
                            st.write(f"- **Total Size:** {preview.file_sizes_mb:.2f} MB")
                        manifest_atlas_path = getattr(loader_instance, "resolved_paths", {}).get("atlas_metadata")
                        loader_atlas_path = getattr(getattr(loader_instance, "target_loader", None), "atlas_metadata", None)
                        dataset_owns_atlas = bool(manifest_atlas_path or loader_atlas_path)
                        if dataset_owns_atlas and preview.n_rois and st.session_state.get("atlas_mode") == "Dataset metadata":
                            atlas_detail = ""
                            if getattr(loader_instance, "manifest", None) is not None:
                                atlas_detail = loader_instance.manifest.metadata.get("atlas_description", "")
                            st.info(
                                f"This dataset supplies its own atlas metadata for {preview.n_rois} retained ROIs"
                                f" ({atlas_detail}). " if atlas_detail else
                                f"This dataset supplies its own atlas metadata for {preview.n_rois} retained ROIs. "
                            )
                            st.caption("The reviewed declaration and retained ROI order become active after loading.")
                        elif base_atlas is not None and preview.n_rois and preview.n_rois != len(base_atlas):
                            st.warning(
                                f"Selected dataset expects {preview.n_rois} ROIs, but the next-load atlas "
                                f"is {atlas_choice} ({len(base_atlas)} ROIs). Correct the selection or explicitly continue unlabeled."
                            )
                    
                        if preview.warnings:
                            for w in preview.warnings:
                                st.warning(_redact_demo_paths(w) if is_public_mode() else w)
                elif st.session_state.connectivity_data is not None:
                    # Active dataset without a draft source, e.g. the folder was cleared after a load.
                    pheno_df = st.session_state.pheno_df
                    group_col_name = next((c for c in ["group", "group_interest", "dx", "diagnosis"] if c in pheno_df.columns), None)
                    if group_col_name:
                        st.caption(f"Conditions/Groups: `{pheno_df[group_col_name].unique().tolist()}`")
                    continue_slot = _render_active_dataset_actions()
                else:
                    st.info("No data source loaded. Configure ingestion settings on the left to preview.")

                if st.session_state.pheno_df is not None:
                    st.markdown("**Phenotypic Variables (Active Dataset):**")
                    
                    # If current selections don't match loaded settings, alert the user
                    is_stale = st.session_state.get("loaded_settings_hash") != st.session_state.get("current_settings_hash")
                    if is_stale:
                        st.caption("*(Showing active loaded dataset characteristics. Ingest current settings to update)*")
                        
                    with st.expander("Phenotypic variable completeness"):
                        pheno_df = st.session_state.pheno_df
                        st.write(f"- **Total Variables:** {pheno_df.shape[1]}")
                        st.markdown("**Phenotypic Variables Summary:**")
                    
                        summary_lines = []
                        site_col_detected = next((c for c in ["site", "SITE_ID", "Site", "site_id"] if c in pheno_df.columns), None)
                    
                        for col in pheno_df.columns:
                            non_null = pheno_df[col].notna().sum()
                            pct = (non_null / len(pheno_df)) * 100
                        
                            line = f"- `{col}`: {non_null}/{len(pheno_df)} ({pct:.1f}%)"
                        
                            if site_col_detected and col not in (site_col_detected, "subject_id"):
                                n_sites = pheno_df[site_col_detected].nunique()
                                n_full_sites = 0
                                for site, grp in pheno_df.groupby(site_col_detected):
                                    if len(grp) > 0 and grp[col].notna().sum() == len(grp):
                                        n_full_sites += 1
                                line += f" | 100% complete in {n_full_sites}/{n_sites} sites"
                            
                            summary_lines.append(line)
                        st.markdown("\n".join(summary_lines))

    # Draft subnetwork: commit only after a successful explicit load.
    roi_idx = None
    roi_selection_valid = True
    if ingest_mode not in (None, "Generate Synthetic Dataset"):
        # Action slot right under the selection; the Load button is rendered into it further below.
        with col_left:
            load_block = st.container()
        if catalog_variant is not None:
            with col_left:
                _render_pairing_and_preset_details(catalog_variant, catalog_preset)
                if catalog_path and example_manifests:
                    _repository_example_picker(example_manifests, expanded=False)
        with col_left, st.expander("ROI selection", expanded=False):
            roi_input_method = st.radio(
                "ROI Selection Input Method",
                ["Whole Brain (Default)", "Manual List (Comma-separated)", "Upload ROI List File (.csv, .txt)"],
                horizontal=True,
                index=0,
                key=persistent_key('data:roi_selection_input_method', scope='data'),
            )

            roi_idx = None

            if roi_input_method == "Whole Brain (Default)":
                pass
            elif roi_input_method == "Manual List (Comma-separated)":
                roi_indices_input = st.text_input(
                    "ROI Indices (comma-separated, e.g. 0,1,2,10,11 to restrict analysis to a subset of nodes)",
                    value="",
                    key=persistent_key('data:roi_indices_comma_separated_e_g_0_1_2_10_11_to_restrict_analysis_to_a_', scope='data'),
                )
                if roi_indices_input:
                    try:
                        roi_idx = [int(x.strip()) for x in roi_indices_input.split(",") if x.strip()]
                    except ValueError:
                        st.error("Please enter valid comma-separated integers.")
                        roi_selection_valid = False
            else:
                roi_file = persistent_file_uploader("Upload ROI List File (.csv, .txt)", type=["csv", "txt"], key='data:upload_roi_list_file_csv_txt')
                if roi_file:
                    try:
                        roi_file.seek(0)
                        content = roi_file.read().decode('utf-8')
                        # Split by commas, newlines, semicolons, tabs
                        raw_items = [x.strip() for x in re.split(r'[,\n;\r\t]+', content) if x.strip()]

                        parsed_idx = []
                        missing_labels = []
                        for item in raw_items:
                            # Skip typical CSV headers if present
                            if item.lower() in {"roi", "rois", "roi_index", "roi_indices", "label", "labels", "roi_name", "roi_names"}:
                                continue
                            try:
                                parsed_idx.append(int(item))
                            except ValueError:
                                # Try matching with atlas labels when metadata exists
                                found = False
                                clean_item = item.replace('"', '').replace("'", "").strip().lower()
                                if base_atlas is not None:
                                    for idx_lbl, lbl in enumerate(base_atlas.labels):
                                        if lbl.lower().strip() == clean_item:
                                            parsed_idx.append(idx_lbl)
                                            found = True
                                            break
                                if not found:
                                    missing_labels.append(item)

                        if missing_labels:
                            st.warning(f"Could not find matching ROIs in the selected atlas for these entries: {missing_labels}")

                        if parsed_idx:
                            roi_idx = sorted(list(set(parsed_idx)))
                    except Exception as e:
                        st.error(f"Error parsing ROI file: {e}")
                        roi_selection_valid = False

            if roi_idx:
                n_available_rois = (
                    int(preview.n_rois) if preview is not None and preview.n_rois
                    else st.session_state.connectivity_data.shape[1] if st.session_state.connectivity_data is not None
                    else len(base_atlas) if base_atlas is not None else 0
                )
                invalid = [r for r in roi_idx if r < 0 or r >= n_available_rois]
                if invalid:
                    st.error(f"Indices {invalid} are out of range for the active data ({n_available_rois} ROIs).")
                    roi_selection_valid = False
                else:
                    st.caption(f"Next load will use a subnetwork of {len(roi_idx)} ROIs.")


    # ----------------- DISPLAY PREPROCESSING OPTIONS & TRIGGER -----------------
    if loader_instance is not None:
        # Timeseries connectivity options if timeseries is loaded
        connectivity_options = ts_preprocess_required or (preview and preview.data_kind_guess == "timeseries") or hasattr(getattr(loader_instance, "target_loader", loader_instance), "connectivity_kind")
        with col_left:
            if connectivity_options:
                preprocess_source = dataset_choice if ingest_mode == "Built-in data" else manifest_file
                preset_chosen = "corr_type_pre" in st.session_state or "apply_fisher_pre" in st.session_state
                # Advanced choices sit in an expander; it opens when nothing pre-selected them.
                with st.expander("Preprocessing options", icon=":material/tune:", expanded=not preset_chosen):
                    conn_col1, conn_col2 = st.columns(2)
                    with conn_col1:
                        default_corr = st.session_state.get("corr_type_pre", "Pearson correlation")
                        choices = ["Pearson correlation", "Partial correlation", "Spearman correlation"]
                        idx = choices.index(default_corr) if default_corr in choices else 0
                        corr_type = st.selectbox("Correlation Estimator", choices, index=idx, key=persistent_key(f'data:correlation:{ingest_mode}:{preprocess_source}', scope='data'))
                    with conn_col2:
                        default_fisher = st.session_state.get("apply_fisher_pre", True)
                        apply_fisher = st.checkbox("Fisher r-to-z transform", value=default_fisher, help="Convert correlations to Fisher-z values before analysis.", key=persistent_key(f'data:fisher:{ingest_mode}:{preprocess_source}', scope='data'))
                
                    default_shrinkage = getattr(getattr(loader_instance, "manifest", None), "params", {}).get("shrinkage", "auto")
                    shrinkage_options = ["auto", "none", "ledoit_wolf", "oas", "fixed"]
                    default_label = ("none" if default_shrinkage is None else "fixed" if isinstance(default_shrinkage, (int, float)) else default_shrinkage)
                    default_label = default_label if default_label in shrinkage_options else "auto"
                    shrinkage_choice = st.selectbox(
                        "Covariance shrinkage", shrinkage_options, index=shrinkage_options.index(default_label),
                        help="Auto: none for Pearson, Ledoit-Wolf for partial correlation. Estimated shrinkage can vary across subjects.",
                        key=persistent_key(f'data:shrinkage:{ingest_mode}:{preprocess_source}', scope='data'))
                    shrinkage_value = (st.number_input("Common shrinkage intensity", min_value=0.0, max_value=1.0, value=float(default_shrinkage) if isinstance(default_shrinkage, (int, float)) else 0.1, step=0.01,
                        key=persistent_key(f'data:shrinkage_value:{ingest_mode}:{preprocess_source}', scope='data')) if shrinkage_choice == "fixed" else None)
                    if corr_type == "Spearman correlation" and shrinkage_choice != "auto":
                        st.caption("Spearman uses ranks and no covariance shrinkage.")
                    st.caption("Compare valid-frame counts and shrinkage by group before inference; subject-wise shrinkage can induce group differences.")

                    if preset_chosen:
                        st.caption("ℹ️ Preprocessing options were pre-selected by the manifest.")
            else:
                with st.expander("Preprocessing options", icon=":material/tune:", expanded=False):
                    st.markdown("##### Ingestion Preprocessing")
                    st.info("Input data is already precomputed connectivity matrices. No correlation calculation required.")
                    apply_fisher = st.checkbox("Fisher r-to-z transform", value=False,
                        key=persistent_key(f'data:fisher_precomputed:{ingest_mode}', scope='data'))

        # The reserved action slot: the unchanged handler below renders the button and its messages into it.
        with (load_block if load_block is not None else col_left):
            # Check cache status beforehand to inform the user
            is_cached = False
            if hasattr(loader_instance, "preview"):
                try:
                    p = loader_instance.preview()
                    if any("[Cached]" in w for w in p.warnings):
                        is_cached = True
                except Exception:
                    pass

            if st.button("Load, Preprocess & Validate Data", type="primary", width="stretch", disabled=not (roi_selection_valid and atlas_valid), key="load_dataset_btn", help="Load the selected source. A successful load replaces the active dataset and clears its analysis results."):
                spinner_msg = "Loading dataset from cache..." if is_cached else "Executing loader & validation pipeline (extracting and caching)..."
                with st.spinner(spinner_msg):
                    try:
                        target = getattr(loader_instance, "target_loader", loader_instance)
                        is_timeseries_source = ts_preprocess_required or (preview and preview.data_kind_guess == "timeseries") or hasattr(target, "connectivity_kind")
                        if is_timeseries_source and hasattr(target, "connectivity_kind"):
                            if corr_type == "Spearman correlation":
                                raise ValueError("Spearman is available for raw time-series loaders; this loader constructs connectivity internally.")
                            target.connectivity_kind = "partial_correlation" if corr_type == "Partial correlation" else "correlation"
                            target.shrinkage = ("auto" if shrinkage_choice == "auto" else None if shrinkage_choice == "none" else shrinkage_value if shrinkage_choice == "fixed" else shrinkage_choice)
                        # Manifest conversion is deferred here so UI settings also apply to raw loaders.
                        if is_timeseries_source and hasattr(loader_instance, "manifest") and not hasattr(target, "connectivity_kind"):
                            loader_instance.manifest.params.pop("connectivity_kind", None)
                            loader_instance.manifest.params.pop("shrinkage", None)
                        loaded = loader_instance.load()
                        selected_atlas_mode = st.session_state.get("atlas_mode")
                        if selected_atlas_mode == "No atlas metadata":
                            loaded.atlas = None
                            loaded.roi_labels = None
                        elif selected_atlas_mode in {"Bundled atlas", "Custom atlas"}:
                            loaded.atlas = base_atlas
                            loaded.roi_labels = list(base_atlas.labels) if base_atlas is not None else None
                        loaded_rois = loaded.data[0].shape[-1] if isinstance(loaded.data, list) else loaded.data.shape[-1]
                        if loaded.atlas is not None and len(loaded.atlas) != loaded_rois:
                            raise ValueError(
                                f"Atlas/data mismatch before loading: {len(loaded.atlas)} metadata rows "
                                f"for {loaded_rois} data ROIs. Correct the atlas or explicitly continue unlabeled."
                            )
                        if is_public_mode():
                            loaded.provenance = _redact_demo_paths(loaded.provenance)
                            if loaded.atlas is not None and loaded.atlas.source:
                                loaded.atlas.source = _redact_demo_paths(loaded.atlas.source)
                        manifest_params = getattr(getattr(loader_instance, "manifest", None), "params", {})
                        should_drop_missing = drop_missing_subjects or manifest_params.get("missing") == "drop_subjects"
                        if should_drop_missing and loaded.data_kind != "timeseries" and "preflight_before_cleanup" not in loaded.provenance:
                            loaded = drop_subjects_with_missing(loaded)
                        load_notes = list(loaded.warnings)

                        # 1. Source Validation
                        report = validate_loaded_dataset(loaded, check_inference_ready=False)
                        if not report.ok:
                            st.error(f"Source validation failed: {report.errors}")
                        else:
                            # 2. Connectivity Preprocessing
                            Y = loaded.data
                            if loaded.data_kind == "timeseries":
                                from conninfpy.connectivity import connectivity_from_dataset
                                if corr_type == "Spearman correlation":
                                    from scipy.stats import rankdata
                                    ranked = []
                                    for ts in loaded.data:
                                        ts = np.asarray(ts, dtype=float)
                                        ranked.append(rankdata(ts[np.isfinite(ts).all(axis=1)], axis=0))
                                    loaded.data = ranked
                                    opts = {"shrinkage": None}
                                    kind = "correlation"
                                else:
                                    kind = "partial_correlation" if corr_type == "Partial correlation" else "correlation"
                                    opts = {} if shrinkage_choice == "auto" else {"shrinkage": None if shrinkage_choice == "none" else shrinkage_value if shrinkage_choice == "fixed" else shrinkage_choice}
                                manifest_params = getattr(getattr(loader_instance, "manifest", None), "params", {})
                                for key in ("min_valid_tr", "group_column"):
                                    if key in manifest_params:
                                        opts[key] = manifest_params[key]
                                if "connectivity_standardize" in manifest_params:
                                    opts["standardize"] = manifest_params["connectivity_standardize"]
                                connectivity_from_dataset(loaded, kind=kind, **opts)
                                if should_drop_missing:
                                    loaded = drop_subjects_with_missing(loaded)
                                if corr_type == "Spearman correlation":
                                    from conninfpy.preprocessing import SOURCE_APP_RANKS, fact, set_preprocessing_facts
                                    set_preprocessing_facts(loaded, connectivity_method=fact("spearman", SOURCE_APP_RANKS))
                                    loaded.provenance["connectivity"]["kind"] = "spearman"
                                load_notes = list(loaded.warnings)
                                Y = loaded.data

                            # Apply Fisher z if checked
                            ingestion_fisher_entry = None
                            if loaded.data_kind == "correlation":
                                # Always zero out the diagonal before Fisher z-transform to prevent infinity values
                                for i in range(loaded.data.shape[0]):
                                    np.fill_diagonal(loaded.data[i], 0.0)
                                    
                                if apply_fisher:
                                    from conninfpy._prepare import make_fisher_entry
                                    from conninfpy._shared.arrays import fisher_r_to_z
                                    loaded.data, fisher_report = fisher_r_to_z(loaded.data, return_report=True)
                                    loaded.data_kind = "fisher_z"
                                    ingestion_fisher_entry = make_fisher_entry(
                                        stage="app_ingestion_option", scope="dataset",
                                        report=fisher_report)
                                    note = fisher_clip_note(fisher_report)
                                    if note:
                                        load_notes.append(note)
                                
                            # 3. Final Inference-Ready Validation
                            final_report = validate_loaded_dataset(loaded, check_inference_ready=True)
                            if not final_report.ok:
                                st.error(f"Inference validation failed: {final_report.errors}")
                            else:
                                if roi_idx and any(r < 0 or r >= loaded.data.shape[1] for r in roi_idx):
                                    st.error(f"The loaded dataset has {loaded.data.shape[1]} ROIs. Update the ROI selection before replacing the active dataset.")
                                    return
                                st.session_state.connectivity_data = loaded.data
                                st.session_state.connectivity_data_kind = loaded.data_kind
                                st.session_state["connectivity_estimator"] = (
                                    (loaded.provenance or {}).get("connectivity") or {}
                                ).get("kind")
                                st.session_state.pheno_df = loaded.pheno
                                st.session_state["dataset_load_notes"] = load_notes
                                st.session_state["dataset_preflight_before_cleanup"] = loaded.provenance.get("preflight_before_cleanup")
                                st.session_state["dataset_preprocessing"] = loaded.provenance.get("preprocessing")
                                st.session_state["last_fisher_clip_note"] = next(
                                    (n for n in load_notes if n.startswith("Fisher r-to-z:")), None)
                                # A new dataset resets any older transform history; the
                                # ingestion option's own entry (if it ran) is the only
                                # upstream Fisher provenance for this dataset.
                                st.session_state["dataset_fisher_history"] = (
                                    [ingestion_fisher_entry] if ingestion_fisher_entry is not None else [])
                                st.session_state["loaded_settings_hash"] = st.session_state.get("current_settings_hash")
                                st.session_state["_just_loaded_data"] = True

                                if loaded.atlas is not None:
                                    if base_atlas is not None:
                                        loaded.atlas = align_atlas_coordinates(loaded.atlas, base_atlas)
                                    st.session_state.dataset_atlas = loaded.atlas
                                    st.session_state.sub_atlas = loaded.atlas
                                else:
                                    st.session_state.dataset_atlas = None
                                    st.session_state.sub_atlas = None

                                st.session_state.loaded_reference_atlas = None if loaded.atlas is not None else base_atlas
                                st.session_state.loaded_atlas_signature = st.session_state.active_atlas_signature
                                loaded_atlas = loaded.atlas if loaded.atlas is not None else base_atlas
                                loaded_atlas_label = (
                                    atlas_display_name(loaded_atlas, atlas_choice)
                                    if loaded_atlas is not None else "No atlas metadata"
                                )
                                in_memory_draft = (
                                    hasattr(loader_instance, "manifest")
                                    and getattr(loader_instance, "manifest_path", "file-based") is None
                                )
                                draft_inspection = st.session_state.get("wizard_draft_inspection")
                                transient_draft = bool(in_memory_draft and draft_inspection and draft_inspection.transient)
                                if transient_draft:
                                    loaded.provenance = _redact_staging_paths(
                                        loaded.provenance, draft_inspection.source_root
                                    )
                                    if loaded.atlas is not None and loaded.atlas.source:
                                        loaded.atlas.source = _redact_staging_paths(
                                            loaded.atlas.source, draft_inspection.source_root
                                        )
                                active_catalog_variant = locals().get("catalog_variant")
                                active_catalog_preset = locals().get("catalog_preset") if active_catalog_variant else None
                                active_catalog_analysis = locals().get("catalog_analysis_file") if active_catalog_variant else None
                                if in_memory_draft:
                                    dataset_name = loader_instance.manifest.name
                                    dataset_source = (
                                        "Session-staged study import (transient)"
                                        if transient_draft
                                        else f"In-memory study draft: {draft_inspection.source_root}"
                                    )
                                else:
                                    dataset_name = dataset_choice if ingest_mode == "Built-in data" else Path(manifest_file).stem
                                    dataset_source = "Built-in dataset" if ingest_mode == "Built-in data" else str(manifest_file)
                                    if active_catalog_variant:
                                        dataset_name = f"{active_catalog_variant.title} · {active_catalog_variant.atlas}"
                                remember_dataset(
                                    name=dataset_name,
                                    source=dataset_source,
                                    atlas=active_catalog_variant.atlas if active_catalog_variant else loaded_atlas_label,
                                    mode=ingest_mode,
                                    loader_provenance=loaded.provenance,
                                    dataset_choice=dataset_choice if ingest_mode == "Built-in data" else None,
                                    cohort=cohort if ingest_mode == "Built-in data" and dataset_choice == "OpenClose" else None,
                                    manifest_file=(
                                        str(manifest_file)
                                        if ingest_mode == "Dataset Manifest (data.yaml)" and not in_memory_draft
                                        else None
                                    ),
                                    manifest_data=loader_instance.manifest.data if in_memory_draft else None,
                                    manifest_source_root=(
                                        draft_inspection.source_root
                                        if in_memory_draft and not transient_draft
                                        else None
                                    ),
                                    transient_source=transient_draft,
                                    catalog_study=active_catalog_variant.study if active_catalog_variant else None,
                                    catalog_atlas=active_catalog_variant.atlas if active_catalog_variant else None,
                                    analysis_file=active_catalog_analysis,
                                    analysis_preset=active_catalog_preset.key if active_catalog_preset else (
                                        "custom" if active_catalog_variant else None
                                    ),
                                    pairing_assumption=(
                                        active_catalog_variant.pairing.assumption
                                        if active_catalog_variant and active_catalog_variant.pairing else None
                                    ),
                                )
                                from conninfpy.app.utils.workspace_io import capture_source_hashes

                                extra_source_paths = {}
                                if active_catalog_analysis:
                                    extra_source_paths["analysis_file"] = active_catalog_analysis
                                if st.session_state.get("atlas_mode") in ("Custom atlas", "Custom atlas CSV") and st.session_state.get("custom_atlas_path"):
                                    extra_source_paths["custom_atlas_path"] = st.session_state.get("custom_atlas_path")
                                st.session_state.dataset_info["source_files"] = capture_source_hashes(
                                    dataset_info=st.session_state.dataset_info,
                                    manifest_file=(
                                        str(manifest_file)
                                        if ingest_mode == "Dataset Manifest (data.yaml)" and not in_memory_draft
                                        else None
                                    ),
                                    resolved_paths=(
                                        getattr(loader_instance, "resolved_paths", None)
                                        if not transient_draft
                                        else None
                                    ),
                                    extra_paths=extra_source_paths or None,
                                    project_root=PROJECT_ROOT,
                                )
                                reset_widget_scopes("design", "results", "annotation")
                                apply_design_widget_values(st.session_state, active_catalog_preset)
                                st.session_state["catalog_design_handoff"] = {
                                    "study": active_catalog_variant.title,
                                    "atlas": active_catalog_variant.atlas,
                                    "preset": active_catalog_preset.label if active_catalog_preset else "Custom design",
                                    "contrast": active_catalog_preset.contrast if active_catalog_preset else None,
                                } if active_catalog_variant else None
                                    
                                clear_downstream_results()
                                # A data reload starts a new analysis lineage.
                                # Do not honor an old completion redirect to Results.
                                st.session_state.next_tab = None
                                st.session_state.active_tab = tabs_list[0]
                                
                                # Clear synthetic dataset state
                                st.session_state["_synthetic_scenario_name"] = None
                                st.session_state["_synthetic_effect_mask"] = None
                                st.session_state["_synthetic_confound_mask"] = None
                                st.session_state["_synthetic_confound_name"] = None
                                st.session_state["_empirical_corr"] = None
                                
                                if is_cached:
                                    st.success("✅ Dataset successfully loaded from local cache!")
                                else:
                                    st.success("✅ Dataset successfully ingested, preprocessed, cached, and validated!")
                                st.rerun()
                                
                    except Exception as e:
                        if is_public_mode():
                            detail = _redact_demo_paths(str(e))
                            st.error(f"Loading failed: {detail}")
                        else:
                            st.error(f"Loading failed: {e}")
                            st.exception(e)
            summary = ["Manifest parsed successfully"] if manifest_parsed else []
            if connectivity_options:
                summary.append(
                    f"Next load: {corr_type}, {'Fisher r-to-z' if apply_fisher else 'no Fisher transform'}, "
                    f"covariance shrinkage {shrinkage_choice}."
                )
            else:
                summary.append(
                    f"Next load: precomputed matrices, {'Fisher r-to-z' if apply_fisher else 'no Fisher transform'}."
                )
            st.caption(" · ".join(summary))



    # Display data summaries if populated
    if st.session_state.connectivity_data is None and st.session_state.get("inference_result") is not None:
        from conninfpy.app.utils.workspace import render_restored_workspace_notice

        render_restored_workspace_notice()
    if st.session_state.connectivity_data is not None and ingest_mode != "Generate Synthetic Dataset":
        N_nodes = st.session_state.connectivity_data.shape[1]
        st.success(f"✅ Loaded Connectivity Matrix: {st.session_state.connectivity_data.shape[0]} observations, {N_nodes} x {N_nodes} ROIs.")
        
        with st.expander("🔍 Inspect connectivity matrices", expanded=False):
            st.markdown("Average connectivity across all loaded observations. Self-connections are zeroed out internally.")
            
            # If synthetic dataset, plot both the mean and the ground-truth mask
            if "_synthetic_effect_mask" in st.session_state and st.session_state._synthetic_effect_mask is not None:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
                
                # Mean Conn
                mean_conn = np.mean(st.session_state.connectivity_data, axis=0)
                vmax = np.percentile(np.abs(mean_conn), 99)
                cax1 = ax1.imshow(mean_conn, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
                ax1.set_title("Group Mean Connectivity")
                ax1.set_xlabel("ROI Index")
                ax1.set_ylabel("ROI Index")
                fig.colorbar(cax1, ax=ax1, label="Correlation (or Fisher-z)")
                
                # Ground Truth Mask
                mask = st.session_state._synthetic_effect_mask
                cax2 = ax2.imshow(mask, cmap='viridis', aspect='auto')
                ax2.set_title("Topological Effect Mask")
                ax2.set_xlabel("ROI Index")
                ax2.set_ylabel("ROI Index")
                fig.colorbar(cax2, ax=ax2, label="Effect Weight")
                
                st.pyplot(fig)
                plt.close(fig)
            else:
                mean_conn = np.mean(st.session_state.connectivity_data, axis=0)
                fig, ax = plt.subplots(figsize=(7, 6))
                vmax = np.percentile(np.abs(mean_conn), 99)
                cax = ax.imshow(mean_conn, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
                ax.set_title("Group Mean Connectivity")
                ax.set_xlabel("ROI Index")
                ax.set_ylabel("ROI Index")
                fig.colorbar(cax, ax=ax, label="Correlation (or Fisher-z)")
                st.pyplot(fig)
                plt.close(fig)
        
    if st.session_state.pheno_df is not None and ingest_mode != "Generate Synthetic Dataset":
        with st.expander("Phenotypic data", expanded=False):
            st.dataframe(st.session_state.pheno_df.head(), width="stretch")

    # Compute settings hash at the end of Tab 1 to track all modifications (atlas, source, preprocessing, subnetworks)
    settings_parts = [st.session_state.get("active_atlas_signature", atlas_choice), ingest_mode]
    if ingest_mode == "Built-in data":
        if "dataset_choice" in locals(): settings_parts.append(dataset_choice)
        if "cohort" in locals(): settings_parts.append(cohort)
        if "data_path" in locals(): settings_parts.append(data_path)
        if "pheno_path" in locals(): settings_parts.append(pheno_path)
        source_fields = ("open_path", "close_path", "sub_list", "ihb_open_path", "ihb_close_path", "ihb_sub_list", "china_open_path", "china_close_path", "china_sub_list", "atlas", "final_params")
        source_values = locals()
        settings_parts.extend(f"{field}={source_values[field]}" for field in source_fields if field in source_values)
    elif ingest_mode == "Upload data" and "upload_bytes" in locals():
        settings_parts.extend([hashlib.sha256(upload_bytes).hexdigest(), upload_kind, hashlib.sha256(uploaded_pheno.getvalue()).hexdigest() if uploaded_pheno else ""])
    elif ingest_mode == "Dataset Manifest (data.yaml)":
        # A different manifest, catalogue design, or connectivity matrix is a different draft.
        if "manifest_file" in locals(): settings_parts.append(manifest_file)
        if "selected_key" in locals(): settings_parts.append(selected_key)
        if "catalog_selection_key" in locals(): settings_parts.append(catalog_selection_key)
    elif ingest_mode == "Generate Synthetic Dataset":
        settings_parts = synthetic_settings

    # Preprocessing options
    if "corr_type" in locals(): settings_parts.append(corr_type)
    if "apply_fisher" in locals(): settings_parts.append(apply_fisher)
    if "shrinkage_choice" in locals(): settings_parts.extend([shrinkage_choice, shrinkage_value])

    # Subnetwork selection indices
    if roi_idx is not None:
        settings_parts.append(tuple(roi_idx))
        
    current_settings_hash = "|".join(str(_redact_demo_paths(p) if is_public_mode() else p) for p in settings_parts)
    st.session_state["current_settings_hash"] = current_settings_hash
    
    if os.getenv("CONNINFPY_STREAMLIT_DEBUG"):
        with st.expander("Hash debug", expanded=False):
            st.write("Loaded:", st.session_state.get("loaded_settings_hash"))
            st.write("Current:", current_settings_hash)
            st.write("Parts:", settings_parts)

    if st.session_state.pop("_just_loaded_data", False):
        st.session_state["loaded_settings_hash"] = current_settings_hash
        st.session_state.roi_indices = roi_idx if roi_selection_valid else None
        active_base = st.session_state.get("dataset_atlas")
        if active_base is None:
            active_base = st.session_state.get("loaded_reference_atlas")
        st.session_state.sub_atlas = make_sub_atlas(active_base, roi_idx) if roi_idx and roi_selection_valid else st.session_state.get("dataset_atlas")
    elif ingest_mode is not None and st.session_state.connectivity_data is not None and st.session_state.get("loaded_settings_hash") != current_settings_hash:
        st.info("You have changed the settings for the next load. The active dataset and its results are unchanged.")

    if loader_instance is None and ingest_mode not in (None, "Generate Synthetic Dataset"):
        # The reserved slot keeps the disabled action where the enabled button appears.
        with (load_block if load_block is not None else st.container()):
            st.button("Load, Preprocess & Validate Data", disabled=True, width="stretch", key="load_dataset_btn")
    if continue_slot is not None and st.session_state.connectivity_data is not None and st.session_state.get("loaded_settings_hash") == current_settings_hash:
        # Once the selected data are ready, guide the user to the next step.
        if continue_slot.button("Continue to Design →", key="btn_continue_to_design", width="stretch"):
            st.session_state.next_tab = tabs_list[1]
            st.rerun()
