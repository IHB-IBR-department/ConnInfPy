"""Visualize workspace: a matrix and its regions in, two linked views out.

The workspace never runs statistics. It validates what the user supplies,
keeps the inferential meaning of the matrix (binary presence or p-values with
their threshold, type, inference unit and correction), maps regions only when
asked to, and renders the result without preview or draw gates.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import re
from dataclasses import replace
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as st_html

from conninfpy.app.utils.helpers import is_public_mode
from conninfpy.plot.explorer import EXPLORER_VERSION, build_explorer_html
from conninfpy.plot.external import (
    has_cerebellum,
    detect_matrix_kind,
    prepare_external_connectogram,
    preview_external_connectogram,
    read_external_files,
)

_RESULT_KEY = "visualize_result"
_SIGNATURE_KEY = "visualize_input_signature"
_UPLOADS_KEY = "_visualize_uploads"
_HANDOFF_KEY = "visualize_handoff"
_FIGURE_KEY = "_visualize_publication_figure"
_HTML_KEY = "_visualize_explorer_html"

_INTERPRET_AUTO = "Detect automatically"
_INTERPRET_ADJACENCY = "Binary adjacency (0/1)"
_INTERPRET_PVALUE = "p-values"
_INTERPRET_CHOICES = (_INTERPRET_AUTO, _INTERPRET_ADJACENCY, _INTERPRET_PVALUE)

_SOURCE_ATLAS_IDS = "Atlas IDs"
_SOURCE_ROI_TABLE = "ROI table CSV"
_SOURCE_SPHERES = "MNI sphere coordinates"
_SOURCE_MASKS = "Binary NIfTI masks"
_SOURCE_PARCELLATION = "Multilabel NIfTI parcellation"
_SOURCES = (_SOURCE_ATLAS_IDS, _SOURCE_ROI_TABLE, _SOURCE_SPHERES, _SOURCE_MASKS, _SOURCE_PARCELLATION)

_TARGET_ORIGINAL = "Original regions"
_TARGET_BNA = "Brainnetome 246"

_NII_SUFFIXES = (".nii", ".nii.gz")
_TABLE_SUFFIXES = (".csv", ".tsv", ".txt")
_SPHERE_SPACES = ("MNI152NLin6Asym", "MNI152NLin2009cAsym", "MNI152")


def _keep_visualize_key(key: str) -> str:
    """Register Visualize widget keys for retention across entry/mode switches."""
    reg = dict(st.session_state.get("_workspace_widget_keys") or {})
    reg[key] = "visualize"
    st.session_state["_workspace_widget_keys"] = reg
    return key


def _visualize_file_uploader(label: str, *, key: str, **kwargs):
    """Upload widget that retains in-memory files across Visualize ↔ Analyze switches."""
    stored = dict(st.session_state.get(_UPLOADS_KEY) or {})

    def _remember():
        cur = dict(st.session_state.get(_UPLOADS_KEY) or {})
        val = st.session_state.get(key)
        if val:
            cur[key] = val
        else:
            cur.pop(key, None)
        st.session_state[_UPLOADS_KEY] = cur

    uploaded = st.file_uploader(label, key=key, on_change=_remember, **kwargs)
    if uploaded:
        stored[key] = uploaded
        st.session_state[_UPLOADS_KEY] = stored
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
            st.session_state[_UPLOADS_KEY] = stored
            st.rerun()
    return saved or None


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


def _path_token(path):
    if path is None:
        return None
    p = Path(path)
    try:
        stat = p.stat()
    except OSError:
        return (str(p), None, None)
    return (str(p), stat.st_size, int(stat.st_mtime))


def resolve_interpretation(detection, choice: str, confirmation: str | None):
    """Decide how a matrix is read, never silently.

    Returns ``(matrix_type, status, message)`` where ``status`` is ``ok``,
    ``needs_confirmation``, ``unsupported`` or ``invalid``.
    """
    if choice == _INTERPRET_ADJACENCY:
        return "adjacency", "ok", "Binary adjacency (0/1) chosen by you."
    if choice == _INTERPRET_PVALUE:
        return "pvalue", "ok", "p-values chosen by you."
    if choice != _INTERPRET_AUTO:
        return None, "invalid", f"Unknown interpretation {choice!r}."
    if detection.kind == "invalid":
        return None, "invalid", detection.reason
    if detection.kind == "binary":
        return "adjacency", "ok", detection.reason
    if detection.kind == "weighted":
        return None, "unsupported", detection.reason
    if confirmation in ("adjacency", "pvalue"):
        return confirmation, "ok", f"{detection.reason}. You confirmed {confirmation}."
    return detection.suggested, "needs_confirmation", detection.reason


def _read_table(source, *, roi_id_as_text: bool = True) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)
    kwargs: dict[str, Any] = {"dtype": {"roi_id": str}} if roi_id_as_text else {}
    if isinstance(source, (str, Path)) and str(source).lower().endswith(".tsv"):
        kwargs["sep"] = "\t"
    return pd.read_csv(source, **kwargs)


def _show_identity(source, *, table: bool) -> None:
    """Say how many regions the file lists and with which IDs, before anything is drawn."""
    if source is None:
        return
    try:
        if table:
            frame = _read_table(source)
            column = "roi_id" if "roi_id" in frame else ("id" if "id" in frame else None)
            ids = [str(v).strip() for v in frame[column]] if column else []
            n = len(frame)
        else:
            ids = _read_ids(source)
            n = len(ids)
    except (ValueError, OSError, UnicodeError, pd.errors.ParserError) as exc:
        st.error(f"Cannot read this file: {exc}")
        return
    first = ", ".join(ids[:3]) if ids else "no ID column found"
    st.caption(f"{n} region entr{'y' if n == 1 else 'ies'} · first IDs: {first} · they must follow the matrix order")
    if table and ids and _looks_like_bna_ids(ids):
        st.caption(
            "These IDs are integers 1–246. To use them as exact Brainnetome regions choose "
            "“Atlas IDs” with “Brainnetome 246”; here they are drawn as your own regions."
        )


def _directory_upload_supported() -> bool:
    """Whether this Streamlit build can pick a whole folder (``accept_multiple_files="directory"``).

    Older builds only accept a boolean, so the folder picker is offered only
    when the installed ``st.file_uploader`` documents and accepts the literal.
    """
    uploader = getattr(st, "file_uploader", None)
    if uploader is None:
        return False
    try:
        params = inspect.signature(uploader).parameters
        source = inspect.getsource(uploader)
    except (TypeError, ValueError, OSError):
        return False
    return "accept_multiple_files" in params and ('"directory"' in source or "'directory'" in source)


def _relative_name(file) -> str:
    """Path of a picked file inside the chosen folder (directory uploads keep it in ``name``)."""
    return str(getattr(file, "name", file)).replace("\\", "/")


def _natural_key(text: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _folder_upload_entries(files, suffixes):
    """Filter a folder upload to ``suffixes``, sort by relative path, reject duplicates.

    Returns ``(entries, error)``; a file listed twice or two files with the same
    name in different subfolders is ambiguous and is never resolved by guessing.
    """
    entries = [f for f in (files or []) if _relative_name(f).lower().endswith(tuple(suffixes))]
    entries.sort(key=lambda f: _natural_key(_relative_name(f)))
    rels = [_relative_name(f) for f in entries]
    repeated = sorted({r for r in rels if rels.count(r) > 1})
    if repeated:
        return [], f"The folder upload lists the same file more than once: {', '.join(repeated[:3])}. Upload the folder again."
    names = [Path(r).name for r in rels]
    ambiguous = sorted({n for n in names if names.count(n) > 1})
    if ambiguous:
        return [], (
            f"Several files share the name {', '.join(ambiguous[:3])} in different subfolders, so their order is "
            "ambiguous. Use one flat folder, or select the files individually."
        )
    return entries, None


def _matrix_digest(matrix) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(matrix, dtype=float).tobytes() + str(np.shape(matrix)).encode("utf-8")
    ).hexdigest()[:12]


def _order_identity(entries) -> str:
    """Identity of an ordered folder input: every file's relative path and content (or size and mtime)."""
    parts = []
    for item in entries:
        token = _path_token(item) if isinstance(item, (str, Path)) else _file_token(item)
        parts.append("::".join("" if value is None else str(value) for value in token))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def _drop_stale_keys(prefix: str, keep: str) -> None:
    """Forget widget values of earlier inputs that shared a dynamic key prefix."""
    for stale in [k for k in list(st.session_state.keys()) if str(k).startswith(prefix) and k != keep]:
        st.session_state.pop(stale, None)
        registry = dict(st.session_state.get("_workspace_widget_keys") or {})
        registry.pop(stale, None)
        st.session_state["_workspace_widget_keys"] = registry


def _order_confirmation(spec: dict[str, Any], entries, *, key: str) -> None:
    """Sorted folder inputs need an explicit confirmation of the matrix order.

    The confirmation is bound to the ordered files and to the matrix contents:
    another folder, another file set or another matrix asks again.
    """
    if not entries:
        return
    first = Path(_relative_name(entries[0])).name
    last = Path(_relative_name(entries[-1])).name
    st.caption(f"{len(entries)} file(s) in name order: {first} … {last}")
    full_key = f"{key}_{_order_identity(entries)}_{st.session_state.get('_visualize_matrix_digest', '')}"
    _drop_stale_keys(f"{key}_", full_key)
    confirmed = st.checkbox(
        f"I confirm these {len(entries)} files are in matrix order (sorted by name)",
        key=_keep_visualize_key(full_key),
        help="Folder inputs have no inherent matrix order. Confirm the sorted order before anything is drawn.",
    )
    spec["order_confirmed"] = bool(confirmed)
    if not confirmed:
        spec["pending"] = "Confirm that the files are in matrix order to draw."


def _folder_candidates(folder: str, suffixes) -> list[Path]:
    base = Path(folder).expanduser()
    if not base.is_dir():
        raise ValueError(f"{base} is not a folder on this machine")
    files = [p for p in base.iterdir() if p.is_file() and p.name.lower().endswith(tuple(suffixes))]
    return sorted(files, key=lambda p: _natural_key(p.name))


def _pick_one(label: str, files: list, *, key: str, what: str):
    """Select one file; several candidates need an explicit choice."""
    if not files:
        st.warning(f"No {what} found in this folder.")
        return None
    if len(files) == 1:
        st.caption(f"{what}: {_relative_name(files[0])}")
        return files[0]
    names = [_relative_name(p) for p in files]
    chosen = st.selectbox(
        f"{what} in this folder ({len(files)} found)",
        names,
        index=None,
        placeholder=f"Choose the {what.lower()}",
        key=_keep_visualize_key(key),
    )
    if chosen is None:
        st.info(f"Several candidates found; choose the {what.lower()} explicitly.")
        return None
    return files[names.index(chosen)]


def _normalise_label_table(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    if "roi_id" not in out.columns and "id" in out.columns:
        out = out.rename(columns={"id": "roi_id"})
    if "roi_name" not in out.columns and "label" not in out.columns and "name" in out.columns:
        out = out.rename(columns={"name": "roi_name"})
    return out


def _write_uploaded_nifti(uploaded_file, target_dir: Path) -> Path:
    name = Path(getattr(uploaded_file, "name", "volume.nii.gz")).name
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    raw = uploaded_file.read() if hasattr(uploaded_file, "read") else bytes(uploaded_file)
    dest = target_dir / name
    dest.write_bytes(raw)
    return dest


def _render_matrix_panel(handoff: dict[str, Any] | None):
    """Left half of the top row: the matrix, how it is read, and its threshold."""
    st.markdown("#### 1 · Matrix")
    if handoff is not None:
        tails = handoff["tails"]
        tail = next(iter(tails))
        two_sided = handoff["provenance"].get("tail_policy") == "two-sided"
        if len(tails) > 1:
            tail = st.selectbox(
                "Direction filter (two-sided family)" if two_sided else "Tail of the analysis result",
                list(tails),
                key=_keep_visualize_key("vz_handoff_tail"),
                help=(
                    "This two-sided run tested both directions jointly under one α. Each direction keeps "
                    "its own corrected p-values from the run; switching direction does not change the family."
                    if two_sided
                    else "Each direction is its own family of tests in this run."
                ),
            )
        matrix = np.asarray(tails[tail], dtype=float)
        st.session_state["_visualize_matrix_digest"] = _matrix_digest(matrix)
        if two_sided:
            st.caption(
                f"From Analyze: {handoff['provenance'].get('contrast', 'result')} · "
                f"{handoff['provenance'].get('method', '')} · two-sided family (joint α = {handoff['alpha']:g}); "
                f"showing the {tail} direction. Corrected p-values as computed by the run."
            )
        else:
            st.caption(
                f"From Analyze: {handoff['provenance'].get('contrast', 'result')} · "
                f"{handoff['provenance'].get('method', '')} · {tail} tail. Corrected p-values as computed by the run."
            )
        alpha = st.number_input(
            "p threshold (strictly less than)",
            min_value=0.000001,
            max_value=1.0,
            value=float(handoff["alpha"]),
            format="%.6f",
            key=_keep_visualize_key("vz_handoff_alpha"),
            help=(
                f"The run's α was {handoff['alpha']:g} and applied jointly to both directions. "
                "Changing it here only selects pairs for drawing; it does not recompute the family."
                if two_sided
                else f"The run's α was {handoff['alpha']:g}. Changing it here only selects pairs for drawing."
            ),
        )
        if two_sided:
            upper = np.triu(np.ones(matrix.shape, dtype=bool), 1)
            counts = {
                name: int(np.count_nonzero(np.asarray(values, dtype=float)[upper] < float(alpha)))
                for name, values in tails.items()
            }
            st.caption(
                f"Both directions are in this two-sided run: pairs with corrected p < {float(alpha):g} are "
                f"positive {counts.get('positive', 0)} and negative {counts.get('negative', 0)}. "
                "The circle has one p-value channel per pair, so it draws one direction at a time; "
                "use the direction filter above. The two directions are not reinterpreted as one-sided families."
            )
        return {
            "matrix": matrix,
            "matrix_type": "pvalue",
            "alpha": float(alpha),
            "p_type": "adjusted",
            "unit": handoff["inference_unit"],
            "correction": handoff["correction"],
            "provenance": dict(handoff["provenance"], tail=tail),
            "signature": ("handoff", handoff["id"], tail, float(alpha)),
            "detection": detect_matrix_kind(matrix),
        }

    matrix_file = _visualize_file_uploader(
        "Headerless matrix CSV (square, symmetric, no row or column names)",
        type=["csv"],
        key="vz_matrix",
        help="Square, symmetric CSV with no header or row names. Example (visualization/): use adjacency.csv (binary 0/1) or pvalues.csv (p-values).",
    )
    if matrix_file is None:
        st.info("Upload the matrix to start. Binary 0/1 adjacency or p-values are supported.")
        return None
    try:
        matrix = read_external_files(matrix_file)[0]
    except (ValueError, OSError, UnicodeError) as exc:
        st.error(str(exc))
        return None
    detection = detect_matrix_kind(matrix)
    st.session_state["_visualize_matrix_digest"] = _matrix_digest(matrix)
    if detection.kind == "invalid":
        st.error(detection.reason.capitalize() + ".")
        return None
    st.caption(f"{detection.n} × {detection.n} · {detection.reason}.")
    choice = st.radio(
        "Interpret the matrix as",
        _INTERPRET_CHOICES,
        horizontal=True,
        key=_keep_visualize_key("vz_interpretation"),
        help="Auto-detection never treats correlations or weights as probabilities. Example: adjacency.csv auto-detects as binary adjacency; pvalues.csv asks to confirm p-values in [0, 1].",
    )
    confirmation = None
    if choice == _INTERPRET_AUTO and detection.requires_confirmation:
        st.warning("This matrix is ambiguous. Confirm how it must be read before anything is drawn.")
        # The consent belongs to these matrix contents: a different file gets its own control.
        confirmation_key = f"vz_confirmation_{_matrix_digest(matrix)}"
        _drop_stale_keys("vz_confirmation_", confirmation_key)
        confirmation = st.radio(
            "Confirm interpretation",
            ["adjacency", "pvalue"],
            index=None,
            format_func={"adjacency": "Binary adjacency (0/1)", "pvalue": "p-values in [0, 1]"}.get,
            horizontal=True,
            key=_keep_visualize_key(confirmation_key),
        )
    matrix_type, status, message = resolve_interpretation(detection, choice, confirmation)
    if status == "needs_confirmation":
        st.info(message.capitalize() + ".")
        return None
    if status == "unsupported":
        st.error(
            message.capitalize()
            + ". Convert it to binary adjacency or to p-values, or choose an interpretation explicitly "
            "if you know the values are 0/1 or p-values."
        )
        return None
    if status == "invalid":
        st.error(message.capitalize() + ".")
        return None
    st.caption(message)

    manual_alpha: float | None = None
    p_type = "not_applicable"
    if matrix_type == "pvalue":
        manual_alpha = float(
            st.number_input(
                "p threshold (strictly less than)",
                min_value=0.000001,
                max_value=1.0,
                value=0.05,
                format="%.6f",
                key=_keep_visualize_key("vz_alpha"),
                help="A pair is selected only when p < threshold. Equality is not selected. Example (pvalues.csv): 0.05.",
            )
        )
        p_type = "unknown"
    with st.expander("Inference details (optional)"):
        if matrix_type == "pvalue":
            p_type = st.selectbox(
                "p-value type",
                ["unknown", "raw", "adjusted"],
                key=_keep_visualize_key("vz_ptype"),
                help="Whether the values were corrected for multiple comparisons. Recorded, never changed. Example (pvalues.csv): adjusted.",
            )
        else:
            st.caption("p-value type: not applicable for binary adjacency.")
        unit = st.text_input(
            "Inference unit",
            value="edges",
            key=_keep_visualize_key("vz_unit"),
            help="What one p-value, or one 1, stands for: edges (visualization default when omitted or blank), "
            "a single edge (edge), a component of edges (component), or a block of edges (block). "
            "It is printed on the figure and never inferred from correction.",
        )
        correction = st.text_input(
            "Correction / method note",
            value="unknown",
            key=_keep_visualize_key("vz_correction"),
            help="The multiplicity procedure that produced the values, e.g. NBS FWE or FDR. Recorded, never recomputed. Example (pvalues.csv): Threshold-free NBS FWE.",
        )
    unit = unit.strip() or "edges"
    if not correction.strip():
        correction = "unknown"
    return {
        "matrix": matrix,
        "matrix_type": matrix_type,
        "alpha": manual_alpha,
        "p_type": p_type,
        "unit": unit,
        "correction": correction,
        "provenance": None,
        "signature": ("upload", _file_token(matrix_file), matrix_type, manual_alpha, p_type, unit, correction),
        "detection": detection,
    }


def _render_regions_panel(public: bool):
    """Right half of the top row: where region identity and geometry come from."""
    st.markdown("#### 2 · Regions")
    source = st.selectbox(
        "Region source",
        _SOURCES,
        key=_keep_visualize_key("vz_source"),
        help="One source per matrix. Rows must follow the matrix order. Example (visualization/): "
        "Atlas IDs → brainnetome_ids.txt; ROI table CSV → rois.csv; MNI sphere coordinates → coordinates.csv; "
        "Binary NIfTI masks → masks/; Multilabel NIfTI parcellation → parcellation.nii.gz + rois.csv.",
    )
    spec: dict[str, Any] = {"source": source, "project": False, "space": None, "radius": None}
    if source == _SOURCE_ATLAS_IDS:
        spec["atlas_choice"] = st.selectbox(
            "Atlas of the IDs",
            ["Brainnetome 246", "Schaefer 200", "Custom label CSV"],
            key=_keep_visualize_key("vz_atlas"),
            help="Brainnetome 246 IDs are used as exact native regions; nothing is projected. "
            "Example (visualization/): select Brainnetome 246 and upload brainnetome_ids.txt.",
        )
        st.caption("IDs are used as given: one ID per line, in matrix order. No coordinates are needed.")
        spec["ids_file"] = _visualize_file_uploader(
            "ROI IDs, one per line",
            type=["txt", "csv"],
            key="vz_ids",
            help="Example (visualization/): brainnetome_ids.txt (with Brainnetome 246 selected above).",
        )
        _show_identity(spec["ids_file"], table=False)
        if spec["ids_file"] is None:
            st.info("Upload the ROI IDs file (one ID per line, in matrix order) to continue.")
            spec["awaiting"] = True
        if spec["atlas_choice"] == "Custom label CSV":
            spec["custom_file"] = _visualize_file_uploader(
                "Label table CSV (roi_id or id, name)", type=["csv"], key="vz_custom_labels"
            )
            if spec["custom_file"] is None and not spec.get("awaiting"):
                st.info("Upload the custom label table CSV to continue.")
                spec["awaiting"] = True
        else:
            spec["custom_file"] = None
        _annotations_control(spec)
        return spec

    target = st.radio(
        "Region labels",
        [_TARGET_ORIGINAL, _TARGET_BNA],
        horizontal=True,
        key=_keep_visualize_key("vz_target"),
        help="Original regions keep your own labels. Brainnetome 246 projects the geometry onto the atlas "
        "and needs the MNI space of the input; it is never assumed. Example: keep Original regions for rois.csv; "
        "for coordinates.csv, masks/, or parcellation.nii.gz you can also project to Brainnetome 246.",
    )
    spec["project"] = target == _TARGET_BNA
    if spec["project"]:
        spaces = _SPHERE_SPACES if source in (_SOURCE_SPHERES, _SOURCE_ROI_TABLE) else ("MNI152NLin6Asym",)
        spec["space"] = st.selectbox(
            "MNI space of the input geometry",
            list(spaces),
            index=None,
            placeholder="Select the space (required for projection)",
            key=_keep_visualize_key("vz_space"),
            help="Projection needs the space of your coordinates or images. Nothing is guessed: "
            "without a selection nothing is projected. Example (visualization/): choose MNI152NLin6Asym for masks/ or parcellation.nii.gz.",
        )
        spec["cerebellum"] = _cerebellum_control()

    if source == _SOURCE_ROI_TABLE:
        spec["rois_file"] = _visualize_file_uploader(
            "ROI table CSV (roi_id, roi_name or label, optional group / hemisphere)",
            type=["csv"],
            key="vz_rois",
            help="Example (visualization/): rois.csv (keep Region labels = Original regions, since rois.csv has no x, y, z columns).",
        )
        _show_identity(spec["rois_file"], table=True)
        if spec["rois_file"] is None:
            st.info("Upload the ROI table CSV to continue.")
            spec["awaiting"] = True
        if spec["project"]:
            st.caption("Projection from an ROI table needs x, y, z columns and a radius.")
            _radius_controls(spec)
    elif source == _SOURCE_SPHERES:
        spec["coords_file"] = _visualize_file_uploader(
            "Coordinates CSV: x, y, z and optional radius_mm / labels",
            type=["csv"],
            key="vz_coords",
            help="Example (visualization/): coordinates.csv (with Use radius_mm column checked).",
        )
        _show_identity(spec["coords_file"], table=True)
        if spec["coords_file"] is None:
            st.info("Upload the coordinates CSV to continue.")
            spec["awaiting"] = True
        _radius_controls(spec)
    elif source == _SOURCE_MASKS:
        _file_source_controls(spec, public, "masks")
    else:
        _file_source_controls(spec, public, "parcellation")
    _annotations_control(spec)
    return spec


def _annotations_control(spec: dict[str, Any]) -> None:
    with st.expander("Optional: annotations keyed by roi_id"):
        spec["annotations_file"] = _visualize_file_uploader(
            "Annotations CSV (roi_id, optional label / group / hemisphere / network / color)",
            type=["csv"],
            key="vz_annotations",
            help="Optional override of labels or groups by roi_id. Example (visualization/): annotations.csv (leave empty to keep default labels).",
        )


def _radius_controls(spec: dict[str, Any]) -> None:
    use_column = st.checkbox(
        "Use radius_mm column",
        key=_keep_visualize_key("vz_radius_column"),
        help="Off: one radius for all regions. Example (visualization/): check this for coordinates.csv (5 mm radii).",
    )
    spec["use_radius_column"] = use_column
    spec["radius"] = (
        None
        if use_column
        else float(
            st.number_input(
                "Sphere radius (mm)", min_value=0.01, value=6.0, key=_keep_visualize_key("vz_radius")
            )
        )
    )


def _file_source_controls(spec: dict[str, Any], public: bool, kind: str) -> None:
    """Individual uploads, a picked folder, or a folder path for NIfTI inputs."""
    ways = ["Upload files"]
    if _directory_upload_supported() and not public:
        ways.append("Select folder")
    if not public:
        ways.append("Folder on this machine")
    way = st.radio(
        "Provide the files by",
        ways,
        horizontal=True,
        key=_keep_visualize_key(f"vz_{kind}_way"),
        help="Picked folders are uploaded file by file; nothing is read from the server's disk. "
        "Example (visualization/): for Binary NIfTI masks use masks/; for Multilabel NIfTI parcellation use parcellation.nii.gz + rois.csv.",
    )
    spec["way"] = way
    if way == "Upload files":
        _individual_uploads(spec, kind)
        return
    if way == "Select folder":
        _picked_folder(spec, kind)
        return

    folder_help = (
        "The folder is read on the machine running the app; nothing is uploaded. "
        "Example (visualization/): enter .../visualization/masks."
        if kind == "masks"
        else "The folder is read on the machine running the app; nothing is uploaded. "
        "Example (visualization/): enter .../visualization (then pick parcellation.nii.gz and rois.csv)."
    )
    folder = st.text_input(
        "Folder path on this machine",
        key=_keep_visualize_key(f"vz_{kind}_folder"),
        help=folder_help,
    )
    spec["folder"] = folder
    if not folder.strip():
        st.info("Enter the folder that holds the files.")
        spec["awaiting"] = True
        return
    try:
        if kind == "masks":
            files = _folder_candidates(folder, _NII_SUFFIXES)
            if not files:
                st.warning("No .nii or .nii.gz files in this folder.")
                spec["awaiting"] = True
                return
            spec["mask_paths"] = [str(p) for p in files]
            _order_confirmation(spec, files, key="vz_masks_order_ok")
        else:
            images = _folder_candidates(folder, _NII_SUFFIXES)
            tables = _folder_candidates(folder, _TABLE_SUFFIXES)
            spec["parcel_path"] = _pick_one(
                "Parcellation image", images, key="vz_parcel_pick", what="parcellation image"
            )
            table_path = _pick_one("Label table", tables, key="vz_table_pick", what="label table")
            spec["table_path"] = str(table_path) if table_path is not None else None
            if spec["parcel_path"] is None:
                spec["awaiting"] = True
            elif spec["table_path"] is None:
                st.info("Add a label table CSV or TSV in the folder, or switch to Upload files.")
                spec["awaiting"] = True
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        spec["awaiting"] = True


def _individual_uploads(spec: dict[str, Any], kind: str) -> None:
    if kind == "masks":
        spec["mask_files"] = _visualize_file_uploader(
            "Individual binary .nii / .nii.gz masks (matrix order)",
            type=["nii", "gz"],
            accept_multiple_files=True,
            key="vz_masks",
            help="Example (visualization/): select all .nii.gz files inside masks/ in matrix order.",
        )
        st.caption("The filename stem is the default label; file order follows your selection.")
        if not spec.get("mask_files"):
            st.info("Upload the binary NIfTI mask files to continue.")
            spec["awaiting"] = True
        return
    spec["parcel_file"] = _visualize_file_uploader(
        "Multilabel 3D parcellation (.nii / .nii.gz)",
        type=["nii", "gz"],
        key="vz_parcellation",
        help="Example (visualization/): parcellation.nii.gz.",
    )
    if spec["parcel_file"] is None:
        st.info("Upload the multilabel parcellation image to continue.")
        spec["awaiting"] = True
    spec["rois_file"] = _visualize_file_uploader(
        "Label table CSV (roi_id = voxel label, optional names)",
        type=["csv"],
        key="vz_rois",
        help="Example (visualization/): rois.csv.",
    )
    spec["ids_file"] = _visualize_file_uploader(
        "ROI voxel label IDs, one per line (optional if a label table is given)",
        type=["txt", "csv"],
        key="vz_ids",
        help="Optional if rois.csv is uploaded. Example (visualization/): brainnetome_ids.txt.",
    )
    _show_identity(spec["rois_file"], table=True)
    _show_identity(spec["ids_file"], table=False)
    if spec["parcel_file"] is not None and spec["rois_file"] is None and spec["ids_file"] is None:
        st.info("Upload a label table CSV or ROI voxel label IDs to continue.")
        spec["awaiting"] = True


def _picked_folder(spec: dict[str, Any], kind: str) -> None:
    """Whole-folder picker; uploaded files keep their path inside the chosen folder."""
    if kind == "masks":
        picked = _visualize_file_uploader(
            "Masks folder (every .nii / .nii.gz file in it)",
            type=["nii", "gz"],
            accept_multiple_files="directory",
            key="vz_masks_dir",
            help="Example (visualization/): pick the masks/ subfolder (not the parent visualization/ folder), then confirm the sorted order below.",
        )
        if not picked:
            st.info("Choose the folder that holds the binary masks.")
            spec["awaiting"] = True
            return
        entries, error = _folder_upload_entries(picked, _NII_SUFFIXES)
        if error:
            st.error(error)
            spec["awaiting"] = True
            return
        if not entries:
            st.warning("The chosen folder holds no .nii or .nii.gz file.")
            spec["awaiting"] = True
            return
        spec["mask_files"] = entries
        _order_confirmation(spec, entries, key="vz_masks_order_ok")
        return

    picked = _visualize_file_uploader(
        "Folder with the parcellation image and, if you have one, its label table",
        type=["nii", "gz", "csv", "tsv", "txt"],
        accept_multiple_files="directory",
        key="vz_parcel_dir",
        help="Example (visualization/): pick visualization/ and choose parcellation.nii.gz and rois.csv in the dropdowns.",
    )
    if not picked:
        st.info("Choose the folder that holds the parcellation image.")
        spec["awaiting"] = True
        return
    entries, error = _folder_upload_entries(picked, _NII_SUFFIXES + _TABLE_SUFFIXES)
    if error:
        st.error(error)
        spec["awaiting"] = True
        return
    images = [e for e in entries if _relative_name(e).lower().endswith(_NII_SUFFIXES)]
    tables = [e for e in entries if _relative_name(e).lower().endswith(_TABLE_SUFFIXES)]
    spec["parcel_file"] = _pick_one(
        "Parcellation image", images, key="vz_parcel_pick", what="parcellation image"
    )
    spec["table_upload"] = _pick_one("Label table", tables, key="vz_table_pick", what="label table")
    spec["rois_file"] = _visualize_file_uploader(
        "Companion label table CSV (optional; overrides a table found in the folder)",
        type=["csv"],
        key="vz_rois",
        help="Example (visualization/): rois.csv.",
    )
    spec["ids_file"] = _visualize_file_uploader(
        "Companion ROI voxel label IDs, one per line (optional)",
        type=["txt", "csv"],
        key="vz_ids",
        help="Example (visualization/): brainnetome_ids.txt.",
    )
    _show_identity(spec["rois_file"], table=True)
    _show_identity(spec["ids_file"], table=False)
    if spec["parcel_file"] is None:
        spec["awaiting"] = True
    elif (
        spec["table_upload"] is None
        and spec["rois_file"] is None
        and spec["ids_file"] is None
    ):
        st.info("Upload a companion label table CSV or ROI voxel label IDs to continue.")
        spec["awaiting"] = True


def _cerebellum_control() -> str | None:
    """Offer the SUIT cerebellum on top of Brainnetome, which has no cerebellar regions."""
    from conninfpy.atlas.resources import cerebellar_atlas_available

    if not cerebellar_atlas_available():
        st.caption(
            "Brainnetome has no cerebellar regions, so cerebellar input stays unassigned. To place it, download "
            "the SUIT atlas in Data (Atlas metadata) or run "
            "`conninfpy download-atlases --atlas suit --accept-licenses`."
        )
        return None
    key = _keep_visualize_key("vz_cerebellum")
    st.session_state.setdefault(key, True)
    include = st.checkbox(
        "Include cerebellum (SUIT)",
        key=key,
        help="Adds the 34 SUIT cerebellar regions to Brainnetome 246. Where both atlases label a voxel, "
        "Brainnetome is used. Without it cerebellar regions stay unassigned.",
    )
    return "anatom" if include else None


def _spec_signature(spec: dict[str, Any]):
    tokens = []
    for key in ("ids_file", "custom_file", "rois_file", "coords_file", "parcel_file", "annotations_file"):
        tokens.append(_file_token(spec.get(key)))
    for key in ("parcel_path", "table_path"):
        tokens.append(_path_token(spec.get(key)))
    masks = spec.get("mask_files")
    tokens.append(tuple(_file_token(m) for m in masks) if masks else None)
    paths = spec.get("mask_paths")
    tokens.append(tuple(_path_token(p) for p in paths) if paths else None)
    return (
        spec.get("source"),
        spec.get("atlas_choice"),
        bool(spec.get("project")),
        spec.get("space"),
        spec.get("cerebellum"),
        spec.get("radius"),
        bool(spec.get("use_radius_column")),
        bool(spec.get("order_confirmed")),
        *tokens,
    )


def _prepare(matrix_inputs: dict[str, Any], spec: dict[str, Any]):
    """Validate everything and build the data behind both views."""
    matrix = matrix_inputs["matrix"]
    source = spec["source"]
    kwargs: dict[str, Any] = dict(
        matrix_type=matrix_inputs["matrix_type"],
        alpha=matrix_inputs["alpha"],
        p_type=matrix_inputs["p_type"],
        inference_unit=matrix_inputs["unit"],
        correction=matrix_inputs["correction"],
        provenance=matrix_inputs.get("provenance"),
    )
    annotations = spec.get("annotations_file")
    if annotations is not None:
        kwargs["annotations"] = _read_table(annotations)
    try:
        if source == _SOURCE_ATLAS_IDS:
            ids_file = spec.get("ids_file")
            if ids_file is None:
                raise ValueError("Provide the ROI IDs file (one ID per line, in matrix order).")
            if spec.get("atlas_choice") == "Custom label CSV":
                atlas_spec = spec.get("custom_file")
                if atlas_spec is None:
                    raise ValueError("Provide the custom label table.")
            else:
                atlas_spec = "bna" if spec["atlas_choice"] == "Brainnetome 246" else "schaefer200"
            kwargs.update(roi_ids=_read_ids(ids_file), atlas=_load_atlas(atlas_spec))
        elif source == _SOURCE_ROI_TABLE:
            if spec.get("rois_file") is None:
                raise ValueError("Provide the ROI table CSV.")
            kwargs.update(rois=_normalise_label_table(_read_table(spec["rois_file"])))
        elif source == _SOURCE_SPHERES:
            if spec.get("coords_file") is None:
                raise ValueError("Provide the coordinates CSV.")
            kwargs.update(coordinates=_read_table(spec["coords_file"], roi_id_as_text=False))
        elif source == _SOURCE_MASKS:
            masks = spec.get("mask_files") or spec.get("mask_paths")
            if not masks:
                raise ValueError("Provide the binary NIfTI mask files.")
            kwargs.update(masks=list(masks))
        else:
            parcel = spec.get("parcel_file") or spec.get("parcel_path")
            if parcel is None:
                raise ValueError("Provide the multilabel parcellation image.")
            table_source = spec.get("table_upload") or spec.get("table_path")
            if spec.get("rois_file") is not None:
                kwargs["rois"] = _normalise_label_table(_read_table(spec["rois_file"]))
            elif table_source is not None:
                table = _normalise_label_table(_read_table(table_source))
                if "roi_name" in table.columns or "label" in table.columns:
                    kwargs["rois"] = table
                elif "roi_id" in table.columns:
                    kwargs["roi_ids"] = [str(v).strip() for v in table["roi_id"]]
                else:
                    raise ValueError("The label table needs a roi_id (or id) column.")
            elif spec.get("ids_file") is not None:
                kwargs["roi_ids"] = _read_ids(spec["ids_file"])
            else:
                raise ValueError("Provide a label table or ROI voxel label IDs for the parcellation.")
            kwargs.update(parcellation=parcel)

        if source != _SOURCE_ATLAS_IDS:
            if spec.get("project"):
                if not spec.get("space"):
                    raise ValueError(
                        "Select the MNI space of the input geometry before projecting to Brainnetome 246."
                    )
                kwargs.update(project_to="bna", space=spec["space"], cerebellum=spec.get("cerebellum"))
            elif source == _SOURCE_SPHERES:
                kwargs.update(project_to="none")
            if source in (_SOURCE_SPHERES, _SOURCE_ROI_TABLE) and spec.get("radius") is not None:
                kwargs.update(radius_mm=spec["radius"])

        uploaded_masks = spec.get("mask_files") or []
        needs_temp = hasattr(spec.get("parcel_file"), "read") or any(
            hasattr(m, "read") for m in uploaded_masks
        )
        if needs_temp:
            with TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                if uploaded_masks:
                    kwargs["masks"] = [_write_uploaded_nifti(m, tmp) for m in uploaded_masks]
                if hasattr(spec.get("parcel_file"), "read"):
                    kwargs["parcellation"] = _write_uploaded_nifti(spec["parcel_file"], tmp)
                return prepare_external_connectogram(matrix, **kwargs)
        return prepare_external_connectogram(matrix, **kwargs)
    except (ValueError, OSError, UnicodeError, KeyError) as exc:
        raise ValueError(str(exc)) from exc


def _read_ids(source) -> list[str]:
    if hasattr(source, "seek"):
        source.seek(0)
        content = source.read()
        text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _load_atlas(atlas_spec):
    from types import SimpleNamespace

    from conninfpy.atlas import AtlasInfo
    from conninfpy.atlas.resources import resolve_builtin_atlas_name

    if isinstance(atlas_spec, str):
        canonical = resolve_builtin_atlas_name(atlas_spec)
        return getattr(AtlasInfo, canonical)()
    if hasattr(atlas_spec, "seek"):
        atlas_spec.seek(0)
    table = pd.read_csv(atlas_spec, dtype=str, keep_default_na=False)
    id_col = "roi_id" if "roi_id" in table else "id"
    if id_col not in table or "name" not in table:
        raise ValueError("atlas table needs roi_id (or id) and name columns")
    table[id_col] = table[id_col].str.strip()
    if table[id_col].duplicated().any() or (table[id_col] == "").any():
        raise ValueError("atlas IDs must be unique and nonempty")
    return SimpleNamespace(label_ids=table[id_col].tolist(), labels=table["name"].tolist())


def _looks_like_bna_ids(ids) -> bool:
    try:
        values = [int(str(v).strip()) for v in ids]
    except (TypeError, ValueError):
        return False
    return bool(values) and all(1 <= v <= 246 for v in values)


def _render_summary(data) -> None:
    """Counts, coverage and warnings that stay visible when details are collapsed."""
    _table, summary = preview_external_connectogram(data)
    atlas_name = "Brainnetome 246 + SUIT cerebellum" if has_cerebellum(data) else "Brainnetome 246"
    mode_text = {
        "custom": "original regions (no Brainnetome mapping)",
        "native": "native Brainnetome 246 regions (exact IDs)",
        "projection": f"projected onto {atlas_name} (approximate)",
    }.get(data.mode, data.mode)
    if data.matrix_type == "pvalue":
        meaning = f"p < {data.alpha:g} ({data.p_type}); unit: {data.inference_unit}; correction: {data.correction}"
    else:
        meaning = f"binary presence only; unit: {data.inference_unit}; correction: {data.correction}"
    st.caption(
        f"**{summary['n_rois']} regions · {summary['n_edges']} selected pairs · "
        f"{summary['n_isolates']} regions without pairs** · {mode_text} · {meaning}"
    )
    if data.mode == "projection":
        placed = int(data.nodes["bna_id"].notna().sum())
        bits = [f"{placed} of {len(data.nodes)} regions placed in {atlas_name}"]
        if "coverage" in data.nodes:
            bits.append(f"mean labelled coverage {float(data.nodes['coverage'].astype(float).mean()):.0%}")
        ambiguous = int(data.nodes["ambiguous"].sum()) if "ambiguous" in data.nodes else 0
        if ambiguous:
            bits.append(f"{ambiguous} ambiguous or unassigned")
        line = " · ".join(bits) + f" · method: {data.projection_method}"
        if ambiguous or placed < len(data.nodes):
            st.warning(line + ". Open the mapping details to see which regions these are.")
        else:
            st.caption(line)
    elif data.mode == "native":
        st.caption(f"{len(data.nodes)} native Brainnetome regions; the empty grey atlas sectors are not part of the input.")
    if data.edges.empty:
        st.info("No pair is selected by this matrix at this threshold, so the views show regions without connections.")


def _embed_html(html: str, height: int, *, alt: str = "Interactive connectogram") -> None:
    """Embed the self-contained document; ``st.iframe`` when the Streamlit build has it."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=int(height), alt=alt)
    else:  # older Streamlit without st.iframe
        st_html(html, height=int(height), scrolling=True)


def _explorer_height(data, *, compact: bool = True) -> int:
    """Initial iframe height: the document then measures its own chrome and the parent
    viewport, sizes the circle to fit one screen and resizes its host frame when it can."""
    return 780 if compact else 860


def _open_explorer_dialog(html: str, height: int) -> None:
    if hasattr(st, "dialog"):

        @st.dialog("Interactive connectogram", width="large")
        def _dialog():
            _embed_html(html, height)

        _dialog()


def _publication_figure(data, *, label_fontsize: float, connected_only: bool):
    """The existing circular matplotlib connectogram: display image, PNG and SVG."""
    from conninfpy.plot.external import PUBLICATION_LAYOUT_VERSION, plot_external_connectogram

    key = (id(data), data.mode, float(label_fontsize), bool(connected_only), PUBLICATION_LAYOUT_VERSION)
    cached = st.session_state.get(_FIGURE_KEY)
    if cached is not None and cached[0] == key:
        return cached[1]
    ax = plot_external_connectogram(data, label_fontsize=label_fontsize, connected_only=connected_only)
    figure = ax.figure
    display, png, svg = io.BytesIO(), io.BytesIO(), io.BytesIO()
    figure.savefig(display, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    figure.savefig(png, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    figure.savefig(svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    result = {"display": display.getvalue(), "png": png.getvalue(), "svg": svg.getvalue()}
    st.session_state[_FIGURE_KEY] = (key, result)
    return result


def _render_views(data, inputs_signature) -> None:
    """One large interactive circle; downloads and the publication figure stay behind controls."""
    html_key = (id(data), inputs_signature, EXPLORER_VERSION)
    cached = st.session_state.get(_HTML_KEY)
    if cached is None or cached[0] != html_key:
        html = build_explorer_html(data)
        st.session_state[_HTML_KEY] = (html_key, html)
    else:
        html = cached[1]
    head = st.columns([0.7, 0.3])
    head[0].markdown("#### Interactive connectogram")
    if hasattr(st, "dialog") and head[1].button("Enlarge", key="vz_explorer_modal", width="stretch"):
        _open_explorer_dialog(html, _explorer_height(data, compact=False))
    _embed_html(html, _explorer_height(data))
    with st.expander("How to read and interact", expanded=False):
        st.markdown(
            "- **Inspect**: hover any sector or label to highlight its pairs and neighbours; click to pin it, and press **Escape** or **Clear** to release.\n"
            "- **Zoom & fullscreen**: use **Zoom +** / **Zoom −** for small adjustments around **Fit circle** (pan stays inside the frame), or **Fullscreen** / **Enlarge** for a full-viewport view.\n"
            "- **Offline file**: download the self-contained **Interactive HTML** below to open or share this exact figure without a server."
        )

    stem = "connectogram"
    with st.expander("Downloads and publication export", expanded=False):
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Interactive HTML",
            html,
            f"{stem}_interactive.html",
            "text/html",
            key="vz_html",
            help="One offline file with the interactive circle; it needs no network and no other file.",
        )
        d2.download_button("Nodes CSV", data.nodes.to_csv(index=False), f"{stem}_nodes.csv", "text/csv", key="vz_nodes")
        d3.download_button("Pairs CSV", data.edges.to_csv(index=False), f"{stem}_edges.csv", "text/csv", key="vz_edges")
        prepare = st.checkbox(
            "Prepare the publication figure (PNG / SVG)",
            key=_keep_visualize_key("vz_prepare_figure"),
            help="The static matplotlib circle is drawn only on request; the interactive circle above is the default view.",
        )
        if prepare:
            c1, c2 = st.columns(2)
            if data.mode in ("native", "projection"):
                size_key = _keep_visualize_key("vz_bna_label_size")
                if size_key in st.session_state:
                    try:
                        cur_size = float(st.session_state[size_key])
                    except (TypeError, ValueError):
                        cur_size = 15.0
                    st.session_state[size_key] = min(16.0, max(14.0, cur_size))
                label_fontsize = c1.slider(
                    "Selected ROI label size (pt)", min_value=14.0, max_value=16.0, value=15.0, step=0.5,
                    key=size_key,
                    help="Size in points of the selected ROI labels in the PNG and SVG figure; the gyrus and lobe rings follow it.",
                )
            else:
                size_key = _keep_visualize_key("vz_label_size")
                if size_key in st.session_state:
                    try:
                        cur_size = float(st.session_state[size_key])
                    except (TypeError, ValueError):
                        cur_size = 8.0
                    st.session_state[size_key] = min(16.0, max(4.0, cur_size))
                label_fontsize = c1.slider(
                    "Label size (pt)", min_value=4.0, max_value=16.0, value=8.0, step=0.5,
                    key=size_key,
                    help="Label size in points in the PNG and SVG figure.",
                )
            connected_only = c2.checkbox(
                "Connected regions only",
                key=_keep_visualize_key("vz_connected_only"),
                help="Leaves regions without a selected pair out of the exported figure. The exported tables always keep every region.",
            )
            figure = _publication_figure(data, label_fontsize=label_fontsize, connected_only=connected_only)
            st.image(figure["display"], width="stretch")
            p1, p2 = st.columns(2)
            p1.download_button("PNG", figure["png"], f"{stem}.png", "image/png", key="vz_png")
            p2.download_button("SVG", figure["svg"], f"{stem}.svg", "image/svg+xml", key="vz_svg")

    with st.expander("Mapping details (region order, labels, coverage)", expanded=False):
        table, _summary = preview_external_connectogram(data)
        st.dataframe(table, width="stretch", hide_index=True)


def _handoff_inputs(handoff: dict[str, Any]):
    """Region inputs that come with an Analyze result."""
    return {
        "source": _SOURCE_ATLAS_IDS if handoff.get("native") else _SOURCE_ROI_TABLE,
        "atlas_choice": "Brainnetome 246",
        "project": False,
        "space": None,
        "radius": None,
        "ids_file": None,
        "custom_file": None,
        "rois_file": None,
        "coords_file": None,
        "parcel_file": None,
        "mask_files": None,
        "mask_paths": None,
        "parcel_path": None,
        "table_path": None,
        "folder": None,
        "way": None,
        "_handoff_roi_ids": handoff["roi_ids"],
        "_handoff_roi_labels": handoff["roi_labels"],
        "_handoff_native": bool(handoff.get("native")),
        "signature": ("handoff", handoff["id"]),
    }


def _prepare_handoff(matrix_inputs: dict[str, Any], handoff: dict[str, Any]):
    kwargs: dict[str, Any] = dict(
        matrix_type="pvalue",
        alpha=matrix_inputs["alpha"],
        p_type="adjusted",
        inference_unit=matrix_inputs["unit"],
        correction=matrix_inputs["correction"],
        provenance=matrix_inputs.get("provenance"),
    )
    if handoff.get("native"):
        from conninfpy.atlas import AtlasInfo

        return prepare_external_connectogram(
            matrix_inputs["matrix"], roi_ids=handoff["roi_ids"], atlas=AtlasInfo.bna_246(), **kwargs
        )
    table = pd.DataFrame({"roi_id": handoff["roi_ids"], "roi_name": handoff["roi_labels"]})
    for column, values in (handoff.get("extra_columns") or {}).items():
        table[column] = values
    return prepare_external_connectogram(matrix_inputs["matrix"], rois=table, **kwargs)


def _visualize_context_pieces(handoff: dict[str, Any]) -> list[str]:
    from conninfpy.app.utils.workspace import dataset_summary

    info = dataset_summary() or {}
    pieces = [str(info.get("name") or "Analysis")]
    atlas = info.get("atlas")
    if atlas not in (None, "", "—", "Dataset metadata"):
        pieces.append(str(atlas))
    method = str((handoff.get("provenance") or {}).get("method") or "")
    if method:
        pieces.append(method)
    return pieces


def _render_handoff_header(handoff: dict[str, Any]) -> None:
    pieces = _visualize_context_pieces(handoff)
    context_html = ""
    if pieces:
        context_html = '<div class="analysis-context">' + "".join(
            f"<span>{escape(piece)}</span>" for piece in pieces
        ) + "</div>"
    cols = st.columns([0.82, 0.18], vertical_alignment="center")
    with cols[0]:
        st.markdown(
            '<div class="step-page-head"><h2>Visualize</h2>' + context_html + "</div>",
            unsafe_allow_html=True,
        )
    with cols[1]:
        if st.button("Fullscreen", key="vz_fullscreen", width="stretch"):
            st.session_state["vz_fullscreen_requested"] = True
            st.rerun()


def _reset_handoff_filters(handoff: dict[str, Any]) -> None:
    tails = list(handoff["tails"])
    st.session_state["vz_handoff_source"] = "Analysis result"
    st.session_state["vz_handoff_contrast"] = str((handoff.get("provenance") or {}).get("contrast") or "result")
    st.session_state["vz_handoff_tail"] = tails[0] if tails else "positive"
    st.session_state["vz_handoff_alpha"] = float(handoff["alpha"])
    st.session_state["vz_handoff_network"] = "All networks"
    st.session_state["vz_handoff_connected_only"] = True
    st.session_state["vz_handoff_label_mode"] = "Compact"
    st.session_state["vz_handoff_label_size"] = 11.0
    st.session_state["vz_handoff_prepare_figure"] = False


def _filter_handoff_display_data(data, network: str, connected_only: bool):
    nodes = data.nodes.copy()
    edges = data.edges.copy()
    if network and network != "All networks" and "network" in nodes.columns:
        net_by_id = dict(zip(nodes["id"].astype(str), nodes["network"].astype(str), strict=False))
        mask = (
            edges["roi_i"].astype(str).map(net_by_id).eq(network)
            & edges["roi_j"].astype(str).map(net_by_id).eq(network)
        )
        edges = edges[mask].reset_index(drop=True)
    if connected_only and not edges.empty:
        connected = set(edges["roi_i"].astype(str)) | set(edges["roi_j"].astype(str))
        nodes = nodes[nodes["id"].astype(str).isin(connected)].reset_index(drop=True)
    return replace(data, nodes=nodes, edges=edges)


def _render_handoff_filters(handoff: dict[str, Any], network_options: list[str]):
    source = st.selectbox(
        "Source",
        ["Analysis result", "My files"],
        key=_keep_visualize_key("vz_handoff_source"),
        help="Analysis result uses the finished Analyze run; My files opens the local upload workspace.",
    )
    if source != "Analysis result":
        st.session_state.pop(_HANDOFF_KEY, None)
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop(_SIGNATURE_KEY, None)
        st.session_state.pop(_HTML_KEY, None)
        st.session_state.pop(_FIGURE_KEY, None)
        st.rerun()
    contrast_label = str((handoff.get("provenance") or {}).get("contrast") or "result")
    st.selectbox(
        "Contrast",
        [contrast_label],
        key=_keep_visualize_key("vz_handoff_contrast"),
        help="The completed run's contrast; it is fixed by the analysis provenance.",
    )
    tails = handoff["tails"]
    two_sided = (handoff.get("provenance") or {}).get("tail_policy") == "two-sided"
    tail_label = "Direction filter (two-sided family)" if two_sided else "Tail of the analysis result"
    tail = st.selectbox(
        tail_label,
        list(tails),
        key=_keep_visualize_key("vz_handoff_tail"),
        help=(
            "This two-sided run tested both directions jointly under one α. Each direction keeps its own corrected "
            "p-values from the run; switching direction does not change the family."
            if two_sided
            else "Each direction is its own family of tests in this run."
        ),
    )
    alpha = float(
        st.number_input(
            "Adjusted p threshold",
            min_value=0.000001,
            max_value=1.0,
            value=float(handoff["alpha"]),
            format="%.4g",
            key=_keep_visualize_key("vz_handoff_alpha"),
            help=(
                f"The run's α was {handoff['alpha']:g} and applied jointly to both directions. Changing it here "
                "only selects pairs for drawing; it does not recompute the family."
                if two_sided
                else f"The run's α was {handoff['alpha']:g}. Changing it here only selects pairs for drawing."
            ) + " Visualize uses strict p < display threshold and excludes equality; Results uses p ≤ run α.",
        )
    )
    network = st.selectbox(
        "Network",
        ["All networks", *network_options],
        key=_keep_visualize_key("vz_handoff_network"),
        help="Restrict the drawn pairs to one atlas network (both endpoints in that network).",
    )
    connected_only = st.checkbox(
        "Connected only",
        value=True,
        key=_keep_visualize_key("vz_handoff_connected_only"),
        help="Show only regions with at least one selected pair in the connectogram.",
    )
    with st.expander("Run and direction details", expanded=False):
        if two_sided:
            st.caption(
                f"From Analyze: {contrast_label} · {(handoff.get('provenance') or {}).get('method', '')} · "
                f"two-sided family (joint α = {handoff['alpha']:g}); showing the {tail} direction. "
                "Corrected p-values as computed by the run."
            )
            upper = np.triu(np.ones(np.asarray(tails[tail]).shape, dtype=bool), 1)
            counts = {
                name: int(np.count_nonzero(np.asarray(values, dtype=float)[upper] < alpha))
                for name, values in tails.items()
            }
            st.caption(
                f"Both directions are in this two-sided run: pairs with corrected p < {alpha:g} are "
                f"positive {counts.get('positive', 0)} and negative {counts.get('negative', 0)}. "
                "The circle has one p-value channel per pair, so it draws one direction at a time; "
                "use the direction filter above. The two directions are not reinterpreted as one-sided families."
            )
        else:
            st.caption(
                f"From Analyze: {contrast_label} · {(handoff.get('provenance') or {}).get('method', '')} · "
                f"{tail} tail. Corrected p-values as computed by the run."
            )
        st.caption("Display only: strict p < threshold; equality is excluded. Results detection uses p ≤ run α.")
    with st.expander("Labels and appearance", expanded=False):
        label_mode = st.selectbox(
            "Region labels",
            ["Compact", "Original", "ROI ID", "None"],
            key=_keep_visualize_key("vz_handoff_label_mode"),
            help="Hover or search still shows the full region identity when labels are shortened or hidden.",
        )
        label_size = float(
            st.slider(
                "Label size (pt)",
                min_value=9.0,
                max_value=20.0,
                value=11.0,
                step=0.5,
                key=_keep_visualize_key("vz_handoff_label_size"),
            )
        )
        prepare_figure = st.checkbox(
            "Prepare publication figure (PNG / SVG)",
            key=_keep_visualize_key("vz_handoff_prepare_figure"),
        )
        appearance_slot = st.empty()
    st.button(
        "Reset filters",
        key="vz_reset_filters",
        width="stretch",
        on_click=_reset_handoff_filters,
        args=(handoff,),
    )
    download_slot = st.empty()
    matrix = np.asarray(tails[tail], dtype=float)
    matrix_inputs = {
        "matrix": matrix,
        "matrix_type": "pvalue",
        "alpha": alpha,
        "p_type": "adjusted",
        "unit": handoff["inference_unit"],
        "correction": handoff["correction"],
        "provenance": dict(handoff["provenance"], tail=tail),
        "signature": ("handoff", handoff["id"], tail, float(alpha)),
        "detection": detect_matrix_kind(matrix),
    }
    return matrix_inputs, {
        "tail": tail, "alpha": alpha, "network": network, "connected_only": bool(connected_only),
        "label_mode": {"Compact": "compact", "Original": "original", "ROI ID": "roi_id", "None": "none"}[label_mode],
        "label_size": label_size, "prepare_figure": bool(prepare_figure),
    }, download_slot, appearance_slot


def _build_handoff_html(data, *, label_size: float, label_mode: str) -> str:
    html = build_explorer_html(data, label_size=label_size, label_mode=label_mode)
    viewport_original = """  if (!h) h = num(window.innerHeight) || num(document.documentElement.clientHeight);
  return h;
}"""
    viewport_fitted = """  if (!h) h = num(window.innerHeight) || num(document.documentElement.clientHeight);
  try {
    var hostFrame = window.frameElement;
    if (window !== window.top && hostFrame && !hostFrame.closest('[role="dialog"], [data-testid="stDialog"]')) {
      var hostRect = hostFrame.getBoundingClientRect();
      var minHeight = window.parent.innerHeight <= 800 ? 280 : 380;
      h = Math.max(minHeight, h - Math.max(0, hostRect.top) - 16);
    }
  } catch (e3) {}
  return h;
}"""
    if viewport_original not in html:
        raise RuntimeError("The explorer viewport hook is unavailable")
    html = html.replace(viewport_original, viewport_fitted, 1)
    embedded_only = """<script>
if (window !== window.top) {
  ["f-net", "connected", "size", "label-mode", "theme"].forEach(function (id) {
    var control = document.getElementById(id);
    if (control && control.closest("label")) control.closest("label").style.display = "none";
  });
  var compactStyle = document.createElement("style");
  compactStyle.textContent = "#controls{gap:4px 8px;margin-bottom:3px}#info{display:none}#legend{margin-bottom:1px}#fs{display:none}details#about{display:none}@media(max-width:700px){#controls{gap:3px 5px}#controls input[type=search]{min-width:80px;width:80px}#legend{display:none}}";
  document.head.appendChild(compactStyle);
}
</script>"""
    return html.replace("</body>", embedded_only + "\n</body>")


def _render_handoff_desktop(handoff: dict[str, Any]) -> None:
    _render_handoff_header(handoff)
    network_values = (handoff.get("extra_columns") or {}).get("network") or []
    network_options = sorted({str(v) for v in network_values if str(v)})
    left, right = st.columns([0.28, 0.72], gap="large")
    with left:
        matrix_inputs, filters, download_slot, appearance_slot = _render_handoff_filters(handoff, network_options)
    if matrix_inputs is None:
        return
    spec = _handoff_inputs(handoff)
    signature = (matrix_inputs["signature"], spec["signature"])
    if st.session_state.get(_SIGNATURE_KEY) != signature:
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop(_FIGURE_KEY, None)
        st.session_state.pop(_HTML_KEY, None)
        st.session_state[_SIGNATURE_KEY] = signature
        try:
            st.session_state[_RESULT_KEY] = _prepare_handoff(matrix_inputs, handoff)
        except (ValueError, OSError) as exc:
            st.error(f"The analysis result cannot be shown: {exc}")
            return
    data = st.session_state[_RESULT_KEY]
    display_data = _filter_handoff_display_data(data, filters["network"], filters["connected_only"])
    html_key = (
        id(data), signature, filters["network"], bool(filters["connected_only"]),
        filters["label_mode"], float(filters["label_size"]), EXPLORER_VERSION,
    )
    cached = st.session_state.get(_HTML_KEY)
    if cached is None or cached[0] != html_key:
        html = _build_handoff_html(
            display_data,
            label_size=float(filters["label_size"]),
            label_mode=filters["label_mode"],
        )
        st.session_state[_HTML_KEY] = (html_key, html)
    else:
        html = cached[1]
    if st.session_state.pop("vz_fullscreen_requested", False):
        _open_explorer_dialog(html, _explorer_height(display_data, compact=False))
    with right:
        head = st.columns([0.72, 0.28], vertical_alignment="center")
        with head[0]:
            st.markdown(f"#### {len(display_data.edges)} selected edges")
        with head[1]:
            st.markdown('<span class="da-badge ok">Analysis result</span>', unsafe_allow_html=True)
        if display_data.edges.empty:
            st.info("No pair is selected at this display threshold; regions are shown without connections.")
        _embed_html(html, _explorer_height(display_data), alt=f"Connectogram with {len(display_data.edges)} selected edges")
    with download_slot.container():
        st.download_button(
            "Interactive HTML ↓",
            html,
            "connectogram_interactive.html",
            "text/html",
            key="vz_handoff_html",
            help="One offline file with the interactive circle; it needs no network and no other file.",
        )
    with appearance_slot.container():
        d1, d2 = st.columns(2)
        d1.download_button(
            "Nodes CSV", data.nodes.to_csv(index=False), "connectogram_nodes.csv", "text/csv",
            key="vz_handoff_nodes",
        )
        d2.download_button(
            "Pairs CSV", data.edges.to_csv(index=False), "connectogram_pairs.csv", "text/csv",
            key="vz_handoff_edges",
        )
        if filters["prepare_figure"]:
            figure = _publication_figure(
                data,
                label_fontsize=float(filters["label_size"]),
                connected_only=bool(filters["connected_only"]),
            )
            st.image(figure["display"], width="stretch")
            p1, p2 = st.columns(2)
            p1.download_button(
                "PNG", figure["png"], "connectogram.png", "image/png",
                key="vz_handoff_png",
            )
            p2.download_button(
                "SVG", figure["svg"], "connectogram.svg", "image/svg+xml",
                key="vz_handoff_svg",
            )


def render_visualize_workspace() -> None:
    """Render the Visualize workspace (matrix, regions, two linked views, exports)."""
    public = is_public_mode()
    handoff = st.session_state.get(_HANDOFF_KEY)
    if handoff is not None:
        if st.session_state.get("_visualize_handoff_rendered_id") != handoff["id"]:
            _reset_handoff_filters(handoff)
            st.session_state["_visualize_handoff_rendered_id"] = handoff["id"]
        _render_handoff_desktop(handoff)
        return
    st.markdown("### Visualize")
    st.caption(
        "Draw connectograms from a supplied matrix or a finished Analyze result; "
        "no statistics are recomputed here. Switch to Analyze for datasets, atlases and inference."
    )
    if public:
        st.info(
            "External uploads are disabled in public mode. Run ConnInfPy locally (`conninfpy app`) to draw "
            "connectograms from your own files, or open an Analyze result in Visualize."
        )
        return

    left, right = st.columns(2)
    with left:
        matrix_inputs = _render_matrix_panel(handoff)
    with right:
        spec = _handoff_inputs(handoff) if handoff is not None else _render_regions_panel(public)

    if matrix_inputs is None:
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop(_SIGNATURE_KEY, None)
        return
    if handoff is None and spec.get("pending"):
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop(_SIGNATURE_KEY, None)
        st.info(spec["pending"])
        return
    if handoff is None and spec.get("awaiting"):
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop(_SIGNATURE_KEY, None)
        return

    if handoff is not None:
        signature = (matrix_inputs["signature"], spec["signature"])
        if st.session_state.get(_SIGNATURE_KEY) != signature:
            st.session_state.pop(_RESULT_KEY, None)
            st.session_state.pop(_FIGURE_KEY, None)
            st.session_state.pop(_HTML_KEY, None)
            st.session_state[_SIGNATURE_KEY] = signature
            try:
                st.session_state[_RESULT_KEY] = _prepare_handoff(matrix_inputs, handoff)
            except (ValueError, OSError) as exc:
                st.error(f"The analysis result cannot be shown: {exc}")
                return
        data = st.session_state[_RESULT_KEY]
        _render_summary(data)
        _render_views(data, signature)
        return

    signature = (matrix_inputs["signature"], _spec_signature(spec))
    if st.session_state.get(_SIGNATURE_KEY) != signature:
        # Inputs changed: drop everything derived from the previous inputs.
        st.session_state.pop(_RESULT_KEY, None)
        st.session_state.pop(_FIGURE_KEY, None)
        st.session_state.pop(_HTML_KEY, None)
        st.session_state[_SIGNATURE_KEY] = signature
        try:
            data = _prepare(matrix_inputs, spec)
        except (ValueError, OSError, UnicodeError) as exc:
            st.error(str(exc))
            return
        st.session_state[_RESULT_KEY] = data
    data = st.session_state.get(_RESULT_KEY)
    if data is None:
        return
    _render_summary(data)
    _render_views(data, signature)
