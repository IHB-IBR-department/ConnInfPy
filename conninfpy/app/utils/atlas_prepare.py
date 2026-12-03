"""In-app preparation of the third-party Brainnetome (BNA-246) atlas cache.

Mirrors ``conninfpy download-atlases`` without a CLI: direct downloads, the
manual CAS Cloud Box intake (folder or uploads), and the verified derivation
of ``bna246.csv`` / ``bna246_hierarchy.csv``.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from conninfpy.atlas.download import LICENSE_NOTICE, _download_bna, _download_suit
from conninfpy.atlas.resources import (
    atlas_cache_dir,
    atlas_resource_available,
    brainnetome_data_dir,
    bundled_path,
)

_CONSENT_KEY = "atlas_license_accepted"


def _bna_manifest() -> dict[str, Any]:
    return json.loads(bundled_path("brainnetome_external.json").read_text(encoding="utf-8"))


def _bna_file_status() -> dict[str, str]:
    """Cache status ('ok' / 'missing') for every Brainnetome atlas file."""
    manifest = _bna_manifest()
    dest = atlas_cache_dir()
    status: dict[str, str] = {}
    for fname in manifest["atlas_files"]:
        status[fname] = "ok" if atlas_resource_available(fname) else "missing"
    for relname in manifest.get("resources", {}):
        if not relname.startswith("sources/"):
            continue
        found = (
            (dest / relname).is_file()
            or (dest / Path(relname).name).is_file()
            or (brainnetome_data_dir() / relname).is_file()
        )
        status[relname] = "ok" if found else "missing"
    return status


def _manual_bna_files() -> list[tuple[str, Optional[str]]]:
    """Files that cannot be fetched programmatically, with their share-page URLs."""
    manifest = _bna_manifest()
    out: list[tuple[str, Optional[str]]] = []
    for fname, meta in manifest["atlas_files"].items():
        if meta.get("download_method") == "manual_share_page":
            out.append((fname, meta.get("url")))
    for relname in sorted(manifest.get("resources", {})):
        if relname.startswith("sources/"):
            out.append((relname, None))
    return out


def _save_manual_uploads(uploaded_files: list[Any]) -> Path:
    """Write uploaded Brainnetome files to a flat temp folder (``--from-dir`` layout)."""
    upload_dir = Path(tempfile.mkdtemp(prefix="conninfpy_bna_"))
    for f in uploaded_files:
        dest = upload_dir / Path(f.name).name
        dest.write_bytes(f.getvalue())
    return upload_dir


def _run_bna_prepare(from_dir: Optional[Path]) -> None:
    """Run the BNA download/derivation driver and store the per-file result."""
    try:
        with st.spinner("Preparing the BNA-246 atlas cache..."):
            results = _download_bna(atlas_cache_dir(), from_dir=from_dir, force=False)
        st.session_state["atlas_prepare_result"] = dict(results)
        st.session_state["atlas_prepare_error"] = None
    except ImportError as exc:
        st.session_state["atlas_prepare_result"] = None
        st.session_state["atlas_prepare_error"] = (
            f"{exc} — deriving the BNA tables needs `openpyxl` (`pip install openpyxl`)."
        )
    except Exception as exc:  # SHA mismatches, network errors, bad uploads
        st.session_state["atlas_prepare_result"] = None
        st.session_state["atlas_prepare_error"] = str(exc)


def _render_last_run() -> None:
    result = st.session_state.get("atlas_prepare_result")
    error = st.session_state.get("atlas_prepare_error")
    if error:
        st.error(f"Preparation failed: {error}")
    if result:
        st.markdown("**Last run**")
        st.table([{"File": fname, "Result": state} for fname, state in result.items()])
        st.caption(
            "Statuses: `cached` (already verified), `downloaded`, `copied` (from your folder/uploads), "
            "`derived` (rebuilt from verified inputs), `manual (...)` (needs a browser download)."
        )
        if all(v.startswith(("cached", "downloaded", "copied", "derived")) for v in result.values()):
            st.success("BNA-246 is ready — it appears in the reference parcellation list.")


def render_atlas_prepare_ui() -> None:
    """Sidebar section for preparing the BNA-246 atlas cache (local mode only)."""
    from conninfpy.app.utils.helpers import is_public_mode

    if is_public_mode():
        st.sidebar.caption(
            "BNA-246 becomes available after `conninfpy download-atlases` populates the "
            "atlas cache on the server."
        )
        return

    status = _bna_file_status()
    with st.sidebar.expander("Prepare BNA-246 atlas", expanded=not all(v == "ok" for v in status.values())):
        from conninfpy.app.utils.helpers import render_help

        render_help("atlas_preparation")
        st.markdown("**Cache status**")
        st.table([{"File": fname, "Status": "✓ present" if state == "ok" else "missing"}
                  for fname, state in status.items()])
        st.caption(
            f"Cache directory: `{atlas_cache_dir()}` (override with the "
            "`CONNINFPY_ATLAS_DIR` environment variable)."
        )
        if all(v == "ok" for v in status.values()):
            st.success("BNA-246 is prepared; the reference parcellation list includes it.")
            return

        manual = [(fname, url) for fname, url in _manual_bna_files() if status.get(fname) != "ok"]
        if manual:
            st.markdown("**Manual download required**")
            st.caption(
                "These files are hosted on CAS Cloud Box share pages "
                "(https://atlas.brainnetome.org/download.html) that need a browser. "
                "Download them, then provide the folder or upload the files below; "
                "`bna246.csv` / `bna246_hierarchy.csv` are rebuilt and SHA-256-verified "
                "automatically."
            )
            for fname, url in manual:
                st.markdown(f"- `{fname}`" + (f" — {url}" if url else ""))

        if importlib.util.find_spec("openpyxl") is None:
            st.caption("Deriving the BNA tables additionally needs `openpyxl` (`pip install openpyxl`).")

        accepted = st.checkbox(
            "I accept the third-party atlas licence terms",
            value=False,
            key=_CONSENT_KEY,
            help="Brainnetome: non-commercial research use with attribution and share-alike; "
                 "SUIT: CC BY 4.0. The full notice is in the expander below.",
        )
        with st.expander("View licence notice"):
            st.text(LICENSE_NOTICE)

        from conninfpy.app.utils.ui_state import persistent_key

        from_dir_input = st.text_input(
            "Folder with downloaded Brainnetome files",
            value="",
            placeholder="C:/Downloads/brainnetome",
            key=persistent_key("bna_from_dir", scope="atlas"),
        )
        uploaded = st.file_uploader(
            "…or upload the manual files",
            accept_multiple_files=True,
            key="bna_manual_upload",
            help="Accepts: " + ", ".join(fname for fname, _ in _manual_bna_files()),
        )

        download_col, local_col = st.columns(2)
        if download_col.button(
            "Fetch available files",
            key="btn_bna_download",
            disabled=not accepted,
            use_container_width=True,
            help="Downloads the BrainMap profiles directly; reports the manual files and "
                 "derives the tables when their inputs are present.",
        ):
            _run_bna_prepare(None)
        if local_col.button(
            "Use folder / uploads",
            key="btn_bna_from_local",
            disabled=not accepted,
            use_container_width=True,
            help="Verifies and copies the manual files from the folder or the uploads, "
                 "then derives the tables.",
        ):
            if uploaded:
                _run_bna_prepare(_save_manual_uploads(uploaded))
            elif from_dir_input.strip():
                p = Path(from_dir_input.strip()).expanduser()
                if p.is_dir():
                    _run_bna_prepare(p)
                else:
                    st.session_state["atlas_prepare_error"] = f"Folder not found: {p}"
                    st.session_state["atlas_prepare_result"] = None
            else:
                st.session_state["atlas_prepare_error"] = (
                    "Provide a folder or upload the manual files first."
                )
                st.session_state["atlas_prepare_result"] = None

        if st.button(
            "Also download the SUIT cerebellar atlas",
            key="btn_suit_download",
            disabled=not accepted,
            help="Direct download (CC BY 4.0); used by the annotation step.",
        ):
            try:
                with st.spinner("Downloading the SUIT atlas..."):
                    suit_result = _download_suit(atlas_cache_dir())
                st.session_state["atlas_prepare_result"] = {
                    **(st.session_state.get("atlas_prepare_result") or {}),
                    **suit_result,
                }
                st.session_state["atlas_prepare_error"] = None
            except Exception as exc:
                st.session_state["atlas_prepare_error"] = str(exc)
                st.session_state["atlas_prepare_result"] = None

        _render_last_run()
