"""Download, verify and reproducibly derive third-party Brainnetome/SUIT atlas caches.

ConnInfPy's code and Schaefer 2018 tables are MIT-licensed. The Brainnetome
(BNA-246) and DiedrichsenLab SUIT cerebellar atlases are third-party datasets
with separate licences and are not bundled in the repository or wheel.

The derived tables ``bna246.csv`` and ``bna246_hierarchy.csv`` are rebuilt
byte-for-byte from the official Brainnetome originals (SHA-256-verified against
``conninfpy/atlas_data/brainnetome_external.json``):

* ``bna246.csv`` — region names from ``BN_Atlas_246_LUT.txt``, seven-lobe
  grouping from ``BNA_subregions.xlsx`` (Fan et al. 2016, Table 1), and
  voxel-mass centroids of ``BN_Atlas_246_1mm.nii.gz`` in MNI mm (2 decimals,
  fixed ``%.2f`` formatting, CRLF line endings — the published byte layout).
* ``bna246_hierarchy.csv`` — the same Table 1 plus the official
  ``subregion_func_network_Yeo_updated.csv`` Yeo 7/17 mapping, merged onto
  ``bna246.csv`` with cross-source consistency checks (LF line endings).

Usage (package CLI; ``scripts/download_atlases.py`` is a compatible wrapper):
    conninfpy download-atlases --accept-licenses
    conninfpy download-atlases --atlas suit --accept-licenses
    conninfpy download-atlases --atlas bna --from-dir ~/Downloads/bna --accept-licenses
    conninfpy download-atlases --verify-only
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
from importlib.resources import files
import json
import re
import shlex
import shutil
import sys
import tempfile
from urllib.parse import urlparse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from conninfpy.atlas.resources import (
    atlas_cache_dir,
    atlas_resource_path,
    brainnetome_data_dir,
    bundled_path,
    verify_brainnetome_resource,
    USER_AGENT,
)

LICENSE_NOTICE = """
Third-Party Atlas Licences & Attribution Terms
==============================================
1. Brainnetome Atlas (BNA-246) & BrainMap behavioral decoding profiles:
   - Source: https://atlas.brainnetome.org/download.html
   - Terms: Non-commercial research use only, with proper attribution and
     share-alike (see conninfpy/atlas_data/NOTICE_BRAINNETOME.txt).
   - Cite: Fan et al. (2016) Cerebral Cortex 26(8):3508-3526;
     Laird et al. (2005, 2011) for BrainMap profiles.

2. DiedrichsenLab SUIT cerebellar atlases (v1.2):
   - Source: https://github.com/DiedrichsenLab/cerebellar_atlases/releases/tag/v1.2
   - Terms: Creative Commons Attribution 4.0 International (CC BY 4.0).
   - Cite: Diedrichsen et al. (2009), Buckner et al. (2011),
     Nettekoven et al. (2024).
""".strip()

_SCHAEFER_MIT_NOTICE = """Copyright (c) 2016 Computational Brain Imaging Group (CBIG)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def _license_notice(atlas: str) -> str:
    bna, _, suit = LICENSE_NOTICE.partition("\n2. ")
    if atlas == "bna":
        return bna
    if atlas == "suit":
        return "Third-Party Atlas Licences & Attribution Terms\n\n2. " + suit
    if atlas == "demo":
        return (bna + "\n\n3. CC200 label image:\n"
                "   - Source: https://preprocessed-connectomes-project.org/abide/\n"
                "   - CC BY-NC-SA, version unspecified (project owner confirmation).\n"
                "   - ABIDE data separately: CC BY-NC-SA, version unspecified (owner confirmation).\n"
                "   - CC parcellation source code: GNU GPL v3 (owner confirmation),\n"
                "     https://www.gnu.org/licenses/gpl-3.0.html; not distributed here.\n"
                "   - The expected checksum is a local reference, not a provider checksum.\n\n"
                "4. Bundled Schaefer-200 metadata table:\n"
                "   - MIT; see ConnInfPy NOTICE for attribution and full terms.\n"
                "   - Cite: Schaefer et al. (2018), doi:10.1093/cercor/bhx179.\n"
                "   - The table is not a spatial atlas image.")
    return LICENSE_NOTICE

# Hierarchy cross-check constants (Fan et al. 2016, Table 1; Yeo 2011 networks).
_STRUCTURE = {"Amyg": "amygdala", "Hipp": "hippocampus", "BG": "basal_ganglia", "Tha": "thalamus"}
_YEO7 = {1: "Visual", 2: "Somatomotor", 3: "Dorsal Attention", 4: "Ventral Attention",
         5: "Limbic", 6: "Frontoparietal", 7: "Default"}
_YEO17 = {1: "Visual peripheral", 2: "Visual central", 3: "Somato-motor A", 4: "Somato-motor B",
          5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Ventral attention", 8: "Salience",
          9: "Limbic-1", 10: "Limbic-2", 11: "Control C", 12: "Control A", 13: "Control B",
          14: "Default D (Auditory)", 15: "Default C", 16: "Default A", 17: "Default B"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bundled_table_sha256(path: Path) -> str:
    """Hash the text table in its canonical LF form across checkout settings."""
    return _sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def _deterministic_gzip(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _write_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


def _bna_manifest() -> dict:
    return json.loads(bundled_path("brainnetome_external.json").read_text(encoding="utf-8"))


def _demo_manifest() -> dict:
    return json.loads(bundled_path("demo_resources.json").read_text(encoding="utf-8"))


def _write_provenance(dest_dir: Path, atlas: str) -> None:
    """Record provenance for the selected resources, including bundled tables."""
    entries: Dict[str, Any] = {}
    if atlas in ("all", "bna", "demo"):
        bna = _bna_manifest()
        for name, meta in bna["atlas_files"].items():
            entries[name] = {
                "kind": meta.get("download_method"), "version": bna.get("reference_set"),
                "source_url": meta.get("url") or meta.get("source_page") or bna.get("source_url"),
                "sha256": meta["sha256"], "terms": meta.get("license"),
                "citation": "Fan et al. (2016), doi:10.1093/cercor/bhw157; BrainMap profiles: Laird et al. (2005), doi:10.1385/NI:3:1:065; Laird et al. (2011), doi:10.1186/1756-0500-4-349",
                "checksum_origin": "Local reference hashes, not provider-published checksums",
            }
    if atlas in ("all", "suit"):
        suit = json.loads(bundled_path("cerebellar_atlases_provenance.json").read_text(encoding="utf-8"))["atlas_set"]
        for name, meta in suit["files"].items():
            entries[name] = {"kind": "external", "version": suit.get("tag"),
                             "source_url": meta["upstream_url"], "sha256": meta["packaged_sha256"],
                             "terms": suit.get("license_declared_upstream"), "citation": suit.get("citation"),
                             "terms_url": suit.get("release_url", "https://github.com/DiedrichsenLab/cerebellar_atlases"),
                             "upstream_sha256": meta.get("upstream_sha256"),
                             "checksum_origin": "Packaged checksum after deterministic transformation; upstream checksum is listed separately."}
    if atlas == "demo":
        demo = _demo_manifest()
        for name in ("cc200_roi_atlas.nii.gz", "schaefer200_yeo7.csv"):
            entries[name] = demo[name]
    payload = {"schema_version": 1, "selection": atlas, "resources": entries}
    _write_atomic(dest_dir / f"atlas_provenance_{atlas}.json", (json.dumps(payload, indent=2) + "\n").encode())
    lines = [f"Atlas terms and attribution — {atlas}", "", _license_notice(atlas), "",
             "The entries below describe selected resources and expected checksums; they do not prove installation.",
             "Verify source terms and redistribution permissions for each resource before sharing.", ""]
    for name, metadata in entries.items():
        lines.append(name)
        for key in ("kind", "version", "source_url", "preprocessed_source_url", "terms", "terms_url",
                    "parcellation_source_code_terms", "citation", "sha256", "upstream_sha256", "checksum_origin"):
            value = metadata.get(key)
            if value is not None:
                lines.append(f"  {key}: {value}")
        lines.append("")
    if atlas in ("all", "bna", "demo"):
        notice = files("conninfpy.atlas_data").joinpath("NOTICE_BRAINNETOME.txt").read_text(encoding="utf-8")
        lines.extend(["Brainnetome notice distributed with ConnInfPy:", notice, ""])
    if atlas == "demo":
        lines.extend(["Schaefer table — original CBIG MIT notice:", _SCHAEFER_MIT_NOTICE, ""])
    _write_atomic(dest_dir / f"atlas_terms_{atlas}.txt", ("\n".join(lines) + "\n").encode("utf-8"))


class _HTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> Any:
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("CC200 source redirected to a non-HTTPS URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_cc200(url: str, temp_dir: Path) -> Path:
    """Fetch an explicitly supplied HTTPS source into a temporary file."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("CC200 source must be an HTTPS URL")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    target = temp_dir / "cc200-download"
    opener = urllib.request.build_opener(_HTTPSRedirectHandler())
    with opener.open(request, timeout=60) as response:
        final_url = urlparse(response.geturl())
        if final_url.scheme != "https" or not final_url.netloc:
            raise ValueError("CC200 source redirected to a non-HTTPS URL")
        with target.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    return target


def _prepare_cc200(dest_dir: Path, *, from_dir: Optional[Path], force: bool,
                   url: Optional[str] = None) -> Dict[str, str]:
    name = "cc200_roi_atlas.nii.gz"
    meta = _demo_manifest()[name]
    target = dest_dir / name
    if target.is_file() and not force and _sha256_file(target) == meta["sha256"]:
        return {name: "cached"}
    candidate = from_dir / name if from_dir else None
    if candidate is not None and candidate.is_file():
        if _sha256_file(candidate) != meta["sha256"]:
            raise ValueError(f"{candidate}: SHA-256 mismatch (expected {meta['sha256']})")
        _write_atomic(target, candidate.read_bytes())
        return {name: "copied"}
    if url is not None:
        with tempfile.TemporaryDirectory(prefix="conninfpy-cc200-") as temp_dir:
            fetched = _fetch_cc200(url, Path(temp_dir))
            if _sha256_file(fetched) != meta["sha256"]:
                raise ValueError(f"Downloaded CC200 file failed SHA-256 check (expected {meta['sha256']})")
            _write_atomic(target, fetched.read_bytes())
        return {name: "downloaded (user-supplied URL)"}
    return {name: f"manual ({meta['source_url']})"}


# ---------------------------------------------------------------------------
# Reproducible derivations (pure: verified inputs in, deterministic bytes out)
# ---------------------------------------------------------------------------

def _lut_names(path: Path) -> Dict[int, str]:
    """FreeSurfer-style LUT: ``id name R G B A`` lines; background id 0 skipped."""
    names: Dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) > 0:
            names[int(parts[0])] = parts[1]
    if not names:
        raise ValueError(f"{path}: no labelled regions found in the LUT")
    return names


def _table1(path: Path):
    """Fan et al. (2016) Table 1 (BNA_subregions.xlsx) as one row per ROI id."""
    import pandas as pd

    try:
        raw = pd.read_excel(path, header=None).iloc[1:]
    except ImportError as exc:
        raise ImportError(
            "Reading BNA_subregions.xlsx requires 'openpyxl'. "
            "Install it with `pip install openpyxl` and re-run "
            "`conninfpy download-atlases`."
        ) from exc
    raw[0] = raw[0].ffill()
    raw[1] = raw[1].ffill()
    rows = []
    for _, r in raw.iterrows():
        lobe = str(r[0]).replace(" Lobe", "").replace(" lobe", "").strip()
        lobe = "Subcortical" if lobe.lower().startswith("subcortical") else lobe
        gyrus, gyrus_name = [s.strip() for s in str(r[1]).split(",", 1)]
        code = re.sub(r"\s+", "", str(r[2]))               # "LOcC _L(R)_4_2" -> "LOcC_L(R)_4_2"
        description = re.sub(r"\s+", " ", str(r[5])).strip()
        for hemi, rid in (("L", int(r[3])), ("R", int(r[4]))):
            rows.append({
                "roi_id": rid, "hemisphere": hemi,
                "code": code.replace("L(R)", hemi), "description": description,
                "gyrus": gyrus, "gyrus_name": gyrus_name, "lobe": lobe,
                "structure": _STRUCTURE.get(gyrus, "cortex"),
            })
    return pd.DataFrame(rows)


def _yeo(path: Path):
    """Official subregion -> Yeo 7/17 network table (0 = not applicable)."""
    import pandas as pd

    df = pd.read_csv(path, skiprows=1, usecols=[0, 1, 2, 3, 4])
    df.columns = ["roi_id", "short", "region", "yeo7_id", "yeo17_id"]
    df = df.dropna(subset=["roi_id"]).astype({"roi_id": int, "yeo7_id": int, "yeo17_id": int})
    df["yeo7"] = df["yeo7_id"].map(_YEO7).fillna("not applicable")
    df["yeo17"] = df["yeo17_id"].map(_YEO17).fillna("not applicable")
    return df


def build_bna246_csv(nifti_path: Path, lut_path: Path, subregions_path: Path) -> bytes:
    """Derive ``bna246.csv`` bytes from the official Brainnetome originals.

    Names come from the LUT, the ``network`` column is the seven-lobe grouping
    of Table 1, and ``x, y, z`` are voxel-mass centroids of the 1 mm label
    image transformed to MNI mm. The byte layout (``%.2f`` coordinates, CRLF
    line endings) reproduces the published table's SHA-256 exactly.
    """
    import nibabel as nib
    import numpy as np
    import pandas as pd

    img: Any = nib.load(str(nifti_path))
    data = np.asanyarray(img.dataobj)
    affine = img.affine
    names = _lut_names(Path(lut_path))
    t1 = _table1(Path(subregions_path))
    lobe = dict(zip(t1.roi_id, t1.lobe, strict=True))
    rows = []
    for rid in sorted(names):
        vox = np.argwhere(data == rid)
        if len(vox) == 0:
            raise ValueError(f"{nifti_path}: label {rid} ({names[rid]}) has no voxels")
        centroid = affine @ np.append(vox.mean(axis=0), 1.0)
        name = names[rid]
        if name[-2:] not in ("_L", "_R"):
            raise ValueError(f"{lut_path}: label {rid} name {name!r} lacks an _L/_R suffix")
        rows.append({
            "roi_id": rid, "name": name, "network": lobe[rid],
            "hemisphere": name[-1],
            "x": round(float(centroid[0]), 2),
            "y": round(float(centroid[1]), 2),
            "z": round(float(centroid[2]), 2),
        })
    out = pd.DataFrame(rows, columns=["roi_id", "name", "network", "hemisphere", "x", "y", "z"])
    return out.to_csv(index=False, float_format="%.2f", lineterminator="\r\n").encode("utf-8")


def build_bna_hierarchy_csv(bna_csv_path: Path, subregions_path: Path, yeo_path: Path) -> bytes:
    """Derive ``bna246_hierarchy.csv`` bytes from ``bna246.csv`` + Table 1 + Yeo.

    Every name implied by the subregion table is cross-checked against the
    ``bna246.csv`` names (IDs, hemispheres, short names, region codes) before
    anything is returned. LF line endings, the published byte layout.
    """
    import pandas as pd

    bundled = pd.read_csv(bna_csv_path)
    t1 = _table1(Path(subregions_path))
    yeo = _yeo(Path(yeo_path))
    out = bundled[["roi_id", "name", "x", "y", "z"]].merge(t1, on="roi_id", validate="1:1")
    out = out.merge(yeo[["roi_id", "short", "region", "yeo7_id", "yeo7", "yeo17_id", "yeo17"]],
                    on="roi_id", validate="1:1")

    # Cross-checks: the IDs, hemispheres and names of the three sources agree.
    n = len(bundled)
    assert len(out) == n and sorted(out.roi_id) == list(range(1, n + 1))
    assert (out.hemisphere == out.roi_id.map(lambda i: "L" if i % 2 else "R")).all()
    assert (out.name.str[-2:] == "_" + out.hemisphere).all()
    assert (out.name.str[:-2] == out.short).all(), out[out.name.str[:-2] != out.short]
    assert (out.code == out.region).all(), out[out.code != out.region][["roi_id", "code", "region"]]
    assert ((out.structure == "cortex") == (out.yeo7_id > 0)).all(), "Yeo networks exist for cortex only"
    out["homolog_id"] = out.roi_id.map(lambda i: i + 1 if i % 2 else i - 1)

    cols = ["roi_id", "name", "hemisphere", "homolog_id", "code", "description", "gyrus", "gyrus_name",
            "lobe", "structure", "yeo7_id", "yeo7", "yeo17_id", "yeo17", "x", "y", "z"]
    return out[cols].to_csv(index=False, lineterminator="\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Source resolution for the derived tables
# ---------------------------------------------------------------------------

def _find_bna_source(relname: str, from_dir: Optional[Path], dest_dir: Path) -> Optional[Path]:
    """Locate a SHA-256-verified official source (``sources/...`` manifest key).

    Search order: explicit ``--from-dir`` (nested or flat), the cache directory
    (nested or flat), then ``brainnetome_data_dir()/sources``. A present but
    corrupt candidate raises ``ValueError`` instead of being skipped silently.
    """
    candidates: List[Path] = []
    if from_dir is not None:
        candidates += [from_dir / relname, from_dir / Path(relname).name]
    candidates += [dest_dir / relname, dest_dir / Path(relname).name,
                   brainnetome_data_dir() / relname]
    for cand in candidates:
        if cand.is_file():
            return verify_brainnetome_resource(cand, relname)
    return None


def _find_bna_nifti(from_dir: Optional[Path], dest_dir: Path) -> Optional[Path]:
    """Locate the verified 1 mm label image needed to derive ``bna246.csv``."""
    fname = "BN_Atlas_246_1mm.nii.gz"
    expected = _bna_manifest()["atlas_files"][fname]["sha256"]
    candidates = [dest_dir / fname]
    if from_dir is not None:
        candidates.append(from_dir / fname)
    for cand in candidates:
        if cand.is_file():
            if _sha256_file(cand) != expected:
                raise ValueError(f"{cand}: SHA-256 mismatch (expected {expected})")
            return cand
    return None


def _build_derived(fname: str, dest_dir: Path, from_dir: Optional[Path]) -> Tuple[Optional[bytes], List[str]]:
    """Build a derived table's bytes; ``None`` + missing-input list when impossible."""
    xlsx = _find_bna_source("sources/BNA_subregions.xlsx", from_dir, dest_dir)
    if fname == "bna246.csv":
        nifti = _find_bna_nifti(from_dir, dest_dir)
        lut = _find_bna_source("sources/BN_Atlas_246_LUT.txt", from_dir, dest_dir)
        missing = [label for label, path in (
            ("BN_Atlas_246_1mm.nii.gz", nifti),
            ("sources/BN_Atlas_246_LUT.txt", lut),
            ("sources/BNA_subregions.xlsx", xlsx),
        ) if path is None]
        if missing:
            return None, missing
        assert nifti is not None and lut is not None and xlsx is not None
        return build_bna246_csv(nifti, lut, xlsx), []
    if fname == "bna246_hierarchy.csv":
        bna_csv = dest_dir / "bna246.csv"
        yeo = _find_bna_source("sources/subregion_func_network_Yeo_updated.csv", from_dir, dest_dir)
        missing = [label for label, path in (
            ("bna246.csv (cache)", bna_csv if bna_csv.is_file() else None),
            ("sources/BNA_subregions.xlsx", xlsx),
            ("sources/subregion_func_network_Yeo_updated.csv", yeo),
        ) if path is None]
        if missing:
            return None, missing
        assert xlsx is not None and yeo is not None
        return build_bna_hierarchy_csv(bna_csv, xlsx, yeo), []
    raise ValueError(f"Unknown derived atlas file: {fname!r}")


# ---------------------------------------------------------------------------
# Download / copy / derive drivers
# ---------------------------------------------------------------------------

def _download_suit(dest_dir: Path, *, from_dir: Optional[Path] = None, force: bool = False) -> Dict[str, str]:
    manifest = json.loads(bundled_path("cerebellar_atlases_provenance.json").read_text(encoding="utf-8"))
    files = manifest["atlas_set"]["files"]
    status: Dict[str, str] = {}

    for fname, meta in files.items():
        target = dest_dir / fname
        expected_pkg = meta["packaged_sha256"]
        if target.is_file() and not force and _sha256_file(target) == expected_pkg:
            status[fname] = "cached"
            continue

        if from_dir is not None:
            cand = from_dir / fname
            if not cand.is_file():
                cand = from_dir / Path(meta["upstream_path"]).name
            if cand.is_file():
                raw = cand.read_bytes()
                if fname.endswith(".nii.gz") and cand.name.endswith(".nii"):
                    if _sha256_bytes(raw) != meta["upstream_sha256"]:
                        raise ValueError(f"{cand}: SHA-256 mismatch against upstream_sha256")
                    raw = _deterministic_gzip(raw)
                if _sha256_bytes(raw) != expected_pkg:
                    raise ValueError(f"{cand}: SHA-256 mismatch against packaged_sha256 ({expected_pkg})")
                _write_atomic(target, raw)
                status[fname] = "copied"
                continue
            status[fname] = f"manual ({meta['upstream_url']})"
            continue

        raw = _download_bytes(meta["upstream_url"])
        if _sha256_bytes(raw) != meta["upstream_sha256"]:
            raise ValueError(f"Downloaded {meta['upstream_url']} failed upstream_sha256 check")
        if fname.endswith(".nii.gz"):
            raw = _deterministic_gzip(raw)
        if _sha256_bytes(raw) != expected_pkg:
            raise ValueError(f"Packaged {fname} failed packaged_sha256 check ({expected_pkg})")
        _write_atomic(target, raw)
        status[fname] = "downloaded"

    return status


def _download_bna(dest_dir: Path, *, from_dir: Optional[Path] = None, force: bool = False) -> Dict[str, str]:
    manifest = _bna_manifest()
    atlas_files = manifest["atlas_files"]
    status: Dict[str, str] = {}

    for fname, meta in atlas_files.items():
        target = dest_dir / fname
        expected = meta["sha256"]
        if target.is_file() and not force and _sha256_file(target) == expected:
            status[fname] = "cached"
            continue

        if from_dir is not None:
            cand = from_dir / fname
            if cand.is_file():
                if _sha256_file(cand) != expected:
                    raise ValueError(f"{cand}: SHA-256 mismatch (expected {expected})")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, target)
                status[fname] = "copied"
                continue

            if meta.get("download_method") == "direct":
                status[fname] = f"manual ({meta['url']})"
                continue

        if meta.get("download_method") == "direct":
            raw = _download_bytes(meta["url"])
            if _sha256_bytes(raw) != expected:
                raise ValueError(f"Downloaded {meta['url']} failed SHA-256 check ({expected})")
            _write_atomic(target, raw)
            status[fname] = "downloaded"
        elif meta.get("download_method") == "derived":
            derived, missing = _build_derived(fname, dest_dir, from_dir)
            if derived is None:
                status[fname] = (
                    "manual (derived table; missing verified inputs: "
                    + ", ".join(missing) + ")"
                )
                continue
            if _sha256_bytes(derived) != expected:
                raise ValueError(
                    f"Derived {fname} failed SHA-256 check ({expected}); "
                    "the verified inputs did not reproduce the published table."
                )
            _write_atomic(target, derived)
            status[fname] = "derived"
        else:
            status[fname] = f"manual ({meta.get('url') or meta.get('source_page')})"

    return status


def verify_cache(dest_dir: Path, atlas: str = "all") -> int:
    """Verify only the selected atlas suite; the default checks both."""
    if atlas not in ("all", "bna", "suit", "demo"):
        raise ValueError(f"Unknown atlas suite: {atlas!r}")
    expected: Dict[str, str] = {}
    if atlas in ("all", "bna", "demo"):
        expected.update({k: v["sha256"] for k, v in _bna_manifest()["atlas_files"].items()})
    if atlas in ("all", "suit"):
        suit = json.loads(bundled_path("cerebellar_atlases_provenance.json").read_text(encoding="utf-8"))["atlas_set"]["files"]
        expected.update({k: v["packaged_sha256"] for k, v in suit.items()})
    if atlas == "demo":
        expected["cc200_roi_atlas.nii.gz"] = _demo_manifest()["cc200_roi_atlas.nii.gz"]["sha256"]

    missing = 0
    mismatched = 0
    print(f"Atlas cache directory: {dest_dir}")
    for fname, digest in expected.items():
        path = dest_dir / fname
        if not path.is_file():
            print(f"  [MISSING] {fname}")
            missing += 1
        elif _sha256_file(path) != digest:
            print(f"  [SHA256 MISMATCH] {fname}")
            mismatched += 1
        else:
            print(f"  [OK] {fname}")
    total = len(expected)
    if atlas == "demo":
        name = "schaefer200_yeo7.csv"
        total += 1
        path = bundled_path(name)
        if not path.is_file():
            print(f"  [MISSING] bundled {name}")
            missing += 1
        elif _bundled_table_sha256(path) != _demo_manifest()[name]["sha256"]:
            print(f"  [SHA256 MISMATCH] bundled {name}")
            mismatched += 1
        else:
            print(f"  [OK] bundled {name}")
    print(f"Summary: {total - missing - mismatched}/{total} valid, {missing} missing, {mismatched} mismatched.")
    return 0 if (missing == 0 and mismatched == 0) else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="conninfpy download-atlases",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--atlas", choices=("all", "suit", "bna", "demo"), default="all",
                        help="Suite: demo (BNA, CC200, bundled Schaefer table), bna, suit, or all (BNA + SUIT; default).")
    parser.add_argument("--dest", type=Path, default=None,
                        help="Target cache directory (default: CONNINFPY_ATLAS_DIR or ~/.cache/conninfpy/atlases).")
    parser.add_argument("--from-dir", type=Path, default=None,
                        help="Offline import: verify/copy files from this local folder without accessing the network.")
    parser.add_argument("--cc200-url", default=None,
                        help="With --atlas demo, fetch CC200 from an explicitly supplied HTTPS source URL and verify SHA-256.")
    parser.add_argument("--accept-licenses", action="store_true",
                        help="Acknowledge the selected resources' terms and stated limitations.")
    parser.add_argument("--force", action="store_true", help="Re-download/re-copy even if valid cache exists.")
    parser.add_argument("--verify-only", action="store_true", help="Check existing cache files without downloading.")
    args = parser.parse_args(argv)

    if args.cc200_url:
        if args.atlas != "demo" or args.from_dir or args.verify_only:
            parser.error("--cc200-url requires --atlas demo and cannot be combined with --from-dir or --verify-only")
        parsed = urlparse(args.cc200_url)
        if parsed.scheme != "https" or not parsed.netloc:
            parser.error("--cc200-url must be an HTTPS URL")

    dest_dir = atlas_cache_dir(args.dest)
    if args.verify_only:
        return verify_cache(dest_dir, args.atlas)

    print(_license_notice(args.atlas))
    print()
    if not args.accept_licenses:
        if not sys.stdin.isatty():
            print(
                "Refusing to download without explicit consent. Re-run with --accept-licenses.",
                file=sys.stderr,
            )
            return 2
        ans = input("Accept these third-party terms and proceed? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Cancelled.")
            return 2

    from_dir = args.from_dir.expanduser().resolve() if args.from_dir else None
    results: Dict[str, str] = {}
    try:
        _write_provenance(dest_dir, args.atlas)
        if args.atlas in ("all", "suit"):
            results.update(_download_suit(dest_dir, from_dir=from_dir, force=args.force))
        if args.atlas in ("all", "bna", "demo"):
            results.update(_download_bna(dest_dir, from_dir=from_dir, force=args.force))
        if args.atlas == "demo":
            results.update(_prepare_cc200(dest_dir, from_dir=from_dir, force=args.force, url=args.cc200_url))
            table = bundled_path("schaefer200_yeo7.csv")
            if not table.is_file() or _bundled_table_sha256(table) != _demo_manifest()[table.name]["sha256"]:
                raise ValueError(f"Bundled {table.name} missing or SHA-256 mismatch")
            results[table.name] = "bundled (verified)"
    except (OSError, ValueError, ImportError) as exc:
        print(f"Atlas preparation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Cache directory: {dest_dir}")
    manual_items = []
    for fname, state in results.items():
        print(f"  {fname}: {state}")
        if state.startswith("manual "):
            manual_items.append((fname, state))

    if manual_items:
        manifest = _bna_manifest() if args.atlas in ("all", "bna", "demo") else {"atlas_files": {}}
        atlas_files = manifest["atlas_files"]
        suit_files = {}
        if args.atlas in ("all", "suit"):
            suit_files = json.loads(bundled_path("cerebellar_atlases_provenance.json").read_text(encoding="utf-8"))["atlas_set"]["files"]
        source_url = manifest.get("source_url", "https://atlas.brainnetome.org/download.html")
        print("\nAtlas preparation is incomplete. Obtain the following files manually:")
        reported = set()
        for fname, state in manual_items:
            meta = atlas_files.get(fname) or suit_files.get(fname)
            if meta is None:
                meta = _demo_manifest()[fname]
            if meta.get("download_method") == "derived":
                names = [name for name in meta.get("derived_from", []) if name in state]
            else:
                names = [fname]
            for name in names:
                if name in reported:
                    continue
                reported.add(name)
                info = atlas_files.get(name, {})
                if info.get("download_method") == "derived":
                    continue  # built automatically after its own inputs are supplied
                url = info.get("url") or info.get("source_page") or meta.get("upstream_url") or meta.get("source_url") or source_url
                print(f"  {name}\n    Source: {url}\n    Destination: {dest_dir / name}")
                if name in suit_files:
                    print(f"    --from-dir accepts: {Path(meta['upstream_path']).name} or {name}")
        print("Place the files in the destination shown above, or in one local folder, then resume:")
        print("  conninfpy download-atlases --atlas " + args.atlas
              + " --dest " + shlex.quote(str(dest_dir))
              + " --from-dir <folder> --accept-licenses")
        return 1
    return 0


def build_hierarchy_main(argv: Optional[List[str]] = None) -> int:
    """CLI of the legacy ``scripts/build_bna_hierarchy.py`` (now a thin wrapper)."""
    parser = argparse.ArgumentParser(
        prog="build_bna_hierarchy",
        description="Build bna246_hierarchy.csv from the official Brainnetome source tables.",
    )
    parser.add_argument("source_dir", nargs="?", type=Path, help="Legacy positional source directory")
    parser.add_argument("--source-dir", dest="source_override", type=Path,
                        help="Directory containing original hierarchy tables")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    source = (args.source_override or args.source_dir or brainnetome_data_dir() / "sources").expanduser().resolve()
    output = args.output or atlas_cache_dir() / "bna246_hierarchy.csv"
    bna_csv = atlas_resource_path("bna246.csv")
    t1_path = verify_brainnetome_resource(source / "BNA_subregions.xlsx", "sources/BNA_subregions.xlsx")
    yeo_path = verify_brainnetome_resource(source / "subregion_func_network_Yeo_updated.csv",
                                           "sources/subregion_func_network_Yeo_updated.csv")
    raw = build_bna_hierarchy_csv(bna_csv, t1_path, yeo_path)
    _write_atomic(output, raw)
    print(f"wrote {output}: {len(raw.splitlines()) - 1} regions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
