"""NETSTAT-84: ``conninfpy download-atlases`` CLI and reproducible BNA derivations.

Covers the package CLI (help, --verify-only on an empty cache, consent gate),
the thin ``scripts/download_atlases.py`` wrapper, and the deterministic
``bna246.csv`` / ``bna246_hierarchy.csv`` builders on synthetic sources
(byte-identical rebuilds, SHA-256 checked). When the official Brainnetome
originals are available locally, the builders must also reproduce the exact
published SHA-256 recorded in ``brainnetome_external.json``.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conninfpy.atlas import download as dl
from conninfpy.atlas.resources import atlas_cache_dir, brainnetome_data_dir, bundled_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_download_atlases_help(capsys):
    from conninfpy.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["download-atlases", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--verify-only" in out and "--accept-licenses" in out and "--from-dir" in out


def test_cli_top_level_help_lists_download_atlases(capsys):
    from conninfpy.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "download-atlases" in capsys.readouterr().out


def test_cli_verify_only_empty_cache(tmp_path, capsys, monkeypatch):
    from conninfpy.cli import main

    empty = tmp_path / "empty_atlases"
    monkeypatch.setenv("CONNINFPY_ATLAS_DIR", str(empty))
    assert main(["download-atlases", "--verify-only"]) == 1
    out = capsys.readouterr().out
    assert "[MISSING] bna246.csv" in out
    assert "[MISSING] bna246_hierarchy.csv" in out
    assert "0/" in out  # nothing valid


def test_cli_refuses_without_consent(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CONNINFPY_ATLAS_DIR", str(tmp_path / "empty_atlases"))
    assert dl.main(["--dest", str(tmp_path / "empty_atlases")]) == 2
    assert "--accept-licenses" in capsys.readouterr().err


def test_script_wrapper_verify_only(tmp_path):
    empty = tmp_path / "empty_atlases"
    empty.mkdir()
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "download_atlases.py"),
         "--verify-only", "--dest", str(empty)],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 1
    assert "[MISSING]" in r.stdout


def test_missing_inputs_reported_without_network(tmp_path, monkeypatch):
    monkeypatch.setenv("CONNINFPY_ATLAS_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CONNINFPY_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("CONNINFPY_BNA_DIR", raising=False)
    raw, missing = dl._build_derived("bna246.csv", tmp_path / "cache", None)
    assert raw is None
    assert "BN_Atlas_246_1mm.nii.gz" in missing
    assert "sources/BNA_subregions.xlsx" in missing
    raw, missing = dl._build_derived("bna246_hierarchy.csv", tmp_path / "cache", None)
    assert raw is None
    assert "bna246.csv (cache)" in missing


# ---------------------------------------------------------------------------
# Synthetic sources for the reproducible builders
# ---------------------------------------------------------------------------

def _synthetic_sources(tmp_path: Path) -> dict:
    """A 6-region (3 bilateral pairs) mini Brainnetome: 4 cortical + 2 thalamic."""
    import nibabel as nib
    import pandas as pd

    data = np.zeros((12, 12, 12), dtype=np.int16)
    blocks = {1: (2, 3, 4), 2: (8, 3, 4), 3: (2, 7, 4), 4: (8, 7, 4), 5: (4, 5, 8), 6: (7, 5, 8)}
    for rid, (x, y, z) in blocks.items():
        data[x:x + 2, y, z] = rid  # two voxels each -> half-integer centroids
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-10.0, -12.0, -8.0]
    nifti = tmp_path / "mini_1mm.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(nifti))

    lut = tmp_path / "BN_Atlas_246_LUT.txt"
    names = {1: "A8m_L", 2: "A8m_R", 3: "A8dl_L", 4: "A8dl_R", 5: "mPFtha_L", 6: "mPFtha_R"}
    lut.write_text("0 Unknown 0 0 0 0\n" + "".join(
        f"{i} {n} 0 0 0 0\n" for i, n in names.items()), encoding="utf-8")

    xlsx = tmp_path / "BNA_subregions.xlsx"
    table = pd.DataFrame([
        ["Lobe", "Gyrus", "Code", "L", "R", "Description"],
        ["Frontal Lobe", "SFG, Superior Frontal Gyrus", "SFG _L(R)_7_1", 1, 2, "A8m, medial area 8"],
        [None, None, "SFG _L(R)_7_2", 3, 4, "A8dl, dorsolateral area 8"],
        ["Subcortical Structures", "Tha, Thalamus", "Tha _L(R)_8_1", 5, 6, "mPFtha, medial pre-frontal thalamus"],
    ])
    table.to_excel(xlsx, header=False, index=False)

    yeo = tmp_path / "subregion_func_network_Yeo_updated.csv"
    yeo.write_text(
        "subregion_func_network_Yeo_updated\n"
        "Label,subregion_name,region,Yeo_7network,Yeo_17network\n"
        "1,A8m,SFG_L_7_1,6,17\n"
        "2,A8m,SFG_R_7_1,4,8\n"
        "3,A8dl,SFG_L_7_2,6,16\n"
        "4,A8dl,SFG_R_7_2,4,7\n"
        "5,mPFtha,Tha_L_8_1,0,0\n"
        "6,mPFtha,Tha_R_8_1,0,0\n",
        encoding="utf-8",
    )
    return {"nifti": nifti, "lut": lut, "xlsx": xlsx, "yeo": yeo, "blocks": blocks, "affine": affine}


def test_build_bna246_csv_reproducible_and_correct(tmp_path):
    pytest.importorskip("openpyxl")
    src = _synthetic_sources(tmp_path)
    b1 = dl.build_bna246_csv(src["nifti"], src["lut"], src["xlsx"])
    b2 = dl.build_bna246_csv(src["nifti"], src["lut"], src["xlsx"])
    assert b1 == b2
    assert _sha(b1) == _sha(b2)
    assert b"\r\n" in b1  # published byte layout

    import io

    import pandas as pd
    df = pd.read_csv(io.BytesIO(b1))
    assert list(df.columns) == ["roi_id", "name", "network", "hemisphere", "x", "y", "z"]
    assert df.roi_id.tolist() == [1, 2, 3, 4, 5, 6]
    assert df.network.tolist() == ["Frontal"] * 4 + ["Subcortical"] * 2
    assert df.hemisphere.tolist() == ["L", "R"] * 3
    # Centroids: mean voxel index transformed by the affine, 2 decimals.
    for rid, (x, y, z) in src["blocks"].items():
        vox_mean = np.array([x + 0.5, y, z])
        expected = src["affine"] @ np.append(vox_mean, 1.0)
        row = df[df.roi_id == rid].iloc[0]
        assert [row.x, row.y, row.z] == [round(float(v), 2) for v in expected[:3]]
    assert b"-5.00," in b1  # fixed %.2f formatting, not shortest float repr


def test_build_bna_hierarchy_csv_reproducible_and_cross_checked(tmp_path):
    pytest.importorskip("openpyxl")
    src = _synthetic_sources(tmp_path)
    bna = dl.build_bna246_csv(src["nifti"], src["lut"], src["xlsx"])
    bna_csv = tmp_path / "bna246.csv"
    bna_csv.write_bytes(bna)
    h1 = dl.build_bna_hierarchy_csv(bna_csv, src["xlsx"], src["yeo"])
    h2 = dl.build_bna_hierarchy_csv(bna_csv, src["xlsx"], src["yeo"])
    assert h1 == h2
    assert _sha(h1) == _sha(h2)
    assert b"\r\n" not in h1  # hierarchy uses LF

    import io

    import pandas as pd
    df = pd.read_csv(io.BytesIO(h1))
    assert len(df) == 6
    assert df.homolog_id.tolist() == [2, 1, 4, 3, 6, 5]
    assert df.structure.tolist() == ["cortex"] * 4 + ["thalamus"] * 2
    assert df.yeo7.tolist() == ["Frontoparietal", "Ventral Attention", "Frontoparietal",
                                "Ventral Attention", "not applicable", "not applicable"]
    assert df.code.tolist() == ["SFG_L_7_1", "SFG_R_7_1", "SFG_L_7_2", "SFG_R_7_2",
                                "Tha_L_8_1", "Tha_R_8_1"]

    # A name that disagrees with the subregion table must fail the cross-check.
    bad = pd.read_csv(io.BytesIO(bna))
    bad.loc[0, "name"] = "WRONG_L"
    bad_csv = tmp_path / "bad.csv"
    bad.to_csv(bad_csv, index=False)
    with pytest.raises(AssertionError):
        dl.build_bna_hierarchy_csv(bad_csv, src["xlsx"], src["yeo"])


# ---------------------------------------------------------------------------
# Real originals: reproduce the published SHA-256 exactly (when available)
# ---------------------------------------------------------------------------

def _real_sources_available() -> bool:
    cache = atlas_cache_dir()
    sources = brainnetome_data_dir() / "sources"
    return all((cache / f).is_file() for f in ("BN_Atlas_246_1mm.nii.gz",)) and all(
        (sources / f).is_file() for f in (
            "BN_Atlas_246_LUT.txt", "BNA_subregions.xlsx", "subregion_func_network_Yeo_updated.csv"))


@pytest.mark.skipif(not _real_sources_available(),
                    reason="official Brainnetome originals not available locally")
def test_real_sources_reproduce_published_sha256(tmp_path):
    manifest = json.loads(bundled_path("brainnetome_external.json").read_text(encoding="utf-8"))
    cache = atlas_cache_dir()
    sources = brainnetome_data_dir() / "sources"
    bna = dl.build_bna246_csv(cache / "BN_Atlas_246_1mm.nii.gz",
                              sources / "BN_Atlas_246_LUT.txt",
                              sources / "BNA_subregions.xlsx")
    assert _sha(bna) == manifest["atlas_files"]["bna246.csv"]["sha256"]
    bna_csv = tmp_path / "bna246.csv"
    bna_csv.write_bytes(bna)
    hier = dl.build_bna_hierarchy_csv(bna_csv, sources / "BNA_subregions.xlsx",
                                      sources / "subregion_func_network_Yeo_updated.csv")
    assert _sha(hier) == manifest["atlas_files"]["bna246_hierarchy.csv"]["sha256"]
# Selected-suite verification and resumable preparation must work offline.
@pytest.fixture
def offline_atlas_manifest(tmp_path, monkeypatch):
    bna = {
        "reference_set": "test snapshot",
        "atlas_files": {
            "bna-manual.nii.gz": {"sha256": _sha(b"manual"), "download_method": "manual_share_page",
                                  "url": "https://example.test/bna", "license": "test terms"},
            "bna-direct.json": {"sha256": _sha(b"direct"), "download_method": "direct",
                                "url": "https://example.test/direct", "license": "test terms"},
        },
        "source_url": "https://example.test/sources",
        "resources": {"optional-original.zip": {"sha256": _sha(b"optional")}},
    }
    suit = {"atlas_set": {"files": {"suit.tsv": {
        "packaged_sha256": _sha(b"suit"), "upstream_sha256": _sha(b"suit"),
        "upstream_url": "https://example.test/suit", "upstream_path": "suit.tsv"}}}}
    suit_file = tmp_path / "suit_manifest.json"
    suit_file.write_text(json.dumps(suit))
    monkeypatch.setattr(dl, "_bna_manifest", lambda: bna)
    monkeypatch.setattr(dl, "bundled_path", lambda name: suit_file)
    monkeypatch.setenv("CONNINFPY_DATA", str(tmp_path / "external"))
    monkeypatch.delenv("CONNINFPY_BNA_DIR", raising=False)
    return bna


def test_verify_only_selects_suite_and_reports_corruption(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "bna-manual.nii.gz").write_bytes(b"manual")
    (cache / "bna-direct.json").write_bytes(b"direct")
    monkeypatch.setattr(dl, "_download_bytes", lambda url: pytest.fail("verification accessed network"))
    assert dl.main(["--dest", str(cache), "--atlas", "bna", "--verify-only"]) == 0
    assert "suit.tsv" not in capsys.readouterr().out
    assert dl.main(["--dest", str(cache), "--atlas", "suit", "--verify-only"]) == 1
    assert "[MISSING] suit.tsv" in capsys.readouterr().out
    assert dl.main(["--dest", str(cache), "--verify-only"]) == 1
    assert "[MISSING] suit.tsv" in capsys.readouterr().out
    (cache / "suit.tsv").write_bytes(b"suit")
    assert dl.main(["--dest", str(cache), "--atlas", "suit", "--verify-only"]) == 0
    assert dl.main(["--dest", str(cache), "--atlas", "all", "--verify-only"]) == 0
    (cache / "bna-direct.json").write_bytes(b"bad")
    assert dl.main(["--dest", str(cache), "--atlas", "bna", "--verify-only"]) == 1
    assert "[SHA256 MISMATCH] bna-direct.json" in capsys.readouterr().out


def test_manual_resume_and_repeat_without_network(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    cache, source = tmp_path / "cache with spaces", tmp_path / "source"
    source.mkdir()
    calls = []
    monkeypatch.setattr(dl, "_download_bytes", lambda url: calls.append(url) or b"direct")
    args = ["--dest", str(cache), "--atlas", "bna", "--accept-licenses"]
    assert dl.main(args) == 1
    out = capsys.readouterr().out
    assert "bna-manual.nii.gz" in out and "https://example.test/bna" in out
    assert str(cache / "bna-manual.nii.gz") in out and "--from-dir <folder>" in out
    assert calls == ["https://example.test/direct"]
    (source / "bna-manual.nii.gz").write_bytes(b"manual")
    monkeypatch.setattr(dl, "_download_bytes", lambda url: pytest.fail("unexpected network access"))
    assert dl.main(args + ["--from-dir", str(source)]) == 0
    assert dl.main(args) == 0
    assert dl.main(["--dest", str(cache), "--atlas", "bna", "--verify-only"]) == 0


def test_from_dir_rejects_bad_checksum_without_network(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    cache, source = tmp_path / "cache", tmp_path / "source"
    source.mkdir()
    (source / "bna-manual.nii.gz").write_bytes(b"corrupt")
    monkeypatch.setattr(dl, "_download_bytes", lambda url: pytest.fail("unexpected network access"))
    assert dl.main(["--atlas", "bna", "--dest", str(cache), "--from-dir", str(source),
                    "--accept-licenses"]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (cache / "bna-manual.nii.gz").exists()


def test_refusal_precedes_any_network_or_copy(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    source, cache = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    (source / "bna-manual.nii.gz").write_bytes(b"manual")
    monkeypatch.setattr(dl._download_suit.__globals__["sys"].stdin, "isatty", lambda: False)
    monkeypatch.setattr(dl, "_download_bytes", lambda url: pytest.fail("unexpected network access"))
    assert dl.main(["--atlas", "bna", "--dest", str(cache), "--from-dir", str(source)]) == 2
    assert not cache.exists()
    assert "explicit consent" in capsys.readouterr().err


def test_derived_missing_inputs_have_source_and_destination(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    meta = offline_atlas_manifest
    meta["atlas_files"]["bna246.csv"] = {
        "sha256": _sha(b"derived"), "download_method": "derived",
        "source_page": "https://example.test/atlas",
        "derived_from": ["bna-manual.nii.gz", "sources/BNA_subregions.xlsx"],
    }
    monkeypatch.setattr(dl, "_download_bytes", lambda url: b"direct")
    monkeypatch.setattr(dl, "_build_derived", lambda *args: (
        None, ["bna-manual.nii.gz", "sources/BNA_subregions.xlsx"]))
    cache = tmp_path / "cache"
    assert dl.main(["--dest", str(cache), "--atlas", "bna", "--accept-licenses"]) == 1
    out = capsys.readouterr().out
    assert "sources/BNA_subregions.xlsx" in out
    assert "https://example.test/sources" in out
    assert str(cache / "sources/BNA_subregions.xlsx") in out


def test_suit_from_dir_and_repeat_are_offline(tmp_path, monkeypatch, offline_atlas_manifest):
    cache, source = tmp_path / "cache", tmp_path / "source"
    source.mkdir()
    (source / "suit.tsv").write_bytes(b"suit")
    monkeypatch.setattr(dl, "_download_bytes", lambda url: pytest.fail("unexpected network access"))
    args = ["--dest", str(cache), "--atlas", "suit", "--accept-licenses"]
    assert dl.main(args + ["--from-dir", str(source)]) == 0
    assert dl.main(args) == 0
    assert (cache / "suit.tsv").read_bytes() == b"suit"


def test_demo_offline_import_verification_and_provenance(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    cache, source = tmp_path / "cache", tmp_path / "source"
    source.mkdir()
    for name, value in (("bna-manual.nii.gz", b"manual"), ("bna-direct.json", b"direct"),
                        ("cc200_roi_atlas.nii.gz", b"cc200")):
        (source / name).write_bytes(value)
    table = tmp_path / "schaefer200_yeo7.csv"
    table.write_bytes(b"table")
    demo = {
        "cc200_roi_atlas.nii.gz": {"sha256": _sha(b"cc200"), "source_url": "https://example.test/cc200",
                                   "version": "local reference", "citation": "citation", "terms": "verify"},
        "schaefer200_yeo7.csv": {"sha256": _sha(b"table"), "source_url": "https://example.test/table",
                                  "version": "bundled", "citation": "citation", "terms": "MIT"},
    }
    monkeypatch.setattr(dl, "_demo_manifest", lambda: demo)
    old_bundled = dl.bundled_path
    monkeypatch.setattr(dl, "bundled_path", lambda name: table if name == table.name else old_bundled(name))
    monkeypatch.setattr(dl, "_download_bytes", lambda url: pytest.fail("unexpected network access"))
    args = ["--dest", str(cache), "--atlas", "demo", "--accept-licenses"]
    assert dl.main(args + ["--from-dir", str(source)]) == 0
    assert dl.main(args) == 0
    assert dl.main(["--dest", str(cache), "--atlas", "demo", "--verify-only"]) == 0
    assert "suit.tsv" not in capsys.readouterr().out
    provenance = json.loads((cache / "atlas_provenance_demo.json").read_text())
    assert provenance["selection"] == "demo"
    assert set(provenance["resources"]) == {"bna-manual.nii.gz", "bna-direct.json",
                                             "cc200_roi_atlas.nii.gz", "schaefer200_yeo7.csv"}
    for entry in provenance["resources"].values():
        assert all(entry.get(k) for k in ("version", "citation", "terms", "source_url", "sha256"))
    (cache / "cc200_roi_atlas.nii.gz").write_bytes(b"bad")
    assert dl.main(["--dest", str(cache), "--atlas", "demo", "--verify-only"]) == 1
    assert "[SHA256 MISMATCH] cc200_roi_atlas.nii.gz" in capsys.readouterr().out


def test_from_dir_missing_direct_files_stays_offline(tmp_path, monkeypatch, capsys, offline_atlas_manifest):
    source, cache = tmp_path / 'source', tmp_path / 'cache'
    source.mkdir()
    monkeypatch.setattr(dl, '_download_bytes', lambda url: pytest.fail('offline import accessed network'))
    assert dl.main(['--dest', str(cache), '--atlas', 'all', '--from-dir', str(source), '--accept-licenses']) == 1
    out = capsys.readouterr().out
    for expected in ('bna-direct.json', 'https://example.test/direct', 'suit.tsv',
                     'https://example.test/suit', '--from-dir <folder>'):
        assert expected in out
    meta = json.loads((cache / 'atlas_provenance_all.json').read_text())
    assert meta['selection'] == 'all' and 'suit.tsv' in meta['resources']


def test_demo_rejects_bad_bundled_schaefer(tmp_path, monkeypatch, capsys):
    demo = {'cc200_roi_atlas.nii.gz': {'sha256': _sha(b'cc200')},
            'schaefer200_yeo7.csv': {'sha256': _sha(b'expected')}}
    table = tmp_path / 'schaefer200_yeo7.csv'
    table.write_bytes(b'wrong')
    monkeypatch.setattr(dl, '_demo_manifest', lambda: demo)
    monkeypatch.setattr(dl, '_bna_manifest', lambda: {'atlas_files': {}})
    monkeypatch.setattr(dl, 'bundled_path', lambda name: table)
    (tmp_path / 'cc200_roi_atlas.nii.gz').write_bytes(b'cc200')
    assert dl.verify_cache(tmp_path, 'demo') == 1
    assert '[SHA256 MISMATCH] bundled schaefer200_yeo7.csv' in capsys.readouterr().out


def test_missing_cc200_recommends_demo(tmp_path):
    from conninfpy.atlas.resources import atlas_resource_path
    with pytest.raises(FileNotFoundError, match='download-atlases --atlas demo'):
        atlas_resource_path('cc200_roi_atlas.nii.gz', atlas_dir=tmp_path)


def test_preparing_suit_preserves_previous_demo_metadata(tmp_path, monkeypatch, offline_atlas_manifest):
    monkeypatch.setattr(dl, '_demo_manifest', lambda: {
        'cc200_roi_atlas.nii.gz': {'sha256': _sha(b'cc200')},
        'schaefer200_yeo7.csv': {'sha256': _sha(b'table')}})
    dl._write_provenance(tmp_path, 'demo')
    before = (tmp_path / 'atlas_provenance_demo.json').read_bytes()
    terms_before = (tmp_path / 'atlas_terms_demo.txt').read_bytes()
    dl._write_provenance(tmp_path, 'suit')
    assert (tmp_path / 'atlas_provenance_demo.json').read_bytes() == before
    assert (tmp_path / 'atlas_terms_demo.txt').read_bytes() == terms_before
    assert (tmp_path / 'atlas_provenance_suit.json').is_file()
    assert (tmp_path / 'atlas_terms_suit.txt').is_file()


@pytest.mark.parametrize('selection', ['bna', 'suit', 'all', 'demo'])
def test_real_atlas_provenance_and_human_terms_are_complete_offline(tmp_path, monkeypatch, selection):
    monkeypatch.setattr(dl, '_download_bytes', lambda url: pytest.fail('unexpected network access'))
    monkeypatch.setattr(dl.urllib.request, 'build_opener', lambda *args: pytest.fail('unexpected network access'))
    dl._write_provenance(tmp_path, selection)
    provenance = json.loads((tmp_path / f'atlas_provenance_{selection}.json').read_text())
    human = (tmp_path / f'atlas_terms_{selection}.txt').read_text()
    assert provenance['selection'] == selection and provenance['resources']
    for name, entry in provenance['resources'].items():
        assert all(entry.get(k) for k in ('version', 'source_url', 'terms', 'citation', 'sha256'))
        assert all(str(entry[k]) in human for k in ('version', 'source_url', 'terms', 'citation', 'sha256'))
        assert name in human
    assert 'do not prove installation' in human
    if selection in ('all', 'bna', 'demo'):
        assert 'Brainnetome notice distributed with ConnInfPy:' in human
        assert 'Anything you derive from these files must be shared under the same terms.' in human
    if selection in ('all', 'suit'):
        suit = next(v for k, v in provenance['resources'].items() if k.startswith('atl-'))
        assert suit['upstream_sha256'] and suit['terms_url']
    if selection == 'demo':
        cc = provenance['resources']['cc200_roi_atlas.nii.gz']
        assert cc['sha256'] in cc['version'] and 'upstream release unknown' in cc['version']
        assert 'Copyright (c) 2016 Computational Brain Imaging Group (CBIG)' in human
        assert 'THE SOFTWARE IS PROVIDED "AS IS"' in human
        assert 'The above copyright notice and this permission notice' in human


def test_bundled_table_hash_normalizes_checkout_line_endings(tmp_path):
    lf, crlf = tmp_path / 'lf.csv', tmp_path / 'crlf.csv'
    lf.write_bytes(b'a,b\n1,2\n')
    crlf.write_bytes(b'a,b\r\n1,2\r\n')
    assert dl._bundled_table_sha256(lf) == dl._bundled_table_sha256(crlf) == _sha(lf.read_bytes())


def test_demo_notice_precedes_refusal_and_excludes_suit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(dl, '_download_bytes', lambda url: pytest.fail('unexpected network access'))
    cache = tmp_path / 'cache'
    assert dl.main(['--atlas', 'demo', '--dest', str(cache)]) == 2
    captured = capsys.readouterr()
    assert 'Brainnetome' in captured.out and 'CC200' in captured.out
    assert 'Schaefer-200' in captured.out and 'MIT' in captured.out
    assert 'CC BY-NC-SA, version unspecified (project owner confirmation)' in captured.out
    assert 'CC BY-NC-SA, version unspecified' in captured.out and 'SUIT' not in captured.out
    assert not cache.exists()


def test_cc200_terms_are_distinct_from_abide_data():
    info = dl._demo_manifest()['cc200_roi_atlas.nii.gz']
    assert 'CC BY-NC-SA, version unspecified' in info['terms']
    assert 'ABIDE data are also CC BY-NC-SA' in info['terms']
    assert 'owner confirmation' in info['terms']
    assert 'GNU GPL v3' in info['parcellation_source_code_terms']
    assert 'not distributed' in info['parcellation_source_code_terms']


def test_cc200_url_download_verifies_hash_and_reuses_cache(tmp_path, monkeypatch):
    cache = tmp_path / 'cache'
    expected = b'cc200'
    monkeypatch.setattr(dl, '_demo_manifest', lambda: {'cc200_roi_atlas.nii.gz': {
        'sha256': _sha(expected), 'source_url': 'https://example.test/source'}})
    calls = []
    def fetch(url, folder):
        calls.append(url)
        file = folder / 'download'
        file.write_bytes(expected)
        return file
    monkeypatch.setattr(dl, '_fetch_cc200', fetch)
    url = 'https://example.test/cc200.nii.gz'
    assert dl._prepare_cc200(cache, from_dir=None, force=False, url=url)['cc200_roi_atlas.nii.gz'].startswith('downloaded')
    assert (cache / 'cc200_roi_atlas.nii.gz').read_bytes() == expected
    assert dl._prepare_cc200(cache, from_dir=None, force=False, url=url)['cc200_roi_atlas.nii.gz'] == 'cached'
    assert calls == [url]


def test_cc200_url_bad_hash_is_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, '_demo_manifest', lambda: {'cc200_roi_atlas.nii.gz': {
        'sha256': _sha(b'correct'), 'source_url': 'https://example.test/source'}})
    def fetch(url, folder):
        file = folder / 'download'
        file.write_bytes(b'wrong')
        return file
    monkeypatch.setattr(dl, '_fetch_cc200', fetch)
    with pytest.raises(ValueError, match='SHA-256'):
        dl._prepare_cc200(tmp_path / 'cache', from_dir=None, force=False, url='https://example.test/cc200')
    assert not (tmp_path / 'cache/cc200_roi_atlas.nii.gz').exists()


@pytest.mark.parametrize('args', [
    ['--atlas', 'demo', '--cc200-url', 'https://example.test/file', '--from-dir', '/tmp'],
    ['--atlas', 'demo', '--cc200-url', 'https://example.test/file', '--verify-only'],
    ['--atlas', 'bna', '--cc200-url', 'https://example.test/file'],
    ['--atlas', 'demo', '--cc200-url', 'http://example.test/file'],
])
def test_cc200_url_rejects_offline_or_invalid_combinations(args, monkeypatch):
    monkeypatch.setattr(dl, '_fetch_cc200', lambda *args: pytest.fail('must not fetch'))
    with pytest.raises(SystemExit) as exc:
        dl.main(args)
    assert exc.value.code == 2


def test_cc200_url_requires_consent_before_any_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(dl, '_fetch_cc200', lambda *args: pytest.fail('must not fetch'))
    monkeypatch.setattr(dl, '_download_bytes', lambda *args: pytest.fail('must not fetch'))
    assert dl.main(['--atlas', 'demo', '--dest', str(tmp_path / 'cache'), '--cc200-url',
                    'https://example.test/cc200']) == 2
    assert not (tmp_path / 'cache').exists()


def test_cc200_fetch_uses_https_transport(tmp_path, monkeypatch):
    calls = []
    class Response(io.BytesIO):
        def geturl(self):
            return 'https://example.test/atlas'
    def fake_fetch(request, timeout):
        calls.append((request.full_url, timeout))
        return Response(b'example atlas')
    monkeypatch.setattr(dl.urllib.request, 'build_opener', lambda handler: SimpleNamespace(open=fake_fetch))
    result = dl._fetch_cc200('https://example.test/atlas', tmp_path)
    assert result.read_bytes() == b'example atlas'
    assert calls == [('https://example.test/atlas', 60)]


def test_cc200_fetch_rejects_insecure_redirect(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return 'http://example.test/atlas'
    monkeypatch.setattr(dl.urllib.request, 'build_opener', lambda handler: SimpleNamespace(
        open=lambda *args, **kwargs: Response(b'data')))
    with pytest.raises(ValueError, match='non-HTTPS'):
        dl._fetch_cc200('https://example.test/atlas', tmp_path)
    assert not (tmp_path / 'cc200-download').exists()


def test_cc200_redirect_handler_blocks_downgrade_before_request():
    handler = dl._HTTPSRedirectHandler()
    request = dl.urllib.request.Request('https://example.test/atlas')
    with pytest.raises(ValueError, match='non-HTTPS'):
        handler.redirect_request(request, None, 302, 'Found', {}, 'http://example.test/atlas')


def test_demo_url_flows_through_cli_after_consent(tmp_path, monkeypatch, offline_atlas_manifest):
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / 'bna-manual.nii.gz').write_bytes(b'manual')
    (cache / 'bna-direct.json').write_bytes(b'direct')
    table = tmp_path / 'schaefer200_yeo7.csv'
    table.write_bytes(b'table')
    monkeypatch.setattr(dl, '_demo_manifest', lambda: {
        'cc200_roi_atlas.nii.gz': {'sha256': _sha(b'cc200'), 'source_url': 'https://example.test/cc200'},
        'schaefer200_yeo7.csv': {'sha256': _sha(b'table')}})
    old_bundled = dl.bundled_path
    monkeypatch.setattr(dl, 'bundled_path', lambda name: table if name == table.name else old_bundled(name))
    calls = []
    def fetch(url, folder):
        calls.append(url)
        file = folder / 'download'
        file.write_bytes(b'cc200')
        return file
    monkeypatch.setattr(dl, '_fetch_cc200', fetch)
    monkeypatch.setattr(dl, '_download_bytes', lambda url: pytest.fail('unexpected BNA download'))
    assert dl.main(['--atlas', 'demo', '--dest', str(cache), '--accept-licenses',
                    '--cc200-url', 'https://example.test/cc200']) == 0
    assert calls == ['https://example.test/cc200']
    assert (cache / 'cc200_roi_atlas.nii.gz').read_bytes() == b'cc200'
