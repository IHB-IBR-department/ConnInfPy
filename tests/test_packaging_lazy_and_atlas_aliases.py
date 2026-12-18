"""Regression tests for lazy imports, dependency hygiene, and unified atlas aliases."""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_py(code: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )


class TestLazyImports:
    def test_import_conninfpy_loads_no_heavy_scientific_modules(self):
        proc = _run_py(
            """
import json, sys
import conninfpy
heavy = [
    m for m in ("numpy", "scipy", "pandas", "matplotlib", "numba", "llvmlite", "sklearn", "yaml", "joblib")
    if m in sys.modules
]
print(json.dumps({"version": conninfpy.__version__, "heavy": heavy}))
"""
        )
        data = json.loads(proc.stdout)
        assert data["version"]
        assert data["heavy"] == []

    def test_import_conninfpy_stats_loads_no_heavy_modules(self):
        proc = _run_py(
            """
import json, sys
import conninfpy.stats
heavy = [
    m for m in ("numpy", "scipy", "pandas", "matplotlib", "numba", "llvmlite", "sklearn", "yaml", "joblib")
    if m in sys.modules
]
print(json.dumps({"heavy": heavy, "all_len": len(conninfpy.stats.__all__)}))
"""
        )
        data = json.loads(proc.stdout)
        assert data["all_len"] > 0
        assert data["heavy"] == []

    def test_import_conninfpy_plot_loads_no_matplotlib_or_pandas(self):
        proc = _run_py(
            """
import json, sys
import conninfpy.plot
heavy = [
    m for m in ("numpy", "scipy", "pandas", "matplotlib", "numba", "llvmlite", "sklearn", "yaml", "joblib")
    if m in sys.modules
]
print(json.dumps({"heavy": heavy, "has_pmap": "plot_p_map" in dir(conninfpy.plot)}))
"""
        )
        data = json.loads(proc.stdout)
        assert data["has_pmap"] is True
        assert data["heavy"] == []

    def test_cli_help_loads_no_heavy_modules(self):
        proc = _run_py(
            """
import json, sys
from conninfpy.cli import main
try:
    main(["--help"])
except SystemExit as exc:
    assert exc.code == 0
heavy = [
    m for m in ("numpy", "scipy", "pandas", "matplotlib", "numba", "llvmlite", "sklearn", "yaml", "joblib")
    if m in sys.modules
]
print(json.dumps({"heavy": heavy}))
"""
        )
        # argparse prints help before our json output, so take the last line
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["heavy"] == []

    def test_cli_info_loads_no_numba_scipy_pandas_matplotlib(self):
        proc = _run_py(
            """
import json, sys
from conninfpy.cli import main
rc = main(["info"])
assert rc == 0
forbidden = [
    m for m in ("scipy", "pandas", "matplotlib", "numba", "llvmlite", "sklearn", "yaml")
    if m in sys.modules
]
print(json.dumps({"forbidden": forbidden}))
"""
        )
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["forbidden"] == []

    def test_public_and_legacy_reexports_resolve(self):
        import conninfpy
        import conninfpy.plot
        import conninfpy.stats

        for name in conninfpy.__all__:
            assert hasattr(conninfpy, name), f"Missing conninfpy.__all__ symbol: {name}"
            assert name in dir(conninfpy)

        for legacy in (
            "compute_p_val",
            "compute_p_val_glm",
            "compute_t_stat",
            "compute_null_dist",
            "apply_tfnbs",
            "apply_nbs",
            "apply_cnbs",
            "nbs_bct",
            "get_tfnbs_score",
            "combat_harmonize",
            "ComBatModel",
            "build_design_matrix",
            "StatMethod",
            "TestType",
            "GLMStatType",
            "compute_p_values_accelerated",
            "generate_fc_matrices",
            "list_scenarios",
            "BrainnetomeReference",
            "ProgressSession",
            "InferenceCancelled",
            "acceleration",
        ):
            assert hasattr(conninfpy, legacy), f"Missing legacy export: {legacy}"

        for name in conninfpy.stats.__all__:
            assert hasattr(conninfpy.stats, name)
            assert name in dir(conninfpy.stats)

        for name in conninfpy.plot.__all__:
            assert hasattr(conninfpy.plot, name)
            assert name in dir(conninfpy.plot)

        with pytest.raises(AttributeError):
            _ = conninfpy.nonexistent_symbol_xyz  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            _ = conninfpy.stats.nonexistent_symbol_xyz  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            _ = conninfpy.plot.nonexistent_symbol_xyz  # type: ignore[attr-defined]

        assert pickle.loads(b"cconninfpy.atlas\nAtlasInfo\n.") is conninfpy.AtlasInfo


class TestDependencyHygieneAndErrors:
    def test_pyproject_dependencies_deduplicated_and_statsmodels_in_dev(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        core = {
            s.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
            for s in data["project"]["dependencies"]
        }
        assert "statsmodels" not in core
        extras = data["project"]["optional-dependencies"]
        dev = {
            s.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
            for s in extras["dev"]
        }
        assert "statsmodels" in dev
        for extra_name, items in extras.items():
            extra_pkgs = {
                s.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
                for s in items
            }
            assert not (core & extra_pkgs), f"Duplicate core deps in [{extra_name}]: {core & extra_pkgs}"

    def test_missing_optional_deps_give_actionable_errors(self, monkeypatch, tmp_path):
        from conninfpy.atlas.metadata import AtlasInfo
        from conninfpy.enhance.tfnbs import get_tfnbs_score_networkx
        from conninfpy.loaders.builtins import (
            FmriprepDerivativesLoader,
            NiftiDirectoryLoader,
            build_fmriprep_confounds,
        )
        from conninfpy.plot.networks import plot_connectome_graph

        monkeypatch.setitem(sys.modules, "nilearn", None)
        monkeypatch.setitem(sys.modules, "nilearn.maskers", None)
        monkeypatch.setitem(sys.modules, "nilearn.interfaces", None)
        monkeypatch.setitem(sys.modules, "nilearn.interfaces.fmriprep", None)
        monkeypatch.setitem(sys.modules, "networkx", None)

        with pytest.raises(ImportError, match=r"conninfpy\[app\]"):
            NiftiDirectoryLoader(dir_path=str(tmp_path), atlas_image_path="a.nii.gz").load()

        with pytest.raises(ImportError, match=r"conninfpy\[app\]"):
            FmriprepDerivativesLoader(derivatives_dir=str(tmp_path), atlas_image_path="a.nii.gz").load()

        with pytest.raises(ImportError, match=r"conninfpy\[app\]"):
            build_fmriprep_confounds("dummy.nii.gz", strategy=1)

        atlas = AtlasInfo.schaefer_100_yeo7()
        with pytest.raises(ImportError, match=r"conninfpy\[app\]"):
            plot_connectome_graph(pd.DataFrame(), atlas, "positive")

        with pytest.raises(ImportError, match=r"conninfpy\[full\]"):
            get_tfnbs_score_networkx(np.zeros((4, 4)), e=0.5, h=2.0, n=10)


class TestUnifiedAtlasAliases:
    def test_resolve_builtin_atlas_name_aliases(self):
        from conninfpy.atlas.resources import resolve_builtin_atlas_name

        assert resolve_builtin_atlas_name("bna") == "bna_246"
        assert resolve_builtin_atlas_name("bna246") == "bna_246"
        assert resolve_builtin_atlas_name("bna-246") == "bna_246"
        assert resolve_builtin_atlas_name("bna_246") == "bna_246"

        assert resolve_builtin_atlas_name("schaefer100") == "schaefer_100_yeo7"
        assert resolve_builtin_atlas_name("schaefer-100") == "schaefer_100_yeo7"
        assert resolve_builtin_atlas_name("schaefer_100_yeo7") == "schaefer_100_yeo7"

        assert resolve_builtin_atlas_name("schaefer200") == "schaefer_200_yeo7"
        assert resolve_builtin_atlas_name("schaefer-200") == "schaefer_200_yeo7"
        assert resolve_builtin_atlas_name("schaefer_200_yeo7") == "schaefer_200_yeo7"

        assert resolve_builtin_atlas_name("schaefer400") == "schaefer_400_yeo7"
        assert resolve_builtin_atlas_name("schaefer-400") == "schaefer_400_yeo7"
        assert resolve_builtin_atlas_name("schaefer_400_yeo7") == "schaefer_400_yeo7"

        assert resolve_builtin_atlas_name("custom_atlas.csv") is None
        assert resolve_builtin_atlas_name(None) is None

    def test_external_connectogram_accepts_canonical_and_short_aliases(self):
        import io
        from conninfpy.atlas.resources import atlas_resource_available
        from conninfpy.plot.external import read_external_files

        # BNA-246 is an on-demand download (conninfpy download-atlases), absent on CI machines.
        if not atlas_resource_available("bna246.csv"):
            pytest.skip("local Brainnetome BNA-246 table unavailable")

        csv_buf = io.StringIO("\n".join(",".join(["0.5"] * 246) for _ in range(246)))
        _, _, _, atlas_short = read_external_files(csv_buf, atlas_spec="bna")
        csv_buf2 = io.StringIO("\n".join(",".join(["0.5"] * 246) for _ in range(246)))
        _, _, _, atlas_canon = read_external_files(csv_buf2, atlas_spec="bna_246")
        assert list(atlas_short.labels) == list(atlas_canon.labels)
        assert list(atlas_short.networks) == list(atlas_canon.networks)
        assert list(atlas_short.label_ids) == list(range(1, 247))
        assert list(atlas_canon.label_ids) == list(range(1, 247))

        csv_s100 = io.StringIO("\n".join(",".join(["0.5"] * 100) for _ in range(100)))
        _, _, _, atlas_s100 = read_external_files(csv_s100, atlas_spec="schaefer100")
        assert len(atlas_s100) == 100
        assert atlas_s100.networks[0] == "Visual"

    def test_custom_atlas_file_path_takes_precedence_over_builtin_alias(self, tmp_path):
        from conninfpy._cli_tools import _resolve_atlas_for_interpret, init_manifest
        from conninfpy._compare import _resolve_atlas_spec
        from conninfpy.cli import _atlas
        from conninfpy.plot.external import read_external_files

        # Create a custom atlas CSV literally named "schaefer100" on disk
        custom_path = tmp_path / "schaefer100"
        custom_df = pd.DataFrame(
            {
                "roi_id": [10, 20, 30, 40],
                "name": ["CustomA", "CustomB", "CustomC", "CustomD"],
                "network": ["NetX", "NetX", "NetY", "NetY"],
            }
        )
        custom_df.to_csv(custom_path, index=False)

        # 1. CLI _atlas() prefers existing file over builtin alias
        atlas_cli = _atlas("schaefer100", dataset=None, base=tmp_path, n_regions=4)
        assert list(atlas_cli.labels) == ["CustomA", "CustomB", "CustomC", "CustomD"]
        assert list(atlas_cli.networks) == ["NetX", "NetX", "NetY", "NetY"]

        # 2. compare _resolve_atlas_spec() resolves to the file path, not canonical name
        assert _resolve_atlas_spec(str(custom_path)) == str(custom_path.resolve())
        assert _resolve_atlas_spec("schaefer100") == "schaefer_100_yeo7"

        # 3. interpret _resolve_atlas_for_interpret() loads the custom file
        atlas_interp = _resolve_atlas_for_interpret(str(custom_path), None, n_regions=4)
        assert list(atlas_interp.labels) == ["CustomA", "CustomB", "CustomC", "CustomD"]

        # 4. read_external_files() preserves custom IDs/order when path exists
        p_csv = tmp_path / "p.csv"
        pd.DataFrame(np.full((4, 4), 0.5)).to_csv(p_csv, header=False, index=False)
        _, _, _, ext_atlas = read_external_files(p_csv, atlas_spec=str(custom_path))
        assert ext_atlas.label_ids == ["10", "20", "30", "40"]
        assert ext_atlas.labels == ["CustomA", "CustomB", "CustomC", "CustomD"]

        # 5. init_manifest() preserves custom file path, maps aliases without files to BUILTIN:*
        data_npy = tmp_path / "stack.npy"
        np.save(data_npy, np.zeros((4, 4, 4)))
        manifest_custom = tmp_path / "manifest_custom.yaml"
        init_manifest(data_file=str(data_npy), out_path=str(manifest_custom), atlas=str(custom_path), force=True)
        assert "BUILTIN:" not in manifest_custom.read_text(encoding="utf-8")

        manifest_alias = tmp_path / "manifest_alias.yaml"
        init_manifest(data_file=str(data_npy), out_path=str(manifest_alias), atlas="bna", force=True)
        assert "BUILTIN:bna246.csv" in manifest_alias.read_text(encoding="utf-8")

    def test_compare_and_replay_with_atlas_alias(self, tmp_path):
        from conninfpy._compare import compare_command
        from conninfpy.cli import run

        rng = np.random.default_rng(7)
        data_dir = tmp_path / "mats"
        data_dir.mkdir()
        rows = []
        for idx in range(8):
            sid = f"sub-{idx + 1:02d}"
            grp = "HC" if idx < 4 else "ASD"
            m = np.tanh(rng.normal(0.0, 0.25, (100, 100)))
            m = (m + m.T) / 2.0
            np.fill_diagonal(m, 1.0)
            np.save(data_dir / f"{sid}.npy", m)
            rows.append({"subject_id": sid, "diagnosis": grp})
        pheno_path = tmp_path / "pheno.csv"
        pd.DataFrame(rows).to_csv(pheno_path, index=False)

        out_cmp = tmp_path / "cmp_out"
        res_cmp = compare_command(
            data_dir=str(data_dir),
            pheno_path=str(pheno_path),
            out_dir=str(out_cmp),
            group="diagnosis",
            contrast="ASD-HC",
            atlas="schaefer100",
            method="tstat",
            n_permutations=20,
            seed=42,
            use_mp=False,
        )
        assert (out_cmp / "analysis.yaml").is_file()
        assert "schaefer_100_yeo7" in (out_cmp / "analysis.yaml").read_text(encoding="utf-8")
        assert res_cmp["result"]["edges"].is_file()

        out_replay = tmp_path / "replay_out"
        res_replay = run(out_cmp / "analysis.yaml", out_dir=out_replay, force=True)
        assert res_replay["edges"].is_file()
        assert pd.read_csv(res_replay["edges"]).columns.tolist() == pd.read_csv(res_cmp["result"]["edges"]).columns.tolist()
