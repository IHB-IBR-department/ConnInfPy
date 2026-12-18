"""Regression tests for `conninfpy run` option validation, the recorded dataset atlas and the
action-bar space reserved while a run can be cancelled (2026-12-18 branch review).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conninfpy._cli_tools import interpret_outputs
from conninfpy.atlas.metadata import AtlasInfo
from conninfpy.cli import ConfigError, _dataset_atlas_reference, run


REPO = Path(__file__).resolve().parents[1]


def _tiny_study(tmp_path: Path, *, with_atlas: bool = True) -> Path:
    """12 subjects x 5 ROIs Fisher-z matrices, two groups, optionally a CSV atlas from the manifest."""
    rng = np.random.default_rng(3)
    matrices = rng.normal(0.0, 0.2, size=(12, 5, 5))
    matrices = np.triu(matrices, 1) + np.transpose(np.triu(matrices, 1), (0, 2, 1))
    np.save(tmp_path / "stack.npy", matrices)
    pd.DataFrame({"subject_id": [f"s{i}" for i in range(12)], "group": ["hc"] * 6 + ["pat"] * 6}).to_csv(
        tmp_path / "pheno.csv", index=False
    )
    paths = {"data_path": "stack.npy", "pheno_path": "pheno.csv"}
    if with_atlas:
        pd.DataFrame({
            "roi_id": range(1, 6), "name": [f"ROI_{i}" for i in range(1, 6)],
            "network": ["NetA"] * 3 + ["NetB"] * 2, "hemisphere": ["L"] * 3 + ["R"] * 2,
            "x": [0.0] * 5, "y": [0.0] * 5, "z": [0.0] * 5,
        }).to_csv(tmp_path / "atlas.csv", index=False)
        paths["atlas_metadata"] = "atlas.csv"
    (tmp_path / "manifest.yaml").write_text(
        "schema_version: 1\nname: tiny\nloader: NumpyLoader\n"
        f"paths: {json.dumps(paths)}\nparams: {{data_kind: fisher_z}}\n",
        encoding="utf-8",
    )
    return tmp_path / "manifest.yaml"


def _analysis(tmp_path: Path, design: str = "two-sample", **inference) -> Path:
    config = {
        "data": "manifest.yaml",
        "design": {"type": design, "group": "group", "levels": ["hc", "pat"]},
        "inference": {"method": "tstat", "n_permutations": 20, "rng": 1, **inference},
        "alpha": 0.05,
        "output": "out",
    }
    path = tmp_path / "analysis.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("dry_run", [True, False])
def test_zero_permutations_is_rejected_before_the_engine_runs(tmp_path, dry_run):
    analysis = _analysis(tmp_path)
    _tiny_study(tmp_path)
    with pytest.raises(ConfigError, match=r"--n-permutations must be an integer >= 1; got 0"):
        run(analysis, dry_run=dry_run, n_permutations=0, use_mp=False)
    assert not (tmp_path / "out").exists()


def test_permutation_count_in_the_file_is_validated_too(tmp_path):
    _tiny_study(tmp_path)
    analysis = _analysis(tmp_path, n_permutations=0)
    with pytest.raises(ConfigError, match=r"inference.n_permutations must be an integer >= 1; got 0"):
        run(analysis, dry_run=True)


def test_unknown_method_fails_the_dry_run(tmp_path):
    _tiny_study(tmp_path)
    analysis = _analysis(tmp_path)
    with pytest.raises(ConfigError, match="method 'nosuch' is not a ConnInfPy method"):
        run(analysis, dry_run=True, method="nosuch")
    # The pairwise engine does take the parametric baselines: the same call stays valid.
    run(analysis, dry_run=True, method="bonferroni", use_mp=False)


def test_parametric_baselines_are_rejected_for_a_glm_design_early(tmp_path):
    _tiny_study(tmp_path)
    glm = tmp_path / "glm.yaml"
    glm.write_text(json.dumps({
        "data": "manifest.yaml",
        "design": {"type": "glm", "interest": "group"},
        "inference": {"method": "bonferroni", "n_permutations": 20},
        "alpha": 0.05, "output": "glm_out",
    }), encoding="utf-8")
    with pytest.raises(ConfigError, match="not supported in the GLM pipeline"):
        run(glm, dry_run=True)


def test_dataset_atlas_reference_is_recorded_and_interpret_reloads_it(tmp_path, capsys):
    _tiny_study(tmp_path)
    written = run(_analysis(tmp_path), use_mp=False)
    provenance = json.loads(Path(written["provenance"]).read_text(encoding="utf-8"))
    assert provenance["resolved_atlas"] == {"kind": "csv", "path": str((tmp_path / "atlas.csv").resolve())}

    out = Path(written["provenance"]).parent
    interpret_outputs(out, no_plots=True)
    assert "network_summary.csv" in {path.name for path in (out / "interpretation").iterdir()}
    assert "no atlas specified" not in capsys.readouterr().err


def test_explicit_analysis_file_atlas_is_not_recorded_twice(tmp_path):
    _tiny_study(tmp_path)
    analysis = _analysis(tmp_path)
    config = json.loads(analysis.read_text(encoding="utf-8"))
    config["atlas"] = "atlas.csv"
    analysis.write_text(json.dumps(config), encoding="utf-8")
    written = run(analysis, use_mp=False)
    provenance = json.loads(Path(written["provenance"]).read_text(encoding="utf-8"))
    assert provenance["resolved_atlas"] is None
    assert provenance["config"]["atlas"] == "atlas.csv"


def test_cerebellum_is_announced_as_skipped_when_no_atlas_resolves(tmp_path, capsys):
    _tiny_study(tmp_path, with_atlas=False)
    written = run(_analysis(tmp_path), use_mp=False)
    provenance = json.loads(Path(written["provenance"]).read_text(encoding="utf-8"))
    assert provenance["resolved_atlas"] is None
    interpret_outputs(Path(written["provenance"]).parent, cerebellum="anatom", no_plots=True)
    assert "SUIT cerebellar companion is skipped" in capsys.readouterr().err


def test_only_a_reloadable_atlas_is_referenced():
    in_memory = AtlasInfo(labels=["a", "b"], networks=["net", "net"], source="made up for the test")
    assert _dataset_atlas_reference(in_memory) is None
    assert _dataset_atlas_reference(None) is None
    bundled = AtlasInfo.schaefer_100_yeo7()
    assert _dataset_atlas_reference(bundled) == {"kind": "builtin", "name": "schaefer_100_yeo7"}
    # A filtered atlas must not point at the full table it was cut from.
    filtered = AtlasInfo(labels=bundled.labels[:40], networks=bundled.networks[:40], source=bundled.source)
    assert _dataset_atlas_reference(filtered) is None


def test_action_bar_reserves_a_second_row_while_a_run_can_be_cancelled():
    css = (REPO / "conninfpy" / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert ".st-key-analysis_actions:has(.st-key-cancel_inference_btn) { height: 6.5rem; }" in css
    assert (
        '[data-testid="stAppViewContainer"]:has(.st-key-analysis_actions .st-key-cancel_inference_btn) '
        '[data-testid="stMain"]' in css
    )
