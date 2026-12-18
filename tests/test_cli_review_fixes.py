"""Regression tests for the CLI robustness fixes of the 2026-12-18 branch review.

Each test pins one behaviour that used to end in a traceback, a misleading message or a
silently wrong default: path-type errors, unknown atlas names, relative atlas paths, the
repeated-measures layout, a paired design's duplicate-ID warning and the ComBat ratio flag.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from conninfpy._cli_tools import (
    _parse_edge_args,
    _without_spurious_duplicate_warning,
    init_config,
    init_manifest,
)
from conninfpy._version import __version__
from conninfpy.cli import ConfigError, _atlas, main


def _tiny_atlas_csv(path: Path) -> Path:
    path.write_text(
        "roi_id,name,network,hemisphere,x,y,z\n1,A,Net,L,0,0,0\n2,B,Net,R,0,0,0\n",
        encoding="utf-8",
    )
    return path


def _dataset(pheno: pd.DataFrame, n_obs: int, condition_column=None):
    return SimpleNamespace(
        data=np.zeros((n_obs, 12, 3)), pheno=pheno, data_kind="fisher_z",
        condition_column=condition_column,
    )


def test_version_flag_prints_the_package_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert f"conninfpy {__version__}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["run", "{dir}", "--dry-run"], "Is a directory"),
        (["init", "--manifest", "{dir}"], "Is a directory"),
        (["init-manifest", "--data-dir", "{file}"], "Data directory not found"),
        (["init-manifest", "--data-dir", "{missing}"], "Data directory not found"),
    ],
)
def test_wrong_path_type_is_a_clean_cli_error(tmp_path, capsys, argv, expected):
    args = [a.format(dir=tmp_path, file=__file__, missing=tmp_path / "nope") for a in argv]
    assert main(args) == 1
    err = capsys.readouterr().err
    assert err.startswith("conninfpy: error:") and expected in err
    assert "Traceback" not in err


def test_init_manifest_rejects_an_unknown_atlas_name(tmp_path):
    with pytest.raises(ValueError, match="not a built-in atlas and not an existing file"):
        init_manifest(data_dir=tmp_path, atlas="nosuch")


def test_init_manifest_sees_data_below_a_top_level_participants_file(tmp_path):
    func = tmp_path / "sub-01" / "func"
    func.mkdir(parents=True)
    pd.DataFrame(np.zeros((12, 3))).to_csv(
        func / "sub-01_task-rest_desc-simple_timeseries.tsv", sep="\t", header=False, index=False
    )
    pheno = tmp_path / "participants.tsv"
    pd.DataFrame({"subject_id": ["sub-01"]}).to_csv(pheno, sep="\t", index=False)

    text = init_manifest(data_dir=tmp_path, pheno_path=pheno)
    assert "loader: TimeseriesDirectoryLoader" in text
    assert yaml.safe_load(text)["params"]["pattern"] == "*.tsv"


def test_unknown_atlas_name_lists_the_builtin_names(tmp_path):
    with pytest.raises(ConfigError) as error:
        _atlas("nosuchatlas", None, tmp_path, 3)
    message = str(error.value)
    assert "bna_246" in message and "schaefer_200_yeo7" in message
    assert str(tmp_path) in message and "working directory" in message


def test_atlas_path_falls_back_to_the_working_directory(tmp_path, monkeypatch):
    _tiny_atlas_csv(tmp_path / "atlas.csv")
    monkeypatch.chdir(tmp_path)
    configs = tmp_path / "configs"
    configs.mkdir()
    atlas = _atlas("atlas.csv", None, configs, 2)
    assert list(atlas.labels) == ["A", "B"]
    # The analysis file's own directory still wins when both exist.
    _tiny_atlas_csv(configs / "atlas.csv").write_text(
        "roi_id,name,network,hemisphere,x,y,z\n1,C,Net,L,0,0,0\n2,D,Net,R,0,0,0\n", encoding="utf-8"
    )
    assert list(_atlas("atlas.csv", None, configs, 2).labels) == ["C", "D"]


def test_init_treats_two_observations_per_subject_as_a_paired_design(tmp_path, monkeypatch):
    pheno = pd.DataFrame({
        "subject_id": ["s1", "s1", "s2", "s2"],
        "group": ["rest", "task", "rest", "task"],
    })
    dataset = _dataset(pheno, n_obs=4)
    monkeypatch.setattr("conninfpy.loaders.load", lambda _: dataset)
    out = tmp_path / "analysis.yaml"
    init_config(tmp_path / "input.yaml", out_path=out)
    design = yaml.safe_load(out.read_text())["design"]
    assert design == {"type": "paired", "condition": "group", "levels": ["rest", "task"], "subject": "subject_id"}
    assert "subjects=2 (observations=4)" in out.read_text()


def test_init_keeps_two_independent_groups_as_two_sample(tmp_path, monkeypatch):
    pheno = pd.DataFrame({"subject_id": ["s1", "s2", "s3", "s4"], "group": ["hc", "hc", "pat", "pat"]})
    dataset = _dataset(pheno, n_obs=4)
    monkeypatch.setattr("conninfpy.loaders.load", lambda _: dataset)
    out = tmp_path / "analysis.yaml"
    init_config(tmp_path / "input.yaml", out_path=out)
    assert yaml.safe_load(out.read_text())["design"]["type"] == "two-sample"


def test_paired_template_without_a_condition_column_explains_the_layout(tmp_path, monkeypatch):
    pheno = pd.DataFrame({"subject_id": ["s1", "s2"], "group": ["hc", "pat"]})
    dataset = _dataset(pheno, n_obs=2)
    monkeypatch.setattr("conninfpy.loaders.load", lambda _: dataset)
    out = tmp_path / "analysis.yaml"
    init_config(tmp_path / "input.yaml", out_path=out, design_type="paired")
    text = out.read_text()
    assert yaml.safe_load(text)["design"]["condition"] == "CONDITION_COL"
    assert "No column with two observations per subject" in text
    assert "dir_paths" in text


def test_duplicate_id_warning_is_dropped_only_for_a_declared_paired_condition():
    warning = "Duplicate subject IDs detected, but no valid condition_column is specified."
    pheno = pd.DataFrame({"subject_id": ["s1", "s1"], "cond": ["a", "b"]})
    dataset = SimpleNamespace(pheno=pheno)
    paired = {"design": {"type": "paired", "condition": "cond"}}
    assert _without_spurious_duplicate_warning([warning, "other"], dataset, paired) == ["other"]
    two_sample = {"design": {"type": "two-sample", "condition": "cond"}}
    assert _without_spurious_duplicate_warning([warning], dataset, two_sample) == [warning]
    missing_column = {"design": {"type": "paired", "condition": "nope"}}
    assert _without_spurious_duplicate_warning([warning], dataset, missing_column) == [warning]


def test_combat_flag_distinguishes_growth_from_partial_removal(monkeypatch):
    from conninfpy import _analysis_stages as stages

    monkeypatch.setattr(stages, "_record_site_interest_association", lambda state, diag: None)

    def flags_for(ratio):
        def fake_harmonize(Y, *, sites, preserve, missing):
            return SimpleNamespace(
                Y_adjusted=Y,
                diagnostics={"between_site_variance_ratio_after_over_before": ratio},
            )

        monkeypatch.setattr(stages, "combat_harmonize", fake_harmonize)
        state = SimpleNamespace(
            strategy=stages.COMBAT_SITE_DUMMIES_GLM, preserve=None, confounds=np.zeros((4, 1)),
            flags=[], sites=np.array(["a", "a", "b", "b"]), Y=np.zeros((4, 3, 3)), missing="raise",
        )
        stages._run_combat(state)
        return [f for f in state.flags if f.startswith("ComBat ") and "between-site variance" in f]

    assert any("removed less than half" in f and "0.750" in f for f in flags_for(0.75))
    assert any("increased between-site variance" in f and "4.679" in f for f in flags_for(4.679))
    assert not any("between-site variance" in f for f in flags_for(0.5))


def test_invalid_influence_edge_token_names_the_token():
    with pytest.raises(ValueError, match="Invalid edge token 'a:b'; expected two integers"):
        _parse_edge_args("a:b", None)
    assert _parse_edge_args("0:1, 2-3", None) == [(0, 1), (2, 3)]


def test_row_mismatch_error_points_to_per_condition_folders():
    from conninfpy.connectivity import connectivity_from_dataset

    pheno = pd.DataFrame({"subject_id": ["s1", "s1", "s2"], "condition": ["a", "b", "a"]})
    dataset = SimpleNamespace(
        data=np.zeros((2, 12, 3)), pheno=pheno, data_kind="timeseries", provenance={},
        warnings=["Phenotype table pheno.tsv repeats 2 subject ID value(s) (s1, s2); the merge duplicates rows for those subjects."],
    )
    with pytest.raises(ValueError) as error:
        connectivity_from_dataset(dataset)
    message = str(error.value)
    assert message.startswith("Phenotype rows must match time-series observations.")
    assert "one folder per condition" in message
