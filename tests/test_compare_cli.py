"""Comprehensive tests for ``conninfpy compare`` and strict directory alignment."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from conninfpy._compare import (
    _format_tail_direction_label,
    _render_compare_plots,
    _resolve_plot_provenance,
)
from conninfpy.cli import ConfigError, main
from conninfpy.loaders.builtins import ConnectivityMatrixLoader


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_corr_matrix(base: np.ndarray, signal: float, rng: np.random.Generator) -> np.ndarray:
    """Create a symmetric correlation matrix with controlled signal on edge (0, 1)."""
    n = base.shape[0]
    noise = rng.normal(0.0, 0.04, size=(n, n))
    noise = 0.5 * (noise + noise.T)
    np.fill_diagonal(noise, 0.0)
    z = base + noise
    z[0, 1] += signal
    z[1, 0] += signal
    r = np.tanh(z)
    np.fill_diagonal(r, 1.0)
    return r


def _write_two_group_dataset(
    tmp_path: Path,
    *,
    ids: list[str],
    groups: list,
    signals: list[float],
    confound: list[float] | None = None,
    sites: list[str] | None = None,
    file_prefix: str = "sub-",
    seed: int = 123,
    n_rois: int = 6,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    data_dir = tmp_path / "matrices"
    data_dir.mkdir(parents=True, exist_ok=True)
    base = np.zeros((n_rois, n_rois), dtype=float)
    for sid, sig in zip(ids, signals, strict=True):
        mat = _make_corr_matrix(base, sig, rng)
        np.save(data_dir / f"{file_prefix}{sid}.npy", mat)
    df_dict: dict[str, object] = {"participant_id": ids, "group": groups}
    if confound is not None:
        df_dict["age"] = confound
    if sites is not None:
        df_dict["site"] = sites
    pheno_path = tmp_path / "pheno.csv"
    pd.DataFrame(df_dict).to_csv(pheno_path, index=False)
    return data_dir, pheno_path


def _write_paired_long_dataset(
    tmp_path: Path,
    *,
    subjects: list[str],
    deltas: list[float],
    use_file_col: bool = True,
    seed: int = 321,
    n_rois: int = 6,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    data_dir = tmp_path / "paired_matrices"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for subj, delta in zip(subjects, deltas, strict=True):
        subj_base = rng.normal(0.0, 0.15, size=(n_rois, n_rois))
        subj_base = 0.5 * (subj_base + subj_base.T)
        np.fill_diagonal(subj_base, 0.0)
        for cond, eff in (("pre-op", 0.0), ("post-op", delta)):
            fname = f"{subj}_ses-{cond}.npy"
            mat = _make_corr_matrix(subj_base, eff, rng)
            np.save(data_dir / fname, mat)
            row: dict[str, object] = {
                "subject": subj,
                "condition": cond,
                "fd": 0.10 + (0.05 if cond == "post-op" else 0.0),
                "fd_const": 0.25,
                "site": "S1" if int(subj.split("-")[1]) % 2 == 0 else "S2",
            }
            if use_file_col:
                row["matrix_file"] = fname
            else:
                row["scan_id"] = f"{subj}_ses-{cond}"
            rows.append(row)
    pheno_path = tmp_path / "paired_pheno.csv"
    pd.DataFrame(rows).to_csv(pheno_path, index=False)
    return data_dir, pheno_path


class TestStrictIdAndAlignment:
    def test_leading_zeros_preserved_without_coercion(self, tmp_path: Path) -> None:
        ids = ["001", "1", "002", "2", "003", "3"]
        groups = ["A", "B", "A", "B", "A", "B"]
        signals = [0.6, 0.0, 0.5, 0.0, 0.7, 0.0]
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=signals
        )
        loader = ConnectivityMatrixLoader(
            dir_path=str(data_dir),
            pheno_path=str(pheno_path),
            id_col="participant_id",
            strict_ids=True,
            data_kind="correlation",
        )
        ds = loader.load()
        assert ds.subject_ids == ["001", "002", "003", "1", "2", "3"]
        assert ds.pheno["participant_id"].tolist() == ["001", "002", "003", "1", "2", "3"]
        assert ds.pheno["group"].tolist() == ["A", "A", "A", "B", "B", "B"]

    def test_explicit_id_col_tolerates_sub_prefix_on_one_side(self, tmp_path: Path) -> None:
        # A BIDS participants.tsv carries "sub-01" while the files are sub-01.npy,
        # and a prefix on the file side only must not collapse "001" into "1".
        ids = ["001", "1", "002", "2", "003", "3"]
        groups = ["A", "B", "A", "B", "A", "B"]
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=[0.6, 0.0, 0.5, 0.0, 0.7, 0.0]
        )
        df = pd.read_csv(pheno_path, dtype={"participant_id": str})
        df["participant_id"] = "sub-" + df["participant_id"]
        df.to_csv(pheno_path, index=False)
        loader = ConnectivityMatrixLoader(
            dir_path=str(data_dir),
            pheno_path=str(pheno_path),
            id_col="participant_id",
            strict_ids=True,
            data_kind="correlation",
        )
        ds = loader.load()
        assert ds.subject_ids == ["001", "002", "003", "1", "2", "3"]
        assert ds.pheno["participant_id"].tolist() == ["sub-001", "sub-002", "sub-003", "sub-1", "sub-2", "sub-3"]
        assert ds.pheno["group"].tolist() == ["A", "A", "A", "B", "B", "B"]

    def test_unmatched_ids_fail_by_default_and_opt_in_drop_works(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ids = ["01", "02", "03", "04", "05", "06"]
        groups = ["HC", "HC", "HC", "PT", "PT", "PT"]
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=[0.0, 0.0, 0.0, 0.5, 0.5, 0.5]
        )
        # Add an extra matrix file and an extra phenotype row.
        np.save(data_dir / "sub-99.npy", np.eye(6))
        df = pd.read_csv(pheno_path, dtype={"participant_id": str})
        df.loc[len(df)] = ["98", "PT"]
        df.to_csv(pheno_path, index=False)

        rc = main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--dry-run",
            ]
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "Strict ID matching failed" in err
        assert "--drop-unmatched" in err

        rc2 = main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--drop-unmatched",
                "--dry-run",
            ]
        )
        assert rc2 == 0
        out = capsys.readouterr().out
        assert "unmatched_files=1, unmatched_pheno=1" in out

    def test_drop_missing_revalidates_design(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Dropping missing rows leaves only 1 level -> must fail revalidation!
        ids = ["01", "02", "03", "04", "05", "06"]
        groups = ["HC", "HC", "HC", "PT", "PT", "PT"]
        ages = [20.0, 22.0, 24.0, np.nan, np.nan, np.nan]
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=[0.0, 0.0, 0.0, 0.5, 0.5, 0.5], confound=ages
        )
        rc_fail = main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--confounds", "age",
                "--dry-run",
            ]
        )
        assert rc_fail == 1
        assert "--drop-missing" in capsys.readouterr().err

        rc_reval = main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--confounds", "age",
                "--drop-missing",
                "--dry-run",
            ]
        )
        assert rc_reval == 1
        assert "only 1 observed level" in capsys.readouterr().err


class TestStatisticalCorrectnessAndInvariants:
    def test_independent_expected_statistics_and_reversed_contrast(self, tmp_path: Path) -> None:
        ids = [f"s{i:02d}" for i in range(1, 13)]
        groups = ["HC"] * 6 + ["PT"] * 6
        signals = [0.0] * 6 + [0.65] * 6
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=signals, file_prefix=""
        )

        out_fwd = tmp_path / "out_fwd"
        out_rev = tmp_path / "out_rev"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "PT-HC",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "7",
                "--no-mp",
                "--out", str(out_fwd),
            ]
        ) == 0

        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "HC-PT",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "7",
                "--no-mp",
                "--out", str(out_rev),
            ]
        ) == 0

        pv_fwd = np.load(out_fwd / "pvals.npz")
        pv_rev = np.load(out_rev / "pvals.npz")

        # Independent scipy t-statistic on Fisher-z edge (0, 1) with noise.
        mats = np.stack([np.load(data_dir / f"{sid}.npy") for sid in ids], axis=0)
        z_mats = np.arctanh(np.clip(mats, -0.999999, 0.999999))
        expected_t, _ = stats.ttest_ind(z_mats[6:, 0, 1], z_mats[:6, 0, 1], equal_var=True)
        np.testing.assert_allclose(pv_fwd["stat_signed"][0, 1], expected_t, rtol=1e-6, atol=1e-6)
        assert pv_fwd["positive"][0, 1] < 0.05
        assert pv_fwd["negative"][0, 1] > 0.5

        # Reversed contrast flips signed stat and reverses the active tail.
        np.testing.assert_allclose(pv_rev["stat_signed"], -pv_fwd["stat_signed"], atol=1e-12)
        assert pv_rev["negative"][0, 1] < 0.05
        assert pv_rev["positive"][0, 1] > 0.5

    def test_shuffled_ids_preserve_statistics(self, tmp_path: Path) -> None:
        ids = [f"s{i:02d}" for i in range(1, 11)]
        groups = ["A"] * 5 + ["B"] * 5
        signals = [0.0] * 5 + [0.6] * 5
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=signals, file_prefix=""
        )

        # Shuffled phenotype order + filenames in a second directory.
        rng = np.random.default_rng(99)
        perm = rng.permutation(len(ids))
        shuf_dir = tmp_path / "shuf_matrices"
        shuf_dir.mkdir()
        df = pd.read_csv(pheno_path, dtype={"participant_id": str})
        shuf_df = df.iloc[perm].reset_index(drop=True)
        for sid in shuf_df["participant_id"]:
            np.save(shuf_dir / f"{sid}.npy", np.load(data_dir / f"{sid}.npy"))
        shuf_pheno = tmp_path / "shuf_pheno.csv"
        shuf_df.to_csv(shuf_pheno, index=False)

        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        for d, p, o in ((data_dir, pheno_path, out1), (shuf_dir, shuf_pheno, out2)):
            assert main(
                [
                    "compare",
                    "--data", str(d),
                    "--pheno", str(p),
                    "--id-col", "participant_id",
                    "--group", "group",
                    "--contrast", "B-A",
                    "--method", "tstat",
                    "--n-permutations", "199",
                    "--seed", "11",
                    "--no-mp",
                    "--out", str(o),
                ]
            ) == 0

        np.testing.assert_allclose(
            np.load(out1 / "pvals.npz")["stat_signed"],
            np.load(out2 / "pvals.npz")["stat_signed"],
            atol=1e-12,
        )

    def test_numeric_binary_group_behaves_categorically(self, tmp_path: Path) -> None:
        ids = [f"p{i:02d}" for i in range(1, 13)]
        groups = [1] * 6 + [2] * 6
        signals = [0.0] * 6 + [0.65] * 6
        ages = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0]
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path, ids=ids, groups=groups, signals=signals, confound=ages, file_prefix=""
        )

        out_2_1 = tmp_path / "out_2_1"
        out_1_2 = tmp_path / "out_1_2"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "2-1",
                "--confounds", "age",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "5",
                "--no-mp",
                "--out", str(out_2_1),
            ]
        ) == 0
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "1-2",
                "--confounds", "age",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "5",
                "--no-mp",
                "--out", str(out_1_2),
            ]
        ) == 0

        a_cfg = yaml.safe_load((out_2_1 / "analysis.yaml").read_text(encoding="utf-8"))
        assert a_cfg["design"]["interest_reference"] == 1
        pv_21 = np.load(out_2_1 / "pvals.npz")
        pv_12 = np.load(out_1_2 / "pvals.npz")
        assert pv_21["stat_signed"][0, 1] > 2.5
        np.testing.assert_allclose(pv_12["stat_signed"], -pv_21["stat_signed"], atol=1e-12)

        prov = json.loads((out_2_1 / "provenance.json").read_text(encoding="utf-8"))
        assert "group" in prov["data"]["categorical_coding"]
        assert prov["data"]["categorical_coding"]["group"]["reference"] == 1

    def test_paired_long_and_glm_continuous(self, tmp_path: Path) -> None:
        subjects = [f"sub-{i:02d}" for i in range(1, 9)]
        deltas = [0.65] * 8
        data_dir, pheno_path = _write_paired_long_dataset(
            tmp_path, subjects=subjects, deltas=deltas, use_file_col=True
        )
        out_paired = tmp_path / "out_paired"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--paired",
                "--subject-col", "subject",
                "--condition", "condition",
                "--contrast", "post-op-pre-op",
                "--file-col", "matrix_file",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "19",
                "--no-mp",
                "--out", str(out_paired),
            ]
        ) == 0
        pv_p = np.load(out_paired / "pvals.npz")
        assert pv_p["positive"][0, 1] < 0.05
        # Independent scipy paired t-stat check on edge (0, 1).
        df_p = pd.read_csv(pheno_path)
        pre_z = np.arctanh(
            np.stack([np.load(data_dir / f) for f in df_p[df_p["condition"] == "pre-op"]["matrix_file"]])[:, 0, 1]
        )
        post_z = np.arctanh(
            np.stack([np.load(data_dir / f) for f in df_p[df_p["condition"] == "post-op"]["matrix_file"]])[:, 0, 1]
        )
        expected_t_rel, _ = stats.ttest_rel(post_z, pre_z)
        np.testing.assert_allclose(pv_p["stat_signed"][0, 1], expected_t_rel, rtol=1e-6, atol=1e-6)

        # Also test paired using distinct --id-col (scan_id) + --sites (strata_only).
        id_dir, id_pheno = _write_paired_long_dataset(
            tmp_path / "paired_idcol", subjects=subjects, deltas=deltas, use_file_col=False
        )
        out_paired_id = tmp_path / "out_paired_id"
        assert main(
            [
                "compare",
                "--data", str(id_dir),
                "--pheno", str(id_pheno),
                "--paired",
                "--subject-col", "subject",
                "--condition", "condition",
                "--contrast", "post-op-pre-op",
                "--id-col", "scan_id",
                "--sites", "site",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "19",
                "--no-mp",
                "--out", str(out_paired_id),
            ]
        ) == 0
        np.testing.assert_allclose(
            np.load(out_paired_id / "pvals.npz")["stat_signed"][0, 1],
            expected_t_rel,
            rtol=1e-6,
            atol=1e-6,
        )

        # Continuous GLM with confound + explicit site policy (no silent ComBat).
        ids = [f"c{i:02d}" for i in range(1, 13)]
        scores = np.linspace(-1.0, 1.0, 12).tolist()
        ages = [20 + (i % 4) for i in range(12)]
        sites = ["S1"] * 6 + ["S2"] * 6
        g_dir, g_pheno = _write_two_group_dataset(
            tmp_path / "glm",
            ids=ids,
            groups=["X"] * 12,
            signals=[0.5 * s for s in scores],
            confound=ages,
            sites=sites,
            file_prefix="",
        )
        df_g = pd.read_csv(g_pheno)
        df_g["score"] = scores
        df_g.to_csv(g_pheno, index=False)

        out_glm = tmp_path / "out_glm"
        assert main(
            [
                "compare",
                "--data", str(g_dir),
                "--pheno", str(g_pheno),
                "--id-col", "participant_id",
                "--interest", "score",
                "--confounds", "age",
                "--sites", "site",
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "23",
                "--no-mp",
                "--out", str(out_glm),
            ]
        ) == 0
        g_cfg = yaml.safe_load((out_glm / "analysis.yaml").read_text(encoding="utf-8"))
        assert g_cfg["design"]["harmonize"] == "site_dummies_glm"
        pv_g = np.load(out_glm / "pvals.npz")
        assert pv_g["positive"][0, 1] < 0.05
        # Independent OLS t-statistic check for score adjusted for age + site dummy.
        z_g = np.arctanh(
            np.stack([np.load(g_dir / f"{sid}.npy") for sid in ids])[:, 0, 1]
        )
        s_dum = (np.array(sites) == "S2").astype(float)
        X_ols = np.column_stack([np.ones(len(ids)), np.array(scores), np.array(ages), s_dum])
        beta, *_ = np.linalg.lstsq(X_ols, z_g, rcond=None)
        resid = z_g - X_ols @ beta
        dof = len(ids) - X_ols.shape[1]
        s2 = float(resid @ resid) / dof
        cov = s2 * np.linalg.inv(X_ols.T @ X_ols)
        expected_t_glm = float(beta[1] / np.sqrt(cov[1, 1]))
        np.testing.assert_allclose(pv_g["stat_signed"][0, 1], expected_t_glm, rtol=1e-5, atol=1e-5)


class TestValidationGuardsAndConfounding:
    def test_rejects_unwanted_third_level_and_ambiguous_contrast(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ids = ["01", "02", "03", "04", "05", "06"]
        groups = ["A", "A", "B", "B", "C", "C"]
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path / "three", ids=ids, groups=groups, signals=[0.0] * 6
        )
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "B-A",
                "--dry-run",
            ]
        ) == 1
        assert "3 observed levels" in capsys.readouterr().err

        # Ambiguous contrast split: levels ["x", "x-x"] with contrast "x-x-x".
        ids2 = ["01", "02", "03", "04"]
        groups2 = ["x", "x", "x-x", "x-x"]
        d2, p2 = _write_two_group_dataset(
            tmp_path / "ambig", ids=ids2, groups=groups2, signals=[0.0] * 4
        )
        assert main(
            [
                "compare",
                "--data", str(d2),
                "--pheno", str(p2),
                "--group", "group",
                "--contrast", "x-x-x",
                "--dry-run",
            ]
        ) == 1
        assert "Ambiguous --contrast" in capsys.readouterr().err

    def test_rejects_confounding_site_policy_and_paired_guards(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Group perfectly confounded with site.
        ids = [f"s{i:02d}" for i in range(1, 9)]
        groups = ["HC"] * 4 + ["PT"] * 4
        sites = ["S1"] * 4 + ["S2"] * 4
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path / "conf_site", ids=ids, groups=groups, signals=[0.0] * 8, sites=sites
        )
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--sites", "site",
                "--dry-run",
            ]
        ) == 1
        assert "confounded with --sites" in capsys.readouterr().err

        # --harmonize without --sites and ComBat without --confounds.
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--harmonize", "site_dummies_glm",
                "--dry-run",
            ]
        ) == 1
        assert "--harmonize requires --sites" in capsys.readouterr().err

        # ComBat without --confounds rejected; --contrast with --interest rejected.
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--group", "group",
                "--contrast", "PT-HC",
                "--sites", "site",
                "--harmonize", "combat_only",
                "--dry-run",
            ]
        ) == 1
        assert "requires --confounds" in capsys.readouterr().err

        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--interest", "group",
                "--contrast", "PT-HC",
                "--dry-run",
            ]
        ) == 1
        assert "--contrast is not valid" in capsys.readouterr().err

        # Paired without distinct observation key, duplicate pair, incomplete pair, constant confound.
        subjects = ["sub-01", "sub-02", "sub-03", "sub-04"]
        p_dir, p_pheno = _write_paired_long_dataset(
            tmp_path / "p_bad", subjects=subjects, deltas=[0.4] * 4, use_file_col=False
        )
        assert main(
            [
                "compare",
                "--data", str(p_dir),
                "--pheno", str(p_pheno),
                "--paired",
                "--subject-col", "subject",
                "--condition", "condition",
                "--contrast", "post-op-pre-op",
                "--id-col", "subject",
                "--dry-run",
            ]
        ) == 1
        assert "must be distinct" in capsys.readouterr().err

        # Subject-constant confound rejected in paired mode.
        assert main(
            [
                "compare",
                "--data", str(p_dir),
                "--pheno", str(p_pheno),
                "--paired",
                "--subject-col", "subject",
                "--condition", "condition",
                "--contrast", "post-op-pre-op",
                "--id-col", "scan_id",
                "--confounds", "fd_const",
                "--dry-run",
            ]
        ) == 1
        assert "constant within every participant" in capsys.readouterr().err

        # Incomplete pair rejected.
        df_p = pd.read_csv(p_pheno)
        df_p.iloc[:-1].to_csv(p_pheno, index=False)
        (p_dir / "sub-04_ses-post-op.npy").unlink()
        assert main(
            [
                "compare",
                "--data", str(p_dir),
                "--pheno", str(p_pheno),
                "--paired",
                "--subject-col", "subject",
                "--condition", "condition",
                "--contrast", "post-op-pre-op",
                "--id-col", "scan_id",
                "--dry-run",
            ]
        ) == 1
        assert "Incomplete pair" in capsys.readouterr().err

    def test_rejects_3d_stack_and_nonempty_out_without_force(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        stack_file = tmp_path / "stack.npz"
        np.savez(stack_file, matrices=np.zeros((4, 6, 6)))
        pheno = tmp_path / "p.csv"
        pd.DataFrame({"participant_id": ["1", "2", "3", "4"], "group": ["A", "A", "B", "B"]}).to_csv(
            pheno, index=False
        )
        assert main(
            [
                "compare",
                "--data", str(stack_file),
                "--pheno", str(pheno),
                "--group", "group",
                "--contrast", "B-A",
                "--dry-run",
            ]
        ) == 1
        assert "directory" in capsys.readouterr().err

        # Non-empty --out without --force fails without overwriting sentinel file.
        ids = ["01", "02", "03", "04"]
        d_dir, p_path = _write_two_group_dataset(
            tmp_path / "out_guard", ids=ids, groups=["A", "A", "B", "B"], signals=[0, 0, 0.5, 0.5]
        )
        existing_out = tmp_path / "existing_out"
        existing_out.mkdir()
        sentinel = existing_out / "keep.txt"
        sentinel.write_text("precious", encoding="utf-8")
        assert main(
            [
                "compare",
                "--data", str(d_dir),
                "--pheno", str(p_path),
                "--group", "group",
                "--contrast", "B-A",
                "--out", str(existing_out),
            ]
        ) == 1
        assert "pass --force" in capsys.readouterr().err
        assert sentinel.read_text(encoding="utf-8") == "precious"


class TestDryRunReplayAndPlot:
    def test_dry_run_writes_zero_files_and_replay_from_different_cwd(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ids = [f"s{i:02d}" for i in range(1, 11)]
        groups = ["HC"] * 5 + ["PT"] * 5
        signals = [0.0] * 5 + [0.65] * 5
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path / "proj", ids=ids, groups=groups, signals=signals, file_prefix=""
        )
        dry_out = tmp_path / "never_created"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "PT-HC",
                "--method", "tfnbs",
                "--n-permutations", "199",
                "--seed", "42",
                "--out", str(dry_out),
                "--dry-run",
            ]
        ) == 0
        assert not dry_out.exists()
        stdout = capsys.readouterr().out
        for token in ("dry-run", "PT - HC", "site_policy:", "tfnbs", "seed:          42"):
            assert token in stdout

        # Actual run + replay from a completely different working directory.
        out_orig = tmp_path / "out_orig"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "PT-HC",
                "--method", "tfnbs",
                "--n-permutations", "99",
                "--seed", "42",
                "--no-mp",
                "--out", str(out_orig),
            ]
        ) == 0
        assert (out_orig / "manifest.yaml").is_file()
        assert (out_orig / "analysis.yaml").is_file()

        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        out_replay = tmp_path / "out_replay"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "conninfpy.cli",
                "run",
                str(out_orig / "analysis.yaml"),
                "--out",
                str(out_replay),
            ],
            cwd=str(other_cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        pv1 = np.load(out_orig / "pvals.npz")
        pv2 = np.load(out_replay / "pvals.npz")
        np.testing.assert_allclose(pv1["positive"], pv2["positive"], atol=1e-12)
        np.testing.assert_allclose(pv1["negative"], pv2["negative"], atol=1e-12)
        np.testing.assert_allclose(pv1["stat_signed"], pv2["stat_signed"], atol=1e-12)
        pd.testing.assert_frame_equal(
            pd.read_csv(out_orig / "edges.csv"),
            pd.read_csv(out_replay / "edges.csv"),
        )

    def test_plot_renders_separate_per_tail_without_bna_inference(self, tmp_path: Path) -> None:
        ids = [f"s{i:02d}" for i in range(1, 11)]
        groups = ["HC"] * 5 + ["PT"] * 5
        signals = [0.0] * 5 + [0.7] * 5
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path / "plot_case", ids=ids, groups=groups, signals=signals, file_prefix=""
        )
        atlas_csv = tmp_path / "custom_atlas.csv"
        pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "name": [f"R{i}" for i in range(1, 7)],
                "network": ["DMN", "DMN", "FPN", "FPN", "VIS", "VIS"],
                "hemisphere": ["L", "R", "L", "R", "L", "R"],
            }
        ).to_csv(atlas_csv, index=False)

        out_plot = tmp_path / "out_plot"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "PT-HC",
                "--atlas", str(atlas_csv),
                "--method", "tstat",
                "--n-permutations", "199",
                "--seed", "3",
                "--no-mp",
                "--plot",
                "--out", str(out_plot),
            ]
        ) == 0
        assert (out_plot / "connectogram_positive.png").is_file()
        assert (out_plot / "connectogram_negative.png").is_file()
        pos_edges = pd.read_csv(out_plot / "connectogram_positive_edges.csv")
        neg_edges = pd.read_csv(out_plot / "connectogram_negative_edges.csv")
        assert len(pos_edges) >= 1
        assert len(neg_edges) == 0
        custom_nodes = pd.read_csv(out_plot / "connectogram_positive_nodes.csv")
        assert custom_nodes["label"].tolist() == [f"R{i}" for i in range(1, 7)]

        # Minimal fallback without atlas also works without inventing BNA nodes.
        out_no_atlas = tmp_path / "out_no_atlas"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--group", "group",
                "--contrast", "PT-HC",
                "--method", "tstat",
                "--tested-tail", "positive",
                "--n-permutations", "199",
                "--seed", "3",
                "--no-mp",
                "--plot",
                "--out", str(out_no_atlas),
            ]
        ) == 0
        assert (out_no_atlas / "connectogram_positive.png").is_file()
        assert not (out_no_atlas / "connectogram_negative.png").exists()
        nodes = pd.read_csv(out_no_atlas / "connectogram_positive_nodes.csv")
        assert nodes["id"].tolist() == [f"roi_{i}" for i in range(1, 7)]

    def test_plot_does_not_average_asymmetric_pvals_and_verifies_provenance(
        self, tmp_path: Path
    ) -> None:
        # 1) Asymmetric p-values across triangles (0.01 vs 0.08, mean 0.045 < alpha=0.05)
        # MUST fail in shared _validate_matrix rather than being averaged across alpha.
        asym_dir = tmp_path / "asym_plot"
        asym_dir.mkdir()
        pos = np.ones((4, 4), dtype=float)
        neg = np.ones((4, 4), dtype=float)
        pos[0, 1] = 0.01
        pos[1, 0] = 0.08
        np.savez(asym_dir / "pvals.npz", positive=pos, negative=neg)
        (asym_dir / "provenance.json").write_text(
            json.dumps(
                {
                    "alpha": 0.05,
                    "results": {
                        "result": {
                            "method": "tstat",
                            "inference_unit": "edge",
                            "correction": "permutation_max",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="asymmetric"):
            _render_compare_plots(
                asym_dir,
                {"alpha": 0.05, "inference": {"method": "tstat"}},
                None,
                "group: PT - HC",
                "positive",
                mode="group",
                target_val="PT",
                ref_val="HC",
            )

        # 2) Supported-method provenance checks reject inconsistent unit, correction, or alpha.
        with pytest.raises(ConfigError, match="inference_unit"):
            _resolve_plot_provenance(
                {
                    "alpha": 0.05,
                    "results": {"result": {"method": "tfnbs", "inference_unit": "component", "correction": "permutation_max"}},
                },
                {"alpha": 0.05, "inference": {"method": "tfnbs"}},
                None,
            )
        with pytest.raises(ConfigError, match="correction"):
            _resolve_plot_provenance(
                {
                    "alpha": 0.05,
                    "results": {"result": {"method": "nbs", "inference_unit": "component", "correction": "unknown"}},
                },
                {"alpha": 0.05, "inference": {"method": "nbs"}},
                None,
            )
        with pytest.raises(ConfigError, match="alpha"):
            _resolve_plot_provenance(
                {
                    "alpha": 0.01,
                    "results": {"result": {"method": "tfnbs", "inference_unit": "edge", "correction": "permutation_max"}},
                },
                {"alpha": 0.05, "inference": {"method": "tfnbs"}},
                None,
            )
        assert _resolve_plot_provenance(
            {
                "alpha": 0.05,
                "results": {"result": {"method": "cnbs", "inference_unit": "block", "correction": "bh"}},
            },
            {"alpha": 0.05, "inference": {"method": "cnbs"}},
            None,
        ) == (0.05, "block", "bh", "adjusted")

        # 3) Unknown or raw methods do NOT silently default to 'edge' or 'adjusted'.
        assert _resolve_plot_provenance(
            {"alpha": 0.05, "results": {"result": {"method": "raw"}}},
            {"alpha": 0.05, "inference": {"method": "raw"}},
            None,
        ) == (0.05, "unknown", "unknown", "raw")
        assert _resolve_plot_provenance(
            {"alpha": 0.05, "results": {"result": {"method": "custom_external"}}},
            {"alpha": 0.05},
            None,
        ) == (0.05, "unknown", "unknown", "unknown")

    def test_plot_continuous_interest_labels_describe_slope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = [f"m{i:02d}" for i in range(1, 13)]
        scores = np.linspace(-1.0, 1.0, 12).tolist()
        data_dir, pheno_path = _write_two_group_dataset(
            tmp_path / "glm_plot",
            ids=ids,
            groups=["X"] * 12,
            signals=[0.55 * s for s in scores],
            file_prefix="",
        )
        df = pd.read_csv(pheno_path)
        df["age"] = scores
        df.to_csv(pheno_path, index=False)

        captured_titles: list[str] = []
        import conninfpy.plot.external as ext_mod

        orig_plot = ext_mod.plot_external_connectogram

        def _spy_plot(data, ax=None):
            out_ax = orig_plot(data, ax=ax)
            orig_set_title = out_ax.set_title

            def _record_title(label, *args, **kwargs):
                captured_titles.append(str(label))
                return orig_set_title(label, *args, **kwargs)

            out_ax.set_title = _record_title  # type: ignore[method-assign]
            return out_ax

        monkeypatch.setattr(ext_mod, "plot_external_connectogram", _spy_plot)

        out_glm_plot = tmp_path / "out_glm_plot"
        assert main(
            [
                "compare",
                "--data", str(data_dir),
                "--pheno", str(pheno_path),
                "--id-col", "participant_id",
                "--interest", "age",
                "--method", "tstat",
                "--n-permutations", "99",
                "--seed", "17",
                "--no-mp",
                "--plot",
                "--out", str(out_glm_plot),
            ]
        ) == 0
        assert (out_glm_plot / "connectogram_positive.png").is_file()
        assert (out_glm_plot / "connectogram_negative.png").is_file()
        assert len(captured_titles) == 2
        for title in captured_titles:
            assert "slope" in title
            assert "TARGET > REF" not in title
            assert "TARGET < REF" not in title
        assert "higher age -> higher connectivity" in captured_titles[0]
        assert "higher age -> lower connectivity" in captured_titles[1]
        assert "TARGET > REF" not in _format_tail_direction_label(
            "positive", mode="interest", contrast_desc="age", interest_col="age"
        )


class TestRealLocalAbideAndIhbPrepOnly:
    def test_abide_mini_prep_and_dry_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from conninfpy.loaders import load as load_ds

        ds_abide = load_ds(REPO_ROOT / "datasets" / "abide_mini.yaml")
        mats = np.asarray(ds_abide.data)
        file_ids = [str(x) for x in ds_abide.subject_ids]
        pheno_full = pd.read_csv(
            REPO_ROOT / "datasets" / "demo" / "ABIDE_mini" / "ABIDE1_Phenotypic_mini.csv"
        )
        # Pick 8 finite matrices across 2 sites & both DX_GROUP levels (numeric 1/2).
        finite_idx = [i for i in range(len(file_ids)) if np.isfinite(mats[i]).all()]
        sub_ids = {file_ids[i]: mats[i] for i in finite_idx}
        sub_df = pheno_full[pheno_full["FILE_ID"].isin(sub_ids)].copy()
        pick = pd.concat(
            [
                sub_df[(sub_df["SITE_ID"] == "OHSU") & (sub_df["DX_GROUP"] == 1)].head(2),
                sub_df[(sub_df["SITE_ID"] == "OHSU") & (sub_df["DX_GROUP"] == 2)].head(2),
                sub_df[(sub_df["SITE_ID"] == "KKI") & (sub_df["DX_GROUP"] == 1)].head(2),
                sub_df[(sub_df["SITE_ID"] == "KKI") & (sub_df["DX_GROUP"] == 2)].head(2),
            ],
            ignore_index=True,
        )
        assert len(pick) == 8
        abide_dir = tmp_path / "abide_dir"
        abide_dir.mkdir()
        for fid in pick["FILE_ID"]:
            np.save(abide_dir / f"{fid}.npy", sub_ids[fid])
        pheno_sub = tmp_path / "abide_pheno.csv"
        pick.to_csv(pheno_sub, index=False)
        assert main(
            [
                "compare",
                "--data", str(abide_dir),
                "--pheno", str(pheno_sub),
                "--id-col", "FILE_ID",
                "--group", "DX_GROUP",
                "--contrast", "1-2",
                "--confounds", "AGE_AT_SCAN", "func_mean_fd",
                "--sites", "SITE_ID",
                "--atlas", "schaefer_100_yeo7",
                "--seed", "42",
                "--dry-run",
            ]
        ) == 0
        out = capsys.readouterr().out
        assert "DX_GROUP: 1 - 2" in out
        assert "site_dummies_glm" in out
        assert "100 (scale=correlation)" in out
        assert "atlas:         schaefer_100_yeo7" in out

        assert main(
            [
                "compare",
                "--data", str(abide_dir),
                "--pheno", str(pheno_sub),
                "--id-col", "FILE_ID",
                "--interest", "AGE_AT_SCAN",
                "--confounds", "func_mean_fd",
                "--sites", "SITE_ID",
                "--atlas", "schaefer_100_yeo7",
                "--seed", "42",
                "--dry-run",
            ]
        ) == 0
        out_glm = capsys.readouterr().out
        assert "AGE_AT_SCAN (positive = higher AGE_AT_SCAN)" in out_glm
        assert "site_dummies_glm" in out_glm

    def test_ihb_open_close_paired_prep_and_dry_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ihb_root = REPO_ROOT / "datasets" / "demo" / "open_close"
        subj_list = [
            line.strip()
            for line in (ihb_root / "subject_order_ihb.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][:4]
        ihb_dir = tmp_path / "ihb_dir"
        ihb_dir.mkdir()
        pheno_ihb = tmp_path / "ihb_pheno.csv"
        # Load open_close.yaml in an isolated subprocess so OpenCloseLoader import
        # does not mutate the parent pytest process's global _LOADERS registry.
        prep_script = (
            "import sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from conninfpy.loaders import load as load_ds\n"
            "repo = Path(sys.argv[1])\n"
            "ihb_dir = Path(sys.argv[2])\n"
            "pheno_out = Path(sys.argv[3])\n"
            "subjs = sys.argv[4:]\n"
            "ds = load_ds(repo / 'datasets' / 'open_close.yaml')\n"
            "open_m = (ds.pheno['condition'] == 'open').to_numpy()\n"
            "close_m = (ds.pheno['condition'] == 'close').to_numpy()\n"
            "open_by = {str(s): ds.data[i] for i, s in enumerate(ds.subject_ids) if open_m[i]}\n"
            "close_by = {str(s): ds.data[i] for i, s in enumerate(ds.subject_ids) if close_m[i]}\n"
            "rows = []\n"
            "for sid in subjs:\n"
            "    for cond, mat in (('open', open_by[sid]), ('close', close_by[sid])):\n"
            "        fn = f'{sid}_ses-{cond}.npy'\n"
            "        np.save(ihb_dir / fn, mat)\n"
            "        rows.append({'participant': sid, 'condition': cond, 'file': fn})\n"
            "pd.DataFrame(rows).to_csv(pheno_out, index=False)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", prep_script, str(REPO_ROOT), str(ihb_dir), str(pheno_ihb), *subj_list],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        atlas_csv = ihb_root / "schaefer_labels.csv"

        assert main(
            [
                "compare",
                "--data", str(ihb_dir),
                "--pheno", str(pheno_ihb),
                "--paired",
                "--subject-col", "participant",
                "--condition", "condition",
                "--contrast", "open-close",
                "--file-col", "file",
                "--atlas", str(atlas_csv),
                "--seed", "42",
                "--dry-run",
            ]
        ) == 0
        out = capsys.readouterr().out
        assert "open - close within participant" in out
        assert "4 complete pairs" in out
        assert "182 (scale=correlation)" in out
