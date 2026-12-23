import unittest
import tempfile
import shutil
import os
import re
import numpy as np
import pandas as pd

from conninfpy.loaders import (
    LoadedDataset,
    validate_loaded_dataset,
    NumpyLoader,
    CSVDirectoryLoader
)
from conninfpy.loaders.builtins import ConnectivityMatrixLoader

class TestLoaders(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        
    def test_validation_coherence(self):
        # 1. Successful timeseries validation
        data_ts = np.random.randn(5, 100, 10)  # (subjects, timepoints, rois)
        pheno_ts = pd.DataFrame({"subject_id": [f"sub_{i}" for i in range(5)]})
        ds_ts = LoadedDataset(data=data_ts, pheno=pheno_ts, data_kind="timeseries")
        report = validate_loaded_dataset(ds_ts)
        self.assertTrue(report.ok)
        self.assertEqual(report.summary["n_timepoints"], 100)
        self.assertEqual(report.summary["n_rois"], 10)
        
        # 2. Successful correlation validation
        data_corr = np.array([np.eye(10) for _ in range(5)])
        pheno_corr = pd.DataFrame({"subject_id": [f"sub_{i}" for i in range(5)]})
        ds_corr = LoadedDataset(data=data_corr, pheno=pheno_corr, data_kind="correlation")
        report = validate_loaded_dataset(ds_corr)
        self.assertTrue(report.ok)
        self.assertEqual(report.summary["n_rois"], 10)
        
        # 3. Failed validation: non-square correlation matrices
        data_bad = np.random.randn(5, 10, 8)
        ds_bad = LoadedDataset(data=data_bad, pheno=pheno_corr, data_kind="correlation")
        report = validate_loaded_dataset(ds_bad)
        self.assertFalse(report.ok)
        self.assertTrue(any("not square" in err for err in report.errors))
        
        # 4. Failed validation: asymmetric correlation matrices
        data_asym = np.array([np.random.randn(10, 10) for _ in range(5)])
        ds_asym = LoadedDataset(data=data_asym, pheno=pheno_corr, data_kind="correlation")
        report = validate_loaded_dataset(ds_asym)
        self.assertFalse(report.ok)
        self.assertTrue(any("not symmetric" in err for err in report.errors))

        # 5. Failed validation: mismatched subject counts
        pheno_mismatch = pd.DataFrame({"subject_id": [f"sub_{i}" for i in range(4)]})
        ds_mismatch = LoadedDataset(data=data_corr, pheno=pheno_mismatch, data_kind="correlation")
        report = validate_loaded_dataset(ds_mismatch)
        self.assertFalse(report.ok)
        self.assertTrue(any("Subject count mismatch" in err for err in report.errors))

    def test_numpy_loader(self):
        arr = np.random.randn(10, 50, 50)
        # Symmetrize matrices for correlation
        for i in range(10):
            arr[i] = (arr[i] + arr[i].T) / 2
            
        npy_path = os.path.join(self.temp_dir, "test_data.npy")
        np.save(npy_path, arr)
        
        loader = NumpyLoader(npy_path, data_kind="correlation")
        preview = loader.preview()
        self.assertEqual(preview.n_subjects, 10)
        self.assertEqual(preview.n_rois, 50)
        
        ds = loader.load()
        self.assertEqual(ds.data.shape, (10, 50, 50))
        self.assertEqual(len(ds.pheno), 10)
        self.assertEqual(ds.data_kind, "correlation")

    def test_csv_directory_loader(self):
        # Create a mock directory with subject timeseries CSVs
        for i in range(3):
            df = pd.DataFrame(np.random.randn(100, 5))
            df.to_csv(os.path.join(self.temp_dir, f"sub_{i}_ts_Schaefer100.csv"), index=False, header=False)
            
        loader = CSVDirectoryLoader(self.temp_dir, header=None)
        preview = loader.preview()
        self.assertEqual(preview.n_subjects, 3)
        self.assertEqual(preview.n_timepoints, 100)
        self.assertEqual(preview.n_rois, 5)
        
        ds = loader.load()
        self.assertEqual(ds.data.shape, (3, 100, 5))
        self.assertEqual(ds.subject_ids, ["sub_0", "sub_1", "sub_2"])


class TestExternalPhenoMergeWarnings(unittest.TestCase):
    """An external phenotype table must never disappear silently on load."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        for idx in range(3):
            a = rng.standard_normal((10, 10))
            sym = (a + a.T) / 2.0
            sym = np.clip(sym, -0.95, 0.95)
            np.fill_diagonal(sym, 1.0)
            np.save(os.path.join(self.temp_dir, f"sub-{idx}.npy"), sym)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def _write_pheno(self, name: str, content: str) -> str:
        path = os.path.join(self.temp_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        return path

    def _load(self, pheno_name: str):
        loader = ConnectivityMatrixLoader(
            dir_path=self.temp_dir,
            pheno_path=os.path.join(self.temp_dir, pheno_name),
            data_kind="correlation",
        )
        return loader.load()

    def test_unrecognized_id_column_warns_and_drops(self):
        self._write_pheno("bad.csv", "sub,dx\n0,HC\n1,PT\n2,HC\n")
        ds = self._load("bad.csv")
        self.assertEqual(list(ds.pheno.columns), ["subject_id"])
        self.assertEqual(len(ds.warnings), 1)
        self.assertIn("no recognized subject ID column", ds.warnings[0])
        self.assertIn("subject_id", ds.warnings[0])
        self.assertIn("sub, dx", ds.warnings[0])

    def test_recognized_id_column_merges_without_warning(self):
        self._write_pheno("good.csv", "subject_id,dx\n0,HC\n1,PT\n2,HC\n")
        ds = self._load("good.csv")
        self.assertEqual(list(ds.pheno.columns), ["subject_id", "dx"])
        self.assertEqual(ds.warnings, [])
        self.assertEqual(ds.pheno["dx"].tolist(), ["HC", "PT", "HC"])

    def test_missing_pheno_rows_warn(self):
        self._write_pheno("short.csv", "subject_id,dx\n0,HC\n1,PT\n")
        ds = self._load("short.csv")
        self.assertEqual(len(ds.pheno), 3)
        self.assertTrue(ds.pheno["dx"].isna().any())
        self.assertTrue(any("have no row" in w for w in ds.warnings))
        self.assertTrue(any("short.csv" in w for w in ds.warnings))

    def test_unmatched_pheno_rows_warn(self):
        self._write_pheno("extra.csv", "subject_id,dx\n0,HC\n1,PT\n2,HC\n9,PT\n")
        ds = self._load("extra.csv")
        self.assertEqual(len(ds.pheno), 3)
        self.assertTrue(any("match no loaded subject" in w for w in ds.warnings))

    def test_duplicate_pheno_ids_warn(self):
        self._write_pheno("dup.csv", "subject_id,dx\n0,HC\n0,HC\n1,PT\n2,HC\n")
        ds = self._load("dup.csv")
        self.assertTrue(any("repeats" in w and "subject ID" in w for w in ds.warnings))


class TestSubjectIdExtraction(unittest.TestCase):
    """Subject IDs read from ``sub-`` file names by the directory loaders."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_site_prefixed_labels_survive_and_bids_entities_end_them(self) -> None:
        from conninfpy.loaders.builtins import SUBJECT_REGEX

        cases = {
            "sub-01.npy": "01",
            "sub-01_task-rest_desc-preproc_bold.nii.gz": "01",
            "sub-01_ses-02_run-1_bold.nii.gz": "01",
            "sub-0050142_func_preproc.nii.gz": "0050142",
            "sub-OHSU_0050142_func_preproc.npy": "OHSU_0050142",
            "sub-OHSU_0050142.npy": "OHSU_0050142",
            "sub-CMU_a00004580_func_preproc.nii.gz": "CMU_a00004580",
            "sub-01_fc.tsv": "01",
        }
        for name, label in cases.items():
            with self.subTest(name=name):
                self.assertEqual(re.search(SUBJECT_REGEX, name).group(1), label)

    def test_timeseries_directory_keeps_site_prefixed_ids(self) -> None:
        from conninfpy.loaders import TimeseriesDirectoryLoader

        ids = [f"OHSU_005014{i}" for i in range(2, 6)]
        ages = [21.0, 23.5, 30.0, 19.0]
        for sid in ids:
            np.save(os.path.join(self.temp_dir, f"sub-{sid}_func_preproc.npy"), np.zeros((30, 5)))
        pheno = os.path.join(self.temp_dir, "pheno.csv")
        pd.DataFrame({"subject_id": ids, "age": ages}).to_csv(pheno, index=False)

        ds = TimeseriesDirectoryLoader(dir_path=self.temp_dir, pattern="*.npy", pheno_path=pheno).load()
        self.assertEqual(ds.subject_ids, ids)
        self.assertEqual(ds.pheno["age"].tolist(), ages)
