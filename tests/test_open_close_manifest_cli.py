import os
from pathlib import Path
import subprocess
import sys

import pytest

from conninfpy.loaders.manifest import get_loader


ROOT = Path(__file__).resolve().parents[1]


def test_unknown_loader_has_generic_actionable_hint(monkeypatch):
    # Lab loaders register themselves as soon as any test imports their module;
    # the hint is checked against the core registry only, whatever ran before.
    from conninfpy.loaders import manifest as manifest_module

    core = {
        "NumpyLoader", "CSVDirectoryLoader", "NiftiDirectoryLoader", "AbideSchaeferLoader",
        "FmriprepDerivativesLoader", "TimeseriesDirectoryLoader", "ConnectivityMatrixLoader",
        "ConditionTimeseriesArrayLoader",
    }
    monkeypatch.setattr(
        manifest_module, "_LOADERS",
        {name: cls for name, cls in manifest_module._LOADERS.items() if name in core},
    )
    with pytest.raises(ValueError) as error:
        get_loader("MissingLoader")
    message = str(error.value)
    assert "package.module:ClassName" in message and "register_loader" in message
    assert "apps/utils" not in message and "Zerssen" not in message


def test_open_close_manifest_without_streamlit():
    if not (ROOT / "datasets/demo/open_close/ihb_open_Schaefer200_strategy-4_GSR.npy").exists():
        pytest.skip("repository demo data are not present")
    script = r'''
import sys
from pathlib import Path
import csv
import numpy as np
from conninfpy.loaders import load
root = Path(sys.argv[1])
dataset = load(root / "datasets/open_close.yaml")
expected = (root / "datasets/demo/open_close/subject_order_ihb.txt").read_text().splitlines()
assert dataset.data.shape == (168, 182, 182)
assert dataset.subject_ids == expected + expected
assert len(dataset.atlas.labels) == 182
with (root / "datasets/demo/open_close/schaefer_labels.csv").open() as f:
    roi_ids = [int(row["id"]) for row in csv.DictReader(f)]
assert dataset.atlas.label_ids.tolist() == roi_ids
raw = np.load(root / "datasets/demo/open_close/ihb_open_Schaefer200_strategy-4_GSR.npy", mmap_mode="r")
selected = raw[0][:, np.array(roi_ids[:2]) - 1]
np.testing.assert_allclose(dataset.data[0, 0, 1], np.corrcoef(selected, rowvar=False)[0, 1])
assert not any(k == "streamlit" or k.startswith("streamlit.") for k in sys.modules)
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-c", script, str(ROOT)], cwd=ROOT, env=env,
                   check=True, capture_output=True, text=True)
