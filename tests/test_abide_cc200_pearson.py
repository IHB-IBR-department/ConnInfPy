from types import SimpleNamespace

import numpy as np
import pytest

from examples.abide.prepare_cc200 import compute_connectivity, pearson_with_nan, prepare


@pytest.mark.parametrize("n_frames", [3, 10, 78, 296])
def test_pearson_matches_numpy_at_different_lengths(n_frames):
    ts = np.random.default_rng(n_frames).normal(size=(n_frames, 5))
    expected = np.clip(np.corrcoef(ts, rowvar=False), -0.999, 0.999)
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(pearson_with_nan(ts), expected, atol=1e-14)


def test_constant_and_missing_columns_propagate_nan():
    ts = np.array([[1., 3., 5., 1.], [2., 1., 5., np.nan], [3., 2., 5., 3.]])
    actual = pearson_with_nan(ts)
    assert actual[0, 1] == pytest.approx(np.corrcoef(ts[:, :2], rowvar=False)[0, 1])
    assert np.isnan(actual[0, 2:]).all()
    assert np.isnan(actual[2, 1]) and np.isnan(actual[3, 1])
    np.testing.assert_array_equal(np.diag(actual), np.zeros(4))


def test_clipping_and_fisher_z_in_saved_connectivity(tmp_path):
    ts = np.array([[1., 1., -1.], [2., 2., -2.], [3., 3., -3.]])
    path = tmp_path / "series.1D"
    np.savetxt(path, ts)
    matrix, lengths, constant = compute_connectivity({"subject": path}, np.array(["subject"]))
    np.testing.assert_allclose(matrix[0, 0, 1:], np.arctanh([0.999, -0.999]))
    np.testing.assert_array_equal(np.diag(matrix[0]), np.zeros(3))
    np.testing.assert_array_equal(lengths, [3])
    assert not constant.any()


@pytest.mark.parametrize("existing", ["data.npz", "data_roi_table.csv", "data_meta.json"])
def test_prepare_refuses_existing_artifact_before_reading_input(tmp_path, existing):
    artifact = tmp_path / existing
    artifact.write_bytes(b"historical artifact")
    with pytest.raises(SystemExit, match="already exists"):
        prepare(SimpleNamespace(output=tmp_path / "data.npz"))
    assert artifact.read_bytes() == b"historical artifact"


def test_prepare_requires_npz_extension(tmp_path):
    with pytest.raises(SystemExit, match=".npz extension"):
        prepare(SimpleNamespace(output=tmp_path / "data"))
