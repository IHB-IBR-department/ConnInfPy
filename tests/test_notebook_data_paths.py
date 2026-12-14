import json
from pathlib import Path

import numpy as np
import pytest

from conninfpy import AtlasInfo

ROOT = Path(__file__).resolve().parents[1]


def cell(filename, ident):
    obj = json.loads((ROOT / 'examples/notebooks' / filename).read_text())
    return ''.join(next(c['source'] for c in obj['cells'] if c.get('id') == ident))


def prepared(path, rule='pearson_population_v2_clip_0.999_fisher_z'):
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.zeros((3, 2, 2)); y[1, 0, 1] = np.nan
    np.savez(path, connectivity_z=y, group=[1., 0., 0.], age=[10., 11., 12.],
             sex=[1., 1., 2.], mean_fd=[.1, .2, .3], site=['a', 'b', 'a'],
             network_order=['test'], net_labels=[0, 0], roi_names=['r1', 'r2'],
             connectivity_rule_id=rule, complete_case_mask=[True, False, True],
             covariate_complete_mask=[True, True, True])


def test_abide_notebook_prefers_explicit_correctly_filters_and_reports_rule(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'data'
    default = root / 'results/abide/cc200/abide_cc200_prepared_v2.npz'
    explicit = tmp_path / 'other.npz'
    prepared(default); prepared(explicit, 'historical_unknown')
    monkeypatch.setenv('CONNINFPY_DATA', str(root))
    monkeypatch.setenv('CONNINFPY_ABIDE_PREPARED', str(explicit))
    context = {'Path': Path, 'np': np, 'AtlasInfo': AtlasInfo}
    exec(cell('11_abide_multisite_demo.ipynb', 'ddb2de5d'), context)
    assert context['DATA_FILE'] == explicit and context['Y'].shape == (2, 2, 2)
    assert 'not verified as corrected' in capsys.readouterr().out
    monkeypatch.delenv('CONNINFPY_ABIDE_PREPARED')
    exec(cell('11_abide_multisite_demo.ipynb', 'ddb2de5d'), context)
    assert context['DATA_FILE'] == default and context['Y'].shape[0] == 2
    assert 'not verified as corrected' not in capsys.readouterr().out


def test_abide_notebook_does_not_auto_select_historical(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CONNINFPY_DATA', str(tmp_path / 'data'))
    monkeypatch.delenv('CONNINFPY_ABIDE_PREPARED', raising=False)
    prepared(tmp_path / 'examples/abide/results/cc200/abide_cc200_prepared.npz')
    with pytest.raises(FileNotFoundError, match='network partition'):
        exec(cell('11_abide_multisite_demo.ipynb', 'ddb2de5d'), {'Path': Path, 'np': np, 'AtlasInfo': AtlasInfo})


def test_two_task_notebook_prefers_external_and_falls_back(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv('CONNINFPY_DATA', str(tmp_path))
    code = cell('07_two_task_example.ipynb', '478531f83243b32f').split('HAS_REFERENCE_DATA')[0]
    context = {'Path': Path, 'os': os}
    exec(code, context)
    assert context['path_to_data'] == context['legacy_data']
    folder = tmp_path / 'datasets/02_BLOCK_VAR_HRF_SNR05_CORRDIFF'
    folder.mkdir(parents=True)
    (folder / 'Task_A.mat').touch()
    exec(code, context)
    assert context['path_to_data'] == folder
