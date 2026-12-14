from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from conninfpy._cli_tools import init_config, interpret_outputs, run_qc
from conninfpy._shared.preflight import preflight_facts
from conninfpy.cli import build_analysis
from conninfpy.loaders.base import LoadedDataset
from conninfpy.loaders.manifest import drop_subjects_with_missing


@pytest.mark.parametrize('values', [['yes', 'no'], ['01', '02'], [1, 2]])
def test_init_preserves_types_and_is_row_order_independent(tmp_path, monkeypatch, values):
    pheno = pd.DataFrame({'group': [*values, *values]})
    dataset = SimpleNamespace(pheno=pheno, data=np.zeros((4, 3, 3)), data_kind='fisher_z', condition_column=None)
    monkeypatch.setattr('conninfpy.loaders.load', lambda _: dataset)
    out = tmp_path / 'analysis.yaml'
    init_config(tmp_path / 'input.yaml', out_path=out, design_type='two-sample')
    original = yaml.safe_load(out.read_text())['design']['levels']
    dataset.pheno = pheno.iloc[::-1].reset_index(drop=True)
    init_config(tmp_path / 'input.yaml', out_path=out, design_type='two-sample', force=True)
    assert yaml.safe_load(out.read_text())['design']['levels'] == original
    assert all(type(v) is type(values[0]) for v in original)
    init_config(tmp_path / 'input.yaml', out_path=out, design_type='two-sample', levels=values, force=True)
    assert yaml.safe_load(out.read_text())['design']['levels'] == values
    init_config(tmp_path / 'input.yaml', out_path=out, design_type='two-sample', levels=values[::-1], force=True)
    assert yaml.safe_load(out.read_text())['design']['levels'] == values[::-1]


def test_init_requires_explicit_choice_among_more_than_two():
    from conninfpy._cli_tools import _init_levels
    with pytest.raises(ValueError, match='exactly two'):
        _init_levels(['a', 'b', 'c'], None)
    assert _init_levels(['a', 'b', 'c'], ['c', 'a']) == ['c', 'a']


def test_cleanup_preserves_duplicate_and_missing_evidence():
    data = np.zeros((4, 3, 3))
    data[0, 0, 1] = data[0, 1, 0] = np.nan
    pheno = pd.DataFrame({'subject_id': ['s1', 's1', 's2', 's2'],
                          'condition': ['open', 'open', 'open', 'close']})
    ds = LoadedDataset(data, pheno, 'fisher_z', subject_ids=pheno.subject_id.tolist(), condition_column='condition')
    drop_subjects_with_missing(ds)
    cfg = {'design': {'type': 'paired', 'condition': 'condition', 'levels': ['open', 'close']}}
    facts = preflight_facts(ds, cfg, {'n_subjects_in_data': 2, 'n_subjects_used': 1, 'n_pairs_used': 1,
                                      'n_dropped': 0, 'n_regions': 3}, None)
    assert facts['source_observations'] == 4 and facts['removed_missing_connectivity'] == 2
    assert facts['duplicate_pair_rows'] == 2 and facts['status'] == 'FAIL'
    assert 's1' not in ' '.join(ds.warnings)


def test_deferred_correlation_applies_manifest_cleanup(tmp_path):
    rng = np.random.default_rng(42)
    ts = rng.normal(size=(6, 12, 3))
    ts[0, :, 0] = 1
    np.save(tmp_path / 'series.npy', ts)
    pd.DataFrame({'subject_id': [f's{i}' for i in range(6)], 'group': ['a'] * 3 + ['b'] * 3,
                  'mean_fd': [.1] * 6}).to_csv(tmp_path / 'pheno.csv', index=False)
    (tmp_path / 'data.yaml').write_text(yaml.safe_dump({'schema_version': 1, 'loader': 'NumpyLoader',
        'paths': {'data_path': 'series.npy', 'pheno_path': 'pheno.csv'},
        'params': {'data_kind': 'timeseries', 'missing': 'drop_subjects'}}))
    cfg = {'data': 'data.yaml', 'design': {'type': 'two-sample', 'group': 'group', 'levels': ['a', 'b']},
           'inference': {'method': 'tstat'}}
    path = tmp_path / 'analysis.yaml'
    path.write_text(yaml.safe_dump(cfg))
    code, report = run_qc(path)
    assert code == 0
    facts = report['preflight']
    assert (facts['source_observations'], facts['current_observations'], facts['removed_missing_connectivity']) == (6, 5, 1)
    assert facts['fd_column'] == 'mean_fd' and facts['status'] == 'WARN'


def test_csv_interpret_hint_is_not_pickle_error(tmp_path: Path):
    file = tmp_path / 'edges.csv'
    file.write_text('source,target,weight\na,b,1\n')
    with pytest.raises(ValueError, match='CSV is not a result bundle') as error:
        interpret_outputs(file)
    assert 'plot connectogram' in str(error.value) and 'pickle' not in str(error.value)


def test_reverse_two_sample_changes_group_order_without_inference():
    values = np.zeros((4, 2, 2))
    values[2:, 0, 1] = values[2:, 1, 0] = .5
    frame = pd.DataFrame({'subject_id': ['a', 'b', 'c', 'd'], 'group': ['HC', 'HC', 'ASD', 'ASD']})
    ds = LoadedDataset(values, frame, 'fisher_z', subject_ids=frame.subject_id.tolist())
    def effect(levels):
        kwargs, _ = build_analysis(ds, {'design': {'type': 'two-sample', 'group': 'group', 'levels': levels}})
        return kwargs['group2'][:, 0, 1].mean() - kwargs['group1'][:, 0, 1].mean()
    assert effect(['HC', 'ASD']) == pytest.approx(.5)
    assert effect(['ASD', 'HC']) == pytest.approx(-.5)


def test_reverse_paired_and_glm_reference_direction():
    frame = pd.DataFrame({'subject_id': ['a', 'b', 'a', 'b'],
                          'condition': ['pre', 'pre', 'post', 'post'],
                          'group': ['HC', 'HC', 'ASD', 'ASD']})
    values = np.zeros((4, 2, 2))
    values[2:, 0, 1] = values[2:, 1, 0] = .5
    ds = LoadedDataset(values, frame, 'fisher_z', subject_ids=frame.subject_id.tolist(), condition_column='condition')
    def paired(levels):
        kwargs, _ = build_analysis(ds, {'design': {'type': 'paired', 'condition': 'condition',
                                                    'subject': 'subject_id', 'levels': levels}})
        return (kwargs['group2'] - kwargs['group1'])[:, 0, 1]
    np.testing.assert_allclose(paired(['pre', 'post']), .5)
    np.testing.assert_allclose(paired(['post', 'pre']), -.5)
    def indicator(reference):
        kwargs, _ = build_analysis(ds, {'design': {'type': 'glm', 'interest': 'group',
                                                    'interest_reference': reference}})
        return np.asarray(kwargs['interest']).ravel()
    np.testing.assert_array_equal(indicator('HC'), [0, 0, 1, 1])
    np.testing.assert_array_equal(indicator('ASD'), [1, 1, 0, 0])


def test_design_warning_gives_same_qc_and_dry_run_status(tmp_path, capsys):
    from conninfpy.cli import run
    rng = np.random.default_rng(42)
    data = rng.normal(size=(8, 3, 3))
    data = (data + data.transpose(0, 2, 1)) / 2
    np.save(tmp_path / 'data.npy', data)
    pd.DataFrame({'subject_id': [f's{i}' for i in range(8)], 'age': np.arange(8) + 1000,
                  'mean_fd': np.linspace(.1, .2, 8)}).to_csv(tmp_path / 'pheno.csv', index=False)
    (tmp_path / 'data.yaml').write_text(yaml.safe_dump({'schema_version': 1, 'loader': 'NumpyLoader',
        'paths': {'data_path': 'data.npy', 'pheno_path': 'pheno.csv'}, 'params': {'data_kind': 'fisher_z'}}))
    path = tmp_path / 'analysis.yaml'
    path.write_text(yaml.safe_dump({'data': 'data.yaml', 'design': {'type': 'glm', 'interest': 'age'},
                                    'inference': {'method': 'tstat'}}))
    _, report = run_qc(path)
    capsys.readouterr()
    run(path, dry_run=True)
    output = capsys.readouterr().out
    assert report['preflight']['fd_column'] == 'mean_fd'
    assert report['preflight']['status'] == 'WARN'
    assert 'preflight:     WARN' in output
    assert any('cond' in w.lower() for w in report['warnings'])
    assert 'cond' in output.lower()


def test_manifest_atlas_inheritance_explicit_override_and_mismatch(tmp_path, monkeypatch):
    from conninfpy.atlas.metadata import AtlasInfo
    from conninfpy.cli import ConfigError, _atlas
    inherited = ['manifest_roi_1', 'manifest_roi_2']
    override = ['explicit_roi_1', 'explicit_roi_2']
    dataset = SimpleNamespace(atlas=inherited)
    monkeypatch.setattr(AtlasInfo, 'from_csv', lambda path: override if path.endswith('valid.csv') else ['wrong'])
    assert _atlas(None, dataset, tmp_path, 2) is inherited
    assert _atlas('valid.csv', dataset, tmp_path, 2) is override
    with pytest.raises(ConfigError, match='atlas has 1 regions'):
        _atlas('wrong.csv', dataset, tmp_path, 2)
    dataset.atlas = None
    assert _atlas(None, dataset, tmp_path, 2) is None
