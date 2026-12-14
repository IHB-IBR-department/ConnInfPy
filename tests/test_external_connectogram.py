import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from conninfpy.atlas import AtlasInfo
from conninfpy.cli import main
from conninfpy.plot import (
    plot_external_connectogram,
    prepare_external_connectogram,
    preview_external_connectogram,
)


P = np.array([[999, 0, .05, np.nan], [0, -9, .02, .7],
              [.05, .02, np.nan, .8], [np.nan, .7, .8, 2]])
IDS = ['3', '1', '7', '2']


def _make_nifti(arr, affine=None):
    if affine is None:
        affine = np.array([
            [-2.0, 0.0, 0.0, 90.0],
            [0.0, 2.0, 0.0, -126.0],
            [0.0, 0.0, 2.0, -72.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    return nib.Nifti1Image(arr, affine)


@pytest.mark.parametrize('atlas_fn', [AtlasInfo.bna_246, AtlasInfo.schaefer_200_yeo7])
def test_ids_permutation_and_figure(atlas_fn):
    atlas = atlas_fn()
    data = prepare_external_connectogram(P, roi_ids=IDS, atlas=atlas, p_type='adjusted', inference_unit='component')
    assert list(data.edges.itertuples(index=False, name=None)) == [('3', '1', 0), ('1', '7', .02)]
    order = [2, 0, 3, 1]
    perm = prepare_external_connectogram(P[np.ix_(order, order)], roi_ids=[IDS[i] for i in order], atlas=atlas)
    assert {frozenset(x[:2]) for x in perm.edges.itertuples(index=False, name=None)} == {frozenset(x[:2]) for x in data.edges.itertuples(index=False, name=None)}
    ax = plot_external_connectogram(data)
    for fmt in ('png', 'svg'):
        out = io.BytesIO(); ax.figure.savefig(out, format=fmt)
        assert len(out.getvalue()) > 100
        if fmt == 'svg':
            assert b'edge:3|1' in out.getvalue() and b'edge:1|7' in out.getvalue()
    assert 'component' in ax.get_title()
    plt.close(ax.figure)


def test_strict_alpha_equality_boundary_and_tiny_drift():
    # Strict p < alpha excludes exact equality p == 0.05.
    mat = np.array([
        [0.0, 0.049999999999, 0.05, 0.050000000001],
        [0.049999999999, 0.0, 0.02, 0.2],
        [0.05, 0.02, 0.0, 0.3],
        [0.050000000001, 0.2, 0.3, 0.0],
    ])
    # Tiny float export drift within 1e-12 not straddling alpha is accepted.
    mat[1, 2] = 0.02 + 5e-13
    data = prepare_external_connectogram(mat, roi_ids=IDS, atlas=AtlasInfo.schaefer_200_yeo7(), alpha=0.05)
    pairs = {frozenset((r.roi_i, r.roi_j)) for r in data.edges.itertuples(index=False)}
    assert pairs == {frozenset(('3', '1')), frozenset(('1', '7'))}


def test_binary_adjacency_mode_presence_only_and_cli(tmp_path, capsys):
    adj = np.array([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 1, 0]], dtype=float)
    data = prepare_external_connectogram(
        adj, matrix_type='adjacency', roi_ids=IDS, atlas=AtlasInfo.schaefer_200_yeo7(),
        inference_unit='edge', correction='NBS-FWE',
    )
    assert data.alpha is None
    assert data.p_type == 'not_applicable'
    assert list(data.edges.columns) == ['roi_i', 'roi_j', 'adjacency']
    assert list(data.edges.itertuples(index=False, name=None)) == [('3', '1', 1), ('3', '2', 1), ('7', '2', 1)]
    order = [3, 1, 0, 2]
    perm = prepare_external_connectogram(
        adj[np.ix_(order, order)], matrix_type='adjacency', roi_ids=[IDS[i] for i in order],
        atlas=AtlasInfo.schaefer_200_yeo7(),
    )
    assert {frozenset((r.roi_i, r.roi_j)) for r in perm.edges.itertuples(index=False)} == {
        frozenset((r.roi_i, r.roi_j)) for r in data.edges.itertuples(index=False)
    }
    ax = plot_external_connectogram(data)
    title = ax.get_title()
    assert 'binary adjacency' in title.lower() and 'p <' not in title
    plt.close(ax.figure)

    # Reject non-binary or asymmetric adjacency inputs.
    for bad, msg in [
        (np.array([[0, 0.5], [0.5, 0]]), 'binary 0 or 1'),
        (np.array([[0, 2], [2, 0]]), 'binary 0 or 1'),
        (np.array([[0, np.nan], [np.nan, 0]]), 'binary 0 or 1'),
        (np.array([[0, 1], [0, 0]]), 'asymmetric'),
    ]:
        with pytest.raises(ValueError, match=msg):
            prepare_external_connectogram(bad, matrix_type='adjacency', roi_ids=['1', '2'], atlas=AtlasInfo.schaefer_200_yeo7())

    # CLI adjacency + preview-only + export
    adj_file = tmp_path / 'adj.csv'
    ids_file = tmp_path / 'ids.txt'
    out_file = tmp_path / 'nested' / 'adj_fig.png'
    pd.DataFrame(adj.astype(int)).to_csv(adj_file, index=False, header=False)
    ids_file.write_text('\n'.join(IDS))
    assert main([
        'plot', 'connectogram', '--adjacency-matrix', str(adj_file),
        '--roi-ids', str(ids_file), '--atlas', 'schaefer200', '--preview-only',
    ]) == 0
    assert main([
        'plot', 'connectogram', '--adjacency-matrix', str(adj_file),
        '--roi-ids', str(ids_file), '--atlas', 'schaefer200',
        '--correction', 'Threshold-free NBS FWE', '--out', str(out_file),
    ]) == 0
    assert out_file.exists() and (tmp_path / 'nested' / 'adj_fig_edges.csv').exists()
    rc = main(['plot', 'connectogram', '--adjacency-matrix', str(adj_file), '--roi-ids', str(ids_file),
               '--atlas', 'schaefer200', '--alpha', '0.05', '--preview-only'])
    assert rc != 0
    assert '--alpha' in capsys.readouterr().err


def test_cli_exports(tmp_path):
    matrix = tmp_path / 'p.csv'; ids = tmp_path / 'ids.txt'; out = tmp_path / 'figure.svg'
    pd.DataFrame(P).to_csv(matrix, index=False, header=False)
    ids.write_text('\n'.join(IDS))
    assert main(['plot', 'connectogram', '--p-matrix', str(matrix), '--roi-ids', str(ids), '--atlas', 'schaefer200', '--out', str(out)]) == 0
    edges = pd.read_csv(tmp_path / 'figure_edges.csv', dtype={'roi_i': str, 'roi_j': str})
    assert list(edges.itertuples(index=False, name=None)) == [('3', '1', 0), ('1', '7', .02)]
    assert 'edge:3|1' in out.read_text()


@pytest.mark.parametrize('bad,match', [
    (np.ones((2, 3)), 'square'),
    (np.array([[0, .2], [.1, 0]]), 'asymmetric'),
    (np.array([[0, np.nan], [.1, 0]]), 'pair'),
    (np.array([[0, 2], [2, 0]]), 'pair'),
    (np.array([[0, np.inf], [np.inf, 0]]), 'pair'),
])
def test_invalid_matrix(bad, match):
    with pytest.raises(ValueError, match=match):
        prepare_external_connectogram(bad, roi_ids=['1', '2'], atlas=AtlasInfo.schaefer_200_yeo7())


def test_invalid_ids():
    atlas = AtlasInfo.schaefer_200_yeo7()
    for ids in (['1'], ['1', '1', '2', '3'], ['1', '2', '3', '999']):
        with pytest.raises(ValueError):
            prepare_external_connectogram(P, roi_ids=ids, atlas=atlas)


def test_spheres_preserve_seeds_and_coverages():
    from conninfpy.atlas.brainnetome import BrainnetomeReference
    from conninfpy.atlas.resources import atlas_resource_available
    if not all(atlas_resource_available(x) for x in ('BN_Atlas_246_1mm.nii.gz', 'bna246_hierarchy.csv')):
        pytest.skip('local Brainnetome spatial atlas unavailable')
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        ref = BrainnetomeReference.load(data_dir=folder, cache_dir=folder, profiles=False)
        coords = pd.DataFrame({'x': [-42.0, -42.0, 500.0], 'y': [36, 36, 500], 'z': [24, 24, 500]})
        matrix = np.array([[0, .01, .02], [.01, 0, .03], [.02, .03, 0]])
        one = prepare_external_connectogram(matrix, coordinates=coords, radius_mm=4, space='MNI152NLin6Asym', reference=ref)
        coords['radius_mm'] = [4.0, 4.0, 4.0]
        col = prepare_external_connectogram(matrix, coordinates=coords, space='MNI152NLin6Asym', reference=ref)
        assert one.nodes['id'].tolist() == ['seed_1', 'seed_2', 'seed_3']
        assert one.nodes['label'].tolist() == ['seed_1', 'seed_2', 'seed_3']
        assert one.nodes['projection_label'][0] == one.nodes['projection_label'][1]
        assert one.nodes['coverage'][2] == 0
        np.testing.assert_allclose(one.nodes.coverage, col.nodes.coverage)
        assert len(one.edges) == 3
        order = [2, 0, 1]
        perm = prepare_external_connectogram(matrix[np.ix_(order, order)], coordinates=coords.iloc[order].reset_index(drop=True), space='MNI152NLin6Asym', reference=ref)
        np.testing.assert_allclose(perm.nodes.coverage, one.nodes.coverage.iloc[order])
        assert len(perm.edges) == len(one.edges)
        with pytest.raises(ValueError, match='exactly one radius'):
            prepare_external_connectogram(matrix, coordinates=coords, radius_mm=4, space='MNI152', reference=ref)
        for value in (0, -1, np.nan, np.inf):
            bad = coords.copy(); bad.loc[1, 'radius_mm'] = value
            with pytest.raises(ValueError, match='row 2'):
                prepare_external_connectogram(matrix, coordinates=bad, space='MNI152', reference=ref)
        bad = coords.copy(); bad.loc[0, 'x'] = np.inf
        with pytest.raises(ValueError, match='row 1'):
            prepare_external_connectogram(matrix, coordinates=bad, space='MNI152', reference=ref)
        with pytest.raises(ValueError, match='3 rows'):
            prepare_external_connectogram(matrix, coordinates=coords.iloc[:2], space='MNI152', reference=ref)


def test_inline_sphere_and_roi_id_annotations_with_preview():
    coords = pd.DataFrame({
        'roi_id': ['106', '11'],
        'roi_name': ['Seed_A', 'Seed_B'],
        'group': ['Temporal', 'Frontal'],
        'hemisphere': ['R', 'L'],
        'x': [32.0, -6.0],
        'y': [-68.0, 38.0],
        'z': [-15.0, 26.0],
        'radius_mm': [5.0, 5.0],
    })
    ann = pd.DataFrame({
        'roi_id': ['11', '106'],  # intentionally reversed from matrix order
        'label': ['FrontMed_L', 'TempOcc_R'],
        'group': ['Frontal_Ov', 'Temporal_Ov'],
        'hemisphere': ['L', 'R'],
    })
    mat = np.array([[0.0, 0.01], [0.01, 0.0]])
    data = prepare_external_connectogram(
        mat, coordinates=coords, annotations=ann, project_to='none'
    )
    assert data.mode == 'custom'
    assert data.nodes['id'].tolist() == ['106', '11']
    assert data.nodes['label'].tolist() == ['TempOcc_R', 'FrontMed_L']
    assert data.nodes['group'].tolist() == ['Temporal_Ov', 'Frontal_Ov']
    preview_df, summary = preview_external_connectogram(data)
    assert preview_df['matrix_index'].tolist() == [0, 1]
    assert preview_df['n_selected_edges'].tolist() == [1, 1]
    assert summary['n_edges'] == 1


def test_original_roi_mode_independent_of_bna_resources(monkeypatch, tmp_path):
    from conninfpy.atlas import brainnetome, resources

    def forbid(*a, **k):
        raise AssertionError("original ROI mode must not load Brainnetome resources")

    monkeypatch.setattr(brainnetome.BrainnetomeReference, "load", classmethod(forbid))
    monkeypatch.setattr(resources, "read_bna_hierarchy", forbid)

    # 1. Custom ROI table with numeric IDs overlapping 1..246
    rois = pd.DataFrame({'roi_id': ['106', '11'], 'roi_name': ['R_ROI', 'L_ROI'], 'group': ['Temporal', 'Frontal'], 'hemisphere': ['R', 'L']})
    mat = np.array([[0.0, 0.02], [0.02, 0.0]])
    d_rois = prepare_external_connectogram(mat, rois=rois)
    assert d_rois.mode == 'custom'

    # 2. Individual binary .nii.gz masks (default label = filename stem without .nii.gz)
    m1 = np.zeros((10, 10, 10), dtype=np.uint8); m1[2:4, 2:4, 2:4] = 1
    m2 = np.zeros((10, 10, 10), dtype=np.uint8); m2[6:8, 6:8, 6:8] = 1
    p1 = tmp_path / 'alpha_roi.nii.gz'; p2 = tmp_path / 'beta_roi.nii'
    nib.save(_make_nifti(m1), p1); nib.save(_make_nifti(m2), p2)
    d_masks = prepare_external_connectogram(mat, masks=[p1, p2])
    assert d_masks.mode == 'custom'
    assert d_masks.nodes['id'].tolist() == ['alpha_roi', 'beta_roi']
    assert d_masks.nodes['label'].tolist() == ['alpha_roi', 'beta_roi']
    assert d_masks.nodes['n_voxels'].tolist() == [8, 8]

    # 3. Multilabel 3D parcellation (default label = voxel label ID)
    parc = np.zeros((10, 10, 10), dtype=np.int16)
    parc[2:4, 2:4, 2:4] = 106; parc[6:8, 6:8, 6:8] = 11
    parc_path = tmp_path / 'parc.nii.gz'
    nib.save(_make_nifti(parc), parc_path)
    d_parc = prepare_external_connectogram(mat, roi_ids=['106', '11'], parcellation=parc_path)
    assert d_parc.mode == 'custom'
    assert d_parc.nodes['label'].tolist() == ['106', '11']

    # 4. Coordinates with project_to='none'
    coords = pd.DataFrame({'x': [10.0, -10.0], 'y': [0.0, 0.0], 'z': [0.0, 0.0]})
    d_coords = prepare_external_connectogram(mat, coordinates=coords, radius_mm=5.0, project_to='none')
    assert d_coords.mode == 'custom'
    ax = plot_external_connectogram(d_rois)
    assert 'Original ROI layout' in ax.texts[-1].get_text()
    plt.close(ax.figure)


def test_binary_masks_bna_projection_and_validation(tmp_path):
    from conninfpy.atlas.brainnetome import BrainnetomeReference
    from conninfpy.atlas.resources import atlas_resource_available
    if not all(atlas_resource_available(x) for x in ('BN_Atlas_246_1mm.nii.gz', 'bna246_hierarchy.csv')):
        pytest.skip('local Brainnetome spatial atlas unavailable')
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        ref = BrainnetomeReference.load(data_dir=folder, cache_dir=folder, profiles=False)
        lbl = np.asarray(ref.label_image.dataobj)
        aff = ref.label_image.affine
        m1 = (lbl == 1).astype(np.uint8)
        m2 = (lbl == 1).astype(np.uint8)  # deliberately identical BNA region to verify preserved source identity
        p1 = tmp_path / 'src_first.nii.gz'; p2 = tmp_path / 'src_second.nii.gz'
        nib.save(nib.Nifti1Image(m1, aff), p1)
        nib.save(nib.Nifti1Image(m2, aff), p2)
        adj = np.array([[0, 1], [1, 0]], dtype=float)
        data = prepare_external_connectogram(
            adj, matrix_type='adjacency', masks=[p1, p2], project_to='bna',
            space='MNI152NLin6Asym', reference=ref,
        )
        assert data.mode == 'projection'
        assert data.nodes['id'].tolist() == ['src_first', 'src_second']
        assert data.nodes['bna_id'].tolist() == [1, 1]
        assert data.nodes['coverage'].tolist() == pytest.approx([1.0, 1.0])
        assert data.edges[['roi_i', 'roi_j']].values.tolist() == [['src_first', 'src_second']]
        ax = plot_external_connectogram(data)
        assert 'binary adjacency' in ax.get_title().lower()
        plt.close(ax.figure)

        # Reject non-binary mask
        bad_mask = tmp_path / 'bad.nii.gz'
        nib.save(nib.Nifti1Image(m1.astype(np.int16) * 2, aff), bad_mask)
        with pytest.raises(ValueError, match='binary 3D NIfTI'):
            prepare_external_connectogram(adj, masks=[bad_mask, p2])


def test_asymmetry_across_threshold_rejected():
    p = np.array([[0, .05], [.04999999999, 0]])
    for matrix in (p, p[::-1, ::-1]):
        with pytest.raises(ValueError, match='asymmetric'):
            prepare_external_connectogram(matrix, roi_ids=['1', '2'], atlas=AtlasInfo.schaefer_200_yeo7())


def test_file_reading_equivalence(tmp_path):
    from conninfpy.plot.external import read_external_files
    matrix = b'0,0.01\n0.01,0\n'
    ids = b'\xef\xbb\xbfA\nB\n'
    labels = b'id,name\nA,First\nB,Second\n'
    paths = [tmp_path / 'p.csv', tmp_path / 'ids.txt', tmp_path / 'labels.csv']
    for path, content in zip(paths, (matrix, ids, labels), strict=True):
        path.write_bytes(content)
    disk = read_external_files(paths[0], ids_file=paths[1], atlas_spec=paths[2])
    uploaded = read_external_files(io.BytesIO(matrix), ids_file=io.BytesIO(ids), atlas_spec=io.BytesIO(labels))
    for inputs in (disk, uploaded):
        data = prepare_external_connectogram(inputs[0], roi_ids=inputs[1], coordinates=inputs[2], atlas=inputs[3])
        assert data.edges[['roi_i', 'roi_j']].values.tolist() == [['A', 'B']]
        assert data.nodes.label.tolist() == ['First', 'Second']


def test_streamlit_uses_shared_selection_and_requires_space(monkeypatch):
    from contextlib import nullcontext
    from conninfpy.app.components import external_connectogram as ui

    class Session(dict):
        __setattr__ = dict.__setitem__

    class FakeUI:
        def __init__(self):
            self.session_state = Session()
            self.frames = []
        def expander(self, *a, **k): return nullcontext()
        def caption(self, *a, **k): pass
        def file_uploader(self, label, **k):
            return {'external_p': io.BytesIO(b'0,0.01\n0.01,0\n'),
                    'external_ids': io.BytesIO(b'1\n2\n')}.get(k['key'])
        def radio(self, label, options, **k):
            if label == 'Matrix input':
                return 'p-value matrix'
            return 'Atlas IDs'
        def selectbox(self, label, options, **k):
            return {'Atlas': 'Schaefer 200', 'p-value type': 'unknown'}[label]
        def number_input(self, *a, **k): return 0.05
        def text_input(self, *a, **k): return 'unknown'
        def button(self, label, **k): return True
        def pyplot(self, *a, **k): pass
        def dataframe(self, frame): self.frames.append(frame.copy())
        def download_button(self, *a, **k): pass
        def error(self, msg): raise AssertionError(msg)
    fake = FakeUI()
    monkeypatch.setattr(ui, 'st', fake)
    ui.render_external_connectogram()
    expected = prepare_external_connectogram([[0, .01], [.01, 0]], roi_ids=['1', '2'], atlas=AtlasInfo.schaefer_200_yeo7())
    # frame[0] is the pre-render mapping preview table; frame[1] is the edges table
    assert fake.frames[0]['id'].tolist() == ['1', '2']
    pd.testing.assert_frame_equal(fake.frames[1], expected.edges)

    class SphereUI(FakeUI):
        def radio(self, label, options, **k):
            if label == 'Matrix input':
                return 'p-value matrix'
            return 'MNI sphere coordinates'
        def file_uploader(self, label, **k):
            return {'external_p': io.BytesIO(b'0\n'), 'external_coords': io.BytesIO(b'x,y,z\n0,0,0\n')}.get(k['key'])
        def selectbox(self, label, options, **k):
            if label == 'MNI space':
                assert k.get('index', 'missing') is None
                return None
            return 'unknown'
        def checkbox(self, label, **k):
            return label == 'Project to Brainnetome'
        def error(self, msg): self.error_message = msg
    sphere = SphereUI()
    monkeypatch.setattr(ui, 'st', sphere)
    ui.render_external_connectogram()
    assert 'explicit MNI space' in sphere.error_message


def test_large_circle_uses_radial_mapped_labels(tmp_path):
    atlas = AtlasInfo.schaefer_200_yeo7()
    n = len(atlas.label_ids)
    ids = [str(x) for x in atlas.label_ids]
    data = prepare_external_connectogram(np.ones((n, n)), roi_ids=ids, atlas=atlas)
    ax = plot_external_connectogram(data)
    labels = ax.texts[:n]
    assert ax.figure.get_figwidth() >= 20
    assert len(labels) == n
    assert len(set(data.nodes.plot_id)) == n
    assert set(t.get_text() for t in labels) == set(data.nodes.plot_id)
    assert data.nodes.id.tolist() == ids
    assert data.nodes.label.tolist() == atlas.labels
    out = tmp_path / 'schaefer200.svg'
    ax.figure.savefig(out, bbox_inches='tight')
    assert out.stat().st_size > 1000
    plt.close(ax.figure)


def test_native_bna_circle_draws_246_scaffold(tmp_path):
    atlas = AtlasInfo.bna_246()
    n = len(atlas.label_ids)
    ids = [str(x) for x in atlas.label_ids]
    data = prepare_external_connectogram(np.ones((n, n)), roi_ids=ids, atlas=atlas)
    assert data.mode == 'native'
    ax = plot_external_connectogram(data)
    assert ax.figure.get_figwidth() >= 28
    assert len(ax.texts) >= n
    out = tmp_path / 'bna.svg'
    ax.figure.savefig(out, bbox_inches='tight')
    assert out.stat().st_size > 1000
    plt.close(ax.figure)


@pytest.mark.parametrize('content, message', [
    (b'0,0.2,0.3\n0.2,0,0.4\n0.3,0.4\n', r'row 3 has 2 columns; expected 3'),
    (b'0,0.2\n0.2,oops\n', r'row 2, column 2 is not numeric'),
    (b'0,bad\nbad,0\n', r'row 1, column 2 is not numeric'),
])
def test_invalid_matrix_files_report_location(content, message, tmp_path):
    from conninfpy.plot.external import read_external_files
    path = tmp_path / 'matrix.csv'
    path.write_bytes(content)
    for source in (path, io.BytesIO(content)):
        with pytest.raises(ValueError, match=message):
            read_external_files(source)


def test_explicit_empty_symmetric_cells_are_missing():
    from conninfpy.plot.external import read_external_files
    matrix, _, _, _ = read_external_files(io.BytesIO(b'0,\n,0\n'))
    result = prepare_external_connectogram(matrix, roi_ids=['1', '2'], atlas=AtlasInfo.schaefer_200_yeo7())
    assert result.edges.empty


def test_signed_plot_connectogram_preserved():
    from conninfpy.plot.connectograms import plot_connectogram
    assert callable(plot_connectogram)


def test_read_only_local_visualization_fixture(tmp_path):
    """Verify exact 57 ROIs & identical 85 edge identities across generated/ and cli_inputs/."""
    base = Path(__file__).resolve().parents[2] / 'local_datasets' / 'test-visualization'
    gen = base / 'generated'
    cli_in = base / 'cli_inputs'
    if not gen.exists() or not cli_in.exists():
        pytest.skip('local test-visualization fixture not present')

    adj_mat = np.loadtxt(gen / 'matrices' / 'adjacency.csv', delimiter=',')
    p_mat = np.loadtxt(gen / 'matrices' / 'pvalues.csv', delimiter=',')
    rois = pd.read_csv(cli_in / 'rois.csv', dtype={'roi_id': str})
    ann = pd.read_csv(cli_in / 'annotations.csv', dtype={'roi_id': str})

    d_adj = prepare_external_connectogram(
        adj_mat, matrix_type='adjacency', rois=rois, annotations=ann,
        inference_unit='edge', correction='Threshold-free NBS FWE',
    )
    d_p = prepare_external_connectogram(
        p_mat, matrix_type='pvalue', rois=rois, annotations=ann,
        alpha=0.05, p_type='adjusted', inference_unit='edge', correction='Threshold-free NBS FWE',
    )
    assert len(d_adj.nodes) == 57 and len(d_p.nodes) == 57
    assert len(d_adj.edges) == 85 and len(d_p.edges) == 85
    edges_adj = list(zip(d_adj.edges['roi_i'], d_adj.edges['roi_j'], strict=True))
    edges_p = list(zip(d_p.edges['roi_i'], d_p.edges['roi_j'], strict=True))
    assert edges_adj == edges_p

    # Synthetic 57 binary masks (original mode & CLI masks preview)
    masks_dir = gen / 'nifti' / 'masks'
    mask_paths = sorted(masks_dir.glob('roi_*.nii.gz'))
    assert len(mask_paths) == 57
    d_masks = prepare_external_connectogram(adj_mat, matrix_type='adjacency', masks=mask_paths)
    assert len(d_masks.nodes) == 57 and len(d_masks.edges) == 85
    assert d_masks.mode == 'custom'

    # Multilabel parcellation in CLI (original ROI mode + annotations)
    out_svg = tmp_path / 'fixture_custom.svg'
    assert main([
        'plot', 'connectogram',
        '--adjacency-matrix', str(gen / 'matrices' / 'adjacency.csv'),
        '--rois', str(cli_in / 'rois.csv'),
        '--annotations', str(cli_in / 'annotations.csv'),
        '--parcellation', str(gen / 'nifti' / 'selected_bna246_2mm_parcellation.nii.gz'),
        '--out', str(out_svg),
    ]) == 0
    assert out_svg.exists()
    edges_out = pd.read_csv(tmp_path / 'fixture_custom_edges.csv', dtype={'roi_i': str, 'roi_j': str})
    assert list(zip(edges_out['roi_i'], edges_out['roi_j'], strict=True)) == edges_adj

    # Invalid inputs in generated/invalid_inputs/ must fail validation cleanly
    inv = gen / 'invalid_inputs'
    # 01_duplicate_roi_ids
    dup_rois = pd.read_csv(inv / '01_duplicate_roi_ids' / 'rois' / 'brainnetome_ids.csv', dtype=str)
    dup_rois = dup_rois.rename(columns={'candidate_atlas_id': 'roi_id', 'source_name': 'roi_name'})
    with pytest.raises(ValueError, match='unique'):
        prepare_external_connectogram(adj_mat, matrix_type='adjacency', rois=dup_rois)
    # 02_missing_annotations
    bad_ann = pd.read_csv(inv / '02_missing_annotations' / 'rois' / 'annotations.csv', dtype=str)
    bad_ann = bad_ann.rename(columns={'candidate_atlas_id': 'roi_id', 'atlas_label': 'label', 'roi_group': 'group'})
    with pytest.raises(ValueError, match='missing or empty'):
        prepare_external_connectogram(adj_mat, matrix_type='adjacency', rois=rois, annotations=bad_ann)
    # 03_dimension_mismatch
    bad_adj = np.loadtxt(inv / '03_dimension_mismatch' / 'matrices' / 'adjacency.csv', delimiter=',')
    with pytest.raises(ValueError, match='56 rows'):
        prepare_external_connectogram(bad_adj, matrix_type='adjacency', rois=rois)


def test_streamlit_adjacency_and_masks_preview_parity(monkeypatch):
    from contextlib import nullcontext
    from conninfpy.app.components import external_connectogram as ui

    class Session(dict):
        __setattr__ = dict.__setitem__

    m1 = np.zeros((8, 8, 8), dtype=np.uint8); m1[1:3, 1:3, 1:3] = 1
    m2 = np.zeros((8, 8, 8), dtype=np.uint8); m2[4:6, 4:6, 4:6] = 1
    import gzip
    b1 = gzip.compress(_make_nifti(m1).to_bytes())
    b2 = gzip.compress(_make_nifti(m2).to_bytes())

    class NamedBytes(io.BytesIO):
        def __init__(self, data, name):
            super().__init__(data)
            self.name = name

    class MaskUI:
        def __init__(self, draw=False):
            self.session_state = Session()
            self.frames = []
            self.draw = draw
            self.downloads = []
        def expander(self, *a, **k): return nullcontext()
        def caption(self, *a, **k): pass
        def file_uploader(self, label, **k):
            key = k['key']
            if key == 'external_p':
                return io.BytesIO(b'0,1\n1,0\n')
            if key == 'external_masks':
                return [NamedBytes(b1, 'left_seed.nii.gz'), NamedBytes(b2, 'right_seed.nii.gz')]
            if key == 'external_annotations':
                return io.BytesIO(b'roi_id,label,group,hemisphere\nright_seed,Right Seed,Frontal,R\nleft_seed,Left Seed,Frontal,L\n')
            return None
        def radio(self, label, options, **k):
            if label == 'Matrix input':
                return 'Binary 0/1 adjacency matrix'
            return 'Binary NIfTI masks'
        def selectbox(self, label, options, **k): return None
        def checkbox(self, label, **k): return False
        def number_input(self, *a, **k): return 0.05
        def text_input(self, label, **k): return 'edge' if 'unit' in label.lower() else 'NBS-FWE'
        def button(self, label, **k):
            if 'Preview' in label:
                return not self.draw
            return self.draw
        def pyplot(self, *a, **k): pass
        def dataframe(self, frame): self.frames.append(frame.copy())
        def download_button(self, label, *a, **k): self.downloads.append(label)
        def error(self, msg): raise AssertionError(msg)

    # Preview-only click produces mapping table without rendering figure/downloads
    preview_ui = MaskUI(draw=False)
    monkeypatch.setattr(ui, 'st', preview_ui)
    ui.render_external_connectogram()
    assert len(preview_ui.frames) == 1
    assert preview_ui.frames[0]['id'].tolist() == ['left_seed', 'right_seed']
    assert preview_ui.frames[0]['label'].tolist() == ['Left Seed', 'Right Seed']
    assert preview_ui.downloads == []

    # Draw click renders figure, shows preview + edges, and exposes all 4 downloads
    draw_ui = MaskUI(draw=True)
    monkeypatch.setattr(ui, 'st', draw_ui)
    ui.render_external_connectogram()
    assert len(draw_ui.frames) == 2
    assert list(draw_ui.frames[1].itertuples(index=False, name=None)) == [('left_seed', 'right_seed', 1)]
    assert draw_ui.downloads == ['Download PNG', 'Download SVG', 'Download pairs CSV', 'Download nodes CSV']


def test_read_only_local_fixture_cli_and_projection_modes(tmp_path):
    from conninfpy.atlas.resources import atlas_resource_available
    base = Path(__file__).resolve().parents[2] / 'local_datasets' / 'test-visualization'
    gen = base / 'generated'
    cli_in = base / 'cli_inputs'
    if not gen.exists() or not cli_in.exists():
        pytest.skip('local test-visualization fixture not present')

    # Native BNA CLI with cli_inputs/brainnetome_ids.txt + preview-only
    assert main([
        'plot', 'connectogram',
        '--adjacency-matrix', str(gen / 'matrices' / 'adjacency.csv'),
        '--roi-ids', str(cli_in / 'brainnetome_ids.txt'),
        '--atlas', 'bna',
        '--preview-only',
    ]) == 0

    # Sphere projection CLI with cli_inputs/coordinates.csv (inline annotations)
    if all(atlas_resource_available(x) for x in ('BN_Atlas_246_1mm.nii.gz', 'bna246_hierarchy.csv')):
        out_coords = tmp_path / 'coords_bna.png'
        assert main([
            'plot', 'connectogram',
            '--p-matrix', str(gen / 'matrices' / 'pvalues.csv'),
            '--coordinates', str(cli_in / 'coordinates.csv'),
            '--space', 'MNI152NLin6Asym',
            '--alpha', '0.05',
            '--p-type', 'adjusted',
            '--out', str(out_coords),
        ]) == 0
        assert out_coords.exists()
        nodes_df = pd.read_csv(tmp_path / 'coords_bna_nodes.csv', dtype={'id': str})
        assert len(nodes_df) == 57 and 'coverage' in nodes_df and 'bna_id' in nodes_df

        # Multilabel parcellation projected onto BNA
        out_parc = tmp_path / 'parc_bna.svg'
        assert main([
            'plot', 'connectogram',
            '--adjacency-matrix', str(gen / 'matrices' / 'adjacency.csv'),
            '--rois', str(cli_in / 'rois.csv'),
            '--parcellation', str(gen / 'nifti' / 'selected_bna246_2mm_parcellation.nii.gz'),
            '--project-to', 'bna',
            '--space', 'MNI152NLin6Asym',
            '--out', str(out_parc),
        ]) == 0
        assert out_parc.exists()
        parc_nodes = pd.read_csv(tmp_path / 'parc_bna_nodes.csv', dtype={'id': str})
        assert len(parc_nodes) == 57
        assert parc_nodes['coverage'].min() > 0.9


def test_netstat95_control_order_17_3_42(tmp_path):
    """AC #7: verify pair 17-42 under order 17, 3, 42 in native BNA mode."""
    ids = ['17', '3', '42']
    p_mat = np.array([
        [0.0, 0.2, 0.01],
        [0.2, 0.0, 0.05],  # exact equality excluded by strict p < 0.05
        [0.01, 0.05, 0.0],
    ])
    data = prepare_external_connectogram(p_mat, roi_ids=ids, atlas=AtlasInfo.bna_246(), alpha=0.05, p_type='adjusted')
    assert list(data.edges.itertuples(index=False, name=None)) == [('17', '42', 0.01)]
    ax = plot_external_connectogram(data)
    out = tmp_path / 'bna_17_3_42.svg'
    ax.figure.savefig(out, bbox_inches='tight')
    plt.close(ax.figure)
    assert 'edge:17|42' in out.read_text()


def test_custom_radial_labels_do_not_collide_with_title_footer_or_legend():
    n = 57
    adj = np.zeros((n, n), dtype=float)
    adj[0, 1] = adj[1, 0] = 1.0
    rois = pd.DataFrame({
        'roi_id': [f'{i + 10}' for i in range(n)],
        'roi_name': [f'{i + 10}_BOLDposit_COGN_masked' for i in range(n)],
        'group': ['Frontal' if i % 2 == 0 else 'Parietal' for i in range(n)],
        'hemisphere': ['L' if i % 2 == 0 else 'R' for i in range(n)],
    })
    data = prepare_external_connectogram(
        adj,
        matrix_type='adjacency',
        rois=rois,
        inference_unit='edge',
        correction='Threshold-free NBS FWE',
    )
    ax = plot_external_connectogram(data)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_bb = ax.title.get_window_extent(renderer=renderer)
    footer_bb = ax.texts[-1].get_window_extent(renderer=renderer)
    legend_bb = ax.get_legend().get_window_extent(renderer=renderer)
    roi_bbs = [t.get_window_extent(renderer=renderer) for t in ax.texts[:-1]]
    assert len(roi_bbs) == n
    assert not any(bb.overlaps(title_bb) for bb in roi_bbs)
    assert not any(bb.overlaps(footer_bb) for bb in roi_bbs)
    assert not any(bb.overlaps(legend_bb) for bb in roi_bbs)
    plt.close(fig)


def test_streamlit_widget_keys_separated_and_stale_results_invalidated(monkeypatch):
    """Verify real-Streamlit widget-key separation and invalidation when inputs change."""
    from contextlib import nullcontext
    from streamlit.testing.v1 import AppTest
    from conninfpy.app.components import external_connectogram as ui

    class WidgetGuardedSession(dict):
        def __init__(self):
            super().__init__()
            object.__setattr__(self, '_widget_keys', set())

        def register_widget(self, key, val):
            if key is not None:
                self._widget_keys.add(key)
                super().__setitem__(key, val)

        def __setitem__(self, key, val):
            if key in self._widget_keys:
                raise RuntimeError(f"Widget key {key!r} cannot be mutated after instantiation")
            super().__setitem__(key, val)

        def __setattr__(self, key, val):
            self[key] = val

        def pop(self, key, *args):
            if key in self._widget_keys:
                raise RuntimeError(f"Widget key {key!r} cannot be popped")
            return super().pop(key, *args)

    class GuardedUI:
        def __init__(self):
            self.session_state = WidgetGuardedSession()
            self.frames = []
            self.downloads = []
            self.matrix_bytes = b'0,0.01\n0.01,0\n'
            self.ids_bytes = b'1\n2\n'
            self.alpha = 0.05
            self.action = 'preview'

        def begin_run(self, action, *, matrix_bytes=None, alpha=None):
            self.frames = []
            self.downloads = []
            self.session_state._widget_keys.clear()
            self.action = action
            if matrix_bytes is not None:
                self.matrix_bytes = matrix_bytes
            if alpha is not None:
                self.alpha = alpha

        def expander(self, *a, **k): return nullcontext()
        def caption(self, *a, **k): pass
        def file_uploader(self, label, **k):
            key = k.get('key')
            val = {'external_p': io.BytesIO(self.matrix_bytes), 'external_ids': io.BytesIO(self.ids_bytes)}.get(key)
            self.session_state.register_widget(key, val)
            return val
        def radio(self, label, options, **k):
            val = 'p-value matrix' if label == 'Matrix input' else 'Atlas IDs'
            self.session_state.register_widget(k.get('key'), val)
            return val
        def selectbox(self, label, options, **k):
            val = 'Schaefer 200' if label == 'Atlas' else 'adjusted'
            self.session_state.register_widget(k.get('key'), val)
            return val
        def checkbox(self, label, **k):
            self.session_state.register_widget(k.get('key'), False)
            return False
        def number_input(self, *a, **k):
            self.session_state.register_widget(k.get('key'), self.alpha)
            return self.alpha
        def text_input(self, label, **k):
            self.session_state.register_widget(k.get('key'), 'edge')
            return 'edge'
        def button(self, label, **k):
            clicked = (self.action == 'preview' and 'Preview' in label) or (self.action == 'draw' and 'Draw' in label)
            self.session_state.register_widget(k.get('key'), clicked)
            return clicked
        def pyplot(self, *a, **k): pass
        def dataframe(self, frame): self.frames.append(frame.copy())
        def download_button(self, label, *a, **k):
            self.session_state.register_widget(k.get('key'), False)
            self.downloads.append(label)
        def error(self, msg): raise AssertionError(msg)

    guarded = GuardedUI()
    monkeypatch.setattr(ui, 'st', guarded)

    # 1. Preview click works without mutating any widget key
    guarded.begin_run('preview')
    ui.render_external_connectogram()
    assert len(guarded.frames) == 1
    assert guarded.downloads == []

    # 2. Draw click works and renders figure + downloads
    guarded.begin_run('draw')
    ui.render_external_connectogram()
    assert len(guarded.frames) == 2
    assert len(guarded.downloads) == 4

    # 3. Unchanged inputs on rerun (e.g. clicking download button) preserve preview + plot
    guarded.begin_run('idle')
    ui.render_external_connectogram()
    assert len(guarded.frames) == 2
    assert len(guarded.downloads) == 4

    # 4. Changing an input (alpha or matrix) immediately invalidates stale preview/plot
    guarded.begin_run('idle', alpha=0.005)
    ui.render_external_connectogram()
    assert guarded.frames == []
    assert guarded.downloads == []

    # 5. Real Streamlit AppTest smoke check: clicking Preview & Draw raises no StreamlitWidgetAlreadyInstantiatedError
    monkeypatch.undo()
    def _app():
        from conninfpy.app.components.external_connectogram import render_external_connectogram
        render_external_connectogram()

    at = AppTest.from_function(_app).run()
    assert not at.exception
    at.button(key='external_preview').click().run()
    assert not at.exception
    at.button(key='external_draw').click().run()
    assert not at.exception
    assert any('Provide the matrix CSV file.' in e.value for e in at.error)

    # 6. Mode switching between MNI space / mask / parcellation options leaves no cross-mode key conflict
    at.radio(key='external_mode').set_value('MNI sphere coordinates').run()
    assert not at.exception
    at.selectbox(key='external_coords_space').set_value('MNI152NLin2009cAsym').run()
    at.radio(key='external_mode').set_value('Multilabel NIfTI parcellation').run()
    assert not at.exception
