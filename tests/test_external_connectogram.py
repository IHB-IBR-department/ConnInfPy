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
from conninfpy.atlas.resources import atlas_resource_available
from conninfpy.cli import main
from conninfpy.plot import (
    plot_external_connectogram,
    prepare_external_connectogram,
    preview_external_connectogram,
)


P = np.array([[999, 0, .05, np.nan], [0, -9, .02, .7],
              [.05, .02, np.nan, .8], [np.nan, .7, .8, 2]])
IDS = ['3', '1', '7', '2']


def _require_bna_246_table():
    # BNA-246 is an on-demand download (conninfpy download-atlases), absent on CI machines.
    if not atlas_resource_available('bna246.csv'):
        pytest.skip('local Brainnetome BNA-246 table unavailable')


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
    if getattr(atlas_fn, '__name__', '') == 'bna_246':
        _require_bna_246_table()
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
    _require_bna_246_table()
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


def test_legacy_streamlit_entry_point_delegates_to_the_workspace():
    from conninfpy.app.components import external_connectogram as legacy
    from conninfpy.app.components.visualize_workspace import render_visualize_workspace

    assert legacy.render_visualize_workspace is render_visualize_workspace
    assert callable(legacy.render_external_connectogram)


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


def test_connectogram_control_order_17_3_42(tmp_path):
    """AC #7: verify pair 17-42 under order 17, 3, 42 in native BNA mode."""
    _require_bna_246_table()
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


def _text_obb(text_artist, renderer):
    bbox = text_artist.get_window_extent(renderer=renderer)
    # Use axes-aligned approximation when axis-aligned, or exact rotated corners
    rot = text_artist.get_rotation() % 360.0
    if abs(rot) < 1e-3 or abs(rot - 90.0) < 1e-3 or abs(rot - 180.0) < 1e-3 or abs(rot - 270.0) < 1e-3:
        x0, y0, x1, y1 = bbox.extents
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    text_artist.set_rotation(0.0)
    unrot = text_artist.get_window_extent(renderer=renderer)
    text_artist.set_rotation(rot)
    cx, cy = (bbox.x0 + bbox.x1) / 2.0, (bbox.y0 + bbox.y1) / 2.0
    w, h = unrot.width, unrot.height
    rad = np.deg2rad(rot)
    c, s = np.cos(rad), np.sin(rad)
    dx = np.array([-w / 2, w / 2, w / 2, -w / 2])
    dy = np.array([-h / 2, -h / 2, h / 2, h / 2])
    return np.column_stack([cx + dx * c - dy * s, cy + dx * s + dy * c])


def _polys_overlap(p1, p2):
    for poly in (p1, p2):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            proj1 = p1 @ axis
            proj2 = p2 @ axis
            if proj1.max() <= proj2.min() or proj2.max() <= proj1.min():
                return False
    return True


def test_bna_group_and_lobe_labels_scale_without_overlaps():
    _require_bna_246_table()
    atlas = AtlasInfo.bna_246()
    rng = np.random.default_rng(11)
    ids = [str(v) for v in rng.permutation(np.arange(1, 247))[:57]]
    adj = np.zeros((57, 57), dtype=float)
    adj[0, 1] = adj[1, 0] = 1.0
    adj[10, 25] = adj[25, 10] = 1.0
    data = prepare_external_connectogram(adj, matrix_type='adjacency', roi_ids=ids, atlas=atlas)

    sizes = {}
    for fs in (14.0, 15.0, 16.0):
        ax = plot_external_connectogram(data, label_fontsize=fs)
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Subregions (first 246), gyri (next ~48), lobes (next 14), footer (last)
        selected_sub = [t for t in ax.texts[:246] if t.get_visible() and t.get_text().strip()]
        assert all(': ' not in t.get_text() and not t.get_text().endswith(('_L', '_R')) for t in selected_sub)
        scaffold_rest = [t for t in ax.texts[246:-1] if t.get_visible()]
        gyrus_sizes = [t.get_fontsize() for t in scaffold_rest if t.get_fontsize() < max(x.get_fontsize() for x in scaffold_rest)]
        lobe_sizes = [t.get_fontsize() for t in scaffold_rest if t.get_fontsize() == max(x.get_fontsize() for x in scaffold_rest)]
        assert len(selected_sub) == 57
        # The selected ROI labels are the readable element: the outer rings only keep a modest
        # hierarchy above them instead of dwarfing them.
        sub_size = selected_sub[0].get_fontsize()
        assert abs(sub_size - fs) < 1e-6
        assert sub_size < min(gyrus_sizes) < min(lobe_sizes)
        assert min(lobe_sizes) <= 2.2 * sub_size
        sizes[fs] = (sub_size, min(gyrus_sizes), min(lobe_sizes))

        # Zero overlaps across subregions, gyri and lobes at every slider setting.
        sub_part = [(t, _text_obb(t, renderer)) for t in ax.texts[:246] if t.get_visible() and t.get_text().strip()]
        agg_part = [(t, _text_obb(t, renderer)) for t in ax.texts[246:-1] if t.get_visible() and t.get_text().strip()]
        for i in range(len(agg_part)):
            for j in range(i + 1, len(agg_part)):
                assert not _polys_overlap(agg_part[i][1], agg_part[j][1]), (
                    f"Group/lobe overlap at fs={fs}: {agg_part[i][0].get_text()} vs {agg_part[j][0].get_text()}"
                )
        for t_s, obb_s in sub_part:
            for t_a, obb_a in agg_part:
                assert not _polys_overlap(obb_s, obb_a), (
                    f"Sub-vs-group overlap at fs={fs}: {t_s.get_text()} vs {t_a.get_text()}"
                )
        for i in range(len(sub_part)):
            for j in range(i + 1, len(sub_part)):
                assert not _polys_overlap(sub_part[i][1], sub_part[j][1]), (
                    f"Sub-vs-sub overlap at fs={fs}: {sub_part[i][0].get_text()} vs {sub_part[j][0].get_text()}"
                )
        plt.close(fig)

    assert sizes[16.0][0] > sizes[14.0][0]
    assert sizes[16.0][1] >= sizes[14.0][1]
    assert sizes[16.0][2] > sizes[14.0][2]

    # When all 246 regions are selected without explicit label_fontsize, subregion texts are hidden
    # while keeping >= 246 text artists on the axes for scaffold compatibility.
    full = prepare_external_connectogram(np.ones((246, 246)), roi_ids=[str(x) for x in atlas.label_ids], atlas=atlas)
    ax_full = plot_external_connectogram(full)
    assert len(ax_full.texts) >= 246
    assert sum(1 for t in ax_full.texts[:246] if t.get_visible()) == 0
    plt.close(ax_full.figure)


def test_bna_compact_labels_keep_full_table_identities_and_custom_names_untouched():
    _require_bna_246_table()
    atlas = AtlasInfo.bna_246()
    ids = ["1", "2", "5"]
    adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    bna_data = prepare_external_connectogram(adj, matrix_type="adjacency", roi_ids=ids, atlas=atlas)
    # Table / data identities retain full _L/_R names
    assert all(str(lbl).endswith(("_L", "_R")) for lbl in bna_data.nodes["label"])
    ax = plot_external_connectogram(bna_data, label_fontsize=15.0)
    visible_sub = [t.get_text() for t in ax.texts[:246] if t.get_visible() and t.get_text().strip()]
    assert sorted(visible_sub) == ["A8m", "A8m", "A9l"]
    lobe_texts = [t.get_text() for t in ax.texts[246:-1] if "-" in t.get_text()]
    assert "FRO-L" in lobe_texts and "FRO-R" in lobe_texts
    plt.close(ax.figure)

    # Custom non-BNA names ending in _L / _R are never shortened
    rois = pd.DataFrame({
        "roi_id": ["c1", "c2", "c3"],
        "roi_name": ["CustomSeed_L", "CustomSeed_R", "MyROI_L"],
        "hemisphere": ["L", "R", "L"],
        "group": ["G1", "G1", "G2"],
    })
    custom_data = prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois)
    ax_c = plot_external_connectogram(custom_data, label_fontsize=8.0)
    drawn = "\n".join(t.get_text() for t in ax_c.texts)
    assert "CustomSeed_L" in drawn and "CustomSeed_R" in drawn and "MyROI_L" in drawn
    plt.close(ax_c.figure)


def test_external_default_inference_unit_edges_and_cli_and_static_no_grey_labels(tmp_path, capsys):
    from conninfpy.cli import main as cli_main

    adj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
    rois = pd.DataFrame({
        "roi_id": ["r1", "r2", "r3"],
        "roi_name": ["ROI 1", "ROI 2", "ROI 3"],
    })
    # Omitted, None, and blank default to "edges"; p_type and correction stay untouched
    for kw in [{}, {"inference_unit": None}, {"inference_unit": ""}, {"inference_unit": "   "}]:
        d = prepare_external_connectogram(
            adj, matrix_type="adjacency", rois=rois, correction="NBS FWE", **kw
        )
        assert d.inference_unit == "edges"
        assert d.p_type == "not_applicable"
        assert d.correction == "NBS FWE"

    pmat = np.array([[1.0, 0.01, 0.5], [0.01, 1.0, 0.5], [0.5, 0.5, 1.0]], dtype=float)
    d_p = prepare_external_connectogram(pmat, matrix_type="pvalue", rois=rois, alpha=0.05)
    assert d_p.inference_unit == "edges" and d_p.p_type == "unknown" and d_p.correction == "unknown"

    # Every explicit nonblank unit is preserved verbatim
    for explicit in ("edge", "component", "block", "unknown"):
        d_ex = prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois, inference_unit=explicit)
        assert d_ex.inference_unit == explicit

    # CLI connectogram defaults to "edges" when --inference-unit is omitted or blank, preserves explicit
    mat_csv = tmp_path / "adj.csv"
    rois_csv = tmp_path / "rois.csv"
    np.savetxt(mat_csv, adj, delimiter=",", fmt="%d")
    rois.to_csv(rois_csv, index=False)
    out_def = tmp_path / "cli_default.svg"
    assert cli_main([
        "plot", "connectogram", "--adjacency-matrix", str(mat_csv), "--rois", str(rois_csv), "--out", str(out_def)
    ]) == 0
    assert "Inference unit: edges" in capsys.readouterr().out

    out_blank = tmp_path / "cli_blank.svg"
    assert cli_main([
        "plot", "connectogram", "--adjacency-matrix", str(mat_csv), "--rois", str(rois_csv),
        "--inference-unit", "   ", "--out", str(out_blank),
    ]) == 0
    assert "Inference unit: edges" in capsys.readouterr().out

    out_exp = tmp_path / "cli_explicit.svg"
    assert cli_main([
        "plot", "connectogram", "--adjacency-matrix", str(mat_csv), "--rois", str(rois_csv),
        "--inference-unit", "unknown", "--out", str(out_exp),
    ]) == 0
    assert "Inference unit: unknown" in capsys.readouterr().out

    # Static BNA figure omits text on non-input atlas sectors even when an input ROI is isolated
    _require_bna_246_table()
    atlas = AtlasInfo.bna_246()
    bna_data = prepare_external_connectogram(adj, matrix_type="adjacency", roi_ids=["1", "2", "5"], atlas=atlas)
    ax = plot_external_connectogram(bna_data, label_fontsize=15.0)
    non_input_texts = [
        t for idx, t in enumerate(ax.texts[:246], start=1)
        if idx not in (1, 2, 5) and (t.get_visible() or t.get_text().strip())
    ]
    assert non_input_texts == []
    # Isolated ROI #5 still keeps its bold label, and lobe/gyrus labels stay drawn
    visible_sub = [t.get_text() for t in ax.texts[:246] if t.get_visible() and t.get_text().strip()]
    assert sorted(visible_sub) == ["A8m", "A8m", "A9l"]
    plt.close(ax.figure)
