"""NETSTAT-111 stage 4: display-only Schaefer/Yeo labels in plots and tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conninfpy.app.components.inference_results import _build_overview_figure, _components_for_display
from conninfpy.app.utils.result_views import (
    build_connectivity_maps_figure,
    display_roi_table,
    ordered_display_labels,
)
from conninfpy.atlas import AtlasInfo
from conninfpy.plot.matrices import _network_order, plot_effect_matrix
from conninfpy.plot.roi_labels import build_atlas_display_labels
from conninfpy.plot.summary import summary_figure
from conninfpy.results import InferenceResult


def _result(n):
    p = np.ones((n, n))
    stat = np.zeros((n, n))
    if n > 1:
        stat[0, 1] = stat[1, 0] = 2.0
        p[0, 1] = p[1, 0] = 0.01
    return InferenceResult(
        p,
        p.copy(),
        method="tstat",
        n_permutations=0,
        stat_positive=np.maximum(stat, 0),
        stat_negative=np.maximum(-stat, 0),
    )


def _mixed_atlas():
    return AtlasInfo(
        labels=[
            "7Networks_LH_Vis_1",
            "7Networks_RH_Default_PFCdPFCm_2",
            "L_Vis_1",
            "SeedOne_L",
        ],
        label_ids=[7, 19, 42, 99],
        networks=["Vis", "Default", "Vis", "Custom"],
    )


@pytest.mark.parametrize(
    "getter,n",
    [
        (AtlasInfo.schaefer_100_yeo7, 100),
        (AtlasInfo.schaefer_200_yeo7, 200),
        (AtlasInfo.schaefer_400_yeo7, 400),
    ],
)
def test_real_atlas_scales_have_unique_compact_labels_and_thinned_ticks(getter, n):
    atlas = getter()
    canonical = list(atlas.labels)
    labels = build_atlas_display_labels(atlas)
    assert len(labels) == len(set(labels)) == n
    assert atlas.labels == canonical
    ax = plot_effect_matrix(_result(n), atlas=atlas)
    positions = [int(tick) for tick in ax.get_xticks()]
    assert 0 < len(positions) <= 24
    perm, _, _ = _network_order(atlas)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [labels[int(perm[i])] for i in positions]
    assert all("7Networks_" not in tick.get_text() for tick in ax.get_xticklabels())
    plt.close(ax.figure)


def test_collisions_are_resolved_atlas_wide_then_permuted_and_subset():
    atlas = _mixed_atlas()
    labels = build_atlas_display_labels(atlas)
    assert labels == ["L_Vis_1 (7)", "R_Default_PFCdPFCm_2", "L_Vis_1 (42)", "SeedOne_L"]
    assert ordered_display_labels(atlas, 4, [3, 1, 0]) == [
        "SeedOne_L", "R_Default_PFCdPFCm_2", "L_Vis_1 (7)",
    ]
    ax = plot_effect_matrix(_result(4), atlas=atlas)
    perm, _, _ = _network_order(atlas)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [labels[int(i)] for i in perm]
    assert atlas.labels[0] == "7Networks_LH_Vis_1" and atlas.labels[2] == "L_Vis_1"
    plt.close(ax.figure)


def test_non_schaefer_names_pass_through_on_axes_without_network_block_renaming():
    atlas = AtlasInfo(labels=["A8m_L", "SeedOne_R", "Custom area"], networks=["Net A", "Net A", "Net B"])
    ax = plot_effect_matrix(_result(3), atlas=atlas)
    perm, _, _ = _network_order(atlas)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [atlas.labels[int(i)] for i in perm]
    assert all("Parcel" not in tick.get_text() for tick in ax.get_xticklabels())
    plt.close(ax.figure)


def test_app_connectivity_axes_use_the_same_permutation_and_preserve_stat_data():
    atlas = _mixed_atlas()
    result = _result(4)
    before = result.stat_signed.copy()
    fig, info = build_connectivity_maps_figure(result, atlas=atlas, method_name="TSTAT")
    labels = build_atlas_display_labels(atlas)
    expected = [labels[int(i)] for i in info["perm"]]
    assert [tick.get_text() for tick in fig.axes[0].get_xticklabels()] == expected
    matrix_axes = [axis for axis in fig.axes if axis.get_label() != "<colorbar>"]
    assert [tick.get_text() for tick in matrix_axes[1].get_yticklabels()] == expected
    np.testing.assert_array_equal(result.stat_signed, before)
    plt.close(fig)


def test_connectivity_screen_layout_is_2x2_without_changing_export_figure(monkeypatch):
    atlas = AtlasInfo.schaefer_100_yeo7()
    result = _result(len(atlas))
    monkeypatch.setattr(type(result), "effect_map", lambda self: self.stat_signed)
    truth = np.zeros_like(result.stat_signed)
    export_fig, export_info = build_connectivity_maps_figure(
        result, atlas=atlas, method_name="TSTAT", effect_mask=truth,
    )
    screen_fig, screen_info = build_connectivity_maps_figure(
        result, atlas=atlas, method_name="TSTAT", effect_mask=truth, screen_layout=True,
    )
    try:
        export_axes = [ax for ax in export_fig.axes if ax.get_images()]
        screen_axes = [ax for ax in screen_fig.axes if ax.get_images()]
        assert len(export_axes) == len(screen_axes) == 4
        assert tuple(export_fig.get_size_inches()) == pytest.approx((20.8, 4.8))
        assert len({round(ax.get_position().y0, 3) for ax in export_axes}) == 1
        assert len({round(ax.get_position().x0, 3) for ax in screen_axes}) == 2
        assert len({round(ax.get_position().y0, 3) for ax in screen_axes}) == 2
        assert np.array_equal(export_info["perm"], screen_info["perm"])
        for export_ax, screen_ax in zip(export_axes, screen_axes, strict=True):
            np.testing.assert_array_equal(
                export_ax.get_images()[0].get_array(), screen_ax.get_images()[0].get_array(),
            )
            assert 0 < len(screen_ax.get_xticks()) <= 16
            assert all(tick.get_fontsize() == 8 for tick in screen_ax.get_xticklabels())
            assert all("7Networks_" not in tick.get_text() for tick in screen_ax.get_xticklabels())
    finally:
        plt.close(export_fig)
        plt.close(screen_fig)


def test_overview_identifies_permuted_display_order_without_dense_labels():
    fig, info = _build_overview_figure(_result(4), _mixed_atlas(), "TSTAT", 0.05)
    try:
        assert info["ordered_by_network"] is True
        assert len(fig.axes[0].get_xticklabels()) <= 10
        for ax in fig.axes[:2]:
            assert ax.get_xlabel() == "ROI display-order index"
            assert ax.get_ylabel() == "ROI display-order index"
    finally:
        plt.close(fig)


def test_display_tables_are_compact_copies_while_csv_frames_stay_canonical():
    atlas = _mixed_atlas()
    labels = build_atlas_display_labels(atlas)
    edges = pd.DataFrame({
        "roi_i": [0, 1], "roi_j": [2, 3],
        "roi_i_name": [atlas.labels[0], atlas.labels[1]],
        "roi_j_name": [atlas.labels[2], atlas.labels[3]],
        "p_positive": [0.01, 0.02],
    })
    shown = display_roi_table(edges, atlas)
    assert shown["roi_i_name"].tolist() == [labels[0], labels[1]]
    assert shown["roi_j_name"].tolist() == [labels[2], labels[3]]
    assert edges["roi_i_name"].tolist() == [atlas.labels[0], atlas.labels[1]]
    assert "7Networks_LH_Vis_1" in edges.to_csv(index=False)
    assert "7Networks_LH_Vis_1" not in shown.to_csv(index=False)

    nodes = pd.DataFrame({"roi": [0, 1, 2, 3], "roi_name": atlas.labels})
    shown_nodes = display_roi_table(nodes, atlas)
    assert shown_nodes["roi_name"].tolist() == labels
    assert nodes["roi_name"].tolist() == atlas.labels


def test_nbs_component_display_is_compact_but_export_source_keeps_original_names():
    atlas = _mixed_atlas()
    table = pd.DataFrame({
        "tail": ["positive"], "component_id": [1], "n_edges": [1], "n_nodes": [2],
        "statistic": [2.0], "p_fwer": [0.01], "significant": [True],
        "nodes": [[0, 2]], "roi_names": [[atlas.labels[0], atlas.labels[2]]],
    })
    table.attrs["statistic_type"] = "extent"
    direction = {"positive": "increase"}
    canonical = _components_for_display(table, direction)
    compact = _components_for_display(table, direction, atlas=atlas)
    assert canonical.loc[0, "ROI names"] == f"{atlas.labels[0]}; {atlas.labels[2]}"
    assert compact.loc[0, "ROI names"] == "L_Vis_1 (7); L_Vis_1 (42)"
    assert "7Networks_LH_Vis_1" in canonical.to_csv(index=False)


def test_summary_figure_uses_compact_axes_and_compact_table_only():
    atlas = _mixed_atlas()
    fig = summary_figure(_result(4), atlas=atlas, top_k=2)
    effect_axis = fig.axes[0]
    assert all("7Networks_" not in tick.get_text() for tick in effect_axis.get_xticklabels())
    table_axis = next(axis for axis in fig.axes if axis.tables)
    assert table_axis.tables, "summary edge table is missing"
    cell_text = "\n".join(cell.get_text().get_text() for cell in table_axis.tables[0].get_celld().values())
    assert "L_Vis_1 (7)" in cell_text and "7Networks_LH_Vis_1" not in cell_text
    plt.close(fig)
