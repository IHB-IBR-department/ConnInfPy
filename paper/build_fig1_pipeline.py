"""Build Main Figure 1: ConnInfPy 2.0 end-to-end workflow diagram (600 DPI).

Outputs:
    - paper/figures/figures/fig1_pipeline.png
    - ../PaperNN/ConnInfPy__connectome_inference/figs/figures/fig1_pipeline.png
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Wedge
from matplotlib.path import Path as MplPath

from conninfpy import combat_harmonize
from conninfpy.enhance import (
    cnbs_block_means,
    cnbs_blocks,
    get_fbc_tfnbs_score,
    get_nbs_score,
    get_network_informed_tfnbs_score,
    get_tfnbs_score,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "figure.dpi": 150,
})

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_REPO = REPO_ROOT / "paper" / "figures" / "figures" / "fig1_pipeline.png"
OUT_PAPER = (
    REPO_ROOT.parent
    / "PaperNN"
    / "ConnInfPy__connectome_inference"
    / "figs"
    / "figures"
    / "fig1_pipeline.png"
)


def _make_modular_mask(n_nodes: int = 24, n_modules: int = 3, effect_blocks=(0,)) -> np.ndarray:
    mod_size = n_nodes // n_modules
    mask = np.zeros((n_nodes, n_nodes), dtype=int)
    for m in effect_blocks:
        sl = slice(m * mod_size, (m + 1) * mod_size)
        mask[sl, sl] = 1
    np.fill_diagonal(mask, 0)
    return mask


def _make_subject_fc(
    n_subj: int = 9,
    n_nodes: int = 24,
    site_effects: np.ndarray | None = None,
    planted_mask: np.ndarray | None = None,
    planted_strength: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_modules = 3
    mod_size = n_nodes // n_modules
    base = np.full((n_nodes, n_nodes), 0.05)
    for m in range(n_modules):
        sl = slice(m * mod_size, (m + 1) * mod_size)
        base[sl, sl] = 0.30
    np.fill_diagonal(base, 1.0)
    base = 0.5 * (base + base.T)
    fc_stack = np.zeros((n_subj, n_nodes, n_nodes))
    for i in range(n_subj):
        noise = rng.normal(0, 0.04, (n_nodes, n_nodes))
        noise = 0.5 * (noise + noise.T)
        mat = base + noise
        if site_effects is not None:
            mat += site_effects[i]
        if planted_mask is not None:
            mat += planted_strength * planted_mask
        np.fill_diagonal(mat, 1.0)
        fc_stack[i] = mat
    return fc_stack


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str = "#f4f7fb",
    ec: str = "#3b5978",
    title_color: str = "#16293d",
    lw: float = 1.0,
    title_size: float = 7.6,
    body_size: float = 6.5,
    linespacing: float = 1.28,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        fc=fc,
        ec=ec,
        lw=lw,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.02 * w + 0.012,
        y + h - 0.025,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        x + 0.02 * w + 0.012,
        y + h - 0.145,
        body,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=body_size,
        color="#23303d",
        linespacing=linespacing,
        zorder=3,
    )


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = "#3b5978"):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=10,
        lw=1.1,
        color=color,
        zorder=4,
    )
    ax.add_patch(arr)


def panel_A_inputs(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left: miniature subject FC stack
    fig = ax.figure
    sub = ax.get_subplotspec().subgridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.08)
    sub_left = sub[0].subgridspec(2, 2, wspace=0.10, hspace=0.12)
    mask = _make_modular_mask(24, 3, (0,))
    site_eff = np.array([-0.06, 0.0, 0.06, 0.0])
    fc = _make_subject_fc(4, 24, site_effects=site_eff, planted_mask=mask, planted_strength=0.18)
    site_cols = ["#0072B2", "#E69F00", "#009E73", "#0072B2"]
    for k in range(4):
        a = fig.add_subplot(sub_left[k // 2, k % 2])
        a.imshow(fc[k], cmap="viridis", vmin=-0.05, vmax=0.45)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_edgecolor(site_cols[k])
            sp.set_linewidth(1.8)
    a_r = fig.add_subplot(sub[1])
    a_r.axis("off")
    _box(
        a_r,
        0.02,
        0.05,
        0.96,
        0.90,
        "Connectivity Inputs",
        "• Time series → compute_connectivity()\n"
        "  (Pearson, Ledoit–Wolf, OAS, n_valid_tr)\n"
        "• Connectivity matrices (n × N × N;\n"
        "  n participants, N ROIs)\n"
        "• missing='available_case'\n"
        "  (handles constant / missing ROIs)\n"
        "• Opt-in motion_qc: descriptive QC–FC\n"
        "  (Spearman r vs FD/dist.; no filtering)",
        fc="#eef5fb",
        ec="#0072B2",
        title_size=8.3,
        body_size=6.9,
        linespacing=1.34,
    )


def panel_B_design(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(
        ax,
        0.01,
        0.53,
        0.98,
        0.43,
        "Path 1: t-test (no confounds / no ComBat)",
        "• analyze(group1, group2, test_type='two-sample'|'paired')\n"
        "• Welch / Student / paired t; exact sign-flip or label perm.",
        fc="#f3f6fa",
        ec="#4d648d",
        title_size=8.3,
        body_size=7.1,
        linespacing=1.42,
    )
    _box(
        ax,
        0.01,
        0.04,
        0.98,
        0.43,
        "Path 2: Freedman–Lane GLM (confounds & multi-site)",
        "• analyze(Y, interest=x, confounds=C, interactions=..., strata=s)\n"
        "• Group × Condition, multi-contrast in 1 pass (compute_p_val_glm_multi)",
        fc="#edf7f1",
        ec="#009E73",
        title_size=8.3,
        body_size=7.0,
        linespacing=1.42,
    )


def panel_C_multisite(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rng = np.random.default_rng(7)
    n_per_site = 8
    sites = np.repeat([0, 1, 2], n_per_site)
    site_shifts = np.array([-0.10, 0.0, 0.10])
    site_scales = np.array([0.65, 1.0, 1.45])
    subj_var = rng.normal(0.0, 0.025, size=sites.size) * site_scales[sites]
    site_eff = site_shifts[sites] + subj_var
    fc = _make_subject_fc(
        sites.size,
        24,
        site_effects=site_eff,
        planted_mask=_make_modular_mask(24, 3, (0,)),
        planted_strength=0.18,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc_harm = combat_harmonize(fc, sites=sites).Y_adjusted

    iu = np.triu_indices(24, 1)
    mean_before = fc[:, iu[0], iu[1]].mean(axis=1)
    mean_after = fc_harm[:, iu[0], iu[1]].mean(axis=1)

    _box(
        ax,
        0.01,
        0.04,
        0.98,
        0.92,
        "Multi-Site Handling (GLM Path Only)",
        "• Site dummies in GLM (no ComBat)\n"
        "• ComBat only (preserve confounds)\n"
        "• ComBat + site dummies\n"
        "  (auto: GLM + sites + confounds)\n"
        "• Site-blocked perm. (strata=sites)\n"
        "• Note: skipped on two-sample path",
        fc="#fff6eb",
        ec="#D55E00",
        title_size=8.0,
        body_size=6.6,
        linespacing=1.18,
    )

    a0 = ax.inset_axes([0.18, 0.10, 0.30, 0.27], zorder=4)
    a1 = ax.inset_axes([0.60, 0.10, 0.30, 0.27], zorder=4)
    site_cols = ["#0072B2", "#E69F00", "#009E73"]
    all_vals = np.concatenate([mean_before, mean_after])
    pad = 0.03
    y_lo, y_hi = float(all_vals.min() - pad), float(all_vals.max() + pad)
    grand_mean = float(mean_after.mean())

    for sub_ax, vals, title in ((a0, mean_before, "Before"), (a1, mean_after, "ComBat")):
        sub_ax.set_facecolor("white")
        sub_ax.axhline(grand_mean, color="#9aa5b1", ls="--", lw=0.7, zorder=1)
        data = [vals[sites == s] for s in range(3)]
        bp = sub_ax.boxplot(
            data,
            positions=[0, 1, 2],
            widths=0.50,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#16293d", "lw": 1.1},
            whiskerprops={"color": "#52606d", "lw": 0.8},
            capprops={"color": "#52606d", "lw": 0.8},
        )
        for patch, col in zip(bp["boxes"], site_cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
            patch.set_edgecolor(col)
            patch.set_linewidth(0.9)
        for s, col in enumerate(site_cols):
            xs = s + rng.uniform(-0.14, 0.14, size=n_per_site)
            sub_ax.scatter(xs, data[s], s=8, color=col, alpha=0.85, linewidths=0, zorder=3)
        sub_ax.set_ylim(y_lo, y_hi)
        sub_ax.set_xticks([0, 1, 2])
        sub_ax.set_xticklabels(["S1", "S2", "S3"], fontsize=6.4)
        sub_ax.set_title(title, fontsize=7.0, pad=2)
        sub_ax.tick_params(axis="y", labelsize=6.0, length=2, pad=1)
        sub_ax.tick_params(axis="x", length=2, pad=1)
        for sp in ("top", "right"):
            sub_ax.spines[sp].set_visible(False)

    a0.set_ylabel("Mean FC", fontsize=6.4, labelpad=2)
    a1.set_yticklabels([])
    _arrow(ax, 0.50, 0.24, 0.58, 0.24, "#D55E00")


def panel_D_operators(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig = ax.figure
    sub = ax.get_subplotspec().subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.06)

    # Left: 6 actual conninfpy.enhance operator outputs on a signed synthetic t-matrix
    # Unequal functional blocks [4, 8, 12] + disjoint/bridge edges so TFNBS
    # (topological), cNBS (signed block), NI-TFNBS (block capacity M_B) and
    # FBC-TFNBS (within-block support >= m_min) are all visually distinct.
    sub_ops = sub[0].subgridspec(1, 6, wspace=0.14)
    rng = np.random.default_rng(11)
    n_nodes = 24
    block_sizes = [4, 8, 12]
    boundaries = np.cumsum(block_sizes)[:-1]
    bl = np.concatenate([np.full(sz, idx) for idx, sz in enumerate(block_sizes)])
    T = rng.normal(0, 0.45, (n_nodes, n_nodes))
    T = 0.5 * (T + T.T)
    # 1) Dense cluster in small block 0 (4 nodes, 6 possible edges; 5 active -> high density)
    for i in range(4):
        for j in range(i + 1, 4):
            if not (i == 2 and j == 3):
                T[i, j] = T[j, i] = 3.1
    # 2) Negative block in medium block 1 (nodes 4..11) -> visible in signed cNBS
    for i in range(4, 12):
        for j in range(i + 1, 12):
            T[i, j] = T[j, i] = -2.4
    # 3) 6 disjoint edges in large block 2 (nodes 12..23, no shared nodes):
    #    weak in TFNBS (extent=1), diluted by sqrt(M_B) in NI-TFNBS, boosted in FBC-TFNBS (k=6)
    for i, j in ((12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (22, 23)):
        T[i, j] = T[j, i] = 2.9
    # 4) 2 cross-block edges in (0, 2) bridging block 0 to (12, 13):
    #    pulled into block 0's topological cluster in TFNBS, suppressed in FBC-TFNBS (< 3)
    for i, j in ((0, 12), (1, 14)):
        T[i, j] = T[j, i] = 2.9
    np.fill_diagonal(T, 0.0)

    nbs_ext = get_nbs_score(T, threshold=2.0, stat_type="extent")
    nbs_int = get_nbs_score(T, threshold=2.0, stat_type="intensity")
    tfnbs_sc = get_tfnbs_score(T, e=0.4, h=3.0, start_thres=1.65)
    _blocks = cnbs_blocks(bl, n_nodes)
    _means = cnbs_block_means(T, _blocks)
    cnbs_sc = np.where(_blocks.edge_block >= 0, _means[np.maximum(_blocks.edge_block, 0)], 0.0)
    np.fill_diagonal(cnbs_sc, 0.0)
    ni_sc = get_network_informed_tfnbs_score(T, net_labels=bl, e=0.4, h=3.0, start_thres=1.65)
    fbc_sc = get_fbc_tfnbs_score(T, net_labels=bl, e=0.4, h=3.0, start_thres=1.65, min_cluster_size=3)

    ops = [
        (nbs_ext, r"NBS Ext ($\tau=2$)"),
        (nbs_int, r"NBS Int $\Sigma(t-\tau)$"),
        (tfnbs_sc, "TFNBS\n(E=0.4, H=3.0)"),
        (cnbs_sc, "cNBS\n(signed block)"),
        (ni_sc, "NI-TFNBS\n(block density)"),
        (fbc_sc, r"FBC-TFNBS" + "\n" + r"($m_{\min}=3$)"),
    ]
    for k, (mat, ttl) in enumerate(ops):
        a = fig.add_subplot(sub_ops[k])
        vmax = float(np.max(mat)) if np.any(mat > 0) else 1.0
        vmin = float(np.min(mat)) if np.any(mat < 0) else 0.0
        cmap = "RdBu_r" if vmin < 0 else "viridis"
        if vmin < 0:
            vlim = max(abs(vmin), abs(vmax), 1e-6)
            a.imshow(mat, cmap=cmap, vmin=-vlim, vmax=vlim)
        else:
            a.imshow(mat, cmap=cmap, vmin=0, vmax=vmax)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(ttl, fontsize=7.3, pad=3)
        for b in boundaries:
            a.axvline(b - 0.5, color="white", lw=0.4, alpha=0.65)
            a.axhline(b - 0.5, color="white", lw=0.4, alpha=0.65)

    a_r = fig.add_subplot(sub[1])
    a_r.axis("off")
    _box(
        a_r,
        0.02,
        0.04,
        0.96,
        0.92,
        "Shared Permutation Engine",
        "• Default: TFNBS — step-free integration\n"
        "  (no grid-step hyperparameter; legacy n kept)\n"
        "• Accepts single (E, H) pair or full (E, H) grid\n"
        "• Empirical perm. p = (b+1)/(B+1); opt-in GPD/gamma\n"
        "• two_tailed=True (joint max-null) or tested_tail",
        fc="#f3f1fa",
        ec="#6b4c9a",
        title_size=8.6,
        body_size=7.4,
        linespacing=1.50,
    )


def panel_E_interpretation(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig = ax.figure
    sub = ax.get_subplotspec().subgridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.04)

    # Left: 3-stage interpretation pipeline cards
    ax_left = fig.add_subplot(sub[0])
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, 1)
    ax_left.axis("off")
    _box(
        ax_left,
        0.012,
        0.05,
        0.296,
        0.88,
        "1. Unit-Preserving",
        "• ResultBundle & *_meta.json\n"
        "• component_report()\n"
        "  (connected components)\n"
        "• node_summary() (hub mass)\n"
        "• block_report() (net-pairs)\n"
        "• subject_influence() (LOO)",
        fc="#f0f6fa",
        ec="#0072B2",
        title_size=7.3,
        body_size=6.35,
        linespacing=1.35,
    )
    _arrow(ax_left, 0.322, 0.49, 0.338, 0.49, "#0072B2")
    _box(
        ax_left,
        0.352,
        0.05,
        0.296,
        0.88,
        "2. BNA-246 + SUIT Cerebellum",
        "• Tissue-first annotate_rois()\n"
        "  (sphere / parcel / point)\n"
        "• purity >= 0.50; explicit\n"
        "  mixed / unassigned ROIs\n"
        "• Opt-in cerebellum='anatom'\n"
        "• Coord. space & BrainMap",
        fc="#edf7f1",
        ec="#009E73",
        title_size=7.0,
        body_size=6.35,
        linespacing=1.35,
    )
    _arrow(ax_left, 0.662, 0.49, 0.678, 0.49, "#009E73")
    _box(
        ax_left,
        0.692,
        0.05,
        0.296,
        0.88,
        "3. Neuroanatomical Visuals",
        "• plot_connectogram():\n"
        "  L/R lobes + CBM sector &\n"
        "  crossed cerebello-cortical\n"
        "• coupling() & class matrix:\n"
        "  stronger + / weaker − / flip\n"
        "• BNA homolog_id markers",
        fc="#fdf3eb",
        ec="#CC79A7",
        title_size=7.3,
        body_size=6.35,
        linespacing=1.35,
    )

    # Right: Connectogram + Coupling-Classes preview using ConnInfPy palettes
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import PathPatch, Wedge
    from matplotlib.path import Path as MplPath
    from conninfpy.plot.connectograms import _LOBES, _YEO7_COLORS
    from conninfpy.plot.coupling import COUPLING_CLASS_COLORS

    ax_vis = fig.add_subplot(sub[1])
    ax_vis.axis("off")

    # 3a) Miniature BNA-style connectogram (L/R lobes + CBM sector)
    ax_cg = ax_vis.inset_axes([0.00, 0.03, 0.50, 0.80])
    ax_cg.set_aspect("equal")
    ax_cg.set_xlim(-1.28, 1.28)
    ax_cg.set_ylim(-1.28, 1.24)
    ax_cg.axis("off")
    ax_cg.set_title("plot_connectogram()\nL/R lobes + CBM", fontsize=7.1, pad=2)

    lobe_order = ["Frontal", "Insular", "Limbic", "Temporal", "Parietal", "Occipital", "Subcortical"]
    net_cols = list(_YEO7_COLORS.values())
    # Right side: 90 -> -72 deg (clockwise from top); Left side: 90 -> 252 deg; CBM at bottom (-108 -> -72)
    span_each = 160.0 / len(lobe_order)
    node_angles = {}
    for side, sign in (("R", -1.0), ("L", 1.0)):
        for idx, lobe in enumerate(lobe_order):
            code, col = _LOBES[lobe]
            t0 = 90.0 + sign * (4.0 + idx * span_each)
            t1 = 90.0 + sign * (4.0 + (idx + 1) * span_each - 1.8)
            a_lo, a_hi = min(t0, t1), max(t0, t1)
            ax_cg.add_patch(Wedge((0, 0), 1.02, a_lo, a_hi, width=0.16, fc=col, ec="white", lw=0.6))
            ax_cg.add_patch(Wedge((0, 0), 0.84, a_lo, a_hi, width=0.10, fc=net_cols[idx % len(net_cols)], ec="white", lw=0.5, alpha=0.88))
            mid = 0.5 * (a_lo + a_hi)
            node_angles[(side, lobe)] = np.deg2rad(mid)
            if lobe in ("Frontal", "Temporal", "Parietal", "Occipital", "Subcortical"):
                lx, ly = 1.15 * np.cos(np.deg2rad(mid)), 1.15 * np.sin(np.deg2rad(mid))
                ax_cg.text(lx, ly, code, fontsize=5.5, ha="center", va="center", color="#23303d")

    # Bottom Cerebellum (CBM) sector
    _, cbm_col = _LOBES["Cerebellum"]
    ax_cg.add_patch(Wedge((0, 0), 1.02, -108.0, -72.0, width=0.16, fc=cbm_col, ec="white", lw=0.7))
    ax_cg.add_patch(Wedge((0, 0), 0.84, -108.0, -72.0, width=0.10, fc=net_cols[5], ec="white", lw=0.5, alpha=0.88))
    ax_cg.text(0.0, -1.16, "CBM", fontsize=5.8, fontweight="bold", ha="center", va="center", color="#23303d")
    ax_cg.text(-1.12, 1.06, "L", fontsize=6.8, fontweight="bold", ha="center", va="center", color="#16293d")
    ax_cg.text(1.12, 1.06, "R", fontsize=6.8, fontweight="bold", ha="center", va="center", color="#16293d")
    node_angles[("M", "CBM_L")] = np.deg2rad(-98.0)
    node_angles[("M", "CBM_R")] = np.deg2rad(-82.0)

    chords = [
        (("L", "Frontal"), ("R", "Frontal"), "#CD3E4E", 1.5),
        (("L", "Frontal"), ("L", "Parietal"), "#E69422", 1.3),
        (("R", "Frontal"), ("R", "Temporal"), "#4682B4", 1.1),
        (("L", "Parietal"), ("R", "Parietal"), "#00760E", 1.2),
        (("M", "CBM_L"), ("R", "Frontal"), "#781286", 1.5),
        (("M", "CBM_R"), ("L", "Parietal"), "#781286", 1.3),
        (("L", "Subcortical"), ("R", "Frontal"), "#C43AFA", 0.9),
    ]
    r_in = 0.72
    for src, dst, col, lw in chords:
        a1, a2 = node_angles[src], node_angles[dst]
        p0 = (r_in * np.cos(a1), r_in * np.sin(a1))
        p2 = (r_in * np.cos(a2), r_in * np.sin(a2))
        path = MplPath([p0, (0.0, 0.0), p2], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
        ax_cg.add_patch(PathPatch(path, fc="none", ec=col, lw=lw, alpha=0.78))

    # 3b) Miniature coupling-classes matrix with BNA homolog_id markers
    ax_cp = ax_vis.inset_axes([0.53, 0.12, 0.45, 0.71])
    ax_cp.set_title("plot_coupling_classes()\nclasses + homologs", fontsize=7.1, pad=2)
    class_names = [
        "no change",
        "stronger positive coupling",
        "weaker positive coupling",
        "stronger anticorrelation",
        "weaker anticorrelation",
        "sign change: positive to negative",
        "sign change: negative to positive",
    ]
    cmap_cp = ListedColormap([COUPLING_CLASS_COLORS[c] for c in class_names])
    n_cp = 14
    mat = np.zeros((n_cp, n_cp), dtype=float)
    # Plant structured blocks of coupling classes (symmetric)
    mat[0:4, 0:4] = 1        # stronger positive
    mat[4:7, 4:7] = 2        # weaker positive
    mat[0:4, 8:11] = 3       # stronger anticorrelation
    mat[8:11, 0:4] = 3
    mat[7:11, 7:11] = 4      # weaker anticorrelation
    mat[2:5, 11:14] = 5      # sign flip + -> -
    mat[11:14, 2:5] = 5
    mat[11:14, 11:14] = 6    # sign flip - -> +
    np.fill_diagonal(mat, np.nan)
    cmap_cp.set_bad("#f5f5f5")
    ax_cp.imshow(mat, cmap=cmap_cp, vmin=-0.5, vmax=len(class_names) - 0.5, interpolation="nearest")
    # Overlay BNA homolog_id pairs (L/R paired indices: (i, i+7))
    hom_i = np.array([0, 1, 2, 3, 4, 5, 6])
    hom_j = hom_i + 7
    ax_cp.scatter(
        np.concatenate([hom_j, hom_i]),
        np.concatenate([hom_i, hom_j]),
        s=10,
        facecolors="white",
        edgecolors="#16293d",
        linewidths=0.6,
        zorder=4,
    )
    ax_cp.set_xticks([])
    ax_cp.set_yticks([])
    # Compact inline legend beneath coupling matrix
    legend_items = [
        ("#2166ac", "stronger +"),
        ("#b2182b", "stronger −"),
        ("#762a83", "sign flip"),
        ("white", "homolog"),
    ]
    for idx, (col, lbl) in enumerate(legend_items):
        row = idx // 2
        col_i = idx % 2
        x_pt = 0.04 + col_i * 0.52
        y_pt = -0.10 - row * 0.11
        ax_cp.scatter(
            [x_pt],
            [y_pt],
            s=18,
            fc=col,
            ec="#16293d" if col == "white" else col,
            lw=0.6,
            transform=ax_cp.transAxes,
            clip_on=False,
        )
        ax_cp.text(
            x_pt + 0.06,
            y_pt,
            lbl,
            transform=ax_cp.transAxes,
            ha="left",
            va="center",
            fontsize=6.0,
            color="#23303d",
            clip_on=False,
        )


def build_detailed_figure():
    fig = plt.figure(figsize=(13.5, 9.2), constrained_layout=False)
    gs = GridSpec(
        nrows=3,
        ncols=3,
        figure=fig,
        height_ratios=[1.02, 0.92, 0.96],
        width_ratios=[1.12, 1.08, 0.80],
        left=0.03,
        right=0.98,
        top=0.90,
        bottom=0.05,
        wspace=0.14,
        hspace=0.34,
    )

    ax_A = fig.add_subplot(gs[0, 0])
    ax_B = fig.add_subplot(gs[0, 1])
    ax_C = fig.add_subplot(gs[0, 2])
    ax_D = fig.add_subplot(gs[1, :])
    ax_E = fig.add_subplot(gs[2, :])

    panel_A_inputs(ax_A)
    panel_B_design(ax_B)
    panel_C_multisite(ax_C)
    panel_D_operators(ax_D)
    panel_E_interpretation(ax_E)

    # Panel headers
    fig.text(0.03, 0.922, "A.  Connectivity Inputs", fontsize=9.5, fontweight="bold", color="#16293d")
    fig.text(0.395, 0.922, "B.  Statistical Design", fontsize=9.5, fontweight="bold", color="#16293d")
    fig.text(0.748, 0.922, "C.  Multi-Site Harmonization", fontsize=9.5, fontweight="bold", color="#16293d")
    fig.text(0.03, ax_D.get_position().y1 + 0.014, "D.  Topology-Aware Enhancement & Permutation FWER", fontsize=9.5, fontweight="bold", color="#16293d")
    fig.text(0.03, ax_E.get_position().y1 + 0.014, "E.  Neuroanatomical Interpretation Layer (Tissue-First BNA-246 + Opt-in SUIT Cerebellum)", fontsize=9.5, fontweight="bold", color="#16293d")

    fig.suptitle(
        "ConnInfPy 2.0 End-to-End Connectome Inference & Neuroanatomical Interpretation Workflow",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
        color="#102030",
    )

    return fig


def _rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#ffffff",
    ec: str = "#cbd5e1",
    lw: float = 0.9,
    r: float = 0.06,
    ls: str = "-",
    alpha: float = 1.0,
    zorder: float = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc,
        ec=ec,
        lw=lw,
        ls=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arr(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#334155",
    lw: float = 1.15,
    ms: float = 9.5,
    ls: str = "-",
    rad: float = 0.0,
    zorder: float = 6,
):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=ms,
        lw=lw,
        ls=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _polyline_halo_polygon(pts: np.ndarray, radius: float, n_arc: int = 12) -> np.ndarray:
    """Compute a clean offset polygon around a gentle open polyline."""
    pts = np.asarray(pts, dtype=float)
    segs = np.diff(pts, axis=0)
    lens = np.linalg.norm(segs, axis=1, keepdims=True)
    dirs = segs / np.maximum(lens, 1e-9)
    norms = np.column_stack([-dirs[:, 1], dirs[:, 0]])

    left_pts = []
    right_pts = []
    # Start cap
    a_start = np.arctan2(norms[0, 1], norms[0, 0])
    ang = np.linspace(a_start, a_start + np.pi, n_arc)
    start_cap = pts[0] + radius * np.column_stack([np.cos(ang), np.sin(ang)])

    # Interior vertices
    for i in range(1, len(pts) - 1):
        n0, n1 = norms[i - 1], norms[i]
        # Left side offset
        bis_l = n0 + n1
        bl_len = np.linalg.norm(bis_l)
        if bl_len < 1e-6:
            left_pts.append(pts[i] + radius * n0)
        else:
            bis_l /= bl_len
            scale = min(1.35, 1.0 / max(np.dot(bis_l, n0), 0.55))
            left_pts.append(pts[i] + radius * scale * bis_l)
        # Right side offset
        bis_r = -(n0 + n1)
        br_len = np.linalg.norm(bis_r)
        if br_len < 1e-6:
            right_pts.append(pts[i] - radius * n0)
        else:
            bis_r /= br_len
            scale = min(1.35, 1.0 / max(np.dot(bis_r, -n0), 0.55))
            right_pts.append(pts[i] + radius * scale * bis_r)

    # End cap
    a_end = np.arctan2(-norms[-1, 1], -norms[-1, 0])
    ang = np.linspace(a_end, a_end + np.pi, n_arc)
    end_cap = pts[-1] + radius * np.column_stack([np.cos(ang), np.sin(ang)])

    # Assemble counter-clockwise boundary: start_cap (left->right), right_pts, end_cap (right->left), reversed left_pts
    boundary = [start_cap]
    if right_pts:
        boundary.append(np.array(right_pts))
    boundary.append(end_cap)
    if left_pts:
        boundary.append(np.array(left_pts[::-1]))
    return np.vstack(boundary)


def _draw_matrix_stack(ax, cx: float, cy: float, size: float = 0.36):
    """Draw a crisp 3D stack of three symmetric zero-diagonal matrices."""
    offsets = [(0.06, 0.055), (0.03, 0.027), (0.0, 0.0)]
    n_grid = 5
    cell = size / n_grid
    # Symmetric mock intensities (zero diagonal)
    vals = np.array([
        [0.0, 0.75, 0.60, 0.15, 0.25],
        [0.75, 0.0, 0.70, 0.20, 0.15],
        [0.60, 0.70, 0.0, 0.45, 0.20],
        [0.15, 0.20, 0.45, 0.0, 0.80],
        [0.25, 0.15, 0.20, 0.80, 0.0],
    ])
    for idx, (ox, oy) in enumerate(offsets):
        x0 = cx - size / 2 + ox - 0.03
        y0 = cy - size / 2 + oy - 0.025
        if idx < 2:
            _rbox(ax, x0, y0, size, size, fc="#e2e8f0" if idx == 0 else "#f1f5f9", ec="#64748b", lw=0.75, r=0.02, zorder=4 + idx)
        else:
            _rbox(ax, x0, y0, size, size, fc="#ffffff", ec="#1e3a5f", lw=1.0, r=0.015, zorder=6)
            for i in range(n_grid):
                for j in range(n_grid):
                    rx = x0 + j * cell + 0.004
                    ry = y0 + (n_grid - 1 - i) * cell + 0.004
                    if i == j:
                        col = "#ffffff"
                    elif vals[i, j] > 0.65:
                        col = "#2b6cb0"
                    elif vals[i, j] > 0.40:
                        col = "#63a4d8"
                    else:
                        col = "#dbeafe"
                    ax.add_patch(
                        FancyBboxPatch(
                            (rx, ry),
                            cell - 0.008,
                            cell - 0.008,
                            boxstyle="square,pad=0.0",
                            fc=col,
                            ec="#cbd5e1" if i == j else "none",
                            lw=0.35 if i == j else 0.0,
                            zorder=7,
                        )
                    )
            # Subtle diagonal zero line
            ax.plot(
                [x0 + 0.02, x0 + size - 0.02],
                [y0 + size - 0.02, y0 + 0.02],
                color="#94a3b8",
                lw=0.65,
                ls=":",
                zorder=8,
            )


def _draw_panel_header(ax, x: float, y: float, tag: str, title: str, subtitle: str | None = None):
    """Draw bold uppercase panel tag + title."""
    ax.text(
        x,
        y,
        tag,
        fontsize=11.0,
        fontweight="bold",
        color="#1e3a5f",
        ha="left",
        va="top",
        zorder=10,
    )
    ax.text(
        x + 0.21,
        y - 0.008,
        title,
        fontsize=9.3,
        fontweight="bold",
        color="#1e3a5f",
        ha="left",
        va="top",
        zorder=10,
    )
    if subtitle:
        ax.text(
            x + 0.21,
            y - 0.175,
            subtitle,
            fontsize=7.6,
            style="italic",
            color="#475569",
            ha="left",
            va="top",
            zorder=10,
        )


def _draw_toy_graph_card(
    ax,
    cx: float,
    cy: float,
    cw: float,
    ch: float,
    mode: str,
    title: str,
    subtitle: str,
    unit_label: str,
    unit_detail: str = "",
    use_sys_borders: bool = False,
):
    """Render one Panel C operator card on the exact same 12-node, 3-system toy graph."""
    NAVY = "#1e3a5f"
    BLUE = "#0072B2"
    BLUE_DARK = "#004c7a"
    VERM = "#d95f02"
    VERM_DARK = "#b45309"
    TEAL = "#0f766e"
    MUTED_EDGE = "#94a3b8"
    BG_EDGE = "#e2e8f0"

    # Card container
    ec = VERM if mode == "nbs" else (TEAL if use_sys_borders else "#cbd5e1")
    lw = 1.2 if mode == "nbs" else (0.95 if use_sys_borders else 0.85)
    _rbox(ax, cx, cy, cw, ch, fc="#ffffff", ec=ec, lw=lw, r=0.055, zorder=2)

    # Top title strip inside card
    ax.text(
        cx + 0.08,
        cy + ch - 0.052,
        title,
        fontsize=8.3,
        fontweight="bold",
        color=VERM_DARK if mode == "nbs" else NAVY,
        ha="left",
        va="top",
        zorder=5,
    )
    if subtitle:
        ax.text(
            cx + cw - 0.075,
            cy + ch - 0.068,
            subtitle,
            fontsize=7.25,
            color="#475569",
            ha="right",
            va="top",
            zorder=5,
        )

    # Footer strip: "Corrected p-value applies to: ..."
    foot_h = 0.30
    foot_fc = "#fff7ed" if mode == "nbs" else ("#f0fdfa" if use_sys_borders else "#f8fafc")
    _rbox(
        ax,
        cx + 0.032,
        cy + 0.030,
        cw - 0.064,
        foot_h,
        fc=foot_fc,
        ec="none",
        r=0.035,
        zorder=3,
    )
    ax.plot(
        [cx + 0.038, cx + cw - 0.038],
        [cy + 0.030 + foot_h, cy + 0.030 + foot_h],
        color="#e2e8f0",
        lw=0.6,
        zorder=4,
    )
    ax.text(
        cx + 0.08,
        cy + 0.030 + foot_h - 0.038,
        "Corrected p-value applies to:",
        fontsize=7.1,
        color="#64748b",
        ha="left",
        va="top",
        zorder=5,
    )
    unit_col = VERM_DARK if mode == "nbs" else (TEAL if use_sys_borders else BLUE_DARK)
    full_unit = unit_label if not unit_detail else f"{unit_label}  {unit_detail}"
    ax.text(
        cx + 0.08,
        cy + 0.055,
        full_unit,
        fontsize=7.75,
        fontweight="bold",
        color=unit_col,
        ha="left",
        va="bottom",
        zorder=5,
    )

    # Graph canvas inside card
    gx0 = cx + 0.065
    gy0 = cy + foot_h + 0.058
    gw = cw - 0.13
    gh = ch - foot_h - 0.285

    def pt(u_x: float, u_y: float) -> tuple[float, float]:
        return (gx0 + u_x * gw, gy0 + u_y * gh)

    # 3 functional-system hulls in normalized [0,1]x[0,1]
    # Top band of Sys 1 / Sys 2 reserved cleanly for system labels above nodes 0 and 5
    sys_boxes = [
        ("Sys 1", 0.01, 0.35, 0.31, 0.64, "#e0f2fe", (0.165, 0.935), "center"),
        ("Sys 2", 0.64, 0.35, 0.35, 0.64, "#dcfce7", (0.815, 0.935), "center"),
        ("Sys 3", 0.16, 0.02, 0.83, 0.24, "#f3e8ff", (0.195, 0.140), "left"),
    ]
    for s_name, sx, sy, sw, sh, s_fc, (lx, ly), lha in sys_boxes:
        bx, by = pt(sx, sy)
        _rbox(
            ax,
            bx,
            by,
            sw * gw,
            sh * gh,
            fc=s_fc,
            ec=TEAL if use_sys_borders else "#cbd5e1",
            lw=0.95 if use_sys_borders else 0.55,
            ls="-" if use_sys_borders else ":",
            r=0.04,
            alpha=0.70 if use_sys_borders else 0.42,
            zorder=3,
        )
        ax.text(
            *pt(lx, ly),
            s_name,
            fontsize=6.9,
            fontweight="bold" if use_sys_borders else "normal",
            color=TEAL if use_sys_borders else "#64748b",
            ha=lha,
            va="center",
            zorder=4,
        )

    # 12 identical node coordinates across all 6 cards
    norm_nodes = {
        # Sys 1 (5 nodes)
        0: (0.11, 0.83),
        1: (0.08, 0.68),
        2: (0.11, 0.53),
        3: (0.07, 0.38),
        4: (0.22, 0.38),
        # Sys 2 (4 nodes)
        5: (0.80, 0.83),
        6: (0.84, 0.68),
        7: (0.80, 0.53),
        8: (0.73, 0.38),
        # Sys 3 (3 nodes)
        9: (0.48, 0.13),
        10: (0.73, 0.13),
        11: (0.93, 0.13),
    }
    coords = {k: pt(*v) for k, v in norm_nodes.items()}

    # Edge groups (identical across all 6 cards)
    bg_edges = [(0, 1), (1, 2), (5, 6), (6, 7), (2, 4), (7, 8), (9, 10)]
    disconn_edges = [(0, 5), (1, 6), (2, 7)]  # 3 disconnected edges in block (Sys 1 - Sys 2)
    chain_edges = [(3, 4), (4, 9), (9, 8)]    # 3-edge connected chain across blocks
    lone_edge = (10, 11)                      # strong isolated edge (lone edge in Sys 3)

    # Background subthreshold edges (whisper-light context)
    for u, v in bg_edges:
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        ax.plot([x0, x1], [y0, y1], color=BG_EDGE, lw=0.65, zorder=4)

    # Special block-level shading for cNBS (before edges/nodes)
    if mode == "cnbs":
        bx, by = pt(0.03, 0.475)
        _rbox(
            ax,
            bx,
            by,
            0.935 * gw,
            0.415 * gh,
            fc="#0072B2",
            ec=BLUE_DARK,
            lw=1.1,
            ls="--",
            r=0.05,
            alpha=0.17,
            zorder=4.5,
        )
        # Auto-sized centered badge inside the shaded block (zero border touch)
        mx, my = pt(0.47, 0.68)
        ax.text(
            mx,
            my,
            r"Block (Sys 1–2): $p_{\mathrm{corr}}$",
            fontsize=7.0,
            fontweight="bold",
            color=BLUE_DARK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec=BLUE_DARK, lw=0.85),
            zorder=9,
        )

    # Special translucent vermilion halo around connected chain for NBS
    if mode == "nbs":
        chain_pts = np.array([coords[3], coords[4], coords[9], coords[8]])
        halo_poly = _polyline_halo_polygon(chain_pts, radius=0.068)
        ax.add_patch(
            Polygon(
                halo_poly,
                closed=True,
                fc="#fed7aa",
                ec=VERM,
                lw=0.95,
                ls="--",
                alpha=0.55,
                zorder=4.6,
            )
        )
        # Auto-sized component-level p-value badge centered in wide open V-pocket
        bx, by = pt(0.475, 0.405)
        ax.text(
            bx,
            by,
            r"Comp. 1: $p_{\mathrm{corr}}$",
            fontsize=6.95,
            fontweight="bold",
            color=VERM_DARK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.20", fc="#fff7ed", ec=VERM, lw=0.85),
            zorder=9,
        )

    # Draw the 7 suprathreshold edges according to operator mode
    highlighted_nodes = set()
    verm_nodes = set()

    def draw_edge(u: int, v: int, col: str, lw_e: float, ls_e: str = "-", alpha_e: float = 1.0, z: float = 5.5):
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        ax.plot([x0, x1], [y0, y1], color=col, lw=lw_e, ls=ls_e, alpha=alpha_e, solid_capstyle="round", zorder=z)

    if mode == "maxstat":
        for u, v in disconn_edges + chain_edges:
            draw_edge(u, v, MUTED_EDGE, 1.05, alpha_e=0.85)
        draw_edge(*lone_edge, BLUE_DARK, 2.75, z=6.5)
        highlighted_nodes.update(lone_edge)
        # Compact pill cleanly above lone edge, clear of node 8 and card right border
        lx, ly = pt(0.855, 0.285)
        ax.text(
            lx,
            ly,
            r"$p_{\mathrm{corr}}$ (peak)",
            fontsize=6.95,
            fontweight="bold",
            color=BLUE_DARK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="#ffffff", ec="none", alpha=0.90),
            zorder=9,
        )

    elif mode == "nbs":
        for u, v in disconn_edges:
            draw_edge(u, v, MUTED_EDGE, 1.05, alpha_e=0.85)
        draw_edge(*lone_edge, MUTED_EDGE, 1.25, alpha_e=0.85)
        for u, v in chain_edges:
            draw_edge(u, v, VERM, 2.65, z=6.5)
            verm_nodes.update((u, v))

    elif mode == "tfnbs":
        # Mild enhancement on disconnected edges, strong graded on chain, very strong on peak isolated edge
        for u, v in disconn_edges:
            draw_edge(u, v, "#7da7c7", 1.25, alpha_e=0.85, z=5.5)
        for u, v in chain_edges:
            draw_edge(u, v, BLUE, 2.3, z=6.3)
            highlighted_nodes.update((u, v))
        draw_edge(*lone_edge, BLUE_DARK, 2.85, z=6.6)
        highlighted_nodes.update(lone_edge)
        ax.text(
            *pt(0.475, 0.405),
            "graded support",
            fontsize=6.85,
            fontweight="bold",
            color=BLUE,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.11", fc="#ffffff", ec="none", alpha=0.90),
            zorder=9,
        )
        ax.text(
            *pt(0.84, 0.285),
            "peak",
            fontsize=6.9,
            fontweight="bold",
            color=BLUE_DARK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="#ffffff", ec="none", alpha=0.90),
            zorder=9,
        )

    elif mode == "cnbs":
        for u, v in disconn_edges:
            draw_edge(u, v, "#5b8db8", 1.15, alpha_e=0.75, z=5.5)
        for u, v in chain_edges:
            draw_edge(u, v, MUTED_EDGE, 0.95, alpha_e=0.75)
        draw_edge(*lone_edge, MUTED_EDGE, 1.1, alpha_e=0.75)

    elif mode == "ni_tfnbs":
        for u, v in chain_edges:
            draw_edge(u, v, MUTED_EDGE, 1.0, alpha_e=0.80)
        for u, v in disconn_edges:
            draw_edge(u, v, BLUE, 2.4, z=6.4)
            highlighted_nodes.update((u, v))
        draw_edge(*lone_edge, BLUE_DARK, 2.7, z=6.6)
        highlighted_nodes.update(lone_edge)
        ax.text(
            *pt(0.46, 0.68),
            "no shared nodes\nneeded",
            fontsize=6.85,
            fontweight="bold",
            color=BLUE_DARK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="#ffffff", ec=BLUE, lw=0.55, alpha=0.92),
            zorder=8.5,
        )
        ax.text(
            *pt(0.95, 0.296),
            "lone peak kept",
            fontsize=6.7,
            fontweight="bold",
            color=BLUE_DARK,
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.95),
            zorder=9,
        )

    elif mode == "fbc_tfnbs":
        for u, v in chain_edges:
            draw_edge(u, v, MUTED_EDGE, 0.95, alpha_e=0.70)
        for u, v in disconn_edges:
            draw_edge(u, v, BLUE_DARK, 2.5, z=6.5)
            highlighted_nodes.update((u, v))
        # Visibly suppress / gray out / cross out the lone edge in Sys 3
        draw_edge(*lone_edge, "#94a3b8", 1.25, ls_e="--", alpha_e=0.80, z=5.5)
        mx = 0.5 * (coords[10][0] + coords[11][0])
        my = 0.5 * (coords[10][1] + coords[11][1])
        d = 0.036
        ax.plot([mx - d, mx + d], [my - d, my + d], color="#b91c1c", lw=1.65, solid_capstyle="round", zorder=8)
        ax.plot([mx - d, mx + d], [my + d, my - d], color="#b91c1c", lw=1.65, solid_capstyle="round", zorder=8)
        ax.text(
            *pt(0.84, 0.285),
            "k = 1 < 3",
            fontsize=6.85,
            fontweight="bold",
            color="#b91c1c",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="#ffffff", ec="none", alpha=0.92),
            zorder=9,
        )
        ax.text(
            *pt(0.46, 0.68),
            "k = 3 ≥ 3",
            fontsize=7.1,
            fontweight="bold",
            color=BLUE_DARK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec=BLUE_DARK, lw=0.65, alpha=0.94),
            zorder=8.5,
        )

    # Draw the 12 circular nodes on top
    r_node = 0.032
    for idx, (nx, ny) in coords.items():
        if idx in verm_nodes:
            nfc, nec, nlw = "#fff7ed", VERM, 1.3
        elif idx in highlighted_nodes:
            nfc, nec, nlw = "#eff6ff", BLUE_DARK, 1.15
        else:
            nfc, nec, nlw = "#ffffff", "#64748b", 0.8
        ax.add_patch(Circle((nx, ny), r_node, fc=nfc, ec=nec, lw=nlw, zorder=7.5))


def _draw_panel_D_connectogram(ax, cx: float, cy: float, radius: float):
    """Draw schematic lobe-ordered connectogram tracking exact NBS Component 1 (#d95f02)."""
    from conninfpy.plot.connectograms import _LOBES

    VERM = "#d95f02"
    VERM_DARK = "#b45309"
    NAVY = "#1e3a5f"
    TEAL = "#0f766e"

    lobe_order = ["Frontal", "Insular", "Limbic", "Temporal", "Parietal", "Occipital", "Subcortical"]
    span_each = 156.0 / len(lobe_order)
    lobe_mid = {}

    r_out = radius
    w_ring = radius * 0.22
    r_in = r_out - w_ring

    for side, sign in (("R", -1.0), ("L", 1.0)):
        for idx, lobe in enumerate(lobe_order):
            code, col = _LOBES[lobe]
            t0 = 90.0 + sign * (5.0 + idx * span_each)
            t1 = 90.0 + sign * (5.0 + (idx + 1) * span_each - 2.2)
            a_lo, a_hi = min(t0, t1), max(t0, t1)
            ax.add_patch(
                Wedge(
                    (cx, cy),
                    r_out,
                    a_lo,
                    a_hi,
                    width=w_ring,
                    fc=col,
                    ec="#ffffff",
                    lw=0.85,
                    zorder=4,
                )
            )
            mid = 0.5 * (a_lo + a_hi)
            lobe_mid[(side, lobe)] = mid
            # Label key lobes right outside the ring (skip angles occupied by ROI badges only if needed)
            if lobe in ("Frontal", "Temporal", "Parietal", "Occipital", "Subcortical"):
                ang = np.deg2rad(mid)
                lx = cx + (r_out + 0.095) * np.cos(ang)
                ly = cy + (r_out + 0.095) * np.sin(ang)
                ax.text(lx, ly, code, fontsize=6.6, color="#475569", ha="center", va="center", zorder=6)

    # Bottom Cerebellum (CBM) sector (optional SUIT)
    _, cbm_col = _LOBES["Cerebellum"]
    ax.add_patch(
        Wedge(
            (cx, cy),
            r_out,
            -110.0,
            -70.0,
            width=w_ring,
            fc=cbm_col,
            ec="#ffffff",
            lw=0.9,
            zorder=4,
        )
    )
    ax.add_patch(
        Wedge(
            (cx, cy),
            r_out + 0.012,
            -110.0,
            -70.0,
            width=0.012,
            fc="none",
            ec=TEAL,
            lw=0.8,
            ls="--",
            zorder=5,
        )
    )
    ax.text(
        cx - 0.04,
        cy - r_out - 0.125,
        "CBM (SUIT)",
        fontsize=6.8,
        fontweight="bold",
        color=TEAL,
        ha="center",
        va="center",
        zorder=6,
    )

    # L / R hemisphere tags cleanly positioned in open upper-flank space (zero overlap with ROI badges)
    ax.text(cx - r_out - 0.14, cy + 0.31, "L", fontsize=8.8, fontweight="bold", color=NAVY, ha="center", va="center", zorder=7)
    ax.text(cx + r_out + 0.14, cy + 0.31, "R", fontsize=8.8, fontweight="bold", color=NAVY, ha="center", va="center", zorder=7)

    # Exact 4 nodes of NBS Component 1 (3-edge connected chain tracked from Panel C)
    # Routed cleanly through open gaps between lobe labels with zero text-line collisions
    comp_nodes = [
        ("L SFG", np.deg2rad(lobe_mid[("L", "Frontal")] + 1.0), (cx - r_out - 0.18, cy + r_out + 0.04), "right"),
        ("L IPL", np.deg2rad(lobe_mid[("L", "Parietal")] + 8.0), (cx - r_out - 0.25, cy - 0.29), "right"),
        ("R MFG", np.deg2rad(lobe_mid[("R", "Frontal")] - 1.0), (cx + r_out + 0.18, cy + r_out + 0.04), "left"),
        ("R Crus I", np.deg2rad(-76.0), (cx + r_out + 0.04, cy - r_out - 0.11), "left"),
    ]
    r_anchor = r_in - 0.022
    pts = [(cx + r_anchor * np.cos(a), cy + r_anchor * np.sin(a)) for _, a, _, _ in comp_nodes]

    # Subtle inactive ROI tick dots around inner rim for connectome texture
    for deg in np.linspace(100, 245, 11):
        a = np.deg2rad(deg)
        ax.add_patch(Circle((cx + r_anchor * np.cos(a), cy + r_anchor * np.sin(a)), 0.011, fc="#cbd5e1", ec="none", zorder=5))
    for deg in np.linspace(-65, 80, 11):
        a = np.deg2rad(deg)
        ax.add_patch(Circle((cx + r_anchor * np.cos(a), cy + r_anchor * np.sin(a)), 0.011, fc="#cbd5e1", ec="none", zorder=5))

    # Draw the 3 vermilion Bezier chords of NBS Component 1: L SFG — L IPL — R MFG — R Crus I
    for i in range(3):
        p0 = pts[i]
        p2 = pts[i + 1]
        ctrl = (cx + 0.12 * ((p0[0] + p2[0]) * 0.5 - cx), cy + 0.12 * ((p0[1] + p2[1]) * 0.5 - cy))
        path = MplPath([p0, ctrl, p2], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
        ax.add_patch(PathPatch(path, fc="none", ec="#fed7aa", lw=4.8, alpha=0.55, capstyle="round", zorder=5.5))
        ax.add_patch(PathPatch(path, fc="none", ec=VERM, lw=2.3, alpha=0.95, capstyle="round", zorder=6.5))

    # Draw the 4 component node markers and cleanly routed callout anatomical labels
    for (lbl, ang, (tx, ty), ha_l), (px, py) in zip(comp_nodes, pts):
        ax.add_patch(Circle((px, py), 0.034, fc="#fff7ed", ec=VERM, lw=1.35, zorder=8))
        # Leader line starts cleanly at outer rim of the node's lobe wedge
        rx = cx + (r_out + 0.015) * np.cos(ang)
        ry = cy + (r_out + 0.015) * np.sin(ang)
        ax.plot([rx, tx], [ry, ty], color=VERM, lw=0.8, zorder=7)
        ax.text(
            tx,
            ty,
            lbl,
            fontsize=7.3,
            fontweight="bold",
            color=VERM_DARK,
            ha=ha_l,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#fff7ed", ec=VERM, lw=0.65),
            zorder=9,
        )


def build_manuscript_figure():
    """Build 4-panel (A-D) Springer Neuroinformatics Figure 1 schematic (600 DPI)."""
    W, H = 7.60, 9.05
    fig = plt.figure(figsize=(W, H), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    NAVY = "#1e3a5f"
    SLATE = "#334155"
    MUTED = "#475569"
    TEAL = "#0f766e"
    VERM = "#d95f02"
    VERM_DARK = "#b45309"
    BLUE = "#0072B2"
    PANEL_FC = "#fbfcfe"
    PANEL_EC = "#cbd5e1"

    # =========================================================================
    # PANEL A — Connectivity inputs (top-left)
    # =========================================================================
    pa_x, pa_y, pa_w, pa_h = 0.08, 6.48, 3.60, 2.49
    _rbox(ax, pa_x, pa_y, pa_w, pa_h, fc=PANEL_FC, ec=PANEL_EC, lw=0.95, r=0.08, zorder=1)
    _draw_panel_header(ax, pa_x + 0.11, pa_y + pa_h - 0.075, "A", "Connectivity inputs")

    # Path 1: Preprocessed 4D fMRI -> ROI extraction -> Connectivity estimation
    b1_x, b1_y, b1_w, b1_h = pa_x + 0.10, pa_y + 1.80, 1.44, 0.39
    _rbox(ax, b1_x, b1_y, b1_w, b1_h, fc="#ffffff", ec="#94a3b8", lw=0.85, r=0.05, zorder=3)
    ax.text(b1_x + b1_w / 2, b1_y + b1_h - 0.05, "Preprocessed 4D fMRI", fontsize=7.6, fontweight="bold", color=NAVY, ha="center", va="top", zorder=4)
    ax.text(b1_x + b1_w / 2, b1_y + 0.055, "volumes (e.g., fMRIPrep)", fontsize=7.0, color=MUTED, ha="center", va="bottom", zorder=4)

    b1b_x, b1b_y, b1b_w, b1b_h = pa_x + 0.10, pa_y + 1.27, 1.44, 0.41
    _rbox(ax, b1b_x, b1b_y, b1b_w, b1b_h, fc="#f0f6fa", ec=BLUE, lw=0.8, r=0.05, zorder=3)
    ax.text(
        b1b_x + b1b_w / 2,
        b1b_y + b1b_h - 0.05,
        "ROI time-series\nextraction (Nilearn)",
        fontsize=7.35,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="top",
        linespacing=1.18,
        zorder=4,
    )
    _arr(ax, b1_x + b1_w / 2, b1_y, b1b_x + b1b_w / 2, b1b_y + b1b_h + 0.01, color=SLATE, lw=1.0, ms=8.5)

    # Path 2: Regional time series (CSV / NumPy) -> enters directly at Connectivity estimation
    b2_x, b2_y, b2_w, b2_h = pa_x + 1.62, pa_y + 1.48, 0.92, 0.71
    _rbox(ax, b2_x, b2_y, b2_w, b2_h, fc="#ffffff", ec="#94a3b8", lw=0.85, r=0.05, zorder=3)
    ax.text(b2_x + b2_w / 2, b2_y + b2_h - 0.10, "Regional\ntime series", fontsize=7.6, fontweight="bold", color=NAVY, ha="center", va="top", linespacing=1.20, zorder=4)
    ax.text(b2_x + b2_w / 2, b2_y + 0.09, "(CSV / NumPy)", fontsize=6.95, color=MUTED, ha="center", va="bottom", zorder=4)

    # Path 3: Precomputed matrices -> enters directly into connectivity stack
    b3_x, b3_y, b3_w, b3_h = pa_x + 2.62, pa_y + 1.48, 0.88, 0.71
    _rbox(ax, b3_x, b3_y, b3_w, b3_h, fc="#ffffff", ec="#94a3b8", lw=0.85, r=0.05, zorder=3)
    ax.text(b3_x + b3_w / 2, b3_y + b3_h - 0.10, "Precomputed\nmatrices", fontsize=7.6, fontweight="bold", color=NAVY, ha="center", va="top", linespacing=1.20, zorder=4)
    ax.text(b3_x + b3_w / 2, b3_y + 0.09, "direct input", fontsize=6.95, style="italic", color=MUTED, ha="center", va="bottom", zorder=4)

    # Connectivity estimation box (receiving Path 1 and Path 2)
    ce_x, ce_y, ce_w, ce_h = pa_x + 0.10, pa_y + 0.73, 2.44, 0.44
    _rbox(ax, ce_x, ce_y, ce_w, ce_h, fc="#f0f6fa", ec=BLUE, lw=0.9, r=0.05, zorder=3)
    ax.text(ce_x + 0.08, ce_y + ce_h - 0.048, "Connectivity estimation", fontsize=7.75, fontweight="bold", color=NAVY, ha="left", va="top", zorder=4)
    ax.text(
        ce_x + 0.08,
        ce_y + 0.048,
        "Pearson or Ledoit–Wolf partial corr.;\nfinite frames; Fisher r-to-z",
        fontsize=7.0,
        color=SLATE,
        ha="left",
        va="bottom",
        linespacing=1.18,
        zorder=4,
    )
    _arr(ax, b1b_x + b1b_w / 2, b1b_y, b1b_x + b1b_w / 2, ce_y + ce_h + 0.01, color=SLATE, lw=1.0, ms=8.5)
    _arr(ax, b2_x + b2_w / 2, b2_y, b2_x + b2_w / 2, ce_y + ce_h + 0.01, color=SLATE, lw=1.0, ms=8.5)

    # Connectivity stack (n x N x N)
    st_x, st_y, st_w, st_h = pa_x + 0.10, pa_y + 0.27, 3.40, 0.37
    _rbox(ax, st_x, st_y, st_w, st_h, fc="#eef4fb", ec=NAVY, lw=1.1, r=0.05, zorder=3)
    _draw_matrix_stack(ax, st_x + 0.24, st_y + st_h / 2, size=0.25)
    ax.text(
        st_x + 0.47,
        st_y + st_h - 0.045,
        "Connectivity stack  (n × N × N)",
        fontsize=7.9,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="top",
        zorder=5,
    )
    ax.text(
        st_x + 0.47,
        st_y + 0.048,
        "Symmetric, zero diag. · n participants, N ROIs",
        fontsize=7.05,
        color=SLATE,
        ha="left",
        va="bottom",
        zorder=5,
    )
    _arr(ax, ce_x + ce_w / 2, ce_y, ce_x + ce_w / 2, st_y + st_h + 0.01, color=NAVY, lw=1.05, ms=8.5)
    _arr(ax, b3_x + b3_w / 2, b3_y, b3_x + b3_w / 2, st_y + st_h + 0.01, color=NAVY, lw=1.05, ms=8.5)

    # Compact pill on stack: Optional motion QC & available-case missingness
    pill_x, pill_y, pill_w, pill_h = pa_x + 0.16, pa_y + 0.055, 3.28, 0.175
    _rbox(ax, pill_x, pill_y, pill_w, pill_h, fc="#f1f5f9", ec="#94a3b8", lw=0.75, ls="--", r=0.07, zorder=3)
    ax.text(
        pill_x + pill_w / 2,
        pill_y + pill_h / 2,
        "Optional motion QC & available-case missingness",
        fontsize=7.2,
        style="italic",
        color=SLATE,
        ha="center",
        va="center",
        zorder=4,
    )

    # =========================================================================
    # PANEL B — Study design & resampling (top-right)
    # =========================================================================
    pb_x, pb_y, pb_w, pb_h = 3.92, 6.48, 3.60, 2.49
    _rbox(ax, pb_x, pb_y, pb_w, pb_h, fc=PANEL_FC, ec=PANEL_EC, lw=0.95, r=0.08, zorder=1)
    _draw_panel_header(ax, pb_x + 0.11, pb_y + pb_h - 0.075, "B", "Study design & resampling")

    # Route 1: One-sample / paired / two-group (left)
    r1_x, r1_y, r1_w, r1_h = pb_x + 0.10, pb_y + 0.87, 1.46, 1.32
    _rbox(ax, r1_x, r1_y, r1_w, r1_h, fc="#ffffff", ec=BLUE, lw=0.9, r=0.055, zorder=3)
    ax.text(
        r1_x + 0.08,
        r1_y + r1_h - 0.075,
        "One-sample / paired /\ntwo-group",
        fontsize=7.75,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="top",
        linespacing=1.18,
        zorder=4,
    )
    ax.text(
        r1_x + 0.08,
        r1_y + r1_h - 0.45,
        "• Subject-wise sign flips\n  (paired / one-sample)\n\n• Label permutations\n  (exchangeable\n   two-group)",
        fontsize=7.1,
        color=SLATE,
        ha="left",
        va="top",
        linespacing=1.24,
        zorder=4,
    )

    # Route 2: Freedman-Lane GLM + adjacent Optional multi-site choices
    r2_x, r2_y, r2_w, r2_h = pb_x + 1.66, pb_y + 1.71, 1.84, 0.48
    _rbox(ax, r2_x, r2_y, r2_w, r2_h, fc="#ffffff", ec=TEAL, lw=0.95, r=0.055, zorder=3)
    ax.text(r2_x + 0.08, r2_y + r2_h - 0.06, "Freedman–Lane GLM", fontsize=7.85, fontweight="bold", color=NAVY, ha="left", va="top", zorder=4)
    ax.text(r2_x + 0.08, r2_y + 0.065, "Contrasts + nuisance covariates", fontsize=7.15, color=SLATE, ha="left", va="bottom", zorder=4)

    ms_x, ms_y, ms_w, ms_h = pb_x + 1.66, pb_y + 0.87, 1.84, 0.77
    _rbox(ax, ms_x, ms_y, ms_w, ms_h, fc="#f0fdfa", ec=TEAL, lw=0.85, ls="--", r=0.05, zorder=3)
    ax.text(ms_x + 0.08, ms_y + ms_h - 0.05, "Optional multi-site choices", fontsize=7.4, fontweight="bold", color=TEAL, ha="left", va="top", zorder=4)
    ms_opts = ["Site indicators", "ComBat (nuisance-only)", "Site-restricted permutations"]
    for idx, opt in enumerate(ms_opts):
        oy = ms_y + 0.45 - idx * 0.18
        _rbox(ax, ms_x + 0.08, oy - 0.032, ms_w - 0.16, 0.150, fc="#ffffff", ec="#99f6e4", lw=0.7, r=0.035, zorder=4)
        ax.text(ms_x + 0.14, oy + 0.043, f"• {opt}", fontsize=7.05, color=NAVY, ha="left", va="center", zorder=5)
    ax.plot([r2_x + r2_w / 2, r2_x + r2_w / 2], [ms_y + ms_h, r2_y], color=TEAL, lw=1.25, ls="-", zorder=4)

    # Shared convergence bar: Observed & resampled edge statistics
    sh_x, sh_y, sh_w, sh_h = pb_x + 0.10, pb_y + 0.30, 3.40, 0.40
    _rbox(ax, sh_x, sh_y, sh_w, sh_h, fc=NAVY, ec=NAVY, lw=1.0, r=0.055, zorder=3)
    ax.text(
        sh_x + sh_w / 2,
        sh_y + sh_h - 0.055,
        "Observed & resampled edge statistics",
        fontsize=8.05,
        fontweight="bold",
        color="#ffffff",
        ha="center",
        va="top",
        zorder=4,
    )
    ax.text(
        sh_x + sh_w / 2,
        sh_y + 0.05,
        "Fixed design — shared across permutation-based methods",
        fontsize=7.05,
        color="#dbeafe",
        ha="center",
        va="bottom",
        zorder=4,
    )
    _arr(ax, r1_x + r1_w / 2, r1_y, r1_x + r1_w / 2, sh_y + sh_h + 0.01, color=NAVY, lw=1.05, ms=8.5)
    _arr(ax, ms_x + ms_w / 2, ms_y, ms_x + ms_w / 2, sh_y + sh_h + 0.01, color=NAVY, lw=1.05, ms=8.5)

    # Subtle side note/tag at bottom of Panel B
    bn_x, bn_y, bn_w, bn_h = pb_x + 0.10, pb_y + 0.055, 3.40, 0.18
    _rbox(ax, bn_x, bn_y, bn_w, bn_h, fc="#f1f5f9", ec="#94a3b8", lw=0.7, ls=":", r=0.06, zorder=3)
    ax.text(
        bn_x + bn_w / 2,
        bn_y + bn_h / 2,
        "Parametric edge-wise baselines (Bonferroni / BH) bypass resampling",
        fontsize=7.0,
        style="italic",
        color=MUTED,
        ha="center",
        va="center",
        zorder=4,
    )

    # Inter-panel arrow A -> B
    _arr(ax, pa_x + pa_w + 0.015, pa_y + 1.25, pb_x - 0.015, pb_y + 1.25, color=NAVY, lw=1.55, ms=11.0, zorder=8)

    # =========================================================================
    # PANEL C — What receives a corrected p-value? (Full-width centerpiece)
    # =========================================================================
    pc_x, pc_y, pc_w, pc_h = 0.08, 2.38, 7.44, 3.88
    _rbox(ax, pc_x, pc_y, pc_w, pc_h, fc=PANEL_FC, ec=PANEL_EC, lw=0.95, r=0.08, zorder=1)
    _draw_panel_header(
        ax,
        pc_x + 0.11,
        pc_y + pc_h - 0.075,
        "C",
        "What receives a corrected p-value?",
        "Same 12-node schematic graph across all six ConnInfPy operators",
    )

    # Compact inline legend at top-right of Panel C
    leg_y = pc_y + pc_h - 0.17
    leg_x0 = pc_x + 3.92
    ax.plot([leg_x0, leg_x0 + 0.16], [leg_y, leg_y], color="#94a3b8", lw=1.2, zorder=5)
    ax.text(leg_x0 + 0.20, leg_y, "Suprathreshold", fontsize=7.1, color=MUTED, va="center", ha="left", zorder=5)
    ax.plot([leg_x0 + 1.18, leg_x0 + 1.34], [leg_y, leg_y], color="#004c7a", lw=2.4, zorder=5)
    ax.text(leg_x0 + 1.38, leg_y, "Scored unit", fontsize=7.1, color="#004c7a", fontweight="bold", va="center", ha="left", zorder=5)
    ax.plot([leg_x0 + 2.22, leg_x0 + 2.38], [leg_y, leg_y], color=VERM, lw=2.4, zorder=5)
    ax.text(leg_x0 + 2.42, leg_y, "NBS comp. (→ D)", fontsize=7.1, color=VERM_DARK, fontweight="bold", va="center", ha="left", zorder=5)

    # Row 1 subtle group header (generous vertical clearance below subtitle)
    ax.text(
        pc_x + 0.12,
        pc_y + pc_h - 0.49,
        "Topology-only operators (no functional-system labels used in inference)",
        fontsize=7.4,
        fontweight="bold",
        color="#475569",
        ha="left",
        va="center",
        zorder=5,
    )

    # 2 x 3 grid of operator cards
    card_w = 2.32
    card_h = 1.40
    gap_x = 0.12
    col_xs = [pc_x + 0.12 + k * (card_w + gap_x) for k in range(3)]
    row1_y = pc_y + 1.88
    row2_y = pc_y + 0.10

    _draw_toy_graph_card(
        ax, col_xs[0], row1_y, card_w, card_h,
        mode="maxstat",
        title="1. Edge-wise max-stat",
        subtitle="single peak",
        unit_label="Individual edge",
        use_sys_borders=False,
    )
    _draw_toy_graph_card(
        ax, col_xs[1], row1_y, card_w, card_h,
        mode="nbs",
        title="2. NBS",
        subtitle=r"threshold $\tau$",
        unit_label="Connected component",
        use_sys_borders=False,
    )
    _draw_toy_graph_card(
        ax, col_xs[2], row1_y, card_w, card_h,
        mode="tfnbs",
        title="3. TFNBS",
        subtitle=r"exact, $E, H$",
        unit_label="Enhanced edge score",
        use_sys_borders=False,
    )

    # Teal bracket / banner between Row 1 and Row 2 feeding ONLY cNBS, NI-TFNBS, FBC-TFNBS
    br_y = pc_y + 1.67
    ax.plot([col_xs[0] + card_w / 2, col_xs[2] + card_w / 2], [br_y, br_y], color=TEAL, lw=1.25, zorder=5)
    for cx_c in col_xs:
        _arr(ax, cx_c + card_w / 2, br_y, cx_c + card_w / 2, row2_y + card_h + 0.015, color=TEAL, lw=1.2, ms=9.0, zorder=6)
    lbl_w, lbl_h = 3.30, 0.215
    lbl_x = pc_x + pc_w / 2 - lbl_w / 2
    _rbox(ax, lbl_x, br_y - lbl_h / 2, lbl_w, lbl_h, fc="#f0fdfa", ec=TEAL, lw=1.05, r=0.08, zorder=7)
    ax.text(
        pc_x + pc_w / 2,
        br_y,
        "Predefined functional-system labels (Sys 1–3)",
        fontsize=7.65,
        fontweight="bold",
        color=TEAL,
        ha="center",
        va="center",
        zorder=8,
    )

    _draw_toy_graph_card(
        ax, col_xs[0], row2_y, card_w, card_h,
        mode="cnbs",
        title="4. cNBS",
        subtitle="block mean · Bonf./BH",
        unit_label="Predefined functional block",
        use_sys_borders=True,
    )
    _draw_toy_graph_card(
        ax, col_xs[1], row2_y, card_w, card_h,
        mode="ni_tfnbs",
        title="5. NI-TFNBS",
        subtitle=r"weight $k/\sqrt{M}$",
        unit_label=r"Enhanced edge ($k/\sqrt{M}$)",
        use_sys_borders=True,
    )
    _draw_toy_graph_card(
        ax, col_xs[2], row2_y, card_w, card_h,
        mode="fbc_tfnbs",
        title="6. FBC-TFNBS",
        subtitle=r"cluster $k \geq 3$",
        unit_label=r"Enhanced edge (cluster $k \geq 3$)",
        use_sys_borders=True,
    )

    # Inter-panel arrow B -> C (label placed cleanly to the LEFT of arrow so nothing overflows right margin!)
    arr_bc_x = pb_x + pb_w / 2
    _arr(ax, arr_bc_x, pb_y - 0.01, arr_bc_x, pc_y + pc_h + 0.01, color=NAVY, lw=1.55, ms=11.0, zorder=8)
    ax.text(
        arr_bc_x - 0.12,
        0.5 * (pb_y + pc_y + pc_h),
        "Shared edge statistics → operator scoring & calibration",
        fontsize=7.25,
        fontweight="bold",
        color=NAVY,
        ha="right",
        va="center",
        zorder=8,
    )

    # =========================================================================
    # PANEL D — Unit-preserving anatomical reporting (bottom panel)
    # =========================================================================
    pd_x, pd_y, pd_w, pd_h = 0.08, 0.08, 7.44, 2.08
    _rbox(ax, pd_x, pd_y, pd_w, pd_h, fc=PANEL_FC, ec=PANEL_EC, lw=0.95, r=0.08, zorder=1)
    _draw_panel_header(ax, pd_x + 0.11, pd_y + pd_h - 0.075, "D", "Unit-preserving anatomical reporting")

    # Left card: Brainnetome (BNA-246) + optional SUIT cerebellum (on-demand, descriptive only)
    at_x, at_y, at_w, at_h = pd_x + 0.12, pd_y + 0.22, 1.92, 1.44
    _rbox(ax, at_x, at_y, at_w, at_h, fc="#f0fdfa", ec=TEAL, lw=0.95, r=0.06, zorder=3)
    ax.text(
        at_x + 0.10,
        at_y + at_h - 0.10,
        "Post-inference atlas layer",
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
        ha="left",
        va="top",
        zorder=4,
    )
    ax.text(
        at_x + 0.10,
        at_y + at_h - 0.37,
        "• Brainnetome (BNA-246)\n• + optional SUIT\n   cerebellum",
        fontsize=7.35,
        color=NAVY,
        ha="left",
        va="top",
        linespacing=1.32,
        zorder=4,
    )
    _rbox(ax, at_x + 0.09, at_y + 0.12, at_w - 0.18, 0.38, fc="#ffffff", ec="#99f6e4", lw=0.8, r=0.045, zorder=4)
    ax.text(
        at_x + at_w / 2,
        at_y + 0.31,
        "On-demand · descriptive only\n(never enters statistical tests)",
        fontsize=7.0,
        style="italic",
        color=TEAL,
        ha="center",
        va="center",
        linespacing=1.22,
        zorder=5,
    )

    # Center: Lobe-ordered schematic connectogram tracking exact NBS Component 1 (#d95f02)
    cg_cx = pd_x + 3.44
    cg_cy = pd_y + 0.94
    cg_r = 0.54
    _draw_panel_D_connectogram(ax, cg_cx, cg_cy, cg_r)

    # Arrow from Atlas card into Connectogram (clean clearance from L IPL badge)
    _arr(ax, at_x + at_w + 0.02, pd_y + 0.94, cg_cx - cg_r - 0.50, pd_y + 0.94, color=TEAL, lw=1.25, ms=9.5, zorder=7)

    # Arrow from Connectogram to Component report card (clean clearance from R MFG/R Crus I)
    _arr(ax, cg_cx + cg_r + 0.48, pd_y + 0.94, pd_x + 4.74, pd_y + 0.94, color=VERM, lw=1.25, ms=9.5, zorder=7)

    # Right card: Unit-preserving report (p_corr shown ONCE beside component label!)
    rp_x, rp_y, rp_w, rp_h = pd_x + 4.78, pd_y + 0.16, 2.54, 1.62
    _rbox(ax, rp_x, rp_y, rp_w, rp_h, fc="#ffffff", ec=VERM, lw=1.05, r=0.06, zorder=3)
    _rbox(ax, rp_x, rp_y + 0.04, 0.065, rp_h - 0.08, fc=VERM, ec="none", r=0.02, zorder=4)

    ax.text(
        rp_x + 0.15,
        rp_y + rp_h - 0.12,
        "NBS Component 1",
        fontsize=8.35,
        fontweight="bold",
        color=VERM_DARK,
        ha="left",
        va="top",
        zorder=5,
    )
    _rbox(ax, rp_x + 1.44, rp_y + rp_h - 0.29, 1.01, 0.215, fc="#fff7ed", ec=VERM, lw=0.85, r=0.06, zorder=5)
    ax.text(
        rp_x + 1.945,
        rp_y + rp_h - 0.182,
        r"$p_{\mathrm{corr}} < \alpha$",
        fontsize=7.65,
        fontweight="bold",
        color=VERM_DARK,
        ha="center",
        va="center",
        zorder=6,
    )

    ax.text(
        rp_x + 0.15,
        rp_y + rp_h - 0.39,
        "3 connected edges (4 annotated ROIs):",
        fontsize=7.25,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="top",
        zorder=5,
    )
    ax.text(
        rp_x + 0.15,
        rp_y + rp_h - 0.59,
        "• L SFG (Frontal) — L IPL (Parietal)\n"
        "• L IPL (Parietal) — R MFG (Frontal)\n"
        "• R MFG (Frontal) — R Crus I (CBM)",
        fontsize=7.15,
        color=SLATE,
        ha="left",
        va="top",
        linespacing=1.34,
        zorder=5,
    )

    # Takeaway caption inside Panel D
    _rbox(ax, rp_x + 0.13, rp_y + 0.09, rp_w - 0.22, 0.40, fc="#f8fafc", ec="#cbd5e1", lw=0.75, r=0.045, zorder=4)
    ax.text(
        rp_x + 0.13 + (rp_w - 0.22) / 2,
        rp_y + 0.29,
        "Atlas annotation names connected regions\nwhile preserving the component-level p-value.",
        fontsize=7.1,
        style="italic",
        color=NAVY,
        ha="center",
        va="center",
        linespacing=1.22,
        zorder=5,
    )

    # Inter-panel arrow C -> D (tracking NBS Component 1 into Panel D!)
    arr_cd_x = cg_cx
    _arr(ax, arr_cd_x, pc_y - 0.01, arr_cd_x, pd_y + pd_h + 0.01, color=VERM, lw=1.6, ms=11.0, zorder=8)
    ax.text(
        arr_cd_x + 0.12,
        0.5 * (pc_y + pd_y + pd_h),
        "Tracked example: NBS Component 1 (same vermilion edges)",
        fontsize=7.3,
        fontweight="bold",
        color=VERM_DARK,
        ha="left",
        va="center",
        zorder=8,
    )

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--repo-only", action="store_true", help="Write only the repository PNG")
    outputs.add_argument("--detailed-output", type=Path, help="Render the detailed workflow to the given path")
    args = parser.parse_args()
    if args.detailed_output is not None:
        fig = build_detailed_figure()
        destinations = (args.detailed_output,)
    else:
        fig = build_manuscript_figure()
        destinations = (OUT_REPO,) if args.repo_only else (OUT_REPO, OUT_PAPER)
    for out in destinations:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300 if args.detailed_output else 600, bbox_inches="tight", facecolor="white")
        print(f"Wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
