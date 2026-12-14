"""Diagnostic plotting helpers for ConnInfPy results.

Per-panel helpers and a one-call publication figure:

- :func:`plot_block_mass` — Yeo-7 (or arbitrary partition) block-mass
  heatmap of significant edges.
- :func:`plot_p_map` — symmetric edge-level p-value heatmap with
  optional significant-edge highlight.
- :func:`plot_null_max_distribution` — max-stat null distribution
  histogram with optional GPD tail-fit overlay.
- :func:`plot_effect_matrix` — signed effect heatmap (RdBu_r, symmetric
  vmax) with significant edges outlined; optional network-block
  ordering when an :class:`AtlasInfo` is supplied.
- :func:`plot_network_summary` — P × P block heatmap of the signed
  proportion of significant edges per (network_i × network_j) cell;
  more robust than the edge-level map at high node counts.
- :func:`summary_figure` — publication-ready 2×2 layout combining the
  effect matrix, block summary, p-maps, and top-k edge table.
- :func:`plot_connectogram` — Brainnetome-style circular connectogram of
  the detected connections, aggregated to BNA subregions or gyri, with
  chords coloured by the endpoints' functional networks.
- :func:`plot_coupling_classes` — categorical heatmap of how coupling
  changes between two profiles (descriptive classes from
  :meth:`InferenceResult.coupling`), optionally marking BNA homotopy
  pairs and overlaying the edges of the result's detected units.

Each per-panel helper accepts an optional ``ax=`` argument (creating a
fresh figure if omitted) and returns the
:class:`matplotlib.axes.Axes` so the caller can compose multi-panel
figures. :func:`summary_figure` returns a :class:`matplotlib.figure.Figure`.

Importing ``conninfpy.plot`` requires :mod:`matplotlib`. The plotting
helpers are intentionally not imported at the top level of
:mod:`conninfpy` — call ``import conninfpy.plot`` only if you need
them, so headless environments (CI, batch jobs) don't pull matplotlib.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from conninfpy.plot.connectograms import plot_connectogram
    from conninfpy.plot.coupling import plot_coupling_classes
    from conninfpy.plot.explorer import build_explorer_html, explorer_payload
    from conninfpy.plot.external import (
        format_mapping_preview,
        plot_external_connectogram,
        prepare_external_connectogram,
        preview_external_connectogram,
    )
    from conninfpy.plot.matrices import (
        plot_effect_matrix,
        plot_null_max_distribution,
        plot_p_map,
    )
    from conninfpy.plot.networks import (
        plot_block_mass,
        plot_connectome_graph,
        plot_network_summary,
    )
    from conninfpy.plot.summary import summary_figure

__all__ = [
    "plot_block_mass",
    "plot_p_map",
    "plot_null_max_distribution",
    "plot_effect_matrix",
    "plot_network_summary",
    "summary_figure",
    "plot_connectome_graph",
    "plot_connectogram",
    "plot_coupling_classes",
    "build_explorer_html",
    "explorer_payload",
    "prepare_external_connectogram",
    "plot_external_connectogram",
    "preview_external_connectogram",
    "format_mapping_preview",
]

_LAZY_SUBMODULES = frozenset({
    "connectograms",
    "coupling",
    "explorer",
    "external",
    "matrices",
    "networks",
    "summary",
})

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "plot_connectogram": ("conninfpy.plot.connectograms", "plot_connectogram"),
    "plot_coupling_classes": ("conninfpy.plot.coupling", "plot_coupling_classes"),
    "build_explorer_html": ("conninfpy.plot.explorer", "build_explorer_html"),
    "explorer_payload": ("conninfpy.plot.explorer", "explorer_payload"),
    "plot_effect_matrix": ("conninfpy.plot.matrices", "plot_effect_matrix"),
    "plot_null_max_distribution": ("conninfpy.plot.matrices", "plot_null_max_distribution"),
    "plot_p_map": ("conninfpy.plot.matrices", "plot_p_map"),
    "plot_block_mass": ("conninfpy.plot.networks", "plot_block_mass"),
    "plot_connectome_graph": ("conninfpy.plot.networks", "plot_connectome_graph"),
    "plot_network_summary": ("conninfpy.plot.networks", "plot_network_summary"),
    "summary_figure": ("conninfpy.plot.summary", "summary_figure"),
    "prepare_external_connectogram": ("conninfpy.plot.external", "prepare_external_connectogram"),
    "plot_external_connectogram": ("conninfpy.plot.external", "plot_external_connectogram"),
    "preview_external_connectogram": ("conninfpy.plot.external", "preview_external_connectogram"),
    "format_mapping_preview": ("conninfpy.plot.external", "format_mapping_preview"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"conninfpy.plot.{name}")
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
