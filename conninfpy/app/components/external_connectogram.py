"""Compatibility entry point: the Visualize workspace replaced this component.

Older callers imported ``render_external_connectogram``; it now renders the
redesigned workspace in :mod:`conninfpy.app.components.visualize_workspace`.
"""
from conninfpy.app.components.visualize_workspace import render_visualize_workspace


def render_external_connectogram(*, expanded: bool = False):
    """Render the Visualize workspace (``expanded`` is kept for old callers)."""
    render_visualize_workspace()
