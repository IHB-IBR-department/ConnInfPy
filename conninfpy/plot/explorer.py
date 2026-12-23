"""One interactive circular connectogram as a single offline HTML document.

The document has no external resources (no CDN, no fonts, no images, no remote
requests). Every string that originates in user files is embedded as JSON with
``<``, ``>``, ``&`` and the line separators escaped, and is inserted with
``textContent``; nothing is interpolated into HTML or JavaScript source.

The circle carries both hemispheres: the right hemisphere runs clockwise from
12 o'clock to 6 o'clock, the left hemisphere mirrors it. When the Brainnetome
hierarchy is available the full 246-parcel scaffold is drawn and parcels that
are not part of the input are shown as empty atlas sectors.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import pandas as pd

from conninfpy.plot.roi_labels import (
    compact_label as _compact_label,
    label_metadata,
    normalize_label_mode,
    unique_display_labels,
)

__all__ = ["explorer_payload", "build_explorer_html", "EXPLORER_VERSION"]

# Yeo-7 colours used by the Brainnetome connectograms, then a colour-blind-safe fallback cycle.
_NETWORK_COLORS = {
    "visual": "#781c6d",
    "somatomotor": "#27539a",
    "dorsal attention": "#d95f02",
    "ventral attention": "#e6ab02",
    "limbic": "#66a61e",
    "frontoparietal": "#1b9e77",
    "default": "#a6761d",
}
_FALLBACK_COLORS = (
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2",
    "#ff9da7", "#9c755f", "#edc948", "#bab0ac", "#1f77b4", "#2ca02c",
)
# Lobe order around the circle (anatomical, as on the Brainnetome atlas plate).
_LOBE_ORDER = (
    "Frontal", "Insular", "Limbic", "Temporal", "Parietal", "Occipital", "Subcortical",
    "Cerebellum",
)


def _text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _first(record: dict[str, Any], *columns: str) -> str:
    for column in columns:
        if column in record:
            value = _text(record[column])
            if value:
                return value
    return ""


def _color_for(key: str, index: int) -> str:
    low = key.lower()
    for name, color in _NETWORK_COLORS.items():
        if name in low:
            return color
    return _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]


def _atlas_name(data: Any) -> str:
    from conninfpy.plot.external import has_cerebellum

    return "Brainnetome 246 + SUIT cerebellum" if has_cerebellum(data) else "Brainnetome 246"


def _figure_title(data: Any) -> str:
    """Short plain title: where the regions come from and what the lines mean."""
    kind = "Binary connections" if data.matrix_type == "adjacency" else f"p < {data.alpha:g}"
    if data.mode == "native":
        return f"Brainnetome 246 · {kind}"
    if data.mode == "projection":
        return f"{_atlas_name(data)} (projected) · {kind}"
    return f"Original regions · {kind}"


def _figure_subtitle(data: Any) -> str:
    """Quiet inference metadata, never a headline."""
    if data.matrix_type == "adjacency":
        return f"Presence only · inference unit: {data.inference_unit} · correction: {data.correction}"
    return (
        f"{data.p_type} p-values · inference unit: {data.inference_unit} · correction: {data.correction}"
    )


def _mode_note(data: Any) -> str:
    if data.mode == "native":
        return "Native Brainnetome 246 regions: exact atlas IDs, no spatial projection."
    if data.mode == "projection":
        return (
            f"Projected onto {_atlas_name(data)} (approximate): the dominant region is shown per input region; "
            "several input regions can share one atlas region and keep their own identity."
        )
    return "Original regions: no Brainnetome mapping is applied."


def _atlas_table(data: Any) -> pd.DataFrame | None:
    """Brainnetome hierarchy table (roi_id index) when the metadata permits a scaffold."""
    regions = getattr(data, "regions", None)
    if not isinstance(regions, pd.DataFrame):
        return None
    if not {"name", "hemisphere", "lobe", "gyrus"}.issubset(regions.columns):
        return None
    if len(regions) < 2:
        return None
    return regions


def _short_label(label: str, hemi: str) -> str:
    """Compact Brainnetome circle label without numeric ID prefix or trailing _L/_R."""
    text = str(label).strip()
    if ": " in text:
        head, rest = text.split(": ", 1)
        if head.strip().isdigit():
            text = rest.strip()
    if hemi in ("L", "R") and text.endswith("_" + hemi):
        return text[:-2]
    if text.endswith(("_L", "_R")):
        return text[:-2]
    return text


def _lobe_rank(lobe: str, seen: dict[str, int]) -> int:
    if lobe in _LOBE_ORDER:
        return _LOBE_ORDER.index(lobe)
    if lobe not in seen:
        seen[lobe] = len(seen)
    return len(_LOBE_ORDER) + seen[lobe]


def _circle_parcels(
    nodes: list[dict[str, Any]], *, mode: str, atlas: pd.DataFrame | None, label_mode: str = "compact"
) -> list[dict[str, Any]]:
    """Sectors of the circle in drawing order (right side, midline block, left side).

    A sector is either an input node (``kind='node'``) or an atlas parcel that
    is not part of the input (``kind='atlas'``). When several input regions map
    to one atlas parcel, the parcel's angular share is split between them.
    """
    parcels: list[dict[str, Any]] = []
    if atlas is not None and mode in ("native", "projection"):
        index_of = {int(key): position for position, key in enumerate(atlas.index)}
        by_atlas: dict[int, list[int]] = {}
        loose: list[int] = []
        for position, node in enumerate(nodes):
            raw = _text(node.get("bna"))
            try:
                key = int(float(raw)) if raw else -1
            except (TypeError, ValueError):
                key = -1
            if key in index_of:
                by_atlas.setdefault(key, []).append(position)
            else:
                loose.append(position)
        seen_lobes: dict[str, int] = {}
        rows: list[dict[str, Any]] = [
            {
                "roi_id": int(key),
                "name": _text(atlas.at[key, "name"]),
                "hemi": _text(atlas.at[key, "hemisphere"]).upper(),
                "lobe": _text(atlas.at[key, "lobe"]),
                "gyrus": _text(atlas.at[key, "gyrus"]),
                "gyrus_name": _text(atlas.at[key, "gyrus_name"]) if "gyrus_name" in atlas.columns else "",
                "net": _text(atlas.at[key, "yeo7"]) if "yeo7" in atlas.columns else "",
            }
            for key in atlas.index
        ]
        for side in ("R", "M", "L"):  # M: midline regions (cerebellar vermis)
            side_rows = [row for row in rows if row["hemi"] == side]
            side_rows.sort(key=lambda row: (_lobe_rank(row["lobe"], seen_lobes), row["roi_id"]))
            for row in side_rows:
                attached = by_atlas.get(row["roi_id"], [])
                if not attached:
                    compact = _short_label(row["name"], side)
                    variants = {
                        "compact": compact, "original": row["name"],
                        "roi_id": str(row["roi_id"]), "none": "",
                    }
                    parcels.append(
                        {
                            "kind": "atlas", "node": None, "side": side, "w": 1.0,
                            "id": str(row["roi_id"]), "label": variants.get(label_mode, compact),
                            "labels": variants, "original": row["name"], "schaefer": False,
                            "full": row["name"], "hemi": side, "lobe": row["lobe"],
                            "gyrus": row["gyrus"], "gyrus_name": row["gyrus_name"],
                            "net": row["net"], "state": "atlas", "color": "",
                        }
                    )
                    continue
                for position in attached:
                    node = nodes[position]
                    parcels.append(
                        {
                            "kind": "node", "node": position, "side": side, "w": 1.0 / len(attached),
                            "id": node["id"], "label": node["label"], "labels": node["labels"],
                            "original": node["original"], "schaefer": node.get("schaefer", False),
                            "full": node["full"],
                            "hemi": side, "lobe": row["lobe"], "gyrus": row["gyrus"],
                            "gyrus_name": row["gyrus_name"], "net": node["net"] or row["net"],
                            "region": node.get("region", ""), "subregion": node.get("subregion", ""),
                            "parcel": node.get("parcel", ""),
                            "state": node["state"], "color": node["color"],
                        }
                    )
        for position in loose:
            node = nodes[position]
            parcels.append(
                {
                    "kind": "node", "node": position, "side": "M", "w": 1.0,
                    "id": node["id"], "label": node["label"], "labels": node["labels"],
                    "original": node["original"], "schaefer": node.get("schaefer", False),
                    "full": node["full"], "hemi": node["hemi"],
                    "lobe": node["lobe"], "gyrus": node["gyrus"], "gyrus_name": node["gyrus_name"],
                    "net": node["net"], "region": node.get("region", ""),
                    "subregion": node.get("subregion", ""), "parcel": node.get("parcel", ""),
                    "state": node["state"], "color": node["color"],
                }
            )
        return parcels

    hemis = [node["hemi"] for node in nodes]
    if nodes and all(hemi in ("L", "R") for hemi in hemis):
        sides = {"L": [i for i, h in enumerate(hemis) if h == "L"],
                 "R": [i for i, h in enumerate(hemis) if h == "R"],
                 "M": []}
    else:
        half = (len(nodes) + 1) // 2
        sides = {"L": list(range(half)), "R": list(range(half, len(nodes))), "M": []}
    for side in ("R", "M", "L"):
        for position in sides[side]:
            node = nodes[position]
            parcels.append(
                {
                    "kind": "node", "node": position, "side": side, "w": 1.0,
                    "id": node["id"], "label": node["label"], "labels": node["labels"],
                    "original": node["original"], "schaefer": node.get("schaefer", False),
                    "full": node["full"],
                    "hemi": node["hemi"], "lobe": node["lobe"], "gyrus": node["gyrus"],
                    "gyrus_name": node["gyrus_name"], "net": node["net"],
                    "region": node.get("region", ""), "subregion": node.get("subregion", ""),
                    "parcel": node.get("parcel", ""),
                    "state": node["state"], "color": node["color"],
                }
            )
    return parcels


def explorer_payload(
    data: Any, *, label_size: float = 11.0, label_mode: str = "compact"
) -> dict[str, Any]:
    """JSON-ready nodes, sectors, edges and notes for the circular connectogram.

    ``nodes`` keeps the matrix order (index 1..n, isolates included, colliding
    projections kept apart); ``parcels`` is the drawing order of the circle.
    """
    from conninfpy.plot.external import has_cerebellum, preview_external_connectogram

    label_mode_name = normalize_label_mode(label_mode)
    degree: dict[str, int] = {str(rid): 0 for rid in data.nodes["id"]}
    for row in data.edges.itertuples(index=False):
        degree[str(row.roi_i)] = degree.get(str(row.roi_i), 0) + 1
        degree[str(row.roi_j)] = degree.get(str(row.roi_j), 0) + 1

    records = data.nodes.to_dict("records")
    color_index: dict[str, int] = {}
    nodes: list[dict[str, Any]] = []
    compact_bases: list[str] = []
    schaefer_flags: list[bool] = []
    for k, record in enumerate(records):
        rid = _text(record.get("id"))
        raw_label = _text(record.get("label")) or rid
        full = _first(record, "bna_name") or raw_label
        hemisphere = _first(record, "bna_hemisphere", "hemisphere").upper()
        lobe = _first(record, "bna_lobe", "group", "lobe")
        gyrus = _first(record, "bna_gyrus", "gyrus")
        network = _first(record, "bna_yeo7", "network")
        projection = _first(record, "projection_label")
        meta = label_metadata(
            raw_label,
            roi_id=rid,
            hemisphere=hemisphere,
            network=network,
            region=_first(record, "region"),
            subregion=_first(record, "subregion"),
            parcel=_first(record, "parcel"),
        )
        hemisphere = meta["hemisphere"] or hemisphere
        network = meta["network"] or network
        if meta["schaefer"]:
            compact_base = _compact_label(raw_label)
        elif data.mode == "native":
            compact_base = _short_label(raw_label, hemisphere)
        else:
            compact_base = raw_label
        compact_bases.append(compact_base)
        schaefer_flags.append(bool(meta["schaefer"]))
        coverage = record.get("coverage")
        tip_parts = [f"{rid} · {raw_label}"]
        if full and full != raw_label:
            tip_parts.append(full)
        for extra in (hemisphere, lobe, gyrus, network):
            if extra:
                tip_parts.append(extra)
        if meta["region"] and meta["region"] != network:
            tip_parts.append(meta["region"])
        if projection:
            tip_parts.append(projection)
        if coverage is not None and _text(coverage):
            try:
                tip_parts.append(f"coverage {float(coverage):.0%}")
            except (TypeError, ValueError):
                pass
        if _text(record.get("ambiguous")).lower() in ("true", "1", "yes"):
            tip_parts.append("ambiguous / not at subregion level")
        tip_parts.append(f"{degree.get(rid, 0)} connection(s)")
        color_key = network or lobe
        if color_key not in color_index:
            color_index[color_key] = len(color_index)
        nodes.append(
            {
                "index": k + 1,
                "id": rid,
                "bna": _first(record, "bna_id"),
                "label": compact_base,
                "full": full,
                "original": raw_label,
                "schaefer": bool(meta["schaefer"]),
                "stem": meta.get("stem", ""),
                "hemi": hemisphere if hemisphere in ("L", "R", "M") else "",
                "lobe": lobe,
                "gyrus": gyrus,
                "gyrus_name": "",
                "net": network,
                "region": meta["region"],
                "subregion": meta["subregion"],
                "parcel": meta["parcel"],
                "proj": projection,
                "degree": int(degree.get(rid, 0)),
                "state": "isolate" if degree.get(rid, 0) == 0 else "connected",
                "color": _color_for(color_key, color_index[color_key]),
                "tip": " · ".join(tip_parts),
            }
        )

    compacts = unique_display_labels(
        compact_bases, ids=[node["id"] for node in nodes], eligible=schaefer_flags
    )
    for node, compact in zip(nodes, compacts, strict=True):
        variants = {
            "compact": compact,
            "original": node["original"],
            "roi_id": node["id"],
            "none": "",
        }
        node["labels"] = variants
        node["label"] = variants[label_mode_name]
        node["collision"] = " (" in compact

    index_of = {node["id"]: k for k, node in enumerate(nodes)}
    edges: list[list[Any]] = []
    columns = data.edges.columns
    value_column = "p" if "p" in columns else ("adjacency" if "adjacency" in columns else None)
    for row in data.edges.itertuples(index=False):
        a = index_of.get(str(row.roi_i))
        b = index_of.get(str(row.roi_j))
        if a is None or b is None:
            continue
        value = getattr(row, value_column) if value_column else None
        edges.append([a, b, float(value) if value is not None and pd.notna(value) else None])

    atlas = _atlas_table(data)
    parcels = _circle_parcels(
        nodes, mode=data.mode, atlas=atlas, label_mode=label_mode_name
    )

    _table, summary = preview_external_connectogram(data)
    notes = [
        f"{summary['n_edges']} selected pair(s) among {summary['n_rois']} region(s); "
        f"{summary['n_isolates']} region(s) have no selected pair.",
        _mode_note(data),
    ]
    if atlas is not None and data.mode in ("native", "projection"):
        drawn = sum(1 for parcel in parcels if parcel["kind"] == "atlas")
        parcel_name = "Brainnetome and SUIT" if has_cerebellum(data) else "Brainnetome"
        notes.append(
            f"All {len(atlas)} {parcel_name} parcels are drawn; {drawn} of them are not part of the input "
            "and are shown as empty atlas sectors."
        )
    if data.mode == "projection":
        placed = int(data.nodes["bna_id"].notna().sum()) if "bna_id" in data.nodes else 0
        note = f"{placed} of {len(data.nodes)} regions placed in {_atlas_name(data)}"
        if "coverage" in data.nodes:
            note += f"; mean labelled coverage {float(data.nodes['coverage'].astype(float).mean()):.0%}"
        if "ambiguous" in data.nodes:
            note += f"; {int(data.nodes['ambiguous'].sum())} ambiguous or unassigned"
        notes.append(note + ".")
    notes.append("Lines are input pairs; no aggregation and no new statistical test.")
    provenance = data.provenance or {}
    for key in ("source", "contrast", "method", "tail", "alpha", "correction", "inference_unit", "note"):
        value = provenance.get(key)
        if value not in (None, ""):
            notes.append(f"{key.replace('_', ' ').capitalize()}: {value}")

    return {
        "title": _figure_title(data),
        "subtitle": _figure_subtitle(data),
        "hint": "Hover a sector or a label to highlight a region and its pairs; click to pin it.",
        "notes": notes,
        "value_kind": "p" if value_column == "p" else "adjacency",
        "label_size": float(label_size),
        "label_mode": label_mode_name,
        "scaffold": bool(atlas is not None and data.mode in ("native", "projection")),
        "nodes": nodes,
        "parcels": parcels,
        "edges": edges,
    }


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Connectogram</title>
<style>
/* the default palette is light: a white page for screen, embedding and print */
:root {
  color-scheme: light;
  --bg: #ffffff; --ink: #10161b; --muted: #48545d; --info: #7a2e0a;
  --ctl-bg: #ffffff; --ctl-border: #9aa5ad; --ctl-hover: #eef2f5;
  --sec-stroke: #ffffff; --iso-stroke: #10161b;
  --atlas-fill: #e9edf0; --atlas-stroke: #b9c2c9; --atlas-ink: #5b6770;
  --sel-stroke: #10161b; --adj-stroke: #c2410c; --focus-stroke: #1f6fa8;
  --edge: #1f6fa8; --edge-op: .55; --edge-dim: .08; --edge-off: .06;
  --hit: #c2410c; --hit-op: .95;
  --gyrus-ink: #2b363e; --lobe-ink: #10161b;
}
body.dark {
  color-scheme: dark;
  --bg: #3b3f44; --ink: #f2f5f7; --muted: #c3ccd3; --info: #ffe7a8;
  --ctl-bg: #2c3035; --ctl-border: #6b7278; --ctl-hover: #444a51;
  --sec-stroke: #26292d; --iso-stroke: #f2f5f7;
  --atlas-fill: #4b5158; --atlas-stroke: #6b7278; --atlas-ink: #96a0a8;
  --sel-stroke: #ffffff; --adj-stroke: #ffd166; --focus-stroke: #7fd3ff;
  --edge: #5ab8ea; --edge-op: .5; --edge-dim: .06; --edge-off: .05;
  --hit: #ffd166; --hit-op: .95;
  --gyrus-ink: #dfe6ea; --lobe-ink: #ffffff;
}
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); }
body { font: 15px/1.35 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
#app { max-width: 1900px; margin: 0 auto; padding: 8px 12px 14px; box-sizing: border-box; }
#hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
#fs-collapse[hidden], #fs-mini[hidden] { display: none; }
#fs-collapse { font: inherit; font-size: .8rem; padding: 2px 8px; border: 1px solid var(--ctl-border); border-radius: 6px; background: var(--ctl-bg); color: var(--ink); cursor: pointer; flex-shrink: 0; }
#fs-collapse:hover { background: var(--ctl-hover); }
#fs-mini {
  position: fixed; top: 10px; left: 10px; z-index: 12;
  display: flex; flex-wrap: wrap; align-items: center; gap: 5px; max-width: 270px;
  padding: 6px 8px; border-radius: 8px; border: 1px solid var(--ctl-border);
  background: var(--bg); box-shadow: 0 2px 10px rgba(15, 23, 42, .12);
}
#fs-mini button { font: inherit; font-size: .8rem; padding: 2px 7px; border: 1px solid var(--ctl-border); border-radius: 6px; background: var(--ctl-bg); color: var(--ink); cursor: pointer; }
#fs-mini button:hover { background: var(--ctl-hover); }
#fs-status { flex-basis: 100%; font-size: .78rem; color: var(--info); line-height: 1.3; overflow-wrap: anywhere; }
#app.fs { position: fixed; inset: 0; z-index: 9; max-width: none; width: 100vw; height: 100vh; margin: 0; padding: 8px 12px; overflow: auto; background: var(--bg); box-sizing: border-box; }
#app.fs.fs-land { display: grid; grid-template-columns: 272px minmax(0, 1fr); grid-template-rows: minmax(0, 1fr) auto; column-gap: 14px; row-gap: 6px; overflow: hidden; }
#app.fs.fs-land #chrome-top { grid-column: 1; grid-row: 1; overflow-y: auto; padding-right: 8px; border-right: 1px solid var(--atlas-stroke); min-height: 0; }
#app.fs.fs-land #about { grid-column: 1; grid-row: 2; margin-top: 0; padding-right: 8px; border-right: 1px solid var(--atlas-stroke); max-height: 28vh; overflow-y: auto; }
#app.fs.fs-land #stage { grid-column: 2; grid-row: 1 / 3; display: flex; align-items: center; justify-content: center; min-width: 0; min-height: 0; height: 100%; }
#app.fs.fs-land #controls { gap: 5px 6px; }
#app.fs.fs-land #controls input[type=search] { min-width: 0; width: 132px; }
#app.fs.fs-land #info { font-size: .82rem; padding: 6px 8px; margin: 6px 0; border-radius: 6px; border: 1px solid var(--atlas-stroke); background: var(--ctl-bg); min-height: 2.6em; }
#app.fs.fs-land.fs-collapsed { grid-template-columns: minmax(0, 1fr); }
#app.fs.fs-land.fs-collapsed #chrome-top, #app.fs.fs-land.fs-collapsed #about { display: none; }
#app.fs.fs-land.fs-collapsed #stage { grid-column: 1; grid-row: 1 / 3; }
h1 { font-size: 1.05rem; margin: 0; }
#subtitle { color: var(--muted); font-size: .82rem; margin: 1px 0 6px; }
#controls { display: flex; flex-wrap: wrap; gap: 5px 10px; align-items: center; margin-bottom: 6px; }
#controls label { display: inline-flex; align-items: center; gap: 4px; font-size: .84rem; }
#controls input[type=search] { min-width: 150px; }
#controls input, #controls select, #controls button { font: inherit; font-size: .84rem; padding: 3px 7px; border: 1px solid var(--ctl-border); border-radius: 6px; background: var(--ctl-bg); color: var(--ink); }
#controls button { cursor: pointer; }
#controls button:hover { background: var(--ctl-hover); }
#info { min-height: 1.35em; font-size: .9rem; color: var(--info); margin: 2px 0 4px; }
#legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: .78rem; color: var(--muted); margin: 0 0 4px; }
#legend span { display: inline-flex; align-items: center; gap: 5px; }
#legend i { display: inline-block; width: 14px; height: 10px; border-radius: 2px; border: 1px solid var(--atlas-stroke); box-sizing: border-box; }
/* the figure box is sized in script from the measured viewport and the real rendered chrome */
#figure { background: var(--bg); margin: 0 auto; max-width: 100%; }
#cog { display: block; width: 100%; height: auto; aspect-ratio: 1 / 1; touch-action: pan-y; }
#cog.zoomed { touch-action: none; cursor: grab; }
#cog.drag { cursor: grabbing; }
#cog .slot { cursor: pointer; }
#cog .slot:focus { outline: none; }
#cog .slot path.sec { stroke: var(--sec-stroke); stroke-width: .6; }
#cog .slot.atlas path.sec { fill: var(--atlas-fill); stroke: var(--atlas-stroke); }
#cog .slot.isolate path.sec { stroke: var(--iso-stroke); stroke-width: 1.3; stroke-dasharray: 3 2; }
#cog .slot text { fill: var(--ink); }
#cog .slot.atlas text { fill: var(--atlas-ink); }
#cog .slot.off { opacity: .13; }
#cog .slot.dim { opacity: .2; }
#cog .slot.sel path.sec { stroke: var(--sel-stroke); stroke-width: 2.2; }
#cog .slot.adj path.sec { stroke: var(--adj-stroke); stroke-width: 1.6; }
#cog .slot.sel text, #cog .slot.adj text { font-weight: 700; }
#cog .slot:focus-visible path.sec { stroke: var(--focus-stroke); stroke-width: 2.2; }
#cog .edge { fill: none; stroke: var(--edge); stroke-opacity: var(--edge-op); stroke-width: 1.1; pointer-events: none; }
#cog .edge.dim { stroke-opacity: var(--edge-dim); }
#cog .edge.hit { stroke: var(--hit); stroke-opacity: var(--hit-op); stroke-width: 1.9; }
#cog .edge.off { stroke-opacity: var(--edge-off); }
#cog .gyrus { fill: none; stroke-width: 6; }
#cog .glabel { fill: var(--gyrus-ink); paint-order: stroke; stroke: var(--bg); stroke-width: 3px; stroke-linejoin: round; }
/* a stem ties every chord end to the sector it belongs to, under the gyrus names */
#cog .stem { stroke: var(--edge); stroke-opacity: .38; stroke-width: 1; pointer-events: none; }
#cog .llabel { fill: var(--lobe-ink); font-weight: 700; }
#cog .zones { pointer-events: none; }
#cog .zarc { fill: none; stroke: var(--lobe-ink); stroke-opacity: .5; stroke-width: 1.15; stroke-linecap: round; stroke-linejoin: round; pointer-events: none; }
#cog .zstem { fill: var(--lobe-ink); font-weight: 700; paint-order: stroke; stroke: var(--bg); stroke-width: 2.4px; stroke-linejoin: round; }
#cog .znum { fill: var(--ink); font-weight: 700; paint-order: stroke; stroke: var(--bg); stroke-width: 2px; stroke-linejoin: round; }
/* group names are placed, staggered and shrunk so that none of them is ever hidden */
details#about { margin-top: 6px; font-size: .8rem; color: var(--muted); }
details#about ul { margin: 4px 0 0; padding-left: 18px; }
@media print {
  /* the page canvas follows color-scheme when background graphics are off: force the light one */
  :root, html { color-scheme: only light !important; background: #ffffff !important; }
  @page { margin: 10mm; background: #ffffff; }
  body, body.dark {
    color-scheme: light;
    --bg: #ffffff; --ink: #10161b; --muted: #48545d; --info: #7a2e0a;
    --sec-stroke: #ffffff; --iso-stroke: #10161b;
    --atlas-fill: #e9edf0; --atlas-stroke: #b9c2c9; --atlas-ink: #5b6770;
    --sel-stroke: #10161b; --adj-stroke: #c2410c; --focus-stroke: #1f6fa8;
    --edge: #1f6fa8; --edge-op: .55; --edge-dim: .08; --edge-off: .06;
    --hit: #c2410c; --hit-op: .95;
    --gyrus-ink: #2b363e; --lobe-ink: #10161b;
  }
  html, body { background: #ffffff !important; color: #10161b !important; }
  html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  #app, #app.fs, #app.fs.fs-land { position: static; display: block; max-width: none; width: auto; height: auto; padding: 0 !important; overflow: visible; background: #ffffff; }
  #chrome-top { display: block !important; border: 0 !important; padding: 0 !important; overflow: visible !important; }
  #controls, #info, #fs-mini, #fs-collapse, details#about { display: none !important; }
  #figure { break-inside: avoid; page-break-inside: avoid; background: #ffffff; width: auto !important; height: auto !important; max-width: 100% !important; }
  #cog { width: 100%; height: auto; max-height: 92vh; }
}
</style>
</head>
<body>
<div id="app">
<div id="chrome-top">
<div id="hdr"><h1 id="title"></h1><button type="button" id="fs-collapse" hidden>Hide controls</button></div>
<div id="subtitle"></div>
<div id="controls">
<label>Search <input type="search" id="q" placeholder="Name or ID" aria-label="Search regions" autocomplete="off"></label>
<label>Hemisphere <select id="f-hemi" autocomplete="off"></select></label>
<label>Lobe <select id="f-lobe" autocomplete="off"></select></label>
<label>Network <select id="f-net" autocomplete="off"></select></label>
<label>Labels <select id="label-mode" aria-label="Region label style" autocomplete="off"><option value="compact">Compact</option><option value="original">Original</option><option value="roi_id">ROI ID</option><option value="none">None</option></select></label>
<label>Theme <select id="theme" aria-label="Colour theme" autocomplete="off"><option value="light">Light</option><option value="dark">Dark</option></select></label>
<label>Label size <input type="range" id="size" min="9" max="20" step="1" autocomplete="off"></label>
<label><input type="checkbox" id="alllabels" autocomplete="off"> All labels</label>
<label><input type="checkbox" id="connected" autocomplete="off"> Connected only</label>
<button type="button" id="zin" aria-label="Zoom in">Zoom +</button>
<button type="button" id="zout" aria-label="Zoom out">Zoom &minus;</button>
<button type="button" id="zreset">Fit circle</button>
<button type="button" id="fs">Fullscreen</button>
<button type="button" id="reset">Clear</button>
</div>
<div id="info" role="status" aria-live="polite"></div>
<div id="legend"></div>
</div>
<div id="stage">
<div id="fs-mini" hidden>
<button type="button" id="fs-expand">Controls</button>
<button type="button" id="fs-zin" aria-label="Zoom in">Zoom +</button>
<button type="button" id="fs-zout" aria-label="Zoom out">Zoom &minus;</button>
<button type="button" id="fs-zreset">Fit circle</button>
<button type="button" id="fs-exit">Exit fullscreen</button>
<span id="fs-status"></span>
</div>
<div id="figure"><svg id="cog" role="group" aria-label="Circular connectogram"></svg></div>
</div>
<details id="about"><summary>About this figure</summary><ul id="notes"></ul></details>
</div>
<script type="application/json" id="viz-data">__DATA__</script>
<script>
(function () {
"use strict";
var D = JSON.parse(document.getElementById("viz-data").textContent);
var N = D.nodes, E = D.edges, P = D.parcels;
var $ = function (id) { return document.getElementById(id); };
function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== null && text !== undefined) e.textContent = text; return e; }
function sv(tag, attrs) { var e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (var k in attrs) e.setAttribute(k, attrs[k]); return e; }
function uniq(f) { var s = []; N.forEach(function (n) { var v = f(n); if (v && s.indexOf(v) < 0) s.push(v); }); return s.sort(); }
function fill(sel, values, allLabel) { sel.textContent = ""; var o = el("option", null, allLabel); o.value = ""; sel.appendChild(o); values.forEach(function (v) { var o = el("option", null, v); o.value = v; sel.appendChild(o); }); }

var def = { q: "", hemi: "", lobe: "", net: "", size: D.label_size, connected: false, all: false, labelMode: "compact" };
function normLabelMode(v) { var s = String(v || "compact").toLowerCase().replace(/-/g, "_").replace(/\\s+/g, "_"); return (s === "original" || s === "roi_id" || s === "none") ? s : "compact"; }
def.labelMode = normLabelMode(D.label_mode);
var st = { q: "", hemi: "", lobe: "", net: "", size: D.label_size, connected: false, all: false, sel: null, hov: null, labelMode: def.labelMode };
function labelFor(x) {
  if (!x) return "";
  if (x.labels && x.labels[st.labelMode] !== undefined) return x.labels[st.labelMode];
  if (st.labelMode === "none") return "";
  if (st.labelMode === "roi_id") return x.id !== undefined ? String(x.id) : "";
  if (st.labelMode === "original") return x.original !== undefined ? x.original : (x.full || x.label || "");
  return x.label || "";
}
function parcelLabel(p) { return labelFor(p && p.n ? p.n : p); }
var view = { x: 0, y: 0, w: 0 };
var W = 1200, CX = 600, CY = 600, R = {};
var isFs = false, fsCollapsed = false, frameOverlay = false, savedFrameStyle = null, savedParentOverflow = null, frameBackdrop = null, parentKeyHandler = null;
var MIN_SIDE = 320, FIT_GAP = 12, APP_PAD = 8, lastChrome = -1;

/* ---- measured fit: viewport minus the chrome that is really rendered ---- */
function rectOf(el) { try { return el && el.getBoundingClientRect ? el.getBoundingClientRect() : null; } catch (e) { return null; } }
function num(v) { return typeof v === "number" && isFinite(v) ? v : 0; }
function isFsActive() { return Boolean(isFs || frameOverlay || document.fullscreenElement); }
/* parent viewport when embedded, own viewport when standalone or fullscreen */
function viewportHeight() {
  if (isFsActive()) {
    return num(window.innerHeight) || num(document.documentElement.clientHeight);
  }
  var h = 0;
  try { if (window.top && window.top !== window) h = num(window.top.innerHeight); } catch (e) { h = 0; }
  if (!h) { try { if (window.parent && window.parent !== window) h = num(window.parent.innerHeight); } catch (e2) { h = 0; } }
  if (!h) h = num(window.innerHeight) || num(document.documentElement.clientHeight);
  return h;
}
function hostInset() {
  /* height of the host's own top bar that actually overlaps the frame at the top of the viewport */
  try {
    var pw = window.parent, pdoc = pw && pw !== window ? pw.document : null;
    if (!pdoc || !pdoc.querySelectorAll || !pw.getComputedStyle) return 0;
    var fe = window.frameElement, inset = 0;
    if (fe && fe.closest && fe.closest('[role="dialog"], [data-testid="stDialog"]')) return 0;
    var fr = rectOf(fe);
    var feTop = fr && typeof fr.top === "number" ? fr.top : 0;
    /* only real header landmarks are considered, never ordinary scrolled content */
    var list = pdoc.querySelectorAll('header, [data-testid="stHeader"], [role="banner"]');
    for (var i = 0; i < list.length; i++) {
      var e = list[i];
      if (fe && e.contains && e.contains(fe)) continue;  /* our own ancestors never cover us */
      var pos = "";
      try { pos = pw.getComputedStyle(e).position || ""; } catch (err) { pos = ""; }
      if (pos !== "fixed" && pos !== "sticky" && pos !== "absolute") continue;
      var r = e.getBoundingClientRect();
      if (!r || r.height <= 0 || r.width <= pw.innerWidth * 0.5) continue;
      if (r.top <= 1 && r.bottom > feTop + 1 && r.bottom < pw.innerHeight * 0.5) {
        inset = Math.max(inset, r.bottom - Math.max(0, feTop));
      }
    }
    return inset;
  } catch (e) { return 0; }
}
function canResizeFrame() {
  if (frameOverlay) return false;
  try { return Boolean(window.frameElement && window.frameElement.style); } catch (e) { return false; }
}
/* the host frame AND its wrapper container follow the content so nothing is clipped or overlapped */
function syncFrameHeight(px) {
  try {
    var fe = window.frameElement;
    if (!fe || !fe.style || frameOverlay) return;
    var want = Math.round(px) + "px";
    if (!fe.style.getPropertyValue || fe.style.getPropertyValue("height") !== want) {
      fe.style.setProperty("height", want, "important");
    }
    var pw = window.parent, pdoc = pw && pw.document;
    var wrap = fe.parentElement;
    for (var i = 0; i < 3 && wrap && pdoc && wrap !== pdoc.body; i++, wrap = wrap.parentElement) {
      var tid = wrap.getAttribute ? wrap.getAttribute("data-testid") : "";
      if (tid === "stVerticalBlock" || tid === "stMainBlockContainer" || tid === "stDialog") break;
      if (tid !== "stElementContainer" && tid !== "stIFrame") continue;
      if (wrap.children && wrap.children.length > 1) break;
      if (wrap.querySelectorAll && wrap.querySelectorAll("iframe").length > 1) break;
      wrap.style.setProperty("height", want, "important");
      wrap.style.setProperty("min-height", want, "important");
      if (tid === "stElementContainer") break;
    }
  } catch (e) {}
}
function outerHeight(el) {
  var r = rectOf(el);
  if (!r || typeof r.top !== "number" || r.height <= 0) return 0;
  var mt = 0, mb = 0;
  try {
    var cs = window.getComputedStyle ? window.getComputedStyle(el) : null;
    if (cs) { mt = num(parseFloat(cs.marginTop)); mb = num(parseFloat(cs.marginBottom)); }
  } catch (e) {}
  return num(r.height) + mt + mb;
}
/* real rendered chrome above and below the circle (wrapping included), never empty container slack */
function chromeHeight() {
  var app = $("app"), fig = $("figure");
  var ar = rectOf(app), fr = rectOf(fig);
  if (!ar || !fr) return -1;
  if (isFsActive() && app && app.classList && app.classList.contains("fs-land")) return 16;
  var padB = 0;
  try {
    var cs = window.getComputedStyle ? window.getComputedStyle(app) : null;
    if (cs) padB = num(parseFloat(cs.paddingBottom));
  } catch (e) { padB = 0; }
  return Math.max(0, num(fr.top) - num(ar.top)) + padB + outerHeight($("about"));
}
function fitFigure() {
  var app = $("app"), fig = $("figure"), stage = $("stage");
  var ar = rectOf(app), fr = rectOf(fig);
  if (!ar || !fr || !fig || !fig.style) return null;
  var activeFs = isFsActive();
  var vw = num(window.innerWidth) || num(document.documentElement.clientWidth);
  var vhOwn = num(window.innerHeight) || num(document.documentElement.clientHeight);
  var fsLand = Boolean(activeFs && vw >= 820 && vhOwn > 0 && vw >= vhOwn + 140);
  if (app.classList) {
    app.classList.toggle("fs-land", fsLand);
    app.classList.toggle("fs-collapsed", fsLand && fsCollapsed);
  }
  if ($("fs-collapse")) $("fs-collapse").hidden = !fsLand || fsCollapsed;
  if ($("fs-mini")) $("fs-mini").hidden = !(fsLand && fsCollapsed);

  /* keep the toolbar below a host top bar only when that bar actually covers the frame */
  var inset = activeFs ? 0 : hostInset();
  try { app.style.paddingTop = activeFs ? "" : ((APP_PAD + inset) + "px"); } catch (e) {}
  ar = rectOf(app); fr = rectOf(fig);
  var chrome = chromeHeight();
  if (chrome < 0) return null;
  var padH = 0, padV = 0;
  try {
    var cs = window.getComputedStyle ? window.getComputedStyle(app) : null;
    if (cs) {
      padH = num(parseFloat(cs.paddingLeft)) + num(parseFloat(cs.paddingRight));
      padV = num(parseFloat(cs.paddingTop)) + num(parseFloat(cs.paddingBottom));
    }
  } catch (e) { padH = 0; padV = 0; }
  var availW = num(app.clientWidth) || num(ar.width);
  availW = Math.max(0, availW - padH - 2 * FIT_GAP);
  var vh = viewportHeight();
  var side;
  if (fsLand) {
    var sr = rectOf(stage);
    var stageW = (sr && typeof sr.width === "number" && sr.width > 0) ? num(sr.width) - 8 : availW;
    var stageH = (vhOwn || vh) - padV - 4;
    side = Math.max(MIN_SIDE, Math.round(Math.min(stageW || MIN_SIDE, stageH || MIN_SIDE)));
    availW = stageW;
  } else {
    var bound = vh ? vh - chrome - FIT_GAP : 0;
    /* a frame we cannot resize stays the bound, so the circle is never cut off inside it */
    if (vhOwn && !canResizeFrame() && !activeFs) bound = Math.min(bound || vhOwn, vhOwn);
    side = Math.min(availW || MIN_SIDE, bound || availW || MIN_SIDE);
    side = Math.max(MIN_SIDE, Math.round(side));
  }
  fig.style.width = side + "px";
  fig.style.height = side + "px";
  if (!activeFs && canResizeFrame()) {
    var arAfter = rectOf(app);
    var needH = Math.max(chrome + side + FIT_GAP, arAfter && typeof arAfter.top === "number" ? Math.ceil(num(arAfter.height) + 4) : 0);
    syncFrameHeight(needH);
  }
  lastChrome = chrome;
  return { side: side, chrome: chrome, availW: availW, vh: vh, inset: inset, fsLand: fsLand, collapsed: fsCollapsed };
}
function scheduleRefit() {
  if (scheduleRefit.pending) return;
  scheduleRefit.pending = true;
  var run = function () {
    scheduleRefit.pending = false;
    try {
      var oldW = W;
      var prevRatio = (view.w > 0 && W > 0) ? W / view.w : 1;
      fitFigure();
      layout();
      if (W > 0) {
        if (oldW > 0 && Math.abs(view.w - oldW) < 1) {
          view = { x: 0, y: 0, w: W };
        } else if (prevRatio !== 1) {
          view.w = Math.max(zoomBounds.minW, Math.min(zoomBounds.maxW, W / prevRatio));
        }
        clampView(); applyView();
      }
      draw();
    } catch (e) {}
  };
  if (typeof setTimeout === "function") setTimeout(run, 0);
}

N.forEach(function (n, k) { n.k = k; n.adj = {}; });
E.forEach(function (e) { N[e[0]].adj[e[1]] = true; N[e[1]].adj[e[0]] = true; });
var nodeParcel = {};
P.forEach(function (p, k) { p.k = k; if (p.node !== null) { nodeParcel[p.node] = p; p.n = N[p.node]; } });

function searchHit(n) {
  if (!st.q) return true;
  var bits = [n.id, n.full, n.original, n.label, n.proj, n.lobe, n.gyrus, n.hemi, n.net, n.region, n.subregion, n.parcel];
  if (n.labels) bits.push(n.labels.compact, n.labels.original, n.labels.roi_id);
  return bits.filter(Boolean).join(" ").toLowerCase().indexOf(st.q.toLowerCase()) >= 0;
}
function match(n) {
  return filterMatch(n) && searchHit(n);
}
function filterMatch(n) {
  if (st.hemi && n.hemi !== st.hemi) return false;
  if (st.lobe && n.lobe !== st.lobe) return false;
  if (st.net && n.net !== st.net) return false;
  if (st.connected && n.degree === 0) return false;
  return true;
}

var svg = $("cog");
var sides = { R: [], M: [], L: [] };
P.forEach(function (p) { sides[p.side].push(p); });

function polar(r, th) { var a = th * Math.PI / 180; return [CX + r * Math.sin(a), CY - r * Math.cos(a)]; }
function wedge(r0, r1, t0, t1) {
  var p1 = polar(r1, t0), p2 = polar(r1, t1), p3 = polar(r0, t1), p4 = polar(r0, t0);
  var large = (t1 - t0) > 180 ? 1 : 0;
  return "M" + p1[0].toFixed(2) + " " + p1[1].toFixed(2) +
    " A" + r1 + " " + r1 + " 0 " + large + " 1 " + p2[0].toFixed(2) + " " + p2[1].toFixed(2) +
    " L" + p3[0].toFixed(2) + " " + p3[1].toFixed(2) +
    " A" + r0 + " " + r0 + " 0 " + large + " 0 " + p4[0].toFixed(2) + " " + p4[1].toFixed(2) + " Z";
}
function arc(r, t0, t1) {
  var p1 = polar(r, t0), p2 = polar(r, t1);
  var large = (t1 - t0) > 180 ? 1 : 0;
  return "M" + p1[0].toFixed(2) + " " + p1[1].toFixed(2) + " A" + r + " " + r + " 0 " + large + " 1 " + p2[0].toFixed(2) + " " + p2[1].toFixed(2);
}
/* radial text reads outward on the right half (sin >= 0) and is flipped on the left half */
function radialUpright(th) { return Math.sin(th * Math.PI / 180) >= 0; }
/* tangential text (lobe labels) keeps its baseline toward the centre on the upper half */
function tangentUpright(th) { return Math.cos(th * Math.PI / 180) >= 0; }

function ivClash(a0, a1, b0, b1) {
  if (!(a1 <= b0 || b1 <= a0)) return true;
  if (!(a1 + 360 <= b0 || b1 <= a0 + 360)) return true;
  if (!(a1 - 360 <= b0 || b1 <= a0 - 360)) return true;
  return false;
}
/* real geometry of a tangential name: its baseline segment, and the distance between two of them */
function ptSeg(p, a, b) {
  var dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy;
  var t = L ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}
function segDist(a1, a2, b1, b2) {
  function cross(o, p, q) { return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]); }
  var d1 = cross(b1, b2, a1), d2 = cross(b1, b2, a2), d3 = cross(a1, a2, b1), d4 = cross(a1, a2, b2);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return 0;
  return Math.min(ptSeg(a1, b1, b2), ptSeg(a2, b1, b2), ptSeg(b1, a1, a2), ptSeg(b2, a1, a2));
}
function lobeSeg(r, c, w) {
  var a = c * Math.PI / 180, cx = r * Math.sin(a), cy = -r * Math.cos(a), tx = Math.cos(a), ty = Math.sin(a);
  return [[cx - tx * w / 2, cy - ty * w / 2], [cx + tx * w / 2, cy + ty * w / 2]];
}

function layout() {
  fitFigure();
  var rect = svg.getBoundingClientRect();
  W = Math.max(640, Math.round(rect.width || 1200));
  CX = W / 2; CY = W / 2;
  var topGap = 1.2;
  var mSpan = sides.M.length ? Math.max(14, Math.min(48, sides.M.length * 5)) : 0;
  var sideSpan = (360 - 2 * topGap - mSpan) / 2;
  var spans = {
    R: [topGap, topGap + sideSpan],
    M: [topGap + sideSpan, topGap + sideSpan + mSpan],
    L: [360 - topGap - sideSpan, 360 - topGap]
  };

  /* 1. angular layout of the sectors: it does not depend on any radius */
  ["R", "M", "L"].forEach(function (side) {
    var list = sides[side], total = 0, acc = 0;
    list.forEach(function (p) { total += p.w; });
    var a0 = spans[side][0], a1 = spans[side][1];
    list.forEach(function (p) {
      var f0 = acc / total, f1 = (acc + p.w) / total; acc += p.w;
      if (side === "L") { p.t0 = a1 - f1 * (a1 - a0); p.t1 = a1 - f0 * (a1 - a0); }
      else { p.t0 = a0 + f0 * (a1 - a0); p.t1 = a0 + f1 * (a1 - a0); }
      p.tm = (p.t0 + p.t1) / 2;
      p.spanDeg = Math.abs(p.t1 - p.t0);
    });
  });

  function groupBlocks(list, keyOf) {
    var out = [], block = null;
    list.forEach(function (p) {
      var key = keyOf(p);
      if (!block || block.key !== key) { block = { key: key, lobe: p.lobe, gyrus: p.gyrus, list: [] }; out.push(block); }
      block.list.push(p);
    });
    out.forEach(function (b) {
      /* the left side is mirrored, so the block spans are taken from every parcel */
      var lo = Infinity, hi = -Infinity;
      b.list.forEach(function (p) { lo = Math.min(lo, p.t0, p.t1); hi = Math.max(hi, p.t0, p.t1); });
      b.t0 = lo; b.t1 = hi; b.tm = (b.t0 + b.t1) / 2;
      b.span = (b.t1 - b.t0) * Math.PI / 180;
    });
    return out;
  }
  var LOBE_SHORT = {
    "Frontal": "FRO", "Insular": "INS", "Limbic": "LIM",
    "Temporal": "TEM", "Parietal": "PAR", "Occipital": "OCC",
    "Subcortical": "SUB", "Cerebellum": "CBM"
  };
  var gyrusBlocks = [], lobeBlocks = [];
  ["R", "M", "L"].forEach(function (side) {
    groupBlocks(sides[side], function (p) { return (p.lobe || "") + "\u0000" + (p.gyrus || ""); }).forEach(function (b) {
      b.side = side; gyrusBlocks.push(b);
    });
    groupBlocks(sides[side], function (p) { return p.lobe || ""; }).forEach(function (b) {
      b.side = side;
      var lobeCode = D.scaffold ? (LOBE_SHORT[b.lobe] || b.lobe) : b.lobe;
      b.text = D.scaffold
        ? (lobeCode + (side === "L" || side === "R" ? "-" + side : ""))
        : (b.lobe + (side === "L" ? " \u00b7 L" : (side === "R" ? " \u00b7 R" : "")));
      b.title = b.lobe + (side === "L" ? " \u00b7 left hemisphere" : (side === "R" ? " \u00b7 right hemisphere" : ""));
      lobeBlocks.push(b);
    });
  });

  svg.textContent = "";
  svg.setAttribute("viewBox", "0 0 " + W + " " + W);
  var gEdges = sv("g", { "class": "edges" });
  var gRings = sv("g", { "class": "rings" });
  var gSlots = sv("g", { "class": "slots" });
  var gZones = sv("g", { "class": "zones" });
  svg.appendChild(gEdges); svg.appendChild(gRings); svg.appendChild(gSlots); svg.appendChild(gZones);
  /* one hidden text element measures real glyph widths; the estimate is the fallback */
  var probe = sv("text", { x: 0, y: 0, "font-size": 100, "text-anchor": "start", visibility: "hidden", "class": "measure" });
  svg.appendChild(probe);
  function measure(text, weight) {
    probe.textContent = text;
    probe.setAttribute("font-weight", weight ? String(weight) : "400");
    var w = 0;
    try { if (typeof probe.getComputedTextLength === "function") w = probe.getComputedTextLength(); } catch (e) { w = 0; }
    if (!(w > 0)) w = text.length * 100 * 0.58;
    return w / 100;  /* width per 1px of font size */
  }
  function fitSchaeferLabel(text, maxPx, fsSize) {
    /* shorten in the middle so hemisphere, parcel number and collision ID stay intact */
    if (!text || measure(text, 700) * fsSize <= maxPx) return text;
    var collision = "";
    var body = text;
    var ci = body.lastIndexOf(" (");
    if (ci > 0 && body.charAt(body.length - 1) === ")") {
      collision = body.slice(ci);
      body = body.slice(0, ci);
    }
    var pm = body.match(/_\\d+$/);
    var parcel = pm ? pm[0] : "";
    if (parcel) body = body.slice(0, body.length - parcel.length);
    var hm = body.match(/^(?:7Networks_)?(?:LH|RH|L|R)_/);
    var head = hm ? hm[0] : body.slice(0, 2);
    var middle = body.slice(head.length);
    var tail = parcel + collision;
    var minText = head + (middle ? "\u2026" : "") + tail;
    if (measure(minText, 700) * fsSize > maxPx) return minText;
    for (var keep = middle.length - 1; keep >= 1; keep--) {
      var left = Math.ceil(keep / 2);
      var right = keep - left;
      var leftPart = middle.slice(0, left);
      var rightPart = right > 0 ? middle.slice(middle.length - right) : "";
      var candidate = head + leftPart + "\u2026" + rightPart + tail;
      if (measure(candidate, 700) * fsSize <= maxPx) return candidate;
    }
    return minText;
  }

  /* 2. radii: sector ring, label band, then the outer lobe zone with its stagger tiers */
  var fsMin = D.scaffold ? Math.max(9, def.size - 1) : 9;
  var fsMax = D.scaffold ? Math.min(20, def.size + 1) : 20;
  var fs = Math.max(fsMin, Math.min(fsMax, Number(st.size) || def.size));
  var fan = D.scaffold && !st.all && N.length <= 120;
  var lobeFs = Math.max(11.5, Math.min(18, fs * (D.scaffold ? 1.25 : 1.45)));
  var minLobeFs = 10.5, MAX_TIER = 2, tierStep = lobeFs * 1.25, LOBE_GAP = 0.55;
  tierStepNow = tierStep;
  var maxTextPx = 0;
  P.forEach(function (p) {
    if (!p.n) return;
    var wPx = measure(parcelLabel(p), 700) * fs;
    if (wPx > maxTextPx) maxTextPx = wPx;
  });
  var labelPad = fan ? 10 : 4;
  var bandWant = Math.max(24, Math.min(Math.round(W / 2 * 0.5), Math.ceil(maxTextPx) + 5));
  var edgeMargin = Math.max(10, Math.round(W * 0.02));
  function planRadii(maxTier) {
    var rLobeBase = W / 2 - edgeMargin - lobeFs * 0.72 - maxTier * tierStep;
    var band = bandWant;
    var rS1 = rLobeBase - lobeFs * 0.72 - 6 - band - labelPad;
    var rS1min = Math.round(W / 2 * 0.30);
    if (rS1 < rS1min) { band = Math.max(18, band - (rS1min - rS1)); rS1 = rS1min; }
    var tS = Math.max(14, Math.min(34, Math.round(W / 2 * 0.045)));
    return { rLobeBase: rLobeBase, band: band, rS1: rS1, rS0: rS1 - tS, tS: tS };
  }

  /* 3. every lobe name is placed: it shrinks to its own sector and, when a neighbour
        would still collide, moves to the next radial tier. Nothing is ever hidden. */
  var lobePlan = [];
  function planLobes(geo) {
    lobePlan = [];
    var placed = [];
    var used = 0;
    lobeBlocks.forEach(function (b) {
      if (!b.lobe) return;
      var wp = measure(b.text, 700);
      var spanRad = b.span;
      var pick = null;
      /* a size that fits inside the sector first, then smaller ones that may spill over into a
         neighbouring sector; a name that would touch a placed one moves to the next radial tier */
      var sizes = [lobeFs, minLobeFs, 9.5, 8.5];
      for (var si = 0; si < sizes.length && !pick; si++) {
        for (var tier = 0; tier <= MAX_TIER && !pick; tier++) {
          var r = geo.rLobeBase + tier * tierStep;
          var fit = 0.94 * spanRad * r / wp;
          var f = si === 0 ? Math.min(lobeFs, fit) : sizes[si];
          if (si === 0 && f < minLobeFs - 0.01) continue;  /* too small here: stagger outwards instead */
          var hw = (wp * f / 2) / r * 180 / Math.PI;
          var c = (si === 0 && f <= fit) ? Math.max(b.t0 + hw, Math.min(b.t1 - hw, b.tm)) : b.tm;
          var seg = lobeSeg(r, c, wp * f);
          var clash = placed.some(function (q) { return segDist(seg[0], seg[1], q.seg[0], q.seg[1]) < LOBE_GAP * Math.max(f, q.f) + 2; });
          if (!clash) pick = { b: b, text: b.text, title: b.title, tier: tier, r: r, f: f, c: c, seg: seg };
        }
      }
      if (!pick) {
        var r2 = geo.rLobeBase + MAX_TIER * tierStep;
        var f2 = Math.max(8.5, Math.min(lobeFs, 0.94 * spanRad * r2 / wp));
        pick = { b: b, text: b.text, title: b.title, tier: MAX_TIER, r: r2, f: f2, c: b.tm, seg: lobeSeg(r2, b.tm, wp * f2) };
      }
      placed.push(pick);
      used = Math.max(used, pick.tier);
      lobePlan.push(pick);
    });
    return used;
  }
  var geo = planRadii(0), maxTier = 0, usedTier = planLobes(geo);
  for (var round = 0; round < 3 && usedTier > maxTier; round++) {
    maxTier = usedTier; geo = planRadii(maxTier); usedTier = planLobes(geo);
  }

  R = { fs: fs, rLobeBase: geo.rLobeBase, band: geo.band, rS1: geo.rS1, rS0: geo.rS0, rLabel: geo.rS1 + labelPad, maxTier: maxTier };
  var hasGyrus = gyrusBlocks.some(function (b) { return b.gyrus; });
  R.hasGyrus = hasGyrus;
  R.rG1 = R.rS0 - 4; R.rG0 = R.rG1 - 6; R.rGL = R.rG0 - 4;
  /* gyrus names run inward from rGL; the chords stop inside the longest one */
  var gMax = 0;
  var sideOrder = ["R", "M", "L"].filter(function (side) { return sides[side].length; });
  sideOrder.forEach(function (side, i) {
    var nextSide = sideOrder[(i + 1) % sideOrder.length];
    var mine = gyrusBlocks.filter(function (b) { return b.side === side && b.gyrus; });
    var theirs = gyrusBlocks.filter(function (b) { return b.side === nextSide && b.gyrus; });
    if (!mine.length || !theirs.length) return;
    var lastOfMine = mine.reduce(function (a, b) { return a.tm > b.tm ? a : b; });
    var firstOfTheirs = theirs.reduce(function (a, b) { return a.tm < b.tm ? a : b; });
    lastOfMine.nextBlock = firstOfTheirs; firstOfTheirs.prevBlock = lastOfMine;
  });
  ["R", "M", "L"].forEach(function (side) {
    var list = gyrusBlocks.filter(function (b) { return b.side === side && b.gyrus; })
      .sort(function (a, b) { return a.tm - b.tm; });
    list.forEach(function (b, k) {
      /* a radial name narrows towards the centre: it has to clear its neighbours at its inner end */
      var wp = measure(b.gyrus, 400);
      var sep = b.span;
      [list[k - 1], list[k + 1], b.prevBlock, b.nextBlock].forEach(function (q) {
        if (!q) return;
        var d = Math.abs(q.tm - b.tm) % 360;
        sep = Math.min(sep, Math.min(d, 360 - d) * Math.PI / 180);
      });
      var f = Math.min(11, sep * R.rGL / (sep * wp + 1.7));
      b.gf = f;
      b.show = f >= 7.5 && R.rGL - wp * f > W / 2 * 0.08;
      if (b.show) gMax = Math.max(gMax, wp * f);
    });
  });
  R.rE = hasGyrus ? Math.min(R.rS0 - 2, Math.max(Math.round(W / 2 * 0.08), R.rGL - gMax - 6)) : R.rS0 - 2;

  /* 4. input labels: fanned out on the label band until no two of them collide */
  P.forEach(function (p) { p.arc = p.spanDeg * Math.PI / 180 * R.rS1; p.labelAngle = p.tm; });
  var fsNode = fs;
  if (fan) {
    var rLab = R.rS1 + labelPad;
    for (var attempt = 0; attempt < 10; attempt++) {
      var gapDeg = (fsNode * 1.45) / rLab * 180 / Math.PI, ok = true;
      ["L", "R"].forEach(function (side) {
        var inputs = sides[side].filter(function (p) { return p.n; }).sort(function (a, b) { return a.tm - b.tm; });
        inputs.forEach(function (p) { p.labelAngle = p.tm; });
        /* a full gap at both ends: the two hemispheres meet at the top and at the bottom */
        var last = spans[side][0];
        inputs.forEach(function (p) { last = p.labelAngle = Math.max(last + gapDeg, p.tm); });
        last = spans[side][1];
        inputs.slice().reverse().forEach(function (p) { last = p.labelAngle = Math.min(last - gapDeg, p.labelAngle); });
        for (var i = 1; i < inputs.length; i++) if (inputs[i].labelAngle - inputs[i - 1].labelAngle < gapDeg - 0.02) ok = false;
      });
      if (ok || fsNode <= 7.5) break;
      fsNode = Math.max(7.5, fsNode * 0.92);
    }
  }
  R.fsNode = fsNode;
  R.maxChars = Math.max(3, Math.floor((R.band - 4) / (fsNode * 0.56)));

  E.forEach(function (e) {
    var pa = nodeParcel[e[0]], pb = nodeParcel[e[1]];
    if (!pa || !pb) { e.el = null; return; }
    var a = polar(R.rE, pa.tm), b = polar(R.rE, pb.tm);
    e.el = sv("path", { d: "M" + a[0].toFixed(2) + " " + a[1].toFixed(2) + " Q" + CX + " " + CY + " " + b[0].toFixed(2) + " " + b[1].toFixed(2), "class": "edge" });
    gEdges.appendChild(e.el);
  });

  P.forEach(function (p) {
    if (p.n && p.n.degree > 0 && R.rE < R.rS0 - 2) {
      var s0 = polar(R.rE, p.tm), s1 = polar(R.rS0, p.tm);
      gEdges.appendChild(sv("line", { x1: s0[0].toFixed(2), y1: s0[1].toFixed(2), x2: s1[0].toFixed(2), y2: s1[1].toFixed(2), "class": "stem" }));
    }
  });

  P.forEach(function (p) {
    var pad = Math.min(0.12, p.spanDeg * 0.08);
    var lo = Math.min(p.t0, p.t1) + pad, hi = Math.max(p.t0, p.t1) - pad;
    var g = sv("g", { "class": "slot " + p.kind + " " + p.state, tabindex: -1, role: "button" });
    var title = sv("title", {}); title.textContent = p.n ? p.n.tip : (p.id + " \u00b7 " + p.full + " \u00b7 not part of the input"); g.appendChild(title);
    g.setAttribute("aria-label", p.n ? p.n.tip : (p.id + " " + p.full + ", atlas parcel outside the input"));
    var sec = sv("path", { d: wedge(R.rS0, R.rS1, lo, hi), "class": "sec" });
    if (p.kind === "node") sec.setAttribute("fill", p.color);
    g.appendChild(sec);
    var fanned = fan && p.n;
    var fsSlot = fanned ? fsNode : Math.min(fs, p.arc / 0.95);
    fsSlot = Math.max(7.5, fsSlot);
    var fullText = p.n ? parcelLabel(p) : "";
    if (p.n && fullText && R.band > 10) {
      var needed = measure(fullText, 700) * fsSlot;
      if (needed > R.band - 5) fsSlot = Math.max(7.5, fsSlot * ((R.band - 5) / needed));
    }
    p.fs = fsSlot;
    var t = null;
    if (p.n) {
      var text = fullText;
      if (text && measure(text, 700) * fsSlot > R.band - 5) {
        if (p.n.schaefer && (st.labelMode === "compact" || st.labelMode === "original")) {
          text = fitSchaeferLabel(text, R.band - 5, fsSlot);
        } else {
          while (text.length > 2 && measure(text + "\u2026", 700) * fsSlot > R.band - 5) {
            text = text.slice(0, -1);
          }
          if (text !== fullText) text = text + "\u2026";
        }
      }
      var pt = polar(R.rLabel, p.labelAngle);
      if (fanned && Math.abs(p.labelAngle - p.tm) > 0.2) {
        var from = polar(R.rS1 + 1, p.tm), to = polar(R.rLabel - 2, p.labelAngle);
        g.appendChild(sv("line", { x1: from[0].toFixed(2), y1: from[1].toFixed(2), x2: to[0].toFixed(2), y2: to[1].toFixed(2), stroke: "var(--muted)", "stroke-width": 0.8 }));
      }
      t = sv("text", { x: pt[0].toFixed(2), y: pt[1].toFixed(2), "font-size": Math.max(7.5, fsSlot).toFixed(1), "class": "lab" });
      if (radialUpright(p.labelAngle)) { t.setAttribute("transform", "rotate(" + (p.labelAngle - 90).toFixed(2) + " " + pt[0].toFixed(2) + " " + pt[1].toFixed(2) + ")"); t.setAttribute("text-anchor", "start"); }
      else { t.setAttribute("transform", "rotate(" + (p.labelAngle + 90).toFixed(2) + " " + pt[0].toFixed(2) + " " + pt[1].toFixed(2) + ")"); t.setAttribute("text-anchor", "end"); }
      t.textContent = text;
      g.appendChild(t);
    }
    g.addEventListener("mouseenter", function () { hover(p); });
    g.addEventListener("mouseleave", function () { hover(null); });
    g.addEventListener("click", function (ev) { ev.stopPropagation(); pin(p); });
    g.addEventListener("keydown", function (ev) { onKey(ev, p); });
    g.addEventListener("focus", function () { if (st.hov === null) { st.hov = p.n ? p.node : null; draw(); } });
    g.addEventListener("blur", function () { if (st.hov !== null) { st.hov = null; draw(); } });
    gSlots.appendChild(g);
    p.g = g; p.t = t;
  });

  /* after middle elision, never let two Schaefer labels render identically */
  if (!D.scaffold && st.labelMode !== "none" && st.labelMode !== "roi_id") {
    for (var uniqPass = 0; uniqPass < 3; uniqPass++) {
      var renderedGroups = {};
      P.forEach(function (p) {
        if (!p.n || !p.t) return;
        var key = p.t.textContent || "";
        if (!renderedGroups[key]) renderedGroups[key] = [];
        renderedGroups[key].push(p);
      });
      var changed = false;
      Object.keys(renderedGroups).forEach(function (key) {
        var group = renderedGroups[key];
        if (group.length < 2 || !group.some(function (p) { return p.n.schaefer; })) return;
        group.forEach(function (p) {
          var base = parcelLabel(p);
          var suffix = " (" + p.n.id + ")";
          if (base.slice(-suffix.length) !== suffix) base += suffix;
          var next = p.n.schaefer ? fitSchaeferLabel(base, R.band - 5, p.fs) : base;
          if (next !== p.t.textContent) { p.t.textContent = next; changed = true; }
        });
      });
      if (!changed) break;
    }
  }

  gyrusBlocks.forEach(function (b) {
    if (!R.hasGyrus || !b.gyrus) return;
    var gap = Math.min(0.35, (b.t1 - b.t0) * 0.06);
    gRings.appendChild(sv("path", { d: arc((R.rG1 + R.rG0) / 2, b.t0 + gap, b.t1 - gap), "class": "gyrus", stroke: lobeColor(b.lobe) }));
    if (!b.show) return;
    var gp = polar(R.rGL, b.tm);
    var gRot = radialUpright(b.tm) ? b.tm - 90 : b.tm + 90;
    var gt = sv("text", { x: gp[0].toFixed(2), y: gp[1].toFixed(2), "class": "glabel", "font-size": b.gf.toFixed(1), "text-anchor": radialUpright(b.tm) ? "end" : "start", transform: "rotate(" + gRot.toFixed(2) + " " + gp[0].toFixed(2) + " " + gp[1].toFixed(2) + ")" });
    var gtitle = sv("title", {});
    gt.textContent = b.gyrus;
    gtitle.textContent = b.lobe + " \u00b7 " + b.gyrus; gt.appendChild(gtitle);
    gRings.appendChild(gt);
  });
  lobePlan.forEach(function (item) {
    var lp = polar(item.r, item.c);
    var lt = sv("text", { x: lp[0].toFixed(2), y: lp[1].toFixed(2), "class": "llabel", "font-size": item.f.toFixed(1), "text-anchor": "middle", transform: "rotate(" + (tangentUpright(item.c) ? item.c : item.c + 180).toFixed(2) + " " + lp[0].toFixed(2) + " " + lp[1].toFixed(2) + ")" });
    var ltitle = sv("title", {});
    lt.textContent = item.text;
    ltitle.textContent = item.title; lt.appendChild(ltitle);
    gRings.appendChild(lt);
  });
  /* Default label subset: rotated text OBBs at the inner label radius must not overlap.
     All labels opts in to every text; sectors and edges never depend on this selection. */
  var hasSchaefer = P.some(function (p) { return p.n && p.n.schaefer; });
  var selectDense = hasSchaefer && !D.scaffold && st.labelMode === "compact";
  function measureAt(text, weight, font) {
    probe.setAttribute("font-size", String(font));
    probe.setAttribute("font-weight", weight ? String(weight) : "400");
    probe.textContent = text;
    var w = 0;
    try { if (typeof probe.getComputedTextLength === "function") w = probe.getComputedTextLength(); } catch (e) { w = 0; }
    probe.setAttribute("font-size", "100");
    if (!(w > 0)) w = measure(text, weight) * font;
    return w;
  }
  function radialBox(angle, rStart, text, font, weight, padLen, padThick) {
    var len = measureAt(text, weight, font);
    var halfT = font * 0.68 + padThick;
    var offset = radialUpright(angle) ? (-font * 0.38) : (font * 0.38);
    var a = angle * Math.PI / 180;
    var ux = Math.sin(a), uy = -Math.cos(a);
    var tx = Math.cos(a), ty = Math.sin(a);
    var mid = rStart + len / 2;
    return {
      cx: CX + mid * ux + offset * tx, cy: CY + mid * uy + offset * ty,
      ux: ux, uy: uy, tx: tx, ty: ty,
      hl: len / 2 + padLen, ht: halfT,
    };
  }
  function labelBox(p) {
    return radialBox(p.labelAngle, R.rLabel, p.t && p.t.textContent ? p.t.textContent : "",
      Math.max(7.5, p.fs || 7.5), 700, 1.5, 1.1);
  }
  function boxesClash(a, b) {
    var dx = a.cx - b.cx, dy = a.cy - b.cy;
    var axes = [[a.ux, a.uy], [a.tx, a.ty], [b.ux, b.uy], [b.tx, b.ty]];
    for (var i = 0; i < axes.length; i++) {
      var ax = axes[i][0], ay = axes[i][1];
      var ra = a.hl * Math.abs(ax * a.ux + ay * a.uy) + a.ht * Math.abs(ax * a.tx + ay * a.ty);
      var rb = b.hl * Math.abs(ax * b.ux + ay * b.uy) + b.ht * Math.abs(ax * b.tx + ay * b.ty);
      if (Math.abs(dx * ax + dy * ay) >= ra + rb - 1e-6) return false;
    }
    return true;
  }
  function radialAttrs(rStart, angle) {
    var pt = polar(rStart, angle);
    var attrs = { x: pt[0].toFixed(2), y: pt[1].toFixed(2) };
    if (radialUpright(angle)) attrs.transform = "rotate(" + (angle - 90).toFixed(2) + " " + pt[0].toFixed(2) + " " + pt[1].toFixed(2) + ")";
    else attrs.transform = "rotate(" + (angle + 90).toFixed(2) + " " + pt[0].toFixed(2) + " " + pt[1].toFixed(2) + ")";
    attrs["text-anchor"] = radialUpright(angle) ? "start" : "end";
    return attrs;
  }
  zoneGroups = [];
  refreshZones = null;
  P.forEach(function (p) { p.group = null; p.fits = Boolean(p.n); });
  var grouping = hasSchaefer && !D.scaffold && st.labelMode === "compact" && !st.all;
  var zoneNumBand = Math.min(28, Math.max(20, R.band * 0.16));
  var rStemStart = R.rLabel + zoneNumBand;
  var maxStemWidth = Math.max(24, R.band - 5 - zoneNumBand);
  if (grouping) {
    var orderedNodes = P.filter(function (p) { return p.n; })
      .slice().sort(function (a, b) { return a.labelAngle - b.labelAngle; });
    var currentGroup = null;
    var flushZoneGroup = function () {
      if (currentGroup && currentGroup.members.length > 1) {
        var members = currentGroup.members;
        var t0 = Infinity, t1 = -Infinity;
        members.forEach(function (p) { t0 = Math.min(t0, p.t0, p.t1); t1 = Math.max(t1, p.t0, p.t1); });
        var stem = currentGroup.key;
        var maxFont = maxStemWidth / Math.max(0.01, measure(stem, 700));
        var group = {
          stem: stem, members: members, center: (t0 + t1) / 2, t0: t0, t1: t1,
          rStemStart: rStemStart, maxStemFont: maxFont, stemEl: null, numEntries: []
        };
        members.forEach(function (p) { p.group = group; p.fits = false; });
        zoneGroups.push(group);
      }
      currentGroup = null;
    };
    orderedNodes.forEach(function (p) {
      var can = Boolean(p.n.schaefer && !p.n.collision && p.n.stem
        && /^[0-9]+$/.test(String(p.n.parcel || "")) && filterMatch(p.n));
      if (can && currentGroup && currentGroup.key === p.n.stem) {
        currentGroup.members.push(p);
      } else {
        flushZoneGroup();
        currentGroup = can ? { key: p.n.stem, members: [p] } : null;
      }
    });
    flushZoneGroup();
  }
  var groupStemReserved = [];
  zoneGroups.forEach(function (group) {
    group.stemReservedFont = Math.min(13.5, group.maxStemFont);
    groupStemReserved.push(radialBox(group.center, group.rStemStart, group.stem, Math.max(7.5, group.stemReservedFont), 700, 1.3, 1.1));
  });
  P.forEach(function (p) { p.fits = Boolean(p.n && !p.group); });
  if (selectDense) {
    var chosenBoxes = groupStemReserved.slice();
    P.filter(function (p) { return p.n && !p.group; })
      .sort(function (a, b) { return a.labelAngle - b.labelAngle; })
      .forEach(function (p) {
        var box = labelBox(p);
        if (chosenBoxes.some(function (other) { return boxesClash(box, other); })) {
          p.fits = false;
        } else {
          chosenBoxes.push(box);
        }
      });
  }
  P.forEach(function (p) { p.baseFits = p.fits; });
  if (grouping) {
    var spanArcR = R.rS1 + Math.max(1.6, Math.min(3.0, labelPad * 0.5));
    var spanTickIn = R.rS1 + 0.4;
    var spanTickOut = Math.min(R.rLabel - 1.2, spanArcR + 0.8);
    zoneGroups.forEach(function (group) {
      /* subtle noninteractive span marker tying each shared stem to its exact sector run */
      var t0in = polar(spanTickIn, group.t0), t0out = polar(spanTickOut, group.t0);
      var t1in = polar(spanTickIn, group.t1), t1out = polar(spanTickOut, group.t1);
      var spanD = arc(spanArcR, group.t0, group.t1)
        + " M" + t0in[0].toFixed(2) + " " + t0in[1].toFixed(2) + " L" + t0out[0].toFixed(2) + " " + t0out[1].toFixed(2)
        + " M" + t1in[0].toFixed(2) + " " + t1in[1].toFixed(2) + " L" + t1out[0].toFixed(2) + " " + t1out[1].toFixed(2);
      var spanEl = sv("path", { d: spanD, "class": "zarc" });
      spanEl.setAttribute("data-stem", group.stem);
      spanEl.setAttribute("data-t0", group.t0.toFixed(2));
      spanEl.setAttribute("data-t1", group.t1.toFixed(2));
      gZones.appendChild(spanEl);
      group.spanEl = spanEl;
    });
    zoneGroups.forEach(function (group) {
      var stemAttrs = radialAttrs(group.rStemStart, group.center);
      stemAttrs["class"] = "zstem";
      var stemEl = sv("text", stemAttrs);
      stemEl.setAttribute("data-stem", group.stem);
      stemEl.setAttribute("font-size", Math.max(7.5, group.stemReservedFont).toFixed(2));
      stemEl.textContent = group.stem;
      gZones.appendChild(stemEl);
      group.stemEl = stemEl;
      group.members.forEach(function (p) {
        var attrs = radialAttrs(R.rLabel, p.labelAngle);
        attrs["class"] = "znum";
        var el = sv("text", attrs);
        el.setAttribute("data-parcel", String(p.n.parcel));
        el.setAttribute("data-roi", p.n.id);
        el.setAttribute("font-size", "10.5");
        el.textContent = String(p.n.parcel);
        gZones.appendChild(el);
        group.numEntries.push({ p: p, el: el, text: String(p.n.parcel), angle: p.labelAngle, shown: true });
      });
    });
    var zoneKey = "";
    refreshZones = function () {
      if (!zoneGroups.length) return;
      var key = W + "|" + (view.w || W) + "|" + st.labelMode + "|" + (st.all ? "1" : "0") + "|" + (st.q ? "1" : "0");
      if (key === zoneKey) return;
      zoneKey = key;
      var visible = st.labelMode === "compact" && !st.all && !st.q;
      gZones.style.display = visible ? "" : "none";
      if (!visible) return;
      var cssW = 0;
      try { cssW = svg.getBoundingClientRect().width || 0; } catch (e) { cssW = 0; }
      if (!(cssW > 0)) cssW = W;
      var viewW = view.w || W;
      var userPerPx = viewW / cssW;
      var stemPx = Math.max(11.5, Math.min(15, fs * 1.1));
      var numPx = Math.max(9.5, Math.min(12, fs * 0.95));
      var placedStems = [];
      var outerZoneLimit = (lobePlan && lobePlan.length) ? R.rLobeBase - 3 : W / 2 - 2;
      var stemPadLen = 1.3 * userPerPx, stemPadThick = 1.1 * userPerPx;
      zoneGroups.forEach(function (group) {
        var span = Math.max(0, group.t1 - group.t0);
        var angles = [group.center];
        [-0.45, -0.3, -0.15, 0.15, 0.3, 0.45].forEach(function (f) { angles.push(group.center + f * span); });
        group.stemAngles = angles;
      });
      function placeGroupStem(group, desired, minFont, placed, radiusSteps, padLen, padThick) {
        for (var pass = 0; pass <= 14; pass++) {
          var font = desired - (desired - minFont) * (pass / 14);
          if (font < minFont - 1e-6) font = minFont;
          var len = measure(group.stem, 700) * font;
          var maxStart = outerZoneLimit - len - 1.5 * userPerPx;
          if (maxStart < group.rStemStart - 1e-6) continue;
          for (var si = 0; si <= radiusSteps; si++) {
            var rStart = group.rStemStart + (maxStart - group.rStemStart) * (si / radiusSteps);
            for (var ai = 0; ai < group.stemAngles.length; ai++) {
              var box = radialBox(group.stemAngles[ai], rStart, group.stem, font, 700, padLen, padThick);
              var clash = false;
              for (var oi = 0; oi < placed.length; oi++) {
                if (boxesClash(box, placed[oi])) { clash = true; break; }
              }
              if (!clash) return { rStart: rStart, font: font, angle: group.stemAngles[ai], box: box };
            }
          }
        }
        return null;
      }
      function packAllStems(scale, radiusSteps, padLen, padThick) {
        /* place in sector order so neighbours are packed from one side of the circle */
        var ordered = zoneGroups.slice();
        var placed = [], picks = [];
        var baseDesired = stemPx * userPerPx * scale;
        var minFont = Math.min(baseDesired, Math.max(6 * userPerPx, baseDesired * 0.5));
        for (var i = 0; i < ordered.length; i++) {
          var group = ordered[i];
          var pick = placeGroupStem(group, baseDesired, minFont, placed, radiusSteps, padLen, padThick);
          if (!pick) return null;
          placed.push(pick.box);
          picks.push({ group: group, pick: pick });
        }
        return picks;
      }
      var packedStems = null;
      for (var stemAttempt = 0; stemAttempt <= 24 && !packedStems; stemAttempt++) {
        packedStems = packAllStems(Math.pow(0.88, stemAttempt), 6, stemPadLen, stemPadThick);
      }
      if (!packedStems) {
        /* last resort at narrow widths: tiny stems on a denser radial fan, still collision-checked */
        packedStems = packAllStems(Math.pow(0.88, 25), 23, 0.45 * userPerPx, 0.45 * userPerPx);
      }
      if (!packedStems) return;
      packedStems.forEach(function (item) {
        var group = item.group, chosen = item.pick;
        var attrs = radialAttrs(chosen.rStart, chosen.angle);
        group.stemEl.setAttribute("x", attrs.x);
        group.stemEl.setAttribute("y", attrs.y);
        group.stemEl.setAttribute("transform", attrs.transform);
        group.stemEl.setAttribute("text-anchor", attrs["text-anchor"]);
        group.stemEl.setAttribute("font-size", chosen.font.toFixed(2));
        placedStems.push(chosen.box);
      });
      P.forEach(function (p) {
        if (p.n && !p.group && p.baseFits !== undefined) p.fits = p.baseFits;
      });
      var reserved = placedStems.slice();
      P.forEach(function (p) {
        if (!p.n || p.group || !p.fits || !p.t) return;
        reserved.push(labelBox(p));
      });
      var numUser = numPx * userPerPx;
      var chosenNumbers = [];
      var candidates = [];
      zoneGroups.forEach(function (group) {
        group.numEntries.forEach(function (entry) { candidates.push(entry); });
      });
      candidates.sort(function (a, b) { return a.angle - b.angle; });
      candidates.forEach(function (entry) {
        entry.el.setAttribute("font-size", numUser.toFixed(2));
        var box = radialBox(entry.angle, R.rLabel, entry.text, numUser, 700, 1.4 * userPerPx, 1.1 * userPerPx);
        var clash = reserved.some(function (other) { return boxesClash(box, other); })
          || chosenNumbers.some(function (other) { return boxesClash(box, other); });
        entry.shown = !clash;
        entry.el.style.display = clash ? "none" : "";
        if (!clash) chosenNumbers.push(box);
      });
      P.forEach(function (p) {
        if (!p.n || p.group || !p.baseFits || !p.t) return;
        var box = labelBox(p);
        var clash = placedStems.some(function (other) { return boxesClash(box, other); })
          || chosenNumbers.some(function (other) { return boxesClash(box, other); });
        p.fits = !clash;
      });
    };
  }
  var box = { minX: CX - R.rS1, minY: CY - R.rS1, maxX: CX + R.rS1, maxY: CY + R.rS1 };
  function addPt(x, y) {
    if (x < box.minX) box.minX = x;
    if (x > box.maxX) box.maxX = x;
    if (y < box.minY) box.minY = y;
    if (y > box.maxY) box.maxY = y;
  }
  P.forEach(function (p) {
    if (!p.n || !p.t) return;
    var labelStr = p.t.textContent || "";
    var effFs = Math.max(7.5, p.fs);
    var len = measure(labelStr, p.n ? 700 : 400) * effFs;
    var halfH = effFs * 0.65;
    var a = p.labelAngle * Math.PI / 180;
    var ux = Math.sin(a), uy = -Math.cos(a), tx = Math.cos(a), ty = Math.sin(a);
    var x0 = CX + R.rLabel * ux, y0 = CY + R.rLabel * uy;
    var x1 = x0 + len * ux, y1 = y0 + len * uy;
    addPt(x0 + halfH * tx, y0 + halfH * ty); addPt(x0 - halfH * tx, y0 - halfH * ty);
    addPt(x1 + halfH * tx, y1 + halfH * ty); addPt(x1 - halfH * tx, y1 - halfH * ty);
  });
  lobePlan.forEach(function (item) {
    var w = measure(item.text, 700) * item.f, h = item.f * 0.7;
    var a = item.c * Math.PI / 180, cx = CX + item.r * Math.sin(a), cy = CY - item.r * Math.cos(a);
    var tx = Math.cos(a), ty = Math.sin(a), rx = Math.sin(a), ry = -Math.cos(a);
    addPt(cx - tx * w / 2 - rx * h, cy - ty * w / 2 - ry * h);
    addPt(cx + tx * w / 2 - rx * h, cy + ty * w / 2 - ry * h);
    addPt(cx - tx * w / 2 + rx * h, cy - ty * w / 2 + ry * h);
    addPt(cx + tx * w / 2 + rx * h, cy + ty * w / 2 + ry * h);
  });
  var boxPad = 7;
  contentBox = {
    minX: Math.max(0, box.minX - boxPad),
    minY: Math.max(0, box.minY - boxPad),
    maxX: Math.min(W, box.maxX + boxPad),
    maxY: Math.min(W, box.maxY + boxPad)
  };
  var contentSpan = 2 * Math.max(CX - contentBox.minX, contentBox.maxX - CX, CY - contentBox.minY, contentBox.maxY - CY);
  var baseMinW = Math.min(W, Math.max(W / 1.05, contentSpan));
  var zoomMinW = zoneGroups.length > 0 ? Math.min(baseMinW, Math.max(320, W / 2.5)) : baseMinW;
  zoomBounds = {
    minW: zoomMinW,
    maxW: W * 1.05
  };
  probe.textContent = "";
  lobePlanNow = lobePlan;
  if (view.w === 0) { view = { x: 0, y: 0, w: W }; }
  else { view.w = Math.max(zoomBounds.minW, Math.min(zoomBounds.maxW, view.w)); clampView(); }
  applyView();
}

var tierStepNow = 0, lobePlanNow = [], LOBE_GAP_NOW = 0, zoneGroups = [], refreshZones = null;
var contentBox = { minX: 0, minY: 0, maxX: 1200, maxY: 1200 };
var zoomBounds = { minW: 1200 / 1.05, maxW: 1200 * 1.05 };
var LOBE_COLORS = ["#e8c547", "#e07a5f", "#81b29a", "#5ab8ea", "#c98fd6", "#f2a65a", "#8ecae6", "#b5c99a"];
var lobeIndex = {};
function lobeColor(lobe) {
  if (!lobe) return "#9aa3ab";
  if (!(lobe in lobeIndex)) lobeIndex[lobe] = Object.keys(lobeIndex).length;
  return LOBE_COLORS[lobeIndex[lobe] % LOBE_COLORS.length];
}

function applyView() {
  var canPan = view.w < W - 0.5 && (contentBox.minX > 0.5 || contentBox.maxX < W - 0.5 || contentBox.minY > 0.5 || contentBox.maxY < W - 0.5);
  svg.setAttribute("class", canPan ? "zoomed" : "");
  $("zout").disabled = view.w >= zoomBounds.maxW - 0.25;
  $("zin").disabled = view.w <= zoomBounds.minW + 0.25;
  if ($("fs-zout")) $("fs-zout").disabled = $("zout").disabled;
  if ($("fs-zin")) $("fs-zin").disabled = $("zin").disabled;
  svg.setAttribute("viewBox", view.x.toFixed(2) + " " + view.y.toFixed(2) + " " + view.w.toFixed(2) + " " + view.w.toFixed(2));
}
function zoomBy(factor, cx, cy) {
  var nw = Math.max(zoomBounds.minW, Math.min(zoomBounds.maxW, view.w * factor));
  var k = nw / view.w;
  var px = (cx - view.x) / view.w, py = (cy - view.y) / view.w;
  view.x = cx - px * nw; view.y = cy - py * nw; view.w = nw;
  if (k !== 1) clampView();
  applyView(); draw();
}
function clampView() {
  if (view.w >= W - 0.25) {
    view.x = view.y = (W - view.w) / 2;
    return;
  }
  var loX = Math.max(0, contentBox.maxX - view.w), hiX = Math.min(W - view.w, contentBox.minX);
  var loY = Math.max(0, contentBox.maxY - view.w), hiY = Math.min(W - view.w, contentBox.minY);
  view.x = loX <= hiX ? Math.max(loX, Math.min(hiX, view.x)) : (W - view.w) / 2;
  view.y = loY <= hiY ? Math.max(loY, Math.min(hiY, view.y)) : (W - view.w) / 2;
}
function svgPoint(ev) {
  var r = svg.getBoundingClientRect();
  return [view.x + (ev.clientX - r.left) / r.width * view.w, view.y + (ev.clientY - r.top) / r.height * view.w];
}

function hover(p) { var k = p && p.n ? p.node : null; if (st.hov === k) return; st.hov = k; draw(); }
function pin(p) {
  if (!p || !p.n) return;
  st.sel = st.sel === p.node ? null : p.node;
  focusSlot(p);
  draw();
}
function focusSlot(p) {
  P.forEach(function (q) { if (q.g) q.g.setAttribute("tabindex", q === p ? 0 : -1); });
  if (p && p.g && p.g.focus) { try { p.g.focus({ preventScroll: true }); } catch (e) {} }
}
function onKey(ev, p) {
  var key = ev.key;
  if (key === "Enter" || key === " ") { ev.preventDefault(); pin(p); return; }
  if (key === "ArrowRight" || key === "ArrowDown" || key === "ArrowLeft" || key === "ArrowUp") {
    ev.preventDefault();
    var step = (key === "ArrowRight" || key === "ArrowDown") ? 1 : -1;
    var next = P[(p.k + step + P.length) % P.length];
    focusSlot(next);
    st.hov = next.n ? next.node : null;
    draw();
  }
}

function draw() {
  var active = st.hov !== null ? st.hov : st.sel;
  var chromeNow = chromeHeight();
  if (chromeNow >= 0) {
    /* the info line or the controls wrapped: refit instead of letting the circle clip */
    if (lastChrome >= 0 && Math.abs(chromeNow - lastChrome) > 6) scheduleRefit();
    else lastChrome = chromeNow;
  }
  var shownNodes = 0, hits = 0, shownEdges = 0;
  N.forEach(function (n) { if (match(n)) shownNodes += 1; if (st.q && searchHit(n) && match(n)) hits += 1; });
  var showSearch = st.q && hits <= 40;
  var activeSet = null;
  if (active !== null) {
    activeSet = {};
    activeSet[active] = true;
    Object.keys(N[active].adj).forEach(function (k) { activeSet[k] = true; });
  }
  if (refreshZones) refreshZones();
  var searchOnly = showSearch && zoneGroups.length > 0;
  P.forEach(function (p) {
    var cls = "slot " + p.kind + " " + p.state;
    var on = p.n ? match(p.n) : (!st.q && !st.hemi && !st.lobe && !st.net && !st.connected);
    if (!on) cls += " off";
    var modeNone = st.labelMode === "none";
    var grouped = Boolean(p.group) && !st.all;
    var labelled = !modeNone && Boolean(p.n) && (st.all || (searchOnly ? searchHit(p.n) : ((!grouped && p.fits) || (showSearch && searchHit(p.n)))));
    if (activeSet) {
      if (p.n && activeSet[p.node]) {
        cls += p.node === active ? " sel" : " adj";
        if (!modeNone) labelled = grouped ? (p.node === active) : true;
      } else { cls += " dim"; labelled = false; }
    }
    if (!labelled) cls += " nolabel";
    p.g.setAttribute("class", cls);
    if (p.t) p.t.style.display = labelled ? "" : "none";
  });
  E.forEach(function (e) {
    if (!e.el) return;
    var on = match(N[e[0]]) && match(N[e[1]]);
    if (on) shownEdges += 1;
    var cls = on ? "edge" : "edge off";
    if (activeSet) cls = (e[0] === active || e[1] === active) ? "edge hit" : "edge dim";
    e.el.setAttribute("class", cls);
  });
  var info = $("info");
  if (active === null) {
    var hint = D.hint + " " + shownNodes + " of " + N.length + " regions shown \u00b7 " + shownEdges + " of " + E.length + " pairs shown.";
    if (!st.all) hint += " Labels appear when they fit; hover, pin or search to read one.";
    info.textContent = hint;
    if ($("fs-status")) $("fs-status").textContent = shownNodes + " / " + N.length + " regions · " + shownEdges + " pairs";
    return;
  }
  var n = N[active];
  var disp = labelFor(n);
  var parts = [n.id];
  var nid = String(n.id);
  if (disp && disp !== nid) parts.push(disp);
  var full = n.original || n.full || n.label || "";
  if (full && full !== disp && full !== nid) parts.push(full);
  else if (n.full && n.full !== disp && n.full !== full && n.full !== nid) parts.push(n.full);
  parts.push(n.hemi ? ({ L: "left hemisphere", R: "right hemisphere", M: "midline" }[n.hemi] || n.hemi) : "hemisphere unknown");
  if (n.lobe) parts.push(n.lobe);
  if (n.gyrus) parts.push(n.gyrus);
  if (n.region && n.region !== n.net) parts.push(n.region);
  if (n.net) parts.push(n.net);
  if (n.proj) parts.push("projected: " + n.proj);
  parts.push(n.degree + " pair(s)");
  var list = [];
  E.forEach(function (e) {
    if (e[0] !== active && e[1] !== active) return;
    var other = N[e[0] === active ? e[1] : e[0]];
    var v = e[2] === null ? "" : (D.value_kind === "p" ? " (p=" + e[2].toPrecision(3) + ")" : "");
    var otherLabel = labelFor(other) || other.original || other.label || "";
    list.push([e[2] === null ? 1 : e[2], other.id + (otherLabel && otherLabel !== String(other.id) ? " " + otherLabel : "") + v]);
  });
  list.sort(function (a, b) { return a[0] - b[0]; });
  if (list.length) parts.push("pairs: " + list.slice(0, 12).map(function (x) { return x[1]; }).join(", ") + (list.length > 12 ? ", \u2026" : ""));
  parts.push(st.sel === active ? "pinned" : "hover");
  info.textContent = parts.join(" \u00b7 ");
  if ($("fs-status")) $("fs-status").textContent = n.id + " · " + (disp || n.original || full) + " · " + n.degree + " pair(s) (" + (st.sel === active ? "pinned" : "hover") + ")";
}

$("title").textContent = D.title;
$("subtitle").textContent = D.subtitle;
D.notes.forEach(function (t) { $("notes").appendChild(el("li", null, t)); });
fill($("f-hemi"), uniq(function (n) { return n.hemi; }), "All");
fill($("f-lobe"), uniq(function (n) { return n.lobe; }), "All");
fill($("f-net"), uniq(function (n) { return n.net; }), "All");
(function initSizeSlider() {
  var elSize = $("size");
  if (D.scaffold) {
    var lo = Math.max(9, Math.round((def.size - 1) * 10) / 10);
    var hi = Math.min(20, Math.round((def.size + 1) * 10) / 10);
    elSize.min = String(lo);
    elSize.max = String(hi);
    elSize.step = "0.5";
    st.size = def.size = Math.max(lo, Math.min(hi, Number(st.size) || 11));
  } else {
    elSize.min = "9";
    elSize.max = "20";
    elSize.step = "1";
    st.size = def.size = Math.max(9, Math.min(20, Number(st.size) || 11));
  }
  elSize.value = String(st.size);
})();
(function legend() {
  var box = $("legend");
  function item(color, text, extra) {
    var s = el("span"); var sw = el("i"); sw.style.background = color; if (extra) sw.style.cssText += extra;
    s.appendChild(sw); s.appendChild(document.createTextNode(text)); box.appendChild(s);
  }
  item("var(--edge)", "selected pair");
  item("#1b9e77", "input region with pairs");
  item("#1b9e77", "input region without a selected pair", "border:1.3px dashed var(--iso-stroke);");
  if (D.scaffold) item("var(--atlas-fill)", "atlas parcel outside the input");
})();

function bind(id, key, isCheck) {
  $(id).addEventListener(isCheck ? "change" : "input", function (ev) {
    st[key] = isCheck ? ev.target.checked : ev.target.value;
    if (key === "q") st.sel = null;
    if (key === "size" || key === "all" || key === "hemi" || key === "lobe" || key === "net" || key === "connected") layout();
    draw();
  });
}
bind("q", "q"); bind("f-hemi", "hemi"); bind("f-lobe", "lobe"); bind("f-net", "net"); bind("size", "size"); bind("alllabels", "all", true); bind("connected", "connected", true);
(function initLabelMode() {
  var elMode = $("label-mode");
  if (!elMode) return;
  st.labelMode = normLabelMode(st.labelMode);
  elMode.value = st.labelMode;
  elMode.addEventListener("change", function (ev) {
    st.labelMode = normLabelMode(ev.target.value);
    layout(); draw();
  });
})();
var theme = "light";
function setTheme(value) {
  theme = value === "dark" ? "dark" : "light";
  document.body.classList.toggle("dark", theme === "dark");
  document.documentElement.style.colorScheme = theme;
  if (frameOverlay) {
    try { window.frameElement.style.setProperty("background", theme === "dark" ? "#3b3f44" : "#ffffff", "important"); } catch (e) {}
  }
}
$("theme").addEventListener("change", function (ev) { setTheme(ev.target.value); });
setTheme("light");

$("zin").addEventListener("click", function () {
  var pin = st.sel === null ? null : nodeParcel[st.sel];
  var center = pin ? polar(R.rS1, pin.tm) : [view.x + view.w / 2, view.y + view.w / 2];
  zoomBy(1 / 1.025, center[0], center[1]);
});
$("zout").addEventListener("click", function () { zoomBy(1.025, view.x + view.w / 2, view.y + view.w / 2); });
$("zreset").addEventListener("click", function () { view = { x: 0, y: 0, w: W }; applyView(); draw(); });
$("reset").addEventListener("click", function () {
  st = { q: "", hemi: "", lobe: "", net: "", size: def.size, connected: false, all: false, sel: null, hov: null, labelMode: def.labelMode };
  $("q").value = ""; $("f-hemi").value = ""; $("f-lobe").value = ""; $("f-net").value = ""; $("size").value = def.size; $("connected").checked = false; $("alllabels").checked = false;
  if ($("label-mode")) $("label-mode").value = def.labelMode;
  view = { x: 0, y: 0, w: W };
  layout(); draw();
});

var drag = null;
svg.addEventListener("pointerdown", function (ev) {
  if (view.w >= W - 0.5) return;
  var r = svg.getBoundingClientRect();
  drag = { cx: ev.clientX, cy: ev.clientY, x: view.x, y: view.y, w: view.w, rw: r.width || 1, rh: r.height || 1, moved: false };
  svg.classList.add("drag"); });
window.addEventListener("pointermove", function (ev) {
  if (!drag) return;
  /* the drag is measured in screen pixels at the zoom level it started with */
  if (!drag.moved && Math.abs(ev.clientX - drag.cx) < 3 && Math.abs(ev.clientY - drag.cy) < 3) return;
  drag.moved = true;
  view.x = drag.x - (ev.clientX - drag.cx) / drag.rw * drag.w;
  view.y = drag.y - (ev.clientY - drag.cy) / drag.rh * drag.w;
  clampView(); applyView();
});
function stopDrag() { drag = null; svg.classList.remove("drag"); }
window.addEventListener("pointerup", stopDrag);
window.addEventListener("pointercancel", stopDrag);
window.addEventListener("blur", stopDrag);
// Let the browser scroll the page, including trackpad momentum over the circle.
svg.addEventListener("click", function () { if (st.sel !== null) { st.sel = null; draw(); } });

function inIframe() { try { return Boolean(window.self && window.top && window.self !== window.top); } catch (e) { return true; } }
function refitAfterModeChange() {
  var run = function () { view = { x: 0, y: 0, w: 0 }; layout(); draw(); };
  run();
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(run);
  if (typeof setTimeout === "function") setTimeout(run, 40);
}
function setFrameOverlay(active) {
  try {
    var fe = window.frameElement;
    var pdoc = window.parent && window.parent.document;
    if (!fe || !fe.style || !pdoc || !pdoc.body) return false;
    if (active) {
      if (!frameOverlay) {
        savedFrameStyle = fe.getAttribute("style");
        savedParentOverflow = pdoc.documentElement ? pdoc.documentElement.style.overflow : null;
        if (pdoc.documentElement) pdoc.documentElement.style.overflow = "hidden";
        frameBackdrop = pdoc.createElement("div");
        frameBackdrop.setAttribute("style", "position:fixed;inset:0;background:rgba(15,23,42,0.55);z-index:999998;");
        frameBackdrop.addEventListener("click", function () { if (frameOverlay) toggleFullscreen(); });
        pdoc.body.appendChild(frameBackdrop);
        if (!parentKeyHandler && pdoc.addEventListener) {
          parentKeyHandler = function (ev) { if (ev.key === "Escape" && frameOverlay) exitFsState(); };
          pdoc.addEventListener("keydown", parentKeyHandler);
        }
        fe.style.setProperty("position", "fixed", "important");
        fe.style.setProperty("inset", "0", "important");
        fe.style.setProperty("top", "0", "important");
        fe.style.setProperty("left", "0", "important");
        fe.style.setProperty("width", "100vw", "important");
        fe.style.setProperty("height", "100vh", "important");
        fe.style.setProperty("max-width", "none", "important");
        fe.style.setProperty("max-height", "none", "important");
        fe.style.setProperty("margin", "0", "important");
        fe.style.setProperty("border", "0", "important");
        fe.style.setProperty("border-radius", "0", "important");
        fe.style.setProperty("z-index", "999999", "important");
        fe.style.setProperty("background", theme === "dark" ? "#3b3f44" : "#ffffff", "important");
        frameOverlay = true;
      }
      return true;
    }
    if (frameOverlay) {
      if (savedFrameStyle === null) fe.removeAttribute("style"); else fe.setAttribute("style", savedFrameStyle);
      if (pdoc.documentElement) {
        if (savedParentOverflow) pdoc.documentElement.style.overflow = savedParentOverflow;
        else pdoc.documentElement.style.removeProperty("overflow");
      }
      if (parentKeyHandler && pdoc.removeEventListener) { pdoc.removeEventListener("keydown", parentKeyHandler); parentKeyHandler = null; }
      if (frameBackdrop && frameBackdrop.parentNode) frameBackdrop.parentNode.removeChild(frameBackdrop);
      frameBackdrop = null; savedFrameStyle = null; savedParentOverflow = null; frameOverlay = false;
    }
    return true;
  } catch (e) { return false; }
}
function enterFsState() {
  fsCollapsed = false;
  if (!isFs) { isFs = true; $("app").classList.toggle("fs", true); }
  $("fs").textContent = "Exit fullscreen";
}
function exitFsState() {
  fsCollapsed = false;
  setFrameOverlay(false);
  if (document.fullscreenElement && document.exitFullscreen) { try { Promise.resolve(document.exitFullscreen()).catch(function () {}); } catch (err) {} }
  if (isFs) { isFs = false; $("app").classList.toggle("fs", false); }
  $("app").classList.remove("fs-land", "fs-collapsed");
  if ($("fs-collapse")) $("fs-collapse").hidden = true;
  if ($("fs-mini")) $("fs-mini").hidden = true;
  $("fs").textContent = "Fullscreen";
  refitAfterModeChange();
}
function toggleFullscreen() {
  if (isFs || frameOverlay || document.fullscreenElement) { exitFsState(); return; }
  var root = document.documentElement;
  enterFsState();
  if (root && root.requestFullscreen) {
    try {
      Promise.resolve(root.requestFullscreen()).then(
        function () { refitAfterModeChange(); },
        function () {
          if (inIframe()) {
            if (!setFrameOverlay(true)) $("info").textContent = "The host page blocked fullscreen; use Enlarge in the app or download the HTML file.";
          }
          refitAfterModeChange();
        }
      );
    } catch (err) {
      if (inIframe()) setFrameOverlay(true);
      refitAfterModeChange();
    }
  } else {
    if (inIframe()) setFrameOverlay(true);
    refitAfterModeChange();
  }
}
$("fs").addEventListener("click", toggleFullscreen);
if ($("fs-exit")) $("fs-exit").addEventListener("click", exitFsState);
if ($("fs-collapse")) $("fs-collapse").addEventListener("click", function () { fsCollapsed = true; refitAfterModeChange(); });
if ($("fs-expand")) $("fs-expand").addEventListener("click", function () { fsCollapsed = false; refitAfterModeChange(); });
if ($("fs-zin")) $("fs-zin").addEventListener("click", function () { $("zin").click(); });
if ($("fs-zout")) $("fs-zout").addEventListener("click", function () { $("zout").click(); });
if ($("fs-zreset")) $("fs-zreset").addEventListener("click", function () { $("zreset").click(); });
if ($("about")) $("about").addEventListener("toggle", scheduleRefit);
if (document.addEventListener) {
  document.addEventListener("fullscreenchange", function () {
    if (!document.fullscreenElement && !frameOverlay && isFs) exitFsState();
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      if (frameOverlay || (isFs && !document.fullscreenElement)) { exitFsState(); return; }
      if (st.sel !== null) { st.sel = null; draw(); }
    }
  });
}
if (window.addEventListener) {
  window.addEventListener("pagehide", function () { setFrameOverlay(false); });
  window.addEventListener("beforeprint", function () { view = { x: 0, y: 0, w: 0 }; layout(); draw(); });
}
var lastW = 0, lastVH = 0;
function onResize() {
  var res = fitFigure();
  var w = Math.round(svg.getBoundingClientRect().width || (res && res.side) || 0);
  var vhNow = Math.round(viewportHeight());
  if (w !== lastW || vhNow !== lastVH) { lastW = w; lastVH = vhNow; view = { x: 0, y: 0, w: 0 }; layout(); draw(); }
}
window.addEventListener("resize", onResize);
/* an embedded host that resizes its own viewport is followed too */
try { if (window.parent && window.parent !== window && window.parent.addEventListener) window.parent.addEventListener("resize", onResize); } catch (e) {}

layout();
if (P.length) focusSlot(P[0]);
window.__explorer = {
  state: function () { return st; }, nodes: N, parcels: P, edges: E, draw: draw, layout: layout,
  view: function () { return view; }, select: function (k) { st.sel = k; draw(); }, hover: function (k) { st.hov = k; draw(); },
  labelMode: function () { return st.labelMode; }, labelFor: labelFor,
  zones: function () { return zoneGroups.map(function (g) { return { stem: g.stem, members: g.members.map(function (p) { return p.n.id; }), numbers: g.numEntries.map(function (e) { return { id: e.p.n.id, parcel: e.text, shown: e.shown, display: e.el.style.display }; }) }; }); },
  info: function () { return $("info").textContent; }, fit: function () { return fitFigure(); },
  chrome: function () { return chromeHeight(); }, theme: function () { return theme; },
  zoomBounds: function () { return { minW: zoomBounds.minW, maxW: zoomBounds.maxW, W: W, contentBox: contentBox }; },
  radii: function () { return { W: W, rLobeBase: R.rLobeBase, tierStep: tierStepNow, rS1: R.rS1, rS0: R.rS0, rGL: R.rGL, rE: R.rE, band: R.band, fsNode: R.fsNode, maxChars: R.maxChars, lobes: lobePlanNow.map(function (i) { return { text: i.text, tier: i.tier, r: Math.round(i.r), f: +i.f.toFixed(1), c: +i.c.toFixed(1) }; }) }; }
};
draw();
})();
</script>
</body>
</html>
"""


def _safe_json(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return (
        text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_explorer_html(
    data: Any, *, label_size: float = 11.0, notes: Sequence[str] | None = None,
    label_mode: str = "compact",
) -> str:
    """Return one offline HTML document with the circular connectogram for ``data``."""
    payload = explorer_payload(data, label_size=label_size, label_mode=label_mode)
    for extra in notes or ():
        payload["notes"].append(str(extra))
    return _TEMPLATE.replace("__DATA__", _safe_json(payload))


#: Cache token of the document template: any change to the rendered document (labels, fit
#: logic, styles) changes this value, so a cached HTML string in a live session is rebuilt.
EXPLORER_VERSION = hashlib.sha256(_TEMPLATE.encode("utf-8")).hexdigest()[:16]
