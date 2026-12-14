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


def _figure_title(data: Any) -> str:
    """Short plain title: where the regions come from and what the lines mean."""
    kind = "Binary connections" if data.matrix_type == "adjacency" else f"p < {data.alpha:g}"
    if data.mode == "native":
        return f"Brainnetome 246 · {kind}"
    if data.mode == "projection":
        return f"Brainnetome 246 (projected) · {kind}"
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
            "Projected onto Brainnetome 246 (approximate): the dominant region is shown per input region; "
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
    """Circle label: the hemisphere is carried by the side of the circle."""
    if hemi in ("L", "R") and label.endswith("_" + hemi):
        return label[:-2]
    return label


def _lobe_rank(lobe: str, seen: dict[str, int]) -> int:
    if lobe in _LOBE_ORDER:
        return _LOBE_ORDER.index(lobe)
    if lobe not in seen:
        seen[lobe] = len(seen)
    return len(_LOBE_ORDER) + seen[lobe]


def _circle_parcels(nodes: list[dict[str, Any]], *, mode: str, atlas: pd.DataFrame | None) -> list[dict[str, Any]]:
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
        rows = [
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
        for side in ("R", "L"):
            side_rows = [row for row in rows if row["hemi"] == side]
            side_rows.sort(key=lambda row: (_lobe_rank(row["lobe"], seen_lobes), row["roi_id"]))
            for row in side_rows:
                attached = by_atlas.get(row["roi_id"], [])
                if not attached:
                    parcels.append(
                        {
                            "kind": "atlas", "node": None, "side": side, "w": 1.0,
                            "id": str(row["roi_id"]), "label": _short_label(row["name"], side),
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
                            "id": node["id"], "label": node["label"], "full": node["full"],
                            "hemi": side, "lobe": row["lobe"], "gyrus": row["gyrus"],
                            "gyrus_name": row["gyrus_name"], "net": node["net"] or row["net"],
                            "state": node["state"], "color": node["color"],
                        }
                    )
        for position in loose:
            node = nodes[position]
            parcels.append(
                {
                    "kind": "node", "node": position, "side": "M", "w": 1.0,
                    "id": node["id"], "label": node["label"], "full": node["full"], "hemi": node["hemi"],
                    "lobe": node["lobe"], "gyrus": node["gyrus"], "gyrus_name": node["gyrus_name"],
                    "net": node["net"], "state": node["state"], "color": node["color"],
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
                    "id": node["id"], "label": node["label"], "full": node["full"],
                    "hemi": node["hemi"], "lobe": node["lobe"], "gyrus": node["gyrus"],
                    "gyrus_name": node["gyrus_name"], "net": node["net"], "state": node["state"],
                    "color": node["color"],
                }
            )
    return parcels


def explorer_payload(data: Any, *, label_size: float = 11.0) -> dict[str, Any]:
    """JSON-ready nodes, sectors, edges and notes for the circular connectogram.

    ``nodes`` keeps the matrix order (index 1..n, isolates included, colliding
    projections kept apart); ``parcels`` is the drawing order of the circle.
    """
    from conninfpy.plot.external import preview_external_connectogram

    degree: dict[str, int] = {str(rid): 0 for rid in data.nodes["id"]}
    for row in data.edges.itertuples(index=False):
        degree[str(row.roi_i)] = degree.get(str(row.roi_i), 0) + 1
        degree[str(row.roi_j)] = degree.get(str(row.roi_j), 0) + 1

    records = data.nodes.to_dict("records")
    color_index: dict[str, int] = {}
    nodes: list[dict[str, Any]] = []
    for k, record in enumerate(records):
        rid = _text(record.get("id"))
        label = _text(record.get("label")) or rid
        full = _first(record, "bna_name") or label
        hemisphere = _first(record, "bna_hemisphere", "hemisphere").upper()
        lobe = _first(record, "bna_lobe", "group", "lobe")
        gyrus = _first(record, "bna_gyrus", "gyrus")
        network = _first(record, "bna_yeo7", "network")
        projection = _first(record, "projection_label")
        coverage = record.get("coverage")
        tip_parts = [f"{rid} · {label}"]
        if full != label:
            tip_parts.append(full)
        for extra in (hemisphere, lobe, network, projection):
            if extra:
                tip_parts.append(extra)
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
                "label": _short_label(label, hemisphere) or rid,
                "full": full,
                "hemi": hemisphere if hemisphere in ("L", "R") else "",
                "lobe": lobe,
                "gyrus": gyrus,
                "gyrus_name": "",
                "net": network,
                "proj": projection,
                "degree": int(degree.get(rid, 0)),
                "state": "isolate" if degree.get(rid, 0) == 0 else "connected",
                "color": _color_for(color_key, color_index[color_key]),
                "tip": " · ".join(tip_parts),
            }
        )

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
    parcels = _circle_parcels(nodes, mode=data.mode, atlas=atlas)

    _table, summary = preview_external_connectogram(data)
    notes = [
        f"{summary['n_edges']} selected pair(s) among {summary['n_rois']} region(s); "
        f"{summary['n_isolates']} region(s) have no selected pair.",
        _mode_note(data),
    ]
    if atlas is not None and data.mode in ("native", "projection"):
        drawn = sum(1 for parcel in parcels if parcel["kind"] == "atlas")
        notes.append(
            f"All {len(atlas)} Brainnetome parcels are drawn; {drawn} of them are not part of the input "
            "and are shown as empty atlas sectors."
        )
    if data.mode == "projection":
        placed = int(data.nodes["bna_id"].notna().sum()) if "bna_id" in data.nodes else 0
        note = f"{placed} of {len(data.nodes)} regions placed in Brainnetome"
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
:root {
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
body.light {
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
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); }
body { font: 15px/1.35 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
#app { max-width: 1900px; margin: 0 auto; padding: 8px 12px 14px; box-sizing: border-box; }
#app.fs { position: fixed; inset: 0; z-index: 9; max-width: none; overflow: auto; background: var(--bg); }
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
#cog .glabel { fill: var(--gyrus-ink); }
#cog .llabel { fill: var(--lobe-ink); font-weight: 700; }
/* a group label that would collide stays readable on hover instead of overlapping */
#cog .glabel.suppressed, #cog .llabel.suppressed { fill-opacity: 0; pointer-events: all; }
details#about { margin-top: 6px; font-size: .8rem; color: var(--muted); }
details#about ul { margin: 4px 0 0; padding-left: 18px; }
@media print {
  /* the page canvas follows color-scheme when background graphics are off: force the light one */
  :root, html { color-scheme: only light !important; background: #ffffff !important; }
  @page { margin: 10mm; background: #ffffff; }
  body, body.light {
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
  #app, #app.fs { position: static; max-width: none; padding: 0 !important; overflow: visible; background: #ffffff; }
  #controls, #info, details#about { display: none !important; }
  #figure { break-inside: avoid; page-break-inside: avoid; background: #ffffff; width: auto !important; height: auto !important; max-width: 100% !important; }
  #cog { width: 100%; height: auto; max-height: 92vh; }
}
</style>
</head>
<body>
<div id="app">
<h1 id="title"></h1>
<div id="subtitle"></div>
<div id="controls">
<label>Search <input type="search" id="q" placeholder="Name or ID" aria-label="Search regions"></label>
<label>Hemisphere <select id="f-hemi"></select></label>
<label>Lobe <select id="f-lobe"></select></label>
<label>Network <select id="f-net"></select></label>
<label>Theme <select id="theme" aria-label="Colour theme"><option value="dark">Dark</option><option value="light">Light</option></select></label>
<label>Label size <input type="range" id="size" min="9" max="20" step="1"></label>
<label><input type="checkbox" id="alllabels"> All labels</label>
<label><input type="checkbox" id="connected"> Connected only</label>
<button type="button" id="zin" aria-label="Zoom in">Zoom +</button>
<button type="button" id="zout" aria-label="Zoom out">Zoom &minus;</button>
<button type="button" id="zreset">Fit circle</button>
<button type="button" id="fs">Fullscreen</button>
<button type="button" id="reset">Clear</button>
</div>
<div id="info" role="status" aria-live="polite"></div>
<div id="legend"></div>
<div id="figure"><svg id="cog" role="group" aria-label="Circular connectogram"></svg></div>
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

var def = { q: "", hemi: "", lobe: "", net: "", size: D.label_size, connected: false, all: false };
var st = { q: "", hemi: "", lobe: "", net: "", size: D.label_size, connected: false, all: false, sel: null, hov: null };
var view = { x: 0, y: 0, w: 0 };
var W = 1200, CX = 600, CY = 600, R = {};
var isFs = false, frameOverlay = false, savedFrameStyle = null, frameBackdrop = null;
var MIN_SIDE = 320, FIT_GAP = 12, APP_PAD = 8, lastChrome = -1;

/* ---- measured fit: viewport minus the chrome that is really rendered ---- */
function rectOf(el) { try { return el && el.getBoundingClientRect ? el.getBoundingClientRect() : null; } catch (e) { return null; } }
function num(v) { return typeof v === "number" && isFinite(v) ? v : 0; }
/* parent viewport when embedded, own viewport when standalone or fullscreen */
function viewportHeight() {
  if (isFs || frameOverlay || document.fullscreenElement) {
    return num(window.innerHeight) || num(document.documentElement.clientHeight);
  }
  var h = 0;
  try { if (window.top && window.top !== window) h = num(window.top.innerHeight); } catch (e) { h = 0; }
  if (!h) { try { if (window.parent && window.parent !== window) h = num(window.parent.innerHeight); } catch (e2) { h = 0; } }
  if (!h) h = num(window.innerHeight) || num(document.documentElement.clientHeight);
  return h;
}
function hostInset() {
  /* height of the host's own top bar that covers the frame when the frame sits at the top of the viewport */
  try {
    var pw = window.parent, pdoc = pw && pw !== window ? pw.document : null;
    if (!pdoc || !pdoc.querySelectorAll || !pw.getComputedStyle) return 0;
    var fe = window.frameElement, inset = 0;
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
      if (r.top <= 1 && r.bottom > 1 && r.bottom < pw.innerHeight * 0.5) inset = Math.max(inset, r.bottom);
    }
    return inset;
  } catch (e) { return 0; }
}
function canResizeFrame() {
  if (frameOverlay) return false;
  try { return Boolean(window.frameElement && window.frameElement.style); } catch (e) { return false; }
}
/* the host frame follows the content so nothing is clipped inside it */
function syncFrameHeight(px) {
  try {
    var fe = window.frameElement;
    if (!fe || !fe.style || frameOverlay) return;
    var want = Math.round(px) + "px";
    if (fe.style.getPropertyValue && fe.style.getPropertyValue("height") === want) return;
    fe.style.setProperty("height", want, "important");
  } catch (e) {}
}
/* real rendered chrome above and below the circle (wrapping included), never an estimate */
function chromeHeight() {
  var ar = rectOf($("app")), fr = rectOf($("figure"));
  if (!ar || !fr) return -1;
  return Math.max(0, num(fr.top) - num(ar.top)) + Math.max(0, num(ar.bottom) - num(fr.bottom));
}
function fitFigure() {
  var app = $("app"), fig = $("figure");
  var ar = rectOf(app), fr = rectOf(fig);
  if (!ar || !fr || !fig || !fig.style) return null;
  /* keep the toolbar below a host top bar even when the frame itself starts at the top of the viewport */
  var inset = (isFs || frameOverlay || document.fullscreenElement) ? 0 : hostInset();
  try { app.style.paddingTop = (APP_PAD + inset) + "px"; } catch (e) {}
  ar = rectOf(app); fr = rectOf(fig);
  var chrome = chromeHeight();
  if (chrome < 0) return null;
  var pad = 0;
  try {
    var cs = window.getComputedStyle ? window.getComputedStyle(app) : null;
    if (cs) pad = num(parseFloat(cs.paddingLeft)) + num(parseFloat(cs.paddingRight));
  } catch (e) { pad = 0; }
  var availW = num(app.clientWidth) || num(ar.width);
  availW = Math.max(0, availW - pad - 2 * FIT_GAP);
  var vh = viewportHeight();
  var bound = vh ? vh - chrome - FIT_GAP : 0;
  var own = num(window.innerHeight) || num(document.documentElement.clientHeight);
  /* a frame we cannot resize stays the bound, so the circle is never cut off inside it */
  if (own && !canResizeFrame() && !isFs && !document.fullscreenElement) bound = Math.min(bound || own, own);
  var side = Math.min(availW || MIN_SIDE, bound || availW || MIN_SIDE);
  side = Math.max(MIN_SIDE, Math.round(side));
  fig.style.width = side + "px";
  fig.style.height = side + "px";
  if (canResizeFrame()) syncFrameHeight(chrome + side + FIT_GAP);
  lastChrome = chrome;
  return { side: side, chrome: chrome, availW: availW, vh: vh, inset: inset };
}
function scheduleRefit() {
  if (scheduleRefit.pending) return;
  scheduleRefit.pending = true;
  var run = function () {
    scheduleRefit.pending = false;
    try { fitFigure(); view = { x: 0, y: 0, w: 0 }; layout(); draw(); } catch (e) {}
  };
  if (typeof setTimeout === "function") setTimeout(run, 0);
}

N.forEach(function (n, k) { n.k = k; n.adj = {}; });
E.forEach(function (e) { N[e[0]].adj[e[1]] = true; N[e[1]].adj[e[0]] = true; });
var nodeParcel = {};
P.forEach(function (p, k) { p.k = k; if (p.node !== null) { nodeParcel[p.node] = p; p.n = N[p.node]; } });

function searchHit(n) { return !st.q || (n.id + " " + n.label + " " + n.full + " " + n.proj).toLowerCase().indexOf(st.q.toLowerCase()) >= 0; }
function match(n) {
  if (st.hemi && n.hemi !== st.hemi) return false;
  if (st.lobe && n.lobe !== st.lobe) return false;
  if (st.net && n.net !== st.net) return false;
  if (st.connected && n.degree === 0) return false;
  return searchHit(n);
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
  var maxChars = 0;
  P.forEach(function (p) { if (p.label.length > maxChars) maxChars = p.label.length; });
  var fs = Math.max(9, Math.min(20, st.size));
  var rOut = W / 2 - 12;
  var band = Math.max(26, Math.min(Math.round(rOut * 0.26), Math.round(maxChars * fs * 0.56) + 10));
  R = { fs: fs, rLobe: rOut - 2, rS1: rOut - 22 - band, rLabel: rOut - 20 - band };
  R.tS = Math.max(14, Math.min(34, Math.round(rOut * 0.045)));
  R.rS0 = R.rS1 - R.tS;
  var hasGyrus = P.some(function (p) { return p.gyrus; });
  R.hasGyrus = hasGyrus;
  R.rG1 = R.rS0 - 4; R.rG0 = R.rG1 - 6; R.rGL = R.rG0 - 4;
  R.rE = hasGyrus ? R.rG0 - 3 : R.rS0 - 2;
  R.maxChars = Math.max(3, Math.floor(band / (fs * 0.56)));

  ["R", "M", "L"].forEach(function (side) {
    var list = sides[side], total = 0, acc = 0;
    list.forEach(function (p) { total += p.w; });
    var a0 = spans[side][0], a1 = spans[side][1];
    list.forEach(function (p) {
      var f0 = acc / total, f1 = (acc + p.w) / total; acc += p.w;
      if (side === "L") { p.t0 = a1 - f1 * (a1 - a0); p.t1 = a1 - f0 * (a1 - a0); }
      else { p.t0 = a0 + f0 * (a1 - a0); p.t1 = a0 + f1 * (a1 - a0); }
      p.tm = (p.t0 + p.t1) / 2;
      p.arc = Math.abs(p.t1 - p.t0) * Math.PI / 180 * R.rS1;
    });
  });

  // Keep the anatomical sectors fixed. Fan out only the input labels on
  // a compact atlas, with short leaders back to their original sectors.
  var fan = D.scaffold && !st.all && N.length <= 80 && R.rS1 * 2 * Math.PI / P.length < 9;
  P.forEach(function (p) { p.labelAngle = p.tm; });
  if (fan) ["L", "R"].forEach(function (side) {
    var inputs = sides[side].filter(function (p) { return p.n; }).sort(function (a,b) { return a.tm - b.tm; });
    var gap = Math.min((fs + 1) * 180 / (Math.PI * (R.rS1 + 16)), sideSpan / Math.max(1, inputs.length));
    var last = spans[side][0] - gap / 2;
    inputs.forEach(function (p) { last = p.labelAngle = Math.max(last + gap, p.tm); });
    last = spans[side][1] + gap / 2;
    inputs.reverse().forEach(function (p) { last = p.labelAngle = Math.min(last - gap, p.labelAngle); });
  });

  svg.textContent = "";
  svg.setAttribute("viewBox", "0 0 " + W + " " + W);
  var gEdges = sv("g", { "class": "edges" });
  svg.appendChild(gEdges);
  E.forEach(function (e) {
    var pa = nodeParcel[e[0]], pb = nodeParcel[e[1]];
    if (!pa || !pb) { e.el = null; return; }
    var a = polar(R.rE, pa.tm), b = polar(R.rE, pb.tm);
    e.el = sv("path", { d: "M" + a[0].toFixed(2) + " " + a[1].toFixed(2) + " Q" + CX + " " + CY + " " + b[0].toFixed(2) + " " + b[1].toFixed(2), "class": "edge" });
    gEdges.appendChild(e.el);
  });

  var gRings = sv("g", { "class": "rings" });
  svg.appendChild(gRings);
  var gSlots = sv("g", { "class": "slots" });
  svg.appendChild(gSlots);

  P.forEach(function (p) {
    var pad = Math.min(0.12, Math.abs(p.t1 - p.t0) * 0.08);
    var lo = Math.min(p.t0, p.t1) + pad, hi = Math.max(p.t0, p.t1) - pad;
    var g = sv("g", { "class": "slot " + p.kind + " " + p.state, tabindex: -1, role: "button" });
    var title = sv("title", {}); title.textContent = p.n ? p.n.tip : (p.id + " \u00b7 " + p.full + " \u00b7 not part of the input"); g.appendChild(title);
    g.setAttribute("aria-label", p.n ? p.n.tip : (p.id + " " + p.full + ", atlas parcel outside the input"));
    var sec = sv("path", { d: wedge(R.rS0, R.rS1, lo, hi), "class": "sec" });
    if (p.kind === "node") sec.setAttribute("fill", p.color);
    g.appendChild(sec);
    var fsSlot = fan && p.n ? fs : Math.min(fs, p.arc / 0.95);
    p.fs = fsSlot;
    var text = p.label.length > R.maxChars ? p.label.slice(0, Math.max(1, R.maxChars - 1)) + "\u2026" : p.label;
    var pt = polar(R.rS1 + (fan && p.n ? 17 : 3), p.labelAngle);
    if (fan && p.n) {
      var from = polar(R.rS1 + 1, p.tm), to = polar(R.rS1 + 15, p.labelAngle);
      g.appendChild(sv("line", { x1: from[0], y1: from[1], x2: to[0], y2: to[1], stroke: "var(--muted)", "stroke-width": 0.8 }));
    }
    var t = sv("text", { x: pt[0].toFixed(2), y: pt[1].toFixed(2), "font-size": Math.max(9, fsSlot).toFixed(1), "class": "lab" });
    if (radialUpright(p.labelAngle)) { t.setAttribute("transform", "rotate(" + (p.labelAngle - 90).toFixed(2) + " " + pt[0].toFixed(2) + " " + pt[1].toFixed(2) + ")"); t.setAttribute("text-anchor", "start"); }
    else { t.setAttribute("transform", "rotate(" + (p.labelAngle + 90).toFixed(2) + " " + pt[0].toFixed(2) + " " + pt[1].toFixed(2) + ")"); t.setAttribute("text-anchor", "end"); }
    t.textContent = text;
    g.appendChild(t);
    g.addEventListener("mouseenter", function () { hover(p); });
    g.addEventListener("mouseleave", function () { hover(null); });
    g.addEventListener("click", function (ev) { ev.stopPropagation(); pin(p); });
    g.addEventListener("keydown", function (ev) { onKey(ev, p); });
    g.addEventListener("focus", function () { if (st.hov === null) { st.hov = p.n ? p.node : null; draw(); } });
    g.addEventListener("blur", function () { if (st.hov !== null) { st.hov = null; draw(); } });
    gSlots.appendChild(g);
    p.g = g; p.t = t;
  });

  function groupBlocks(list, keyOf) {
    var out = [], block = null;
    list.forEach(function (p) {
      var key = keyOf(p);
      if (!block || block.key !== key) { block = { key: key, lobe: p.lobe, gyrus: p.gyrus, list: [] }; out.push(block); }
      block.list.push(p);
    });
    out.forEach(function (b) {
      var first = b.list[0], last = b.list[b.list.length - 1];
      b.t0 = Math.min(first.t0, first.t1); b.t1 = Math.max(last.t0, last.t1); b.tm = (b.t0 + b.t1) / 2;
      b.span = (b.t1 - b.t0) * Math.PI / 180;
    });
    return out;
  }
  var groupLabels = [];
  ["R", "M", "L"].forEach(function (side) {
    var list = sides[side];
    groupBlocks(list, function (p) { return (p.lobe || "") + "\u0000" + (p.gyrus || ""); }).forEach(function (b) {
      if (!R.hasGyrus || !b.gyrus) return;
      var gap = Math.min(0.35, (b.t1 - b.t0) * 0.06);
      gRings.appendChild(sv("path", { d: arc((R.rG1 + R.rG0) / 2, b.t0 + gap, b.t1 - gap), "class": "gyrus", stroke: lobeColor(b.lobe) }));
      if (b.span * R.rGL >= 9) {
        var gp = polar(R.rGL, b.tm);
        var gRot = radialUpright(b.tm) ? b.tm - 90 : b.tm + 90;
        var gt = sv("text", { x: gp[0].toFixed(2), y: gp[1].toFixed(2), "class": "glabel", "font-size": Math.max(9, Math.min(11, b.span * R.rGL / 1.2)).toFixed(1), "text-anchor": radialUpright(b.tm) ? "end" : "start", transform: "rotate(" + gRot.toFixed(2) + " " + gp[0].toFixed(2) + " " + gp[1].toFixed(2) + ")" });
        var gtitle = sv("title", {});
        gt.textContent = b.gyrus;
        gtitle.textContent = b.lobe + " \u00b7 " + b.gyrus; gt.appendChild(gtitle);
        gRings.appendChild(gt);
        groupLabels.push({ el: gt, rank: 0 });
      }
    });
    groupBlocks(list, function (p) { return p.lobe || ""; }).forEach(function (b) {
      if (!b.lobe) return;
      var lp = polar(R.rLobe, b.tm);
      var lt = sv("text", { x: lp[0].toFixed(2), y: lp[1].toFixed(2), "class": "llabel", "font-size": Math.max(12, Math.min(19, fs * 1.45)).toFixed(1), "text-anchor": "middle", transform: "rotate(" + (tangentUpright(b.tm) ? b.tm : b.tm + 180).toFixed(2) + " " + lp[0].toFixed(2) + " " + lp[1].toFixed(2) + ")" });
      var ltitle = sv("title", {});
      lt.textContent = b.lobe + (side === "L" ? " \u00b7 L" : (side === "R" ? " \u00b7 R" : ""));
      ltitle.textContent = b.lobe + (side === "L" ? " \u00b7 left hemisphere" : (side === "R" ? " \u00b7 right hemisphere" : "")); lt.appendChild(ltitle);
      gRings.appendChild(lt);
      groupLabels.push({ el: lt, rank: 1 });
    });
  });
  /* outer lobe labels win; a label that would overlap a placed one is hidden but stays hoverable */
  groupLabels.sort(function (a, b) { return b.rank - a.rank; });
  var placedLabels = [];
  groupLabels.forEach(function (item) {
    var r = rectOf(item.el);
    if (!r || typeof r.right !== "number" || typeof r.bottom !== "number") return;
    var hit = placedLabels.some(function (q) { return !(r.right <= q.left || q.right <= r.left || r.bottom <= q.top || q.bottom <= r.top); });
    if (hit) item.el.setAttribute("class", item.el.getAttribute("class") + " suppressed");
    else placedLabels.push({ left: r.left, top: r.top, right: r.right, bottom: r.bottom });
  });
  if (view.w === 0) { view = { x: 0, y: 0, w: W }; }
  applyView();
}

var LOBE_COLORS = ["#e8c547", "#e07a5f", "#81b29a", "#5ab8ea", "#c98fd6", "#f2a65a", "#8ecae6", "#b5c99a"];
var lobeIndex = {};
function lobeColor(lobe) {
  if (!lobe) return "#9aa3ab";
  if (!(lobe in lobeIndex)) lobeIndex[lobe] = Object.keys(lobeIndex).length;
  return LOBE_COLORS[lobeIndex[lobe] % LOBE_COLORS.length];
}

function applyView() {
  svg.setAttribute("class", view.w < W ? "zoomed" : "");
  $("zout").disabled = view.w >= 2 * W;
  $("zin").disabled = view.w <= W / 4;
  svg.setAttribute("viewBox", view.x.toFixed(2) + " " + view.y.toFixed(2) + " " + view.w.toFixed(2) + " " + view.w.toFixed(2));
}
function zoomBy(factor, cx, cy) {
  var nw = Math.max(W / 4, Math.min(2 * W, view.w * factor));
  var k = nw / view.w;
  var px = (cx - view.x) / view.w, py = (cy - view.y) / view.w;
  view.x = cx - px * nw; view.y = cy - py * nw; view.w = nw;
  if (k !== 1) clampView();
  applyView(); draw();
}
function clampView() {
  if (view.w >= W) {
    view.x = view.y = (W - view.w) / 2;
    return;
  }
  view.x = Math.max(0, Math.min(W - view.w, view.x));
  view.y = Math.max(0, Math.min(W - view.w, view.y));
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
  P.forEach(function (p) {
    var cls = "slot " + p.kind + " " + p.state;
    var on = p.n ? match(p.n) : (!st.q && !st.hemi && !st.lobe && !st.net && !st.connected);
    if (!on) cls += " off";
    var labelled = st.all || p.fs >= 9 || (p.n && p.fs * W / view.w >= 9) || (p.n && (showSearch && searchHit(p.n)));
    if (activeSet) {
      if (p.n && activeSet[p.node]) { cls += p.node === active ? " sel" : " adj"; labelled = true; }
      else { cls += " dim"; labelled = false; }
    }
    if (!labelled) cls += " nolabel";
    p.g.setAttribute("class", cls);
    p.t.style.display = labelled ? "" : "none";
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
    return;
  }
  var n = N[active];
  var parts = [n.id + " \u00b7 " + n.label];
  if (n.full !== n.label) parts.push(n.full);
  parts.push(n.hemi ? (n.hemi === "L" ? "left hemisphere" : "right hemisphere") : "hemisphere unknown");
  if (n.lobe) parts.push(n.lobe);
  if (n.gyrus) parts.push(n.gyrus);
  if (n.net) parts.push(n.net);
  if (n.proj) parts.push("projected: " + n.proj);
  parts.push(n.degree + " pair(s)");
  var list = [];
  E.forEach(function (e) {
    if (e[0] !== active && e[1] !== active) return;
    var other = N[e[0] === active ? e[1] : e[0]];
    var v = e[2] === null ? "" : (D.value_kind === "p" ? " (p=" + e[2].toPrecision(3) + ")" : "");
    list.push([e[2] === null ? 1 : e[2], other.id + " " + other.label + v]);
  });
  list.sort(function (a, b) { return a[0] - b[0]; });
  if (list.length) parts.push("pairs: " + list.slice(0, 12).map(function (x) { return x[1]; }).join(", ") + (list.length > 12 ? ", \u2026" : ""));
  parts.push(st.sel === active ? "pinned" : "hover");
  info.textContent = parts.join(" \u00b7 ");
}

$("title").textContent = D.title;
$("subtitle").textContent = D.subtitle;
D.notes.forEach(function (t) { $("notes").appendChild(el("li", null, t)); });
fill($("f-hemi"), uniq(function (n) { return n.hemi; }), "All");
fill($("f-lobe"), uniq(function (n) { return n.lobe; }), "All");
fill($("f-net"), uniq(function (n) { return n.net; }), "All");
$("size").value = st.size;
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
    if (key === "size" || key === "all") layout();
    draw();
  });
}
bind("q", "q"); bind("f-hemi", "hemi"); bind("f-lobe", "lobe"); bind("f-net", "net"); bind("size", "size"); bind("alllabels", "all", true); bind("connected", "connected", true);
function setTheme(value) {
  document.body.classList.toggle("light", value === "light");
  document.documentElement.style.colorScheme = value === "light" ? "light" : "dark";
}
$("theme").addEventListener("change", function (ev) { setTheme(ev.target.value); });
setTheme("dark");

$("zin").addEventListener("click", function () {
  var pin = st.sel === null ? null : nodeParcel[st.sel];
  var center = pin ? polar(R.rS1, pin.tm) : [view.x + view.w / 2, view.y + view.w / 2];
  zoomBy(1 / 1.2, center[0], center[1]);
});
$("zout").addEventListener("click", function () { zoomBy(1.2, view.x + view.w / 2, view.y + view.w / 2); });
$("zreset").addEventListener("click", function () { view = { x: 0, y: 0, w: W }; applyView(); draw(); });
$("reset").addEventListener("click", function () {
  st = { q: "", hemi: "", lobe: "", net: "", size: def.size, connected: false, all: false, sel: null, hov: null };
  $("q").value = ""; $("f-hemi").value = ""; $("f-lobe").value = ""; $("f-net").value = ""; $("size").value = def.size; $("connected").checked = false; $("alllabels").checked = false;
  view = { x: 0, y: 0, w: W };
  layout(); draw();
});

var drag = null;
svg.addEventListener("pointerdown", function (ev) {
  if (view.w >= W) return;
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
function setFrameOverlay(active) {
  try {
    var fe = window.frameElement;
    var pdoc = window.parent && window.parent.document;
    if (!fe || !fe.style || !pdoc || !pdoc.body) return false;
    if (active) {
      if (!frameOverlay) {
        savedFrameStyle = fe.getAttribute("style");
        frameBackdrop = pdoc.createElement("div");
        frameBackdrop.setAttribute("style", "position:fixed;inset:0;background:rgba(15,23,42,0.55);z-index:999998;");
        frameBackdrop.addEventListener("click", function () { if (frameOverlay) toggleFullscreen(); });
        pdoc.body.appendChild(frameBackdrop);
        fe.style.setProperty("position", "fixed", "important");
        fe.style.setProperty("inset", "16px", "important");
        fe.style.setProperty("width", "calc(100vw - 32px)", "important");
        fe.style.setProperty("height", "calc(100vh - 32px)", "important");
        fe.style.setProperty("max-width", "none", "important");
        fe.style.setProperty("max-height", "none", "important");
        fe.style.setProperty("z-index", "999999", "important");
        fe.style.setProperty("background", "#3b3f44", "important");
        fe.style.setProperty("border-radius", "10px", "important");
        frameOverlay = true;
      }
      return true;
    }
    if (frameOverlay) {
      if (savedFrameStyle === null) fe.removeAttribute("style"); else fe.setAttribute("style", savedFrameStyle);
      if (frameBackdrop && frameBackdrop.parentNode) frameBackdrop.parentNode.removeChild(frameBackdrop);
      frameBackdrop = null; savedFrameStyle = null; frameOverlay = false;
    }
    return true;
  } catch (e) { return false; }
}
function enterFsState() { if (!isFs) { isFs = true; $("app").classList.toggle("fs"); } $("fs").textContent = "Exit fullscreen"; }
function exitFsState() {
  setFrameOverlay(false);
  if (document.fullscreenElement && document.exitFullscreen) { try { Promise.resolve(document.exitFullscreen()).catch(function () {}); } catch (err) {} }
  if (isFs) { isFs = false; $("app").classList.toggle("fs"); }
  $("fs").textContent = "Fullscreen";
  view = { x: 0, y: 0, w: 0 }; layout(); draw();
}
function toggleFullscreen() {
  if (isFs || frameOverlay || document.fullscreenElement) { exitFsState(); return; }
  var root = document.documentElement;
  enterFsState();
  if (root && root.requestFullscreen) {
    try {
      Promise.resolve(root.requestFullscreen()).then(
        function () { view = { x: 0, y: 0, w: 0 }; layout(); draw(); },
        function () { if (inIframe()) { if (!setFrameOverlay(true)) $("info").textContent = "The host page blocked fullscreen; use Expand in the app or download the HTML file."; } view = { x: 0, y: 0, w: 0 }; layout(); draw(); }
      );
    } catch (err) { if (inIframe()) setFrameOverlay(true); }
  } else if (inIframe()) { setFrameOverlay(true); }
  view = { x: 0, y: 0, w: 0 }; layout(); draw();
}
$("fs").addEventListener("click", toggleFullscreen);
if (document.addEventListener) {
  document.addEventListener("fullscreenchange", function () {
    if (!document.fullscreenElement && !frameOverlay && isFs) { isFs = false; $("app").classList.toggle("fs"); $("fs").textContent = "Fullscreen"; view = { x: 0, y: 0, w: 0 }; layout(); draw(); }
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
var lastW = 0;
function onResize() {
  var w = Math.round(svg.getBoundingClientRect().width || 0);
  fitFigure();
  if (w !== lastW) { lastW = w; view = { x: 0, y: 0, w: 0 }; layout(); draw(); }
}
window.addEventListener("resize", onResize);
/* an embedded host that resizes its own viewport is followed too */
try { if (window.parent && window.parent !== window && window.parent.addEventListener) window.parent.addEventListener("resize", onResize); } catch (e) {}

layout();
if (P.length) focusSlot(P[0]);
window.__explorer = {
  state: function () { return st; }, nodes: N, parcels: P, edges: E, draw: draw, layout: layout,
  view: function () { return view; }, select: function (k) { st.sel = k; draw(); }, hover: function (k) { st.hov = k; draw(); },
  info: function () { return $("info").textContent; }, fit: function () { return fitFigure(); },
  chrome: function () { return chromeHeight(); }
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


def build_explorer_html(data: Any, *, label_size: float = 11.0, notes: Sequence[str] | None = None) -> str:
    """Return one offline HTML document with the circular connectogram for ``data``."""
    payload = explorer_payload(data, label_size=label_size)
    for extra in notes or ():
        payload["notes"].append(str(extra))
    return _TEMPLATE.replace("__DATA__", _safe_json(payload))


#: Cache token of the document template: any change to the rendered document (labels, fit
#: logic, styles) changes this value, so a cached HTML string in a live session is rebuilt.
EXPLORER_VERSION = hashlib.sha256(_TEMPLATE.encode("utf-8")).hexdigest()[:16]
