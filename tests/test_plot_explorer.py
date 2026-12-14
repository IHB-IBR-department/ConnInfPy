"""Interactive explorer: payload integrity, offline safety and real interaction."""
import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from conninfpy.plot.explorer import build_explorer_html, explorer_payload
from conninfpy.plot.external import ExternalConnectogram, prepare_external_connectogram


def _example():
    adj = np.array(
        [
            [0, 1, 1, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=float,
    )
    rois = pd.DataFrame(
        {
            "roi_id": ["A", "B", "C", "D"],
            "roi_name": ["Alpha", "Beta", "Gamma", "Delta"],
            "hemisphere": ["L", "R", "L", "R"],
            "group": ["Frontal", "Frontal", "Parietal", "Parietal"],
        }
    )
    return prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois, inference_unit="edge")


def test_payload_keeps_matrix_order_isolates_and_every_pair():
    data = _example()
    payload = explorer_payload(data)
    assert [n["id"] for n in payload["nodes"]] == ["A", "B", "C", "D"]
    assert [n["index"] for n in payload["nodes"]] == [1, 2, 3, 4]
    assert [n["degree"] for n in payload["nodes"]] == [2, 1, 1, 0]  # the isolate is kept
    assert payload["edges"] == [[0, 1, 1.0], [0, 2, 1.0]]
    assert [n["hemi"] for n in payload["nodes"]] == ["L", "R", "L", "R"]
    assert "1 region(s) have no selected pair" in payload["notes"][0]
    assert any("Original regions" in note for note in payload["notes"])


def test_projection_collisions_keep_separate_nodes():
    nodes = pd.DataFrame(
        {
            "id": ["s1", "s2"],
            "label": ["seed 1", "seed 2"],
            "bna_id": [5, 5],
            "bna_name": ["A8m_L", "A8m_L"],
            "bna_hemisphere": ["L", "L"],
            "bna_lobe": ["Frontal", "Frontal"],
            "bna_yeo7": ["Default", "Default"],
            "projection_label": ["A8m_L", "A8m_L"],
            "coverage": [0.9, 0.8],
            "ambiguous": [False, False],
        }
    )
    edges = pd.DataFrame({"roi_i": ["s1"], "roi_j": ["s2"], "adjacency": [1]})
    data = ExternalConnectogram(
        nodes=nodes,
        edges=edges,
        alpha=None,
        p_type="not_applicable",
        inference_unit="edge",
        mode="projection",
        projection_method="sphere approximation",
        matrix_type="adjacency",
    )
    payload = explorer_payload(data)
    assert [n["id"] for n in payload["nodes"]] == ["s1", "s2"]
    assert [n["proj"] for n in payload["nodes"]] == ["A8m_L", "A8m_L"]
    assert payload["edges"] == [[0, 1, 1.0]]
    assert any("approximate" in note for note in payload["notes"])
    assert any("2 of 2 regions placed" in note for note in payload["notes"])


def test_html_is_offline_and_escapes_user_content():
    adj = np.array([[0, 1], [1, 0]], dtype=float)
    hostile = "</script><img src=x onerror=alert(1)> & \"quoted\""
    rois = pd.DataFrame({"roi_id": ["A", "B"], "roi_name": [hostile, "Beta"]})
    data = prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois, inference_unit="edge")
    html = build_explorer_html(data)
    assert "<img" not in html and "</script><img" not in html
    assert html.count("<script") == 2  # the JSON block and the script; nothing injected
    assert "\\u003c/script\\u003e" in html
    assert "onerror" in html and "<img" not in html  # the text survives as data, not as markup
    payload = json.loads(re.search(r'<script type="application/json" id="viz-data">(.*?)</script>', html, re.S).group(1))
    assert payload["nodes"][0]["label"] == hostile
    for pattern in (r'(?:src|href)\s*=\s*["\']https?://', r"@import", r"\bfetch\(", r"XMLHttpRequest", r"cdn\."):
        assert re.search(pattern, html) is None, pattern
    assert "http://www.w3.org/2000/svg" in html  # namespace identifier only, never fetched
    assert "innerHTML" not in html


def test_pvalue_payload_carries_values_and_provenance():
    p = np.array([[1.0, 0.004], [0.004, 1.0]])
    rois = pd.DataFrame({"roi_id": ["A", "B"], "roi_name": ["Alpha", "Beta"]})
    data = prepare_external_connectogram(
        p, rois=rois, alpha=0.05, p_type="adjusted", inference_unit="edge", correction="NBS FWE",
        provenance={"source": "Analyze", "contrast": "c1"},
    )
    payload = explorer_payload(data)
    assert payload["value_kind"] == "p"
    assert payload["edges"] == [[0, 1, 0.004]]
    assert payload["title"] == "Original regions · p < 0.05"
    assert payload["subtitle"] == "adjusted p-values · inference unit: edge · correction: NBS FWE"
    assert any(note.startswith("Source: Analyze") for note in payload["notes"])


_NODE_DRIVER = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script type="application\/json" id="viz-data">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
function El(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.listeners = {}; this.style = {}; this._text = ''; this.toggles = []; this.classes = []; const self = this; this.classList = { toggle: (c, on) => { self.toggles.push(c); if (on) { if (self.classes.indexOf(c) < 0) self.classes.push(c); } else { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); } }, add: (c) => self.classes.push(c), remove: (c) => { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); } }; }
Object.defineProperty(El.prototype, 'textContent', { get() { return this._text; }, set(v) { this._text = String(v); this.children = []; } });
El.prototype.appendChild = function (c) { this.children.push(c); return c; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; };
El.prototype.addEventListener = function (t, f) { this.listeners[t] = f; };
El.prototype.getBoundingClientRect = function () { return { width: 1000, height: 1000, left: 0, top: 0 }; };
const byId = {};
['title', 'subtitle', 'q', 'f-hemi', 'f-lobe', 'f-net', 'theme', 'size', 'connected', 'alllabels', 'zin', 'zout', 'zreset', 'fs', 'reset', 'info', 'legend', 'cog', 'notes', 'app', 'viz-data']
  .forEach((id) => { byId[id] = new El('div'); });
byId['viz-data']._text = data;
const docListeners = {};
global.document = { getElementById: (id) => byId[id], createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; }, body: new El('body'), documentElement: new El('html'), fullscreenElement: null, addEventListener: (t, f) => { docListeners[t] = f; } };
global.window = { addEventListener: function () {} };
eval(js);
const X = window.__explorer, N = X.nodes, E = X.edges, P = X.parcels, out = {};
out.info0 = byId['info'].textContent;
out.title = byId['title'].textContent;
out.subtitle = byId['subtitle'].textContent;
out.viewBox = byId['cog'].getAttribute('viewBox');
out.parcelCount = P.length;
out.sides = P.map((p) => p.side);
out.labels = P.map((p) => p.t.textContent);
out.labelTransforms = P.map((p) => p.t.getAttribute('transform'));
out.legend = byId['legend'].children.map((c) => c.children.map((x) => x._text || x.textContent).join(''));
out.theme0 = document.body.classes.slice();
// hover through the real listeners of the first sector
P[0].g.listeners.mouseenter();
out.hover = { info: byId['info'].textContent, cls: P[0].g.getAttribute('class'), edges: E.map((e) => e.el.getAttribute('class')), other: P[1].g.getAttribute('class') };
P[0].g.listeners.mouseleave();
out.afterMouseout = { info: byId['info'].textContent, cls: P[0].g.getAttribute('class') };
// pin with a click, release with Escape
P[0].g.listeners.click({ stopPropagation: function () {} });
out.pinned = { info: byId['info'].textContent, cls: P[0].g.getAttribute('class') };
docListeners.keydown({ key: 'Escape' });
out.afterEscape = { sel: X.state().sel, cls: P[0].g.getAttribute('class') };
byId['q'].value = 'GAM'; byId['q'].listeners.input({ target: byId['q'] });
out.search = { info: byId['info'].textContent, hit: P[2].g.getAttribute('class'), other: P[0].g.getAttribute('class') };
byId['reset'].listeners.click();
out.afterReset = { info: byId['info'].textContent, q: byId['q'].value };
byId['connected'].checked = true; byId['connected'].listeners.change({ target: byId['connected'] });
out.connectedOnly = byId['info'].textContent;
byId['connected'].checked = false; byId['connected'].listeners.change({ target: byId['connected'] });
byId['f-hemi'].value = 'L'; byId['f-hemi'].listeners.input({ target: byId['f-hemi'] });
out.hemi = byId['info'].textContent;
byId['reset'].listeners.click();
byId['theme'].value = 'light'; byId['theme'].listeners.change({ target: byId['theme'] });
out.themeLight = document.body.classes.slice();
byId['theme'].value = 'dark'; byId['theme'].listeners.change({ target: byId['theme'] });
out.themeDark = document.body.classes.slice();
out.wheelCaptured = Boolean(byId.cog.listeners.wheel);
byId.cog.listeners.pointerdown({clientX: 10, clientY: 10});
out.fitClass = byId.cog.getAttribute('class');
out.canShrink = !byId.zout.disabled;
byId.zout.listeners.click();
out.smaller = {...X.view()};
for (let i=0; i<30; ++i) byId.zout.listeners.click();
out.smallest = {...X.view()};
out.atMinimum = byId.zout.disabled;
byId.zin.listeners.click();
out.growing = {...X.view()};
byId.zreset.listeners.click();
out.fitFromSmall = {...X.view()};
byId['zin'].listeners.click();
out.zoomed = {...X.view()};
for (let i=0; i<30; ++i) byId.zin.listeners.click();
out.limit = {...X.view()};
byId['zreset'].listeners.click();
out.afterZoomReset = {...X.view()};
byId['size'].value = 20; byId['size'].listeners.input({ target: byId['size'] });
out.fontSize = P[0].t.getAttribute('font-size');
byId['fs'].listeners.click();
out.fullscreen = byId['app'].toggles;
out.nodeCount = N.length; out.edgeCount = E.length;
out.notes = byId['notes'].children.map((c) => c.textContent);
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_standalone_document_interacts_in_a_real_javascript_engine(tmp_path):
    data = _example()
    html_path = tmp_path / "explorer.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8")
    driver = tmp_path / "driver.js"
    driver.write_text(_NODE_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)

    assert out["nodeCount"] == 4 and out["edgeCount"] == 2
    assert out["title"] == "Original regions · Binary connections"
    assert out["subtitle"] == "Presence only · inference unit: edge · correction: unknown"
    assert "4 of 4 regions shown · 2 of 2 pairs shown" in out["info0"]
    assert out["info0"].startswith("Hover a sector")
    # one circle, both hemispheres on it, no side list
    assert out["parcelCount"] == 4
    assert out["sides"] == ["R", "R", "L", "L"]
    assert out["labels"] == ["Beta", "Delta", "Alpha", "Gamma"]  # right side first, left mirrored
    assert out["viewBox"].startswith("0.00 0.00 1000.00 1000.00")
    assert len(out["legend"]) == 3  # pairs, connected regions, isolates; no atlas scaffold here
    assert out["theme0"] == []

    hover = out["hover"]
    assert hover["info"].startswith("B · Beta · right hemisphere · Frontal · 1 pair(s)")
    assert "B A" in hover["info"] or "A Alpha" in hover["info"]
    assert "sel" in hover["cls"] and hover["edges"] == ["edge hit", "edge dim"]
    assert "dim" in out["hover"]["other"] and "sel" not in out["hover"]["other"]
    assert "hover" in hover["info"]
    assert out["afterMouseout"]["info"].startswith("Hover a sector")
    assert "sel" not in out["afterMouseout"]["cls"]

    assert "pinned" in out["pinned"]["info"]
    assert out["afterEscape"]["sel"] is None and "sel" not in out["afterEscape"]["cls"]

    assert "1 of 4 regions shown · 0 of 2 pairs shown" in out["search"]["info"]
    assert "off" in out["search"]["other"]
    assert "4 of 4 regions shown · 2 of 2 pairs shown" in out["afterReset"]["info"]
    assert out["afterReset"]["q"] == ""
    assert "3 of 4 regions shown · 2 of 2 pairs shown" in out["connectedOnly"]
    assert "2 of 4 regions shown · 1 of 2 pairs shown" in out["hemi"]
    assert out["themeLight"] == ["light"] and out["themeDark"] == []
    assert not out["wheelCaptured"] and out["fitClass"] == ""
    assert out["canShrink"] and out["smaller"] == {"x": -100, "y": -100, "w": 1200}
    assert out["atMinimum"] and out["smallest"] == {"x": -500, "y": -500, "w": 2000}
    assert 1000 < out["growing"]["w"] < 2000
    assert out["fitFromSmall"] == {"x": 0, "y": 0, "w": 1000}
    assert out["limit"]["w"] == 250
    assert out["zoomed"]["w"] < 1000 and out["afterZoomReset"]["w"] == 1000
    assert out["fontSize"] == "20.0"
    assert out["fullscreen"] == ["fs"]
    assert any("2 selected pair(s) among 4 region(s)" in note for note in out["notes"])


_IFRAME_DRIVER = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script type="application\/json" id="viz-data">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
function StyleMap() { this._props = {}; }
StyleMap.prototype.setProperty = function (k, v, p) { this._props[k] = [v, p || '']; this[k] = v; };
function El(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.listeners = {}; this.style = new StyleMap(); this._text = ''; this.toggles = []; this.classes = []; const self = this; this.classList = { toggle: (c, on) => { self.toggles.push(c); if (on) self.classes.push(c); }, add: (c) => self.classes.push(c), remove: (c) => {} }; this.parentNode = null; }
Object.defineProperty(El.prototype, 'textContent', { get() { return this._text; }, set(v) { this._text = String(v); this.children = []; } });
El.prototype.appendChild = function (c) { c.parentNode = this; this.children.push(c); return c; };
El.prototype.removeChild = function (c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = null; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; };
El.prototype.removeAttribute = function (k) { delete this.attrs[k]; };
El.prototype.addEventListener = function (t, f) { this.listeners[t] = f; };
El.prototype.getBoundingClientRect = function () { return { width: 460, height: 460, left: 0, top: 0 }; };
const byId = {};
['title', 'subtitle', 'q', 'f-hemi', 'f-lobe', 'f-net', 'theme', 'size', 'connected', 'alllabels', 'zin', 'zout', 'zreset', 'fs', 'reset', 'info', 'legend', 'cog', 'notes', 'app', 'viz-data']
  .forEach((id) => { byId[id] = new El('div'); });
byId['viz-data']._text = data;
const docListeners = {};
const docEl = new El('html');
docEl.requestFullscreen = function () { return Promise.reject(new TypeError('Permissions check failed')); };
const frameEl = new El('iframe');
frameEl.setAttribute('style', 'width: 100%; height: 600px;');
const parentBody = new El('body');
global.document = {
  getElementById: (id) => byId[id],
  createElement: (t) => new El(t),
  createElementNS: (ns, t) => new El(t),
  createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; },
  addEventListener: (t, f) => { docListeners[t] = f; },
  body: new El('body'),
  fullscreenElement: null,
  documentElement: docEl,
};
global.window = {
  self: {},
  top: { other: true },
  frameElement: frameEl,
  parent: { document: { body: parentBody, createElement: (t) => new El(t) } },
  addEventListener: function () {},
};
eval(js);
(async () => {
  const out = {};
  out.compactViewBox = byId['cog'].getAttribute('viewBox');
  byId['fs'].listeners.click();
  await new Promise((r) => setTimeout(r, 20));
  out.afterOpen = {
    fsText: byId['fs'].textContent,
    pos: frameEl.style._props.position,
    w: frameEl.style._props.width,
    h: frameEl.style._props.height,
    backdropCount: parentBody.children.length,
    toggles: byId['app'].toggles.slice(),
  };
  docListeners.keydown({ key: 'Escape' });
  out.afterEsc = {
    fsText: byId['fs'].textContent,
    restoredStyle: frameEl.getAttribute('style'),
    backdropCount: parentBody.children.length,
    toggles: byId['app'].toggles.slice(),
  };
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_iframe_fullscreen_fallback_and_narrow_layout_in_javascript_engine(tmp_path):
    data = _example()
    html_path = tmp_path / "explorer.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8")
    driver = tmp_path / "iframe_driver.js"
    driver.write_text(_IFRAME_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["compactViewBox"].startswith("0.00 0.00 640.00 640.00")  # never below the readable minimum
    assert out["afterOpen"]["fsText"] == "Exit fullscreen"
    assert out["afterOpen"]["pos"] == ["fixed", "important"]
    assert out["afterOpen"]["w"] == ["calc(100vw - 32px)", "important"]
    assert out["afterOpen"]["h"] == ["calc(100vh - 32px)", "important"]
    assert out["afterOpen"]["backdropCount"] == 1
    assert out["afterOpen"]["toggles"] == ["fs"]
    assert out["afterEsc"]["fsText"] == "Fullscreen"
    assert out["afterEsc"]["restoredStyle"] == "width: 100%; height: 600px;"
    assert out["afterEsc"]["backdropCount"] == 0
    assert out["afterEsc"]["toggles"] == ["fs", "fs"]


def test_native_payload_draws_the_full_scaffold_and_marks_states():
    from conninfpy.atlas import AtlasInfo
    from conninfpy.atlas.resources import atlas_resource_available

    if not (atlas_resource_available("bna246.csv") and atlas_resource_available("bna246_hierarchy.csv")):
        pytest.skip("Brainnetome atlas cache is not available")
    ids = [1, 2, 3, 200]
    adj = np.zeros((4, 4))
    adj[0, 1] = adj[1, 0] = 1.0
    data = prepare_external_connectogram(
        adj, matrix_type="adjacency", roi_ids=[str(i) for i in ids], atlas=AtlasInfo.bna_246(),
        inference_unit="edge",
    )
    payload = explorer_payload(data)
    assert payload["scaffold"] is True
    parcels = payload["parcels"]
    assert len(parcels) == 246  # every Brainnetome parcel, input or not
    node_parcels = [p for p in parcels if p["kind"] == "node"]
    assert sorted(p["id"] for p in node_parcels) == sorted(str(i) for i in ids)
    assert {p["state"] for p in node_parcels} == {"connected", "isolate"}
    assert sum(1 for p in parcels if p["kind"] == "atlas") == 242
    assert all(p["state"] == "atlas" for p in parcels if p["kind"] == "atlas")
    assert {p["side"] for p in parcels} == {"L", "R"}
    assert any("246 Brainnetome parcels are drawn" in note for note in payload["notes"])
    # both hemispheres on one circle, anatomical order inside a hemisphere
    right = [p for p in parcels if p["side"] == "R"]
    lobes = [p["lobe"] for p in right]
    assert lobes[0] == "Frontal" and lobes[-1] == "Subcortical"
    assert lobes == sorted(lobes, key=lambda lobe: ["Frontal", "Insular", "Limbic", "Temporal", "Parietal", "Occipital", "Subcortical"].index(lobe))


def test_projection_collision_splits_one_atlas_parcel_between_its_regions():
    nodes = pd.DataFrame(
        {
            "id": ["s1", "s2"],
            "label": ["seed 1", "seed 2"],
            "bna_id": [5, 5],
            "bna_name": ["A8m_L", "A8m_L"],
            "bna_hemisphere": ["L", "L"],
            "bna_lobe": ["Frontal", "Frontal"],
            "bna_yeo7": ["Default", "Default"],
            "projection_label": ["A8m_L", "A8m_L"],
            "coverage": [0.9, 0.8],
            "ambiguous": [False, False],
        }
    )
    edges = pd.DataFrame({"roi_i": ["s1"], "roi_j": ["s2"], "adjacency": [1]})
    data = ExternalConnectogram(
        nodes=nodes, edges=edges, alpha=None, p_type="not_applicable", inference_unit="edge",
        mode="projection", projection_method="sphere approximation", matrix_type="adjacency",
    )
    payload = explorer_payload(data)
    # no atlas table on this object: no scaffold and no forced Brainnetome mapping
    assert payload["scaffold"] is False
    assert [p["kind"] for p in payload["parcels"]] == ["node", "node"]
    assert [p["id"] for p in payload["parcels"]] == ["s1", "s2"]  # both keep their own sector
    assert all(p["w"] == 1.0 for p in payload["parcels"])
