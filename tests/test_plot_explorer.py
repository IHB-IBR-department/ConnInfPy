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
out.themeName = X.theme();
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
// ASCII only: the output is re-encoded on some Windows consoles.
console.log(JSON.stringify(out).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_standalone_document_interacts_in_a_real_javascript_engine(tmp_path):
    data = _example()
    html_path = tmp_path / "explorer.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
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
    # the document opens on the light (white) palette; dark is opt-in and only toggles the class
    assert out["themeName"] == "light" and out["theme0"] == []
    assert out["themeLight"] == [] and out["themeDark"] == ["dark"]
    assert not out["wheelCaptured"] and out["fitClass"] == ""
    assert out["canShrink"] and 1000 < out["smaller"]["w"] <= 1050
    assert out["atMinimum"] and abs(out["smallest"]["w"] - 1050) < 1e-6
    assert abs(out["smallest"]["x"] - (-25)) < 1e-6 and abs(out["smallest"]["y"] - (-25)) < 1e-6
    assert 1000 <= out["growing"]["w"] < 1050
    assert out["fitFromSmall"] == {"x": 0, "y": 0, "w": 1000}
    assert 1000 / 1.05 - 0.5 <= out["limit"]["w"] < 1000  # tight ~+-5% zoom bound, never deep-zooms to edges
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
  // ASCII only: the output is re-encoded on some Windows consoles.
  console.log(JSON.stringify(out).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_iframe_fullscreen_fallback_and_narrow_layout_in_javascript_engine(tmp_path):
    data = _example()
    html_path = tmp_path / "explorer.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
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
    assert out["afterOpen"]["w"] == ["100vw", "important"]
    assert out["afterOpen"]["h"] == ["100vh", "important"]
    assert out["afterOpen"]["backdropCount"] == 1
    assert out["afterOpen"]["toggles"] == ["fs"]
    assert out["afterEsc"]["fsText"] == "Fullscreen"
    assert out["afterEsc"]["restoredStyle"] == "width: 100%; height: 600px;"
    assert out["afterEsc"]["backdropCount"] == 0
    assert out["afterEsc"]["toggles"] == ["fs", "fs"]


def test_document_is_light_by_default_and_keeps_a_dark_toggle():
    html = build_explorer_html(_example())
    assert ":root {" in html and "color-scheme: light;" in html.split("body.dark {")[0]
    assert "body.dark {" in html  # the dark palette stays available
    assert 'setTheme("light");' in html and 'setTheme("dark");' not in html
    assert '<option value="light">Light</option><option value="dark">Dark</option>' in html
    assert "color-scheme: only light" in html  # printing is always white
    # every lobe name is placed and staggered, never hidden
    assert "suppressed" not in html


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


def test_native_compact_labels_custom_preservation_and_tight_slider_in_js(tmp_path):
    from conninfpy.atlas import AtlasInfo
    from conninfpy.atlas.resources import atlas_resource_available

    # Custom non-BNA names ending in _L/_R must never be shortened
    custom_rois = pd.DataFrame(
        {
            "roi_id": ["c1", "c2", "c3"],
            "roi_name": ["SeedOne_L", "SeedTwo_R", "SeedThree_L"],
            "hemisphere": ["L", "R", "L"],
            "group": ["NetA", "NetA", "NetB"],
        }
    )
    custom_adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    custom_data = prepare_external_connectogram(custom_adj, matrix_type="adjacency", rois=custom_rois, inference_unit="edge")
    custom_payload = explorer_payload(custom_data)
    assert [p["label"] for p in custom_payload["parcels"]] == ["SeedTwo_R", "SeedOne_L", "SeedThree_L"]

    if not (atlas_resource_available("bna246.csv") and atlas_resource_available("bna246_hierarchy.csv")):
        pytest.skip("Brainnetome atlas cache is not available")
    if shutil.which("node") is None:
        pytest.skip("node is not installed")

    ids = ["1", "2", "5", "200"]
    adj = np.zeros((4, 4), dtype=float)
    adj[0, 1] = adj[1, 0] = 1.0
    adj[2, 3] = adj[3, 2] = 1.0
    data = prepare_external_connectogram(
        adj, matrix_type="adjacency", roi_ids=ids, atlas=AtlasInfo.bna_246(), inference_unit="edge"
    )
    payload = explorer_payload(data)
    nodes = [p for p in payload["parcels"] if p["kind"] == "node"]
    assert all(not n["label"].endswith(("_L", "_R")) and ": " not in n["label"] for n in nodes)
    assert all(n["full"].endswith(("_L", "_R")) for n in nodes)  # full identities retained for hover/search

    html_path = tmp_path / "bna_explorer.html"
    html = build_explorer_html(data)
    assert 'autocomplete="off"' in html
    html_path.write_text(html, encoding="utf-8", newline="\n")
    driver = tmp_path / "bna_driver.js"
    driver.write_text(
        r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script[^>]*id="viz-data"[^>]*>([\s\S]*?)<\/script>/)[1];
const js = html.split('<script>')[1].split('</script>')[0];
class El {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.listeners = {}; this.style = {}; this.classes = []; this._text = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  appendChild(c) { this.children.push(c); c.parentNode = this; return c; }
  addEventListener(t, f) { this.listeners[t] = f; }
  getBoundingClientRect() { return { width: 1000, height: 1000 }; }
  get textContent() { return this._text || this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get classList() { return { add: (c) => this.classes.push(c), remove: (c) => { this.classes = this.classes.filter((x) => x !== c); }, toggle: (c) => {} }; }
}
const byId = {};
['app', 'title', 'subtitle', 'info', 'cog', 'legend', 'notes', 'q', 'f-hemi', 'f-lobe', 'f-net', 'theme', 'size', 'alllabels', 'connected', 'zin', 'zout', 'zreset', 'fs', 'reset', 'viz-data', 'details'].forEach((id) => { byId[id] = new El(id); });
byId['viz-data']._text = data;
global.document = { getElementById: (id) => byId[id], createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; }, body: new El('body'), documentElement: new El('html'), fullscreenElement: null, addEventListener: () => {} };
const winListeners = {};
global.window = { addEventListener: (t, f) => { winListeners[t] = f; } };
eval(js);
const X = window.__explorer;
const lobes = X.radii().lobes.map((l) => l.text);
const out = {
  sizeMin: byId['size'].min, sizeMax: byId['size'].max, sizeVal: byId['size'].value,
  lobes: lobes,
  zoomBounds: X.zoomBounds()
};
for (let i = 0; i < 10; ++i) byId.zin.listeners.click();
out.maxZoom = X.view();
// Drag attempt must stay clamped so content stays inside viewport
byId.cog.listeners.pointerdown({ clientX: 500, clientY: 500, button: 0 });
winListeners.pointermove({ clientX: -1000, clientY: -1000 });
winListeners.pointerup({});
out.afterExtremePan = X.view();
// ASCII only: the output is re-encoded on some Windows consoles.
console.log(JSON.stringify(out).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["sizeMin"] == "10" and out["sizeMax"] == "12" and out["sizeVal"] == "11"
    assert "FRO-L" in out["lobes"] and "FRO-R" in out["lobes"]
    assert "INS-L" in out["lobes"] and "LIM-R" in out["lobes"]
    assert not any(" · " in lbl for lbl in out["lobes"])
    zb = out["zoomBounds"]
    assert zb["minW"] >= zb["W"] / 1.05 - 0.5 and zb["maxW"] == zb["W"] * 1.05
    cbox = zb["contentBox"]
    v = out["afterExtremePan"]
    assert v["x"] <= cbox["minX"] + 1e-6 and v["x"] + v["w"] >= cbox["maxX"] - 1e-6
    assert v["y"] <= cbox["minY"] + 1e-6 and v["y"] + v["w"] >= cbox["maxY"] - 1e-6


_STREAMLIT_WRAPPER_DRIVER = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script type="application\/json" id="viz-data">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
function StyleMap() { this._props = {}; }
StyleMap.prototype.setProperty = function (k, v, p) { this._props[k] = [v, p || '']; this[k] = v; };
StyleMap.prototype.getPropertyValue = function (k) { return this._props[k] ? this._props[k][0] : ''; };
StyleMap.prototype.removeProperty = function (k) { delete this._props[k]; delete this[k]; };
function El(tag, rect) {
  this.tag = tag; this.children = []; this.attrs = {}; this.listeners = {};
  this.style = new StyleMap(); this._text = ''; this.classes = []; this._rect = rect;
  this.hidden = false; this.parentElement = null; this.parentNode = null;
  const self = this;
  this.classList = {
    toggle: (c, on) => { const has = self.classes.includes(c); const want = on === undefined ? !has : Boolean(on); if (want && !has) self.classes.push(c); if (!want && has) self.classes.splice(self.classes.indexOf(c), 1); },
    add: (...cs) => cs.forEach((c) => { if (!self.classes.includes(c)) self.classes.push(c); }),
    remove: (...cs) => cs.forEach((c) => { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); }),
    contains: (c) => self.classes.includes(c),
  };
}
Object.defineProperty(El.prototype, 'textContent', { get() { return this._text; }, set(v) { this._text = String(v); this.children = []; } });
El.prototype.appendChild = function (c) { c.parentNode = c.parentElement = this; this.children.push(c); return c; };
El.prototype.removeChild = function (c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = c.parentElement = null; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; };
El.prototype.removeAttribute = function (k) { delete this.attrs[k]; };
El.prototype.addEventListener = function (t, f) { this.listeners[t] = f; };
El.prototype.removeEventListener = function (t) { delete this.listeners[t]; };
El.prototype.getBoundingClientRect = function () { return this._rect || { width: 1200, height: 800, left: 0, top: 0, right: 1200, bottom: 800 }; };
El.prototype.closest = function () { return null; };

const byId = {};
['title', 'subtitle', 'q', 'f-hemi', 'f-lobe', 'f-net', 'theme', 'size', 'connected', 'alllabels',
 'zin', 'zout', 'zreset', 'fs', 'reset', 'info', 'legend', 'cog', 'notes', 'app', 'viz-data',
 'chrome-top', 'stage', 'figure', 'about', 'fs-collapse', 'fs-mini', 'fs-expand', 'fs-zin', 'fs-zout', 'fs-zreset', 'fs-exit', 'fs-status']
  .forEach((id) => { byId[id] = new El('div'); });
byId['app']._rect = { width: 1440, height: 1080, left: 0, top: 0, right: 1440, bottom: 1080 };
byId['app'].clientWidth = 1440;
byId['figure']._rect = { width: 880, height: 880, left: 280, top: 180, right: 1160, bottom: 1060 };
byId['stage']._rect = { width: 1300, height: 1084, left: 280, top: 8, right: 1580, bottom: 1092 };
byId['about']._rect = { width: 1440, height: 20, left: 0, top: 1062, right: 1440, bottom: 1082 };
byId['viz-data']._text = data;

const wrapEl = new El('div');
wrapEl.setAttribute('data-testid', 'stElementContainer');
wrapEl.style.height = '780px';
const frameEl = new El('iframe', { width: 1440, height: 780, top: 152, left: 80, right: 1520, bottom: 932 });
wrapEl.appendChild(frameEl);
const stHeader = new El('header', { width: 1600, height: 60, top: 0, left: 0, right: 1600, bottom: 60 });
const parentBody = new El('body');
parentBody.appendChild(wrapEl);
const docEl = new El('html');
docEl.requestFullscreen = () => Promise.reject(new TypeError('iframe blocked'));
const parentDoc = {
  body: parentBody,
  documentElement: new El('html'),
  createElement: (t) => new El(t),
  querySelectorAll: () => [stHeader],
  addEventListener: () => {},
  removeEventListener: () => {},
};
global.document = {
  getElementById: (id) => byId[id],
  createElement: (t) => new El(t),
  createElementNS: (ns, t) => new El(t),
  createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; },
  addEventListener: () => {},
  body: new El('body'),
  fullscreenElement: null,
  documentElement: docEl,
};
global.window = {
  self: {},
  top: { innerHeight: 1100, innerWidth: 1600 },
  innerWidth: 1600,
  innerHeight: 1100,
  frameElement: frameEl,
  parent: { document: parentDoc, innerHeight: 1100, innerWidth: 1600, getComputedStyle: () => ({ position: 'fixed' }) },
  getComputedStyle: () => ({ paddingLeft: '12px', paddingRight: '12px', paddingTop: '8px', paddingBottom: '14px', marginTop: '0px', marginBottom: '0px' }),
  addEventListener: () => {},
};
eval(js);
(async () => {
  const before = {
    inset: window.__explorer.fit().inset,
    frameH: frameEl.style.getPropertyValue('height'),
    wrapH: wrapEl.style.getPropertyValue('height'),
    wrapMinH: wrapEl.style.getPropertyValue('min-height'),
  };
  byId['fs'].listeners.click();
  await new Promise((r) => setTimeout(r, 60));
  const fs = {
    fsLand: byId['app'].classList.contains('fs-land'),
    collapseHidden: byId['fs-collapse'].hidden,
    miniHidden: byId['fs-mini'].hidden,
    circleSide: window.__explorer.fit().side,
  };
  byId['fs-collapse'].listeners.click();
  const collapsed = {
    fsCollapsed: byId['app'].classList.contains('fs-collapsed'),
    miniHidden: byId['fs-mini'].hidden,
  };
  byId['fs-exit'].listeners.click();
  await new Promise((r) => setTimeout(r, 60));
  const afterExit = {
    fs: byId['app'].classList.contains('fs'),
    fsLand: byId['app'].classList.contains('fs-land'),
    frameH: frameEl.style.getPropertyValue('height'),
    wrapH: wrapEl.style.getPropertyValue('height'),
  };
  // Verify unrelated standalone embedder host wrappers are never mutated
  const hostCard = new El('div');
  hostCard.style.height = '600px';
  const hostFrame = new El('iframe', { width: 1440, height: 600, top: 20, left: 80, right: 1520, bottom: 620 });
  hostCard.appendChild(hostFrame);
  parentBody.appendChild(hostCard);
  window.frameElement = hostFrame;
  window.__explorer.fit();
  const hostGuard = {
    hostFrameH: hostFrame.style.getPropertyValue('height'),
    hostCardHeightUntouched: hostCard.style.height === '600px' && !hostCard.style.getPropertyValue('min-height'),
  };
  // Verify multi-child Streamlit container is not mutated either
  const sharedSt = new El('div');
  sharedSt.setAttribute('data-testid', 'stElementContainer');
  sharedSt.style.height = '700px';
  sharedSt.appendChild(hostFrame);
  sharedSt.appendChild(new El('div'));
  parentBody.appendChild(sharedSt);
  window.__explorer.fit();
  const sharedGuard = {
    sharedStUntouched: sharedSt.style.height === '700px' && !sharedSt.style.getPropertyValue('min-height'),
  };
  // ASCII only: the output is re-encoded on some Windows consoles.
  console.log(JSON.stringify({ before, fs, collapsed, afterExit, hostGuard, sharedGuard }).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_streamlit_wrapper_height_sync_and_landscape_fullscreen_sidebar(tmp_path):
    data = _example()
    html_path = tmp_path / "explorer.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
    driver = tmp_path / "st_wrapper_driver.js"
    driver.write_text(_STREAMLIT_WRAPPER_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["before"]["inset"] == 0  # header above iframe top (152 > 60) must not steal top padding
    assert out["before"]["frameH"] == out["before"]["wrapH"]
    assert int(out["before"]["wrapH"].removesuffix("px")) >= 1080
    assert out["before"]["wrapMinH"] == out["before"]["wrapH"]
    assert out["fs"]["fsLand"] is True
    assert out["fs"]["collapseHidden"] is False and out["fs"]["miniHidden"] is True
    assert out["fs"]["circleSide"] >= 1070
    assert out["collapsed"]["fsCollapsed"] is True and out["collapsed"]["miniHidden"] is False
    assert out["afterExit"]["fs"] is False and out["afterExit"]["fsLand"] is False
    assert out["afterExit"]["frameH"] == out["afterExit"]["wrapH"]
    assert int(out["hostGuard"]["hostFrameH"].removesuffix("px")) >= 1080
    assert out["hostGuard"]["hostCardHeightUntouched"] is True
    assert out["sharedGuard"]["sharedStUntouched"] is True


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_interactive_bna_omits_grey_atlas_labels_even_with_all_labels_and_keeps_isolated_input(tmp_path):
    from conninfpy.atlas import AtlasInfo
    from conninfpy.atlas.resources import atlas_resource_available

    if not (atlas_resource_available("bna246.csv") and atlas_resource_available("bna246_hierarchy.csv")):
        pytest.skip("Brainnetome atlas cache is not available")
    adj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
    data = prepare_external_connectogram(
        adj, matrix_type="adjacency", roi_ids=["1", "2", "5"], atlas=AtlasInfo.bna_246()
    )
    assert data.inference_unit == "edges"
    html_path = tmp_path / "bna_no_grey.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
    driver = tmp_path / "bna_no_grey.js"
    driver.write_text(
        r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script[^>]*id="viz-data"[^>]*>([\s\S]*?)<\/script>/)[1];
const js = html.split('<script>')[1].split('</script>')[0];
class El {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.listeners = {}; this.style = {}; this.classes = []; this._text = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  appendChild(c) { this.children.push(c); c.parentNode = this; return c; }
  addEventListener(t, f) { this.listeners[t] = f; }
  getBoundingClientRect() { return { width: 1000, height: 1000 }; }
  get textContent() { return this._text || this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get classList() { return { add: (c) => this.classes.push(c), remove: (c) => { this.classes = this.classes.filter((x) => x !== c); }, toggle: (c, on) => {} }; }
}
const byId = {};
['app', 'title', 'subtitle', 'info', 'cog', 'legend', 'notes', 'q', 'f-hemi', 'f-lobe', 'f-net', 'theme', 'size', 'alllabels', 'connected', 'zin', 'zout', 'zreset', 'fs', 'reset', 'viz-data', 'details'].forEach((id) => { byId[id] = new El(id); });
byId['viz-data']._text = data;
global.document = { getElementById: (id) => byId[id], createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; }, body: new El('body'), documentElement: new El('html'), fullscreenElement: null, addEventListener: () => {} };
global.window = { addEventListener: () => {} };
eval(js);
const collectSlotTexts = () => {
  const slots = byId['cog'].children.find((g) => g.attrs.class === 'slots').children;
  const atlasTexts = [], inputTexts = [];
  slots.forEach((slot) => {
    const cls = slot.attrs.class || '';
    const labs = slot.children.filter((c) => c.tag === 'text' && c.attrs.class === 'lab');
    const title = slot.children.find((c) => c.tag === 'title')?.textContent || '';
    if (cls.includes('atlas')) atlasTexts.push({ labs: labs.length, title });
    if (cls.includes('node')) inputTexts.push({ cls, texts: labs.map((l) => l.textContent), displays: labs.map((l) => l.style.display || '') });
  });
  const rings = byId['cog'].children.find((g) => g.attrs.class === 'rings').children;
  const lobeTexts = rings.filter((c) => c.tag === 'text' && c.attrs.class === 'llabel').map((c) => c.textContent);
  const gyrusTexts = rings.filter((c) => c.tag === 'text' && c.attrs.class === 'glabel').map((c) => c.textContent);
  return {
    atlasCount: atlasTexts.length,
    atlasLabElements: atlasTexts.reduce((a, x) => a + x.labs, 0),
    atlasWithTooltip: atlasTexts.filter((x) => x.title.includes('not part of the input')).length,
    inputTexts,
    lobeCount: lobeTexts.length,
    gyrusCount: gyrusTexts.length,
  };
};
const normal = collectSlotTexts();
byId['alllabels'].checked = true;
byId['alllabels'].listeners.change({ target: byId['alllabels'] });
const allLabelsOn = collectSlotTexts();
// ASCII only: the output is re-encoded on some Windows consoles.
console.log(JSON.stringify({ normal, allLabelsOn }).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    for view in (out["normal"], out["allLabelsOn"]):
        assert view["atlasCount"] == 243
        assert view["atlasLabElements"] == 0
        assert view["atlasWithTooltip"] == 243
        assert len(view["inputTexts"]) == 3
        assert sorted(t for item in view["inputTexts"] for t in item["texts"]) == ["A8m", "A8m", "A9l"]
        assert all(d == "" for item in view["inputTexts"] for d in item["displays"])
        assert view["lobeCount"] >= 14 and view["gyrusCount"] > 0
