"""Schaefer/Yeo display labels: formatting, uniqueness, hover/search and HTML modes."""
import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from conninfpy.atlas import AtlasInfo
from conninfpy.plot.explorer import build_explorer_html, explorer_payload
from conninfpy.plot.external import prepare_external_connectogram
from conninfpy.plot.roi_labels import (
    LABEL_MODES,
    build_display_labels,
    compact_label,
    display_label,
    label_metadata,
    normalize_label_mode,
    parse_schaefer_label,
)


def _schaefer_data():
    rois = pd.DataFrame(
        {
            "roi_id": ["r1", "r2", "r3"],
            "roi_name": [
                "7Networks_LH_DorsAttn_Post_1",
                "7Networks_RH_Default_PFCdPFCm_2",
                "7Networks_LH_Vis_3",
            ],
        }
    )
    adj = np.zeros((3, 3), dtype=float)
    adj[0, 1] = adj[1, 0] = 1.0
    adj[0, 2] = adj[2, 0] = 1.0
    return prepare_external_connectogram(
        adj, matrix_type="adjacency", rois=rois, inference_unit="edge"
    )


def test_compact_formatter_and_metadata_keep_tokens_and_unrelated_names():
    assert normalize_label_mode("ROI ID") == "roi_id"
    assert normalize_label_mode("None") == "none"
    assert normalize_label_mode(None) == "compact"
    with pytest.raises(ValueError):
        normalize_label_mode("mystery")
    assert compact_label("7Networks_LH_DorsAttn_Post_1") == "L_DorsAttn_Post_1"
    assert compact_label("7Networks_RH_Default_PFCdPFCm_02") == "R_Default_PFCdPFCm_02"
    # Unrelated atlas conventions are never rewritten.
    assert compact_label("A8m_L") == "A8m_L"
    assert compact_label("SeedOne_R") == "SeedOne_R"
    assert compact_label("Custom_LH_Vis_1") == "Custom_LH_Vis_1"

    parsed = parse_schaefer_label("7Networks_LH_DorsAttn_Post_1")
    assert parsed is not None
    assert parsed["side"] == "L" and parsed["hemisphere"] == "LH"
    assert parsed["network"] == "DorsAttn" and parsed["region"] == "Post"
    assert parsed["subregion"] == "Post" and parsed["parcel"] == "1"
    assert parse_schaefer_label("A8m_L") is None

    meta = label_metadata("7Networks_RH_Default_PFCdPFCm_2", roi_id="19")
    assert meta["id"] == "19"
    assert meta["original"] == "7Networks_RH_Default_PFCdPFCm_2"
    assert meta["compact"] == "R_Default_PFCdPFCm_2"
    assert meta["hemisphere"] == "R"
    assert meta["network"] == "Default"
    assert meta["region"] == "PFCdPFCm" and meta["subregion"] == "PFCdPFCm"
    assert meta["parcel"] == "2" and meta["schaefer"] is True
    assert display_label("7Networks_LH_Vis_1", mode="original") == "7Networks_LH_Vis_1"
    assert display_label("7Networks_LH_Vis_1", mode="compact") == "L_Vis_1"
    assert display_label("7Networks_LH_Vis_1", mode="roi_id", roi_id="7") == "7"
    assert display_label("7Networks_LH_Vis_1", mode="none") == ""


def test_bundled_schaefer_atlases_100_200_400_compact_labels_are_unique_and_intact():
    for getter, expected_n in (
        (AtlasInfo.schaefer_100_yeo7, 100),
        (AtlasInfo.schaefer_200_yeo7, 200),
        (AtlasInfo.schaefer_400_yeo7, 400),
    ):
        atlas = getter()
        original = list(atlas.labels)
        ids = [str(v) for v in atlas.label_ids]
        compact = build_display_labels(atlas.labels, ids=ids, mode="compact")
        assert len(compact) == expected_n == len(original)
        assert len(set(compact)) == expected_n
        assert all(label.startswith(("L_", "R_")) for label in compact)
        assert all("7Networks_" not in label and not label.startswith(("LH_", "RH_")) for label in compact)
        # Canonical labels and ids stay untouched by formatting.
        assert atlas.labels == original
        assert compact != original
        for label, expected in zip(atlas.labels, compact, strict=True):
            parsed = parse_schaefer_label(label)
            assert parsed is not None and expected == parsed["compact"]
        assert "7Networks_LH_DorsAttn_Post_1" in original
        assert compact[original.index("7Networks_LH_DorsAttn_Post_1")] == "L_DorsAttn_Post_1"
        assert compact[original.index("7Networks_RH_Default_PFCdPFCm_2")] == "R_Default_PFCdPFCm_2"
        assert build_display_labels(atlas.labels, ids=ids, mode="original") == original
        assert build_display_labels(atlas.labels, ids=ids, mode="roi_id") == ids
        assert build_display_labels(atlas.labels, ids=ids, mode="none") == [""] * expected_n


def test_compact_collisions_use_stable_roi_id_and_preserve_mixed_names():
    labels = ["7Networks_LH_Vis_1", "L_Vis_1", "7Networks_RH_Vis_1", "SeedOne_L"]
    ids = ["7", "19", "42", "3"]
    assert build_display_labels(labels, ids=ids) == [
        "L_Vis_1 (7)",
        "L_Vis_1 (19)",
        "R_Vis_1",
        "SeedOne_L",
    ]
    # Same input order changed: each ROI still maps to the same unique label.
    assert build_display_labels(list(reversed(labels)), ids=list(reversed(ids))) == [
        "SeedOne_L",
        "R_Vis_1",
        "L_Vis_1 (19)",
        "L_Vis_1 (7)",
    ]
    assert build_display_labels(["7Networks_LH_Vis_1", "7Networks_LH_Vis_1"], ids=["a", "b"]) == [
        "L_Vis_1 (a)",
        "L_Vis_1 (b)",
    ]


def test_explorer_payload_hover_metadata_and_html_modes():
    data = _schaefer_data()
    canonical = [
        "7Networks_LH_DorsAttn_Post_1",
        "7Networks_RH_Default_PFCdPFCm_2",
        "7Networks_LH_Vis_3",
    ]
    compact = ["L_DorsAttn_Post_1", "R_Default_PFCdPFCm_2", "L_Vis_3"]
    for mode in LABEL_MODES:
        payload = explorer_payload(data, label_mode=mode)
        assert payload["label_mode"] == mode
        nodes = payload["nodes"]
        assert [n["id"] for n in nodes] == ["r1", "r2", "r3"]
        assert [n["original"] for n in nodes] == canonical
        assert [n["full"] for n in nodes] == canonical
        expected = {
            "compact": compact,
            "original": canonical,
            "roi_id": ["r1", "r2", "r3"],
            "none": ["", "", ""],
        }[mode]
        assert [n["label"] for n in nodes] == expected
        assert [n["labels"]["compact"] for n in nodes] == compact
        assert [n["hemi"] for n in nodes] == ["L", "R", "L"]
        assert [n["net"] for n in nodes] == ["DorsAttn", "Default", "Vis"]
        assert [n["region"] for n in nodes] == ["Post", "PFCdPFCm", "Vis"]
        # Full canonical identity stays in tooltip text even when hidden or shortened.
        assert all(label in nodes[0]["tip"] for label in [canonical[0], "L", "DorsAttn", "Post", "r1"])

        html = build_explorer_html(data, label_mode=mode)
        embedded = re.search(
            r'<script type="application/json" id="viz-data">(.*?)</script>', html, re.S
        )
        assert embedded is not None
        page_payload = json.loads(embedded.group(1))
        assert page_payload["label_mode"] == mode
        assert [n["label"] for n in page_payload["nodes"]] == expected
        assert [n["labels"]["original"] for n in page_payload["nodes"]] == canonical
        assert 'id="label-mode"' in html and 'aria-label="Region label style"' in html
        for value in LABEL_MODES:
            assert f'<option value="{value}">' in html


def test_explorer_payload_disambiguates_colliding_schaefer_labels():
    rois = pd.DataFrame(
        {
            "roi_id": ["a", "b"],
            "roi_name": ["7Networks_LH_Vis_1", "7Networks_LH_Vis_1"],
        }
    )
    adj = np.array([[0, 1], [1, 0]], dtype=float)
    data = prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois)
    payload = explorer_payload(data)
    assert [n["original"] for n in payload["nodes"]] == ["7Networks_LH_Vis_1"] * 2
    assert [n["label"] for n in payload["nodes"]] == ["L_Vis_1 (a)", "L_Vis_1 (b)"]
    assert [p["label"] for p in payload["parcels"]] == ["L_Vis_1 (a)", "L_Vis_1 (b)"]


_NODE_DRIVER = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script type="application\/json" id="viz-data">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
function El(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.listeners = {}; this.style = {}; this._text = ''; this.toggles = []; this.classes = []; const self = this; this.classList = { toggle: (c, on) => { self.toggles.push(c); if (on) { if (self.classes.indexOf(c) < 0) self.classes.push(c); } else { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); } }, add: (c) => self.classes.push(c), remove: (c) => { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); } }; }
Object.defineProperty(El.prototype, 'textContent', { get() { return this._text; }, set(v) { this._text = String(v); this.children = []; } });
El.prototype.appendChild = function (c) { this.children.push(c); c.parentNode = this; return c; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; };
El.prototype.addEventListener = function (t, f) { this.listeners[t] = f; };
El.prototype.getBoundingClientRect = function () { return { width: 1000, height: 1000, left: 0, top: 0 }; };
const byId = {};
['title', 'subtitle', 'q', 'f-hemi', 'f-lobe', 'f-net', 'label-mode', 'theme', 'size', 'connected', 'alllabels', 'zin', 'zout', 'zreset', 'fs', 'reset', 'info', 'legend', 'cog', 'notes', 'app', 'viz-data']
  .forEach((id) => { byId[id] = new El(id); });
byId['label-mode'].value = 'compact';
byId['viz-data']._text = data;
const docListeners = {};
global.document = { getElementById: (id) => byId[id], createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; }, body: new El('body'), documentElement: new El('html'), fullscreenElement: null, addEventListener: (t, f) => { docListeners[t] = f; } };
global.window = { addEventListener: function () {} };
eval(js);
const X = window.__explorer, P = X.parcels, out = {};
const labels = () => P.map((p) => p.t ? p.t.textContent : null);
const displays = () => P.map((p) => p.t ? (p.t.style.display || '') : null);
out.initialMode = X.labelMode();
out.compactLabels = labels();
const r1 = P.find((p) => p.n && p.n.id === 'r1');
out.tip = r1.g.children.find((c) => c.tag === 'title').textContent;
r1.g.listeners.mouseenter();
out.hoverCompact = byId['info'].textContent;
out.hoverClasses = { active: r1.g.getAttribute('class'), other: P.find((p) => p.n && p.n.id === 'r2').g.getAttribute('class') };
r1.g.listeners.mouseleave();
// Canonical original search still matches in compact mode
byId['q'].value = '7Networks_RH_Default'; byId['q'].listeners.input({ target: byId['q'] });
out.canonicalSearchCompact = byId['info'].textContent;
byId['q'].value = ''; byId['q'].listeners.input({ target: byId['q'] });
for (const mode of ['original', 'roi_id', 'none', 'compact']) {
  byId['label-mode'].value = mode;
  byId['label-mode'].listeners.change({ target: byId['label-mode'] });
  out['labels_' + mode] = labels();
  out['displays_' + mode] = displays();
  out['mode_' + mode] = X.labelMode();
}
// Search by ROI ID and by compact token in original mode keeps canonical matching
byId['label-mode'].value = 'original';
byId['label-mode'].listeners.change({ target: byId['label-mode'] });
byId['q'].value = 'r2'; byId['q'].listeners.input({ target: byId['q'] });
out.roiIdSearchOriginal = byId['info'].textContent;
byId['q'].value = 'L_Vis_3'; byId['q'].listeners.input({ target: byId['q'] });
out.compactSearchOriginal = byId['info'].textContent;
byId['q'].value = ''; byId['q'].listeners.input({ target: byId['q'] });
const r2 = P.find((p) => p.n && p.n.id === 'r2');
r2.g.listeners.mouseenter();
out.hoverOriginal = byId['info'].textContent;
r2.g.listeners.mouseleave();
// Clear resets to the default compact mode and original labels remain available
byId['label-mode'].value = 'none';
byId['label-mode'].listeners.change({ target: byId['label-mode'] });
byId['reset'].listeners.click();
out.afterResetMode = X.labelMode();
out.afterResetLabels = labels();
// ASCII only: the output is re-encoded on some Windows consoles.
console.log(JSON.stringify(out).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_schaefer_original_hover_canonical_search_and_html_modes_in_javascript(tmp_path):
    data = _schaefer_data()
    html_path = tmp_path / "schaefer_explorer.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
    driver = tmp_path / "driver.js"
    driver.write_text(_NODE_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)

    assert out["initialMode"] == "compact"
    assert sorted(out["compactLabels"]) == [
        "L_DorsAttn_Post_1",
        "L_Vis_3",
        "R_Default_PFCdPFCm_2",
    ]
    tip = out["tip"]
    for part in ("r1", "7Networks_LH_DorsAttn_Post_1", "DorsAttn", "Post", "L"):
        assert part in tip
    hover = out["hoverCompact"]
    for part in (
        "r1",
        "L_DorsAttn_Post_1",
        "7Networks_LH_DorsAttn_Post_1",
        "left hemisphere",
        "DorsAttn",
        "Post",
    ):
        assert part in hover
    assert "sel" in out["hoverClasses"]["active"]
    assert "sel" not in out["hoverClasses"]["other"]
    assert "adj" in out["hoverClasses"]["other"]
    assert "1 of 3 regions shown" in out["canonicalSearchCompact"]

    assert sorted(out["labels_original"]) == [
        "7Networks_LH_DorsAttn_Post_1",
        "7Networks_LH_Vis_3",
        "7Networks_RH_Default_PFCdPFCm_2",
    ]
    assert sorted(out["labels_roi_id"]) == ["r1", "r2", "r3"]
    assert out["labels_none"] == ["", "", ""]
    assert all(v == "none" for v in out["displays_none"])
    assert sorted(out["labels_compact"]) == [
        "L_DorsAttn_Post_1",
        "L_Vis_3",
        "R_Default_PFCdPFCm_2",
    ]
    assert all(out["mode_" + mode] == mode for mode in LABEL_MODES)

    assert "1 of 3 regions shown" in out["roiIdSearchOriginal"]
    assert "1 of 3 regions shown" in out["compactSearchOriginal"]
    hover_orig = out["hoverOriginal"]
    for part in (
        "r2",
        "7Networks_RH_Default_PFCdPFCm_2",
        "right hemisphere",
        "Default",
        "PFCdPFCm",
    ):
        assert part in hover_orig
    assert out["afterResetMode"] == "compact"
    assert sorted(out["afterResetLabels"]) == [
        "L_DorsAttn_Post_1",
        "L_Vis_3",
        "R_Default_PFCdPFCm_2",
    ]


_CONSTRAINED_DRIVER = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const data = html.match(/<script type="application\/json" id="viz-data">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
function El(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.listeners = {}; this.style = {}; this._text = ''; this.toggles = []; this.classes = []; const self = this; this.classList = { toggle: (c, on) => { self.toggles.push(c); if (on) { if (self.classes.indexOf(c) < 0) self.classes.push(c); } else { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); } }, add: (c) => self.classes.push(c), remove: (c) => { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); } }; }
Object.defineProperty(El.prototype, 'textContent', { get() { return this._text; }, set(v) { this._text = String(v); this.children = []; } });
El.prototype.appendChild = function (c) { this.children.push(c); c.parentNode = this; return c; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; };
El.prototype.addEventListener = function (t, f) { this.listeners[t] = f; };
El.prototype.getBoundingClientRect = function () { return { width: 640, height: 640, left: 0, top: 0 }; };
const byId = {};
['title', 'subtitle', 'q', 'f-hemi', 'f-lobe', 'f-net', 'label-mode', 'theme', 'size', 'connected', 'alllabels', 'zin', 'zout', 'zreset', 'fs', 'reset', 'info', 'legend', 'cog', 'notes', 'app', 'viz-data']
  .forEach((id) => { byId[id] = new El(id); });
byId['label-mode'].value = 'compact';
byId['cog'].getBoundingClientRect = function () { return { width: 640, height: 640, left: 0, top: 0 }; };
byId['viz-data']._text = data;
global.document = { getElementById: (id) => byId[id], createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; }, body: new El('body'), documentElement: new El('html'), fullscreenElement: null, addEventListener: () => {} };
global.window = { addEventListener: function () {} };
eval(js);
const X = window.__explorer, P = X.parcels, out = {};
out.band = X.radii().band;
out.rendered = {};
out.payload = {};
out.fonts = {};
P.forEach((p) => {
  if (!p.n) return;
  out.rendered[p.n.id] = p.t.textContent;
  out.payload[p.n.id] = p.n.labels.compact;
  out.fonts[p.n.id] = p.t.getAttribute('font-size');
});
out.unique = new Set(Object.values(out.rendered)).size === Object.values(out.rendered).length;
// ASCII only: the output is re-encoded on some Windows consoles.
console.log(JSON.stringify(out).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_constrained_space_preserves_schaefer_hemisphere_parcel_and_collision_id(tmp_path):
    long_name = "7Networks_LH_DorsAttn_Postcentral_SubregionX_1"
    rois = pd.DataFrame(
        {
            "roi_id": ["roi-123", "roi-456", "r3"],
            "roi_name": [long_name, long_name, "7Networks_LH_Vis_1"],
        }
    )
    adj = np.zeros((3, 3), dtype=float)
    adj[0, 1] = adj[1, 0] = 1.0
    adj[1, 2] = adj[2, 1] = 1.0
    data = prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois)
    html_path = tmp_path / "constrained.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
    driver = tmp_path / "constrained.js"
    driver.write_text(_CONSTRAINED_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(html_path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["unique"] is True
    for roi_id in ("roi-123", "roi-456"):
        rendered = out["rendered"][roi_id]
        assert rendered.startswith("L_")
        assert rendered.endswith(f"_1 ({roi_id})")
        assert "\u2026" in rendered
        assert rendered != out["payload"][roi_id]
    assert "roi-123" in out["rendered"]["roi-123"]
    assert "roi-456" in out["rendered"]["roi-456"]
    assert out["rendered"]["r3"] == "L_Vis_1"


_GROUP_DRIVER = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const driverMode = process.argv[3] || 'full';
const data = html.match(/<script type="application\/json" id="viz-data">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];
let rectWidth = 1000;
function El(tag) {
  this.tag = tag; this.children = []; this.attrs = {}; this.listeners = {}; this.style = {};
  this._text = ''; this.classes = []; this.parentNode = null; this.disabled = false; this.value = ''; this.checked = false;
  const self = this;
  this.classList = {
    toggle: (c, on) => { const i = self.classes.indexOf(c); if (on && i < 0) self.classes.push(c); if (!on && i >= 0) self.classes.splice(i, 1); },
    add: (c) => { if (self.classes.indexOf(c) < 0) self.classes.push(c); },
    remove: (c) => { const i = self.classes.indexOf(c); if (i >= 0) self.classes.splice(i, 1); },
    contains: (c) => self.classes.indexOf(c) >= 0,
  };
}
Object.defineProperty(El.prototype, 'textContent', {
  get() { return this._text; },
  set(v) { this._text = String(v); this.children = []; },
});
El.prototype.appendChild = function (c) { this.children.push(c); c.parentNode = this; return c; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; };
El.prototype.addEventListener = function (t, f) { this.listeners[t] = f; };
El.prototype.removeEventListener = function () {};
El.prototype.focus = function () {};
El.prototype.blur = function () {};
El.prototype.getBoundingClientRect = function () { return { width: rectWidth, height: rectWidth, left: 0, top: 0 }; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.removeAttribute = function (k) { delete this.attrs[k]; };

const byId = {};
[
  'title', 'subtitle', 'q', 'f-hemi', 'f-lobe', 'f-net', 'label-mode', 'theme', 'size',
  'connected', 'alllabels', 'zin', 'zout', 'zreset', 'fs', 'reset', 'info', 'legend',
  'cog', 'notes', 'app', 'viz-data',
].forEach((id) => { byId[id] = new El(id); });
byId['label-mode'].value = 'compact';
byId['viz-data']._text = data;
const winListeners = {};
const docListeners = {};
global.window = {
  innerWidth: 1000, innerHeight: 950,
  addEventListener: (t, f) => { (winListeners[t] = winListeners[t] || []).push(f); },
  removeEventListener: () => {},
};
global.document = {
  getElementById: (id) => byId[id],
  createElement: (t) => new El(t),
  createElementNS: (ns, t) => new El(t),
  createTextNode: (t) => { const e = new El('#text'); e._text = String(t); return e; },
  body: new El('body'),
  documentElement: new El('html'),
  fullscreenElement: null,
  addEventListener: (t, f) => { docListeners[t] = f; },
  removeEventListener: () => {},
};
document.documentElement.clientWidth = 1000;
document.documentElement.clientHeight = 950;
eval(js);

const X = window.__explorer;
function descendants(node, out) {
  out = out || [];
  for (const c of node.children || []) { out.push(c); descendants(c, out); }
  return out;
}
function isHidden(el) {
  let n = el;
  while (n) {
    if (n.style && String(n.style.display) === 'none') return true;
    n = n.parentNode;
  }
  return false;
}
function textElements() {
  return descendants(byId['cog']).filter((e) => {
    const cls = e.attrs && e.attrs['class'];
    return (cls === 'lab' || cls === 'zstem' || cls === 'znum') && e._text && !isHidden(e);
  });
}
function localAxes(poly) {
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const len = Math.hypot(dx, dy) || 1;
    out.push([-dy / len, dx / len]);
  }
  return out;
}
function satOverlap(a, b) {
  const eps = 0.15;
  for (const [ax, ay] of localAxes(a).concat(localAxes(b))) {
    let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
    for (const [x, y] of a) { const v = x * ax + y * ay; if (v < minA) minA = v; if (v > maxA) maxA = v; }
    for (const [x, y] of b) { const v = x * ax + y * ay; if (v < minB) minB = v; if (v > maxB) maxB = v; }
    if (maxA <= minB + eps || maxB <= minA + eps) return false;
  }
  return true;
}
function elementBox(el) {
  const cls = el.attrs['class'];
  const font = parseFloat(el.attrs['font-size'] || '0');
  const m = /rotate\(\s*([-0-9.eE]+)/.exec(el.attrs.transform || '');
  const theta = m ? parseFloat(m[1]) : 0;
  const upright = (el.attrs['text-anchor'] || 'start') === 'start';
  const angle = upright ? theta + 90 : theta - 90;
  const x = parseFloat(el.attrs.x || '0'), y = parseFloat(el.attrs.y || '0');
  const a = angle * Math.PI / 180;
  const ux = Math.sin(a), uy = -Math.cos(a), tx = Math.cos(a), ty = Math.sin(a);
  const len = String(el._text || '').length * 0.58 * font;
  const R = X.radii(), W = R.W;
  const viewW = X.view().w || W;
  const cssW = byId['cog'].getBoundingClientRect().width || W;
  const user = viewW / cssW;
  let padLen, padThick;
  if (cls === 'zstem') { padLen = 1.3 * user; padThick = 1.1 * user; }
  else if (cls === 'znum') { padLen = 1.4 * user; padThick = 1.1 * user; }
  else { padLen = 1.5; padThick = 1.1; }
  const offset = upright ? -font * 0.38 : font * 0.38;
  const cx = x + (len / 2) * ux + offset * tx;
  const cy = y + (len / 2) * uy + offset * ty;
  const hl = len / 2 + padLen;
  const ht = font * 0.68 + padThick;
  return [
    [cx - hl * ux - ht * tx, cy - hl * uy - ht * ty],
    [cx + hl * ux - ht * tx, cy + hl * uy - ht * ty],
    [cx + hl * ux + ht * tx, cy + hl * uy + ht * ty],
    [cx - hl * ux + ht * tx, cy - hl * uy + ht * ty],
  ];
}
function snapshot() {
  const visible = textElements();
  const boxes = visible.map((e) => ({ e, poly: elementBox(e) }));
  const overlaps = [];
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      if (satOverlap(boxes[i].poly, boxes[j].poly)) {
        overlaps.push({ a: boxes[i].e._text, acls: boxes[i].e.attrs['class'], b: boxes[j].e._text, bcls: boxes[j].e.attrs['class'] });
      }
    }
  }
  const all = descendants(byId['cog']);
  const zoneDom = all.filter((e) => e.attrs && (e.attrs['class'] === 'zstem' || e.attrs['class'] === 'znum'))
    .map((e) => ({
      cls: e.attrs['class'], text: e._text, font: parseFloat(e.attrs['font-size'] || '0'),
      x: e.attrs.x, y: e.attrs.y, transform: e.attrs.transform,
      hidden: isHidden(e), display: e.style.display || '',
    }));
  const parcels = X.parcels.map((p) => ({
    id: p.n ? p.n.id : null,
    stem: p.n ? p.n.stem : null,
    parcel: p.n ? p.n.parcel : null,
    original: p.n ? p.n.original : null,
    compact: p.n && p.n.labels ? p.n.labels.compact : null,
    collision: p.n ? Boolean(p.n.collision) : false,
    grouped: Boolean(p.group),
    groupStem: p.group ? p.group.stem : null,
    labelText: p.t ? p.t._text : null,
    labelDisplay: p.t ? (p.t.style.display || '') : '',
    labelHidden: p.t ? isHidden(p.t) : true,
    t0: p.t0,
    t1: p.t1,
  }));
  const arcs = all.filter((e) => e.attrs && e.attrs['class'] === 'zarc').map((e) => ({
    stem: e.attrs['data-stem'],
    t0: parseFloat(e.attrs['data-t0']),
    t1: parseFloat(e.attrs['data-t1']),
    hidden: isHidden(e),
    display: e.style.display || '',
  }));
  return {
    mode: X.labelMode(),
    info: byId['info'].textContent,
    view: { x: X.view().x, y: X.view().y, w: X.view().w },
    zoneCount: X.zones().length,
    zones: X.zones(),
    stemTexts: visible.filter((e) => e.attrs['class'] === 'zstem').map((e) => e._text),
    numberTexts: visible.filter((e) => e.attrs['class'] === 'znum').map((e) => e._text),
    labelTexts: visible.filter((e) => e.attrs['class'] === 'lab').map((e) => e._text),
    visibleTexts: visible.map((e) => e._text),
    overlaps: overlaps.length,
    overlapSamples: overlaps.slice(0, 8),
    zoneDom,
    parcels,
    arcs,
    slotCount: all.filter((e) => e.tag === 'g' && String((e.attrs && e.attrs['class']) || '').split(/\s+/).indexOf('slot') >= 0).length,
    edgeCount: all.filter((e) => e.tag === 'path' && String((e.attrs && e.attrs['class']) || '').split(/\s+/).indexOf('edge') >= 0).length,
  };
}
function setQuery(q) {
  byId['q'].value = q;
  byId['q'].listeners.input({ target: byId['q'] });
  const snap = snapshot();
  byId['q'].value = '';
  byId['q'].listeners.input({ target: byId['q'] });
  return snap;
}
function setMode(mode) {
  byId['label-mode'].value = mode;
  byId['label-mode'].listeners.change({ target: byId['label-mode'] });
  return snapshot();
}

const out = { initial: snapshot() };
if (driverMode !== 'initial') {
  const pick = X.parcels.find((p) => p.n && p.group) || X.parcels.find((p) => p.n);
  const pickState = { id: pick.n.id, original: pick.n.original, compact: pick.n.labels.compact, grouped: Boolean(pick.group) };
  out.pick = pickState;
  pick.g.listeners.mouseenter();
  out.hover = snapshot();
  pick.g.listeners.mouseleave();
  out.hoverCleared = snapshot();
  out.searchOriginal = setQuery(pick.n.original);
  out.searchCompact = setQuery(pick.n.labels.compact);
  out.searchId = setQuery(pick.n.id);
  byId['alllabels'].checked = true;
  byId['alllabels'].listeners.change({ target: byId['alllabels'] });
  out.allLabels = snapshot();
  byId['alllabels'].checked = false;
  byId['alllabels'].listeners.change({ target: byId['alllabels'] });
  out.afterAllLabels = snapshot();
  out.modes = {};
  for (const mode of ['original', 'roi_id', 'none', 'compact']) out.modes[mode] = setMode(mode);
  let clicks = 0;
  while (!byId['zin'].disabled && clicks < 24) {
    byId['zin'].listeners.click();
    clicks += 1;
  }
  out.zoom = snapshot();
  byId['zreset'].listeners.click();
  out.zoomReset = snapshot();
  const resizeHandlers = winListeners['resize'] || [];
  rectWidth = 640;
  resizeHandlers.forEach((f) => f());
  out.resizeSmall = snapshot();
  rectWidth = 1000;
  resizeHandlers.forEach((f) => f());
  out.resizeRestored = snapshot();
}
// ASCII only: the output is re-encoded on some Windows consoles.
console.log(JSON.stringify(out).replace(/[^\x00-\x7F]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')));
"""


def _grouped_data():
    rois = pd.DataFrame(
        {
            "roi_id": ["id-a", "id-b", "id-c", "id-d", "id-e", "id-f"],
            "roi_name": [
                "7Networks_LH_DorsAttn_Post_1",
                "7Networks_LH_DorsAttn_Post_2",
                "7Networks_LH_DorsAttn_Post_3",
                "7Networks_LH_Vis_4",
                "7Networks_RH_DorsAttn_Post_1",
                "7Networks_RH_Default_PFCdPFCm_2",
            ],
        }
    )
    adj = np.zeros((6, 6), dtype=float)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
        adj[a, b] = adj[b, a] = 1.0
    return prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois, inference_unit="edge")


def _run_group_driver(tmp_path, data, *, mode="full"):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    html_path = tmp_path / "grouped.html"
    html_path.write_text(build_explorer_html(data), encoding="utf-8", newline="\n")
    driver = tmp_path / "group_driver.js"
    driver.write_text(_GROUP_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(html_path), mode],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _real_schaefer_data(getter, count):
    atlas = getter()
    ids = [str(v) for v in atlas.label_ids]
    adj = np.zeros((count, count), dtype=float)
    for i in range(count - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1.0
    adj[0, count - 1] = adj[count - 1, 0] = 1.0
    return prepare_external_connectogram(
        adj, matrix_type="adjacency", roi_ids=ids, atlas=atlas, inference_unit="edge"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_compact_grouping_shares_stems_keeps_parcel_numbers_and_singletons_safe(tmp_path):
    out = _run_group_driver(tmp_path, _grouped_data(), mode="full")
    fit = out["initial"]
    assert fit["mode"] == "compact"
    assert fit["overlaps"] == 0, fit["overlapSamples"]
    assert fit["slotCount"] == 6 and fit["edgeCount"] == 5
    assert fit["zoneCount"] == 1
    zone = fit["zones"][0]
    assert zone["stem"] == "L_DorsAttn_Post"
    assert len(fit["arcs"]) == 1
    arc = fit["arcs"][0]
    assert arc["stem"] == "L_DorsAttn_Post" and arc["hidden"] is False
    member_parcels = [p for p in fit["parcels"] if p["id"] in zone["members"]]
    assert abs(arc["t0"] - min(min(p["t0"], p["t1"]) for p in member_parcels)) < 0.02
    assert abs(arc["t1"] - max(max(p["t0"], p["t1"]) for p in member_parcels)) < 0.02
    assert set(zone["members"]) == {"id-a", "id-b", "id-c"}
    assert [n["id"] for n in zone["numbers"]] == zone["members"]
    assert {n["id"]: n["parcel"] for n in zone["numbers"]} == {
        "id-a": "1", "id-b": "2", "id-c": "3",
    }
    assert any(n["shown"] for n in zone["numbers"])
    # The shared stem is rendered once; group members keep individual parcel numbers in the DOM.
    stems = [d for d in fit["zoneDom"] if d["cls"] == "zstem"]
    assert [d["text"] for d in stems] == ["L_DorsAttn_Post"]
    assert not stems[0]["hidden"]
    nums = [d for d in fit["zoneDom"] if d["cls"] == "znum"]
    assert sorted(d["text"] for d in nums) == ["1", "2", "3"]
    by_id = {p["id"]: p for p in fit["parcels"]}
    for node_id in ("id-a", "id-b", "id-c"):
        assert by_id[node_id]["grouped"] is True
        assert by_id[node_id]["groupStem"] == "L_DorsAttn_Post"
        assert by_id[node_id]["labelHidden"] is True
        assert by_id[node_id]["labelText"] == by_id[node_id]["compact"]
    # Singleton stems (including a one-member R_DorsAttn_Post stem) stay individual labels, never grouped.
    for node_id in ("id-d", "id-e", "id-f"):
        assert by_id[node_id]["grouped"] is False
        assert by_id[node_id]["groupStem"] is None
        assert by_id[node_id]["labelText"] == by_id[node_id]["compact"]
    assert by_id["id-d"]["labelText"] == "L_Vis_4"
    assert by_id["id-e"]["labelText"] == "R_DorsAttn_Post_1"
    assert by_id["id-f"]["labelText"] == "R_Default_PFCdPFCm_2"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_grouped_compact_all_none_search_hover_priority_and_zoom_resize_no_overlap(tmp_path):
    out = _run_group_driver(tmp_path, _grouped_data(), mode="full")
    fit = out["initial"]
    pick = out["pick"]
    assert pick["grouped"] is True

    # Hover shows the hidden grouped member's individual compact label and complete identity.
    hover = out["hover"]
    by_id = {p["id"]: p for p in hover["parcels"]}
    hovered = by_id[pick["id"]]
    assert hovered["labelHidden"] is False and hovered["labelText"] == pick["compact"]
    for part in (pick["id"], pick["compact"], pick["original"], "left hemisphere", "DorsAttn", "Post"):
        assert part in hover["info"]
    cleared = out["hoverCleared"]
    assert cleared["overlaps"] == 0, cleared["overlapSamples"]
    assert len(cleared["arcs"]) == 1 and cleared["arcs"][0]["hidden"] is False
    assert {p["id"]: p for p in cleared["parcels"]}[pick["id"]]["labelHidden"] is True
    assert "of 6 regions shown" in cleared["info"]

    # Search priority: canonical, compact and ROI ID all match; grouped overlay hides and the hit label appears.
    for key, expected_count in (("searchOriginal", 1), ("searchCompact", 1), ("searchId", 1)):
        sc = out[key]
        assert f"{expected_count} of 6 regions shown" in sc["info"]
        assert sc["overlaps"] == 0, (key, sc["overlapSamples"])
        assert all(d["hidden"] for d in sc["zoneDom"] if d["cls"] == "zstem")
        assert all(a["hidden"] for a in sc["arcs"])
        assert pick["compact"] in sc["labelTexts"]

    # All labels opts in: grouping is suspended, every individual label shows, sectors/edges remain.
    all_labels = out["allLabels"]
    assert all_labels["zoneCount"] == 0 and all_labels["arcs"] == []
    assert all_labels["slotCount"] == 6 and all_labels["edgeCount"] == 5
    assert all(not p["labelHidden"] for p in all_labels["parcels"])
    assert sorted(p["labelText"] for p in all_labels["parcels"]) == sorted(p["compact"] for p in all_labels["parcels"])
    restored = out["afterAllLabels"]
    assert restored["zoneCount"] == 1 and restored["overlaps"] == 0
    assert len(restored["arcs"]) == 1 and restored["arcs"][0]["hidden"] is False
    assert {p["id"]: p for p in restored["parcels"]}[pick["id"]]["labelHidden"] is True

    # Explicit modes: Original, ROI ID, None, and back to Compact.
    original = out["modes"]["original"]
    assert original["zoneCount"] == 0 and original["arcs"] == []
    assert sorted(original["labelTexts"]) == sorted(p["original"] for p in original["parcels"])
    roi = out["modes"]["roi_id"]
    assert roi["zoneCount"] == 0 and roi["arcs"] == []
    assert sorted(roi["labelTexts"]) == sorted(p["id"] for p in roi["parcels"])
    none = out["modes"]["none"]
    assert none["visibleTexts"] == [] and none["slotCount"] == 6 and none["edgeCount"] == 5
    assert none["arcs"] == []
    compact = out["modes"]["compact"]
    assert compact["zoneCount"] == 1 and compact["overlaps"] == 0
    assert len(compact["arcs"]) == 1 and compact["arcs"][0]["hidden"] is False

    # Zoom and narrow resize keep every group/stem/sector/edge and never overlap text.
    zoom = out["zoom"]
    assert zoom["view"]["w"] < fit["view"]["w"] - 1
    assert zoom["overlaps"] == 0, zoom["overlapSamples"]
    assert zoom["zoneCount"] == fit["zoneCount"]
    assert sorted(zoom["stemTexts"]) == sorted(fit["stemTexts"])
    assert len(zoom["arcs"]) == 1 and zoom["arcs"][0]["hidden"] is False
    assert abs(zoom["arcs"][0]["t0"] - fit["arcs"][0]["t0"]) < 0.01
    assert abs(zoom["arcs"][0]["t1"] - fit["arcs"][0]["t1"]) < 0.01
    assert len(zoom["numberTexts"]) >= len(fit["numberTexts"])
    assert zoom["slotCount"] == 6 and zoom["edgeCount"] == 5
    reset = out["zoomReset"]
    assert abs(reset["view"]["w"] - fit["view"]["w"]) < 1 and reset["overlaps"] == 0

    small = out["resizeSmall"]
    assert small["overlaps"] == 0, small["overlapSamples"]
    assert small["zoneCount"] == fit["zoneCount"]
    assert len(small["stemTexts"]) == fit["zoneCount"]
    assert len(small["arcs"]) == 1 and small["arcs"][0]["hidden"] is False
    assert small["slotCount"] == 6 and small["edgeCount"] == 5
    restored_resize = out["resizeRestored"]
    assert restored_resize["overlaps"] == 0, restored_resize["overlapSamples"]
    assert restored_resize["zoneCount"] == fit["zoneCount"]
    assert sorted(restored_resize["stemTexts"]) == sorted(fit["stemTexts"])
    assert len(restored_resize["arcs"]) == 1 and restored_resize["arcs"][0]["hidden"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_real_schaefer_100_200_400_grouping_stems_and_numbers(tmp_path):
    for getter, count in (
        (AtlasInfo.schaefer_100_yeo7, 100),
        (AtlasInfo.schaefer_200_yeo7, 200),
        (AtlasInfo.schaefer_400_yeo7, 400),
    ):
        out = _run_group_driver(tmp_path, _real_schaefer_data(getter, count), mode="initial")
        fit = out["initial"]
        assert fit["mode"] == "compact"
        assert fit["overlaps"] == 0, fit["overlapSamples"]
        assert fit["slotCount"] == count
        assert fit["zoneCount"] > 0 and len(fit["stemTexts"]) == fit["zoneCount"]
        assert len(set(fit["stemTexts"])) == fit["zoneCount"]
        assert len(fit["stemTexts"]) < count
        assert fit["numberTexts"], "original parcel numbers should show for at least some grouped nodes"
        assert fit["labelTexts"], "at least one singleton label should remain individual"
        assert len(fit["arcs"]) == fit["zoneCount"]
        arcs_by_stem = {a["stem"]: a for a in fit["arcs"]}
        assert set(arcs_by_stem) == {z["stem"] for z in fit["zones"]}
        zone_ids = set()
        by_id = {p["id"]: p for p in fit["parcels"]}
        for zone in fit["zones"]:
            assert len(zone["members"]) >= 2
            stems = {by_id[mid]["stem"] for mid in zone["members"]}
            assert len(stems) == 1
            assert [n["id"] for n in zone["numbers"]] == zone["members"]
            for num in zone["numbers"]:
                assert num["parcel"] == by_id[num["id"]]["parcel"]
                assert num["parcel"].isdigit()
            arc = arcs_by_stem[zone["stem"]]
            assert arc["hidden"] is False
            assert abs(arc["t0"] - min(min(by_id[mid]["t0"], by_id[mid]["t1"]) for mid in zone["members"])) < 0.02
            assert abs(arc["t1"] - max(max(by_id[mid]["t0"], by_id[mid]["t1"]) for mid in zone["members"])) < 0.02
            zone_ids.update(zone["members"])
        # Collision/individual nodes are never pulled into a grouped stem.
        for node_id, parcel in by_id.items():
            if node_id in zone_ids:
                assert parcel["grouped"] is True and parcel["labelHidden"] is True
            else:
                assert parcel["grouped"] is False
                assert parcel["labelText"] and not parcel["collision"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_collision_and_long_labels_stay_individual_and_unique(tmp_path):
    long_name = "7Networks_LH_DorsAttn_Postcentral_SubregionVeryLongTokenNameX_1"
    rois = pd.DataFrame(
        {
            "roi_id": ["g1", "g2", "roi-a", "roi-b", "solo"],
            "roi_name": [
                "7Networks_LH_DorsAttn_Post_1",
                "7Networks_LH_DorsAttn_Post_2",
                long_name,
                long_name,
                "7Networks_LH_Vis_3",
            ],
        }
    )
    adj = np.zeros((5, 5), dtype=float)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)):
        adj[a, b] = adj[b, a] = 1.0
    data = prepare_external_connectogram(adj, matrix_type="adjacency", rois=rois, inference_unit="edge")
    out = _run_group_driver(tmp_path, data, mode="full")
    fit = out["initial"]
    assert fit["overlaps"] == 0, fit["overlapSamples"]
    assert fit["zoneCount"] == 1
    zone = fit["zones"][0]
    assert zone["stem"] == "L_DorsAttn_Post"
    assert set(zone["members"]) == {"g1", "g2"}
    assert len(fit["arcs"]) == 1 and fit["arcs"][0]["stem"] == "L_DorsAttn_Post"
    by_id = {p["id"]: p for p in fit["parcels"]}
    for node_id in ("roi-a", "roi-b"):
        assert by_id[node_id]["collision"] is True
        assert by_id[node_id]["grouped"] is False
        assert f"({node_id})" in by_id[node_id]["labelText"]
    assert by_id["solo"]["grouped"] is False

    all_labels = out["allLabels"]
    assert all_labels["zoneCount"] == 0 and all_labels["arcs"] == []
    rendered = [p["labelText"] for p in all_labels["parcels"]]
    assert len(set(rendered)) == len(rendered) == 5
    for node_id in ("roi-a", "roi-b"):
        text = next(p["labelText"] for p in all_labels["parcels"] if p["id"] == node_id)
        assert text.startswith("L_") and text.endswith(f"_1 ({node_id})") and "\u2026" in text
    original = out["modes"]["original"]
    assert original["arcs"] == []
    rendered_original = [p["labelText"] for p in original["parcels"]]
    assert len(set(rendered_original)) == len(rendered_original) == 5
    for node_id in ("roi-a", "roi-b"):
        text = next(p["labelText"] for p in original["parcels"] if p["id"] == node_id)
        assert text.startswith("7Networks_LH_") and text.endswith(f"_1 ({node_id})") and "\u2026" in text
