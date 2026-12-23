"""The SUIT cerebellum in projected connectograms, the app and saved sessions."""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conninfpy.atlas.resources import atlas_resource_available, cerebellar_atlas_available
from conninfpy.plot.explorer import explorer_payload
from conninfpy.plot.external import has_cerebellum, plot_external_connectogram, prepare_external_connectogram

APP = Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py"
_HAS_ATLASES = cerebellar_atlas_available() and all(
    atlas_resource_available(name) for name in ("BN_Atlas_246_1mm.nii.gz", "bna246.csv", "bna246_hierarchy.csv")
)
needs_atlases = pytest.mark.skipif(not _HAS_ATLASES, reason="Brainnetome/SUIT atlases not in the local cache")

COORDS = pd.DataFrame(
    {
        "roi_id": ["1", "2", "3", "4"],
        "roi_name": ["left VI", "right Crus II", "vermis", "left hand area"],
        "x": [-24.0, 28.0, 0.0, -40.0],
        "y": [-60.0, -70.0, -60.0, -22.0],
        "z": [-26.0, -40.0, -25.0, 54.0],
        "radius_mm": [6.0] * 4,
    }
)
MATRIX = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)


def _prepare(**kwargs):
    return prepare_external_connectogram(
        MATRIX, matrix_type="adjacency", rois=COORDS, project_to="bna", space="MNI152NLin6Asym", **kwargs
    )


def test_availability_needs_every_cerebellar_file(tmp_path):
    assert cerebellar_atlas_available(atlas_dir=tmp_path) is False


def test_cerebellum_is_rejected_without_projection():
    with pytest.raises(ValueError, match="only valid with projection"):
        prepare_external_connectogram(
            MATRIX, matrix_type="adjacency", rois=COORDS[["roi_id", "roi_name"]], cerebellum="anatom"
        )


@needs_atlases
def test_default_projection_stays_pure_brainnetome():
    data = _prepare()
    assert len(data.regions) == 246 and not has_cerebellum(data)
    assert data.nodes["projection_label"].tolist()[:3] == ["unassigned"] * 3
    assert data.nodes["bna_id"].notna().tolist() == [False, False, False, True]
    assert "SUIT" not in explorer_payload(data)["title"]


@needs_atlases
def test_cerebellar_points_are_placed_and_cortex_is_unchanged():
    plain, data = _prepare(), _prepare(cerebellum="anatom")
    assert has_cerebellum(data)
    assert data.nodes["projection_label"].tolist()[:2] == ["Left_VI", "Right_CrusII"]
    assert data.nodes["bna_lobe"].tolist() == ["Cerebellum"] * 3 + ["Parietal"]
    assert data.nodes["bna_hemisphere"].tolist() == ["L", "R", "M", "L"]
    assert data.nodes["projection_label"][3] == plain.nodes["projection_label"][3]
    assert data.nodes["coverage"][3] == pytest.approx(plain.nodes["coverage"][3])
    ax = plot_external_connectogram(data)
    plt.close(ax.figure)


@needs_atlases
def test_interactive_circle_keeps_midline_vermis_regions():
    payload = explorer_payload(_prepare(cerebellum="anatom"))
    drawn = {p["node"]: p["side"] for p in payload["parcels"] if p["kind"] == "node"}
    assert drawn == {0: "L", 1: "R", 2: "M", 3: "L"}
    assert "SUIT cerebellum" in payload["title"]
    assert len(payload["edges"]) == 3


@needs_atlases
def test_saved_session_restores_the_cerebellum():
    from conninfpy.app.utils import workspace_io
    from conninfpy.atlas.brainnetome import BrainnetomeReference
    from conninfpy.interpret.annotate import annotate_rois

    xyz = COORDS[["x", "y", "z"]].to_numpy()
    for choice, expected in ((None, 246), ("anatom", 280)):
        ref = BrainnetomeReference.load(profiles=False, cerebellum=choice)
        rois = annotate_rois(xyz, reference=ref, radius_mm=6)
        codec = workspace_io._Codec()
        node = codec.encode({"rois": rois, "cerebellum": choice == "anatom"})
        restored = workspace_io._Decoder(codec.arrays).decode(node)
        assert restored["rois"].reference.n_regions == expected
        assert restored["cerebellum"] is (choice == "anatom")


class _Upload(io.BytesIO):
    def __init__(self, content, name):
        super().__init__(content)
        self.name, self.size = name, len(content)


def _visualize_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=240)
    at.session_state["entry_mode"] = "Visualize"
    matrix = "\n".join(",".join(f"{v:g}" for v in row) for row in MATRIX).encode()
    at.session_state["_visualize_uploads"] = {
        "vz_matrix": _Upload(matrix, "matrix.csv"),
        "vz_coords": _Upload(COORDS.to_csv(index=False).encode(), "coordinates.csv"),
    }
    at.run()
    at.selectbox(key="vz_source").set_value("MNI sphere coordinates").run()
    at.radio(key="vz_target").set_value("Brainnetome 246").run()
    return at


@needs_atlases
def test_visualize_offers_the_cerebellum_and_follows_the_choice():
    at = _visualize_app()
    assert at.checkbox(key="vz_cerebellum").value is True
    at.checkbox(key="vz_radius_column").set_value(True).run()
    at.selectbox(key="vz_space").set_value("MNI152NLin6Asym").run()
    for box in [c for c in at.checkbox if c.label.startswith("I confirm these")]:
        box.set_value(True).run()
    assert not at.exception, [e.message for e in at.exception]
    assert has_cerebellum(at.session_state["visualize_result"])
    at.checkbox(key="vz_cerebellum").set_value(False).run()
    for box in [c for c in at.checkbox if c.label.startswith("I confirm these") and not c.value]:
        box.set_value(True).run()
    assert not has_cerebellum(at.session_state["visualize_result"])


def test_visualize_explains_a_missing_cerebellar_atlas(monkeypatch):
    monkeypatch.setattr("conninfpy.atlas.resources.cerebellar_atlas_available", lambda **_: False)
    at = _visualize_app()
    assert not at.exception
    assert not [c for c in at.checkbox if c.key == "vz_cerebellum"]
    assert any("--atlas suit" in c.value for c in at.caption)
