"""NETSTAT-100 end-to-end tests: 2-entry UI, sidebar isolation, widget state survival,
public-mode restrictions, coordinate-free BNA matching, constant-ROI QC, and CLI/YAML export parity.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from conninfpy.atlas import AtlasInfo
from conninfpy.atlas.brainnetome import BrainnetomeReference
from conninfpy.cli import load_config, main as cli_main
from conninfpy.app.components.bna_annotation import _resolve_exact_bna_ids
from conninfpy.app.utils.cli_export import build_analyze_export_plan, build_draft_run_plan
from conninfpy.app.utils.workspace import DESIGN_TAB, RESULTS_TAB

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "conninfpy" / "app" / "streamlit_app.py"


# ---------------------------------------------------------------------------
# 1. Primary entries, sidebar isolation on Visualize, no Analyze atlas loaders
# ---------------------------------------------------------------------------

def test_two_primary_entries_and_visualize_sidebar_isolation(monkeypatch):
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception

    keys = {btn.key for btn in app.button}
    assert {"nav_entry_visualize", "nav_entry_analyze"} <= keys
    assert {"nav_step_1", "nav_step_2", "nav_step_3", "nav_docs_btn"} <= keys
    assert "nav_step_4" not in keys

    # Verify Analyze sidebar Advanced controls exist in Analyze mode
    assert any("Atlas metadata" in md.value for md in app.sidebar.markdown)
    assert "atlas_mode" in [r.key for r in app.sidebar.radio]

    # Starting directly in Visualize must NOT call Analyze atlas/context loaders
    atlas_calls = []
    prepare_calls = []
    context_calls = []
    with (
        patch("conninfpy.atlas.AtlasInfo.schaefer_100_yeo7", side_effect=lambda *a, **k: atlas_calls.append(a)),
        patch("conninfpy.atlas.AtlasInfo.schaefer_200_yeo7", side_effect=lambda *a, **k: atlas_calls.append(a)),
        patch("conninfpy.atlas.AtlasInfo.schaefer_400_yeo7", side_effect=lambda *a, **k: atlas_calls.append(a)),
        patch("conninfpy.atlas.AtlasInfo.bna_246", side_effect=lambda *a, **k: atlas_calls.append(a)),
        patch("conninfpy.app.utils.atlas_prepare.render_atlas_prepare_ui", side_effect=lambda *a, **k: prepare_calls.append(a)),
        patch("conninfpy.app.utils.workspace.render_analysis_context", side_effect=lambda *a, **k: context_calls.append(a)),
    ):
        vis_app = AppTest.from_file(str(APP), default_timeout=120)
        vis_app.session_state.entry_mode = "Visualize"
        vis_app.run()
        assert not vis_app.exception
        assert atlas_calls == []
        assert prepare_calls == []
        assert context_calls == []

    # Interactive click from Analyze -> Visualize omits Analyze sidebar & step buttons
    app.button(key="nav_entry_visualize").click().run()
    assert not app.exception
    assert app.session_state.entry_mode == "Visualize"

    vis_btn_keys = {btn.key for btn in app.button}
    assert "nav_step_1" not in vis_btn_keys
    assert "nav_step_2" not in vis_btn_keys
    assert "nav_step_3" not in vis_btn_keys

    sidebar_radio_keys = {r.key for r in app.sidebar.radio}
    assert "atlas_mode" not in sidebar_radio_keys
    assert not any("Atlas metadata" in md.value for md in app.sidebar.markdown)
    assert not any("Save & restore workspace" in exp.label for exp in app.sidebar.expander)
    # Visualize renders the external connectogram component (an expander), not an
    # analysis subheader or the Analyze sidebar.
    assert any("Connectogram from an external matrix" in e.label for e in app.expander)
    assert not app.subheader


# ---------------------------------------------------------------------------
# 2. Widget + uploaded-file state persistence across Visualize <-> Analyze
# ---------------------------------------------------------------------------

def test_mode_switching_preserves_widget_and_upload_state_without_autorun(monkeypatch):
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception

    # Customize Analyze sidebar & load ABIDE-mini -> go to Step 2 and tweak settings
    app.sidebar.radio(key="atlas_mode").set_value("No atlas metadata").run()
    next(r for r in app.radio if r.label == "Select Ingestion Method").set_value("Built-in data").run()
    next(b for b in app.button if b.label == "Load, Preprocess & Validate Data").click().run()
    assert not app.exception
    assert app.session_state.connectivity_data is not None

    app.button(key="nav_step_2").click().run()
    assert not app.exception
    direction_radio = app.radio(key="design:hypothesis_direction")
    # Direction labels are derived from the loaded contrast, so choose the
    # first prespecified one-sided option from the live widget options.
    one_sided = next(o for o in direction_radio.options if o.startswith("One-sided:"))
    direction_radio.set_value(one_sided).run()
    assert app.session_state.inference_result is None

    # Switch to Visualize and set Visualize options + multi-file upload state
    app.button(key="nav_entry_visualize").click().run()
    assert not app.exception
    app.radio(key="external_matrix_mode").set_value("Binary 0/1 adjacency matrix").run()
    app.radio(key="external_mode").set_value("Binary NIfTI masks").run()

    p_upload = BytesIO(b"0,0.01\n0.01,0\n")
    p_upload.name = "ext_p.csv"
    mask_upload = BytesIO(b"mask_bytes")
    mask_upload.name = "roi_01.nii.gz"
    # Keys match the real Visualize uploaders (single matrix + multi-file masks).
    app.session_state["_visualize_uploads"] = {
        "external_p": p_upload,
        "external_masks": [mask_upload],
    }
    app.run()
    assert not app.exception

    # Switch back to Analyze -> Verify Analyze widgets & loaded data survived, no auto inference
    app.button(key="nav_entry_analyze").click().run()
    assert not app.exception
    assert app.session_state.entry_mode == "Analyze"
    assert app.session_state.active_tab == DESIGN_TAB
    assert app.sidebar.radio(key="atlas_mode").value == "No atlas metadata"
    assert app.radio(key="design:hypothesis_direction").value == one_sided
    assert app.session_state.connectivity_data is not None
    assert app.session_state.inference_result is None

    # Switch back to Visualize -> Verify Visualize options and single + multi-file uploads survived!
    app.button(key="nav_entry_visualize").click().run()
    assert not app.exception
    assert app.radio(key="external_matrix_mode").value == "Binary 0/1 adjacency matrix"
    assert app.radio(key="external_mode").value == "Binary NIfTI masks"
    retained = app.session_state["_visualize_uploads"]
    assert retained["external_p"].name == "ext_p.csv"
    assert len(retained["external_masks"]) == 1
    assert retained["external_masks"][0].name == "roi_01.nii.gz"
    assert any("Retained upload" in c.value for c in app.caption)


# ---------------------------------------------------------------------------
# 3. Public-mode gating & local demos preserved
# ---------------------------------------------------------------------------

def test_public_mode_gates_visualize_and_limits_cloud_demos(monkeypatch):
    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    pub = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not pub.exception

    # Cloud picker in Analyze has ONLY ABIDE-mini and OpenClose (never NBS-Schizophrenia)
    next(r for r in pub.radio if r.label == "Select Ingestion Method").set_value("Built-in data").run()
    demo_select = next(s for s in pub.selectbox if s.label == "Select Template Structure")
    assert list(demo_select.options) == ["ABIDE-mini", "OpenClose"]

    # Visualize in public mode shows honest local-use notice and NO upload controls
    pub.button(key="nav_entry_visualize").click().run()
    assert not pub.exception
    assert any("disabled in public mode" in info.value.lower() for info in pub.info)
    assert any("conninfpy app" in info.value for info in pub.info)
    assert len(pub.get("file_uploader")) == 0

    # Local mode keeps NBS-Schizophrenia alongside ABIDE-mini and OpenClose
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    loc = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not loc.exception
    next(r for r in loc.radio if r.label == "Select Ingestion Method").set_value("Built-in data").run()
    loc_demo = next(s for s in loc.selectbox if s.label == "Select Template Structure")
    assert {"ABIDE-mini", "OpenClose", "NBS-Schizophrenia"} <= set(loc_demo.options)


# ---------------------------------------------------------------------------
# 4. Collapsed Advanced expanders & pre-launch constant-ROI QC
# ---------------------------------------------------------------------------

def test_step2_collapsed_advanced_and_constant_roi_qc(monkeypatch):
    monkeypatch.delenv("CONNINFPY_PUBLIC_MODE", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    next(r for r in app.radio if r.label == "Select Ingestion Method").set_value("Built-in data").run()
    next(b for b in app.button if b.label == "Load, Preprocess & Validate Data").click().run()
    app.button(key="nav_step_2").click().run()
    assert not app.exception

    # ABIDE-mini has constant ROI 82 on obs 191 -> pre-launch QC notice visible before run
    qc_text = " ".join(
        [w.value for w in app.warning] + [i.value for i in app.info] + [c.value for c in app.caption]
    )
    assert "constant" in qc_text.lower() or "82" in qc_text

    # Advanced sections start collapsed
    adv_expanders = [e for e in app.expander if e.label.startswith("Advanced:")]
    assert adv_expanders, "Expected collapsed Advanced: expanders on Step 2"
    assert all(e.proto.expanded is False for e in adv_expanders)


# ---------------------------------------------------------------------------
# 5. Coordinate-free BNA exact matching vs arbitrary numeric atlas rejection
# ---------------------------------------------------------------------------

def _synthetic_bna_ref(tmp_path: Path) -> BrainnetomeReference:
    import nibabel as nib

    rows = [
        {
            "roi_id": rid,
            "name": name,
            "hemisphere": hemi,
            "homolog_id": hom,
            "code": f"C_{rid}",
            "description": f"Synthetic {name}",
            "gyrus": "SFG",
            "gyrus_name": "Superior Frontal Gyrus",
            "lobe": "Frontal",
            "structure": "cortex",
            "yeo7_id": 6,
            "yeo7": "Frontoparietal",
            "yeo17_id": 12,
            "yeo17": "Control A",
            "x": x,
            "y": 15.0,
            "z": 54.0,
        }
        for rid, name, hemi, hom, x in (
            (1, "A8m_L", "L", 2, -5.0),
            (2, "A8m_R", "R", 1, 7.0),
            (3, "A8dl_L", "L", 4, -18.0),
            (4, "A8dl_R", "R", 3, 18.0),
        )
    ]
    regions = pd.DataFrame(rows).set_index("roi_id")
    vol = np.zeros((5, 1, 1), dtype=np.int16)
    vol[0, 0, 0], vol[1, 0, 0], vol[2, 0, 0], vol[3, 0, 0] = 1, 2, 3, 4
    return BrainnetomeReference(
        regions=regions,
        label_image=nib.Nifti1Image(vol, np.eye(4)),
        data_dir=tmp_path,
        cache_dir=tmp_path,
        profiles=None,
        provenance={"atlas": "synthetic BNA fixture"},
    )


def test_coordinate_free_bna_matching_rejects_arbitrary_numeric_atlases(tmp_path: Path):
    ref = _synthetic_bna_ref(tmp_path)

    # Coordinate-less atlas with canonical BNA region names succeeds cleanly
    bna_named = AtlasInfo(labels=["A8m_L", "A8m_R", "A8dl_L", "A8dl_R"], networks=["FP", "FP", "FP", "FP"])
    assert _resolve_exact_bna_ids(bna_named, ref) == [1, 2, 3, 4]

    # Coordinate-less atlas with arbitrary numeric labels ["1","2","3","4"] & no BNA provenance is NOT guessed
    arbitrary_numeric = AtlasInfo(labels=["1", "2", "3", "4"], networks=["N1", "N1", "N2", "N2"], source="custom.csv")
    arbitrary_numeric.label_ids = [1, 2, 3, 4]
    assert _resolve_exact_bna_ids(arbitrary_numeric, ref) is None

    # App rendering with coordinate-less BNA named atlas exposes bna_region support without coords
    from conninfpy.results import InferenceResult

    p = np.ones((4, 4))
    p[0, 1] = p[1, 0] = 0.01
    stat = np.array([[0, 4.0, 0, 0], [4.0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    res = InferenceResult(p, np.ones((4, 4)), method="tstat", stat_positive=stat, stat_negative=np.zeros((4, 4)))

    with patch("conninfpy.app.components.bna_annotation._reference", return_value=ref):
        app_bna = AppTest.from_file(str(APP), default_timeout=120)
        app_bna.session_state.connectivity_data = np.zeros((4, 4, 4))
        app_bna.session_state.pheno_df = pd.DataFrame({"subject_id": ["a", "b", "c", "d"], "group": [0, 0, 1, 1]})
        app_bna.session_state.loaded_reference_atlas = bna_named
        app_bna.session_state.loaded_atlas_signature = "fixture bna_named"
        app_bna.session_state.loaded_settings_hash = "fixture data"
        app_bna.session_state.inference_result = res
        app_bna.session_state.edges_df = res.significant_edges(atlas=bna_named)
        app_bna.session_state.run_plan = {
            "method": "tstat",
            "alpha": 0.05,
            "loaded_settings_hash": "fixture data",
            "active_atlas_signature": "fixture bna_named",
        }
        app_bna.session_state.active_tab = RESULTS_TAB
        app_bna.run()
        assert not app_bna.exception
        roi_source = next(r for r in app_bna.radio if r.label == "ROI signal source")
        assert roi_source.value == "bna_region"
        assert "Exact Brainnetome regions" in roi_source.options

        # Arbitrary numeric atlas without coords shows missing-metadata warning (never guesses BNA)
        app_arb = AppTest.from_file(str(APP), default_timeout=120)
        app_arb.session_state.connectivity_data = np.zeros((4, 4, 4))
        app_arb.session_state.pheno_df = pd.DataFrame({"subject_id": ["a", "b", "c", "d"], "group": [0, 0, 1, 1]})
        app_arb.session_state.loaded_reference_atlas = arbitrary_numeric
        app_arb.session_state.loaded_atlas_signature = "fixture arbitrary"
        app_arb.session_state.loaded_settings_hash = "fixture data"
        app_arb.session_state.inference_result = res
        app_arb.session_state.edges_df = res.significant_edges(atlas=arbitrary_numeric)
        app_arb.session_state.run_plan = {
            "method": "tstat",
            "alpha": 0.05,
            "loaded_settings_hash": "fixture data",
            "active_atlas_signature": "fixture arbitrary",
        }
        app_arb.session_state.active_tab = RESULTS_TAB
        app_arb.run()
        assert not app_arb.exception
        assert any("exact Brainnetome region identities" in w.value for w in app_arb.warning)


# ---------------------------------------------------------------------------
# 6. CLI & analysis.yaml export accuracy and real CLI dry-run parity
# ---------------------------------------------------------------------------

def test_cli_yaml_export_accuracy_and_cli_dry_run_parity(tmp_path: Path):
    # (A) Manifest-backed ABIDE-mini -> replayable analysis.yaml validated by conninfpy.cli
    run_plan = build_draft_run_plan(
        question_choice="Group Difference",
        design_family="glm",
        method="tfnbs",
        alpha=0.05,
        n_permutations=250,
        seed=77,
        data_kind="correlation",
        # Real ABIDE-mini phenotype columns (the app renames DX_GROUP/AGE_AT_SCAN/SEX/SITE_ID).
        group_col="group_interest",
        reference_group="autism",
        target_group="healthy_control",
        confound_vars=["Age", "Sex"],
        site_col="site",
        site_recipe="combat_site_dummies_glm",
        harmonize="combat_site_dummies_glm",
        tested_tail="positive",
        operator_kwargs={"e": 0.5, "h": 2.0, "start_thres": 1.0, "n": None},
    )
    abide_info = {
        "name": "ABIDE-mini",
        "mode": "Built-in Demo Dataset",
        "dataset_choice": "ABIDE-mini",
        "cohort": "ABIDE-mini",
        "manifest_file": "datasets/abide_mini.yaml",
        "loader_provenance": {
            "data_path": "datasets/demo/ABIDE_mini/abide_mini.npz",
            "pheno_csv_path": "datasets/demo/ABIDE_mini/ABIDE1_Phenotypic_mini.csv",
        },
        "source_files": {},
        "fisher_history": {"applied": False},
    }
    preflight = {"source_observations": 200, "removed_missing_connectivity": 1}
    connectivity_qc = {"constant_rois": [82]}

    yaml_plan = build_analyze_export_plan(
        run_plan,
        abide_info,
        project_root=REPO,
        preflight=preflight,
        connectivity_qc=connectivity_qc,
        public_mode=False,
        out_dir=str(tmp_path / "yaml_out"),
    )

    assert yaml_plan.yaml_status == "replayable", yaml_plan.yaml_reasons
    assert yaml_plan.yaml_command is not None and "conninfpy run analysis.yaml" in yaml_plan.yaml_command
    assert yaml_plan.analysis_yaml is not None
    # ABIDE-mini is a stacked NPZ, so compare CLI accurately reports unavailable
    assert yaml_plan.compare_status == "unavailable"
    assert yaml_plan.compare_command is None
    assert yaml_plan.compare_reasons

    assert yaml_plan.summary["covariates"] == ["Age", "Sex"]
    assert "combat_site_dummies_glm" in yaml_plan.summary["site_policy"]
    assert yaml_plan.summary["exclusions"]["removed_missing_connectivity"] == 1
    assert yaml_plan.summary["exclusions"]["constant_rois"] == [82]
    assert yaml_plan.summary["seed"] == 77
    assert yaml_plan.summary["inference_method"] == "tfnbs"

    yaml_file = tmp_path / "analysis.yaml"
    yaml_file.write_text(yaml_plan.analysis_yaml, encoding="utf-8")
    loaded_cfg = load_config(yaml_file)
    # Real CLI config parsing: exported model/parameters match the UI summary,
    # including paths, contrast direction and settings.
    assert loaded_cfg == yaml_plan.yaml_config
    assert Path(loaded_cfg["data"]).resolve() == (REPO / abide_info["manifest_file"]).resolve()
    assert loaded_cfg["design"]["interest"] == "group_interest"
    assert loaded_cfg["design"]["interest_reference"] == "autism"
    assert loaded_cfg["design"]["confounds"] == yaml_plan.summary["covariates"]
    assert loaded_cfg["design"]["sites"] == "site"
    assert loaded_cfg["design"]["harmonize"] == "combat_site_dummies_glm"
    inference = loaded_cfg["inference"]
    assert inference["method"] == yaml_plan.summary["inference_method"]
    assert inference["rng"] == yaml_plan.summary["seed"] == 77
    assert inference["n_permutations"] == yaml_plan.summary["n_permutations"] == 250
    assert inference["tested_tail"] == "positive"
    assert "one-sided (positive)" in yaml_plan.summary["contrast"]
    assert loaded_cfg["alpha"] == yaml_plan.summary["alpha"] == 0.05
    assert cli_main(["run", str(yaml_file), "--out", str(tmp_path / "yaml_run"), "--dry-run"]) == 0

    # (B) An independent matrix-directory `conninfpy compare` dry-run parity check
    # is intentionally NOT run here: it would require generating a new dataset,
    # outside the screened inputs for these tasks. Recorded as unverified in the
    # NETSTAT-100 evidence; (A) covers real CLI/YAML equivalence via load_config
    # plus `conninfpy run --dry-run` on the agreed ABIDE-mini manifest.

    # (C) Unavailable cases must NOT fabricate runnable CLI commands
    upload_plan = build_analyze_export_plan(
        run_plan,
        {"name": "Uploaded", "mode": "Upload data", "loader_provenance": {}},
        project_root=REPO,
        public_mode=True,
    )
    assert upload_plan.yaml_command is None
    assert upload_plan.compare_command is None
    assert upload_plan.yaml_reasons and upload_plan.compare_reasons

    # Edge mask / sensitivity grid must disclose non-replayability honestly
    masked_plan = dict(run_plan)
    masked_plan["edge_mask"] = {"kind": "custom"}
    masked_plan["run_sensitivity"] = True
    restricted = build_analyze_export_plan(masked_plan, abide_info, project_root=REPO)
    assert restricted.yaml_command is None
    assert restricted.compare_command is None
    assert restricted.yaml_status != "replayable"
    assert any("edge mask" in r.lower() or "grid" in r.lower() for r in restricted.yaml_reasons)

    # Available-case missing handling with an uncaptured coverage limit is a blocker
    available_plan = dict(run_plan)
    available_plan["missing_policy"] = "available_case"
    unavailable = build_analyze_export_plan(available_plan, abide_info, project_root=REPO)
    assert unavailable.yaml_command is None
    assert unavailable.compare_command is None
    assert any("available-case" in r.lower() or "min_coverage" in r.lower()
               for r in unavailable.yaml_reasons)
