from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from conninfpy.app.utils.manifest_draft import (
    apply_review_to_manifest,
    inspect_study_draft,
    validate_manifest_draft,
)
from conninfpy.app.utils.study_examples import STUDY_EXAMPLES, study_example_bytes


def _extract_example(example, destination: Path) -> Path:
    payload = study_example_bytes(example)
    assert payload.startswith(b"PK")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert all(not name.startswith("/") and ".." not in Path(name).parts for name in archive.namelist())
        archive.extractall(destination)
    root = destination / example.directory
    assert root.is_dir()
    assert (root / "participants.tsv").is_file()
    assert (root / "atlas.csv").is_file()
    return root


@pytest.mark.parametrize("example", STUDY_EXAMPLES, ids=lambda example: example.key)
def test_extracted_synthetic_example_passes_inspection_and_preflight(example, tmp_path: Path) -> None:
    root = _extract_example(example, tmp_path)
    atlas_image = root / "atlas.nii.gz"
    inspection = inspect_study_draft(
        root,
        atlas_metadata_path=str(root / "atlas.csv"),
        atlas_image_path=str(atlas_image) if atlas_image.exists() else None,
        dataset_name=f"Synthetic {example.key} format example",
    )

    assert inspection.ready_for_manifest, inspection.checklist
    assert inspection.detected_loader == example.loader
    assert inspection.n_subjects == len(inspection.pheno_records)
    assert all(row["match"] == "exact" for row in inspection.pheno_records)
    assert not inspection.unmatched_pheno_ids
    expected_confirmations = ["atlas", "pairing"] if example.key == "fmriprep" else ["atlas"]
    assert inspection.required_confirmations == expected_confirmations
    if example.key == "fmriprep":
        assert all(record["pair"] for record in inspection.file_records)
        assert "rest" in inspection.conditions

    manifest = apply_review_to_manifest(
        inspection,
        inspection.manifest_dict,
        inspection.pheno_records,
    )
    manifest["params"]["atlas_order_confirmed"] = True
    if example.key == "fmriprep":
        manifest["params"]["missing_confounds_accepted"] = False
    _, preview = validate_manifest_draft(manifest, source_root=root)
    assert preview.n_observations == inspection.n_subjects

    assert f"select the exact folder `{example.directory}/`" in example.guidance
    assert "atlas identity and ROI order" in example.guidance
    assert "Synthetic format example only" in example.guidance
    if example.key == "fmriprep":
        assert "for every retained BOLD" in example.guidance


def test_your_data_renders_four_synthetic_downloads_and_cloud_restrictions(monkeypatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "conninfpy" / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()
    next(radio for radio in app.radio if radio.label == "What would you like to do?").set_value("Your data").run()
    assert not app.exception
    downloads = [element for element in app.get("download_button") if element.label.startswith("Download synthetic")]
    assert len(downloads) == 4
    labels = {expander.label for expander in app.get("expander")}
    assert {example.title for example in STUDY_EXAMPLES} <= labels
    markdown = "\n".join(element.value for element in app.markdown)
    for example in STUDY_EXAMPLES:
        assert f"select the exact folder `{example.directory}/`" in markdown

    monkeypatch.setenv("CONNINFPY_PUBLIC_MODE", "1")
    public = AppTest.from_file(str(app_path), default_timeout=120).run()
    next(radio for radio in public.radio if radio.label == "What would you like to do?").set_value("Your data").run()
    assert not public.exception
    assert not any(radio.label == "Study input" for radio in public.radio)
    assert not any(button.key == "btn_inspect_folder_manifest" for button in public.button)
    public_downloads = [element for element in public.get("download_button") if element.label.startswith("Download synthetic")]
    assert len(public_downloads) == 4
