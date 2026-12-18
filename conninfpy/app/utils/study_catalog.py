"""Offline discovery and safe preparation for the extracted ConnInfPy study bundle."""

from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class AnalysisPreset:
    key: str
    label: str
    path: Path
    design: dict[str, Any]
    inference: dict[str, Any]

    @property
    def contrast(self) -> str:
        design_type = self.design.get("type")
        levels = list(self.design.get("levels") or [])
        if design_type in {"paired", "two-sample"} and len(levels) == 2:
            return f"{levels[1]} − {levels[0]}"
        if design_type == "glm":
            interest = self.design.get("interest")
            names = interest if isinstance(interest, list) else [interest]
            return "Continuous effect of " + ", ".join(str(name) for name in names)
        return str(design_type or "Custom design")


@dataclass(frozen=True)
class PairingInfo:
    n_subjects: int
    baseline: str
    target: str
    subject_ids_sample: tuple[str, ...]
    order_source: str
    session_detail: str | None = None

    @property
    def assumption(self) -> str:
        return (
            "Positional pairing: the arrays contain no independent participant identities. "
            f"Both conditions use `{self.order_source}` in the same upstream row order."
        )


@dataclass(frozen=True)
class StudyVariant:
    key: str
    study: str
    title: str
    atlas: str
    root: Path
    manifest_path: Path
    manifest: dict[str, Any]
    presets: tuple[AnalysisPreset, ...]
    issues: tuple[str, ...] = ()
    preparation_required: bool = False
    pairing: PairingInfo | None = None
    n_subjects: int | None = None
    n_observations: int | None = None
    n_rois: int | None = None

    @property
    def loadable(self) -> bool:
        return not self.issues and not self.preparation_required


@dataclass(frozen=True)
class StudyCatalog:
    root: Path
    variants: tuple[StudyVariant, ...]
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreparationResult:
    output_path: Path
    n_subjects: int
    n_rois: int
    warnings: tuple[str, ...] = field(default_factory=tuple)


_VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "abide_1": {
        "title": "ABIDE I PCP CC200",
        "loader": "NumpyLoader",
        "variants": (
            ("CC200", "manifest.yaml", (
                ("diagnosis", "Diagnosis (ASD − HC)", "analysis_diagnosis.yaml"),
                ("age", "Age (adjusted continuous GLM)", "analysis_age.yaml"),
            )),
        ),
    },
    "china_open_close": {
        "title": "China Open–Close",
        "loader": "ConditionTimeseriesArrayLoader",
        "variants": (
            ("Brainnetome-246", "manifest_brainnetome.yaml", (
                ("paired", "Open–Close (close − open, EC1)", "analysis_brainnetome.yaml"),
            )),
        ),
    },
    "ihb_open_close": {
        "title": "IHB Open–Close",
        "loader": "ConditionTimeseriesArrayLoader",
        "variants": (
            ("Brainnetome-246", "manifest_brainnetome.yaml", (
                ("paired", "Open–Close (close − open)", "analysis_brainnetome.yaml"),
            )),
            ("Schaefer-200", "manifest_schaefer200.yaml", (
                ("paired", "Open–Close (close − open)", "analysis_schaefer200.yaml"),
            )),
        ),
    },
}

_CATALOG_ATLAS_DECLARATIONS: dict[str, dict[str, Any]] = {
    "CC200": {"atlas_id": "cc200", "allow_unlabeled": True},
    "Brainnetome-246": {"atlas_id": "bna_246", "atlas_metadata": "BUILTIN:bna246.csv"},
    "Schaefer-200": {
        "atlas_id": "schaefer_200_yeo7",
        "atlas_metadata": "BUILTIN:schaefer200",
    },
}


def _yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a YAML mapping.")
    return value


def _study_kind(root: Path) -> str | None:
    if (root / "manifest.yaml").is_file():
        return "abide_1"
    for name in ("manifest_brainnetome.yaml", "manifest_schaefer200.yaml"):
        path = root / name
        if not path.is_file():
            continue
        try:
            site = _yaml_mapping(path).get("params", {}).get("site")
        except (OSError, ValueError, yaml.YAMLError):
            return None
        if site == "china":
            return "china_open_close"
        if site == "ihb":
            return "ihb_open_close"
    return None


def _inside(root: Path, raw: Any, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty relative path.")
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must stay inside the selected study folder.")
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def _read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise ValueError(f"Subject order file is empty: {path.name}.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Subject order file contains duplicate IDs: {path.name}.")
    return ids


def _array_shape(path: Path) -> tuple[int, ...]:
    array = np.load(path, allow_pickle=False, mmap_mode="r")
    return tuple(int(value) for value in array.shape)


def _load_presets(
    root: Path,
    manifest_name: str,
    specs: tuple[tuple[str, str, str], ...],
) -> tuple[AnalysisPreset, ...]:
    presets = []
    for key, label, filename in specs:
        path = root / filename
        if not path.is_file():
            continue
        try:
            config = _yaml_mapping(path)
            design = config.get("design")
            inference = config.get("inference")
            if config.get("data") != manifest_name:
                raise ValueError(f"data must be {manifest_name!r}.")
            if not isinstance(design, dict) or not isinstance(inference, dict):
                raise ValueError("design and inference must be mappings.")
            if design.get("type") not in {"paired", "two-sample", "glm"}:
                raise ValueError(f"Unsupported design type {design.get('type')!r}.")
            if design.get("type") in {"paired", "two-sample"}:
                levels = design.get("levels")
                if not isinstance(levels, list) or len(levels) != 2 or levels[0] == levels[1]:
                    raise ValueError("Exactly two distinct ordered levels are required.")
            if design.get("type") == "glm" and not design.get("interest"):
                raise ValueError("A GLM preset requires design.interest.")
            preset = AnalysisPreset(key, label, path, design, inference)
            design_widget_values(preset)
        except (OSError, ValueError, TypeError, yaml.YAMLError):
            continue
        presets.append(preset)
    return tuple(presets)


def _abide_readiness(
    root: Path,
    manifest: dict[str, Any],
    issues: list[str],
) -> tuple[bool, int | None, int | None]:
    paths = manifest.get("paths") or {}
    params = manifest.get("params") or {}
    checks = manifest.get("checks") or {}
    if params.get("data_kind") != "fisher_z":
        issues.append("ABIDE manifest must declare params.data_kind: fisher_z.")
    try:
        pheno_path = _inside(root, paths.get("pheno_path"), "paths.pheno_path")
        output_path = _inside(root, paths.get("data_path"), "paths.data_path")
    except ValueError as exc:
        issues.append(str(exc))
        return False, None, None
    if output_path.name != "connectivity_z.npy":
        issues.append("ABIDE paths.data_path must name connectivity_z.npy.")
    if not pheno_path.is_file():
        issues.append(f"Missing phenotype file: {pheno_path.name}.")
        return False, None, None
    try:
        pheno = pd.read_csv(pheno_path)
    except Exception as exc:
        issues.append(f"Cannot read {pheno_path.name}: {exc}")
        return False, None, None
    if "subject_id" not in pheno:
        issues.append("ABIDE phenotypes.csv requires subject_id in array row order.")
        return False, None, None
    ids = pheno["subject_id"].astype(str).tolist()
    if not ids or len(ids) != len(set(ids)):
        issues.append("ABIDE subject_id values must be non-empty and unique.")
        return False, None, None
    n_rois = checks.get("expected_rois")
    if not isinstance(n_rois, int) or n_rois < 2:
        issues.append("ABIDE checks.expected_rois must be an integer of at least two.")
        return False, None, None
    expected_files = [root / "timeseries" / f"{subject_id}.npy" for subject_id in ids]
    missing = [path.name for path in expected_files if not path.is_file()]
    if missing:
        issues.append(f"Missing {len(missing)} ABIDE time-series files; first: {missing[0]}.")
    actual_files = sorted((root / "timeseries").glob("*.npy"))
    extras = [path.name for path in actual_files if path not in expected_files]
    if extras:
        issues.append(f"Unmatched time-series files conflict with phenotype order; first: {extras[0]}.")
    for path in expected_files:
        if not path.is_file():
            continue
        try:
            shape = _array_shape(path)
        except Exception as exc:
            issues.append(f"Cannot inspect {path.name}: {exc}")
            continue
        if len(shape) != 2 or shape[0] < 2 or shape[1] != n_rois:
            issues.append(f"{path.name} must have shape (timepoints, {n_rois}); got {shape}.")
    if output_path.is_file():
        try:
            shape = _array_shape(output_path)
            if shape != (len(ids), n_rois, n_rois):
                issues.append(
                    f"Existing connectivity_z.npy has shape {shape}; expected {(len(ids), n_rois, n_rois)}. "
                    "It will not be overwritten."
                )
        except Exception as exc:
            issues.append(f"Existing connectivity_z.npy is unreadable and will not be overwritten: {exc}")
        return False, len(ids), n_rois
    return not issues, len(ids), n_rois


def _open_close_readiness(
    study: str,
    root: Path,
    manifest: dict[str, Any],
    issues: list[str],
) -> tuple[PairingInfo | None, int | None]:
    paths = manifest.get("paths") or {}
    params = manifest.get("params") or {}
    try:
        data_dir = _inside(root, paths.get("data_dir"), "paths.data_dir")
        order_path = _inside(root, paths.get("subject_order_path"), "paths.subject_order_path")
    except ValueError as exc:
        issues.append(str(exc))
        return None, None
    if not order_path.is_file():
        issues.append(f"Missing subject order file: {order_path.name}.")
        return None, None
    try:
        ids = _read_ids(order_path)
    except (OSError, ValueError) as exc:
        issues.append(str(exc))
        return None, None
    for other in sorted(root.glob("*subject*order*.txt")):
        if other == order_path or not other.is_file():
            continue
        try:
            other_ids = _read_ids(other)
        except (OSError, ValueError) as exc:
            issues.append(f"Cannot verify additional subject-order evidence in {other.name}: {exc}")
            continue
        if other_ids != ids:
            issues.append(
                f"Conflicting subject-order evidence: {other.name} differs from {order_path.name}. "
                "Positional pairing is not accepted."
            )
    conditions = params.get("conditions")
    if conditions != ["open", "close"]:
        issues.append("Open–Close manifest params.conditions must be [open, close].")
        return None, None
    shapes: dict[str, tuple[int, ...]] = {}
    for condition in conditions:
        try:
            filename = str(params["file_template"]).format(
                site=params["site"],
                condition=condition,
                atlas_token=params["atlas_token"],
                strategy=params.get("strategy", "4"),
                gsr=params.get("gsr", "GSR"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"Invalid file template: {exc}")
            return None, None
        path = data_dir / filename
        if not path.is_file():
            issues.append(f"Missing {condition} data file: {filename}.")
            continue
        try:
            shapes[condition] = _array_shape(path)
        except Exception as exc:
            issues.append(f"Cannot inspect {filename}: {exc}")
    if len(shapes) != 2:
        return None, None
    open_shape = shapes["open"]
    close_shape = shapes["close"]
    if len(open_shape) != 3 or len(close_shape) not in {3, 4}:
        issues.append(f"Open must be 3D and close 3D/4D; got {open_shape} and {close_shape}.")
        return None, None
    if open_shape[:3] != close_shape[:3]:
        issues.append(f"Condition shapes conflict: open {open_shape}, close {close_shape}.")
    if open_shape[0] != len(ids):
        issues.append(f"Arrays contain {open_shape[0]} rows but {order_path.name} contains {len(ids)} IDs.")
    keep_rois = params.get("keep_rois")
    if not isinstance(keep_rois, list) or not keep_rois or len(keep_rois) != len(set(keep_rois)):
        issues.append("Open–Close params.keep_rois must be a non-empty unique list.")
        return None, None
    if any(not isinstance(value, int) or value < 1 or value > open_shape[2] for value in keep_rois):
        issues.append("Open–Close params.keep_rois contains a position outside the array ROI axis.")
    expected_rois = (manifest.get("checks") or {}).get("expected_rois")
    if expected_rois != len(keep_rois):
        issues.append("checks.expected_rois must equal the number of retained ROI positions.")
    session_detail = None
    if study == "china_open_close":
        if len(close_shape) != 4 or close_shape[3] < 2:
            issues.append(f"China close data must contain EC1 and EC2 on the last axis; got {close_shape}.")
        if params.get("close_session_policy") != "first":
            issues.append("China preset requires close_session_policy: first so EC1, not EC2, is analysed.")
        session_detail = "China EC1 is the first close-run slice; EC2 is not included in this design."
    pairing = PairingInfo(
        n_subjects=len(ids),
        baseline="open",
        target="close",
        subject_ids_sample=tuple(ids[:5]),
        order_source=order_path.name,
        session_detail=session_detail,
    )
    return pairing, len(keep_rois)


def _inspect_study(root: Path, study: str) -> tuple[StudyVariant, ...]:
    spec = _VARIANT_SPECS[study]
    variants = []
    for atlas, manifest_name, preset_specs in spec["variants"]:
        path = root / manifest_name
        if not path.is_file():
            continue
        issues: list[str] = []
        try:
            manifest = _yaml_mapping(path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            manifest = {}
            issues.append(f"Cannot parse {manifest_name}: {exc}")
        if manifest.get("loader") != spec["loader"]:
            issues.append(f"{manifest_name} must use the registered {spec['loader']} loader.")
        if manifest:
            declaration = _CATALOG_ATLAS_DECLARATIONS[atlas]
            metadata = manifest.setdefault("metadata", {})
            metadata.setdefault("atlas_name", atlas)
            metadata.setdefault("atlas_id", declaration["atlas_id"])
            if declaration.get("atlas_metadata"):
                manifest.setdefault("paths", {}).setdefault(
                    "atlas_metadata", declaration["atlas_metadata"]
                )
            if declaration.get("allow_unlabeled"):
                manifest.setdefault("params", {}).setdefault("allow_unlabeled_rois", True)
        presets = _load_presets(root, manifest_name, preset_specs) if manifest else ()
        pairing = None
        n_subjects = None
        n_observations = None
        n_rois = None
        preparation_required = False
        if manifest.get("loader") == spec["loader"]:
            if study == "abide_1":
                ready, n_subjects, n_rois = _abide_readiness(root, manifest, issues)
                preparation_required = ready
                n_observations = n_subjects
            else:
                pairing, n_rois = _open_close_readiness(study, root, manifest, issues)
                n_subjects = pairing.n_subjects if pairing else None
                n_observations = 2 * n_subjects if n_subjects is not None else None
        variants.append(StudyVariant(
            key=f"{study}:{atlas}",
            study=study,
            title=spec["title"],
            atlas=atlas,
            root=root,
            manifest_path=path,
            manifest=manifest,
            presets=presets,
            issues=tuple(issues),
            preparation_required=preparation_required,
            pairing=pairing,
            n_subjects=n_subjects,
            n_observations=n_observations,
            n_rois=n_rois,
        ))
    return tuple(variants)


def discover_study_catalog(path: str | os.PathLike[str]) -> StudyCatalog:
    """Discover known studies without executing or importing anything from the data folder."""
    source = Path(path).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Catalogue folder not found: {source}")
    direct = _study_kind(source)
    candidates = [(source, direct)] if direct else [
        (source / name, name)
        for name in _VARIANT_SPECS
        if (source / name).is_dir()
    ]
    variants = tuple(
        variant
        for candidate, study in candidates
        if study is not None
        for variant in _inspect_study(candidate, study)
    )
    if not variants:
        raise ValueError(
            "No recognized ConnInfPy study was found. Select the extracted bundle root "
            "or a study folder containing its bundled manifest."
        )
    return StudyCatalog(source, variants)


def prepare_abide_connectivity(
    variant: StudyVariant,
    progress: Callable[[int, int], None] | None = None,
) -> PreparationResult:
    """Build ABIDE Fisher-z matrices with package logic and atomically publish a complete stack."""
    if variant.study != "abide_1" or variant.manifest.get("loader") != "NumpyLoader":
        raise ValueError("Preparation is available only for the recognized ABIDE I bundle.")
    paths = variant.manifest["paths"]
    output = _inside(variant.root, paths.get("data_path"), "paths.data_path")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing ABIDE connectivity: {output}")
    pheno_path = _inside(variant.root, paths.get("pheno_path"), "paths.pheno_path")
    pheno = pd.read_csv(pheno_path)
    ids = pheno["subject_id"].astype(str).tolist()
    n_rois = int(variant.manifest["checks"]["expected_rois"])
    series_paths = [variant.root / "timeseries" / f"{subject_id}.npy" for subject_id in ids]
    missing = [path.name for path in series_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot prepare ABIDE; missing {len(missing)} time-series files: {missing[:3]}")

    from conninfpy._shared.arrays import fisher_r_to_z
    from conninfpy.connectivity import compute_connectivity

    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=".connectivity_z.",
        suffix=".npy",
        dir=output.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()
    messages: list[str] = []
    stack: np.memmap | None = None

    def _release() -> None:
        # Windows refuses to unlink an open file, so the mapping must be gone before the cleanup.
        nonlocal stack
        if stack is not None:
            mapping = getattr(stack, "_mmap", None)  # private in numpy's stubs, stable since numpy 1.x
            if mapping is not None:
                mapping.close()
            stack = None

    try:
        stack = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float64,
            shape=(len(ids), n_rois, n_rois),
        )
        for index, path in enumerate(series_paths):
            series = np.load(path, allow_pickle=False, mmap_mode="r")
            if series.ndim != 2 or series.shape[1] != n_rois:
                raise ValueError(f"{path.name} must have shape (timepoints, {n_rois}); got {series.shape}.")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                matrix = compute_connectivity(
                    series,
                    kind="correlation",
                    shrinkage=None,
                    standardize=True,
                    min_valid_tr=2,
                )
            transformed = fisher_r_to_z(matrix, handle_bounds=True, clip_r=0.999)
            np.fill_diagonal(transformed, 0.0)
            stack[index] = transformed
            messages.extend(str(item.message) for item in caught)
            if progress is not None:
                progress(index + 1, len(ids))
        stack.flush()
        _release()
        os.link(temporary, output)
    finally:
        _release()
        temporary.unlink(missing_ok=True)
    unique_messages = tuple(dict.fromkeys(messages))
    return PreparationResult(output, len(ids), n_rois, unique_messages)


def design_widget_values(preset: AnalysisPreset | None) -> dict[str, Any]:
    """Translate a bundled analysis into effective Design widget values after a dataset reset."""
    if preset is None:
        return {}
    design = preset.design
    inference = preset.inference
    values: dict[str, Any] = {
        "design:hypothesis_direction": "Two-sided (either direction)",
        "design:select_method_profile": "Balanced default (TFNBS)",
        "design:permutation_budget_preset": "Exploratory (1000 permutations)",
        "design:random_seed": int(inference.get("rng", 42)),
    }
    method = str(inference.get("method", "tfnbs"))
    profiles = {
        "tfnbs": "Balanced default (TFNBS)",
        "ni_tfnbs": "Conservative network-aware (NI-TFNBS)",
        "nbs": "Classical connected component (NBS)",
        "tstat": "Diagnostic baseline (t-stat max-permutation)",
        "bh_fdr": "Fast edge-wise screen (BH-FDR)",
    }
    if method in {"fbc_tfnbs", "cnbs"}:
        values["design:select_method_profile"] = "Diffuse block effect (FBC-TFNBS/cNBS)"
        values["design:choose_specific_block_method"] = method
    elif method in profiles:
        values["design:select_method_profile"] = profiles[method]
    else:
        raise ValueError(f"Unsupported preset inference.method: {method}")
    n_permutations = int(inference.get("n_permutations", 1000))
    budgets = {
        100: "Quick check (100 permutations)",
        1000: "Exploratory (1000 permutations)",
        5000: "Manuscript (5000 permutations)",
    }
    values["design:permutation_budget_preset"] = budgets.get(n_permutations, "Custom")
    if n_permutations not in budgets:
        values["design:number_of_permutations_b"] = n_permutations
    design_type = design.get("type")
    if design_type == "paired":
        levels = design["levels"]
        values.update({
            "design:select_your_analysis_question": "Paired Condition",
            "design:subject_id_column_required": design.get("subject", "subject_id"),
            "design:condition_column_required": design["condition"],
            "design:baseline_condition": levels[0],
            "design:target_condition": levels[1],
            "design:acquisition_site_column_optional": design.get("sites"),
            "design:paired_condition_specific_confounds": list(design.get("confounds") or []),
        })
    elif design_type == "two-sample":
        levels = design["levels"]
        values.update({
            "design:select_your_analysis_question": "Group Difference",
            "design:group_column": design["group"],
            "design:reference_group_baseline": levels[0],
            "design:target_group_contrast": levels[1],
            "design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff": False,
            "design:acquisition_site_column_optional_3": design.get("sites"),
            "design:group_variances": "Unequal: Welch's t",
        })
    elif design_type == "glm":
        interest = design["interest"]
        if isinstance(interest, list) and len(interest) != 1:
            raise ValueError("The app preset handoff supports one GLM predictor of interest.")
        interest_name = interest[0] if isinstance(interest, list) else interest
        values.update({
            "design:select_your_analysis_question": "Continuous Predictor",
            "design:predictor_of_interest": interest_name,
            "design:nuisance_covariates": list(design.get("confounds") or []),
            "design:acquisition_site_column_optional_4": design.get("sites"),
            "design:select_site_handling_recipe": "ComBat + site-aware GLM" if design.get("sites") else "No site handling",
        })
    return values


_PRESET_WIDGET_KEYS = frozenset({
    "design:hypothesis_direction",
    "design:select_method_profile",
    "design:choose_specific_block_method",
    "design:permutation_budget_preset",
    "design:number_of_permutations_b",
    "design:random_seed",
    "design:select_your_analysis_question",
    "design:subject_id_column_required",
    "design:condition_column_required",
    "design:baseline_condition",
    "design:target_condition",
    "design:acquisition_site_column_optional",
    "design:paired_condition_specific_confounds",
    "design:group_column",
    "design:reference_group_baseline",
    "design:target_group_contrast",
    "design:adjust_for_nuisance_covariates_e_g_age_sex_motion_or_scanner_site_diff",
    "design:acquisition_site_column_optional_3",
    "design:group_variances",
    "design:predictor_of_interest",
    "design:nuisance_covariates",
    "design:nuisance_covariates_2",
    "design:acquisition_site_column_optional_2",
    "design:acquisition_site_column_optional_4",
    "design:select_site_handling_recipe",
})


def apply_design_widget_values(session_state: Any, preset: AnalysisPreset | None) -> None:
    """Clear even not-yet-rendered preset controls, then apply the selected preset."""
    for key in _PRESET_WIDGET_KEYS:
        session_state.pop(key, None)
    for key, value in design_widget_values(preset).items():
        session_state[key] = value
