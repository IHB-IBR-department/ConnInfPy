import os
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Union
from conninfpy.loaders.base import BaseDataLoader
from conninfpy.loaders.base import LoadedDataset
from conninfpy.loaders.base import DatasetPreview
from conninfpy.loaders.builtins import NumpyLoader
from conninfpy.loaders.builtins import CSVDirectoryLoader
from conninfpy.loaders.builtins import NiftiDirectoryLoader
from conninfpy.loaders.builtins import AbideSchaeferLoader
from conninfpy.loaders.builtins import FmriprepDerivativesLoader
from conninfpy.loaders.builtins import TimeseriesDirectoryLoader
from conninfpy.loaders.builtins import ConnectivityMatrixLoader
from conninfpy.loaders.builtins import ConditionTimeseriesArrayLoader
import importlib
import inspect
from conninfpy.atlas.metadata import AtlasInfo

class DatasetManifest:
    """Parsed dataset manifest: loader name, resolved paths, checks."""
    def __init__(self, data: Dict[str, Any], manifest_path: str):
        self.data = data
        self.manifest_path = manifest_path
        self.schema_version = data.get("schema_version", 1)
        self.name = data.get("name", "Unnamed Dataset")
        self.loader = data.get("loader")
        self.paths = data.get("paths", {})
        self.metadata = data.get("metadata", {})
        self.params = data.get("params", {})
        self.preprocessing = data.get("preprocessing", {})
        self.checks = data.get("checks", {})

def resolve_path(p: Any, manifest_dir: Path) -> Any:
    """Resolve a manifest path relative to its directory."""
    if isinstance(p, dict):
        return {k: resolve_path(v, manifest_dir) for k, v in p.items()}
    if isinstance(p, list):
        return [resolve_path(x, manifest_dir) for x in p]
    if isinstance(p, str):
        if p.startswith("BUILTIN:"):
            from conninfpy.atlas.resources import builtin_atlas_path

            resolved = builtin_atlas_path(p.split(":", 1)[1])
            return str(resolved) if resolved is not None else p

        path_obj = Path(p)
        if path_obj.is_absolute():
            return p
        else:
            return str((manifest_dir / path_obj).resolve())
    return p

# Loader classes a manifest can name in its `loader:` field. Projects add
# their own with register_loader(); a manifest may also give "module:Class".
_LOADERS: Dict[str, type] = {}


def register_loader(cls: type, name: "str | None" = None) -> type:
    """Make a loader class available to manifests under ``name``.

    Defaults to the class name. Returns the class, so it also works as a
    decorator. Registering a different class under a taken name replaces it.
    """
    _LOADERS[name or cls.__name__] = cls
    return cls


def get_loader(name: str) -> type:
    """Resolve a manifest ``loader:`` value to a loader class.

    Accepts a registered name (e.g. ``"NumpyLoader"``) or an import path
    ``"package.module:ClassName"``.
    """
    if name in _LOADERS:
        return _LOADERS[name]
    if ":" in name:
        module_name, _, attr = name.partition(":")
        return getattr(importlib.import_module(module_name), attr)
    raise ValueError(
        f"Unknown loader: {name!r}. Registered loaders: {sorted(_LOADERS)}. "
        "Name a class as 'package.module:ClassName', or register it with "
        "conninfpy.loaders.register_loader()."
    )


for _cls in (
    NumpyLoader,
    CSVDirectoryLoader,
    NiftiDirectoryLoader,
    AbideSchaeferLoader,
    FmriprepDerivativesLoader,
    TimeseriesDirectoryLoader,
    ConnectivityMatrixLoader,
    ConditionTimeseriesArrayLoader,
):
    register_loader(_cls)


def load_manifest(path: str) -> DatasetManifest:
    """Parse a dataset manifest YAML into a ``DatasetManifest``."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Manifest file not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return DatasetManifest(data, path)

class ManifestLoader(BaseDataLoader):
    """Loader wrapper that parses data.yaml manifests and delegates to real loaders."""
    name = "ManifestLoader"

    def __init__(self, manifest_path: str):
        self.manifest_path = manifest_path
        self.manifest = load_manifest(manifest_path)

        manifest_dir = Path(manifest_path).resolve().parent
        self.resolved_paths = resolve_path(self.manifest.paths, manifest_dir)


        loader_name = self.manifest.loader
        if not loader_name:
            raise ValueError("Manifest does not specify a loader.")
        loader_class = get_loader(loader_name)

        # Build kwargs: merge resolved_paths and params
        kwargs = {}
        kwargs.update(self.resolved_paths)
        kwargs.update(self.manifest.params)

        # Filter kwargs to match constructor signature
        init = getattr(loader_class, "__init__")  # typed as Any: loaders may define it or inherit it
        sig = inspect.signature(init)
        valid_args = list(sig.parameters.keys())

        filtered_kwargs = {}
        for k, v in kwargs.items():
            if k in valid_args or 'kwargs' in valid_args:
                filtered_kwargs[k] = v

        self.target_loader = loader_class(**filtered_kwargs)

    def set_runtime_matrix_key(self, matrix_key: str) -> dict[str, Any]:
        """Apply a session-only matrix override when the delegated loader allows it."""
        setter = getattr(self.target_loader, "set_matrix_key", None)
        if setter is None:
            raise ValueError(f"Loader {self.target_loader.name} does not support matrix selection.")
        selected = setter(matrix_key)
        self.manifest.params["matrix_key"] = matrix_key
        self.manifest.params["data_kind"] = selected["data_kind"]
        if "expected_rois" in self.manifest.checks:
            self.manifest.checks["expected_rois"] = selected["n_rois"]
        return selected

    def preview(self) -> DatasetPreview:
        """Cheap preview of the dataset without a full load."""
        preview = self.target_loader.preview()
        keep_rois = self.resolved_paths.get("keep_rois") or self.manifest.params.get("keep_rois")
        if keep_rois is not None:
            try:
                keep_ids = []
                if isinstance(keep_rois, str) and os.path.exists(keep_rois):
                    df = pd.read_csv(keep_rois)
                    if "id" in df.columns:
                        keep_ids = list(df["id"].values)
                    elif "roi_id" in df.columns:
                        keep_ids = list(df["roi_id"].values)
                    else:
                        keep_ids = list(df.iloc[:, 0].values)
                elif isinstance(keep_rois, (list, tuple, np.ndarray)):
                    keep_ids = list(keep_rois)
                if keep_ids:
                    preview.n_rois = len(keep_ids)
            except Exception:
                pass
        return preview

    def load(self) -> LoadedDataset:
        """Load the dataset into a :class:`LoadedDataset`."""
        dataset = self.target_loader.load()

        # Atlas Auto-Loading
        if not dataset.atlas:
            atlas_path = self.resolved_paths.get("atlas") or self.resolved_paths.get("atlas_metadata") or self.resolved_paths.get("atlas_image_path")
            if atlas_path and os.path.exists(atlas_path) and atlas_path.endswith(".csv"):
                try:
                    dataset.atlas = AtlasInfo.from_csv(atlas_path)
                    dataset.roi_labels = dataset.atlas.labels
                except Exception:
                    pass

        # Apply ROI filtering if keep_rois is specified
        keep_rois = self.resolved_paths.get("keep_rois") or self.manifest.params.get("keep_rois")
        if keep_rois is not None:
            dataset = filter_dataset_rois(dataset, keep_rois)

        # Explicit connectivity settings turn raw series into matrices. Loaders
        # that already construct matrices consume these settings themselves.
        params = self.manifest.params
        if dataset.data_kind == "timeseries" and ("connectivity_kind" in params or "shrinkage" in params):
            from conninfpy.connectivity import connectivity_from_dataset
            opts = {k: params[k] for k in ("shrinkage", "min_valid_tr", "group_column") if k in params}
            if "connectivity_standardize" in params:
                opts["standardize"] = params["connectivity_standardize"]
            connectivity_from_dataset(dataset, kind=params.get("connectivity_kind", "correlation"), **opts)

        # Missing connectivity: by default left in place, so validation and the
        # inference entry points report it; "drop_subjects" removes them.
        missing = self.manifest.params.get("missing", "raise")
        dataset.provenance["manifest_missing_policy"] = missing
        if missing == "drop_subjects":
            dataset = drop_subjects_with_missing(dataset)
        elif missing != "raise":
            raise ValueError(f"params.missing must be 'raise' or 'drop_subjects'; got {missing!r}.")

        # Apply checks/validations from manifest
        validate_manifest_dataset(dataset, self.manifest)

        # Manifest declarations about upstream preprocessing fill only the
        # facts the loaders could not state themselves (library/loader facts
        # performed at load time take precedence over declarations).
        from conninfpy.preprocessing import attach_preprocessing, record_from_manifest_applied
        attach_preprocessing(dataset, **record_from_manifest_applied(self.manifest.preprocessing.get("applied")))

        return dataset

def filter_dataset_rois(dataset: LoadedDataset, keep_rois: Union[List[int], str], *, by: str = "position") -> LoadedDataset:
    """Filter by one-based positions (legacy) or explicit original atlas IDs."""
    keep_ids = []
    if isinstance(keep_rois, str):
        if os.path.exists(keep_rois):
            try:
                df = pd.read_csv(keep_rois)
                if "id" in df.columns:
                    keep_ids = list(df["id"].values)
                elif "roi_id" in df.columns:
                    keep_ids = list(df["roi_id"].values)
                else:
                    keep_ids = list(df.iloc[:, 0].values)
            except Exception as e:
                dataset.warnings.append(f"Failed to read keep_rois CSV: {e}")
                return dataset
        else:
            dataset.warnings.append(f"keep_rois path not found: {keep_rois}")
            return dataset
    elif isinstance(keep_rois, (list, tuple, np.ndarray)):
        keep_ids = list(keep_rois)
    else:
        return dataset

    if not keep_ids:
        return dataset

    if by not in ("position", "id"):
        raise ValueError("by must be 'position' or 'id'")
    if by == "id":
        if dataset.atlas is None or dataset.atlas.label_ids is None:
            raise ValueError("original atlas label IDs are unavailable")
        ids = dataset.atlas.label_ids.tolist()
        if len(set(ids)) != len(ids) or len(set(keep_ids)) != len(keep_ids):
            raise ValueError("original and requested ROI IDs must be unique")
        missing = [x for x in keep_ids if x not in ids]
        if missing:
            raise ValueError(f"requested ROI IDs are absent: {missing}")
        keep_idx = np.array([ids.index(x) for x in keep_ids], dtype=int)
    else:
        keep_idx = np.array([int(x) - 1 for x in keep_ids if x > 0], dtype=int)
    n_rois = dataset.data[0].shape[-1] if isinstance(dataset.data, list) else dataset.data.shape[-1]
    keep_idx = np.array([idx for idx in keep_idx if 0 <= idx < n_rois], dtype=int)

    if len(keep_idx) == 0:
        dataset.warnings.append("No valid ROI indices found to keep; skipping ROI filtering.")
        return dataset

    # Filter data tensor
    if isinstance(dataset.data, list):
        dataset.data = [x[:, keep_idx] for x in dataset.data]
    elif isinstance(dataset.data, np.ndarray) and dataset.data.ndim == 3:
        if dataset.data_kind != "timeseries":
            dataset.data = dataset.data[:, keep_idx, :][:, :, keep_idx]
        else:
            dataset.data = dataset.data[:, :, keep_idx]

    # Filter atlas metadata
    if dataset.atlas is not None:
        labels = [dataset.atlas.labels[i] for i in keep_idx if i < len(dataset.atlas.labels)]
        networks = [dataset.atlas.networks[i] for i in keep_idx if i < len(dataset.atlas.networks)]
        coords = dataset.atlas.coords[keep_idx] if dataset.atlas.coords is not None else None
        hemisphere = [dataset.atlas.hemisphere[i] for i in keep_idx if i < len(dataset.atlas.hemisphere)] if dataset.atlas.hemisphere is not None else None

        dataset.atlas = AtlasInfo(
            labels=labels,
            networks=networks,
            coords=coords,
            hemisphere=hemisphere,
            source=f"{dataset.atlas.source} (filtered to {len(keep_idx)} ROIs)",
            image=dataset.atlas.image,
            label_ids=(dataset.atlas.label_ids[keep_idx] if dataset.atlas.label_ids is not None else None),
            assignment=(dataset.atlas.assignment.iloc[keep_idx].reset_index(drop=True).copy()
                        if dataset.atlas.assignment is not None else None),
        )

    if dataset.roi_labels is not None:
        dataset.roi_labels = [dataset.roi_labels[i] for i in keep_idx if i < len(dataset.roi_labels)]

    return dataset

def drop_subjects_with_missing(dataset: LoadedDataset) -> LoadedDataset:
    """Remove subjects whose connectivity has NaN / infinite off-diagonal values.

    Connectivity data only. With a ``condition_column`` (repeated measures),
    every observation of an affected subject is removed so pairs stay
    complete. Counts and removed subject IDs are retained in provenance;
    warnings give counts without printing identifiers.
    """
    from conninfpy._prepare import nonfinite_report

    if dataset.data_kind == "timeseries":
        return dataset
    data = np.asarray(dataset.data)
    if data.ndim != 3 or data.shape[1] != data.shape[2]:
        return dataset
    report = nonfinite_report(data)
    from conninfpy._shared.preflight import capture_before_cleanup
    capture_before_cleanup(dataset, report)
    if not report["n_values"]:
        return dataset
    drop = np.zeros(data.shape[0], dtype=bool)
    drop[report["subjects"]] = True
    if dataset.condition_column and dataset.subject_ids is not None:
        bad_ids = {dataset.subject_ids[i] for i in report["subjects"]}
        drop = np.array([sid in bad_ids for sid in dataset.subject_ids])
    keep = ~drop
    dataset.provenance["preflight_before_cleanup"]["removed_observations"] = int(drop.sum())
    ids = (list(np.asarray(dataset.subject_ids)[drop]) if dataset.subject_ids is not None
           else list(np.flatnonzero(drop)))
    dataset.provenance["preflight_before_cleanup"]["removed_subject_ids"] = ids
    dataset.data = data[keep]
    dataset.pheno = dataset.pheno.loc[keep].reset_index(drop=True)
    if dataset.subject_ids is not None:
        dataset.subject_ids = list(np.asarray(dataset.subject_ids)[keep])
    regions = ", ".join(f"ROI {r} in {c}" for r, c in sorted(report["rois"].items())) or "scattered edges"
    dataset.warnings.append(
        f"Removed {int(drop.sum())} observation(s) with missing connectivity "
        f"({regions})."
    )
    return dataset


def validate_manifest_dataset(dataset: LoadedDataset, manifest: DatasetManifest):
    """Check a loaded dataset against its manifest's ``checks``."""
    checks = manifest.checks
    if not checks:
        return

    errors = []

    # expected_rois
    if "expected_rois" in checks:
        expected_rois = checks["expected_rois"]
        n_rois = dataset.data[0].shape[-1] if isinstance(dataset.data, list) else dataset.data.shape[-1]
        if n_rois != expected_rois:
            errors.append(f"ROI count mismatch: expected {expected_rois}, found {n_rois}")

    # min_subjects
    if "min_subjects" in checks:
        min_subjects = checks["min_subjects"]
        n_subs = len(dataset.data)
        if n_subs < min_subjects:
            errors.append(f"Subject count below minimum: expected at least {min_subjects}, found {n_subs}")

    # Timepoints mean complete retained frames after construction.
    if "min_timepoints" in checks:
        minimum = checks["min_timepoints"]
        if "n_valid_tr" in dataset.pheno:
            n_tps = int(dataset.pheno["n_valid_tr"].min())
        elif dataset.data_kind == "timeseries":
            n_tps = min(int(np.isfinite(x).all(axis=1).sum()) for x in dataset.data)
        else:
            n_tps = None
        if n_tps is not None and n_tps < minimum:
            errors.append(f"Timepoints below minimum: expected at least {minimum}, found {n_tps}")

    # require_pheno_columns
    if "require_pheno_columns" in checks:
        req_cols = checks["require_pheno_columns"]
        for col in req_cols:
            if col not in dataset.pheno.columns:
                errors.append(f"Missing required phenotype column: {col}")

    # allowed_conditions
    if "allowed_conditions" in checks:
        allowed = checks["allowed_conditions"]
        if isinstance(allowed, list) and "condition" in dataset.pheno.columns:
            invalid = dataset.pheno[~dataset.pheno["condition"].isin(allowed)]
            if not invalid.empty:
                errors.append(f"Found invalid conditions in pheno: {invalid['condition'].unique()}")
        elif isinstance(allowed, dict):
            for col, vals in allowed.items():
                if col in dataset.pheno.columns:
                    invalid = dataset.pheno[~dataset.pheno[col].isin(vals)]
                    if not invalid.empty:
                        errors.append(f"Found invalid values in '{col}': {invalid[col].unique()}")

    # require_symmetric
    if checks.get("require_symmetric", False):
        if isinstance(dataset.data, np.ndarray) and dataset.data.ndim == 3:
            for idx in range(dataset.data.shape[0]):
                mat = dataset.data[idx]
                if not np.allclose(mat, mat.T, atol=1e-5, equal_nan=True):
                    errors.append(f"Matrix at index {idx} is not symmetric.")
                    break

    # require_zero_diagonal
    if checks.get("require_zero_diagonal", False):
        if isinstance(dataset.data, np.ndarray) and dataset.data.ndim == 3:
            for idx in range(dataset.data.shape[0]):
                mat = dataset.data[idx]
                diag = np.diagonal(mat)
                if not np.allclose(diag, 0, atol=1e-5, equal_nan=True):
                    errors.append(f"Matrix at index {idx} has non-zero diagonal.")
                    break

    # expected_subjects
    if "expected_subjects" in checks:
        expected_subs = checks["expected_subjects"]
        if isinstance(expected_subs, dict) and "group" in dataset.pheno.columns:
            for grp, count in expected_subs.items():
                actual_count = dataset.pheno[dataset.pheno["group"].str.lower() == grp.lower()].shape[0]
                if actual_count != count:
                    errors.append(f"Subject count mismatch for group '{grp}': expected {count}, found {actual_count}")
        elif isinstance(expected_subs, int):
            if len(dataset.data) != expected_subs:
                errors.append(f"Subject count mismatch: expected {expected_subs}, found {len(dataset.data)}")

    if errors:
        raise ValueError("Manifest validation failed:\n" + "\n".join(errors))
