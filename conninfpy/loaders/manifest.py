import os
import yaml
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union, overload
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
    # Checked explicitly: opening a directory raises IsADirectoryError on Unix but PermissionError on Windows.
    if os.path.isdir(path):
        raise IsADirectoryError(f"Is a directory, expected a manifest file: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return DatasetManifest(data, path)


@dataclass(frozen=True)
class AtlasPreflight:
    source_rois: int | None
    retained_rois: int | None
    full_atlas: AtlasInfo | None
    atlas: AtlasInfo | None
    retained_ids: List[int]
    excluded_ids: List[int]


class ManifestLoader(BaseDataLoader):
    """Loader wrapper that parses data.yaml manifests and delegates to real loaders."""
    name = "ManifestLoader"

    def __init__(
        self,
        manifest_path: str | None = None,
        *,
        manifest_data: Dict[str, Any] | None = None,
        source_root: str | os.PathLike[str] | None = None,
    ):
        if (manifest_path is None) == (manifest_data is None):
            raise ValueError("Provide exactly one of manifest_path or manifest_data.")
        if manifest_data is not None:
            if source_root is None:
                raise ValueError("An in-memory manifest requires an explicit source_root.")
            if not isinstance(manifest_data, dict):
                raise ValueError("Manifest data must be a mapping.")
            import copy

            self.manifest_path = None
            self.manifest = DatasetManifest(copy.deepcopy(manifest_data), "<in-memory>")
            manifest_dir = Path(source_root).expanduser().resolve()
        else:
            assert manifest_path is not None  # narrowed by the guard above
            self.manifest_path = manifest_path
            self.manifest = load_manifest(manifest_path)
            manifest_dir = Path(manifest_path).resolve().parent
        self.source_root = manifest_dir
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

    @classmethod
    def from_dict(
        cls, data: Dict[str, Any], *, source_root: str | os.PathLike[str]
    ) -> "ManifestLoader":
        return cls(manifest_data=data, source_root=source_root)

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

    @property
    def declared_atlas_name(self) -> str | None:
        return self.manifest.metadata.get("atlas_name") or self.manifest.metadata.get("atlas_id")

    @property
    def has_atlas_declaration(self) -> bool:
        return self._atlas_path() is not None

    def set_atlas_disabled(self, disabled: bool) -> None:
        self._atlas_disabled = bool(disabled)

    def _atlas_path(self) -> Any:
        return (
            self.resolved_paths.get("atlas_metadata")
            or self.resolved_paths.get("atlas")
            or getattr(self.target_loader, "atlas_metadata", None)
            or getattr(self.target_loader, "atlas", None)
        )

    def _read_declared_atlas(self) -> AtlasInfo | None:
        source = self._atlas_path()
        if isinstance(source, AtlasInfo):
            return source
        if source is None or not str(source).lower().endswith(".csv"):
            return None
        path = Path(str(source)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Declared atlas metadata is unavailable: {source}. "
                "Correct the manifest path or install the declared atlas resources."
            )
        return AtlasInfo.from_csv(path)

    def _verify_atlas_identity(self, atlas: AtlasInfo) -> None:
        atlas_id = self.manifest.metadata.get("atlas_id")
        if atlas_id:
            expected = _canonical_atlas(str(atlas_id))
            _assert_same_atlas(atlas, expected, str(atlas_id))

    def atlas_preflight(self) -> AtlasPreflight:
        """Resolve declared metadata and retained IDs without loading subject data."""
        raw_preview = self.target_loader.preview()
        source_rois = raw_preview.n_rois
        full_atlas = None if getattr(self, "_atlas_disabled", False) else self._read_declared_atlas()
        if full_atlas is not None:
            self._verify_atlas_identity(full_atlas)
            order_ids = self.manifest.params.get("atlas_order_ids")
            if order_ids is not None:
                full_atlas = _atlas_in_data_order(full_atlas, order_ids)
            if source_rois is not None and len(full_atlas) != source_rois:
                raise ValueError(
                    f"Declared atlas has {len(full_atlas)} rows before ROI filtering, "
                    f"but the source data have {source_rois} ROIs."
                )
        keep_rois = self.resolved_paths.get("keep_rois")
        if keep_rois is None:
            keep_rois = self.manifest.params.get("keep_rois")
        keep_ids = _read_keep_roi_ids(keep_rois)
        n_available = source_rois if source_rois is not None else (
            len(full_atlas) if full_atlas is not None else None
        )
        keep_idx = _keep_roi_indices(keep_ids, n_available, full_atlas) if keep_ids is not None else None
        atlas = _subset_atlas(full_atlas, keep_idx) if keep_idx is not None else full_atlas
        retained_rois = len(keep_idx) if keep_idx is not None else n_available
        retained_ids = _atlas_ids(atlas, retained_rois)
        excluded_ids: List[int] = []
        if full_atlas is not None and keep_idx is not None:
            excluded = _subset_atlas(full_atlas, np.setdiff1d(np.arange(len(full_atlas)), keep_idx))
            excluded_ids = _atlas_ids(excluded, len(excluded))
        return AtlasPreflight(
            source_rois=source_rois,
            retained_rois=retained_rois,
            full_atlas=full_atlas,
            atlas=atlas,
            retained_ids=retained_ids,
            excluded_ids=excluded_ids,
        )

    def preview(self) -> DatasetPreview:
        """Cheap preview of the dataset without a full load."""
        preview = self.target_loader.preview()
        keep_rois = self.resolved_paths.get("keep_rois")
        if keep_rois is None:
            keep_rois = self.manifest.params.get("keep_rois")
        keep_ids = _read_keep_roi_ids(keep_rois)
        if keep_ids is not None:
            preview.n_rois = len(keep_ids)
        return preview

    def load(self) -> LoadedDataset:
        """Load the dataset into a :class:`LoadedDataset`."""
        preflight = self.atlas_preflight()
        dataset = self.target_loader.load()
        n_obs = len(dataset.data) if isinstance(dataset.data, list) else dataset.data.shape[0]
        if n_obs == 0:
            # Some directory loaders return an empty dataset for a wrong path.
            locations = [f"{k}={v}" for k, v in self.resolved_paths.items() if isinstance(v, str)][:4]
            raise FileNotFoundError(
                f"Manifest '{self.manifest.name}' ({self.manifest.loader}) loaded no observations; "
                f"check its data locations ({'; '.join(locations)})."
            )
        disabled = getattr(self, "_atlas_disabled", False)
        if disabled:
            dataset.atlas = None
            dataset.roi_labels = None
        elif preflight.full_atlas is not None:
            dataset.atlas = preflight.full_atlas
            dataset.roi_labels = list(preflight.full_atlas.labels)
        elif self.manifest.params.get("atlas_order_ids") is not None:
            dataset = align_dataset_atlas_order(dataset, self.manifest.params["atlas_order_ids"])

        keep_rois = self.resolved_paths.get("keep_rois")
        if keep_rois is None:
            keep_rois = self.manifest.params.get("keep_rois")
        if keep_rois is not None:
            dataset = filter_dataset_rois(dataset, keep_rois)

        data_rois = dataset.data[0].shape[-1] if isinstance(dataset.data, list) else dataset.data.shape[-1]
        if dataset.atlas is not None and len(dataset.atlas) != data_rois:
            raise ValueError(
                f"Atlas/data mismatch after manifest processing: {len(dataset.atlas)} metadata rows "
                f"for {data_rois} data ROIs."
            )
        dataset.provenance["atlas_resolution"] = {
            "declaration": self.declared_atlas_name,
            "unlabeled": disabled,
            "source_rois": preflight.source_rois,
            "retained_ids": preflight.retained_ids if not disabled else [],
            "excluded_ids": preflight.excluded_ids if not disabled else [],
        }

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


def _read_keep_roi_ids(keep_rois: Any) -> List[int] | None:
    if keep_rois is None:
        return None
    if isinstance(keep_rois, str):
        path = Path(keep_rois).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"keep_rois path not found: {keep_rois}")
        df = pd.read_csv(path)
        column = "id" if "id" in df else "roi_id" if "roi_id" in df else df.columns[0]
        values = list(df[column].values)
    elif isinstance(keep_rois, (list, tuple, np.ndarray)):
        values = list(keep_rois)
    else:
        raise ValueError("keep_rois must be a non-empty list of one-based positions or a CSV path.")
    if not values:
        raise ValueError("keep_rois must contain at least one ROI.")
    try:
        keep_ids = [int(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("keep_rois must contain integer ROI positions.") from exc
    if any(isinstance(value, (bool, np.bool_)) or int(value) != value for value in values):
        raise ValueError("keep_rois must contain integer ROI positions.")
    if len(set(keep_ids)) != len(keep_ids):
        raise ValueError("keep_rois must not contain duplicate ROI positions.")
    return keep_ids


def _keep_roi_indices(
    keep_ids: List[int],
    n_rois: int | None,
    atlas: AtlasInfo | None,
    *,
    by: str = "position",
) -> np.ndarray:
    if by not in ("position", "id"):
        raise ValueError("by must be 'position' or 'id'")
    if by == "id":
        if atlas is None or atlas.label_ids is None:
            raise ValueError("original atlas label IDs are unavailable")
        ids = [int(value) for value in atlas.label_ids.tolist()]
        missing = [value for value in keep_ids if value not in ids]
        if missing:
            raise ValueError(f"requested ROI IDs are absent: {missing}")
        return np.array([ids.index(value) for value in keep_ids], dtype=int)
    invalid = [value for value in keep_ids if value < 1 or (n_rois is not None and value > n_rois)]
    if invalid:
        raise ValueError(
            f"keep_rois contains positions outside the available 1..{n_rois or 'unknown'} range: {invalid}. "
            "No ROIs were dropped silently."
        )
    return np.array([value - 1 for value in keep_ids], dtype=int)


def _atlas_ids(atlas: AtlasInfo | None, n_rois: int | None) -> List[int]:
    if atlas is not None and atlas.label_ids is not None:
        return [int(value) for value in atlas.label_ids.tolist()]
    return list(range(1, n_rois + 1)) if n_rois is not None else []


@overload
def _subset_atlas(atlas: None, indices: np.ndarray, *, filtered: bool = False) -> None: ...
@overload
def _subset_atlas(atlas: AtlasInfo, indices: np.ndarray, *, filtered: bool = False) -> AtlasInfo: ...
def _subset_atlas(atlas: AtlasInfo | None, indices: np.ndarray, *, filtered: bool = False) -> AtlasInfo | None:
    if atlas is None:
        return None
    indices = np.asarray(indices, dtype=int)
    return AtlasInfo(
        labels=[atlas.labels[i] for i in indices],
        networks=[atlas.networks[i] for i in indices],
        coords=atlas.coords[indices] if atlas.coords is not None else None,
        hemisphere=[atlas.hemisphere[i] for i in indices] if atlas.hemisphere is not None else None,
        source=f"{atlas.source} (filtered to {len(indices)} ROIs)" if filtered else atlas.source,
        image=atlas.image,
        label_ids=atlas.label_ids[indices] if atlas.label_ids is not None else None,
        assignment=atlas.assignment.iloc[indices].reset_index(drop=True).copy()
        if atlas.assignment is not None else None,
    )


def _atlas_in_data_order(atlas: AtlasInfo, order_ids: List[int]) -> AtlasInfo:
    if atlas.label_ids is None:
        raise ValueError("Explicit atlas_order_ids requires atlas metadata with unique ROI IDs.")
    available = [int(value) for value in atlas.label_ids.tolist()]
    requested = [int(value) for value in order_ids]
    if len(requested) != len(available) or set(requested) != set(available) or len(set(requested)) != len(requested):
        raise ValueError("atlas_order_ids must contain every atlas ROI ID exactly once.")
    return _subset_atlas(atlas, np.array([available.index(value) for value in requested], dtype=int))


def _canonical_atlas(atlas_id: str) -> AtlasInfo:
    from conninfpy.atlas.resources import (
        BNA_PREPARE_ADVICE,
        builtin_atlas_path,
        resolve_builtin_atlas_name,
    )

    canonical = resolve_builtin_atlas_name(atlas_id)
    token = {
        "schaefer_100_yeo7": "schaefer100",
        "schaefer_200_yeo7": "schaefer200",
        "schaefer_400_yeo7": "schaefer400",
        "bna_246": "bna246.csv",
    }.get(canonical or "")
    if token is None:
        raise ValueError(f"Unknown declared metadata.atlas_id: {atlas_id!r}.")
    path = builtin_atlas_path(token)
    if path is None:
        # Only the Brainnetome token can be absent: the Schaefer tables are bundled.
        raise FileNotFoundError(
            f"Declared atlas {atlas_id!r} is not installed. {BNA_PREPARE_ADVICE}; "
            "or correct metadata.atlas_id, or explicitly continue unlabeled."
        )
    return AtlasInfo.from_csv(path)


def _assert_same_atlas(actual: AtlasInfo, expected: AtlasInfo, atlas_id: str) -> None:
    problems = []
    if actual.labels != expected.labels:
        problems.append("ROI names or their order")
    if actual.networks != expected.networks:
        problems.append("network labels")
    actual_ids = None if actual.label_ids is None else actual.label_ids.tolist()
    expected_ids = None if expected.label_ids is None else expected.label_ids.tolist()
    if actual_ids != expected_ids:
        problems.append("ROI IDs")
    if actual.hemisphere != expected.hemisphere:
        problems.append("hemisphere labels")
    if (actual.coords is None) != (expected.coords is None) or (
        actual.coords is not None and expected.coords is not None
        and not np.array_equal(actual.coords, expected.coords, equal_nan=True)
    ):
        problems.append("coordinates")
    if problems:
        raise ValueError(
            f"Atlas metadata is incompatible with declared atlas_id {atlas_id!r}: "
            + ", ".join(problems)
            + " differ. Equal row counts do not establish atlas identity."
        )


def align_dataset_atlas_order(dataset: LoadedDataset, order_ids: List[int]) -> LoadedDataset:
    """Align atlas metadata to an explicitly declared data-axis order without moving data."""
    if dataset.atlas is None:
        raise ValueError("Explicit atlas_order_ids requires atlas metadata with unique ROI IDs.")
    dataset.atlas = _atlas_in_data_order(dataset.atlas, order_ids)
    dataset.roi_labels = list(dataset.atlas.labels)
    dataset.provenance["atlas_order_ids"] = [int(value) for value in order_ids]
    return dataset


def filter_dataset_rois(dataset: LoadedDataset, keep_rois: Union[List[int], str], *, by: str = "position") -> LoadedDataset:
    """Filter by one-based positions (legacy) or explicit original atlas IDs."""
    keep_ids = _read_keep_roi_ids(keep_rois)
    if keep_ids is None:
        return dataset
    n_rois = dataset.data[0].shape[-1] if isinstance(dataset.data, list) else dataset.data.shape[-1]
    keep_idx = _keep_roi_indices(keep_ids, n_rois, dataset.atlas, by=by)

    if isinstance(dataset.data, list):
        dataset.data = [x[:, keep_idx] for x in dataset.data]
    elif isinstance(dataset.data, np.ndarray) and dataset.data.ndim == 3:
        if dataset.data_kind != "timeseries":
            dataset.data = dataset.data[:, keep_idx, :][:, :, keep_idx]
        else:
            dataset.data = dataset.data[:, :, keep_idx]

    dataset.atlas = _subset_atlas(dataset.atlas, keep_idx, filtered=True)
    if dataset.roi_labels is not None:
        dataset.roi_labels = [dataset.roi_labels[i] for i in keep_idx]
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
