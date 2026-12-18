"""Hand a finished Analyze result to the Visualize workspace without re-testing."""
from __future__ import annotations

from typing import Any

import numpy as np


def handoff_block_reason(result: Any) -> str | None:
    """Why this result must not be drawn as an edge-level p-value matrix, or None."""
    from conninfpy.app.utils.result_views import unwrap_result

    inner = unwrap_result(result)
    if hasattr(inner, "keys") and "omnibus" in inner and "positive" not in inner:
        return "This result is a non-directional omnibus F test; it has no directional edge p-values to draw."
    if getattr(inner, "is_grid", False):
        return "This result holds a parameter grid; select a single cell before opening it in Visualize."
    unit = str(getattr(inner, "inference_unit", "unknown"))
    if unit != "edge":
        return (
            f"The inference unit of this run is “{unit}”, so its p-values belong to {unit}s, not to single edges. "
            "Visualize draws edge-level p-values only."
        )
    policy = str(getattr(inner, "tail_policy", ""))
    if policy == "omnibus":
        return "This run used an omnibus F family; hand off a one-sided edge-level run."
    return None


def available_tails(result: Any) -> list[str]:
    tested = getattr(result, "tested_tail", None)
    if tested in ("positive", "negative"):
        return [tested]
    return ["positive", "negative"]


def _canonical_bna_id(value: Any) -> int | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number) or not number.is_integer():
            return None
        return int(number)
    if isinstance(value, (str, np.str_)):
        text = str(value).strip()
        return int(text) if text.isdigit() else None
    return None


def _verified_bna_246_ids(atlas: Any, n: int) -> list[int] | None:
    """Canonical BNA IDs in matrix order when atlas metadata is verified.

    Explicit canonical IDs and names must agree pairwise for every region, so
    verified subsets keep working. Names alone are accepted only for the
    complete 246-region set. Hemispheres, when present, must agree with the
    packaged table. A source string, matrix size, ID range or partial name
    match is never enough.
    """
    if atlas is None or n < 1 or n > 246 or len(atlas) != n:
        return None
    labels = getattr(atlas, "labels", None)
    if labels is None or len(labels) != n:
        return None
    try:
        from conninfpy.atlas import atlas_resource_available, read_bna_hierarchy

        if not (
            atlas_resource_available("bna246.csv")
            and atlas_resource_available("bna246_hierarchy.csv")
        ):
            return None
        hierarchy = read_bna_hierarchy()
    except (ImportError, OSError, ValueError, KeyError):
        return None
    if len(hierarchy) != 246:
        return None
    if "name" not in hierarchy or "hemisphere" not in hierarchy:
        return None
    canonical = {int(key): str(value) for key, value in hierarchy["name"].items()}
    canonical_hemi = {
        int(key): str(value).strip().upper() for key, value in hierarchy["hemisphere"].items()
    }
    if len(canonical) != 246 or len(canonical_hemi) != 246:
        return None
    label_ids = getattr(atlas, "label_ids", None)
    if label_ids is not None:
        if len(label_ids) != n:
            return None
        parsed = [_canonical_bna_id(v) for v in label_ids]
        if any(i is None or i not in canonical for i in parsed):
            return None
        ids = [int(i) for i in parsed if i is not None]
        if len(set(ids)) != n:
            return None
        if any(str(label) != canonical[i] for i, label in zip(ids, labels, strict=True)):
            return None
    else:
        if n != 246:
            return None
        by_name = {name: i for i, name in canonical.items()}
        names = [str(label) for label in labels]
        if len(set(names)) != 246 or any(name not in by_name for name in names):
            return None
        ids = [by_name[name] for name in names]
    hemisphere = getattr(atlas, "hemisphere", None)
    if hemisphere is not None:
        if len(hemisphere) != n:
            return None
        if any(
            str(h).strip().upper() != canonical_hemi[i]
            for i, h in zip(ids, hemisphere, strict=True)
        ):
            return None
    return ids


def build_visualize_handoff(
    result: Any,
    *,
    atlas: Any,
    alpha: float,
    contrast_name: str,
    method_name: str,
    run_id: int,
) -> dict[str, Any]:
    """Return the inputs Visualize needs for one finished run, or raise ValueError."""
    from conninfpy.app.utils.result_views import unwrap_result

    reason = handoff_block_reason(result)
    if reason:
        raise ValueError(reason)
    inner = unwrap_result(result)
    n = int(np.asarray(inner["positive"]).shape[0])
    tails: dict[str, np.ndarray] = {}
    for tail in available_tails(inner):
        if tail not in inner:
            raise ValueError(f"the {tail} direction is missing from this result")
        tails[tail] = np.array(inner[tail], dtype=float)
    for tail, matrix in tails.items():
        if matrix.shape != (n, n):
            raise ValueError(f"the {tail} p-value map is not a square {n}×{n} matrix")
    roi_ids = [str(i + 1) for i in range(n)]
    roi_labels = list(roi_ids)
    extra: dict[str, list[Any]] = {}
    native = False
    if atlas is not None and len(atlas) == n:
        label_ids = getattr(atlas, "label_ids", None)
        labels = [str(v) for v in getattr(atlas, "labels", [])]
        verified_ids = _verified_bna_246_ids(atlas, n)
        if verified_ids is not None:
            roi_ids = [str(v) for v in verified_ids]
            native = True
        elif label_ids is not None and len(label_ids) == n:
            roi_ids = [str(v) for v in label_ids]
        if len(labels) == n:
            roi_labels = labels
        for column, values in (
            ("hemisphere", getattr(atlas, "hemisphere", None)),
            ("network", getattr(atlas, "networks", None)),
        ):
            if values is not None and len(values) == n and set(map(str, values)) != set(roi_labels):
                extra[column] = [str(v) for v in values]
    provenance = {
        "source": "Analyze",
        "contrast": str(contrast_name),
        "method": str(method_name).upper(),
        "alpha": float(alpha),
        "correction": str(getattr(inner, "correction", "unknown")),
        "inference_unit": str(getattr(inner, "inference_unit", "edge")),
        "tail_policy": str(getattr(inner, "tail_policy", "") or ""),
        "tested_tail": getattr(inner, "tested_tail", None),
        "tail_selection": getattr(inner, "tail_selection", None),
        "note": (
            "Corrected p-values of the finished run; the display threshold selects pairs for drawing only. "
            "Visualize uses strict p < display threshold and excludes equality; Results uses p ≤ run α."
        ),
    }
    return {
        "id": int(run_id),
        "tails": tails,
        "alpha": float(alpha),
        "inference_unit": provenance["inference_unit"],
        "correction": provenance["correction"],
        "roi_ids": roi_ids,
        "roi_labels": roi_labels,
        "extra_columns": extra,
        "native": native,
        "provenance": provenance,
    }
