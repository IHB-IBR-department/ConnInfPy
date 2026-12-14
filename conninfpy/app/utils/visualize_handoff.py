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
    if policy == "two-sided":
        return (
            "This run used a two-sided family: α covers both directions jointly, so no single-tail threshold "
            "can be shown without changing the family. Hand off a one-sided run."
        )
    if policy == "omnibus":
        return "This run used an omnibus F family; hand off a one-sided edge-level run."
    return None


def available_tails(result: Any) -> list[str]:
    tested = getattr(result, "tested_tail", None)
    if tested in ("positive", "negative"):
        return [tested]
    return ["positive", "negative"]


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
    tails = {tail: np.array(inner[tail], dtype=float) for tail in available_tails(inner)}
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
        if label_ids is not None and len(label_ids) == n:
            roi_ids = [str(v) for v in label_ids]
            native = "brainnetome" in str(getattr(atlas, "source", "") or "").lower()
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
        "note": "Corrected p-values of the finished run; threshold selects pairs for drawing only.",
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
