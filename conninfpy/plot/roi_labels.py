"""Display labels derived from canonical ROI labels for plots and tables.

Canonical ROI labels, IDs, matching keys and export fields are never modified.
This module derives display strings only:

* ``compact`` (default) removes the redundant ``7Networks_`` scheme prefix and
  changes ``LH``/``RH`` to ``L``/``R`` on recognised Schaefer/Yeo labels.
  Network tokens, subregion tokens and the parcel suffix are kept verbatim.
  Unrelated atlas naming conventions pass through unchanged.
* ``original`` keeps the canonical label text.
* ``roi_id`` shows the ROI identifier.
* ``none`` hides labels.

Duplicate compact labels are disambiguated with the stable ROI ID, e.g.
``L_Vis_1 (7)``, so labels remain unique across an atlas.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = [
    "LABEL_MODES",
    "LABEL_MODE_OPTIONS",
    "LABEL_MODE_LABELS",
    "normalize_label_mode",
    "parse_schaefer_label",
    "compact_label",
    "display_label",
    "label_metadata",
    "unique_display_labels",
    "build_display_labels",
]

LABEL_MODES: tuple[str, ...] = ("compact", "original", "roi_id", "none")
LABEL_MODE_OPTIONS: tuple[str, ...] = ("Compact", "Original", "ROI ID", "None")
LABEL_MODE_LABELS: dict[str, str] = dict(zip(LABEL_MODES, LABEL_MODE_OPTIONS, strict=True))

_SCHAEFER_RE = re.compile(r"^(7Networks)_(LH|RH)_(.+)$")
_MODE_ALIASES = {
    "": "compact",
    "compact": "compact",
    "default": "compact",
    "original": "original",
    "full": "original",
    "roi_id": "roi_id",
    "id": "roi_id",
    "none": "none",
    "off": "none",
    "hide": "none",
    "hidden": "none",
}


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    text = str(value).strip()
    if text.lower() in ("nan", "<na>"):
        return ""
    return text


def normalize_label_mode(mode: Any = "compact") -> str:
    """Return the canonical label mode: compact, original, roi_id or none."""
    if mode is None:
        return "compact"
    key = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _MODE_ALIASES:
        raise ValueError(
            f"label_mode must be one of {', '.join(LABEL_MODES)}; got {mode!r}"
        )
    return _MODE_ALIASES[key]


def parse_schaefer_label(label: Any) -> dict[str, str] | None:
    """Parse a recognised upstream Schaefer/Yeo label, or return ``None``.

    Only labels with the upstream ``7Networks_LH_...`` / ``7Networks_RH_...``
    form are recognised. Everything else is left to its atlas convention.
    """
    text = _text(label)
    match = _SCHAEFER_RE.match(text)
    if not match:
        return None
    prefix, hemisphere, suffix = match.groups()
    side = "L" if hemisphere == "LH" else "R"
    tokens = suffix.split("_")
    parcel = ""
    rest = tokens
    if len(tokens) >= 2 and tokens[-1].isdigit():
        parcel = tokens[-1]
        rest = tokens[:-1]
    network = rest[0] if rest else ""
    subregion = "_".join(rest[1:]) if len(rest) > 1 else ""
    return {
        "original": text,
        "prefix": prefix,
        "hemisphere": hemisphere,
        "side": side,
        "network": network,
        "region": subregion or network,
        "subregion": subregion,
        "parcel": parcel,
        "suffix": suffix,
        "stem": f"{side}_{suffix[:-len(parcel) - 1]}" if parcel else f"{side}_{suffix}",
        "compact": f"{side}_{suffix}",
    }


def compact_label(label: Any) -> str:
    """Compact a recognised Schaefer/Yeo label; leave other labels unchanged."""
    text = "" if label is None else str(label)
    parsed = parse_schaefer_label(text)
    return parsed["compact"] if parsed is not None else text


def display_label(label: Any, *, mode: str = "compact", roi_id: Any = None) -> str:
    """Return one display label in the requested mode."""
    mode_name = normalize_label_mode(mode)
    if mode_name == "none":
        return ""
    if mode_name == "roi_id":
        rid = _text(roi_id)
        if not rid:
            raise ValueError("roi_id is required when label mode is 'roi_id'")
        return rid
    text = "" if label is None else str(label)
    if mode_name == "original":
        return text
    return compact_label(text)


def label_metadata(
    label: Any,
    *,
    roi_id: Any = None,
    hemisphere: Any = "",
    network: Any = "",
    region: Any = "",
    subregion: Any = "",
    parcel: Any = "",
) -> dict[str, Any]:
    """Return canonical identity plus parsed hover metadata for one ROI label.

    Explicit metadata supplied by the caller wins; recognised Schaefer/Yeo
    labels fill in missing hemisphere, network, region, subregion and parcel.
    """
    text = _text(label)
    parsed = parse_schaefer_label(text)
    parsed = parsed or {}
    hemi = _text(hemisphere).upper()
    if hemi in ("LEFT", "LH"):
        hemi = "L"
    elif hemi in ("RIGHT", "RH"):
        hemi = "R"
    hemi = hemi or parsed.get("side", "")
    net = _text(network) or parsed.get("network", "")
    sub = _text(subregion) or parsed.get("subregion", "")
    reg = _text(region) or parsed.get("region", "") or sub
    parcel_value = _text(parcel) or parsed.get("parcel", "")
    return {
        "id": _text(roi_id),
        "original": text,
        "compact": compact_label(text) if parsed else text,
        "schaefer": bool(parsed),
        "hemisphere": hemi,
        "network": net,
        "region": reg,
        "subregion": sub,
        "parcel": parcel_value,
        "stem": parsed.get("stem", ""),
    }


def unique_display_labels(
    labels: Sequence[Any],
    *,
    ids: Sequence[Any] | None = None,
    eligible: Sequence[bool] | None = None,
) -> list[str]:
    """Disambiguate duplicate non-empty labels with stable ROI IDs.

    ``eligible`` optionally marks which labels may trigger collision handling;
    when given, a duplicate group is disambiguated only if at least one member
    is eligible. This keeps unrelated compact conventions (for example
    Brainnetome's hemisphere-inferred labels) intact.
    """
    texts = ["" if label is None else str(label) for label in labels]
    n = len(texts)
    if ids is None:
        id_list = [str(i + 1) for i in range(n)]
    else:
        id_list = [_text(value) for value in ids]
        if len(id_list) != n:
            raise ValueError(f"ids must have length {n}; got {len(id_list)}")
    if eligible is not None and len(eligible) != n:
        raise ValueError(f"eligible must have length {n}; got {len(eligible)}")

    counts: dict[str, int] = {}
    for value in texts:
        if value:
            counts[value] = counts.get(value, 0) + 1
    collision_groups = {
        value
        for value, count in counts.items()
        if count > 1
        and (
            eligible is None
            or any(flag and lab == value for lab, flag in zip(texts, eligible, strict=True))
        )
    }
    reserved = {value for value in counts if value}
    result: list[str] = []
    for position, (value, roi_id) in enumerate(zip(texts, id_list, strict=True)):
        if not value or value not in collision_groups:
            result.append(value)
            continue
        stable_id = roi_id or str(position + 1)
        candidate = f"{value} ({stable_id})"
        attempt = 1
        while candidate in reserved:
            attempt += 1
            candidate = f"{value} ({stable_id}#{attempt})"
        reserved.add(candidate)
        result.append(candidate)
    return result


def build_display_labels(
    labels: Sequence[Any],
    *,
    ids: Sequence[Any] | None = None,
    mode: str = "compact",
) -> list[str]:
    """Return display labels aligned with ``labels`` for the requested mode.

    Compact mode compacts recognised Schaefer/Yeo labels and disambiguates
    resulting duplicate labels with ``ids``. Original and ROI ID modes preserve
    canonical identifiers; None returns empty strings.
    """
    mode_name = normalize_label_mode(mode)
    texts = ["" if label is None else str(label) for label in labels]
    n = len(texts)
    if mode_name == "none":
        return [""] * n
    if mode_name == "original":
        return texts
    if mode_name == "roi_id":
        if ids is None:
            raise ValueError("ids are required when label mode is 'roi_id'")
        id_list = [_text(value) for value in ids]
        if len(id_list) != n:
            raise ValueError(f"ids must have length {n}; got {len(id_list)}")
        return id_list
    bases = [compact_label(text) for text in texts]
    return unique_display_labels(bases, ids=ids)


def build_atlas_display_labels(atlas: Any, *, mode: str = "compact") -> list[str]:
    """Build display labels on the complete atlas before any display subsetting."""
    ids = getattr(atlas, "label_ids", None)
    return build_display_labels(list(atlas.labels), ids=ids, mode=mode)
