"""Shared, descriptive preflight facts; no statistical inference is run here."""
from __future__ import annotations

from typing import Any, Mapping

import pandas as pd


def capture_before_cleanup(dataset: Any, missing_report: Mapping[str, Any]) -> None:
    """Retain counts before connectivity-based removal, including duplicate pairs."""
    frame = dataset.pheno
    ids = dataset.subject_ids
    duplicate_rows = 0
    duplicate_pairs = 0
    if ids is not None and len(ids) == len(frame):
        series = pd.Series(ids)
        duplicate_rows = int(series.duplicated(keep=False).sum())
        condition = dataset.condition_column or next((c for c in frame.columns if str(c).lower() in ('condition', 'state', 'session')), None)
        if condition and condition in frame:
            pairs = pd.DataFrame({'id': series, 'condition': frame[condition].reset_index(drop=True)})
            duplicate_pairs = int(pairs.duplicated(keep=False).sum())
    from conninfpy.interpret.motion_qc import detect_fd_column

    fd_column = detect_fd_column(frame)
    fd_values = pd.to_numeric(frame[fd_column], errors='coerce') if fd_column else None
    dataset.provenance['preflight_before_cleanup'] = {
        'source_observations': len(frame),
        'duplicate_id_rows': duplicate_rows,
        'duplicate_pair_rows': duplicate_pairs,
        'missing_connectivity_observations': len(missing_report.get('subjects', [])),
        'removed_observations': 0,
        'fd_column': fd_column,
        'fd_missing': int(fd_values.isna().sum()) if fd_values is not None else None,
        'fd_min': float(fd_values.min()) if fd_values is not None and fd_values.notna().any() else None,
        'fd_max': float(fd_values.max()) if fd_values is not None and fd_values.notna().any() else None,
    }


def preflight_facts(dataset: Any, cfg: Mapping[str, Any], summary: Mapping[str, Any], atlas: Any) -> dict[str, Any]:
    """Describe input, selected contrast, exclusions and atlas consistently across interfaces."""
    from conninfpy.interpret.motion_qc import detect_fd_column

    design = cfg.get('design') or {}
    inference = cfg.get('inference') or {}
    snapshot = dataset.provenance.get('preflight_before_cleanup') or {}
    count = len(dataset.pheno)
    source = int(snapshot.get('source_observations', count))
    removed = int(snapshot.get('removed_observations', 0))
    used = summary.get('n_subjects_used')
    default_dropped = int(summary.get('n_subjects_in_data', count)) - int(used if used is not None else count)
    design_dropped = int(summary.get('n_dropped', default_dropped))
    condition = design.get('condition') or getattr(dataset, 'condition_column', None)
    duplicate_pairs = int(snapshot.get('duplicate_pair_rows', 0))
    duplicate_ids = int(snapshot.get('duplicate_id_rows', 0))
    if not snapshot and dataset.subject_ids is not None and len(dataset.subject_ids) == count:
        ids = pd.Series(dataset.subject_ids)
        duplicate_ids = int(ids.duplicated(keep=False).sum())
        if condition and condition in dataset.pheno:
            pairs = pd.DataFrame({'id': ids, 'condition': dataset.pheno[condition].reset_index(drop=True)})
            duplicate_pairs = int(pairs.duplicated(keep=False).sum())
    fd = detect_fd_column(dataset.pheno)
    kind = design.get('type')
    levels = design.get('levels') or []
    contrast = f'{levels[1]} - {levels[0]}' if kind in ('paired', 'two-sample') and len(levels) == 2 else None
    if kind == 'glm':
        contrast = f"predictor: {design.get('interest')}"
        if design.get('interest_reference') is not None:
            contrast += f"; reference: {design['interest_reference']}"
    method = str(inference.get('method', 'tfnbs')).lower()
    unit = 'component' if method == 'nbs' else 'block' if method == 'cnbs' else 'edge' if method in ('tfnbs', 'tstat', 'bonferroni', 'bh_fdr', 'bh_fdr_perm') else 'unknown'
    warnings = []
    errors = []
    if removed:
        warnings.append(f'{removed} observation(s) removed due to missing connectivity before design selection.')
    if design_dropped:
        warnings.append(f'{design_dropped} observation(s) excluded by design selection.')
    if duplicate_pairs:
        errors.append(f'{duplicate_pairs} observation(s) have duplicate subject/condition pairs before cleanup.')
    elif duplicate_ids and kind != 'paired':
        warnings.append(f'{duplicate_ids} rows have repeated subject IDs.')
    if fd is None:
        warnings.append('No framewise displacement (FD) column detected; motion cannot be assessed from these inputs.')
    return {
        'status': 'FAIL' if errors else 'WARN' if warnings else 'PASS',
        'source_observations': source, 'current_observations': count,
        'removed_missing_connectivity': removed,
        'missing_connectivity_observations': snapshot.get('missing_connectivity_observations'),
        'duplicate_id_rows': duplicate_ids, 'duplicate_pair_rows': duplicate_pairs,
        'used': summary.get('n_subjects_used'), 'pairs': summary.get('n_pairs_used'),
        'design_dropped': design_dropped, 'contrast': contrast,
        'predictor': design.get('interest'), 'reference': design.get('interest_reference') if kind == 'glm' else (levels[0] if levels else None),
        'confounds': design.get('confounds') or [], 'site': design.get('sites'),
        'fd_column': fd, 'atlas_source': getattr(atlas, 'source', None) if atlas is not None else None,
        'atlas_regions': len(atlas) if atlas is not None else None,
        'n_regions': summary.get('n_regions'), 'inference_unit': unit,
        'alpha': float(cfg.get('alpha', 0.05)), 'warnings': warnings, 'errors': errors,
    }
