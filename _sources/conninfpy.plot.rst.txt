conninfpy.plot
==============

.. automodule:: conninfpy.plot
   :members:

External p-value and binary adjacency connectograms
----------------------------------------------------

``conninfpy plot connectogram`` renders unsigned connectograms from externally
computed matrices without performing new inference or inventing significance
or edge signs. Select either ``--p-matrix`` (strict ``p < alpha`` selection)
or ``--adjacency-matrix`` (binary symmetric ``0/1`` presence only). Matrix rows
and columns must follow the exact ROI input order.

Three ROI modes are supported (plus ``--preview-only`` to inspect the node
mapping before rendering):

1. **Original ROI mode (no Brainnetome dependency)**::

    conninfpy plot connectogram --adjacency-matrix adj.csv \
      --rois rois.csv --annotations annotations.csv \
      --inference-unit edge --correction "Threshold-free NBS FWE" \
      --out connectogram.svg

   Supports ``--rois`` (``roi_id``, ``roi_name``/``label``, optional ``group``,
   ``hemisphere``, ``network``, ``color``, or ``mask_path``), ``--masks``
   (individual binary ``.nii``/``.nii.gz`` files; default labels are filename
   stems), ``--parcellation`` (3D integer NIfTI matched by ``roi_id``; default
   labels are voxel IDs), ``--coordinates ... --project-to none``, or
   ``--atlas schaefer200`` / custom atlas CSV. Optional ``--annotations`` CSV
   is keyed by ``roi_id`` and preserves matrix order.

2. **Native Brainnetome-246 mode**::

    conninfpy plot connectogram --p-matrix p.csv --roi-ids ids.txt \
      --atlas bna --alpha 0.05 --p-type adjusted \
      --inference-unit edge --out connectogram.svg

   Accepts any subset and joint permutation of Brainnetome IDs ``1..246``
   (e.g., ``17, 3, 42``) and renders the mirrored BNA scaffold and Yeo-7 ring.

3. **Brainnetome projection mode**::

    # Sphere approximation (radius_mm column or scalar --radius-mm)
    conninfpy plot connectogram --p-matrix p.csv --coordinates seeds.csv \
      --project-to bna --space MNI152NLin6Asym --radius-mm 6 --out spheres.svg

    # Volumetric overlap from multilabel parcellation or binary masks
    conninfpy plot connectogram --adjacency-matrix adj.csv --rois rois.csv \
      --parcellation labels.nii.gz --project-to bna --space MNI152NLin6Asym \
      --out parcel_bna.svg

   Supports MNI spheres (with optional inline ``roi_id``, ``roi_name``/``label``,
   ``group``, ``hemisphere``), multilabel 3D NIfTI parcellations, and individual
   binary ``--masks``. Original ``roi_id`` values, labels, and pairs are
   preserved even when projections coincide or coverage is zero. Node and edge
   tables (``*_nodes.csv``, ``*_edges.csv``) and PNG/SVG exports match between
   Python, CLI, and the local Streamlit data page.

For 80 or more nodes, the circle uses short radial plot IDs mapped explicitly
in ``*_nodes.csv``. Supply every CSV field, including empty cells for symmetric
missing p-values; rows with mismatched column counts are rejected.
