Draw a connectogram from your own matrix
========================================

Start with two files, **adjacency.csv** and **rois.csv**. Use your own files
or open the **visualization/** folder inside the shared package data archive
(the ``visualization`` component). It also holds **START_HERE.html**, an offline
standalone guide. You can draw and export the figure without participant data,
a study design, an atlas download or a statistical run.

Local app
---------

Use a ConnInfPy build that includes **Visualize**. From the source checkout,
install the app once with ``python -m pip install ".[app]"``. If you already
have the app, start with step 1.

1. Run ``conninfpy app`` and select **Visualize**. External uploads are
   available locally. Keep private data on your own machine.
2. Select **Binary 0/1 adjacency matrix** and upload **adjacency.csv**.
3. Under **ROI input**, select **ROI table CSV** and upload **rois.csv**.
4. Click **Preview ROI mapping**. Check the first few region names against
   the order of your matrix. The example starts with IDs 106, 11 and 12 and
   selects **85 pairs among 57 regions**.
5. Click **Draw external connectogram**. Download PNG for a slide, SVG for
   editing, or the node and edge tables to inspect the plotted connections.

To try the same example with p-values, switch to **p-value matrix**, upload
**pvalues.csv**, keep **rois.csv**, set **p threshold (strictly less than)** to
**0.05**, choose **adjusted** under **p-value type**, enter **edge** in
**Inference unit** and **Threshold-free NBS FWE** in **Correction / method note**.
Click **Preview ROI mapping** again. The same 85 pairs should appear.

Command line
------------

Run these commands from the folder containing the two CSV files. The first
prints the mapping without drawing. The second saves the figure and tables.

.. code-block:: bash

   conninfpy plot connectogram --adjacency-matrix adjacency.csv --rois rois.csv --preview-only
   conninfpy plot connectogram --adjacency-matrix adjacency.csv --rois rois.csv --out example.png

For the adjusted p-value example, use the following command.

.. code-block:: bash

   conninfpy plot connectogram --p-matrix pvalues.csv --rois rois.csv \
     --alpha 0.05 --p-type adjusted --inference-unit edge \
     --correction "Threshold-free NBS FWE" --out adjusted.svg

Prepare your own files
----------------------

* **Matrix** — a square, symmetric CSV with no header or row names. Use the
  same region order on both axes. Binary 1 means an edge is present and 0
  means absent. For p-values, only pairs with ``p < alpha`` are selected.
  Supply the original correction and inference unit if known. Drawing
  performs no statistical correction and assigns no effect direction.
* **ROI table** — one row per matrix row, with a unique ``roi_id`` and
  ``roi_name`` or ``label``. Optionally add ``group`` and ``hemisphere``.
  The example starts with ``106,106_masked,Temporal,R``. Never sort just
  the ROI table. Reorder both matrix axes with it.
* **Optional annotations** — use **annotations.csv** to change labels or
  groups by ``roi_id``. Keep the IDs stable. Skip this file if the labels in
  the ROI table are sufficient.

Other ways to identify regions
------------------------------

Keep the matrix and choose **one** of these alternatives in **ROI input**.

* **Atlas IDs** — select **Brainnetome 246** and use **brainnetome_ids.txt**,
  one ID per line in matrix order. Exact IDs require no coordinates. For
  your own study, confirm the atlas and ID convention first.
* **MNI sphere coordinates** — use **coordinates.csv**, check **Use radius_mm
  column**, and turn off **Project to Brainnetome** to keep the original
  regions. Supply ``x,y,z`` in millimetres. For a common radius, omit the
  ``radius_mm`` column and enter the radius in the app.
* **Binary NIfTI masks** — select the 57 files in **masks/** in matrix
  order, from ``roi_00_`` to ``roi_56_``. Check the preview after upload.
  The filename stem supplies the default label.
* **Multilabel NIfTI parcellation** — upload **parcellation.nii.gz** and
  **rois.csv**. Each positive integer voxel label must match its ROI ID.
  Zero represents background.

For Brainnetome labels or projection, review the atlas terms before using
``conninfpy download-atlases --atlas bna --accept-licenses``. For projection,
confirm that the input geometry is in the requested MNI152NLin6Asym space.
Check coverage and ambiguous or unassigned regions in the preview. Two
regions can project to the same atlas parcel. Keep the node and edge tables
to trace connections back to the original regions.

About the example
-----------------

The two matrices come from the same TMFC Game versus Control result
(5,000 permutations). The example preserves the supplied ROI list order.
The correspondence to the matrix axes and the Brainnetome IDs inferred
from ROI names have not been independently confirmed. The coordinates
assume MNI space and the 5 mm radii are illustrative. The masks and
parcellation use selected Brainnetome 2 mm parcels as stand-ins for the
original study masks. Use them to learn the interface. They cannot establish
the original study's spatial overlap.

The **visualization/** folder includes the Brainnetome attribution and terms in
``NOTICE_BRAINNETOME.txt``. See Fan et al. (2016), The Human Brainnetome
Atlas, https://doi.org/10.1093/cercor/bhw157.
