Draw a connectogram from your own matrix
========================================

Start with two files, **adjacency.csv** and **rois.csv**. Use your own files
or open the **visualization/** folder inside the shared package data archive
(the ``visualization`` component). It also holds **START_HERE.html**, an offline
standalone guide. You can draw and export the figure without participant data,
a study design, an atlas download or a statistical run.

Local app
---------

Use a ConnInfPy install that includes **Visualize**. Install the app once with
``python -m pip install "conninfpy[app]"`` (or ``python -m pip install ".[app]"``
inside a source checkout). If you already have the app, start with step 1.

1. Run ``conninfpy app`` and select **Visualize**. External uploads are
   available locally. Keep private data on your own machine.
2. In **1 · Matrix** upload **adjacency.csv**. The workspace reads it as binary
   adjacency without asking anything else; the **p threshold** appears only for
   p-value matrices. Optional **Inference details** stay collapsed:
   **Inference unit** uses the visualization default ``edges`` when omitted or
   blank, while **p-value type** and **Correction / method note** default to
   *unknown* (and no unit or correction is inferred).
3. In **2 · Regions** choose **ROI table CSV** and upload **rois.csv**. The
   number of rows and the first IDs are shown so you can compare them with the
   matrix order.
4. The result appears as soon as the inputs are valid; there is no preview or
   draw button. The line above it shows the counts, the mapping mode and the
   threshold that produced the pairs. Changing any input replaces the result.
5. One large **Interactive connectogram** fills the width below the summary: a
   single circle with both hemispheres on it, coloured sectors for the input
   regions, radial parcel labels, inner gyrus rings and labels, outer lobe
   labels, and the selected pairs as curves inside. With Brainnetome metadata
   the full 246-parcel scaffold is drawn and parcels outside the input are
   shown as empty grey sectors; input regions without a selected pair keep
   their colour with a dashed outline.
6. Hover a sector **or** a label to highlight that region, its pairs and its
   neighbours while everything else dims; the line above the circle names the
   region, its ID, hemisphere and pair count. Click or tap to pin the
   selection; **Clear** or **Escape** releases it. Arrow keys move between
   parcels and **Enter** pins. Search by name or ID, filter by hemisphere,
   lobe or network, make fine label-size adjustments (±1 around default on
   Brainnetome views), switch to **Connected only** or **All labels**, use
   **Zoom +** and **Zoom −** for small adjustments (~±5%) around the fitted
   circle with pan clamped inside the frame, and click **Fit circle** to
   return to the neutral view. Scrolling moves the page. **Fullscreen** also expands inside the app when an embedded
   frame blocks native fullscreen; **Enlarge** opens a wide dialog.
7. **Theme** switches the same circle between the white default and a dark
   screen palette. The figure opens white in the app, inside an embedded frame
   and in the downloaded HTML; printing always uses the light palette, hides
   the controls and fits the whole circle on the page.
8. **Downloads and publication export** holds **Interactive HTML** (one
   offline file with the same circle; it needs no network and no other file),
   **Nodes CSV** and **Pairs CSV**. Tick **Prepare the publication figure
   (PNG / SVG)** to draw the static matplotlib circle on request and download
   the white-background **PNG** and **SVG**.

To try the same example with p-values, upload **pvalues.csv** instead. Values in
[0, 1] that are not all 0 or 1 are only *consistent* with p-values, so the
workspace asks you to confirm the interpretation before drawing. The confirmation belongs to the file you confirmed: replacing the matrix with
another ambiguous file asks again. Confirm
**p-values**, set **p threshold (strictly less than)** to **0.05**, and open
**Inference details** to choose **adjusted**, enter **edge** in **Inference
unit** and **Threshold-free NBS FWE** in **Correction / method note**. The same
85 pairs among 57 regions appear. A matrix with negative values or values above
1 (correlations, effects, weights) is reported as unsupported and is never read
as probabilities.

From an analysis
----------------

In **Analyze**, the results page offers **Open in Visualize** for a finished
one-sided or two-sided edge-level run. The handoff comes from that completed
run, not from a mutable Design or Analysis draft. It preserves the real signed
contrast (for example, **Group 1 − Group 0**, **close − open**, or the named
continuous predictor), method, correction, tested family, inference unit,
tail policy and original run α as provenance. The p-values are not recomputed.

The display threshold initially equals the original run α but is editable.
Visualize selects pairs only when their corrected **p < display threshold**;
changing this control changes only the drawing and does not recalibrate the
family or rewrite the result. Results uses **p ≤ run α**, so an edge exactly
equal to the threshold can be a reported detection but omitted from the
connectogram. For a two-sided run, the original joint family and its α remain
the provenance for both directions. Both directions are available through a
direction filter with their pair counts shown together; the circle draws one
direction at a time because it has no per-edge direction channel, and neither
direction is reinterpreted as a one-sided family. Runs whose p-values belong
to components or blocks, parameter grids, and omnibus F tests are not offered,
because an edge-level picture would misstate them.

Schaefer/Yeo matrix axes and compact Results tables use **Compact** display
labels that retain hemisphere, network, subregion and informative suffixes,
with stable ID suffixes for collisions and tick thinning on dense matrices.
Visualize also offers Original, ROI ID and no-label modes, and hover retains the
region identity. Compact labels are display-only: stored data, matching and
canonical CSV/ZIP exports keep the full original ROI names and IDs.

A handed-off run is drawn as native Brainnetome 246 only when its atlas
metadata matches the packaged Brainnetome 246 IDs, names and hemispheres; then
the outer gyrus and lobe rings and the lobe filters are restored in the
matrix's original ROI order. A source label, matrix size, ID range or partial
name match alone never selects Brainnetome rendering, and if the packaged
atlas metadata is unavailable the run keeps its original region labels.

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
  Supply the original correction and inference unit if known (when omitted or
  blank, external visualization defaults the inference unit to ``edges``).
  Drawing
  performs no statistical correction and assigns no effect direction.
* **ROI table** — one row per matrix row, with a unique ``roi_id`` and
  ``roi_name`` or ``label``. Optionally add ``group`` and ``hemisphere``.
  The example starts with ``106,106_masked,Temporal,R``. Never sort just
  the ROI table. Reorder both matrix axes with it.
* **Optional annotations** — **annotations.csv** replaces labels or groups
  by ``roi_id``. It must contain a row for every ROI of the matrix (a missing
  ``roi_id`` is an error), and the IDs must stay those of the ROI table. Skip
  this file if the labels in the ROI table are sufficient.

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
* **Binary NIfTI masks** — three ways to provide them. **Upload files** keeps
  your selection order. **Select folder** picks the whole **masks/** folder in
  the browser.
  **Folder on this machine** takes a folder path and reads it on the machine
  running the app. Both folder ways sort the files by name, so the workspace
  shows the first and last file and asks you to confirm that this is the matrix
  order before drawing. A file listed twice, or the same file name in two
  subfolders, is reported instead of being resolved by guessing. The filename
  stem supplies the default label.
* **Multilabel NIfTI parcellation** — the same three ways. Upload
  **parcellation.nii.gz** and **rois.csv** individually, pick a folder that
  holds the image and its label table, or give a folder path. When a folder
  holds several images or several tables you choose which one to use. With
  **Select folder** you can also attach a companion label table or ROI IDs as
  single files; the companion overrides a table found in the folder. Each
  positive integer voxel label must match its ROI ID. Zero represents
  background.

Choose **Original regions** to keep your own labels, or **Brainnetome 246** to
project the geometry onto the atlas. Projection needs the MNI space of the
input; nothing is assumed, and without a selection nothing is projected. For
Brainnetome labels or projection, review the atlas terms before using
``conninfpy download-atlases --atlas bna --accept-licenses``. Masks and parcels
require an explicit MNI152NLin6Asym declaration. For spheres, the MNI152
and MNI152NLin2009cAsym options use the supplied coordinates directly
without registration. Treat those annotations as approximate. The atlas
grid is consistent with the FSL MNI152 grid, but its header does not
identify the exact template version.

Brainnetome has no cerebellar regions, so cerebellar input stays unassigned
unless you tick **Include cerebellum (SUIT)**. The option appears once the SUIT
atlas is downloaded (**Data → Atlas metadata**, or ``conninfpy download-atlases
--atlas suit --accept-licenses``) and is then on by default. It adds 34
cerebellar regions; where both atlases label a voxel, Brainnetome is used. In
Python, pass ``cerebellum="anatom"`` to ``prepare_external_connectogram``. The
annotation page has the same option.

The line above
the views always shows how many regions were placed, the mean labelled coverage
and how many are ambiguous or unassigned; **Mapping details** lists them. Two
regions can project to the same atlas parcel and stay separate regions. Keep
the node and edge tables to trace connections back to the original regions.

About the example
-----------------

The two matrices come from the same TMFC Game versus Control result
(5,000 permutations). The example preserves the supplied ROI list order.
The correspondence to the matrix axes and the Brainnetome IDs inferred
from ROI names have not been independently confirmed. The coordinates
assume MNI space and the 5 mm radii are illustrative. The masks and
parcellation are synthetic spheres, not anatomical regions and not an atlas.
Use them to learn the interface. They cannot establish the original study's
spatial overlap.

The **visualization/** folder contains no atlas images. It lists Brainnetome
region numbers; ``NOTICE_BRAINNETOME.txt`` gives the terms for the atlas itself.
See Fan et al. (2016), The Human Brainnetome Atlas,
https://doi.org/10.1093/cercor/bhw157.
