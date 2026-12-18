from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class StudyExample:
    key: str
    title: str
    archive_name: str
    directory: str
    loader: str
    guidance: str


STUDY_EXAMPLES = (
    StudyExample(
        key="matrices",
        title="Connectivity matrices — synthetic format example",
        archive_name="conninf_matrices.zip",
        directory="conninf_matrices",
        loader="ConnectivityMatrixLoader",
        guidance="""**Synthetic format example only; values have no scientific meaning.**

After extraction, select the exact folder `conninf_matrices/` in **Study folder or 3D NumPy file path**. Set **Optional atlas metadata CSV path** to `conninf_matrices/atlas.csv` to use the supplied labels.

```text
conninf_matrices/
├── sub-01.npy
├── sub-02.npy
├── sub-03.npy
├── participants.tsv
└── atlas.csv
```

- **Layouts and formats:** one numeric 2D `.npy`, `.csv`, or `.tsv` matrix per observation; a single 3D `.npy`/`.npz` stack is also supported.
- **Shape and axes:** each matrix is square `(ROI, ROI)`, symmetric, and uses the same ROI order on both axes and across observations. A stack is `(observation, ROI, ROI)`. Declare whether values are correlations or Fisher-z values; inspection guesses from values but cannot establish their provenance.
- **Participant IDs:** filenames contain `sub-<ID>`; the example table uses the extracted IDs `01`, `02`, and `03` exactly. The recognized ID column is `participant_id`; `subject_id`, `subject`, `sub_id`, and `id` are also recognized. The optional `group` column supplies design metadata.
- **Atlas metadata:** `atlas.csv` is optional input, with one row per ROI in matrix order. `name` and `network` are required columns; `roi_id`, coordinates, and `hemisphere` are optional. You must confirm atlas identity and ROI order, or explicitly continue with unlabeled ROI indices.
- **Stack choice:** when importing a 3D stack instead, phenotype rows pair with array slices by row order and that order must also be confirmed.
""",
    ),
    StudyExample(
        key="timeseries",
        title="Regional time series — synthetic format example",
        archive_name="conninf_timeseries.zip",
        directory="conninf_timeseries",
        loader="TimeseriesDirectoryLoader",
        guidance="""**Synthetic format example only; values have no scientific meaning.**

After extraction, select the exact folder `conninf_timeseries/` in **Study folder or 3D NumPy file path**. Set **Optional atlas metadata CSV path** to `conninf_timeseries/atlas.csv` to use the supplied labels.

```text
conninf_timeseries/
├── sub-01.npy
├── sub-02.npy
├── sub-03.npy
├── participants.tsv
└── atlas.csv
```

- **Layouts and formats:** one numeric 2D `.npy`, `.csv`, or `.tsv` file per observation; a single 3D `.npy`/`.npz` stack is also supported. Tabular files must use a consistent delimiter and header convention.
- **Shape and axes:** each file is `(timepoint, ROI)`. All observations share ROI count and order; the example has 12 timepoints and 4 ROIs. A stack is `(observation, timepoint, ROI)`. Connectivity estimation is a subsequent choice, not part of these files.
- **Participant IDs and conditions:** filenames contain `sub-<ID>` and the example table uses exact IDs `01`, `02`, and `03`. A recognized participant ID column is required for strict matching; additional columns such as `group` or `condition` are optional design metadata.
- **Atlas metadata:** the optional CSV has one row per ROI in column order, with required `name` and `network` columns and optional `roi_id`, coordinates, and `hemisphere`. Confirm atlas identity and ROI order, or explicitly continue with unlabeled ROI indices.
- **Stack choice:** a 3D stack additionally requires confirmation that phenotype rows correspond to array slices in the displayed order.
""",
    ),
    StudyExample(
        key="nifti",
        title="Preprocessed fMRI — synthetic format example",
        archive_name="conninf_nifti.zip",
        directory="conninf_nifti",
        loader="NiftiDirectoryLoader",
        guidance="""**Synthetic format example only; image values have no scientific meaning.**

After extraction, select the exact folder `conninf_nifti/` in **Study folder or 3D NumPy file path**. Set **Atlas label NIfTI path** to `conninf_nifti/atlas.nii.gz` and **Optional atlas metadata CSV path** to `conninf_nifti/atlas.csv`.

```text
conninf_nifti/
├── sub-01_bold.nii.gz
├── sub-02_bold.nii.gz
├── participants.tsv
├── atlas.nii.gz
└── atlas.csv
```

- **Layouts and formats:** one preprocessed 4D `.nii` or `.nii.gz` image per observation, with filenames containing `sub-<ID>`.
- **Shape and axes:** images are `(x, y, z, time)` and must be in a common space compatible with the 3D integer label image. The example uses tiny `(2, 2, 2, 6)` images and two labels. ConnInfPy extracts regional time series; it does not establish preprocessing adequacy.
- **Participant IDs and metadata:** the auto-detected participant table needs a recognized ID column for strict matching. Other columns, including `group` or `condition`, are optional. The example IDs match exactly.
- **Required atlas input:** a 3D label NIfTI is required for extraction. Atlas CSV metadata is optional; when supplied, `name` and `network` are required and rows follow label order. `roi_id`, coordinates, and `hemisphere` are optional.
- **Required confirmation:** confirm atlas identity and ROI order, or explicitly continue with unlabeled ROI indices. Region count alone never selects an atlas.
""",
    ),
    StudyExample(
        key="fmriprep",
        title="fMRIPrep derivatives — synthetic format example",
        archive_name="conninf_fmriprep.zip",
        directory="conninf_fmriprep",
        loader="FmriprepDerivativesLoader",
        guidance="""**Synthetic format example only; image and confound values have no scientific meaning.**

After extraction, select the exact folder `conninf_fmriprep/` in **Study folder or 3D NumPy file path**. Set **Atlas label NIfTI path** to `conninf_fmriprep/atlas.nii.gz` and **Optional atlas metadata CSV path** to `conninf_fmriprep/atlas.csv`.

```text
conninf_fmriprep/
├── sub-01/func/
│   ├── sub-01_task-rest_desc-preproc_bold.nii.gz
│   └── sub-01_task-rest_desc-confounds_timeseries.tsv
├── sub-02/func/
│   ├── sub-02_task-rest_desc-preproc_bold.nii.gz
│   └── sub-02_task-rest_desc-confounds_timeseries.tsv
├── participants.tsv
├── atlas.nii.gz
└── atlas.csv
```

- **Layouts and formats:** BOLD files match `sub-*/func/*desc-preproc_bold.nii.gz`; each is 4D `(x, y, z, time)`. Confound TSVs follow the fMRIPrep `*desc-confounds_timeseries.tsv` naming convention. Task and run tokens are reported as observation conditions.
- **Participant IDs and metadata:** filenames contain `sub-<ID>` and the example participant table uses exact extracted IDs. A recognized ID column is required for strict matching; other phenotype columns are optional.
- **Required atlas input:** select a 3D label NIfTI in the same image space. Atlas CSV metadata is optional, with required `name` and `network` columns when supplied; rows follow ROI order.
- **Confounds:** the example supplies one table per BOLD. Missing tables require an explicit choice to proceed without confound regression. The draft defaults to strategy 4, 10 CompCor components, and no global-signal regression; verify that these choices fit the real study.
- **Required confirmations:** review exactly one confound table, or explicitly no regression, for every retained BOLD; confirm atlas identity and ROI order, or explicitly continue with unlabeled ROI indices.
""",
    ),
)


def study_example_bytes(example: StudyExample) -> bytes:
    resource = files("conninfpy.app").joinpath(
        "assets", "study_examples", example.archive_name
    )
    return resource.read_bytes()
