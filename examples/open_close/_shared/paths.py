"""Open-Close study inputs and the results layout: one folder per workflow."""
from examples._shared.paths import ROOT, DATASETS, external_dataset_path, results_path

STUDY = ROOT / "examples" / "open_close"
DATA_DIR = external_dataset_path("demo/open_close", DATASETS / "demo" / "open_close")
RESULTS = results_path("open_close", STUDY / "results")
PLOTS = RESULTS / "plots"                                # publication figures
PAPER = RESULTS / "paper_validation"                     # paired maps, controls, sensitivity, audit
METHOD_MAPS = PAPER / "methods"                          # per-method paired p-maps
ATLAS_STABILITY = RESULTS / "atlas_stability"
STRUCTURAL_PRIOR = RESULTS / "structural_prior"
FEATURE_STABILITY = RESULTS / "feature_stability"
ML_TRANSFER = RESULTS / "ml_transfer"
