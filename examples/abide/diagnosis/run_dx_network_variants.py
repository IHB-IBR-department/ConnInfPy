
from pathlib import Path as _Path
import sys as _sys

if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import numpy as np
from pathlib import Path
from conninfpy import AtlasInfo, analyze
from examples.abide.age._inference_cli import describe_contract, write_metadata

from examples._shared.paths import results_path

HERE = Path(__file__).resolve().parents[1]
DATA_FILE = results_path("abide", HERE / "results") / "abide_prepared.npz"
OUT_DIR = results_path("abide", HERE / "results") / "diagnosis"

def run_variants():
    data = np.load(DATA_FILE, allow_pickle=True)
    Y = data["connectivity_z"]
    group = data["group"].astype(float)
    confounds = np.column_stack([data["age"].astype(float), data["sex"].astype(float), data["mean_fd"].astype(float)])
    sites = data["site"]
    net_labels = data["net_labels"]
    
    # Atlas for CSV export
    network_order = list(data["network_order"])
    atlas = AtlasInfo(labels=[str(x) for x in data["roi_names"]], 
                      networks=[network_order[i] for i in net_labels.astype(int)])

    # ConnInfPy 2.0.0 contract: exact integration (n=None), one two-sided family,
    # missing connectivity per available case (never zero-imputed).
    common = dict(Y=Y, interest=group, confounds=confounds, sites=sites, 
                  harmonize="combat_site_dummies_glm", fisher_z=False, n_permutations=500, rng=42,
                  e=0.4, h=3.0, n=None, start_thres=1.65, two_tailed=True, missing="available_case")
    print(f"  {describe_contract(None, True)}")

    # 1. NI-TFNBS
    print("Running NI-TFNBS...")
    out = analyze(**common, method="ni_tfnbs", net_labels=net_labels)
    out.to_csv(OUT_DIR / "dx_ni_tfnbs_edges.csv", atlas=atlas)

    # 2. FBC-TFNBS
    print("Running FBC-TFNBS...")
    out = analyze(**common, method="fbc_tfnbs", net_labels=net_labels)
    out.to_csv(OUT_DIR / "dx_fbc_tfnbs_edges.csv", atlas=atlas)

    # 3. cNBS
    print("Running cNBS...")
    out = analyze(**common, method="cnbs", net_labels=net_labels)
    out.to_csv(OUT_DIR / "dx_cnbs_edges.csv", atlas=atlas)

    write_metadata(
        OUT_DIR / "dx_network_variants_meta.json", script=Path(__file__).name,
        methods=["ni_tfnbs", "fbc_tfnbs", "cnbs"], contrast="ASD vs HC",
        harmonize="combat_site_dummies_glm", e=0.4, h=3.0, n=None, start_thres=1.65,
        tfnbs_n=None, two_tailed=True, n_permutations=500, seed=42,
        n_subjects=int(Y.shape[0]), n_rois=int(Y.shape[1]),
    )

if __name__ == "__main__":
    run_variants()
