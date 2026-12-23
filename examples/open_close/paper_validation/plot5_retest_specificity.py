"""
State contrast and repeat-run contrast per method (China cohort).

Descriptive edge counts at α=0.05 for open vs close (EC0 - EO) and for the
two close-eyes runs (EC1 - EC0), side by side for each method (TFNBS,
NI-TFNBS, FBC-TFNBS, NBS τ=2.0, NBS τ=3.0, BH-FDR, t-stat).

The repeat-run contrast is confounded with scan order: the first close run
was always acquired first, and only the open run and the second close run were
randomized. It is not an empirical null. Its counts do not measure FWER or
specificity, and a lower count can also reflect lower sensitivity.
False-positive control is assessed by simulation in examples/simulations.

Inputs : results/paper_validation/methods/pmap_china_{method}.npz           (state contrast)
         results/paper_validation/methods/pmap_china_retest_{method}.npz    (repeat runs)
Output : results/plots/plot5_retest_specificity.png
"""
from __future__ import annotations


from pathlib import Path as _Path
import sys as _sys

if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from examples.open_close._shared.paths import METHOD_MAPS as MAPS_DIR, PLOTS

ALPHA = 0.05

METHODS = ["tstat", "tfnbs", "ni_tfnbs", "fbc_tfnbs", "nbs_20", "nbs_30", "bh_fdr"]
PRETTY = {
    "tstat":    "t-stat",
    "tfnbs":    "TFNBS",
    "ni_tfnbs": "NI-TFNBS",
    "fbc_tfnbs":"FBC-TFNBS",
    "nbs_20":   "NBS τ=2.0",
    "nbs_30":   "NBS τ=3.0",
    "bh_fdr":   "BH-FDR",
}


def _load_pmap(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (p_min over tails, n) flattened over upper triangle. None if missing."""
    if not path.exists():
        return None
    d = np.load(path)
    arrs = [d[k] for k in d.files]
    p_min = arrs[0].copy()
    for a in arrs[1:]:
        p_min = np.minimum(p_min, a)
    iu = np.triu_indices(p_min.shape[0], k=1)
    return p_min[iu]


def _n_sig(path: Path, alpha: float) -> int:
    """Count edges significant in EITHER tail at α."""
    p = _load_pmap(path)
    return 0 if p is None else int((p < alpha).sum())


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)

    # ---- counts for left panel -----------------------------------
    state_n = []
    repeat_n = []
    for m in METHODS:
        state_n.append(_n_sig(MAPS_DIR / f"pmap_china_{m}.npz", ALPHA))
        repeat_n.append(_n_sig(MAPS_DIR / f"pmap_china_retest_{m}.npz", ALPHA))

    fig, ax_bar = plt.subplots(figsize=(10, 7), constrained_layout=True)

    # ---- Panel A — bar chart -------------------------------------
    x = np.arange(len(METHODS))
    w = 0.4
    ax_bar.bar(x - w/2, state_n, w, label="State (Open vs Close)",
               color="#2a8a4a", edgecolor="black")
    ax_bar.bar(x + w/2, repeat_n, w, label="Repeat runs (Close 1 vs Close 0)",
               color="#aa3030", edgecolor="black")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([PRETTY[m] for m in METHODS], rotation=30, ha="right")
    ax_bar.set_ylabel(f"# edges significant at α={ALPHA} (pos ∪ neg)")
    ax_bar.set_title(
        "Edge counts: state and repeat-run contrasts (China paired)\n"
        "Descriptive; the repeat-run contrast includes scan order"
    )
    ax_bar.legend(loc="upper left")
    for i, (s, r) in enumerate(zip(state_n, repeat_n)):
        ax_bar.text(i - w/2, s, str(s), ha="center", va="bottom", fontsize=9)
        ax_bar.text(i + w/2, r, str(r), ha="center", va="bottom", fontsize=9)
    ax_bar.set_ylim(0, max(1, *state_n, *repeat_n) * 1.18)

    fig.suptitle(
        "State and Repeat-Run Contrasts by Method (TF-NBS: E=0.4, H=3.0)\n"
        "(China, eyes closed: run 0 always first)",
        fontsize=16, fontweight='bold'
    )
    out = PLOTS / "plot5_retest_specificity.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved: {out}")

    # Headline table
    print("\nEdge counts (descriptive):")
    print(f"  {'method':10s}  {'state':>8s}  {'repeat':>8s}")
    for m, s, r in zip(METHODS, state_n, repeat_n):
        print(f"  {PRETTY[m]:10s}  {s:8d}  {r:8d}")


if __name__ == "__main__":
    main()
