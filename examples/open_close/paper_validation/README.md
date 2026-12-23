# Paired inference and publication checks

These runners generate paired EO/EC maps, EC repeat-run comparisons and descriptive agreement panels. They use `_shared/data.py` and `_shared/inference.py`; no classifier is fitted in this workflow. Outputs go to `../results/paper_validation/` (written `results/` below); figures go to `../results/plots/`.

| Script | Input and output |
|---|---|
| `run_paired_tfnbs.py` | Schaefer time series; cohort/retest TFNBS maps and edge CSVs in `results/` |
| `run_state_methods.py` | Paired state maps for all configured methods in `results/methods/` |
| `harmonize_pooled_cohorts.py` | Pooled state-preserving ComBat; `results/openclose_harmonized.npz` |
| `run_pooled_methods.py` | Explicit harmonized NPZ; pooled method maps in `results/methods/` |
| `run_retest_methods.py` | China complete EC-run pairs; repeat-run maps in `results/methods/` |
| `run_eh_sensitivity.py` | Parameter grid; `results/sensitivity/eh/` and a plot |
| `audit_openclose_agreement.py` | Saved cohort maps; `results/audit/` and the block-mass plot |
| `plot*.py` | Saved maps; publication plots |

```bash
python -m examples.open_close.paper_validation.run_paired_tfnbs --analyses ihb china china_retest
python -m examples.open_close.paper_validation.run_state_methods --n-perm 5000
python -m examples.open_close.paper_validation.regenerate_validation_results --dry-run
```

Inference runners accept `--data-dir`; paired/state/retest runners accept `--output`. Pooled inference accepts `--input` and `--output`. Harmonization accepts an output NPZ path. Plot defaults deliberately retain the publication artifact locations. Use each runner's `--help` for permutation budgets and seeds.

The paired, state and retest runners default to exact TFNBS integration (`--tfnbs-n none`) and one two-sided family (`--two-tailed`), with E=0.4 and H=3; `--tfnbs-n 10 --one-tailed` selects the legacy settings. The paired and state runners default to 5,000 permutations, the retest runner to 1,000. `run_pooled_methods.py` (1,000 permutations) and `run_eh_sensitivity.py` (200) use the `n=10` grid and the two-sided default. The sensitivity runner uses GPD acceleration; its outputs should not be described as exact-permutation maps. Agreement and detection counts are descriptive, and the EC repeat-run contrast includes scan order (run 0 was always first), so it is not an empirical null and does not measure specificity.
