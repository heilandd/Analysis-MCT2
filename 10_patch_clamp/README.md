# Patch-clamp electrophysiology of wild-type and MCT2-knockout neurons

Whole-cell current-clamp recordings of cultured cortical neurons, compared between wild-type and
MCT2-knockout cells. All counts, medians and group sizes are computed from the input tables; no
sample size is written into the code.

| script | what it computes |
|---|---|
| `01_cell_measures.py` | per-cell table (firing, burst and waveform measures, active and bursting calls), osmolarity QC and the group summary with an exact Mann-Whitney test, Hodges-Lehmann shift and Cliff's delta per endpoint (Benjamini-Hochberg within endpoint family) |
| `02_proportion_statistics.py` | Fisher exact tests with odds ratios for the proportion of active and of bursting neurons, including the test restricted to active cells, plus the minimal detectable effects and the rank-sum permutation check |

Inputs come from the `patch_clamp` entry of `config/paths.yaml`; results are written to
`results/patch_clamp/`. Run `01_cell_measures.py` first — `02_proportion_statistics.py` reads its
two output tables.

```
python analysis/10_patch_clamp/01_cell_measures.py
python analysis/10_patch_clamp/02_proportion_statistics.py
```
