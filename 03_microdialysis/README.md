# Microdialysis lactate (PDOX)

`python analysis/03_microdialysis/01_microdialysis_statistics.py` analyses dialysate
lactate at four catheter positions (intact brain, intact tumour, resection margin,
resection margin with sonication), n = 7 each, one measurement per animal.

Input is the tidy table under the config key `microdialysis`: one row per catheter with
`group`, `replicate` and `lactate_uM`. The raw acquisition data were exported from the
statistics program used at the recording site; that export is not read here, the tidy CSV
is the repository input. Analysis labels (`label`, `surgery`, `sonication`) are derived
from `group` when they are not already stored in the CSV.

Written to `results/microdialysis/`:

* `descriptives.csv` — n, mean with 95% CI, s.d., quartiles, geometric mean and skew.
* `normality.csv` — Shapiro–Wilk per group on the raw and log10 scale.
* `contrasts.csv` — the four pre-specified contrasts: Welch t-test, two-sided
  permutation test (50 000 draws) and Mann–Whitney U, each Holm-adjusted, with Hedges' g
  (20 000-draw BCa bootstrap), Cliff's delta and the ratio of geometric means.
* `pooled_post_hoc.csv` — the pooled post-surgical arm (n = 14) against intact brain;
  this pooling followed the null sonication contrast and is hypothesis-generating.
* `statistical_report.txt` — the full printed report, including the omnibus tests and the
  minimum detectable effect at n = 7 per group.
