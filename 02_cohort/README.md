# Cohort overview

`python analysis/02_cohort/01_cohort_tables.py` builds the two reviewer-facing cohort
tables of the study:

* `results/cohort/cohort_inventory.csv` — one row per analysed unit (perfusion study,
  spatial section or TMA core, PDOX section, microdialysis catheter, nanopore library,
  patched neuron, multi-electrode recording) with its identifier, subject, condition,
  interval after surgery and the figure it appears in.
* `results/cohort/cohort_summary.csv` — one row per dataset with the number of units and
  subjects, the conditions per platform and time interval, the figure and whether the
  dataset was analysed here.

Config keys read: `clinical` (the sample annotation behind Table S1, one row per spatial
sample) and `microdialysis`. It additionally reads two tables written by other modules,
`results/perfusion_mri/shell_values.csv` and `results/patch_clamp/per_cell_measures.csv`,
so run `analysis/01_perfusion_mri` and `analysis/10_patch_clamp` first.

Datasets that were contributed as processed figures, or whose raw data are held at a
collaborating centre, have no unit table in this repository; they are carried in the
`REGISTRY` constant and marked `not available` where no count is on disk.
