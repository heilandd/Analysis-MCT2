# Peri-cavity perfusion MRI

Post-operative DSC perfusion around the resection cavity, with the mirrored
contralateral hemisphere as the within-patient reference.

Run in order from the repository root:

1. `python analysis/01_perfusion_mri/01_shell_profiles.py` — reads `mri`
   (one directory per patient and study date, holding the vendor parametric-map and
   brain-mask DICOM series and `seg_coreg.nii.gz`), builds 2 mm distance shells out to
   20 mm in normal-appearing brain on the cavity side, mirrors every shell voxel across
   the per-study midsagittal plane (fitted by maximising the Dice overlap of the brain
   mask with its own reflection) and writes per-study, per-shell medians and means to
   `results/perfusion_mri/shell_values.csv`, a per-study log to `run_log.csv` and one
   quality-control image per study to `results/perfusion_mri/qc/`.
2. `python analysis/01_perfusion_mri/02_patient_statistics.py` — reads
   `shell_values.csv` and writes `patient_level_statistics.csv` (Wilcoxon of the
   0–10 mm ipsi/contra ratio, mixed-model distance slopes, per-patient Spearman rho,
   first-study and all-studies scope) and `shell_values_with_ratio.csv`.

Shells with fewer than 20 finite voxels on either side are dropped before the ratio is
formed. Config key used: `mri`; everything else is written under `results/`.
