# Human Visium sections

Spatial transcriptomics of the human cohort (initial resections, early re-resections 7-10 d after
surgery, late recurrences > 100 d). Run the scripts in order from the repository root; each reads
the tables the earlier ones wrote to `results/visium_human/`.

1. `01_spot_scores.py` - spot QC (>= 500 counts, >= 250 genes), log-normalisation and
   `score_genes` programme scores on the pooled cohort, the eight activity genes read back from the
   Space Ranger matrices, the cohort-wide neuron-rich tertile and the assay stratum per section.
2. `02_section_statistics.py` - section and patient medians, Mann-Whitney with Cliff's delta
   (10,000-resample CI) against the initial resections, Spearman against predicted time, the
   co-variation of the read-outs inside neuron-rich spots, matched pairs and assay strata.
3. `03_compartments.py` - dominant-compartment call per spot (marker z >= 0.5, else Mixed) and
   programme scores per section x compartment with the early and late effects.
4. `04_pseudobulk_gsea.py` - pseudobulk per section x compartment and `gseapy` prerank GSEA
   (Welch-t ranking, 1,000 permutations) against Hallmark and the curated sets.
5. `05_cell2location.py` - deconvolution against the snRNA-seq signature (8 cells per location,
   detection alpha 20, 3,000 epochs), per-section group shares and marker-score concordance.
6. `06_celltype_expression.py` - cell-type-specific expression from the posterior
   (`x_sg * w_sf * g_fg * m_g / mu_sg`), scored per compartment on spots with >= 300 attributed
   counts, section pseudobulk, contrasts and within-patient pairs.

Config keys (`config/paths.yaml`): `visium_cohort`, `visium_spaceranger`, `visium_processed`,
`visium_reference`, `clinical`, `msigdb`, `enrichr_sets`.
