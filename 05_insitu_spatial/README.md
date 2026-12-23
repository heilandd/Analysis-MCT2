# In situ spatial transcriptomics (Xenium hBrain-338, Xenium 5K atlas, MERFISH 500)

Run the scripts in order from the repository root; each one reads the tables written by the
previous ones from `results/insitu/`.

1. `01_cell_counts_cache.py` — caches the integrated count matrix (`counts.npz`, `genes.txt`),
   the per-cell metadata of the nine 338-gene sections and the section annotation
   (`sections.csv`).
2. `02_neuron_call.py` — marker-based per-cell neuron call with spatial support, and the zone
   assignment (tumour core / infiltrative edge / tumour-free) from the labelled composition
   within 100 um.
3. `03_vessel_objects.py` — DBSCAN vessel objects (eps 20 um, min 4 cells), the perivascular
   zone (<= 30 um), per-section vessel metrics on all three platforms, and the paired
   perivascular statistics.
4. `04_composition_neighbourhood.py` — coarse cell-type composition per section, the paired
   initial-to-re-resection change, and the squidpy neighbourhood enrichment of the 338-gene
   sections (10 neighbours, 200 permutations).
5. `05_niches.py` — niche clustering (30 nearest labelled neighbours within 100 um, 14
   classes, MiniBatchKMeans k = 10) and the paired niche-fraction changes.
6. `06_programmes.py` — hypoxia and glycolysis per cell, distance bin, niche and section, the
   5K hypoxia gradient per core, and the neuron neighbourhoods and programmes.
7. `07_atlas_programmes.py` — 5K atlas programmes per cell class against normal brain, and the
   atlas neuron programmes versus local malignant burden with the spillover control.

Config keys used: `xenium_integrated`, `xenium_runs`, `xenium_atlas`, `merfish`,
`visium_processed`, `clinical`. All outputs go to `results/insitu/`: cached matrices, the
per-cell tables (`cells_annotated.parquet`, `niches_cells.parquet`,
`atlas_neurons_scored.parquet`), the per-section and per-core tables, and the written
statistics summaries `stats_perivascular.md`, `stats_niches.md`, `stats_hypoxia.md` and
`stats_atlas5k_celltype.md`.
