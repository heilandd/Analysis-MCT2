# Electrogenomics: human cortical slices

Visium spatial transcriptomics of resected human cortex registered to the multi-electrode array
recording of the same slice, in three conditions (`nodrug` baseline, `8mMK` 8 mM potassium,
`5uMgabazine` gabazine). Every in-tissue electrode is matched to the spots within 150 um (KD-tree on
the image coordinates) and tested against its own network read-outs. Run in order from the
repository root.

1. `01_electrode_features.py` - mean transporter expression (log1p CP10k), programme scores (lactate
   metabolism, glycolytic export, neuron markers, immediate-early genes), the cell2location neuronal
   and malignant shares and the connectivity signature under every electrode; per-slice Spearman
   correlations and mixed models with a random intercept per slice, on within-slice z scores,
   against network-spike participation, degree centrality and firing rate, with the neuronal share
   as a covariate.
2. `02_flux_vs_connectivity.py` - the same against the scFEA module fluxes under each electrode
   (glucose uptake, glucose to G6P, glycolysis to pyruvate, pyruvate to lactate, lactate export,
   pyruvate oxidation, oxidative ratio), with and without adjustment for the neuronal share. The
   per-spot fluxes come from `results/metabolic_flux/flux_slice_spots.csv` (module
   `07_metabolic_flux`), keyed by `sample` and `barcode` or by one `<slice>|<barcode>` column, with
   the scFEA module ids `M_1`, `M_4`, `M_5`, `M_6`, `M_71`, `M_78`.

Input tables under `electrogenomics/`:
- `spots.csv`, one row per Visium spot: `sample`, `barcode`, `tumour`, `x`, `y` (image units),
  `um_per_unit` (micrometres per image unit, constant per slice), `total_counts` (library size),
  `connectivity` (tumour-neuron connectivity signature), `count_<GENE>` for the panel genes and
  `c2l_<cell type>` for the cell2location q05 abundances (level-4 names).
- `electrodes.csv`, one row per electrode and condition: `sample`, `tumour`, `drug`, `electrode`,
  `x`, `y` (image units), `in_tissue` (within one spot spacing of the tissue) and the read-outs
  `percentage_nonrandom_spikes`, `degree_centrality`, `degree`, `firing_rate`. Repeated rows of one
  electrode are averaged by the loader.
- `connections.csv`, one row per functional connection: `sample`, `drug`, `x`, `y`, `xend`, `yend`,
  `weight`, `physical_distance_um`.

Config keys (`config/paths.yaml`): `electrogenomics`. Outputs: `results/electrogenomics/`.
