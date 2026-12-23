# Mouse resection model (PDOX Visium)

Spatial transcriptomics of the patient-derived orthotopic xenograft model: one control section
with an untouched tumour and one section 5 d after tumour resection. The mixed human-mouse
reference lets the residual tumour (human reads) and the host brain (mouse reads) be analysed
separately. Run the scripts in order from the repository root; each reads what the earlier ones
wrote to `results/mouse_model/`. One section per condition, so every spot-level test is
descriptive and reported as such.

1. `01_species_assignment.py` - gene-level species call by Ensembl prefix, per-spot human and
   mouse UMI totals and the high-confidence spot call (human ratio > 0.75, mouse < 0.25,
   intermediate spots excluded).
2. `02_distance_profiles.py` - micrometre distance of every spot from the cavity (resection) or
   tumour (control) mask in hires pixel space, distance bins, host programme scores per spot and
   bin, and the neuron-rich subset (neuron content >= the control-section median).
3. `03_gsea_programmes.py` - prerank GSEA of the neuron-rich peri-cavity spots against the
   neuron-rich peri-tumour control spots (Welch-t ranking, 1,000 permutations) and the NES
   comparison with the human Visium neuron compartment.
4. `04_cell2location.py` - species-resolved deconvolution (human reads to the malignant classes,
   host reads to the non-malignant ones; 8 cells per location, detection alpha 20, 3,000 epochs)
   with the expected host expression per class.
5. `05_compartment_expression.py` - compartment-specific host expression from that split: panel
   scores per distance bin, the resection versus control contrast within 1,000 um and the
   compartment share of the lactate-machinery counts.

Config keys (`config/paths.yaml`): `visium_mouse`, `mouse_masks`, `visium_reference`, `msigdb`,
`enrichr_sets`. Script 03 also reads `results/visium_human/gsea_compartments.csv` (module 04).
