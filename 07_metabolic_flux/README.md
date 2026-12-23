# Metabolic module fluxes (scFEA)

Glycolytic and lactate-handling fluxes are estimated with scFEA (Alghamdi et al. 2021) on the
human M168 module set, for the human Visium pseudobulks, the xenograft sections (host and
residual-tumour reads separately) and the human cortical slices. Run the scripts in order from
the repository root; results are written to `results/metabolic_flux/`.

1. `01_prepare_inputs.py` - the four CPM input matrices (genes x samples): human pseudobulks per
   section x dominant compartment (poly-A sections only), xenograft pseudobulks per compartment x
   distance bin, per-spot host (>= 500 UMI) and residual-tumour (>= 300 UMI) reads of the
   xenograft sections, and every slice spot with >= 500 UMI.
2. `02_run_scfea.py` - one scFEA run per input matrix with `module_gene_m168.csv`,
   `cmMat_c70_m168.csv`, `cName_c70_m168.csv`, imputation off and 100 epochs; it only restores
   `DataFrame.append`, which pandas 2 removed and scFEA still calls.
3. `03_flux_summaries.py` - the modules reported in the paper (M_71 glucose uptake, M_1 glucose to
   G6P, M_4 glycolysis to pyruvate, M_6 pyruvate to lactate, M_78 lactate export, M_5 pyruvate
   oxidation, oxidative ratio M_5/(M_5+M_6)), per-compartment and per-distance-bin summaries, the
   early (7-10 d) versus initial contrasts and the abundance-weighted flux shares.

scFEA is cloned separately (`git clone https://github.com/changwn/scFEA`) and pointed to by the
`scfea` entry of `config/paths.yaml`; `electrogenomics` supplies the slice objects,
`visium_assay_strata` the poly-A restriction and module 04 the human pseudobulks. `flux_slice_spots.csv` keeps the original module identifiers, which the
electrogenomics module (09) renames itself.
