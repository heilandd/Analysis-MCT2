# Nanopore bulk RNA-seq of purified cortical neurons

Twelve libraries: MCT2fl/fl neurons transduced with a control or a Cre lentivirus, cultured
without or with 10 mM lactate, three replicates per group. The two culture batches are perfectly
confounded with the lactate factor, so the lactate main effect is exploratory; the genotype
effects within each lactate condition and the interaction are the defensible contrasts.

| script | what it computes |
|---|---|
| `01_deseq2.R` | library QC, PCA and sample correlation, `~ genotype * lactate` with the five contrasts (apeglm shrinkage where available), normalised and vst matrices, transporter validation table |
| `02_gsea.R` | fgsea on MSigDB Hallmark, GO biological process and the curated sets in `curated_gene_sets.tsv` |
| `03_sensitivity_lowdepth.R` | the same model without the two libraries below 200,000 assigned reads, with the Spearman and sign concordance of the log fold changes |

`curated_gene_sets.tsv` holds one set per line: name, tab, comma-separated mouse gene symbols.
Inputs come from the `rnaseq_counts` and `rnaseq_gene_annotation` entries of `config/paths.yaml`;
results are written to `results/rnaseq/`. Run the scripts in order from the repository root.

```
Rscript analysis/11_neuron_rnaseq/01_deseq2.R
Rscript analysis/11_neuron_rnaseq/02_gsea.R
Rscript analysis/11_neuron_rnaseq/03_sensitivity_lowdepth.R
```
