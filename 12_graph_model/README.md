# Graph model of the spatial transcriptomic sections

A graph attention network on spatial subgraphs ("ecosystems") of the Visium cohort, evaluated
under patient-grouped cross-validation, and the gene modules of the same subgraphs.

| script | what it computes |
|---|---|
| `01_subgraph_construction.py` | Delaunay spot graph per section, pruned at 1.6 x the median nearest-neighbour distance, and the non-overlapping 3-hop subgraphs of at least 20 spots |
| `02_graph_attention_model.py` | the two-headed graph attention network (time regression, recurrence status) with an adversarial patient discriminator, five GroupKFold folds by patient, leave-one-patient-out for the early re-resections, and the sequencing-reference and latent-space baselines |
| `03_nmf_modules.py` | non-negative factorisation (k = 30) of the subgraph pseudobulk profiles, module-trait associations with permutation p values, and the pathway enrichment of the top genes per module |

The published cross-validation was run with `USE_DISCRIMINATOR = False`; the discriminator is part
of the architecture but has no held-out patient to align to when every fold holds out patients.
Inputs come from the `visium_cohort`, `visium_assay_strata`, `visium_subgraph_pseudobulk` and
`msigdb_hallmark_gmt` entries of `config/paths.yaml`; results are written to
`results/graph_model/`. Run the scripts in order from the repository root.

```
python analysis/12_graph_model/01_subgraph_construction.py
python analysis/12_graph_model/02_graph_attention_model.py
python analysis/12_graph_model/03_nmf_modules.py
```
