"""GSEA of the neuron-rich peri-cavity host transcriptome against the peri-tumour control.

Genes are ranked by the Welch t statistic between neuron-rich spots within 1,000 um of the
resection cavity and neuron-rich spots within 1,000 um of the control tumour (host reads,
log1p CP10k, mouse symbols upper-cased so that the human gene-set collection applies).
Pre-ranked GSEA runs on the hallmark collection, a curated set of GO biological processes and
Reactome pathways, and the stroke / ischaemia disease sets of the human analysis; the
normalised enrichment scores are then compared with the human Visium neuron compartment
(early 7-10 d versus initial).

Inputs:  results/mouse_model/distance_spots.csv, visium_mouse/<sample>/outs,
         msigdb (h.all / c5.go.bp / c2.cp.reactome GMT files),
         enrichr_sets (enrichr_<library>_stroke_sets.json),
         results/visium_human/gsea_compartments.csv
Outputs: results/mouse_model/gsea_ranking_neuron_rich.csv, gsea_neuron_rich.csv,
         gsea_mouse_vs_human_nes.csv, gsea_stats.md
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import json

import gseapy as gp
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

OUT = "mouse_model"

SAMPLES = {"Control": "Sample_A1_635", "Resection (5 d)": "Sample_B1_636"}
RESECTION = "Resection (5 d)"
HUMAN_CONTRAST = "Neuron: early (7-10 d) vs initial"

MIN_MOUSE_UMI = 500       # host library size a spot must reach
NEAR_UM = 1000            # peri-cavity / peri-tumour window
MIN_DETECTION = 0.05      # a gene must be detected in 5% of one of the two groups
MIN_OVERLAP = 10          # genes a set must share with the ranking
PERMUTATIONS = 1000
MIN_SET, MAX_SET = 10, 600
SEED, THREADS = 0, 8

GMT_FILES = {"hallmark": "h.all.2024.1.Hs.gmt", "go_bp": "c5.go.bp.2024.1.Hs.gmt",
             "reactome": "c2.cp.reactome.2024.1.Hs.gmt"}
STROKE_LIBRARIES = ["DisGeNET", "Jensen_DISEASES"]
STROKE_SETS = ["Hypoxia-Ischemia, Brain", "Anoxia-Ischemia, Brain",
               "Infarction, Middle Cerebral Artery", "Brain ischemia", "Brain infarction",
               "Transient cerebral ischemia"]
MIN_STROKE_SET = 15

CURATED_SETS = [
    "GOBP_CELLULAR_RESPONSE_TO_HYPOXIA", "GOBP_RESPONSE_TO_HYPOXIA",
    "GOBP_CELLULAR_RESPONSE_TO_OXIDATIVE_STRESS", "GOBP_RESPONSE_TO_OXIDATIVE_STRESS",
    "GOBP_OXIDATIVE_PHOSPHORYLATION", "GOBP_AEROBIC_RESPIRATION",
    "GOBP_MITOCHONDRIAL_ELECTRON_TRANSPORT_NADH_TO_UBIQUINONE", "GOBP_GLYCOLYTIC_PROCESS",
    "GOBP_LACTATE_METABOLIC_PROCESS", "GOBP_LACTATE_TRANSMEMBRANE_TRANSPORT",
    "GOBP_MONOCARBOXYLIC_ACID_TRANSPORT",
    "GOBP_ENDOPLASMIC_RETICULUM_UNFOLDED_PROTEIN_RESPONSE", "GOBP_RESPONSE_TO_UNFOLDED_PROTEIN",
    "GOBP_AXONOGENESIS", "GOBP_AXON_REGENERATION", "GOBP_REGULATION_OF_NEURON_DEATH",
    "GOBP_NEURON_DEATH", "GOBP_CHEMICAL_SYNAPTIC_TRANSMISSION",
    "GOBP_REGULATION_OF_SYNAPTIC_PLASTICITY", "GOBP_RESPONSE_TO_WOUNDING",
    "GOBP_RESPONSE_TO_ISCHEMIA",
    "GOBP_INTRINSIC_APOPTOTIC_SIGNALING_PATHWAY_IN_RESPONSE_TO_HYPOXIA", "GOBP_GLIOGENESIS",
    "GOBP_NEURON_PROJECTION_REGENERATION", "REACTOME_CELLULAR_RESPONSE_TO_HYPOXIA",
    "REACTOME_RESPIRATORY_ELECTRON_TRANSPORT",
    "REACTOME_AEROBIC_RESPIRATION_AND_RESPIRATORY_ELECTRON_TRANSPORT", "REACTOME_GLYCOLYSIS",
    "REACTOME_UNFOLDED_PROTEIN_RESPONSE_UPR", "REACTOME_CELLULAR_RESPONSES_TO_STRESS",
    "REACTOME_NEURONAL_SYSTEM", "REACTOME_AXON_GUIDANCE",
]
REPORTED_SETS = [
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION", "REACTOME_RESPIRATORY_ELECTRON_TRANSPORT",
    "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY", "HALLMARK_HYPOXIA", "HALLMARK_GLYCOLYSIS",
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE",
    "HALLMARK_INTERFERON_GAMMA_RESPONSE", "Jensen_DISEASES: Brain ischemia",
    "GOBP_RESPONSE_TO_ISCHEMIA", "REACTOME_NEURONAL_SYSTEM",
    "GOBP_REGULATION_OF_SYNAPTIC_PLASTICITY", "GOBP_AXONOGENESIS", "HALLMARK_E2F_TARGETS",
    "HALLMARK_ANGIOGENESIS", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE",
]


def read_gmt(path):
    """Gene sets of a GMT file as {set name: [gene symbols]}."""
    with open(path) as handle:
        return {line.split("\t")[0]: [g for g in line.rstrip("\n").split("\t")[2:] if g]
                for line in handle}


def host_expression(sample, barcodes):
    """log1p CP10k of the host reads of the given spots, columns are upper-cased symbols."""
    run = data_path("visium_mouse", sample, "outs")
    matrix = run / "raw_feature_bc_matrix"
    features = pd.read_csv(matrix / "features.tsv.gz", sep="\t", header=None)
    all_barcodes = pd.read_csv(matrix / "barcodes.tsv.gz", header=None)[0].values
    counts = sp.csr_matrix(scipy.io.mmread(matrix / "matrix.mtx.gz").T.tocsr())
    mouse_genes = features[0].str.startswith("ENSMUSG").values
    host = counts[:, mouse_genes]
    totals = np.asarray(host.sum(1)).ravel()
    position = {barcode: i for i, barcode in enumerate(all_barcodes)}
    rows = np.array([position[b] for b in barcodes])
    symbols = pd.Index([s.upper() for s in features[1].values[mouse_genes]])
    unique = ~symbols.duplicated()
    dense = host[rows][:, unique].toarray() / np.maximum(totals[rows], 1)[:, None] * 1e4
    return pd.DataFrame(np.log1p(dense), index=barcodes, columns=symbols[unique])


spots = pd.read_csv(results_path(OUT, "distance_spots.csv", make=False))
spots = spots[spots.mouse_umis >= MIN_MOUSE_UMI]
near = spots[spots.neuron_rich & (spots.dist_um <= NEAR_UM)]
expression = {condition: host_expression(sample, near[near.condition == condition].barcode.values)
              for condition, sample in SAMPLES.items()}

resection = expression[RESECTION]
control = expression["Control"]
shared = [g for g in resection.columns if g in control.columns]
resection, control = resection[shared], control[shared]
detected = ((resection > 0).mean(0) >= MIN_DETECTION) | ((control > 0).mean(0) >= MIN_DETECTION)
resection, control = resection.loc[:, detected], control.loc[:, detected]
print(f"{len(resection)} peri-cavity and {len(control)} peri-tumour neuron-rich spots; "
      f"{int(detected.sum())} genes tested", flush=True)

t_statistic, _ = stats.ttest_ind(resection, control, axis=0, equal_var=False)
ranking = (pd.DataFrame({"gene": resection.columns, "score": t_statistic})
           .dropna().drop_duplicates("gene").sort_values("score", ascending=False))
ranking.to_csv(results_path(OUT, "gsea_ranking_neuron_rich.csv"), index=False)

collections = {name: read_gmt(data_path("msigdb", gmt)) for name, gmt in GMT_FILES.items()}
gene_sets = dict(collections["hallmark"])
for name in ("go_bp", "reactome"):
    gene_sets.update({k: collections[name][k] for k in CURATED_SETS if k in collections[name]})
for library in STROKE_LIBRARIES:
    # brain-ischaemia sets exported from Enrichr, as in the human analysis
    stroke_file = data_path("enrichr_sets", f"enrichr_{library}_stroke_sets.json")
    if not stroke_file.exists():
        print(f"stroke sets of {library} not found, skipped", flush=True)
        continue
    with open(stroke_file) as handle:
        exported = json.load(handle)
    for name in STROKE_SETS:
        if name in exported and len(exported[name]) >= MIN_STROKE_SET:
            gene_sets[f"{library}: {name}"] = exported[name]

ranked_genes = set(ranking.gene)
tested_sets = {k: v for k, v in gene_sets.items() if len(set(v) & ranked_genes) >= MIN_OVERLAP}
enrichment = gp.prerank(rnk=ranking, gene_sets=tested_sets, permutation_num=PERMUTATIONS,
                        min_size=MIN_SET, max_size=MAX_SET, seed=SEED, threads=THREADS,
                        outdir=None, verbose=False).res2d
enrichment = (enrichment[["Term", "NES", "FDR q-val", "Lead_genes"]]
              .rename(columns={"FDR q-val": "FDR"}))
enrichment.to_csv(results_path(OUT, "gsea_neuron_rich.csv"), index=False)

human = pd.read_csv(results_path("visium_human", "gsea_compartments.csv", make=False))
human = (human[human.contrast == HUMAN_CONTRAST][["Term", "NES", "FDR"]]
         .rename(columns={"NES": "NES_human", "FDR": "FDR_human"}))
comparison = (enrichment.rename(columns={"NES": "NES_mouse", "FDR": "FDR_mouse"})
              .merge(human, on="Term", how="inner"))
comparison.to_csv(results_path(OUT, "gsea_mouse_vs_human_nes.csv"), index=False)
rho, p_rho = stats.spearmanr(comparison.NES_mouse, comparison.NES_human)
same_sign = int((np.sign(comparison.NES_mouse) == np.sign(comparison.NES_human)).sum())

lines = [f"# Mouse resection Visium, GSEA of the neuron-rich host transcriptome "
         f"({pd.Timestamp.today().date()})\n",
         f"Neuron-rich spots within {NEAR_UM} um: {len(resection)} peri-cavity vs "
         f"{len(control)} peri-tumour control spots; genes ranked by the Welch t statistic; "
         f"{len(enrichment)} gene sets tested. One section per condition: descriptive.\n",
         "## Sets with FDR < 0.1\n"]
significant = enrichment[enrichment.FDR.astype(float) < 0.1].sort_values("NES")
lines += [f"- {row.Term}: NES {row.NES:+.2f}, FDR {float(row.FDR):.3g}"
          for _, row in significant.iterrows()]
lines.append(f"\n## NES against the human neuron compartment ({HUMAN_CONTRAST})\n")
lines.append(f"{len(comparison)} shared sets: Spearman rho = {rho:.2f} (p = {p_rho:.2g}); "
             f"same sign in {same_sign}/{len(comparison)}")
for term in REPORTED_SETS:
    row = comparison[comparison.Term == term]
    if len(row):
        lines.append(f"- {term}: mouse {row.NES_mouse.iloc[0]:+.2f} "
                     f"(q = {float(row.FDR_mouse.iloc[0]):.2g}); human "
                     f"{row.NES_human.iloc[0]:+.2f} (q = {float(row.FDR_human.iloc[0]):.2g})")

results_path(OUT, "gsea_stats.md").write_text("\n".join(lines))
print(f"{len(tested_sets)} gene sets tested, {len(significant)} with FDR < 0.1; "
      f"NES correlation with the human neuron compartment rho = {rho:.2f} "
      f"over {len(comparison)} shared sets")
