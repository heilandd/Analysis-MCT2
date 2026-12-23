"""Compartment-specific host expression of the xenograft sections from the cell2location split.

The expected expression of script 04 is pooled into host compartments (neurons = excitatory
plus inhibitory, astrocytes, oligodendrocytes, OPCs, myeloid, vascular, lymphocytes) and
compared with the undeconvolved host counts ("all"). Spots are kept where the compartment
library reaches 300 counts; expression is log1p CP10k of that library and panel scores are the
mean over the genes present. Read-outs are the medians per distance bin, the resection versus
control contrast within 1,000 um of the mask (Cliff's delta and Mann-Whitney on spots, one
section per condition, descriptive) and the compartment share of the LDHA, SLC16A3 and SLC16A1
counts of that window.

Inputs:  results/mouse_model/c2l_expected_expression/<sample>/, distance_spots.csv,
         msigdb (h.all.2024.1.Hs.gmt)
Outputs: results/mouse_model/c2l_compartment_scores.csv, c2l_compartment_bins.csv,
         c2l_compartment_effects.csv, c2l_compartment_shares.csv, c2l_compartment_stats.md
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr

from common.gene_sets import PROGRAMMES, TRANSPORTERS
from common.stats import cliffs_delta

OUT = "mouse_model"

SAMPLES = {"Control": "Sample_A1_635", "Resection (5 d)": "Sample_B1_636"}
RESECTION = "Resection (5 d)"
HALLMARK_GMT = "h.all.2024.1.Hs.gmt"

COMPARTMENTS = {"neurons": ["Neurons_Exc", "Neurons_Inh"], "astrocytes": ["Astrocytes"],
                "oligodendrocytes": ["Oligodendrocytes"], "opcs": ["OPCs"],
                "myeloid": ["Myeloid"], "vascular": ["Vascular_associated"],
                "lymphocytes": ["Lymphocytes"]}
REPORTED_COMPARTMENTS = ["neurons", "astrocytes", "all", "myeloid", "vascular",
                         "oligodendrocytes", "opcs", "lymphocytes"]
SHARE_GENES = {"LDHA": "share_LDHA", "SLC16A3": "share_MCT4", "SLC16A1": "share_MCT1"}

MIN_LIBRARY = 300        # counts a compartment must carry in a spot
MIN_SPOTS = 20           # spots a group needs before a contrast is reported
NEAR_UM = 1000

LOCAL_PANELS = {
    "injury": ["ATF3", "JUN", "GAP43", "GAL", "NPY", "SOX11", "SPRR1A", "KLF6"],
    "lactate_metabolism": ["LDHA", "LDHB", "PDK1", "PDHA1", "PDHB", "MPC1", "MPC2", "PKM",
                           "ENO1", "ENO2", "GAPDH", "PGK1", "HK1", "HK2", "PFKFB3", "SLC2A1",
                           "SLC2A3"],
    "neurotrophic": ["NTRK2", "VGF", "NPTX2", "SCG2"],
    "reactive_astro": ["GFAP", "VIM", "SERPINA3", "CD44", "LCN2", "C3", "AQP4"],
    # lactate machinery, mouse symbols upper-cased (GPI1 and SERPINA3N are the mouse names)
    "glycolysis": ["HK1", "HK2", "GPI1", "PFKP", "PFKL", "PFKM", "ALDOA", "ALDOC", "TPI1",
                   "GAPDH", "PGK1", "PGAM1", "ENO1", "ENO2", "PKM"],
    "PFKFB3": ["PFKFB3"],
    "LDHA": ["LDHA"],
    "LDHB": ["LDHB"],
    "MCT4": ["SLC16A3"],
    "MCT1": ["SLC16A1"],
    "MCT2": ["SLC16A7"],
    "PDK1": ["PDK1"],
    "pyruvate_oxidation": ["PDHA1", "PDHB", "MPC1", "MPC2", "DLAT"],
    "glucose_uptake": ["SLC2A1", "SLC2A3"],
    "glycogen": ["GYS1", "PYGB", "AGL", "GBE1"],
    "reactive_astro_mouse": ["GFAP", "VIM", "SERPINA3N", "CD44", "LCN2"],
}
SINGLE_GENES = ["SLC16A7", "SLC16A1", "SLC16A3", "LDHA", "LDHB", "ATF3", "JUN", "GAP43",
                "SOX11", "FOS", "EGR1", "ARC", "NPAS4", "BDNF", "NTRK2", "VGF", "PDK1", "HK2",
                "SLC2A1", "GFAP"]


def read_gmt(path):
    """Gene sets of a GMT file as {set name: [gene symbols]}."""
    with open(path) as handle:
        return {line.split("\t")[0]: [g for g in line.rstrip("\n").split("\t")[2:] if g]
                for line in handle}


def pool_classes(folder, parts):
    """Sum the expected expression of the reference classes that form one compartment."""
    pooled = None
    for part in parts:
        matrix = sp.csr_matrix(sp.load_npz(folder / f"{part}.npz"))
        pooled = matrix if pooled is None else pooled + matrix
    return pooled


hallmark = read_gmt(data_path("msigdb", HALLMARK_GMT))
PANELS = {
    **LOCAL_PANELS,
    "activity": PROGRAMMES["activity"],
    "regeneration": PROGRAMMES["regeneration"],
    "lactate_transport": TRANSPORTERS,
    "oxphos_hallmark": hallmark["HALLMARK_OXIDATIVE_PHOSPHORYLATION"],
    "glycolysis_hallmark": hallmark["HALLMARK_GLYCOLYSIS"],
    "hypoxia_hallmark": hallmark["HALLMARK_HYPOXIA"],
}
PANEL_GENES = sorted({g for panel in PANELS.values() for g in panel} | set(SINGLE_GENES)
                     | set(SHARE_GENES))

spots = pd.read_csv(results_path(OUT, "distance_spots.csv", make=False))
spot_keys = ["condition", "barcode", "dist_um", "in_mask", "bin", "neuron_rich", "human_frac",
             "x", "y"]

frames = []
for condition, sample in SAMPLES.items():
    folder = results_path(OUT, "c2l_expected_expression", sample, make=False)
    barcodes = pd.read_csv(folder / "obs_names.csv", header=None)[0].values
    genes = pd.read_csv(folder / "var_names.csv", header=None)[0].values
    present = [g for g in PANEL_GENES if g in set(genes)]
    columns = [list(genes).index(g) for g in present]
    matrices = {name: pool_classes(folder, parts) for name, parts in COMPARTMENTS.items()}
    matrices["all"] = sp.csr_matrix(sp.load_npz(folder / "counts.npz"))
    for name, matrix in matrices.items():
        library = np.asarray(matrix.sum(1)).ravel()
        frame = pd.DataFrame(matrix[:, columns].toarray(), columns=present)
        frame.insert(0, "library", library)
        frame.insert(0, "compartment", name)
        frame.insert(0, "barcode", barcodes)
        frame.insert(0, "condition", condition)
        frames.append(frame)
    missing = [g for g in PANEL_GENES if g not in set(genes)]
    print(f"{condition}: {len(barcodes)} spots, {len(present)} panel genes in the model, "
          f"{len(missing)} missing", flush=True)

counts = pd.concat(frames, ignore_index=True)
counts = counts[counts.library >= MIN_LIBRARY].reset_index(drop=True)
gene_columns = [c for c in counts.columns
                if c not in ("condition", "barcode", "compartment", "library")]
expression = np.log1p(counts[gene_columns].div(counts.library, axis=0) * 1e4)

scores = counts[["condition", "barcode", "compartment", "library"]].copy()
for name, panel in PANELS.items():
    available = [g for g in panel if g in gene_columns]
    scores[name] = expression[available].mean(1) if available else np.nan
if {"LDHA", "LDHB"} <= set(gene_columns):
    scores["LDHA_minus_LDHB"] = expression["LDHA"] - expression["LDHB"]
for gene in SINGLE_GENES:
    if gene in gene_columns:
        scores[gene] = expression[gene]
scores = scores.merge(spots[spot_keys], on=["condition", "barcode"], how="left")
scores["near"] = ~scores.in_mask.fillna(False).astype(bool) & (scores.dist_um <= NEAR_UM)
scores.to_csv(results_path(OUT, "c2l_compartment_scores.csv"), index=False)

SCORE_COLUMNS = (list(PANELS) + [c for c in ["LDHA_minus_LDHB"] if c in scores.columns]
                 + [g for g in SINGLE_GENES if g in gene_columns])
binned = scores.dropna(subset=["bin"])
grouped = binned.groupby(["compartment", "condition", "bin"], observed=True)
bins = grouped[SCORE_COLUMNS].median().round(3)
bins["n"] = grouped.size()
bins.to_csv(results_path(OUT, "c2l_compartment_bins.csv"))

near = scores[scores.near]
effects = []
lines = [f"# Mouse model, compartment-specific host expression "
         f"({pd.Timestamp.today().date()})\n",
         f"Spots with a compartment library of at least {MIN_LIBRARY} counts, within "
         f"{NEAR_UM} um outside the cavity (resection) or tumour (control) mask. One section "
         f"per condition: Cliff's delta (+ = resection higher) and Mann-Whitney on spots are "
         f"descriptive.\n"]
for compartment in REPORTED_COMPARTMENTS:
    window = near[near.compartment == compartment]
    control = window[window.condition == "Control"]
    resection = window[window.condition == RESECTION]
    lines.append(f"\n## {compartment}: resection (n = {len(resection)}) vs control "
                 f"(n = {len(control)})\n")
    for column in SCORE_COLUMNS:
        a = control[column].dropna()
        b = resection[column].dropna()
        if len(a) < MIN_SPOTS or len(b) < MIN_SPOTS:
            continue
        delta = cliffs_delta(b, a)
        p = mannwhitneyu(b, a).pvalue
        rho = spearmanr(resection.dist_um, resection[column], nan_policy="omit").correlation
        effects.append(dict(score=column, compartment=compartment, n_control=len(a),
                            n_resection=len(b), median_control=a.median(),
                            median_resection=b.median(), delta=delta, p=p, rho_distance=rho))
        lines.append(f"- {column}: control {a.median():.3f}, resection {b.median():.3f}; "
                     f"delta = {delta:+.2f}, p = {p:.2g}; rho(distance, resection) = "
                     f"{rho:+.2f}")
pd.DataFrame(effects).to_csv(results_path(OUT, "c2l_compartment_effects.csv"),
                             index=False)

# compartment share of the lactate-machinery counts of the peri-cavity / peri-tumour window
share_rows = []
share_genes = {gene: label for gene, label in SHARE_GENES.items() if gene in gene_columns}
window_keys = scores.loc[scores.near, ["condition", "barcode", "compartment"]]
window_counts = counts.merge(window_keys, on=["condition", "barcode", "compartment"])
for condition in SAMPLES:
    section = window_counts[window_counts.condition == condition]
    section = section[section.compartment != "all"]
    totals = section.groupby("compartment")[list(share_genes)].sum()
    totals = totals / totals.sum(0)
    for compartment, row in totals.iterrows():
        share_rows.append(dict(condition=condition, compartment=compartment,
                               **{label: row[gene] for gene, label in share_genes.items()}))
shares = pd.DataFrame(share_rows)
shares.to_csv(results_path(OUT, "c2l_compartment_shares.csv"), index=False)
lines.append(f"\n## Compartment share of the LDHA / SLC16A3 / SLC16A1 counts within "
             f"{NEAR_UM} um (host reads only)\n")
lines.append(shares.pivot(index="compartment", columns="condition",
                          values=list(share_genes.values())).round(3).to_string())
lines.append("\n## Spots kept per compartment and condition\n")
lines.append(scores.groupby(["compartment", "condition"]).size().to_frame("n").to_string())

results_path(OUT, "c2l_compartment_stats.md").write_text("\n".join(lines))
print(f"{len(scores)} compartment-spot rows, {len(effects)} contrasts; wrote "
      f"c2l_compartment_scores.csv, c2l_compartment_bins.csv, c2l_compartment_effects.csv, "
      f"c2l_compartment_shares.csv and c2l_compartment_stats.md")
