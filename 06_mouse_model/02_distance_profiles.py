"""Host (mouse) gene programmes of the xenograft Visium sections against distance from the mask.

Distance is measured in the hires image space from the edge of the resection-cavity mask
(resection section) or of the tumour mask (control section) and converted to micrometres with
the Space Ranger scale factors. Programme scores are the mean log1p CP10k of the mouse reads
over the genes of a panel (mouse symbols upper-cased to match the human panels). Spots are
binned by distance; the neuron-rich subset keeps spots outside the mask whose neuron-content
score reaches the median of the control section. One section per condition, so the spot-level
tests are descriptive.

Inputs:  visium_mouse/<sample>/outs, mouse_masks/<mask>.npy, msigdb (h.all.2024.1.Hs.gmt)
Outputs: results/mouse_model/distance_spots.csv, distance_bins.csv, neuron_rich_bins.csv,
         distance_stats.md
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import json

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt
from scipy.stats import mannwhitneyu, spearmanr

from common.gene_sets import PROGRAMMES, TRANSPORTERS
from common.stats import cliffs_delta

OUT = "mouse_model"

SAMPLES = {"Control": ("Sample_A1_635", "Ctr_tumor_mask_hires.npy"),
           "Resection (5 d)": ("Sample_B1_636", "Res_cavity_mask_hires.npy")}
HALLMARK_GMT = "h.all.2024.1.Hs.gmt"

SPOT_DIAMETER_UM = 55.0          # Visium spot diameter, used to convert pixels to micrometres
MIN_MOUSE_UMI = 500              # host library size a spot must reach
NEAR_UM = 1000                   # peri-cavity / peri-tumour window of the group contrast
DIST_BINS = [-1, 0, 250, 500, 1000, 2000, 1e9]
BIN_LABELS = ["in mask", "0–250", "250–500", "500–1000", "1000–2000", "> 2000"]

# panels that differ from the shared programme definitions are given here, in human spelling
MOUSE_PANELS = {
    "Angiogenesis": ["PECAM1", "CLDN5", "ESM1", "ANGPT2", "APLN", "KDR", "FLT1", "PLVAP",
                     "CD34"],
    "ECM remodelling": ["COL1A1", "COL1A2", "COL3A1", "FN1", "SPARC", "TNC", "POSTN", "LOX",
                        "COL4A1"],
    "Hypoxia/glycolysis": ["HK2", "SLC2A1", "VEGFA", "NDRG1", "PGK1", "BNIP3", "LDHA",
                           "PFKFB3"],
    "Reactive astrocytes": ["GFAP", "VIM", "SERPINA3N", "CD44", "LCN2", "CXCL10"],
    "Microglia/macrophages": ["AIF1", "CD68", "PTPRC", "TYROBP", "C1QA", "CCL2"],
    "Neuron content": ["RBFOX3", "SNAP25", "SYT1", "SLC17A7", "GAD1", "CAMK2A"],
    "Injury": ["ATF3", "JUN", "SOX11", "GAP43", "GAL", "NPY", "SPRR1A"],
}
SINGLE_GENES = ["SLC16A7", "SLC16A1", "SLC16A3", "LDHA", "FOS", "FOSB", "EGR1", "ARC",
                "NPAS4", "BDNF", "ATF3", "JUN", "GAP43", "SOX11", "PECAM1", "ESM1", "GFAP"]
DETECTION_GENES = ["FOSB", "BDNF", "SLC16A7", "SLC16A1"]


def read_gmt(path):
    """Gene sets of a GMT file as {set name: [gene symbols]}."""
    with open(path) as handle:
        return {line.split("\t")[0]: [g for g in line.rstrip("\n").split("\t")[2:] if g]
                for line in handle}


hallmark = read_gmt(data_path("msigdb", HALLMARK_GMT))
PANELS = {
    **MOUSE_PANELS,
    "Neuronal activity": PROGRAMMES["activity"],
    "Stress/IEG": PROGRAMMES["stress_IEG"],
    "Regeneration": PROGRAMMES["regeneration"],
    "Lactate handling": PROGRAMMES["lactate_handling"],
    "Lactate transporters": TRANSPORTERS,
    "OXPHOS": hallmark["HALLMARK_OXIDATIVE_PHOSPHORYLATION"],
}
SCORE_COLUMNS = list(PANELS) + SINGLE_GENES + ["human_frac"]


def read_section(sample):
    """In-tissue spots of one Space Ranger run plus its spatial scale factors."""
    run = data_path("visium_mouse", sample, "outs")
    matrix = run / "raw_feature_bc_matrix"
    features = pd.read_csv(matrix / "features.tsv.gz", sep="\t", header=None)
    barcodes = pd.read_csv(matrix / "barcodes.tsv.gz", header=None)[0].values
    counts = sp.csr_matrix(scipy.io.mmread(matrix / "matrix.mtx.gz").T.tocsr())
    positions = pd.read_csv(run / "spatial" / "tissue_positions.csv").set_index("barcode")
    with open(run / "spatial" / "scalefactors_json.json") as handle:
        scale = json.load(handle)
    keep = np.isin(barcodes, positions.index[positions.in_tissue == 1])
    return counts[keep], barcodes[keep], features, positions.loc[barcodes[keep]], scale


def mask_distance(mask, positions, scale):
    """Micrometre distance of every spot from the mask edge, and whether it lies inside."""
    um_per_hires_px = (SPOT_DIAMETER_UM / scale["spot_diameter_fullres"]) \
        / scale["tissue_hires_scalef"]
    distance = distance_transform_edt(~mask) * um_per_hires_px
    row = np.clip((positions.pxl_row_in_fullres * scale["tissue_hires_scalef"])
                  .round().astype(int), 0, mask.shape[0] - 1)
    col = np.clip((positions.pxl_col_in_fullres * scale["tissue_hires_scalef"])
                  .round().astype(int), 0, mask.shape[1] - 1)
    inside = mask[row, col]
    return np.where(inside, 0, distance[row, col]), inside, um_per_hires_px


def symbol_index(symbols):
    """Column of each symbol, keeping the first occurrence of duplicated symbols."""
    index = {}
    for position, symbol in enumerate(symbols):
        index.setdefault(symbol, position)
    return index


def log_cp10k(counts, column, totals):
    """log1p counts per 10,000 host reads of one gene."""
    return np.log1p(counts[:, column].toarray().ravel() / np.maximum(totals, 1) * 1e4)


sections = []
for condition, (sample, mask_file) in SAMPLES.items():
    counts, barcodes, features, positions, scale = read_section(sample)
    human_genes = features[0].str.startswith("ENSG").values
    mouse_genes = features[0].str.startswith("ENSMUSG").values
    human_umis = np.asarray(counts[:, human_genes].sum(1)).ravel()
    mouse_umis = np.asarray(counts[:, mouse_genes].sum(1)).ravel()
    mask = np.load(data_path("mouse_masks", mask_file)) > 0
    distance_um, inside, um_per_hires_px = mask_distance(mask, positions, scale)

    host = counts[:, mouse_genes]
    index = symbol_index([s.upper() for s in features[1].values[mouse_genes]])
    frame = pd.DataFrame(dict(
        condition=condition, sample=sample, barcode=barcodes,
        x=positions.pxl_col_in_fullres.values, y=positions.pxl_row_in_fullres.values,
        dist_um=distance_um, in_mask=inside, mouse_umis=mouse_umis,
        human_frac=human_umis / np.maximum(mouse_umis + human_umis, 1)))
    for name, panel in PANELS.items():
        present = [index[g] for g in panel if g in index]
        frame[name] = np.mean([log_cp10k(host, c, mouse_umis) for c in present], axis=0)
    for gene in SINGLE_GENES:
        frame[gene] = log_cp10k(host, index[gene], mouse_umis) if gene in index else np.nan
    frame = frame[frame.mouse_umis >= MIN_MOUSE_UMI]
    sections.append(frame)
    print(f"{condition}: {len(frame)} spots with >= {MIN_MOUSE_UMI} host UMI; "
          f"{int(inside.sum())} spots in the mask; "
          f"{um_per_hires_px:.2f} um per hires pixel", flush=True)

spots = pd.concat(sections, ignore_index=True)
spots["bin"] = pd.cut(spots.dist_um, DIST_BINS, labels=BIN_LABELS)
spots.loc[spots.in_mask, "bin"] = "in mask"
neuron_threshold = spots[spots.condition == "Control"]["Neuron content"].median()
spots["neuron_rich"] = (spots["Neuron content"] >= neuron_threshold) & ~spots.in_mask
spots.to_csv(results_path(OUT, "distance_spots.csv"), index=False)

grouped = spots.groupby(["condition", "bin"], observed=True)
bins = grouped[SCORE_COLUMNS].median().round(3)
bins["n"] = grouped.size()
bins.to_csv(results_path(OUT, "distance_bins.csv"))

# neuron-rich spots: medians per bin plus detection rates of the sparse genes
rich = spots[spots.neuron_rich]
rich_grouped = rich.groupby(["condition", "bin"], observed=True)
rich_bins = rich_grouped[SCORE_COLUMNS].median().round(3)
for gene in DETECTION_GENES:
    rich_bins[f"detect_{gene}"] = rich_grouped[gene].apply(lambda v: (v > 0).mean()).round(3)
rich_bins["n"] = rich_grouped.size()
rich_bins.to_csv(results_path(OUT, "neuron_rich_bins.csv"))

lines = [f"# Mouse resection Visium, distance to the cavity / tumour "
         f"({pd.Timestamp.today().date()})\n",
         "One section per condition: spot-level statistics are descriptive. Scores are the "
         "mean log1p CP10k of the host (mouse) reads.\n",
         "## Medians per distance bin, all spots\n", bins.to_string(),
         "\n## Spearman with distance, spots outside the mask\n"]
for condition, frame in spots[~spots.in_mask].groupby("condition"):
    rho = "; ".join(f"{c} rho = {spearmanr(frame.dist_um, frame[c])[0]:+.2f}"
                    for c in SCORE_COLUMNS)
    lines.append(f"- {condition} (n = {len(frame)} spots): {rho}")

lines.append(f"\n## Resection vs control within {NEAR_UM} um of the mask, outside it\n")
near = spots[~spots.in_mask & (spots.dist_um <= NEAR_UM)]
for column in SCORE_COLUMNS:
    control = near[near.condition == "Control"][column].dropna()
    resection = near[near.condition != "Control"][column].dropna()
    lines.append(f"- {column}: control {control.median():.3f} (n = {len(control)}), "
                 f"resection {resection.median():.3f} (n = {len(resection)}), "
                 f"delta = {cliffs_delta(resection, control):+.2f}, "
                 f"MWU p = {mannwhitneyu(control, resection).pvalue:.2g}")

lines.append(f"\n## Neuron-rich spots (neuron content >= control median "
             f"{neuron_threshold:.2f}), within {NEAR_UM} um\n")
near_rich = rich[rich.dist_um <= NEAR_UM]
for column in SCORE_COLUMNS:
    control = near_rich[near_rich.condition == "Control"][column].dropna()
    resection = near_rich[near_rich.condition != "Control"][column].dropna()
    lines.append(f"- {column}: control {control.median():.3f} / detected "
                 f"{(control > 0).mean():.2f} (n = {len(control)}), resection "
                 f"{resection.median():.3f} / detected {(resection > 0).mean():.2f} "
                 f"(n = {len(resection)}), delta = {cliffs_delta(resection, control):+.2f}, "
                 f"MWU p = {mannwhitneyu(control, resection).pvalue:.2g}")

lines.append("\n## Spearman with distance, neuron-rich spots\n")
for condition, frame in rich.groupby("condition"):
    rho = "; ".join(f"{c} rho = {spearmanr(frame.dist_um, frame[c])[0]:+.2f}"
                    for c in list(PANELS) + ["FOS", "FOSB", "EGR1"])
    lines.append(f"- {condition} (n = {len(frame)}): {rho}")

report = "\n".join(lines)
results_path(OUT, "distance_stats.md").write_text(report)
print(f"{len(spots)} spots, {len(rich)} neuron-rich; neuron-content threshold "
      f"{neuron_threshold:.2f}; wrote distance_spots.csv, distance_bins.csv, "
      f"neuron_rich_bins.csv and distance_stats.md")
