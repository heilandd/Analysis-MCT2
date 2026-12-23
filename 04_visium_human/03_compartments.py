"""Assign every Visium spot a dominant compartment and contrast programme scores per compartment.

Inputs:  visium_cohort (counts layer of the merged cohort h5ad),
         results/visium_human/spot_scores.parquet, spaceranger_ieg_counts.parquet,
         section_scores.csv
Outputs: results/visium_human/compartment_spots.parquet, compartment_sections.csv,
         compartment_effects.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy import stats

from common.gene_sets import COMPARTMENT_MARKERS, PROGRAMMES
from common.stats import cliffs_delta

OUT = "visium_human"
BLOCK = 8000  # spots read from the sparse counts layer at a time
Z_DOMINANT = 0.5  # z of the best marker score a spot needs for a compartment call
MIN_SPOTS = 20  # spots a section x compartment needs to enter the section table
INITIAL, EARLY, LATE = "initial", "early (7-10 d)", "late (>100 d)"

# ATF3, JUN, FOS and EGR1 are only available from the Space Ranger matrices (see 01)
IEG_SPACERANGER = ["ATF3", "JUN", "FOS", "EGR1", "BDNF"]
STRESS_COHORT = [g for g in PROGRAMMES["stress_IEG"] if g not in IEG_SPACERANGER]
STRESS_FULL = STRESS_COHORT + ["ATF3", "JUN", "FOS", "EGR1"]

SETS = {
    "stress_IEG": STRESS_COHORT,
    "regeneration": PROGRAMMES["regeneration"],
    "apoptosis": PROGRAMMES["apoptosis"],
    "metallothionein": PROGRAMMES["metallothionein"],
    "hypoxia_genes": PROGRAMMES["hypoxia_extended"],
}
SINGLE = ["SLC16A7", "SLC16A1", "SLC16A3", "LDHA", "NTRK2", "VGF", "GAP43", "SOX11"]
GENES = sorted(set(sum(COMPARTMENT_MARKERS.values(), []) + sum(SETS.values(), []) + SINGLE))

# scores summarised per section x compartment and contrasted against the initial resections
SCORES = ["stress_IEG_full", "stress_IEG", "injury", "regeneration", "apoptosis",
          "metallothionein", "hypoxia_glycolysis", "hypoxia_genes", "neuronal_activity8",
          "SLC16A7", "SLC16A1", "SLC16A3", "LDHA", "ATF3", "JUN", "GAP43", "BDNF"]


def cohort_cp10k(genes):
    """log1p CP10k of the requested genes, read from the cohort counts layer in row blocks."""
    with h5py.File(data_path("visium_cohort"), "r") as fh:
        obs = fh["obs"]["_index"][:].astype(str)
        var = fh["var"]["_index"][:].astype(str)
        index = {g: i for i, g in enumerate(var) if g in set(genes)}
        present = [g for g in genes if g in index]
        cols = np.array([index[g] for g in present])
        order = np.argsort(cols)
        layer = fh["layers"]["counts"]
        indptr = layer["indptr"][:]
        n_spots = len(obs)
        counts = np.zeros((n_spots, cols.size), dtype=np.float32)
        total = np.zeros(n_spots, dtype=np.float32)
        for start in range(0, n_spots, BLOCK):
            stop = min(n_spots, start + BLOCK)
            lo, hi = indptr[start], indptr[stop]
            block = sparse.csr_matrix(
                (layer["data"][lo:hi], layer["indices"][lo:hi], indptr[start:stop + 1] - lo),
                shape=(stop - start, var.size))
            total[start:stop] = np.asarray(block.sum(1)).ravel()
            counts[start:stop] = block[:, cols[order]].toarray()
        counts = counts[:, np.argsort(order)]
    return pd.DataFrame(np.log1p(counts / np.maximum(total, 1)[:, None] * 1e4),
                        columns=present, index=obs)


def mean_of_present(frame, genes):
    """Mean over the genes of a panel that are present as columns."""
    return frame[[g for g in genes if g in frame.columns]].mean(1)


# --- spot table ------------------------------------------------------------------
spots = pd.read_parquet(results_path(OUT, "spot_scores.parquet"),
                        columns=["obs_name", "Sample_ID", "barcode", "timepoint",
                                 "hypoxia_glycolysis", "neuronal_activity8", "neuron_rich"])
expression = cohort_cp10k(GENES)
data = spots.merge(expression, left_on="obs_name", right_index=True, how="inner")

ieg = pd.read_parquet(results_path(OUT, "spaceranger_ieg_counts.parquet"))
ieg_cp10k = np.log1p(ieg.reindex(columns=IEG_SPACERANGER)
                     .div(np.maximum(ieg.total_counts, 1), axis=0) * 1e4)
ieg_cp10k[["Sample_ID", "barcode"]] = ieg[["Sample_ID", "barcode"]]
data = data.merge(ieg_cp10k, on=["Sample_ID", "barcode"], how="left")

# --- dominant compartment ----------------------------------------------------------
for name, markers in COMPARTMENT_MARKERS.items():
    data[f"m_{name}"] = mean_of_present(data, markers)
marker_z = data[[f"m_{k}" for k in COMPARTMENT_MARKERS]].apply(
    lambda v: (v - v.mean()) / v.std())
best = marker_z.idxmax(1).str.replace("m_", "")
data["compartment"] = np.where(marker_z.max(1) >= Z_DOMINANT, best, "Mixed")

# --- programme scores --------------------------------------------------------------
for name, genes in SETS.items():
    data[name] = mean_of_present(data, genes)
data["stress_IEG_full"] = mean_of_present(data, STRESS_FULL)
data["injury"] = mean_of_present(data, PROGRAMMES["injury"])

sec = pd.read_csv(results_path(OUT, "section_scores.csv"), dtype={"patient": str})
data = data.merge(sec[["Sample_ID", "patient", "group"]], on="Sample_ID", how="left")
data.to_parquet(results_path(OUT, "compartment_spots.parquet"), index=False)
print("spots per compartment:",
      ", ".join(f"{k} {v}" for k, v in data.compartment.value_counts().items()))

# --- section x compartment means -----------------------------------------------------
sections = data.groupby(["Sample_ID", "compartment"]).agg(
    n=("obs_name", "size"), group=("group", "first"), patient=("patient", "first"),
    days=("timepoint", "first"), **{c: (c, "mean") for c in SCORES}).reset_index()
sections = sections[sections.n >= MIN_SPOTS]
sections.to_csv(results_path(OUT, "compartment_sections.csv"), index=False)

# --- early and late against initial, per compartment -----------------------------------
rows = []
for compartment in list(COMPARTMENT_MARKERS) + ["Mixed"]:
    frame = sections[sections.compartment == compartment]
    initial = frame[frame.group == INITIAL]
    early = frame[frame.group == EARLY]
    late = frame[frame.group == LATE]
    for score in SCORES:
        i, e, l = initial[score], early[score], late[score]
        testable_early = len(e) >= 2 and len(i) >= 2
        testable_late = len(l) >= 2 and len(i) >= 2
        rows.append(dict(
            compartment=compartment, score=score, n_initial=len(i), n_early=len(e), n_late=len(l),
            median_initial=i.median(), median_early=e.median(), median_late=l.median(),
            delta_early=cliffs_delta(e.values, i.values) if testable_early else np.nan,
            p_early=stats.mannwhitneyu(e, i).pvalue if testable_early else np.nan,
            delta_late=cliffs_delta(l.values, i.values) if testable_late else np.nan,
            p_late=stats.mannwhitneyu(l, i).pvalue if testable_late else np.nan))
effects = pd.DataFrame(rows)
effects.to_csv(results_path(OUT, "compartment_effects.csv"), index=False)

print(f"\n{EARLY} vs {INITIAL}, Cliff's delta on section means:")
for score in SCORES:
    frame = effects[effects.score == score]
    print(f"- {score}: " + "; ".join(
        f"{r.compartment} d={r.delta_early:+.2f} (p={r.p_early:.2g}, n={r.n_early}/{r.n_initial})"
        for r in frame.itertuples()))
print(f"\nlactate transporters by compartment ({INITIAL} sections, median of section means):")
for gene in ["SLC16A7", "SLC16A1", "SLC16A3", "LDHA"]:
    medians = (sections[sections.group == INITIAL].groupby("compartment")[gene].median()
               .sort_values(ascending=False))
    print(f"- {gene}: " + "; ".join(f"{c} {v:.3f}" for c, v in medians.items()))
