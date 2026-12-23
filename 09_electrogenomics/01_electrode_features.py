"""Transcriptional features under each in-tissue electrode against its network activity.

Inputs:  data_path("electrogenomics", "spots.csv"), ("electrodes.csv"), ("connections.csv").
Outputs: results_path("electrogenomics", ...) with electrode_features.csv,
         spearman_by_slice.csv and mixed_models.csv.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree

from common.stats import spearman_ci

warnings.filterwarnings("ignore")

RADIUS_UM = 150                 # an electrode is matched to the spots within this radius
MIN_LIBRARY = 500               # spots with fewer counts are dropped
MIN_SPOTS_FOR_RHO = 8           # electrodes needed for a per-slice correlation
MIN_SLICES = 3                  # slices needed for a mixed model
MIN_ELECTRODES = 30             # electrodes needed for a mixed model
CONDITIONS = ["nodrug", "8mMK", "5uMgabazine"]
GENES = ["SLC16A7", "SLC16A1", "SLC16A3", "LDHB", "LDHA", "MPC1", "PDK1", "HK2", "PKM",
         "ENO1", "GAPDH", "PGK1", "SLC2A1", "SLC2A3", "BSG", "RBFOX3", "SNAP25", "SYT1",
         "SLC17A7", "GAD1", "EGR1", "FOS", "ARC", "NPAS4"]
SCORES = {
    "lactate_metabolism": ["LDHA", "LDHB", "PDK1", "MPC1", "PKM", "ENO1", "GAPDH", "PGK1",
                           "HK2", "SLC2A1", "SLC2A3"],
    "glycolysis_export": ["HK2", "PKM", "ENO1", "GAPDH", "PGK1", "SLC2A1", "SLC16A3", "LDHA"],
    "neuron_marker": ["RBFOX3", "SNAP25", "SYT1", "SLC17A7", "GAD1"],
    "activity_ieg": ["EGR1", "FOS", "ARC", "NPAS4"],
}
NEURONAL = ["Neuron", "L2/3 IT", "L5 ET", "L5 IT", "L5/6 NP", "L6 CT", "L6 IT", "L6b",
            "Lamp5", "Pvalb", "Sncg", "Sst", "Vip"]
MALIGNANT = ["AC-like", "AC-like Prolif", "MES-like hypoxia independent",
             "MES-like hypoxia/MHC", "NPC-like OPC", "NPC-like Prolif", "NPC-like neural",
             "OPC-like", "OPC-like Prolif", "RG"]
FEATURES = ["SLC16A7", "SLC16A1", "SLC16A3", "LDHB", "lactate_metabolism",
            "glycolysis_export", "neuron_marker", "activity_ieg", "neuron_share",
            "malignant_share", "connectivity"]
OUTCOMES = ["percentage_nonrandom_spikes", "degree_centrality", "firing_rate"]
UNADJUSTED = ("neuron_share", "neuron_marker")   # already a neuronal measure


def load_spots():
    """Visium spots of every slice: coordinates, panel counts and cell2location columns."""
    return pd.read_csv(data_path("electrogenomics", "spots.csv"))


def load_electrodes(in_tissue=True):
    """MEA electrodes per slice and condition, averaged over the rows of one electrode."""
    table = pd.read_csv(data_path("electrogenomics", "electrodes.csv"))
    if in_tissue:
        table = table[table["in_tissue"].astype(bool)]
    tumour = table.drop_duplicates("sample").set_index("sample")["tumour"]
    keys = ["sample", "drug", "electrode"]
    numeric = [c for c in table.columns
               if c not in keys + ["in_tissue", "tumour"]
               and table[c].dtype.kind in "fiub"]
    electrodes = table.groupby(keys, as_index=False)[numeric].mean()
    electrodes["tumour"] = electrodes["sample"].map(tumour)
    return electrodes


def load_connections():
    """Functional connections between electrodes, per slice and condition."""
    return pd.read_csv(data_path("electrogenomics", "connections.csv"))


def spot_features(spots):
    """Normalised expression, programme scores, cell-type shares and connectivity per spot."""
    genes = [g for g in GENES if f"count_{g}" in spots.columns]
    library = spots["total_counts"].to_numpy(float)
    counts = spots[[f"count_{g}" for g in genes]].to_numpy(float)
    # counts per 10,000 then log1p, as for every expression score in this study
    frame = pd.DataFrame(np.log1p(counts / np.maximum(library[:, None], 1) * 1e4),
                         columns=genes, index=spots.index)
    for name, panel in SCORES.items():
        present = [g for g in panel if g in frame.columns]
        frame[name] = frame[present].mean(axis=1)
    share_columns = [c for c in spots.columns if c.startswith("c2l_")]
    shares = spots[share_columns]
    total = shares.sum(axis=1).replace(0, np.nan)
    for name, types in (("neuron_share", NEURONAL), ("malignant_share", MALIGNANT)):
        wanted = [f"c2l_{t}" for t in types if f"c2l_{t}" in share_columns]
        frame[name] = shares[wanted].sum(axis=1) / total
    frame["connectivity"] = spots["connectivity"].to_numpy()
    frame["library_size"] = library
    return frame


def match_electrodes(spots, electrodes):
    """Mean spot features within 150 um of every in-tissue electrode."""
    rows = []
    for sample, slice_spots in spots.groupby("sample"):
        keep = slice_spots["total_counts"].to_numpy(float) >= MIN_LIBRARY
        slice_spots = slice_spots[keep]
        features = spot_features(slice_spots)
        coordinates = slice_spots[["x", "y"]].to_numpy(float)
        tree = cKDTree(coordinates)
        radius = RADIUS_UM / float(slice_spots["um_per_unit"].iloc[0])
        for condition in CONDITIONS:
            selected = electrodes[(electrodes["sample"] == sample)
                                  & (electrodes["drug"] == condition)]
            if selected.empty:
                continue
            neighbours = tree.query_ball_point(selected[["x", "y"]].to_numpy(float), radius)
            for (_, electrode), matched in zip(selected.iterrows(), neighbours):
                if len(matched) == 0:
                    continue
                means = features.iloc[matched].mean(numeric_only=True)
                row = dict(sample=sample, tumour=bool(electrode["tumour"]), drug=condition,
                           electrode=electrode["electrode"], n_spots=len(matched),
                           **means.to_dict())
                for outcome in OUTCOMES:
                    row[outcome] = electrode[outcome] if outcome in electrode else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def per_slice_correlations(table):
    """Spearman correlation of every feature with every outcome, within slice and condition."""
    rows = []
    for (sample, condition), subset in table.groupby(["sample", "drug"]):
        for feature in FEATURES:
            for outcome in OUTCOMES:
                pair = subset[[feature, outcome]].dropna()
                if (len(pair) < MIN_SPOTS_FOR_RHO or pair[feature].std() == 0
                        or pair[outcome].std() == 0):
                    continue
                rho, lo, hi, p = spearman_ci(pair[feature], pair[outcome])
                rows.append(dict(sample=sample, tumour=bool(subset["tumour"].iloc[0]),
                                 drug=condition, feature=feature, outcome=outcome,
                                 n=len(pair), rho=rho, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows)


def mixed_models(table):
    """Pooled slope on within-slice z scores, with a random intercept per slice."""
    rows = []
    for condition in CONDITIONS:
        for feature in FEATURES:
            for outcome in OUTCOMES:
                columns = list(dict.fromkeys(["sample", feature, outcome, "neuron_share"]))
                subset = table[table["drug"] == condition][columns].dropna()
                subset = subset.reset_index(drop=True).copy()
                subset = subset[subset.groupby("sample")[feature].transform("std") > 0]
                if (subset["sample"].nunique() < MIN_SLICES
                        or len(subset) < MIN_ELECTRODES):
                    continue
                for column in dict.fromkeys([feature, outcome, "neuron_share"]):
                    subset["z_" + column] = subset.groupby("sample")[column].transform(
                        lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1))
                try:
                    model = smf.mixedlm(f"z_{outcome} ~ z_{feature}", subset,
                                        groups=subset["sample"]).fit(reml=False)
                    lo, hi = model.conf_int().loc[f"z_{feature}"]
                    adjusted = np.nan
                    if feature not in UNADJUSTED:
                        covariate = smf.mixedlm(f"z_{outcome} ~ z_{feature} + z_neuron_share",
                                                subset, groups=subset["sample"]
                                                ).fit(reml=False)
                        adjusted = covariate.params[f"z_{feature}"]
                    rows.append(dict(drug=condition, feature=feature, outcome=outcome,
                                     n_electrodes=len(subset),
                                     n_slices=subset["sample"].nunique(),
                                     beta=model.params[f"z_{feature}"], lo=lo, hi=hi,
                                     p=model.pvalues[f"z_{feature}"],
                                     beta_adj_neuron_share=adjusted))
                except Exception as error:
                    print(f"mixed model failed: {condition} {feature} {outcome} ({error})")
    return pd.DataFrame(rows)


def main():
    spots = load_spots()
    electrodes = load_electrodes()
    connections = load_connections()
    table = match_electrodes(spots, electrodes)
    table.to_csv(results_path("electrogenomics", "electrode_features.csv"), index=False)
    correlations = per_slice_correlations(table)
    correlations.to_csv(results_path("electrogenomics", "spearman_by_slice.csv"), index=False)
    models = mixed_models(table)
    models.to_csv(results_path("electrogenomics", "mixed_models.csv"), index=False)

    print(f"{len(table)} matched electrodes over {table['sample'].nunique()} slices")
    counts = table.groupby(["sample", "drug"]).size().rename("electrodes").to_frame()
    counts["connections"] = connections.groupby(["sample", "drug"]).size()
    print(counts.to_string())
    baseline = correlations[(correlations.drug == "nodrug")
                            & correlations.feature.isin(["SLC16A7", "SLC16A3", "LDHB",
                                                         "lactate_metabolism",
                                                         "glycolysis_export",
                                                         "neuron_share"])]
    print("\nper-slice Spearman rho at baseline")
    print(baseline.pivot_table(index=["feature", "outcome"], columns="sample",
                               values="rho").round(2).to_string())
    print("\nmixed models")
    print(models.sort_values(["drug", "outcome", "p"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
