"""Metabolic module fluxes under each in-tissue electrode against its network activity.

Inputs:  data_path("electrogenomics", "spots.csv") and ("electrodes.csv"); the per-spot
         scFEA fluxes from results/metabolic_flux/flux_slice_spots.csv (module 07); the
         electrode features from script 01.
Outputs: results_path("electrogenomics", ...) with flux_spots.csv, flux_electrodes.csv,
         flux_spearman_by_slice.csv and flux_mixed_models.csv.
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
MIN_SPOTS_FOR_RHO = 8           # electrodes needed for a per-slice correlation
MIN_SLICES = 3                  # slices needed for a mixed model
MIN_ELECTRODES = 30             # electrodes needed for a mixed model
CONDITIONS = ["nodrug", "8mMK", "5uMgabazine"]
MODULES = {"M_71": "glucose_uptake", "M_1": "glucose_to_g6p",
           "M_4": "glycolysis_to_pyruvate", "M_6": "pyruvate_to_lactate",
           "M_78": "lactate_export", "M_5": "pyruvate_oxidation"}
FLUXES = list(MODULES.values()) + ["oxidative_ratio"]
OUTCOMES = ["percentage_nonrandom_spikes", "degree_centrality", "firing_rate"]
EXTRA_OUTCOMES = ["degree"]
FEATURE_COLUMNS = ["sample", "drug", "electrode", "neuron_share", "malignant_share",
                   "SLC16A7", "LDHB", "connectivity"]


def load_spots():
    """Visium spots of every slice: coordinates in image units and the scale per slice."""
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


def load_fluxes():
    """Per-spot module fluxes from the metabolic-flux module, renamed to readable names."""
    table = pd.read_csv(results_path("metabolic_flux", "flux_slice_spots.csv", make=False))
    if "barcode" not in table.columns:
        # the flux module keys its spots as "<slice>|<barcode>" in the first column
        keys = table[table.columns[0]].astype(str).str.split("|", n=1, expand=True)
        table["sample"] = keys[0]
        table["barcode"] = keys[1]
    table = table[["sample", "barcode"] + list(MODULES)].rename(columns=MODULES)
    # share of pyruvate that is oxidised rather than reduced to lactate
    table["oxidative_ratio"] = table["pyruvate_oxidation"] / (
        table["pyruvate_oxidation"] + table["pyruvate_to_lactate"] + 1e-9)
    return table


def spot_table(spots, fluxes):
    """Spot coordinates joined with the module fluxes, dropping spots without a flux."""
    merged = spots.merge(fluxes, on=["sample", "barcode"], how="inner")
    return merged.dropna(subset=FLUXES)


def match_electrodes(spots, electrodes):
    """Mean module flux within 150 um of every in-tissue electrode."""
    rows = []
    for sample, slice_spots in spots.groupby("sample"):
        coordinates = slice_spots[["x", "y"]].to_numpy(float)
        tree = cKDTree(coordinates)
        radius = RADIUS_UM / float(slice_spots["um_per_unit"].iloc[0])
        values = slice_spots[FLUXES].reset_index(drop=True)
        for condition in CONDITIONS:
            selected = electrodes[(electrodes["sample"] == sample)
                                  & (electrodes["drug"] == condition)]
            if selected.empty:
                continue
            neighbours = tree.query_ball_point(selected[["x", "y"]].to_numpy(float), radius)
            for (_, electrode), matched in zip(selected.iterrows(), neighbours):
                if len(matched) == 0:
                    continue
                row = dict(sample=sample, tumour=bool(electrode["tumour"]), drug=condition,
                           electrode=electrode["electrode"], n_spots=len(matched),
                           **values.iloc[matched].mean().to_dict())
                for outcome in OUTCOMES + EXTRA_OUTCOMES:
                    row[outcome] = electrode[outcome] if outcome in electrode else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def per_slice_correlations(table):
    """Spearman correlation of every flux with every outcome, within slice and condition."""
    rows = []
    for (sample, condition), subset in table.groupby(["sample", "drug"]):
        for flux in FLUXES:
            for outcome in OUTCOMES:
                pair = subset[[flux, outcome]].dropna()
                if (len(pair) < MIN_SPOTS_FOR_RHO or pair[flux].std() == 0
                        or pair[outcome].std() == 0):
                    continue
                rho, lo, hi, p = spearman_ci(pair[flux], pair[outcome])
                rows.append(dict(sample=sample, tumour=bool(subset["tumour"].iloc[0]),
                                 drug=condition, feature=flux, outcome=outcome,
                                 n=len(pair), rho=rho, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows)


def mixed_models(table):
    """Pooled slope per flux, with a random intercept per slice, plus the adjusted slope."""
    rows = []
    for condition in CONDITIONS:
        for flux in FLUXES:
            for outcome in OUTCOMES:
                subset = table[table["drug"] == condition][
                    ["sample", flux, outcome, "neuron_share"]].dropna()
                subset = subset.reset_index(drop=True).copy()
                subset = subset[subset.groupby("sample")[flux].transform("std") > 0]
                if (subset["sample"].nunique() < MIN_SLICES
                        or len(subset) < MIN_ELECTRODES):
                    continue
                for column in [flux, outcome, "neuron_share"]:
                    subset["z_" + column] = subset.groupby("sample")[column].transform(
                        lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1))
                try:
                    model = smf.mixedlm(f"z_{outcome} ~ z_{flux}", subset,
                                        groups=subset["sample"]).fit(reml=False)
                    # the neuronal share is the main confounder of any flux-activity link
                    adjusted = smf.mixedlm(f"z_{outcome} ~ z_{flux} + z_neuron_share",
                                           subset, groups=subset["sample"]).fit(reml=False)
                    lo, hi = model.conf_int().loc[f"z_{flux}"]
                    lo_adj, hi_adj = adjusted.conf_int().loc[f"z_{flux}"]
                    rows.append(dict(drug=condition, feature=flux, outcome=outcome,
                                     n_electrodes=len(subset),
                                     n_slices=subset["sample"].nunique(),
                                     beta=model.params[f"z_{flux}"], lo=lo, hi=hi,
                                     p=model.pvalues[f"z_{flux}"],
                                     beta_adj=adjusted.params[f"z_{flux}"],
                                     lo_adj=lo_adj, hi_adj=hi_adj,
                                     p_adj=adjusted.pvalues[f"z_{flux}"]))
                except Exception as error:
                    print(f"mixed model failed: {condition} {flux} {outcome} ({error})")
    return pd.DataFrame(rows)


def main():
    spots = spot_table(load_spots(), load_fluxes())
    electrodes = load_electrodes()
    spots[["sample", "barcode", "x", "y"] + FLUXES].to_csv(
        results_path("electrogenomics", "flux_spots.csv"), index=False)
    features = pd.read_csv(results_path("electrogenomics", "electrode_features.csv",
                                        make=False))[FEATURE_COLUMNS]
    table = match_electrodes(spots, electrodes).merge(
        features, on=["sample", "drug", "electrode"], how="left")
    table.to_csv(results_path("electrogenomics", "flux_electrodes.csv"), index=False)
    correlations = per_slice_correlations(table)
    correlations.to_csv(results_path("electrogenomics", "flux_spearman_by_slice.csv"),
                        index=False)
    models = mixed_models(table)
    models.to_csv(results_path("electrogenomics", "flux_mixed_models.csv"), index=False)

    print(f"{len(spots)} spots with a flux, {len(table)} matched electrodes")
    print("\nmixed models at baseline")
    print(models[models.drug == "nodrug"].round(3).to_string(index=False))
    print("\nper-slice Spearman rho at baseline")
    print(correlations[correlations.drug == "nodrug"]
          .pivot_table(index=["feature", "outcome"], columns="sample", values="rho")
          .round(2).to_string())


if __name__ == "__main__":
    main()
