"""Summarises the scFEA module fluxes used in the paper, per compartment and distance bin.

The M168 modules are renamed to the glycolytic steps reported in the manuscript and two
derived quantities are added: the lactate-to-oxidation ratio and the oxidative ratio
M_5 / (M_5 + M_6). Read-outs are the xenograft pseudobulks per compartment x distance bin,
the per-spot host and residual-tumour fluxes by distance band, the human Visium pseudobulks
per section x dominant compartment with the early (7-10 d) versus initial contrast, the
abundance-weighted share of the lactate flux of each compartment, and the per-spot fluxes of
the human cortical slices. Flux units are scFEA's relative module activities.

Inputs:  results/metabolic_flux/scfea/flux_*.csv,
         results/metabolic_flux/scfea_input/mouse_bins_meta.csv, visium_compartments_meta.csv,
         results/metabolic_flux/mouse_spot_lactate_genes.csv
Outputs: results/metabolic_flux/flux_mouse_bins.csv, flux_mouse_spots.csv,
         flux_human_compartments.csv, flux_human_effects.csv, flux_human_shares.csv,
         flux_slice_spots.csv, flux_summary.md
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common.stats import cliffs_delta

OUT = "metabolic_flux"

MODULES = {"M_71": "glucose_uptake", "M_1": "glucose_to_g6p", "M_2": "g6p_to_g3p",
           "M_3": "g3p_to_3pd", "M_4": "glycolysis_to_pyruvate", "M_6": "pyruvate_to_lactate",
           "M_78": "lactate_export", "M_5": "pyruvate_oxidation", "M_14": "pyruvate_to_oaa",
           "M_111": "g1p_to_glycogen"}
EPS = 1e-9

GROUPS = ["initial", "early (7-10 d)", "late (>100 d)"]
COMPARTMENTS = ["Neuron", "Astrocyte", "Oligodendrocyte", "Vascular", "Immune", "Tumour",
                "Mixed"]
MOUSE_FLUXES = ["pyruvate_to_lactate", "lactate_export", "pyruvate_oxidation",
                "lactate_over_oxidation", "oxidative_ratio", "glucose_uptake"]
SHARE_FLUXES = ["pyruvate_to_lactate", "lactate_export", "glucose_to_g6p"]
SPOT_BANDS = ["mask", "0-250", "250-1000"]
PATIENTS = ["686", "623"]


def raw_flux(run):
    """Flux table of one scFEA run, with the original module identifiers."""
    return pd.read_csv(results_path(OUT, "scfea", f"flux_{run}.csv", make=False),
                       index_col=0)


def flux_table(run):
    """Flux table of one scFEA run with the module names of the paper and the two ratios."""
    flux = raw_flux(run)
    frame = flux[[m for m in MODULES if m in flux.columns]].rename(columns=MODULES)
    frame["lactate_over_oxidation"] = frame.pyruvate_to_lactate / (frame.pyruvate_oxidation
                                                                  + EPS)
    frame["oxidative_ratio"] = frame.pyruvate_oxidation / (frame.pyruvate_oxidation
                                                           + frame.pyruvate_to_lactate + EPS)
    return frame


def input_meta(name, index_col=None):
    """Metadata table written next to the scFEA input matrices."""
    return pd.read_csv(results_path(OUT, "scfea_input", name, make=False),
                       index_col=index_col)


lines = [f"# scFEA module fluxes ({pd.Timestamp.today().date()})\n",
         "Relative module activities of scFEA (M168 human module set); the balance of each "
         "sample is enforced by the model. One xenograft section per condition, so the mouse "
         "comparisons are descriptive.\n"]

# ---- xenograft pseudobulks per compartment x distance bin -----------------------------------
mouse_meta = input_meta("mouse_bins_meta.csv").set_index("key")
mouse_flux = pd.concat([flux_table("mouse_bins"), flux_table("mouse_humanreads")])
mouse_bins = mouse_meta.join(mouse_flux, how="inner").reset_index()
mouse_bins.to_csv(results_path(OUT, "flux_mouse_bins.csv"), index=False)
lines.append("## Xenograft pseudobulks: compartment x condition x distance bin\n")
for column in MOUSE_FLUXES:
    table = mouse_bins.pivot_table(index="compartment", columns=["condition", "bin"],
                                   values=column)
    lines.append(f"\n### {column}\n" + table.round(4).to_string())

# ---- per-spot host and residual-tumour fluxes ------------------------------------------------
spot_genes = pd.read_csv(results_path(OUT, "mouse_spot_lactate_genes.csv",
                                      make=False))
spot_genes["key"] = spot_genes.condition + "|" + spot_genes.barcode
host_spots = flux_table("mouse_spots").add_prefix("host_")
tumour_spots = flux_table("human_spots").add_prefix("tumour_")
spot_flux = (spot_genes.set_index("key").join(host_spots).join(tumour_spots).reset_index())
spot_flux.to_csv(results_path(OUT, "flux_mouse_spots.csv"), index=False)
lines.append("\n\n## Per-spot fluxes by distance band (host reads >= 500 UMI, tumour reads "
             ">= 300 UMI)\n")
for column in ["host_LDHB", "host_pyruvate_to_lactate", "tumour_pyruvate_to_lactate",
               "host_lactate_export", "tumour_lactate_export"]:
    table = spot_flux.groupby(["condition", "band"])[column].agg(["median", "count"]).round(5)
    lines.append(f"\n### {column}\n" + table.to_string())
    for band in SPOT_BANDS:
        control = spot_flux[(spot_flux.condition == "Control")
                            & (spot_flux.band == band)][column].dropna()
        resection = spot_flux[(spot_flux.condition != "Control")
                              & (spot_flux.band == band)][column].dropna()
        if len(control) > 5 and len(resection) > 5:
            lines.append(f"- {band}: control {control.median():.4g} (n = {len(control)}), "
                         f"resection {resection.median():.4g} (n = {len(resection)}), "
                         f"MWU p = {mannwhitneyu(control, resection).pvalue:.2g}")

# ---- human Visium pseudobulks per section x dominant compartment -----------------------------
human_meta = input_meta("visium_compartments_meta.csv", index_col=0)
human_flux = flux_table("visium_polyA")
human = pd.concat([human_meta.loc[human_flux.index,
                                  ["Sample_ID", "compartment", "n_spots", "group", "patient",
                                   "days"]], human_flux], axis=1)
human.to_csv(results_path(OUT, "flux_human_compartments.csv"))
sections = human.drop_duplicates("Sample_ID").group.value_counts()
lines.append(f"\n\n## Human Visium: {len(human)} pseudobulks of "
             f"{human.Sample_ID.nunique()} poly-A sections ("
             + ", ".join(f"{group} {n}" for group, n in sections.items()) + ")\n")
lines.append("### Baseline (initial sections), median flux per compartment\n")
initial = human[human.group == "initial"]
for column in human_flux.columns:
    lines.append(f"- {column}: " + "; ".join(
        f"{c} {initial[initial.compartment == c][column].median():.3f}" for c in COMPARTMENTS))

lines.append("\n### Early (7-10 d) vs initial per compartment: Cliff's delta (+ = early "
             "higher), MWU p\n")
effects = []
for column in human_flux.columns:
    line = f"- {column}: "
    for compartment in COMPARTMENTS:
        frame = human[human.compartment == compartment]
        a = frame[frame.group == "initial"][column]
        b = frame[frame.group == "early (7-10 d)"][column]
        late = frame[frame.group == "late (>100 d)"][column]
        delta = cliffs_delta(b, a)
        p = mannwhitneyu(b, a).pvalue if len(b) > 1 else np.nan
        effects.append(dict(score=column, compartment=compartment, median_initial=a.median(),
                            median_early=b.median(), median_late=late.median(),
                            delta_early=delta, p_early=p, delta_late=cliffs_delta(late, a),
                            p_late=mannwhitneyu(late, a).pvalue if len(late) > 1 else np.nan))
        line += (f"{compartment} {a.median():.3f}->{b.median():.3f} "
                 f"(delta {delta:+.2f}, p {p:.2g}); ")
    lines.append(line)
pd.DataFrame(effects).to_csv(results_path(OUT, "flux_human_effects.csv"),
                             index=False)

# abundance-weighted share of the section's flux, weighting each pseudobulk by its spots
share_rows = []
for sample, frame in human.groupby("Sample_ID"):
    for column in SHARE_FLUXES:
        weighted = frame[column] * frame.n_spots
        total = weighted.sum()
        for key, row in frame.iterrows():
            share_rows.append(dict(Sample_ID=sample, group=row.group,
                                   compartment=row.compartment, flux=column,
                                   share=weighted[key] / total if total > 0 else np.nan))
shares = pd.DataFrame(share_rows)
shares.to_csv(results_path(OUT, "flux_human_shares.csv"), index=False)
lines.append("\n### Share of the section's flux (flux x spots) per compartment, median per "
             "group\n")
for column in ["pyruvate_to_lactate", "lactate_export"]:
    table = (shares[shares.flux == column]
             .pivot_table(index="compartment", columns="group", values="share",
                          aggfunc="median").reindex(COMPARTMENTS)[GROUPS])
    lines.append(f"- {column}:\n" + table.round(3).to_string())

lines.append("\n### Within-patient series (neuron, astrocyte and tumour compartments)\n")
for patient in PATIENTS:
    for compartment in ["Neuron", "Astrocyte", "Tumour"]:
        frame = human[(human.patient.astype(str) == patient)
                      & (human.compartment == compartment)]
        if len(frame):
            lines.append(f"- {patient} {compartment}: " + "; ".join(
                f"{row.Sample_ID} lactate {row.pyruvate_to_lactate:.3f}, export "
                f"{row.lactate_export:.3f}, HK {row.glucose_to_g6p:.3f}, oxidation "
                f"{row.pyruvate_oxidation:.3f}" for _, row in frame.iterrows()))

# ---- per-spot fluxes of the human cortical slices --------------------------------------------
slice_modules = raw_flux("eg_spots")
slice_modules = slice_modules[[m for m in MODULES if m in slice_modules.columns]].copy()
slice_modules.insert(0, "barcode", [i.split("|")[1] for i in slice_modules.index])
slice_modules.insert(0, "sample", [i.split("|")[0] for i in slice_modules.index])
# the electrogenomics module reads this table and renames the modules itself
slice_modules.reset_index(drop=True).to_csv(
    results_path(OUT, "flux_slice_spots.csv"), index=False)
slices = flux_table("eg_spots")
slices["sample"] = [i.split("|")[0] for i in slices.index]
lines.append("\n### Human cortical slices, median flux per slice\n")
lines.append(slices.groupby("sample")[MOUSE_FLUXES].median().round(4).to_string())

results_path(OUT, "flux_summary.md").write_text("\n".join(lines))
print(f"{len(mouse_bins)} xenograft pseudobulks, {len(spot_flux)} xenograft spots, "
      f"{len(human)} human pseudobulks, {len(slices)} slice spots summarised")
