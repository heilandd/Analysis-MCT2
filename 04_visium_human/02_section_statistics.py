"""Section-level summaries and group contrasts of the human Visium cohort.

Inputs:  clinical (section annotation with Pathology, PFS, patient, pred_time_median),
         results/visium_human/spot_scores.parquet, assay_strata.csv
Outputs: results/visium_human/section_scores.csv, patient_scores.csv, group_tests.csv,
         group_tests_patient_level.csv, group_tests_by_assay_stratum.csv,
         spearman_predicted_time.csv, within_section_cooccurrence.csv,
         within_section_cooccurrence_summary.csv, matched_pairs.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy import stats

from common.gene_sets import LDH, TRANSPORTERS
from common.stats import cliffs_delta, group_test, spearman_ci

OUT = "visium_human"
MIN_NEURON_SPOTS = 20  # neuron-rich spots a section needs for a neuron-rich read-out
EARLY_CUTOFF = 100  # days between resection and re-resection separating early from late
INITIAL, EARLY, LATE = "initial", "early (7-10 d)", "late (>100 d)"

# per-spot scores that are collapsed to a section median
SCORES = ([f"{g}_lognorm" for g in TRANSPORTERS + LDH]
          + ["lactate_handling", "hypoxia_glycolysis", "hallmark_hypoxia",
             "neuronal_activity8", "neuronal_activity", "neuron_markers"])

# section-level variables that enter the group contrasts, over all and over neuron-rich spots
TEST_VARS = [f"{s}_{suffix}" for suffix in ("all", "nr") for s in
             ["SLC16A7_cpm", "SLC16A7_detect", "SLC16A7_meanlog", "SLC16A1_cpm", "SLC16A3_cpm",
              "lactate_handling", "hypoxia_glycolysis", "hallmark_hypoxia",
              "neuronal_activity8", "neuronal_activity"]]

# pairs of spot-level read-outs whose co-variation is tested inside every section
COOCCURRENCE_PAIRS = [("SLC16A7_lognorm", "hypoxia_glycolysis"),
                      ("SLC16A7_lognorm", "hallmark_hypoxia"),
                      ("neuronal_activity8", "hypoxia_glycolysis"),
                      ("neuronal_activity8", "SLC16A7_lognorm"),
                      ("lactate_handling", "hypoxia_glycolysis")]

# the assay generation is a known confounder of SLC16A7 detection, so the early contrast is
# repeated inside the strata that contain the early sections
STRATUM_VARS = ["SLC16A7_cpm_all", "SLC16A7_detect_nr", "SLC16A7_meanlog_nr", "SLC16A1_cpm_nr",
                "lactate_handling_nr", "neuronal_activity8_nr", "neuronal_activity_nr",
                "hypoxia_glycolysis_nr", "hallmark_hypoxia_nr", "frac_neuron_rich"]


def summarise(spots, suffix):
    """Median scores, transporter pseudobulk CPM and detection rate of one group of spots."""
    out = {f"{s}_{suffix}": spots[s].median() for s in SCORES}
    out[f"SLC16A7_detect_{suffix}"] = (spots["SLC16A7_counts"] > 0).mean()
    for gene in TRANSPORTERS:
        out[f"{gene}_cpm_{suffix}"] = (spots[f"{gene}_counts"].sum()
                                       / spots["n_counts"].sum() * 1e6)
    out[f"SLC16A7_meanlog_{suffix}"] = spots["SLC16A7_lognorm"].mean()
    out[f"n_spots_{suffix}"] = len(spots)
    return pd.Series(out)


def contrast(frame, var, label):
    """Mann-Whitney and Cliff's delta of one group against the initial resections."""
    reference = frame.loc[frame.group == INITIAL, var].dropna()
    group = frame.loc[frame.group == label, var].dropna()
    if len(group) < 2 or len(reference) < 2:
        return None
    test = group_test(group.values, reference.values)
    return dict(variable=var, comparison=f"{label} vs {INITIAL}", n_group=test["n_a"],
                n_initial=test["n_b"], median_group=test["median_a"],
                median_initial=test["median_b"], p_mannwhitney=test["p"],
                cliffs_delta=test["delta"], delta_ci_low=test["lo"], delta_ci_high=test["hi"])


# --- sections ---------------------------------------------------------------------
spots = pd.read_parquet(results_path(OUT, "spot_scores.parquet"))
strata = pd.read_csv(results_path(OUT, "assay_strata.csv"))
meta = pd.read_csv(data_path("clinical"), dtype={"patient": str})
meta["group"] = np.where(meta.Pathology == "Tumor", INITIAL,
                         np.where(meta.PFS < EARLY_CUTOFF, EARLY, LATE))

all_spots = spots.groupby("Sample_ID").apply(summarise, "all", include_groups=False)
neuron_rich = spots[spots.neuron_rich].groupby("Sample_ID").apply(summarise, "nr",
                                                                 include_groups=False)
sec = meta.merge(all_spots, left_on="Sample_ID", right_index=True, how="left")
sec = sec.merge(neuron_rich, left_on="Sample_ID", right_index=True, how="left")
sec = sec.merge(strata[["Sample_ID", "assay", "reference"]], on="Sample_ID", how="left")
sec["n_spots_nr"] = sec["n_spots_nr"].fillna(0).astype(int)
sec["frac_neuron_rich"] = sec["n_spots_nr"] / sec["n_spots_all"]
sec["nr_eligible"] = sec["n_spots_nr"] >= MIN_NEURON_SPOTS
# sections below the neuron-rich spot minimum carry no neuron-rich read-out
for column in [c for c in sec.columns if c.endswith("_nr") and c != "n_spots_nr"]:
    sec.loc[~sec.nr_eligible, column] = np.nan
sec.to_csv(results_path(OUT, "section_scores.csv"), index=False)
print(sec.groupby("group").agg(n_sections=("Sample_ID", "size"),
                               n_patients=("patient", "nunique"),
                               nr_eligible=("nr_eligible", "sum")))

# --- group contrasts on sections ----------------------------------------------------
rows = []
for var in TEST_VARS:
    for label in (EARLY, LATE):
        row = contrast(sec, var, label)
        if row is None:
            continue
        row["n_patients_group"] = sec[sec.group == label].dropna(subset=[var]).patient.nunique()
        rows.append(row)
tests = pd.DataFrame(rows)
tests.to_csv(results_path(OUT, "group_tests.csv"), index=False)
print(tests[["variable", "comparison", "n_group", "n_initial", "median_group", "median_initial",
             "p_mannwhitney", "cliffs_delta"]].round(3).to_string())

# --- Spearman against the predicted time since surgery --------------------------------
rows = []
for var in TEST_VARS:
    frame = sec.dropna(subset=[var, "pred_time_median"])
    rho, lo, hi, p = spearman_ci(frame[var].values, frame.pred_time_median.values)
    rows.append(dict(variable=var, n_sections=len(frame), rho=rho, ci_low=lo, ci_high=hi, p=p))
    # within initial and within recurrent sections, to separate the group effect from the
    # continuous association with time
    for labels, tag in [([INITIAL], "initial_only"), ([EARLY, LATE], "recurrent_only")]:
        subset = frame[frame.group.isin(labels)]
        if len(subset) >= 5:
            rho, lo, hi, p = spearman_ci(subset[var].values, subset.pred_time_median.values)
            rows.append(dict(variable=f"{var}__{tag}", n_sections=len(subset), rho=rho,
                             ci_low=lo, ci_high=hi, p=p))
spearman = pd.DataFrame(rows)
spearman.to_csv(results_path(OUT, "spearman_predicted_time.csv"), index=False)
print(spearman[~spearman.variable.str.contains("__")].round(3).to_string())

# --- co-variation inside neuron-rich spots of a section ---------------------------------
rows = []
for sid, frame in spots[spots.neuron_rich].groupby("Sample_ID"):
    if len(frame) < MIN_NEURON_SPOTS:
        continue
    for a, b in COOCCURRENCE_PAIRS:
        rho, p = stats.spearmanr(frame[a], frame[b])
        rows.append(dict(Sample_ID=sid, pair=f"{a}~{b}", n_spots=len(frame), rho=rho, p=p))
cooc = pd.DataFrame(rows).merge(sec[["Sample_ID", "group", "patient"]], on="Sample_ID")
cooc.to_csv(results_path(OUT, "within_section_cooccurrence.csv"), index=False)

rows = []
for pair, frame in cooc.groupby("pair"):
    for label, subset in frame.groupby("group"):
        subset = subset.dropna(subset=["rho"])
        p = stats.wilcoxon(subset.rho).pvalue if len(subset) >= 5 else np.nan
        rows.append(dict(pair=pair, group=label, n_sections=len(subset),
                         median_rho=subset.rho.median(), frac_positive=(subset.rho > 0).mean(),
                         p_wilcoxon_vs_zero=p))
    reference = frame.loc[frame.group == INITIAL, "rho"].dropna()
    early = frame.loc[frame.group == EARLY, "rho"].dropna()
    if len(early) >= 2:
        rows.append(dict(pair=pair, group=f"{EARLY} vs {INITIAL}", n_sections=len(early),
                         median_rho=early.median() - reference.median(), frac_positive=np.nan,
                         p_wilcoxon_vs_zero=stats.mannwhitneyu(early, reference).pvalue))
summary = pd.DataFrame(rows)
summary.to_csv(results_path(OUT, "within_section_cooccurrence_summary.csv"), index=False)
print(summary.round(3).to_string())

# --- matched pairs: patients with both an initial and an early re-resection -------------
paired_patients = sorted(set(sec.loc[sec.group == INITIAL, "patient"])
                         & set(sec.loc[sec.group == EARLY, "patient"]))
pairs = (sec[sec.patient.isin(paired_patients)]
         [["Sample_ID", "patient", "group", "PFS", "pred_time_median", "assay",
           "frac_neuron_rich"] + TEST_VARS].sort_values(["patient", "group"]))
pairs.to_csv(results_path(OUT, "matched_pairs.csv"), index=False)
print(f"matched patients: {', '.join(paired_patients)}")

# --- patient-level sensitivity: median over the sections of one patient and group ---------
patients = sec.groupby(["patient", "group"], observed=True)[TEST_VARS].median().reset_index()
patients.to_csv(results_path(OUT, "patient_scores.csv"), index=False)
rows = []
for var in TEST_VARS:
    reference = patients.loc[patients.group == INITIAL, var].dropna()
    for label in (EARLY, LATE):
        group = patients.loc[patients.group == label, var].dropna()
        if len(group) < 2:
            continue
        rows.append(dict(variable=var, comparison=f"{label} vs {INITIAL} (patient level)",
                         n_group=len(group), n_initial=len(reference),
                         median_group=group.median(), median_initial=reference.median(),
                         p_mannwhitney=stats.mannwhitneyu(group, reference,
                                                          alternative="two-sided").pvalue,
                         cliffs_delta=cliffs_delta(group.values, reference.values)))
patient_tests = pd.DataFrame(rows)
patient_tests.to_csv(results_path(OUT, "group_tests_patient_level.csv"), index=False)
print(patient_tests.round(3).to_string())

# --- the same early contrast inside one assay generation and one reference ----------------
print(pd.crosstab(sec.group, [sec.assay, sec.reference]))
STRATA = [("poly-A only", sec.assay == "poly-A (fresh-frozen)"),
          ("2020-A reference only", sec.reference.astype(str) == "36601")]
rows = []
for label, mask in STRATA:
    for var in STRATUM_VARS:
        row = contrast(sec[mask], var, EARLY)
        if row is None:
            continue
        row["stratum"] = label
        rows.append(row)
stratified = pd.DataFrame(rows)
stratified.to_csv(results_path(OUT, "group_tests_by_assay_stratum.csv"), index=False)
print(stratified.round(3).to_string(index=False))
