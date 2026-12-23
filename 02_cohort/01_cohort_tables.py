"""Cohort inventory and cohort summary of every dataset used in the study.

The inventory has one row per analysed unit (perfusion study, section, TMA core, catheter,
library, neuron, recording) with its identifier, subject, condition and the figure it
appears in. The summary has one row per dataset with the number of units and subjects,
the conditions per platform and time interval, and whether the dataset was analysed here.
Datasets whose raw data are not part of this repository are carried in a registry with
"not available" where no count is on disk.

Inputs: data_path("clinical") sample annotation, data_path("microdialysis"), and the
    tables written by the other modules, results/perfusion_mri/shell_values.csv and
    results/patch_clamp/per_cell_measures.csv.
Outputs: results/cohort/cohort_inventory.csv and results/cohort/cohort_summary.csv.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import pandas as pd

# re-resection intervals as used throughout the manuscript
WINDOWS = {
    "initial": "initial resection",
    "early (1-100 d)": "re-resection 1-100 d",
    "intermediate (101-200 d)": "re-resection 101-200 d",
    "late (> 200 d)": "re-resection > 200 d",
}
PLATFORM_FIGURE = {
    "Visium": "Fig. 2; Fig. S2",
    "Xenium 338": "Fig. 2; Fig. S2",
    "Xenium 5K": "Fig. 2; Fig. S2",
    "MERFISH 500": "Fig. 2; Fig. S2",
}
# nanopore libraries of the cortical-neuron cultures, by condition
NANOPORE = {
    "Ctrl_none": ["CT25M1_NL_Rep1", "CT25M1_NL_Rep2", "CT25M1_NL_Rep3"],
    "Cre_none": ["CT25M1_CreNL_Rep1", "CT25M1_CreNL_Rep2", "CT25M1_CreNL_Rep3"],
    "Ctrl_lactate": ["CT25M2_CTRWL_Rep1", "CT25M2_CTRWL_Rep2", "CT25M2_CTRWL_Rep3"],
    "Cre_lactate": ["CT25M2_CreWL_Rep1", "CT25M2_CreWL_Rep2", "CT25M2_CreWL_Rep3"],
}
MEA_RECORDINGS = [("CTL 1", "control"), ("CTL 2", "control"),
                  ("Cre 1", "MCT2 knockout (Cre)"), ("Cre 2", "MCT2 knockout (Cre)")]
NA = "not available"

# datasets contributed as processed figures or held at a collaborating centre; no unit
# table is on disk, so the counts are stated here and marked where they are unknown
REGISTRY = [
    dict(dataset="PDOX MALDI lactate imaging", species="mouse (PDOX)", centre="Lille",
         unit="section", n_units=2, n_subjects=NA,
         conditions="control 1; resection 5 d 1", figure="Fig. 4E",
         status=f"{NA} (raw data, n animals)"),
    dict(dataset="PDOX FOSB immunohistochemistry", species="mouse (PDOX)",
         centre="Bordeaux", unit="field (ROI)", n_units=NA, n_subjects=NA,
         conditions="control; day 1; day 3; day 6 after resection", figure="Fig. 4G",
         status=f"{NA} (counts, n animals)"),
    dict(dataset="Intracellular lactate and respiration (OCR)", species="mouse (cultures)",
         centre="Bordeaux", unit="culture", n_units="3 per condition", n_subjects="3 animals",
         conditions="control / MCT2-deficient x without / with 10 mM lactate",
         figure="Fig. 5A,B", status=f"{NA} (raw data)"),
    dict(dataset="Tumour-neuron confrontation assay",
         species="mouse neurospheres + human GBM spheroids", centre="Bordeaux",
         unit="experiment", n_units=NA, n_subjects=NA,
         conditions="control / MCT2-deficient neurospheres", figure="Fig. 6A,B; Fig. S6",
         status=NA),
    dict(dataset="Retrograde tracing in human cortical slices",
         species="human slices + GBM cells", centre="Freiburg", unit="slice", n_units=6,
         n_subjects=f"{NA} (donors)",
         conditions="AAV::Syn-Ctr 3; AAV::Syn-shRNA-Mct2 3", figure="Fig. 6C-E",
         status=f"{NA} (donors)"),
    dict(dataset="Calcium imaging in human cortical slices",
         species="human slices + GBM cells", centre="Freiburg", unit="slice / network",
         n_units=NA, n_subjects=NA,
         conditions="AAV::Syn-Ctr; AAV::Syn-shRNA-Mct2", figure="Fig. 6F-H", status=NA),
    dict(dataset="PDOX survival, AAV::Syn-Cre vs control",
         species="mouse (Mct2 fl/fl PDOX)", centre="Bordeaux", unit="animal", n_units=NA,
         n_subjects=NA, conditions="AAV::Syn-Cre; control AAV; no resection",
         figure="Fig. 7A; Fig. S7", status=f"{NA} (n per arm)"),
    dict(dataset="PDOX bioluminescence, shRNA-Mct2", species="mouse (PDOX)",
         centre="Bordeaux", unit="animal", n_units=NA, n_subjects=NA,
         conditions="AAV::Syn-shRNA-Mct2; control; days 8, 52, 62", figure="Fig. 7B,C",
         status=f"{NA} (n per arm)"),
    dict(dataset="PDOX stiripentol x resection", species="mouse (PDOX)", centre="Bordeaux",
         unit="animal", n_units=NA, n_subjects=NA,
         conditions="placebo / stiripentol x non-resected / resected",
         figure="Fig. 7D,E; Fig. S7", status=f"{NA} (n per arm)"),
]


def condition(row):
    """Condition label of one spatial-transcriptomics sample."""
    timepoint = str(row.timepoint)
    if timepoint.startswith("control"):
        return timepoint
    if timepoint == "cortex":
        return "cortex (control)"
    if timepoint == "initial (surgical margin, whole section)":
        return "initial resection, surgical margin"
    if timepoint == "initial":
        return "initial resection"
    if timepoint == "recurrence":
        return WINDOWS.get(row.window, "re-resection (interval unknown)")
    return timepoint


def sample_unit(row):
    """Unit of replication of one spatial sample: spots, TMA core or section."""
    if row.unit == "spots":
        return row.unit
    if "TMA" in str(row.cohort) or str(row.region) == "TMA core":
        return "TMA core"
    return "section"


def sample_analysed(row):
    """Whether a spatial sample entered the analyses or is listed for completeness."""
    cohort = str(row.cohort)
    if "Northwestern" in cohort or "Denmark" in cohort:
        return "no (listed only)"
    return "no (QC fail)" if str(row.qc).startswith("fail") else "yes"


def perfusion_rows(shells):
    """Inventory and summary of the post-operative perfusion studies."""
    studies = shells[["patient", "study_date"]].drop_duplicates()
    first = studies.sort_values("study_date").groupby("patient").study_date.first()
    ids = [
        dict(dataset="Perfusion MRI (DSC)", species="human", centre="Freiburg",
             unit="study", id=f"{r.patient}_{r.study_date}",
             patient_or_animal=str(r.patient),
             condition="post-operative (< 72 h)" if r.study_date == first[r.patient]
             else "post-operative, later study",
             days_after_surgery="", figure="Fig. 1, S1", analysed="yes")
        for _, r in studies.iterrows()
    ]
    summary = dict(
        dataset="Perfusion MRI (DSC)", species="human", centre="Freiburg",
        unit="post-operative study", n_units=len(studies),
        n_subjects=studies.patient.nunique(),
        conditions="post-operative perfusion within 72 h; 33 studies from 21 patients "
                   "screened, 29 from 18 analysed; mirrored contralateral hemisphere as "
                   "reference",
        figure="Fig. 1; Fig. S1", status="analysed")
    return ids, [summary]


def spatial_rows(samples):
    """Inventory per spatial sample and one summary row per platform, cohort and centre."""
    ids = [
        dict(dataset=f"{r.platform}: {r.cohort}", species="human", centre=r.centre,
             unit=sample_unit(r), id=r.sample_id, patient_or_animal=str(r.patient),
             condition=condition(r),
             days_after_surgery=("" if pd.isna(r.days_after_surgery)
                                 else int(r.days_after_surgery)),
             figure=PLATFORM_FIGURE[r.platform], analysed=sample_analysed(r))
        for _, r in samples.iterrows()
    ]
    summary = []
    for (platform, cohort, centre), d in samples.groupby(["platform", "cohort", "centre"]):
        per_condition = (d.assign(c=d.apply(condition, axis=1)).groupby("c")
                         .agg(n=("sample_id", "size"), p=("patient", "nunique")))
        external = d.patient.astype(str).str.startswith(("Northwestern", "nan")).all()
        if "Northwestern" in cohort:
            status = "listed only (no clinical data)"
        elif "Denmark" in cohort:
            status = "listed only (external, not analysed)"
        else:
            status = "analysed"
        summary.append(dict(
            dataset=f"{platform}: {cohort}", species="human", centre=centre,
            unit="spots per section" if platform == "Visium" else "cells per section/core",
            n_units=len(d), n_subjects=NA if external else d.patient.nunique(),
            conditions="; ".join(f"{k} {v.n} ({v.p} pat.)" for k, v in
                                 per_condition.iterrows()),
            figure="Fig. 2; Fig. S2; Table S1", status=status))
    return ids, summary


def mouse_visium_rows():
    """The two PDOX Visium sections (control and 5 days after resection)."""
    ids = [
        dict(dataset="PDOX Visium (mouse + human reads)", species="mouse (PDOX)",
             centre="Freiburg/Bordeaux", unit="section", id=sample,
             patient_or_animal=NA, condition=cond, days_after_surgery=day,
             figure="Fig. 4; Fig. S4", analysed="yes")
        for sample, cond, day in [("A1_635", "control (tumour left in place)", ""),
                                  ("B1_636", "resection, 5 d", 5)]
    ]
    summary = dict(dataset="PDOX Visium (mouse + human reads)", species="mouse (PDOX)",
                   centre="Freiburg/Bordeaux", unit="section", n_units=2, n_subjects=2,
                   conditions="control 1; resection 5 d 1", figure="Fig. 4F; Fig. S4",
                   status="analysed (one section per condition)")
    return ids, [summary]


def microdialysis_rows(micro):
    """One row per microdialysis catheter."""
    ids = [
        dict(dataset="PDOX microdialysis", species="mouse (PDOX)", centre="Bordeaux",
             unit="catheter", id=f"{r.group.replace(' ', '_')}_{r.replicate}",
             patient_or_animal=NA, condition=r.label, days_after_surgery=NA,
             figure="Fig. 4B,C", analysed="yes")
        for _, r in micro.iterrows()
    ]
    summary = dict(dataset="PDOX microdialysis", species="mouse (PDOX)", centre="Bordeaux",
                   unit="catheter", n_units=len(micro), n_subjects=NA,
                   conditions="intact brain 7; intact tumour 7; resection margin 7; "
                              "resection margin + sonication 7",
                   figure="Fig. 4B,C", status=f"analysed; animals per catheter {NA}")
    return ids, [summary]


def nanopore_rows():
    """Nanopore libraries of the cortical-neuron cultures."""
    ids = []
    for group, libraries in NANOPORE.items():
        if "none" in group:
            cond = group.replace("_none", ", no lactate")
        else:
            cond = group.replace("_", ", ").replace("lactate", "10 mM lactate")
        for library in libraries:
            ids.append(dict(dataset="Nanopore RNA-seq, cortical neurons",
                            species="mouse (Mct2 fl/fl cultures)", centre="Bordeaux",
                            unit="library", id=library,
                            patient_or_animal=library.split("_")[0], condition=cond,
                            days_after_surgery="", figure="Fig. 5N; Fig. S5",
                            analysed="yes"))
    summary = dict(dataset="Nanopore RNA-seq, cortical neurons",
                   species="mouse (Mct2 fl/fl cultures)", centre="Bordeaux", unit="library",
                   n_units=12, n_subjects="2 culture batches (CT25M1, CT25M2)",
                   conditions="control / Cre x without / with 10 mM lactate, n = 3 each",
                   figure="Fig. 5N; Fig. S5", status="analysed")
    return ids, [summary]


def patch_clamp_rows(patch):
    """One row per patched cortical neuron."""
    ids = [
        dict(dataset="Patch-clamp, cortical neurons", species="mouse", centre="Bordeaux",
             unit="neuron", id=r.cell_id, patient_or_animal=NA,
             condition="control" if r.genotype == "WT" else "neuronal MCT2 knockout",
             days_after_surgery="", figure="Fig. 5C-G; Fig. S5", analysed="yes")
        for _, r in patch.iterrows()
    ]
    n_wt = int((patch.genotype == "WT").sum())
    summary = dict(dataset="Patch-clamp, cortical neurons", species="mouse",
                   centre="Bordeaux", unit="neuron", n_units=len(patch),
                   n_subjects=f"{NA} (animals/cultures)",
                   conditions=f"control {n_wt}; MCT2 knockout {len(patch) - n_wt}",
                   figure="Fig. 5C-G; Fig. S5", status="analysed")
    return ids, [summary]


def mea_rows():
    """Multi-electrode array recordings of the cortical cultures."""
    ids = [
        dict(dataset="Multi-electrode array, cortical cultures", species="mouse",
             centre="Bordeaux", unit="recording (60 electrodes)", id=recording,
             patient_or_animal=NA,
             condition=f"{genotype}; baseline -> lactate -> picrotoxin -> TTX",
             days_after_surgery="", figure="Fig. 5H-M; Fig. S5", analysed="yes")
        for recording, genotype in MEA_RECORDINGS
    ]
    summary = dict(dataset="Multi-electrode array, cortical cultures", species="mouse",
                   centre="Bordeaux", unit="recording (60 electrodes)", n_units=4,
                   n_subjects="4 cultures (2 per genotype)",
                   conditions="control 2; MCT2 knockout 2; phases baseline, lactate, "
                              "picrotoxin, TTX",
                   figure="Fig. 5H-M; Fig. S5", status="analysed")
    return ids, [summary]


def main():
    samples = pd.read_csv(data_path("clinical"))
    shells = pd.read_csv(results_path("perfusion_mri", "shell_values.csv"))
    micro = pd.read_csv(data_path("microdialysis"))
    patch = pd.read_csv(results_path("patch_clamp", "per_cell_measures.csv"))

    ids, summary = [], []
    for part in [perfusion_rows(shells), spatial_rows(samples), mouse_visium_rows(),
                 microdialysis_rows(micro), nanopore_rows(), patch_clamp_rows(patch),
                 mea_rows()]:
        ids += part[0]
        summary += part[1]
    summary += REGISTRY

    inventory = pd.DataFrame(ids)
    overview = pd.DataFrame(summary)
    inventory.to_csv(results_path("cohort", "cohort_inventory.csv"), index=False)
    overview.to_csv(results_path("cohort", "cohort_summary.csv"), index=False)

    print(overview[["dataset", "n_units", "n_subjects", "status"]].to_string())
    print(f"\n{len(inventory)} units in {inventory.dataset.nunique()} datasets")
    print(inventory.groupby("dataset").size().to_string())


if __name__ == "__main__":
    main()
