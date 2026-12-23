"""Assembles the per-cell patch-clamp measurements of both genotypes and compares every
continuous endpoint between wild-type and MCT2-knockout neurons.

Inputs:
    patch_clamp/currentclamp_wt_vs_mct2ko.pzfx  grouped per-cell export of the acquisition
        software (XML); one table per endpoint with a WT and an MCT2-KO column
    patch_clamp/digitised_panels.json           per-cell action-potential and sEPSC values,
        {panel: {"WT": [...], "KO": [...]}}
Outputs:
    results/patch_clamp/per_cell_measures.csv    one row per neuron, active and bursting calls
    results/patch_clamp/waveform_measures.csv    waveform and sEPSC values per cell, long format
    results/patch_clamp/osmolarity_qc.csv        osmolarity of the recording solutions
    results/patch_clamp/endpoint_statistics.csv  group summary and test per endpoint
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import json
import xml.etree.ElementTree as ET
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

from common.stats import cliffs_delta, cliffs_delta_ci, fdr

GENOTYPES = ["WT", "MCT2-KO"]

# export column title -> name used throughout the repository
RENAME = {
    "Frequency (spike/min)": "spike_freq_per_min",
    "Mean firing rate (hz)": "firing_rate_hz",
    "Mean Inter spike interval (ms)": "isi_ms",
    "Frequency (Burst/min)": "burst_freq_per_min",
    "Mean INTRA burst ISI (ms)": "intra_burst_isi_ms",
    "Mean INTER burst ISI (ms)": "inter_burst_isi_ms",
    "Mean spike per burst": "spikes_per_burst",
    "Mean burst duration (ms)": "burst_duration_ms",
}

LABEL = {
    "firing_rate_hz": "Mean firing rate (Hz)",
    "spike_freq_per_min": "Mean instantaneous spike frequency (spikes/min)",
    "isi_ms": "Mean interspike interval (ms)",
    "burst_freq_per_min": "Burst frequency (bursts/min)",
    "intra_burst_isi_ms": "Mean intra-burst ISI (ms)",
    "inter_burst_isi_ms": "Mean inter-burst ISI (ms)",
    "spikes_per_burst": "Mean spikes per burst",
    "burst_duration_ms": "Mean burst duration (ms)",
}

FAMILY = {
    "firing_rate_hz": "A. Spontaneous spiking",
    "spike_freq_per_min": "A. Spontaneous spiking",
    "isi_ms": "A. Spontaneous spiking",
    "burst_freq_per_min": "B. Burst generation",
    "intra_burst_isi_ms": "C. Burst microstructure",
    "inter_burst_isi_ms": "C. Burst microstructure",
    "spikes_per_burst": "C. Burst microstructure",
    "burst_duration_ms": "C. Burst microstructure",
}

# endpoints re-tested on the subset of spontaneously active cells (second part of the
# two-part/hurdle view; the proportion part is in 02_proportion_statistics.py)
CONDITIONAL = ["firing_rate_hz", "spike_freq_per_min", "burst_freq_per_min"]

OSMOLARITY_RENAME = {"ASCF": "aCSF", "KGlu": "K_gluconate_internal", "Medium": "Culture_medium"}

OUT_COLUMNS = [
    "family", "endpoint", "WT_n", "WT_median", "WT_q1", "WT_q3", "WT_mean", "WT_sem",
    "KO_n", "KO_median", "KO_q1", "KO_q3", "KO_mean", "KO_sem", "U", "p_mw", "q_BH",
    "mw_method", "HL_shift", "HL_lo", "HL_hi", "cliffs_delta", "cliffs_lo", "cliffs_hi",
    "rank_biserial", "p_welch",
]


def read_export(path):
    """Tables of the acquisition-software export as {table: {column: array}}."""
    root = ET.parse(path).getroot()
    tables = {}
    for table in root.findall("Table"):
        columns = {}
        for ycol in table.findall("YColumn"):
            values = [
                np.nan if d.text is None else float(d.text.replace(",", "."))
                for d in ycol.find("Subcolumn").findall("d")
            ]
            columns[ycol.find("Title").text.strip()] = np.array(values, dtype=float)
        tables[table.find("Title").text.strip()] = columns
    return tables


def assemble_cells(tables):
    """One row per neuron, with the derived active and bursting states."""
    endpoints = [k for k in tables if k != "Osmolarity"]
    rows = []
    for genotype in GENOTYPES:
        n_cells = max(len(tables[k][genotype]) for k in endpoints)
        for i in range(n_cells):
            row = {"genotype": genotype, "cell_id": f"{genotype}_{i + 1:02d}"}
            for k in endpoints:
                values = tables[k][genotype]
                row[k] = values[i] if i < len(values) else np.nan
            rows.append(row)
    cells = pd.DataFrame(rows).dropna(how="all", subset=endpoints).reset_index(drop=True)
    cells = cells.rename(columns=RENAME)
    cells["active"] = (cells["firing_rate_hz"] > 0).astype(int)
    cells["bursting"] = (cells["burst_freq_per_min"] > 0).astype(int)
    cells.loc[cells["burst_freq_per_min"].isna(), "bursting"] = np.nan
    return cells


def read_waveform_panels(path):
    """Per-cell values of the digitised action-potential and sEPSC panels, long format."""
    with open(path) as fh:
        panels = json.load(fh)
    rows = []
    for panel, by_genotype in panels.items():
        for genotype, key in (("WT", "WT"), ("MCT2-KO", "KO")):
            for value in by_genotype[key]:
                rows.append({"panel": panel, "genotype": genotype, "value": value})
    return pd.DataFrame(rows)


def describe(x):
    """Count, mean, SD, SEM, median, quartiles and range of one group."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"n": 0}
    return {
        "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1),
        "sem": x.std(ddof=1) / np.sqrt(len(x)), "median": np.median(x),
        "q1": np.percentile(x, 25), "q3": np.percentile(x, 75),
        "min": x.min(), "max": x.max(),
    }


def exact_mw_p(a, b, max_enum=3_000_000, n_perm=200_000, seed=11):
    """Two-sided Mann-Whitney p by tie-aware enumeration of all group assignments, with a
    Monte-Carlo permutation fallback when enumeration is infeasible."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    n_total = n1 + n2
    ranks = stats.rankdata(np.concatenate([a, b]))
    observed = ranks[:n1].sum()
    mu = n1 * (n_total + 1) / 2
    if comb(n_total, n1) <= max_enum:
        hits = 0
        total = 0
        for idx in combinations(range(n_total), n1):
            total += 1
            if abs(ranks[list(idx)].sum() - mu) >= abs(observed - mu) - 1e-9:
                hits += 1
        return hits / total, "exact enumeration"
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        if abs(rng.permutation(ranks)[:n1].sum() - mu) >= abs(observed - mu) - 1e-9:
            hits += 1
    return (hits + 1) / (n_perm + 1), f"Monte-Carlo permutation ({n_perm:,})"


def hodges_lehmann(a, b):
    """Hodges-Lehmann shift of a against b with a distribution-free 95% interval (Moses)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    diffs = np.sort((a[:, None] - b[None, :]).ravel())
    estimate = np.median(diffs)
    n1, n2 = len(a), len(b)
    n_pairs = n1 * n2
    z = stats.norm.ppf(0.975)
    k = int(np.floor(n_pairs / 2 - z * np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)))
    if k < 0:
        return estimate, (np.nan, np.nan)
    return estimate, (diffs[k], diffs[n_pairs - 1 - k])


def compare(a, b, label, family=""):
    """Group summary, exact Mann-Whitney test and effect sizes for one endpoint."""
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    b = np.asarray(b, float)
    b = b[~np.isnan(b)]
    wt, ko = describe(a), describe(b)
    summary = {"endpoint": label, "family": family}
    summary.update({f"WT_{k}": v for k, v in wt.items()})
    summary.update({f"KO_{k}": v for k, v in ko.items()})
    if len(a) < 2 or len(b) < 2:
        summary["p_mw"] = np.nan
        return summary
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    p_exact, method = exact_mw_p(a, b)
    shift, (lo, hi) = hodges_lehmann(a, b)
    delta, d_lo, d_hi = cliffs_delta_ci(a, b, n_boot=10000, seed=1)
    welch = stats.ttest_ind(a, b, equal_var=False)
    summary.update({
        "U": mw.statistic, "p_mw": p_exact, "mw_method": method,
        "p_mw_asymptotic": mw.pvalue,
        "rank_biserial": 2 * mw.statistic / (len(a) * len(b)) - 1,
        "cliffs_delta": cliffs_delta(a, b), "cliffs_lo": d_lo, "cliffs_hi": d_hi,
        "HL_shift": shift, "HL_lo": lo, "HL_hi": hi, "p_welch": welch.pvalue,
        "ratio_of_medians": wt["median"] / ko["median"] if ko["median"] != 0 else np.nan,
    })
    return summary


def fdr_within_family(frame):
    """Benjamini-Hochberg adjustment of p_mw separately within each endpoint family."""
    frame = frame.copy()
    frame["q_BH"] = np.nan
    for _, idx in frame.groupby("family").groups.items():
        frame.loc[idx, "q_BH"] = fdr(frame.loc[idx, "p_mw"].values)
    return frame


def waveform_family(panel):
    """Endpoint family of a digitised panel."""
    if panel.startswith(("AP", "AHP")):
        return "E. Action potential waveform (digitised)"
    if panel.startswith("EPSC"):
        return "F. Excitatory postsynaptic currents (digitised)"
    return "G. Digitised replicate of the per-cell panels"


def main():
    tables = read_export(data_path("patch_clamp", "currentclamp_wt_vs_mct2ko.pzfx"))
    cells = assemble_cells(tables)
    cells.to_csv(results_path("patch_clamp", "per_cell_measures.csv"), index=False)

    osmolarity = pd.DataFrame(tables["Osmolarity"]).rename(columns=OSMOLARITY_RENAME)
    osmolarity.to_csv(results_path("patch_clamp", "osmolarity_qc.csv"), index=False)

    waveform = read_waveform_panels(data_path("patch_clamp", "digitised_panels.json"))
    waveform.to_csv(results_path("patch_clamp", "waveform_measures.csv"), index=False)

    wt = cells[cells.genotype == "WT"]
    ko = cells[cells.genotype == "MCT2-KO"]
    spiking = fdr_within_family(
        pd.DataFrame([compare(wt[k], ko[k], LABEL[k], FAMILY[k]) for k in LABEL])
    )

    wt_active = wt[wt.active == 1]
    ko_active = ko[ko.active == 1]
    conditional = pd.DataFrame([
        compare(wt_active[k], ko_active[k], f"{LABEL[k]} [active cells only]",
                "D. Sensitivity: active cells")
        for k in CONDITIONAL
    ])
    conditional["q_BH"] = fdr(conditional["p_mw"].values)

    panels = fdr_within_family(pd.DataFrame([
        compare(waveform.loc[(waveform.panel == p) & (waveform.genotype == "WT"), "value"],
                waveform.loc[(waveform.panel == p) & (waveform.genotype == "MCT2-KO"), "value"],
                p, waveform_family(p))
        for p in waveform.panel.unique()
    ]))

    endpoints = pd.concat([spiking, conditional, panels], ignore_index=True)
    endpoints[OUT_COLUMNS].to_csv(
        results_path("patch_clamp", "endpoint_statistics.csv"), index=False
    )

    counts = cells.groupby("genotype").size()
    print(f"cells: {', '.join(f'{g} n = {n}' for g, n in counts.items())}")
    print("active / bursting fraction per genotype:")
    print(cells.groupby("genotype")[["active", "bursting"]].mean().round(3).to_string())
    print(f"waveform panels: {waveform.panel.nunique()} ({len(waveform)} per-cell values)")
    print(f"endpoints tested: {len(endpoints)} "
          f"({int((endpoints.q_BH < 0.05).sum())} with BH q < 0.05 within family)")


if __name__ == "__main__":
    main()
