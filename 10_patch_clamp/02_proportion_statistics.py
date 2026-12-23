"""Compares the proportions of spontaneously active and of bursting neurons between the two
genotypes and reports the sensitivity of the continuous endpoints.

Inputs:
    results/patch_clamp/per_cell_measures.csv    written by 01_cell_measures.py
    results/patch_clamp/endpoint_statistics.csv  written by 01_cell_measures.py
Outputs:
    results/patch_clamp/proportion_statistics.csv        Fisher exact tests with odds ratios
    results/patch_clamp/minimal_detectable_effects.csv   smallest effect detectable at 80% power
    results/patch_clamp/permutation_tests.csv            rank-sum permutation of the main endpoints
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy import stats

FAMILY = "B. Burst generation"
PERMUTATION_ENDPOINTS = ["isi_ms", "burst_freq_per_min", "firing_rate_hz"]
N_PERMUTATIONS = 20000
PERMUTATION_SEED = 7


def proportion_test(k_wt, n_wt, k_ko, n_ko, label, family=""):
    """Two-sided Fisher exact test with the odds ratio for one proportion."""
    odds_ratio, p = stats.fisher_exact([[k_wt, n_wt - k_wt], [k_ko, n_ko - k_ko]])
    return {
        "endpoint": label, "family": family,
        "WT_k": k_wt, "WT_n": n_wt, "WT_prop": k_wt / n_wt,
        "KO_k": k_ko, "KO_n": n_ko, "KO_prop": k_ko / n_ko,
        "odds_ratio": odds_ratio, "p_fisher": p,
    }


def minimal_detectable_d(n_wt, n_ko, alpha=0.05, power=0.80):
    """Smallest standardised difference detectable two-sided at the given power."""
    return (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * np.sqrt(1 / n_wt + 1 / n_ko)


def sensitivity(endpoints):
    """Minimal detectable effect per endpoint, in standardised and in original units."""
    rows = []
    for _, r in endpoints.iterrows():
        if not np.isfinite(r.WT_n) or not np.isfinite(r.KO_n) or r.KO_n < 2:
            continue
        n_wt, n_ko = int(r.WT_n), int(r.KO_n)
        d = minimal_detectable_d(n_wt, n_ko)
        sd_pooled = np.sqrt(
            ((n_wt - 1) * r.WT_sem ** 2 * n_wt + (n_ko - 1) * r.KO_sem ** 2 * n_ko)
            / (n_wt + n_ko - 2)
        )
        rows.append({
            "endpoint": r.endpoint, "family": r.family, "n_WT": n_wt, "n_KO": n_ko,
            "MDE_cohens_d": d, "MDE_absolute": d * sd_pooled,
            "MDE_pct_of_WT_mean": 100 * d * sd_pooled / abs(r.WT_mean) if r.WT_mean else np.nan,
            "observed_p": r.p_mw,
        })
    return pd.DataFrame(rows)


def permutation_test(values, is_wt, rng, n_permutations=N_PERMUTATIONS):
    """Permutation p of the Mann-Whitney statistic under random genotype labels."""
    observed = stats.mannwhitneyu(
        values[is_wt], values[~is_wt], alternative="two-sided"
    ).statistic
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(is_wt)
        null[i] = stats.mannwhitneyu(
            values[perm], values[~perm], alternative="two-sided"
        ).statistic
    n_wt, n_ko = is_wt.sum(), (~is_wt).sum()
    centre = n_wt * n_ko / 2
    hits = np.sum(np.abs(null - centre) >= np.abs(observed - centre))
    return (hits + 1) / (len(null) + 1)


def main():
    cells = pd.read_csv(results_path("patch_clamp", "per_cell_measures.csv"))
    endpoints = pd.read_csv(results_path("patch_clamp", "endpoint_statistics.csv"))
    wt = cells[cells.genotype == "WT"]
    ko = cells[cells.genotype == "MCT2-KO"]

    # cells without a burst-frequency value cannot be called bursting or non-bursting
    wt_burst = wt.dropna(subset=["burst_freq_per_min"])
    ko_burst = ko.dropna(subset=["burst_freq_per_min"])
    wt_active = wt[wt.active == 1]
    ko_active = ko[ko.active == 1]

    proportions = pd.DataFrame([
        proportion_test(int(wt.active.sum()), len(wt), int(ko.active.sum()), len(ko),
                        "Proportion of spontaneously active neurons", FAMILY),
        proportion_test(int(wt_burst.bursting.sum()), len(wt_burst),
                        int(ko_burst.bursting.sum()), len(ko_burst),
                        "Proportion of bursting neurons", FAMILY),
        proportion_test(int(wt_active.bursting.sum()), int(wt_active.bursting.notna().sum()),
                        int(ko_active.bursting.sum()), int(ko_active.bursting.notna().sum()),
                        "Proportion of bursting neurons (active cells only)", FAMILY),
    ])
    proportions.to_csv(results_path("patch_clamp", "proportion_statistics.csv"), index=False)

    mde = sensitivity(endpoints)
    mde.to_csv(results_path("patch_clamp", "minimal_detectable_effects.csv"), index=False)

    rng = np.random.default_rng(PERMUTATION_SEED)
    permutations = []
    for column in PERMUTATION_ENDPOINTS:
        observed = cells.dropna(subset=[column])
        p = permutation_test(observed[column].values, (observed.genotype == "WT").values, rng)
        permutations.append({
            "endpoint": column, "n_WT": int((observed.genotype == "WT").sum()),
            "n_KO": int((observed.genotype != "WT").sum()),
            "n_permutations": N_PERMUTATIONS, "p_permutation": p,
        })
    permutations = pd.DataFrame(permutations)
    permutations.to_csv(results_path("patch_clamp", "permutation_tests.csv"), index=False)

    print("proportions (Fisher exact):")
    print(proportions[["endpoint", "WT_k", "WT_n", "KO_k", "KO_n", "odds_ratio", "p_fisher"]]
          .round(4).to_string(index=False))
    print(f"\nminimal detectable effects for {len(mde)} endpoints, median Cohen's d "
          f"{mde.MDE_cohens_d.median():.2f}")
    print("\npermutation tests:")
    print(permutations[["endpoint", "p_permutation"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
