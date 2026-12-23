"""Patient-level statistics for the peri-cavity perfusion gradient.

Unit of analysis is the patient: the first post-operative study per patient, with all
studies as a sensitivity analysis and the patient as random effect. Per study and 2 mm
distance bin the summary is the median over normal-appearing voxels on the cavity side and
the same for the mirrored contralateral voxels.

Tests
  1. Peri-cavity versus contralateral: log2(ipsi/contra) averaged over 0-10 mm per patient,
     Wilcoxon signed-rank across patients, median ratio with a bootstrap 95% CI; the same
     for 10-20 mm and the paired near-versus-far contrast.
  2. Distance dependence of the contralateral-normalised value: linear mixed model
     log2ratio ~ distance with random intercept and slope per patient, slope per mm with
     95% CI; per-patient Spearman rho over bins and the count of positive signs.
  3. The same for the raw ipsilateral value.

Inputs: results/perfusion_mri/shell_values.csv (written by 01_shell_profiles.py).
Outputs: results/perfusion_mri/patient_level_statistics.csv and
    shell_values_with_ratio.csv (per patient and bin, for plotting).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon

from common.stats import bootstrap_ci

# the mixed models are fitted on small per-patient series; convergence chatter is expected
warnings.filterwarnings("ignore")

PARAMS = ["CBF", "CBV", "CMRO2", "OEF", "CTH", "MTT", "Delay", "TTP", "TTD", "Tmax",
          "CoV", "Leakage"]
MINVOX = 20  # a shell needs at least this many finite voxels on both sides
N_BOOT = 5000


def load_shells():
    """Shell table with the log2 ipsi/contra ratio and a first-study flag per patient."""
    d = pd.read_csv(results_path("perfusion_mri", "shell_values.csv"))
    d = d[d.shell_mm > 0].copy()
    d["study"] = d.patient.astype(str) + "_" + d.study_date
    d.loc[(d.n_ipsi < MINVOX) | (d.n_contra < MINVOX),
          ["ipsi_median", "contra_median"]] = np.nan
    d["log2ratio"] = np.log2(d.ipsi_median / d.contra_median)
    first = d.sort_values("study_date").groupby("patient").study_date.first().reset_index()
    first["first"] = True
    d = d.merge(first, on=["patient", "study_date"], how="left")
    d["first"] = d["first"].fillna(False)
    return d


def boot_ci(x):
    """Bootstrap percentile interval of the median across patients."""
    _, lo, hi = bootstrap_ci(x, np.median, n_boot=N_BOOT, seed=0)
    return lo, hi


def mixed_slope(df, y):
    """Mixed-model slope of y on distance, random intercept and slope per patient."""
    m = df[["patient", "study", "shell_mm", y]].dropna().rename(columns={y: "y"})
    m["dist"] = m.shell_mm
    if m.patient.nunique() < 5:
        return dict(beta=np.nan, lo=np.nan, hi=np.nan, p=np.nan,
                    n_pat=m.patient.nunique(), n_obs=len(m))
    try:
        mod = smf.mixedlm("y ~ dist", m, groups="patient", re_formula="~dist").fit(
            reml=True, method=["lbfgs", "powell"])
        if not np.isfinite(mod.bse["dist"]):
            raise ValueError("slope standard error did not converge")
    except Exception:
        # fall back to a random intercept only
        mod = smf.mixedlm("y ~ dist", m, groups="patient").fit(
            reml=True, method=["lbfgs", "powell"])
    b, se = mod.params["dist"], mod.bse["dist"]
    return dict(beta=b, lo=b - 1.96 * se, hi=b + 1.96 * se, p=mod.pvalues["dist"],
                n_pat=m.patient.nunique(), n_obs=len(m))


def per_patient_rho(df, y):
    """Spearman rho of y over distance bins within each patient with >= 4 bins."""
    r = []
    for _, g in df.dropna(subset=[y]).groupby("patient"):
        if g.shell_mm.nunique() >= 4:
            r.append(spearmanr(g.shell_mm, g[y])[0])
    r = np.array(r)
    return dict(rho_median=np.median(r) if len(r) else np.nan, n_pos=int((r > 0).sum()),
                n_rho=len(r), p_rho=wilcoxon(r).pvalue if len(r) >= 6 else np.nan)


def statistics_table(d):
    """One row per analysis scope and parametric map."""
    rows = []
    for scope, sub in [("first study per patient", d[d["first"]]), ("all studies", d)]:
        for p in PARAMS:
            s = sub[sub.param == p]
            near = s[s.shell_mm <= 10].groupby("patient").log2ratio.mean().dropna()
            far = s[s.shell_mm > 10].groupby("patient").log2ratio.mean().dropna()
            lo, hi = boot_ci(near) if len(near) >= 5 else (np.nan, np.nan)
            pw = wilcoxon(near).pvalue if len(near) >= 6 else np.nan
            lo_f, hi_f = boot_ci(far) if len(far) >= 5 else (np.nan, np.nan)
            pw_f = wilcoxon(far).pvalue if len(far) >= 6 else np.nan
            paired = pd.concat([near.rename("near"), far.rename("far")], axis=1).dropna()
            p_nf = wilcoxon(paired.near, paired.far).pvalue if len(paired) >= 6 else np.nan
            ms, mr = mixed_slope(s, "log2ratio"), mixed_slope(s, "ipsi_median")
            rr, rraw = per_patient_rho(s, "log2ratio"), per_patient_rho(s, "ipsi_median")
            rows.append(dict(
                scope=scope, param=p, n_patients=int(near.shape[0]),
                ratio_0_10mm=2 ** near.median(), ratio_lo=2 ** lo, ratio_hi=2 ** hi,
                p_vs_contra_0_10=pw,
                ratio_10_20mm=2 ** far.median(), ratio_far_lo=2 ** lo_f,
                ratio_far_hi=2 ** hi_f, p_vs_contra_10_20=pw_f, p_near_vs_far=p_nf,
                slope_log2ratio_per_mm=ms["beta"], slope_lo=ms["lo"], slope_hi=ms["hi"],
                p_slope=ms["p"],
                rho_median_ratio=rr["rho_median"], n_rho_pos=rr["n_pos"], n_rho=rr["n_rho"],
                p_rho=rr["p_rho"],
                slope_raw_per_mm=mr["beta"], slope_raw_lo=mr["lo"], slope_raw_hi=mr["hi"],
                p_slope_raw=mr["p"],
                rho_median_raw=rraw["rho_median"], n_rho_pos_raw=rraw["n_pos"],
            ))
    return pd.DataFrame(rows)


SUMMARY_COLS = ["param", "n_patients", "ratio_0_10mm", "ratio_lo", "ratio_hi",
                "p_vs_contra_0_10", "ratio_10_20mm", "p_vs_contra_10_20", "p_near_vs_far",
                "slope_log2ratio_per_mm", "slope_lo", "slope_hi", "p_slope",
                "rho_median_ratio", "n_rho_pos", "n_rho", "p_rho", "slope_raw_per_mm",
                "p_slope_raw", "rho_median_raw", "n_rho_pos_raw"]


def main():
    d = load_shells()
    res = statistics_table(d)
    res.to_csv(results_path("perfusion_mri", "patient_level_statistics.csv"), index=False)
    d.to_csv(results_path("perfusion_mri", "shell_values_with_ratio.csv"), index=False)
    pd.set_option("display.width", 250)
    for scope in res.scope.unique():
        print("\n==", scope)
        print(res[res.scope == scope][SUMMARY_COLS].round(4).to_string(index=False))
    print(f"\n{d.patient.nunique()} patients, {d.study.nunique()} studies, "
          f"{len(PARAMS)} parametric maps")


if __name__ == "__main__":
    main()
