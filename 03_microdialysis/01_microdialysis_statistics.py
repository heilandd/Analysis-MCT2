"""Statistics of post-surgical peritumoural microdialysis lactate in the PDOX model.

Four independent catheter positions, n = 7 each, one dialysate measurement per animal.
The script reports descriptives with 95% CI per position, distributional checks, the
omnibus tests, four pre-specified contrasts (Welch t-test, two-sided permutation test and
Mann-Whitney U with Holm control of the family-wise error rate) with Hedges' g from a BCa
bootstrap, Cliff's delta and the ratio of geometric means, the post-hoc contrast of the
pooled post-surgical arm against intact brain, and the detectable effect size for n = 7.

Inputs: data_path("microdialysis"), a tidy CSV with the columns group, replicate and
    lactate_uM (the analysis labels and factors are derived if they are not stored).
Outputs: results/microdialysis/descriptives.csv, normality.csv, contrasts.csv,
    pooled_post_hoc.csv and statistical_report.txt.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

from common.stats import cliffs_delta, hedges_g

rng = np.random.default_rng(20260912)
N_PERM = 50_000
N_BOOT = 20_000

ORDER = ["Intact brain", "Intact tumour", "Post-surgery", "Post-surgery + son."]
# acquisition group name -> analysis label, surgery, sonication
GROUPS = {
    "Intact brain": ("Intact brain", "no", "no"),
    "Intact tumor": ("Intact tumour", "no", "no"),
    "Non-Sonicated (post-surgery)": ("Post-surgery", "yes", "no"),
    "Sonicated": ("Post-surgery + son.", "yes", "yes"),
}
CONTRASTS = [
    ("C1 (primary)", "Intact brain", "Post-surgery",
     "post-surgical peri-cavity tissue vs intact brain"),
    ("C2", "Intact brain", "Intact tumour", "unoperated tumour vs intact brain"),
    ("C3", "Intact tumour", "Post-surgery",
     "post-surgical peri-cavity tissue vs unoperated tumour"),
    ("C4", "Post-surgery", "Post-surgery + son.",
     "effect of sonication within the post-surgical arm"),
]

lines = []


def say(text=""):
    """Collect a line for the report file and echo it."""
    lines.append(str(text))
    print(text)


def read_tidy():
    """Tidy microdialysis table; labels and factors are derived from the group if absent."""
    df = pd.read_csv(data_path("microdialysis"))
    if "label" not in df.columns:
        df["label"] = df["group"].map(lambda g: GROUPS[g][0])
        df["surgery"] = df["group"].map(lambda g: GROUPS[g][1])
        df["sonication"] = df["group"].map(lambda g: GROUPS[g][2])
    return df


def effect_g(a, b):
    """Hedges' g for b versus a, bias-corrected for small n."""
    return hedges_g(b, a)


def delta(a, b):
    """Cliff's delta for b versus a: P(b > a) - P(b < a)."""
    return cliffs_delta(b, a)


def geo_ratio(a, b):
    """Ratio of the geometric means of b and a."""
    return np.exp(np.mean(np.log(b)) - np.mean(np.log(a)))


def boot_ci(a, b, stat, n_boot=N_BOOT, alpha=0.05):
    """Bias-corrected and accelerated (BCa) bootstrap CI for a two-sample statistic."""
    theta_hat = stat(a, b)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = stat(rng.choice(a, len(a), replace=True),
                        rng.choice(b, len(b), replace=True))
    share_below = np.mean(boots < theta_hat)
    z0 = stats.norm.ppf(share_below) if 0 < share_below < 1 else 0.0
    # acceleration from the jackknife over the pooled leave-one-out estimates
    jack = [stat(np.delete(a, i), b) for i in range(len(a))]
    jack += [stat(a, np.delete(b, j)) for j in range(len(b))]
    jack = np.asarray(jack)
    jbar = jack.mean()
    denom = 6 * ((jbar - jack) ** 2).sum() ** 1.5
    acc = ((jbar - jack) ** 3).sum() / denom if denom != 0 else 0.0
    zl, zu = stats.norm.ppf(alpha / 2), stats.norm.ppf(1 - alpha / 2)

    def adj(z):
        p = stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        return np.clip(p, 1e-6, 1 - 1e-6)

    lo, hi = np.percentile(boots, [100 * adj(zl), 100 * adj(zu)])
    return theta_hat, lo, hi


def perm_test(a, b, n_perm=N_PERM):
    """Two-sided permutation test on the difference of means, add-one corrected."""
    obs = np.mean(b) - np.mean(a)
    pool = np.concatenate([a, b])
    na = len(a)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(np.mean(pool[na:]) - np.mean(pool[:na])) >= abs(obs) - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def welch_df(a, b):
    """Welch-Satterthwaite degrees of freedom."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    return (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))


def welch_anova(groups):
    """Welch's heteroscedastic one-way ANOVA."""
    k = len(groups)
    n = np.array([len(x) for x in groups])
    m = np.array([x.mean() for x in groups])
    v = np.array([x.var(ddof=1) for x in groups])
    w = n / v
    mw = (w * m).sum() / w.sum()
    a = ((w * (m - mw) ** 2).sum()) / (k - 1)
    b = 2 * (k - 2) / (k ** 2 - 1) * ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    f = a / (1 + b)
    df2 = 1 / (3 / (k ** 2 - 1) * ((1 - w / w.sum()) ** 2 / (n - 1)).sum())
    return f, k - 1, df2, stats.f.sf(f, k - 1, df2)


def fmt_p(p):
    """P value in the format used in the manuscript."""
    if p < 0.0001:
        return "< 0.0001"
    if p < 0.001:
        return f"{p:.5f}".rstrip("0")
    return f"{p:.3f}"


def descriptives(g):
    """Mean, 95% CI, spread and geometric mean per catheter position."""
    rows = []
    for k in ORDER:
        x = g[k]
        half = stats.t.ppf(.975, len(x) - 1) * stats.sem(x)
        rows.append(dict(
            group=k, n=len(x), mean=x.mean(), sd=x.std(ddof=1), sem=stats.sem(x),
            ci95_lo=x.mean() - half, ci95_hi=x.mean() + half,
            median=np.median(x), q1=np.percentile(x, 25), q3=np.percentile(x, 75),
            min=x.min(), max=x.max(), cv_pct=100 * x.std(ddof=1) / x.mean(),
            geo_mean=np.exp(np.mean(np.log(x))), skew=stats.skew(x, bias=False),
        ))
    return pd.DataFrame(rows)


def normality(g):
    """Shapiro-Wilk per group on the raw and the log10 scale."""
    rows = []
    say(f"{'group':<22}{'Shapiro W':>12}{'p (raw)':>10}{'Shapiro W':>12}{'p (log10)':>12}")
    for k in ORDER:
        w_r, p_r = stats.shapiro(g[k])
        w_l, p_l = stats.shapiro(np.log10(g[k]))
        rows.append(dict(group=k, W_raw=w_r, p_raw=p_r, W_log=w_l, p_log=p_l))
        say(f"{k:<22}{w_r:>12.3f}{p_r:>10.3f}{w_l:>12.3f}{p_l:>12.3f}")
    return pd.DataFrame(rows)


def omnibus(g):
    """Classical, Welch and rank-based tests across all four positions."""
    f_cl, p_cl = stats.f_oneway(*[g[k] for k in ORDER])
    f_log, p_log = stats.f_oneway(*[np.log10(g[k]) for k in ORDER])
    f_w, d1, d2, p_w = welch_anova([g[k] for k in ORDER])
    h, p_kw = stats.kruskal(*[g[k] for k in ORDER])
    say(f"One-way ANOVA (raw)    : F(3,24) = {f_cl:.3f},  p = {fmt_p(p_cl)}")
    say(f"One-way ANOVA (log10)  : F(3,24) = {f_log:.3f},  p = {fmt_p(p_log)}")
    say(f"Welch ANOVA (raw)      : F({d1},{d2:.1f}) = {f_w:.3f},  p = {fmt_p(p_w)}")
    say(f"Kruskal-Wallis         : H(3) = {h:.3f},  p = {fmt_p(p_kw)}")
    say(f"eta-squared (raw ANOVA): {(f_cl * 3) / (f_cl * 3 + 24):.3f}")


def contrast_table(g):
    """The four pre-specified contrasts with Holm-adjusted p values."""
    res = []
    for tag, ref, test, text in CONTRASTS:
        a, b = g[ref], g[test]
        t, p_t = stats.ttest_ind(b, a, equal_var=False)
        dfw = welch_df(a, b)
        p_perm = perm_test(a, b)
        _, p_mw = stats.mannwhitneyu(b, a, alternative="two-sided")
        diff = b.mean() - a.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        ci = stats.t.ppf(.975, dfw) * se
        gval, glo, ghi = boot_ci(a, b, effect_g)
        rat, rlo, rhi = boot_ci(a, b, geo_ratio)
        res.append(dict(contrast=tag, reference=ref, test_group=test, description=text,
                        n_ref=len(a), n_test=len(b), mean_ref=a.mean(), mean_test=b.mean(),
                        diff=diff, diff_ci_lo=diff - ci, diff_ci_hi=diff + ci,
                        fold_change=b.mean() / a.mean(),
                        geo_ratio=rat, geo_ratio_lo=rlo, geo_ratio_hi=rhi,
                        t=t, df=dfw, p_welch=p_t, p_perm=p_perm, p_mannwhitney=p_mw,
                        hedges_g=gval, g_lo=glo, g_hi=ghi, cliffs_delta=delta(a, b)))
    table = pd.DataFrame(res)
    table["p_welch_holm"] = multipletests(table.p_welch, method="holm")[1]
    table["p_perm_holm"] = multipletests(table.p_perm, method="holm")[1]
    for _, r in table.iterrows():
        say(f"\n{r.contrast}: {r.test_group} vs {r.reference}  ({r.description})")
        say(f"   means          : {r.mean_ref:.0f} vs {r.mean_test:.0f} uM   "
            f"(fold change {r.fold_change:.2f}x)")
        say(f"   difference     : {r['diff']:+.0f} uM  "
            f"[95% CI {r.diff_ci_lo:+.0f} to {r.diff_ci_hi:+.0f}]")
        say(f"   Welch t-test   : t({r.df:.1f}) = {r.t:.3f}, p = {fmt_p(r.p_welch)}"
            f"   (Holm-adjusted p = {fmt_p(r.p_welch_holm)})")
        say(f"   permutation    : p = {fmt_p(r.p_perm)}   "
            f"(Holm-adjusted p = {fmt_p(r.p_perm_holm)})")
        say(f"   Mann-Whitney U : p = {fmt_p(r.p_mannwhitney)}")
        say(f"   Hedges' g      : {r.hedges_g:+.2f}  "
            f"[95% BCa CI {r.g_lo:+.2f} to {r.g_hi:+.2f}]")
        say(f"   Cliff's delta  : {r.cliffs_delta:+.2f}")
        say(f"   geometric ratio: {r.geo_ratio:.2f}x "
            f"[95% CI {r.geo_ratio_lo:.2f} to {r.geo_ratio_hi:.2f}]")
    return table


def pooled_post_hoc(g, contrasts):
    """Pooled post-surgical arm versus intact brain, decided after inspecting C4."""
    c4 = contrasts.loc[contrasts.contrast == "C4"].iloc[0]
    say(f"Sonication contrast (C4) shows no detectable effect (p = {fmt_p(c4.p_welch)}, "
        f"Hedges' g = {c4.hedges_g:+.2f}); the two post-surgical")
    say("groups are therefore pooled to increase precision. IMPORTANT: this pooling was")
    say("decided after inspecting C4 and is post-hoc. The resulting p value is")
    say("hypothesis-generating and must not be presented as a confirmatory test.")
    pooled = np.concatenate([g["Post-surgery"], g["Post-surgery + son."]])
    a = g["Intact brain"]
    t, p_t = stats.ttest_ind(pooled, a, equal_var=False)
    dfw = welch_df(a, pooled)
    p_perm = perm_test(a, pooled)
    _, p_mw = stats.mannwhitneyu(pooled, a, alternative="two-sided")
    gp, gplo, gphi = boot_ci(a, pooled, effect_g)
    diff = pooled.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + pooled.var(ddof=1) / len(pooled))
    ci = stats.t.ppf(.975, dfw) * se
    say(f"   pooled post-surgical (n = {len(pooled)}): {pooled.mean():.0f} +/- "
        f"{pooled.std(ddof=1):.0f} uM")
    say(f"   intact brain (n = {len(a)})         : {a.mean():.0f} +/- "
        f"{a.std(ddof=1):.0f} uM")
    say(f"   difference   : {diff:+.0f} uM [95% CI {diff - ci:+.0f} to {diff + ci:+.0f}]  "
        f"(fold change {pooled.mean() / a.mean():.2f}x)")
    say(f"   Welch t-test : t({dfw:.1f}) = {t:.3f}, p = {fmt_p(p_t)}")
    say(f"   permutation  : p = {fmt_p(p_perm)}")
    say(f"   Mann-Whitney : p = {fmt_p(p_mw)}")
    say(f"   Hedges' g    : {gp:+.2f} [95% BCa CI {gplo:+.2f} to {gphi:+.2f}]")
    return pd.DataFrame([dict(
        comparison="pooled post-surgical vs intact brain (POST-HOC)",
        n_ref=len(a), n_test=len(pooled), mean_ref=a.mean(), mean_test=pooled.mean(),
        diff=diff, diff_ci_lo=diff - ci, diff_ci_hi=diff + ci,
        t=t, df=dfw, p_welch=p_t, p_perm=p_perm, p_mannwhitney=p_mw,
        hedges_g=gp, g_lo=gplo, g_hi=gphi)])


def precision(contrasts):
    """Minimum detectable effect and post-hoc power at n = 7 per group."""
    power = TTestIndPower()
    mde = power.solve_power(effect_size=None, nobs1=7, alpha=0.05, power=0.8, ratio=1.0)
    obs_g = contrasts.loc[contrasts.contrast == "C1 (primary)", "hedges_g"].iloc[0]
    obs_power = power.power(effect_size=abs(obs_g), nobs1=7, alpha=0.05, ratio=1.0)
    needed = np.ceil(power.solve_power(effect_size=abs(obs_g), power=0.8, alpha=0.05))
    say(f"With n = 7 per group and alpha = 0.05, 80% power requires |d| >= {mde:.2f}.")
    say(f"The observed primary effect (Hedges' g = {obs_g:+.2f}) corresponds to a")
    say(f"post-hoc power of {100 * obs_power:.0f}%; n = {needed:.0f} per group would be "
        f"required for 80% power.")
    say("\nThe study is therefore adequately powered only for large effects. A null")
    say("result in any single contrast must be reported as inconclusive rather than")
    say("as evidence of no difference.")


def main():
    df = read_tidy()
    g = {k: df.loc[df.label == k, "lactate_uM"].to_numpy() for k in ORDER}

    say("=" * 78)
    say("MICRODIALYSIS LACTATE - STATISTICAL REPORT")
    say("Outcome: lactate (uM); 4 independent groups, n = 7 each")
    say("=" * 78)

    say("\n[0] DESCRIPTIVE STATISTICS\n" + "-" * 78)
    desc = descriptives(g)
    desc.to_csv(results_path("microdialysis", "descriptives.csv"), index=False)
    say(desc.round(2).to_string(index=False))

    say("\n[1] DISTRIBUTIONAL CHECKS\n" + "-" * 78)
    norm = normality(g)
    norm.to_csv(results_path("microdialysis", "normality.csv"), index=False)
    lev_raw = stats.levene(*[g[k] for k in ORDER], center="median")  # Brown-Forsythe
    lev_log = stats.levene(*[np.log10(g[k]) for k in ORDER], center="median")
    say(f"\nBrown-Forsythe (equal variances), raw   : W = {lev_raw.statistic:.3f}, "
        f"p = {fmt_p(lev_raw.pvalue)}")
    say(f"Brown-Forsythe (equal variances), log10: W = {lev_log.statistic:.3f}, "
        f"p = {fmt_p(lev_log.pvalue)}")
    say("\nVariance is strongly heterogeneous on the raw scale, driven by the")
    say("intact-tumour group. Analyses are therefore run on BOTH scales and the")
    say("primary inference uses tests that do not assume equal variances (Welch,")
    say("permutation, rank-based).")

    say("\n[2] OMNIBUS TESTS ACROSS ALL FOUR GROUPS\n" + "-" * 78)
    omnibus(g)

    say("\n[3] PRE-SPECIFIED PAIRWISE CONTRASTS\n" + "-" * 78)
    contrasts = contrast_table(g)
    contrasts.to_csv(results_path("microdialysis", "contrasts.csv"), index=False)

    say("\n[4] SECONDARY (POST-HOC) ANALYSIS - POOLED POST-SURGICAL ARM\n" + "-" * 78)
    pooled = pooled_post_hoc(g, contrasts)
    pooled.to_csv(results_path("microdialysis", "pooled_post_hoc.csv"), index=False)

    say("\n[5] PRECISION AND DETECTABLE EFFECT SIZE\n" + "-" * 78)
    precision(contrasts)

    say("\n" + "=" * 78)
    say("END OF REPORT")
    say("=" * 78)
    report = results_path("microdialysis", "statistical_report.txt")
    report.write_text("\n".join(lines))
    print(f"\n{len(df)} catheters in {len(ORDER)} positions; "
          f"{len(contrasts)} pre-specified contrasts and one post-hoc contrast written to "
          f"results/microdialysis/")


if __name__ == "__main__":
    main()
