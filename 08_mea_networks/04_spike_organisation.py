"""How spikes are organised in time: burst membership, intervals, participation, recruitment.

Inputs:  data_path("mea_raw", "recordings.csv"); results_path("mea", "spikes", ...) from
         script 01; burst_windows.csv and burst_inventory.csv from script 02.
Outputs: results_path("mea", ...) with organisation_windows.csv, recruitment_bursts.csv,
         recruitment_quantiles.csv, participation_electrodes.csv, organisation_contrasts.csv
         and organisation_tests.csv.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

SAMPLE_RATE_HZ = 10000
ELECTRODE_PITCH_UM = 200.0
MIN_LATENCY_ELECTRODES = 5          # a burst enters the recruitment analysis with >= 5
LATE_MS = (50, 100)                 # late-recruitment cut-offs reported per burst
EXCHANGES = ["Sham", "Lactate"]
CONTRAST_KEYS = ["rate", "bursts_per_min", "frac_in_burst", "rate_outside", "rate_inside",
                 "ibi_median_s", "ibi_cv", "participation_mean",
                 "participation_frac_over50", "recruitment_spread_ms", "init_entropy"]


def culture_slug(culture):
    """File-name form of a culture identifier."""
    return str(culture).replace(" ", "_")


def load_spikes(culture):
    """Spike times in seconds, channel indices, channel labels and recording duration."""
    store = np.load(results_path("mea", "spikes", f"{culture_slug(culture)}_spikes.npz"),
                    allow_pickle=True)
    labels = [str(x) for x in store["labels"]]
    duration = float(store["nsamples"]) / SAMPLE_RATE_HZ
    return store["t"] / SAMPLE_RATE_HZ, store["ch"].astype(int), labels, duration


def grid_electrodes(labels):
    """Indices and positions of the grid electrodes; labels are two digits, 200 um pitch."""
    grid = [i for i, lab in enumerate(labels) if len(lab) == 2 and lab.isdigit()]
    pos = np.array([[int(labels[c][0]) * ELECTRODE_PITCH_UM,
                     (9 - int(labels[c][1])) * ELECTRODE_PITCH_UM] for c in grid])
    return grid, pos


def to_grid(times, chans, grid):
    """Spikes on the grid electrodes, with the channels renumbered 0..n-1."""
    index = {c: i for i, c in enumerate(grid)}
    keep = np.isin(chans, grid)
    return times[keep], np.array([index[c] for c in chans[keep]], int)


def window_spikes(times, chans, t0_min, t1_min):
    """Spikes of one window, with times relative to the window start."""
    inside = (times >= t0_min * 60) & (times < t1_min * 60)
    return times[inside] - t0_min * 60, chans[inside]


def first_latencies(times, chans, t0, t1, n_electrodes):
    """Latency in ms of each electrode's first spike relative to the burst onset."""
    lo, hi = np.searchsorted(times, [t0, t1])
    first = np.full(n_electrodes, np.nan)
    for time, electrode in zip(times[lo:hi], chans[lo:hi]):
        if np.isnan(first[electrode]):
            first[electrode] = time
    return (first - np.nanmin(first)) * 1000


def quantile(sorted_latencies, fraction):
    """Latency at which the given fraction of the participating electrodes has fired."""
    n = len(sorted_latencies)
    return sorted_latencies[min(int(np.ceil(fraction * n)) - 1, n - 1)]


def burst_latency_matrix(window_times, window_chans, bursts, n_electrodes):
    """Latency of every electrode in every burst of the window, bursts in rows."""
    matrix = np.full((len(bursts), n_electrodes), np.nan)
    for i, burst in enumerate(bursts.itertuples(index=False)):
        matrix[i] = first_latencies(window_times, window_chans, burst.t0_s, burst.t1_s,
                                    n_electrodes)
    return matrix


def initiation(matrix, n_electrodes):
    """Entropy and dominant site of the burst initiation distribution."""
    usable = [i for i in range(matrix.shape[0]) if np.isfinite(matrix[i]).any()]
    sites = np.array([int(np.nanargmin(matrix[i])) for i in usable], np.int64)
    counts = (np.bincount(sites, minlength=n_electrodes).astype(float)
              if sites.size else np.zeros(n_electrodes))
    shares = counts / max(counts.sum(), 1)
    positive = shares[shares > 0]
    entropy = (-(positive * np.log(positive)).sum() / np.log(n_electrodes)
               if positive.size else np.nan)
    dominant = int(np.argmax(counts)) if counts.sum() else -1
    return entropy, dominant, float(counts.max() / max(counts.sum(), 1))


def organisation(window_times, window_chans, bursts, window_row, n_electrodes):
    """Burst membership, intervals, participation and recruitment of a single window."""
    duration = float(window_row["duration_s"])
    in_burst = np.zeros(len(window_times), bool)
    burst_seconds = 0.0
    for burst in bursts.itertuples(index=False):
        lo, hi = np.searchsorted(window_times, [burst.t0_s, burst.t1_s])
        in_burst[lo:hi] = True
        burst_seconds += burst.t1_s - burst.t0_s
    n_bursts = len(bursts)
    summary = dict(
        n_spikes=len(window_times), n_bursts=n_bursts,
        bursts_per_min=n_bursts / (duration / 60), rate=len(window_times) / duration,
        frac_in_burst=in_burst.mean() if len(window_times) else np.nan,
        rate_outside=(~in_burst).sum() / max(duration - burst_seconds, 1e-9),
        rate_inside=in_burst.sum() / max(burst_seconds, 1e-9),
        burst_time_frac=burst_seconds / duration)
    onsets = bursts.t0_s.to_numpy()
    intervals = np.diff(onsets)
    summary.update(
        ibi_median_s=float(np.median(intervals)) if intervals.size else np.nan,
        ibi_cv=float(intervals.std() / intervals.mean()) if intervals.size > 1 else np.nan)

    matrix = burst_latency_matrix(window_times, window_chans, bursts, n_electrodes)
    participation = (np.mean(np.isfinite(matrix), axis=0) if n_bursts
                     else np.full(n_electrodes, np.nan))
    mean_latency = (np.nanmean(matrix, axis=0) if n_bursts
                    else np.full(n_electrodes, np.nan))
    spread = (np.nanmean(np.nanmax(matrix, axis=1) - np.nanmin(matrix, axis=1))
              if n_bursts else np.nan)
    entropy, dominant, dominant_share = (initiation(matrix, n_electrodes) if n_bursts
                                         else (np.nan, -1, np.nan))
    summary.update(
        participation_mean=float(np.nanmean(participation)) if n_bursts else np.nan,
        participation_sd=float(np.nanstd(participation)) if n_bursts else np.nan,
        participation_frac_over50=float((participation > 0.5).mean()) if n_bursts else np.nan,
        recruitment_spread_ms=float(spread) if np.isfinite(spread) else np.nan,
        init_entropy=entropy, dominant_init_electrode=dominant,
        dominant_init_fraction=dominant_share)

    per_burst = []
    for i, burst in enumerate(bursts.itertuples(index=False)):
        finite = np.isfinite(matrix[i])
        if finite.sum() < MIN_LATENCY_ELECTRODES:
            continue
        latencies = np.sort(matrix[i][finite])
        per_burst.append(dict(
            burst=int(burst.burst), t_onset_s=burst.t0_s, n_electrodes=int(finite.sum()),
            t10=quantile(latencies, 0.10), t50=quantile(latencies, 0.50),
            t90=quantile(latencies, 0.90),
            span=quantile(latencies, 0.90) - quantile(latencies, 0.10),
            spread=latencies[-1],
            **{f"late{ms}": float((latencies > ms).mean()) for ms in LATE_MS}))
    return summary, per_burst, participation, mean_latency


def main():
    recordings = pd.read_csv(data_path("mea_raw", "recordings.csv"))
    windows = pd.read_csv(results_path("mea", "burst_windows.csv", make=False))
    inventory = pd.read_csv(results_path("mea", "burst_inventory.csv", make=False))
    wanted = set(f"{e} {p}" for e in EXCHANGES for p in ("pre", "post"))
    summary_rows, burst_rows, electrode_rows = [], [], []
    for row in recordings.to_dict("records"):
        culture, genotype = row["culture"], row["genotype"]
        times, chans, labels, _ = load_spikes(culture)
        grid, positions = grid_electrodes(labels)
        grid_times, grid_chans = to_grid(times, chans, grid)
        n_electrodes = len(grid)
        selected = windows[(windows.culture == culture)
                           & ((windows.kind == "phase") | (windows.window.isin(wanted)))]
        for window_row in selected.to_dict("records"):
            window = window_row["window"]
            bursts = inventory[(inventory.culture == culture) & (inventory.window == window)]
            window_times, window_chans = window_spikes(grid_times, grid_chans,
                                                       float(window_row["t0_min"]),
                                                       float(window_row["t1_min"]))
            summary, per_burst, participation, mean_latency = organisation(
                window_times, window_chans, bursts, window_row, n_electrodes)
            dominant = summary["dominant_init_electrode"]
            summary["dominant_init_electrode"] = (labels[grid[dominant]] if dominant >= 0
                                                  else "")
            summary_rows.append(dict(culture=culture, genotype=genotype, window=window,
                                     kind=window_row["kind"], **summary))
            for entry in per_burst:
                burst_rows.append(dict(culture=culture, genotype=genotype, window=window,
                                       **entry))
            for electrode in range(n_electrodes):
                electrode_rows.append(dict(
                    culture=culture, genotype=genotype, window=window, electrode=electrode,
                    label=labels[grid[electrode]], x_um=positions[electrode, 0],
                    y_um=positions[electrode, 1],
                    participation=participation[electrode],
                    mean_latency_ms=mean_latency[electrode]))
        print(f"{culture} ({genotype}): {len(selected)} windows", flush=True)

    summaries = pd.DataFrame(summary_rows)
    per_burst_table = pd.DataFrame(burst_rows)
    electrodes = pd.DataFrame(electrode_rows)
    quantiles = (per_burst_table
                 .groupby(["culture", "genotype", "window"], as_index=False)
                 .agg(n_bursts=("t50", "size"), t10=("t10", "median"), t50=("t50", "median"),
                      t90=("t90", "median"), span=("span", "median"),
                      spread=("spread", "median"), late50=("late50", "mean"),
                      late100=("late100", "mean"), n_electrodes=("n_electrodes", "mean")))
    summaries.to_csv(results_path("mea", "organisation_windows.csv"), index=False)
    per_burst_table.to_csv(results_path("mea", "recruitment_bursts.csv"), index=False)
    quantiles.to_csv(results_path("mea", "recruitment_quantiles.csv"), index=False)
    electrodes.to_csv(results_path("mea", "participation_electrodes.csv"), index=False)

    # post/pre ratios of every organisation measure, within culture
    contrasts = []
    for exchange in EXCHANGES:
        for culture in summaries.culture.unique():
            pre = summaries[(summaries.culture == culture)
                            & (summaries.window == f"{exchange} pre")].iloc[0]
            post = summaries[(summaries.culture == culture)
                             & (summaries.window == f"{exchange} post")].iloc[0]
            entry = dict(culture=culture, genotype=pre.genotype, exchange=exchange)
            for key in CONTRAST_KEYS:
                if pd.isna(pre[key]) or pd.isna(post[key]):
                    continue
                entry[f"pre_{key}"] = pre[key]
                entry[f"post_{key}"] = post[key]
                entry[f"ratio_{key}"] = post[key] / pre[key] if pre[key] else np.nan
                entry[f"diff_{key}"] = post[key] - pre[key]
            contrasts.append(entry)
    pd.DataFrame(contrasts).to_csv(results_path("mea", "organisation_contrasts.csv"),
                                   index=False)

    # descriptive tests: participation within a culture, recruitment span between genotypes
    tests = []
    for culture in electrodes.culture.unique():
        pre = electrodes[(electrodes.culture == culture)
                         & (electrodes.window == "Lactate pre")].participation.to_numpy()
        post = electrodes[(electrodes.culture == culture)
                          & (electrodes.window == "Lactate post")].participation.to_numpy()
        if len(pre) == len(post) and np.isfinite(pre).all() and np.isfinite(post).all():
            tests.append(dict(
                test="participation, lactate pre vs post (Wilcoxon on electrodes)",
                group=culture, n=len(pre), value_a=float(pre.mean()),
                value_b=float(post.mean()), n_up=int((post > pre).sum()),
                p=float(wilcoxon(pre, post).pvalue)))
    genotypes = sorted(per_burst_table.genotype.unique())
    if len(genotypes) == 2:
        for window in sorted(per_burst_table[per_burst_table.window.str.startswith("Phase")]
                             .window.unique()):
            subset = per_burst_table[per_burst_table.window == window]
            a = subset[subset.genotype == genotypes[0]].span
            b = subset[subset.genotype == genotypes[1]].span
            if len(a) > 3 and len(b) > 3:
                tests.append(dict(
                    test="per-burst T90-T10 between genotypes (Mann-Whitney on bursts)",
                    group=window, n=len(a) + len(b), value_a=float(a.median()),
                    value_b=float(b.median()), n_up=np.nan,
                    p=float(mannwhitneyu(a, b).pvalue)))
    pd.DataFrame(tests).to_csv(results_path("mea", "organisation_tests.csv"), index=False)

    print(summaries[["culture", "window", "frac_in_burst", "rate_outside", "ibi_median_s",
                     "ibi_cv", "participation_mean", "init_entropy"]].round(3)
          .to_string(index=False))
    print(quantiles.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
