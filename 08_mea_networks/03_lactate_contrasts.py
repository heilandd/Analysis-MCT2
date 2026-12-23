"""Response to each solution exchange: the 8 min before against 2-10 min after, per culture.

Inputs:  data_path("mea_raw", "recordings.csv"); results_path("mea", "spikes", ...) from
         script 01; burst_windows.csv and burst_inventory.csv from script 02.
Outputs: results_path("mea", ...) with lactate_contrasts.csv (pre, post and post/pre ratios
         of every measure), lactate_coupling_electrodes.csv (electrode-wise coupling before
         and after lactate) and lactate_burst_timecourse.csv (burst rate in 2 min bins).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SAMPLE_RATE_HZ = 10000
BIN_S = 0.005                      # population-rate bin of the burst detector
COUPLING_BIN_S = 0.1               # binary trains for the phi coupling
ELECTRODE_PITCH_UM = 200.0
MIN_SPIKES = 20                    # a window with fewer spikes is reported as silent
MIN_LATENCY_ELECTRODES = 2         # recruitment span needs more than two electrodes
EXCHANGES = ["Sham", "Lactate", "Picrotoxin"]
MEASURES = ["rate", "bursts_per_min", "spikes_per_burst", "electrodes_per_burst",
            "burst_ms", "recruit_ms", "coupling", "active_electrodes"]
TIMECOURSE_BIN_MIN = 2.0
TIMECOURSE_MIN_REFERENCE = 0.25    # floor of the pre-exchange burst rate, bursts per min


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


def coupling_phi(times, chans, n_electrodes, duration):
    """Phi coupling of every electrode to all others, on 100 ms binary trains.

    Phi is the Pearson correlation of the binary trains, which normalises co-activity for
    the firing rate of both electrodes; the population rate changes severalfold between
    phases, so unnormalised co-activity would not be comparable.
    """
    n_bins = int(duration / COUPLING_BIN_S)
    occupancy = np.zeros((n_electrodes, n_bins), bool)
    if n_bins > 10:
        bins = np.clip((times / COUPLING_BIN_S).astype(int), 0, n_bins - 1)
        occupancy[chans, bins] = True
    active = occupancy.sum(1).astype(float)
    co_active = occupancy.astype(np.float32) @ occupancy.astype(np.float32).T
    numerator = co_active * n_bins - np.outer(active, active)
    denominator = np.sqrt(np.outer(active, active)
                          * np.outer(n_bins - active, n_bins - active))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.where(denominator > 0, numerator / denominator, 0.0)
    np.fill_diagonal(phi, 0)
    per_electrode = np.nan_to_num(phi).sum(1) / (n_electrodes - 1)
    return per_electrode, int((occupancy.sum(1) > 0).sum())


def window_metrics(times, chans, n_electrodes, window_row, bursts):
    """Firing rate, burst statistics, recruitment span and coupling of one window."""
    duration = float(window_row["duration_s"])
    window_times, window_chans = window_spikes(times, chans, float(window_row["t0_min"]),
                                              float(window_row["t1_min"]))
    measures = dict(rate=len(window_times) / duration)
    if len(window_times) < MIN_SPIKES or int(duration / BIN_S) < 10:
        measures.update(bursts_per_min=0.0, spikes_per_burst=np.nan,
                        electrodes_per_burst=np.nan, burst_ms=np.nan, recruit_ms=np.nan,
                        coupling=np.nan, active_electrodes=0)
        return measures, None
    spans = []
    for burst in bursts.itertuples(index=False):
        latencies = first_latencies(window_times, window_chans, burst.t0_s, burst.t1_s,
                                    n_electrodes)
        if np.isfinite(latencies).sum() > MIN_LATENCY_ELECTRODES:
            spans.append(np.nanmax(latencies))
    per_electrode, active = coupling_phi(window_times, window_chans, n_electrodes, duration)
    measures.update(
        bursts_per_min=len(bursts) / (duration / 60),
        spikes_per_burst=float(bursts.n_spikes.mean()) if len(bursts) else np.nan,
        electrodes_per_burst=float(bursts.n_electrodes.mean()) if len(bursts) else np.nan,
        burst_ms=float(bursts.duration_ms.mean()) if len(bursts) else np.nan,
        recruit_ms=float(np.mean(spans)) if spans else np.nan,
        coupling=float(np.mean(per_electrode)), active_electrodes=active)
    return measures, per_electrode


def timecourse(window_row, bursts):
    """Network-burst rate in 2 min bins around an exchange, relative to the 8 min before."""
    exchange_min = float(window_row["t0_min"]) + 10.0
    stop = float(window_row["t1_min"]) - exchange_min
    onsets = bursts.t0_s.to_numpy() / 60 - 10.0 if len(bursts) else np.array([])
    reference = ((onsets >= -8) & (onsets < 0)).sum() / 8.0
    reference = max(reference, TIMECOURSE_MIN_REFERENCE)
    rows = []
    for start in np.arange(-10, int(np.floor(stop)) - 1, TIMECOURSE_BIN_MIN):
        count = ((onsets >= start) & (onsets < start + TIMECOURSE_BIN_MIN)).sum()
        rate = count / TIMECOURSE_BIN_MIN
        rows.append(dict(minute=start + TIMECOURSE_BIN_MIN / 2, bursts_per_min=rate,
                         relative=rate / reference, reference=reference))
    return rows


def separation(values_a, values_b):
    """Whether two sets of per-culture values are completely separated."""
    if not len(values_a) or not len(values_b):
        return "n/a"
    if not (np.isfinite(values_a).all() and np.isfinite(values_b).all()):
        return "n/a"
    if min(values_a) > max(values_b) or min(values_b) > max(values_a):
        return "complete"
    return "overlap"


def main():
    recordings = pd.read_csv(data_path("mea_raw", "recordings.csv"))
    windows = pd.read_csv(results_path("mea", "burst_windows.csv", make=False))
    inventory = pd.read_csv(results_path("mea", "burst_inventory.csv", make=False))
    contrasts, electrode_rows, course_rows = [], [], []
    for row in recordings.to_dict("records"):
        culture, genotype = row["culture"], row["genotype"]
        times, chans, labels, _ = load_spikes(culture)
        grid, _ = grid_electrodes(labels)
        grid_times, grid_chans = to_grid(times, chans, grid)
        n_electrodes = len(grid)
        for exchange in EXCHANGES:
            contrast = dict(culture=culture, genotype=genotype, exchange=exchange)
            per_electrode = {}
            for phase in ("pre", "post"):
                window = f"{exchange} {phase}"
                window_row = windows[(windows.culture == culture)
                                     & (windows.window == window)].iloc[0]
                bursts = inventory[(inventory.culture == culture)
                                   & (inventory.window == window)]
                measures, electrodes = window_metrics(grid_times, grid_chans, n_electrodes,
                                                      window_row, bursts)
                per_electrode[phase] = electrodes
                for key, value in measures.items():
                    contrast[f"{phase}_{key}"] = value
            for key in MEASURES:
                pre, post = contrast[f"pre_{key}"], contrast[f"post_{key}"]
                usable = pre not in (0,) and np.isfinite(pre) and np.isfinite(post)
                contrast[f"ratio_{key}"] = post / pre if usable else np.nan
            contrasts.append(contrast)
            # electrode-wise coupling before and after lactate, paired within the culture
            if exchange == "Lactate" and all(v is not None for v in per_electrode.values()):
                pre, post = per_electrode["pre"], per_electrode["post"]
                electrode_rows.append(dict(
                    culture=culture, genotype=genotype, n_electrodes=len(pre),
                    median_pre=float(np.median(pre)), median_post=float(np.median(post)),
                    pct_change=100 * (np.median(post) - np.median(pre)) / np.median(pre),
                    fraction_up=float(np.mean(post > pre)),
                    p=float(wilcoxon(pre, post).pvalue)))
        for exchange in ("Sham", "Lactate"):
            window = f"{exchange} timecourse"
            window_row = windows[(windows.culture == culture)
                                 & (windows.window == window)].iloc[0]
            bursts = inventory[(inventory.culture == culture) & (inventory.window == window)]
            for entry in timecourse(window_row, bursts):
                course_rows.append(dict(culture=culture, genotype=genotype,
                                        exchange=exchange, **entry))

    table = pd.DataFrame(contrasts)
    table.to_csv(results_path("mea", "lactate_contrasts.csv"), index=False)
    pd.DataFrame(electrode_rows).to_csv(
        results_path("mea", "lactate_coupling_electrodes.csv"), index=False)
    pd.DataFrame(course_rows).to_csv(
        results_path("mea", "lactate_burst_timecourse.csv"), index=False)

    print("post/pre ratios per exchange")
    ratio_columns = [f"ratio_{m}" for m in MEASURES]
    print(table[["culture", "genotype", "exchange"] + ratio_columns].round(2)
          .to_string(index=False))
    print("\nseparation between genotypes, sham as the reference for lactate")
    genotypes = sorted(table.genotype.unique())
    for measure in MEASURES:
        for exchange in ("Sham", "Lactate"):
            subset = table[table.exchange == exchange]
            groups = [subset[subset.genotype == g][f"ratio_{measure}"].to_numpy()
                      for g in genotypes]
            if len(groups) != 2:
                continue
            shown = " / ".join(f"{g}: " + ", ".join(f"{v:.2f}" for v in values)
                               for g, values in zip(genotypes, groups))
            print(f"  {measure:22s} {exchange:11s} {shown}  -> "
                  f"{separation(groups[0], groups[1])}")


if __name__ == "__main__":
    main()
