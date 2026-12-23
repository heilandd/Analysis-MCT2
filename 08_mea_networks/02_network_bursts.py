"""Population rate, network-burst detection and the burst inventory of every analysis window.

Inputs:  data_path("mea_raw", "recordings.csv"); results_path("mea", "spikes", ...) from
         script 01.
Outputs: results_path("mea", ...) with population_rate_30s.csv, network_events.csv,
         network_events_by_phase.csv, burst_windows.csv and burst_inventory.csv; the last
         two define the windows and bursts that scripts 03-05 re-use.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

SAMPLE_RATE_HZ = 10000
BIN_S = 0.005                            # population-rate bin
SMOOTH_SIGMA_BINS = 1.0 / BIN_S / 4.0    # Gaussian smoothing, 1 s window
MOVING_BINS = int(100 / BIN_S)           # 100 s moving mean and standard deviation
THRESHOLD_SD = 2.0
MIN_ELECTRODES = 5
MAX_BURST_MS = 3000
ELECTRODE_PITCH_UM = 200.0
RATE_BIN_S = 30.0                        # bin of the population-rate time course
SETTLE_MIN = 1.0                         # discarded after each solution exchange
PHASES = ["Baseline", "Sham", "Lactate", "Picrotoxin", "TTX"]
EXCHANGES = ["Sham", "Lactate", "Picrotoxin"]
PHASE_BOUNDS = ["phase_start", "phase_sham", "phase_lactate", "phase_picrotoxin",
                "phase_ttx", "phase_end"]
EXCHANGE_BOUNDS = ["t_start", "t_sham", "t_lactate", "t_picrotoxin", "t_ttx", "t_end"]
NEXT_EXCHANGE = {"Sham": "t_lactate", "Lactate": "t_picrotoxin"}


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


def suprathreshold_epochs(times, duration):
    """Epochs in which the smoothed population rate exceeds the moving mean + 2 SD."""
    n_bins = int(duration / BIN_S) + 1
    pop = np.bincount((times / BIN_S).astype(int), minlength=n_bins).astype(np.float32)
    smooth = gaussian_filter1d(pop, sigma=SMOOTH_SIGMA_BINS)
    width = min(MOVING_BINS, n_bins)
    mean = uniform_filter1d(smooth, size=width)
    variance = uniform_filter1d(smooth ** 2, size=width) - mean ** 2
    sd = np.sqrt(np.maximum(variance, 0))
    above = smooth > (mean + THRESHOLD_SD * sd)
    edge = np.diff(above.astype(np.int8))
    starts = np.flatnonzero(edge == 1) + 1
    ends = np.flatnonzero(edge == -1) + 1
    if above[0]:
        starts = np.r_[0, starts]
    if above[-1]:
        ends = np.r_[ends, len(above)]
    return [(s * BIN_S, e * BIN_S) for s, e in zip(starts, ends)]


def network_bursts(times, chans, duration):
    """Network bursts of one window as (t0, t1, first spike, last spike + 1).

    The house protocol calls an epoch of 100-3000 ms a network burst; the 1 s smoothing
    makes epochs below 100 ms unreachable, so only the upper bound is applied here.
    """
    out = []
    for t0, t1 in suprathreshold_epochs(times, duration):
        lo, hi = np.searchsorted(times, [t0, t1])
        if hi - lo < 2 or len(np.unique(chans[lo:hi])) < MIN_ELECTRODES:
            continue
        if (t1 - t0) * 1000 > MAX_BURST_MS:
            continue
        out.append((t0, t1, int(lo), int(hi)))
    return out


def network_events(times, chans, duration):
    """Every epoch of a whole recording, classified as network burst or sustained period."""
    out = []
    for t0, t1 in suprathreshold_epochs(times, duration):
        lo, hi = np.searchsorted(times, [t0, t1])
        if hi - lo < 2:
            continue
        n_electrodes = len(np.unique(chans[lo:hi]))
        if n_electrodes < MIN_ELECTRODES:
            continue
        milliseconds = (t1 - t0) * 1000
        out.append(dict(t0_s=t0, t1_s=t1, duration_ms=milliseconds, n_spikes=int(hi - lo),
                        n_electrodes=n_electrodes,
                        event="burst" if milliseconds <= MAX_BURST_MS else "sustained"))
    return out


def analysis_windows(row):
    """Windows of one culture: end-of-phase, pre/post exchange and the two time courses."""
    bounds = [float(row[k]) for k in PHASE_BOUNDS]
    out = []
    for i, phase in enumerate(PHASES):
        # last 8 min of the phase, ending 18 s before the next exchange
        t1 = bounds[i + 1] - 0.3
        t0 = max(bounds[i] + SETTLE_MIN, t1 - 8.0)
        out.append((f"Phase {phase}", "phase", phase, t0, t1))
    for exchange in EXCHANGES:
        t = float(row[f"t_{exchange.lower()}"])
        out.append((f"{exchange} pre", "exchange_pre", exchange, t - 8.5, t - 0.5))
        out.append((f"{exchange} post", "exchange_post", exchange, t + 2.0, t + 10.0))
    for exchange, following in NEXT_EXCHANGE.items():
        t = float(row[f"t_{exchange.lower()}"])
        out.append((f"{exchange} timecourse", "timecourse", exchange,
                    t - 10.0, min(t + 20.0, float(row[following]))))
    return out


def phase_summary(events, times, row, culture, genotype):
    """Per-phase event inventory between the solution exchanges, after a 60 s settle."""
    bounds = [float(row[k]) for k in EXCHANGE_BOUNDS]
    rows = []
    for i, phase in enumerate(PHASES):
        start = bounds[i] + SETTLE_MIN
        stop = bounds[i + 1]
        minutes = stop - start
        lo, hi = np.searchsorted(times, [start * 60, stop * 60])
        n_spikes = int(hi - lo)
        selected = [e for e in events if start * 60 <= e["t0_s"] < stop * 60]
        bursts = [e for e in selected if e["event"] == "burst"]
        sustained = [e for e in selected if e["event"] == "sustained"]
        in_events = sum(e["n_spikes"] for e in selected)
        rows.append(dict(
            culture=culture, genotype=genotype, phase=phase, t0_min=start, t1_min=stop,
            duration_min=minutes, pop_rate_hz=n_spikes / (minutes * 60),
            bursts_per_min=len(bursts) / minutes, sustained_per_min=len(sustained) / minutes,
            mean_burst_ms=float(np.mean([e["duration_ms"] for e in bursts])) if bursts else np.nan,
            mean_spikes_per_burst=float(np.mean([e["n_spikes"] for e in bursts]))
            if bursts else np.nan,
            mean_electrodes_per_burst=float(np.mean([e["n_electrodes"] for e in bursts]))
            if bursts else np.nan,
            pct_spikes_in_events=100 * in_events / max(n_spikes, 1)))
    return rows


def main():
    recordings = pd.read_csv(data_path("mea_raw", "recordings.csv"))
    rate_rows, event_rows, phase_rows, window_rows, burst_rows = [], [], [], [], []
    for row in recordings.to_dict("records"):
        culture, genotype = row["culture"], row["genotype"]
        times, chans, labels, duration = load_spikes(culture)
        grid, _ = grid_electrodes(labels)
        grid_times, grid_chans = to_grid(times, chans, grid)

        # whole-recording event inventory, on every stored channel as in the house protocol
        events = network_events(times, chans, duration)
        for index, event in enumerate(events):
            event_rows.append(dict(culture=culture, genotype=genotype, event_index=index, **event))
        phase_rows += phase_summary(events, times, row, culture, genotype)

        # population rate of the grid electrodes, 30 s bins, time stamped at the bin centre
        edges = np.arange(0, duration + RATE_BIN_S, RATE_BIN_S)
        counts = np.histogram(grid_times, edges)[0] / RATE_BIN_S
        for centre, rate in zip(edges[:-1] / 60 + RATE_BIN_S / 120, counts):
            rate_rows.append(dict(culture=culture, genotype=genotype, minute=centre, rate_hz=rate))

        # per-window burst inventory used by scripts 03-05
        for window, kind, reference, t0, t1 in analysis_windows(row):
            inside = (grid_times >= t0 * 60) & (grid_times < t1 * 60)
            window_times = grid_times[inside] - t0 * 60
            window_chans = grid_chans[inside]
            seconds = (t1 - t0) * 60
            bursts = network_bursts(window_times, window_chans, seconds)
            window_rows.append(dict(
                culture=culture, genotype=genotype, window=window, kind=kind,
                reference=reference, t0_min=t0, t1_min=t1, duration_s=seconds,
                n_spikes=int(inside.sum()), n_bursts=len(bursts),
                n_electrodes_active=int(len(np.unique(window_chans)))))
            for index, (b0, b1, lo, hi) in enumerate(bursts):
                burst_rows.append(dict(
                    culture=culture, genotype=genotype, window=window, burst=index,
                    t0_s=b0, t1_s=b1, duration_ms=(b1 - b0) * 1000, n_spikes=int(hi - lo),
                    n_electrodes=int(len(np.unique(window_chans[lo:hi])))))
        print(f"{culture} ({genotype}): {len(events)} events over {duration / 60:.0f} min, "
              f"{len(grid)} grid electrodes", flush=True)

    tables = {
        "population_rate_30s.csv": pd.DataFrame(rate_rows),
        "network_events.csv": pd.DataFrame(event_rows),
        "network_events_by_phase.csv": pd.DataFrame(phase_rows),
        "burst_windows.csv": pd.DataFrame(window_rows),
        "burst_inventory.csv": pd.DataFrame(burst_rows),
    }
    for name, table in tables.items():
        table.to_csv(results_path("mea", name), index=False)
    phases = tables["network_events_by_phase.csv"]
    print(phases[["culture", "genotype", "phase", "pop_rate_hz", "bursts_per_min",
                  "sustained_per_min", "pct_spikes_in_events"]].round(2).to_string(index=False))
    print(f"{len(tables['burst_inventory.csv'])} bursts in "
          f"{len(tables['burst_windows.csv'])} analysis windows")


if __name__ == "__main__":
    main()
