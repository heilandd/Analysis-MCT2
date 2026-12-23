"""Functional connectivity of the electrode network from the spike time tiling coefficient.

Inputs:  data_path("mea_raw", "recordings.csv"); results_path("mea", "spikes", ...) from
         script 01; burst_windows.csv and burst_inventory.csv from script 02.
Outputs: results_path("mea", ...) with connectivity_windows.csv, connectivity_degree.csv,
         connectivity_contrasts.csv and connectivity_matrices.npz.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import networkx as nx
import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 10000
ELECTRODE_PITCH_UM = 200.0
STTC_DT_S = 0.010                  # tiling window of the coefficient
STTC_RESOLUTION_S = 0.001          # bin width the spike trains are tiled on
N_SURROGATES = 50                  # circular shifts per electrode
Z_THRESHOLD = 3.0                  # an edge is kept above this surrogate z score
FIXED_DENSITY = 0.10               # density-matched graph: strongest 10 % of pairs
MIN_SPIKES = 100                   # a window needs more spikes than this
EXCHANGES = ["Sham", "Lactate"]
GRAPH_KEYS = ["mean_degree", "density", "modularity", "n_modules", "global_efficiency"]
CONTRAST_KEYS = (["sttc_mean_all"] + [f"sttc_{k}" for k in GRAPH_KEYS]
                 + ["fixed10_mean_degree", "fixed10_modularity", "fixed10_global_efficiency",
                    "sttc_inside_mean", "sttc_outside_mean"])
RNG = np.random.default_rng(0)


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


def sttc_matrix(times, chans, n_electrodes, duration):
    """Spike time tiling coefficient of every electrode pair (Cutts and Eglen, 2014)."""
    n_bins = int(duration / STTC_RESOLUTION_S) + 1
    half = int(round(STTC_DT_S / STTC_RESOLUTION_S))
    spike_bins = [np.unique((times[chans == i] / STTC_RESOLUTION_S).astype(int))
                  for i in range(n_electrodes)]
    tiled_fraction = np.zeros(n_electrodes)
    masks = []
    for i in range(n_electrodes):
        mask = np.zeros(n_bins + 2 * half + 1, bool)
        for shift in range(-half, half + 1):
            mask[spike_bins[i] + half + shift] = True
        masks.append(mask)
        tiled_fraction[i] = mask[half:half + n_bins].mean()
    # fraction of the spikes of i that fall within dt of a spike of j
    proportion = np.zeros((n_electrodes, n_electrodes))
    for i in range(n_electrodes):
        if len(spike_bins[i]) == 0:
            continue
        for j in range(n_electrodes):
            if j == i or len(spike_bins[j]) == 0:
                continue
            proportion[i, j] = masks[j][spike_bins[i] + half].mean()
    coefficient = np.zeros((n_electrodes, n_electrodes))
    for i in range(n_electrodes):
        for j in range(i + 1, n_electrodes):
            if len(spike_bins[i]) == 0 or len(spike_bins[j]) == 0:
                continue
            pij, pji = proportion[i, j], proportion[j, i]
            ti, tj = tiled_fraction[i], tiled_fraction[j]
            forward = (pij - tj) / (1 - pij * tj) if pij * tj < 1 else 0
            backward = (pji - ti) / (1 - pji * ti) if pji * ti < 1 else 0
            coefficient[i, j] = coefficient[j, i] = 0.5 * (forward + backward)
    return coefficient


def sttc_thresholded(times, chans, n_electrodes, duration):
    """Observed coefficients, their surrogate z scores and the thresholded weight matrix."""
    observed = sttc_matrix(times, chans, n_electrodes, duration)
    surrogates = np.zeros((N_SURROGATES, n_electrodes, n_electrodes))
    for k in range(N_SURROGATES):
        shifted = times.copy()
        for i in range(n_electrodes):
            on_electrode = chans == i
            if on_electrode.sum() == 0:
                continue
            shifted[on_electrode] = (times[on_electrode] + RNG.uniform(0, duration)) % duration
        order = np.argsort(shifted, kind="stable")
        surrogates[k] = sttc_matrix(shifted[order], chans[order], n_electrodes, duration)
    mean = surrogates.mean(0)
    sd = surrogates.std(0) + 1e-6
    z_scores = (observed - mean) / sd
    weights = np.where(z_scores > Z_THRESHOLD, observed, 0.0)
    np.fill_diagonal(weights, 0)
    return observed, weights, z_scores


def fixed_density_graph(coefficient, n_electrodes):
    """Weight matrix keeping only the strongest pairs, so that density is matched."""
    upper = np.triu_indices(n_electrodes, 1)
    values = coefficient[upper]
    k = int(FIXED_DENSITY * len(values))
    threshold = np.sort(values)[-k]
    weights = np.where(coefficient >= threshold, coefficient, 0.0)
    weights = np.triu(weights, 1)
    return weights + weights.T


def graph_metrics(weights, n_electrodes):
    """Weighted degree, density, modularity and global efficiency of a weight matrix."""
    graph = nx.from_numpy_array(weights)
    metrics = dict(mean_degree=float(weights.sum(1).mean()),
                   density=float((weights > 0).sum() / (n_electrodes * (n_electrodes - 1))))
    try:
        communities = nx.community.greedy_modularity_communities(graph, weight="weight")
        metrics["modularity"] = float(nx.community.modularity(graph, communities,
                                                              weight="weight"))
        metrics["n_modules"] = len(communities)
    except Exception:
        metrics["modularity"] = np.nan
        metrics["n_modules"] = np.nan
    metrics["global_efficiency"] = float(nx.global_efficiency(graph))
    return metrics


def connectivity(window_times, window_chans, bursts, duration, n_electrodes):
    """Connectivity of one window, overall and split into inside and outside bursts."""
    in_burst = np.zeros(len(window_times), bool)
    for burst in bursts.itertuples(index=False):
        lo, hi = np.searchsorted(window_times, [burst.t0_s, burst.t1_s])
        in_burst[lo:hi] = True
    observed, weights, z_scores = sttc_thresholded(window_times, window_chans, n_electrodes,
                                                   duration)
    upper = np.triu_indices(n_electrodes, 1)
    measures = {f"sttc_{k}": v for k, v in graph_metrics(weights, n_electrodes).items()}
    measures["sttc_mean_all"] = float(observed[upper].mean())
    fixed = fixed_density_graph(observed, n_electrodes)
    fixed_metrics = graph_metrics(fixed, n_electrodes)
    measures.update({f"fixed10_{k}": v for k, v in fixed_metrics.items()
                     if k in ("mean_degree", "modularity", "global_efficiency")})
    # inside against outside bursts, raw coefficients over the same window duration
    if in_burst.sum() > MIN_SPIKES and (~in_burst).sum() > MIN_SPIKES:
        inside = sttc_matrix(window_times[in_burst], window_chans[in_burst], n_electrodes,
                             duration)
        outside = sttc_matrix(window_times[~in_burst], window_chans[~in_burst], n_electrodes,
                              duration)
        measures["sttc_inside_mean"] = float(inside[upper].mean())
        measures["sttc_outside_mean"] = float(outside[upper].mean())
    matrices = dict(sttc=observed, weights=weights, z=z_scores, fixed=fixed)
    return measures, matrices


def main():
    recordings = pd.read_csv(data_path("mea_raw", "recordings.csv"))
    windows = pd.read_csv(results_path("mea", "burst_windows.csv", make=False))
    inventory = pd.read_csv(results_path("mea", "burst_inventory.csv", make=False))
    wanted = [f"{e} {p}" for e in EXCHANGES for p in ("pre", "post")]
    summary_rows, degree_rows, stored = [], [], {}
    for row in recordings.to_dict("records"):
        culture, genotype = row["culture"], row["genotype"]
        times, chans, labels, _ = load_spikes(culture)
        grid, positions = grid_electrodes(labels)
        grid_times, grid_chans = to_grid(times, chans, grid)
        n_electrodes = len(grid)
        for window in wanted:
            window_row = windows[(windows.culture == culture)
                                 & (windows.window == window)].iloc[0]
            bursts = inventory[(inventory.culture == culture) & (inventory.window == window)]
            duration = float(window_row["duration_s"])
            window_times, window_chans = window_spikes(grid_times, grid_chans,
                                                       float(window_row["t0_min"]),
                                                       float(window_row["t1_min"]))
            if len(window_times) <= MIN_SPIKES:
                print(f"{culture} {window}: too few spikes", flush=True)
                continue
            measures, matrices = connectivity(window_times, window_chans, bursts, duration,
                                              n_electrodes)
            summary_rows.append(dict(culture=culture, genotype=genotype, window=window,
                                     n_spikes=len(window_times), n_bursts=len(bursts),
                                     **measures))
            key = f"{culture_slug(culture)}__{window.replace(' ', '_')}"
            for name, matrix in matrices.items():
                stored[f"{key}__{name}"] = matrix.astype(np.float32)
            for electrode in range(n_electrodes):
                degree_rows.append(dict(
                    culture=culture, genotype=genotype, window=window, electrode=electrode,
                    label=labels[grid[electrode]], x_um=positions[electrode, 0],
                    y_um=positions[electrode, 1],
                    weighted_degree=float(matrices["weights"][electrode].sum()),
                    weighted_degree_fixed10=float(matrices["fixed"][electrode].sum()),
                    sttc_mean=float(matrices["sttc"][electrode].sum()
                                    / (n_electrodes - 1))))
            print(f"{culture} {window}: mean STTC {measures['sttc_mean_all']:.4f}, "
                  f"density {measures['sttc_density']:.3f}", flush=True)

    summaries = pd.DataFrame(summary_rows)
    summaries.to_csv(results_path("mea", "connectivity_windows.csv"), index=False)
    pd.DataFrame(degree_rows).to_csv(results_path("mea", "connectivity_degree.csv"),
                                     index=False)
    np.savez_compressed(results_path("mea", "connectivity_matrices.npz"), **stored)

    contrasts = []
    for exchange in EXCHANGES:
        for culture in summaries.culture.unique():
            pre = summaries[(summaries.culture == culture)
                            & (summaries.window == f"{exchange} pre")]
            post = summaries[(summaries.culture == culture)
                             & (summaries.window == f"{exchange} post")]
            if pre.empty or post.empty:
                continue
            pre, post = pre.iloc[0], post.iloc[0]
            entry = dict(culture=culture, genotype=pre.genotype, exchange=exchange)
            for key in CONTRAST_KEYS:
                if key not in pre or pd.isna(pre[key]) or pd.isna(post[key]):
                    continue
                entry[f"pre_{key}"] = pre[key]
                entry[f"post_{key}"] = post[key]
                entry[f"ratio_{key}"] = post[key] / pre[key] if pre[key] else np.nan
                entry[f"diff_{key}"] = post[key] - pre[key]
            contrasts.append(entry)
    pd.DataFrame(contrasts).to_csv(results_path("mea", "connectivity_contrasts.csv"),
                                   index=False)
    print(summaries[["culture", "window", "sttc_mean_all", "sttc_mean_degree",
                     "sttc_density", "sttc_modularity", "sttc_global_efficiency",
                     "fixed10_modularity", "fixed10_global_efficiency"]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    main()
