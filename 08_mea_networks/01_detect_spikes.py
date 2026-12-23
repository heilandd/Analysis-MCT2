"""Detect spikes in every multi-electrode array recording with the house protocol.

Inputs:  data_path("mea_raw", "recordings.csv") and the raw recording files it lists
         (HDF5, Multi Channel Systems layout).
Outputs: results_path("mea", "spikes", "<culture>_spikes.npz") with spike sample index,
         channel, trough amplitude, the per-bin synchrony annotation, channel labels and
         the per-segment MAD.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

SAMPLE_RATE_HZ = 10000
STREAM = "Data/Recording_0/AnalogStream/Stream_0"
SEGMENT = 120 * SAMPLE_RATE_HZ           # the threshold is recomputed every 120 s
PAD = int(0.05 * SAMPLE_RATE_HZ)         # filter edge padding, discarded after filtering
SOS = butter(4, [150, 4500], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
THRESHOLD_MAD = -5.0                     # threshold in robust standard deviations
ALIGN = int(0.003 * SAMPLE_RATE_HZ)      # 3 ms window for the alignment to the trough
DEAD = int(0.001 * SAMPLE_RATE_HZ)       # 1 ms dead time after an accepted spike
SYNC_BIN = int(0.010 * SAMPLE_RATE_HZ)   # bin for the co-activity annotation


def culture_slug(culture):
    """File-name form of a culture identifier."""
    return str(culture).replace(" ", "_")


def _channel_spikes(trace, threshold):
    """Threshold crossings of one channel, aligned to the trough and dead-time filtered."""
    below = trace < threshold
    crossings = np.flatnonzero(below[1:] & ~below[:-1]) + 1
    kept = []
    last = -(10 ** 9)
    for i in crossings:
        if i - last < DEAD:
            continue
        stop = min(len(trace), i + ALIGN)
        peak = i + int(np.argmin(trace[i:stop]))
        if peak - last < DEAD:
            continue
        kept.append(peak)
        last = peak
    return np.array(kept, np.int64)


def _synchrony(times, chans):
    """Number of distinct electrodes active in the 10 ms bin of every spike."""
    bins = times // SYNC_BIN
    unique_bins, inverse = np.unique(bins, return_inverse=True)
    per_bin = np.zeros(len(unique_bins), np.int16)
    order = np.lexsort((chans, bins))
    sorted_bins = bins[order]
    sorted_chans = chans[order]
    first = np.ones(len(sorted_bins), bool)
    first[1:] = (sorted_bins[1:] != sorted_bins[:-1]) | (sorted_chans[1:] != sorted_chans[:-1])
    np.add.at(per_bin, np.searchsorted(unique_bins, sorted_bins[first]), 1)
    return per_bin[inverse].astype(np.int16)


def detect(path):
    """Spike times, channels, trough amplitudes and per-segment MAD of one recording."""
    times, chans, amps, mad_log = [], [], [], []
    with h5py.File(path, "r") as handle:
        stream = handle[STREAM]
        data = stream["ChannelData"]
        info = stream["InfoChannel"][:]
        labels = np.array([x.decode() if isinstance(x, bytes) else x for x in info["Label"]])
        # analogue-to-digital units to microvolts
        scale = float(info["ConversionFactor"][0]) * 10.0 ** int(info["Exponent"][0]) * 1e6
        n_channels, n_samples = data.shape
        for start in range(0, n_samples, SEGMENT):
            end = min(start + SEGMENT, n_samples)
            if end - start < SAMPLE_RATE_HZ:
                break
            lo = max(0, start - PAD)
            hi = min(n_samples, end + PAD)
            raw = data[:, lo:hi].astype(np.float32) * scale
            filtered = sosfiltfilt(SOS, raw, axis=1).astype(np.float32)
            offset = start - lo
            filtered = filtered[:, offset:offset + (end - start)]
            mad = np.median(np.abs(filtered), axis=1) / 0.6745
            thresholds = THRESHOLD_MAD * mad
            mad_log.append(mad)
            for channel in range(n_channels):
                trace = filtered[channel]
                threshold = thresholds[channel]
                if not np.isfinite(threshold) or threshold == 0:
                    continue
                peaks = _channel_spikes(trace, threshold)
                if peaks.size == 0:
                    continue
                times.append(peaks + start)
                chans.append(np.full(peaks.size, channel, np.int8))
                amps.append(-trace[peaks])          # trough depth, positive microvolts
    times = np.concatenate(times)
    chans = np.concatenate(chans)
    amps = np.concatenate(amps)
    order = np.argsort(times, kind="stable")
    times, chans, amps = times[order], chans[order], amps[order]
    # every spike is kept; artefactual synchrony is decided in the downstream scripts
    sync = _synchrony(times, chans)
    return dict(t=times.astype(np.int64), ch=chans, amp=amps.astype(np.float32), sync=sync,
                labels=labels, fs=SAMPLE_RATE_HZ, nsamples=n_samples,
                mad=np.array(mad_log, np.float32))


def main():
    recordings = pd.read_csv(data_path("mea_raw", "recordings.csv"))
    for row in recordings.itertuples(index=False):
        out = results_path("mea", "spikes", f"{culture_slug(row.culture)}_spikes.npz")
        result = detect(data_path("mea_raw", row.file))
        np.savez_compressed(out, **result)
        duration_min = result["nsamples"] / SAMPLE_RATE_HZ / 60
        print(f"{row.culture} ({row.genotype}): {len(result['t']):,} spikes over "
              f"{duration_min:.0f} min -> {out.name}")


if __name__ == "__main__":
    main()
