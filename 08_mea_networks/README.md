# Multi-electrode array networks

Primary cortical cultures of control and MCT2 knock-out mice on 60-electrode arrays (200 um pitch,
10 kHz), recorded through a protocol of solution exchanges (sham, lactate, picrotoxin, TTX). Run the
scripts in order from the repository root; scripts 03-05 re-use the windows and the burst inventory
that script 02 wrote to `results/mea/`.

1. `01_detect_spikes.py` - band-pass 150-4500 Hz (Butterworth, 4th order), per-channel threshold
   -5 x MAD recomputed every 120 s, crossings aligned to the trough within 3 ms, 1 ms dead time;
   one `spikes/<culture>_spikes.npz` per culture, with the 10 ms co-activity annotation per spike.
2. `02_network_bursts.py` - population rate in 5 ms bins, 1 s Gaussian smoothing, threshold at the
   100 s moving mean + 2 SD, >= 2 spikes and >= 5 participating electrodes; epochs up to 3000 ms
   are network bursts, longer ones sustained periods (the 1 s smoothing kernel puts the effective
   lower bound of a detectable epoch at about 100 ms, so no lower bound is applied in code).
   Writes the whole-recording event list (on every stored channel, as in the house protocol),
   the per-phase inventory, the 30 s population rate, and
   `burst_windows.csv` / `burst_inventory.csv` (grid electrodes only) for scripts 03-05.
3. `03_lactate_contrasts.py` - the 8 min before against 2-10 min after each exchange: firing rate,
   burst rate, spikes and electrodes per burst, burst duration, recruitment span and the phi
   coupling on 100 ms binary trains, as per-culture post/pre ratios; plus the burst rate in 2 min
   bins around the sham and the lactate exchange, relative to the 8 min before.
4. `04_spike_organisation.py` - fraction of spikes inside bursts, rate outside bursts, inter-burst
   interval and its CV, electrode participation, initiation entropy, and per burst T10/T50/T90,
   T90-T10 and the fraction of electrodes recruited later than 100 ms, per window and phase.
5. `05_functional_connectivity.py` - spike time tiling coefficient (dt = 10 ms on 1 ms bins) per
   pair, thresholded against 50 circular-shift surrogates (z > 3), weighted degree, modularity and
   global efficiency on that graph and on a fixed-density graph (strongest 10 % of pairs), and the
   coefficient inside versus outside network bursts.

Recording table `mea_raw/recordings.csv`, one row per culture: `culture` (identifier, also the stem
of the spike file), `genotype`, `file` (recording file relative to `mea_raw`), the solution-exchange
times in minutes `t_start`, `t_sham`, `t_lactate`, `t_picrotoxin`, `t_ttx`, `t_end`, and the phase
boundaries `phase_start` ... `phase_end` of the end-of-phase windows (read off the recordings, up to
0.5 min from the exchange times).

Config keys (`config/paths.yaml`): `mea_raw`. Outputs: `results/mea/`.
