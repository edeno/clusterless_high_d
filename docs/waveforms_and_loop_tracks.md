# Waveform features, overlap tests and loop tracks

Tools for recordings that do not come through Spyglass, written for Neuropixels data and
used with the likelihood-comparison harness (`clusterless_high_d.comparison`).

| Need | Where |
|---|---|
| Detect spikes on a whole shank, keep simultaneous distant spikes, cut clips | `waveforms/detection.py` |
| Space-time noise when some contact is always spiking | `waveforms/noise.py` |
| PCA of noise-whitened clips, any clip length or number of components | `waveforms/features.py`, `scripts/build_pca_features.py` |
| Add overlapping spikes to recorded clips | `waveforms/overlap.py`, `scripts/add_overlap.py` |
| Decode a track whose ends are the same place, error the short way round | `comparison/loop.py`, `scripts/decode_loop.py` |
| Simulate a session with known place fields and recorded waveforms | `simulation.py`, `scripts/simulate_loop_session.py` |

Recordings are registered in `configs/comparison_datasets.yaml`. A loop needs
`position_interpolation: nearest`: linear interpolation across a lap jump invents
positions the animal never visited.

## Example

    python scripts/build_pca_features.py npI3_20190421_vr 2 pca16_f2.npz \
        --clips '<data>/clips/clips_thr60_s{i}_sg{sort_group}.npy' --clip-noise <data>/noise/noise60.npz
    python scripts/decode_loop.py npI3_20190421_vr 2 \
        'probe:64:nogeom:full:none:100@noise_covariances=measured,log_rate_smoothness_length=10.0' \
        pca16_f2.json --features pca16_f2.npz

Features are fitted on one fold's training spikes, and the file records which. Scoring
them on any other fold is refused.

## `non_local_detector` version

`pyproject.toml` pins commit `9eaf0c42`, the first pin with `log_rate_smoothness_length`
(the 10 cm place-map prior) and the electrode rates the count/identity split needs.
Harness results from before this pin were made with commit `95479de3` and may not
reproduce exactly; every result records the version it used.

## Reading the results

- Distance from the animal is a check, not the truth: theta sequences and replay are real
  departures from it. Rank likelihoods on held-out shanks.
- `full` is the decoder's error. `identity` leaves out the total spike count and only
  shows where a difference comes from.
- Spikes added by `add_spikes_to_clips` come at random times and carry no position
  information. Overlapping spikes of a real recording do.
- The simulation has no sequences; cells fire at the animal's position only.
