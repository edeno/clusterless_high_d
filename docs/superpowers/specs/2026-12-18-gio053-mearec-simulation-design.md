# A MEArec copy of gio053: why Neuropixels clusterless decoding loses information

Date: 2026-12-18. Home: `clusterless_high_d`, branch `waveform-features-and-overlap`
(worktree `/cumulus/edeno/clusterless_high_d-waveforms`, start at `docs/waveforms_and_loop_tracks.md`).

## Why

On gio053 (DANDI 000053, mouse npI3, 2019-04-21; Neuropixels 1.0, medial entorhinal cortex, head-fixed,
400 cm virtual linear track that teleports 400 → 0 cm), clusterless decoding is worse than decoding the
398 sorted units, and several things about it are unexplained. Real-data numbers, median cm, folds 2/3,
640 Gaussians unless noted (sources: `/cumulus/edeno/lowocc/benchmark/public/shank/` logs and README;
`.claude/docs/handoffs/2026-12-18/week-2026-12-16-to-18.md` on the non_local_detector branch
`docs/clusterless-benchmark-findings`):

| Observation | Number |
|---|---|
| Sorted units, full likelihood | 5.4–5.5 cm; tempered ×0.1 gives 3.5 cm |
| Clusterless, whole shank, amplitudes | 9.4 / 12.9 cm (32-contact blocks 9.9 / 14.1) |
| Clusterless, all contacts, no neighbourhood | 73–84 cm; 260 µm support + distant amplitudes zeroed 11 / 17 |
| Clusterless, ≥ 80 µV only | 7.5 → 6.0 cm |
| Bottom 1 mm dropped | 7.5 / 7.8 → 6.4 / 6.4 cm; it holds ~30% of spikes and almost no information |
| pca16 of whitened clips vs amplitudes | 39.6 / 56.5 vs 12.5 / 19.6 cm; 32–160 components do not help |
| Clips containing another spike | 65% |
| Hash (detections matched to no sorted unit) | ~20% of position information; hurts at 60–80 µV |
| Best evidence weight at 10 ms (`dependence.py`) | real 0.24; same spikes made independent 0.58; 50 ms blocks shuffled together 0.22 |

The Dec 16 simulator (`simulation.py`: recorded path, random place fields matched to each unit's
cross-validated information, each simulated spike takes a recorded waveform, hash keeps its waveforms at
random times) does not reproduce the last row (simulated 0.48 vs 0.48 independent, also with the
recording's shared gain), and it pastes clips rather than summing spikes in a voltage trace, so it cannot
test whether overlap is why PCA fails.

The aim is to understand gio053, not to make a generic Neuropixels simulator: build a full-voltage MEArec
simulation of this session, add realism one layer at a time, and find which layer reproduces which real
observation. A layer that reproduces an observation is a candidate cause; the cause is then checked on the
real data.

## Goals

1. A MEArec voltage recording of the gio053 window (session time 0–727.1 s, contrast 100, trials 0–18) on
   the Neuropixels 1.0 layout, with known spike times, unit identities and place fields.
2. The real-data pipeline run unchanged on it: detection at 60 and 100 µV, clips, noise measurement,
   amplitude and pca16 features, the same decoders and the same diagnostics as the table above.
3. A layer ladder (below), each layer one recording, so each observation can be attributed to a layer.
4. A report: for each row of the table, the simulated value at each layer next to the real value, and
   which layer first reproduces it.

## Non-goals

- A generic or hippocampal Neuropixels simulator; other datasets (000552, hc-3, IM-1994) come later, if at all.
- Sequences, replay or theta sweeps: cells fire at the animal's position only (as in the Dec 16 simulator).
- Changing `non_local_detector` code or defaults. Package bugs found on the way are reported, not fixed here.
- Real-time latency.

## Anti-goals (a failure even if everything runs)

- **Tuning to the answer.** Simulation knobs are set only from measurements that are not the outcomes in
  the table: detection rate and amplitude histogram per depth block, noise SD and spatial covariance, unit
  depths, rates and spatial information, measured drift. Never tune a knob to make a decoding error,
  an evidence weight or the PCA gap match.
- **Gaussian-by-construction marks deciding model comparisons.** MEArec templates plus Gaussian noise give
  near-Gaussian unit clusters (June finding, `clusterless-curse-real-recordings` memory). Do not conclude
  from this simulation that the probe mixture or GMM beats the KDE; use it for mechanisms (overlap,
  hash, depth, dependence, neighbourhood), and state for every result whether it depends on cluster shape.
- **Simulation-only conclusions.** Every claimed cause gets one real-data check before it is reported as a
  cause (e.g. if overlap explains the PCA gap, remove or down-weight overlapped clips in gio053 and see the
  gap shrink).
- **Numbers without a source.** Every number in the report links to a log or results file.

## Constraints

- **Environment.** MEArec 1.11 needs NEURON < 9 (NEURON 9 cannot compile MEArec's BBP `.mod` files) and
  Python 3.11. Use a separate uv environment for generation only; the decode side keeps the worktree's own
  `.venv` (pins `non_local_detector` 9eaf0c42). Working recipe from the June branch:
  `uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec --with LFPy --with MEAutility ...`.
- **Probe.** MEAutility `Neuropixels-384` is the NP1.0 layout (4 staggered columns, 16 µm column pitch,
  20 µm rows, 3.82 mm span; its contacts are 6 µm squares vs NP1.0's 12 µm — accept and note it). Use only
  the contacts that are in brain on gio053 (rel_y 0–3,200 µm), drop the equivalent of channel 191, and
  write contact positions in the same convention as the real extraction.
- **Size.** 727 s × 384 channels × 30 kHz float32 ≈ 33 GB per recording (int16 ≈ 17 GB). Use MEArec's
  chunked generation (`recordings.chunk_duration`), write to `/cumulus`, never `/tmp` or the Mac. Keep at
  most the recordings the current layer needs; detected spikes, clips and features are what is kept.
- **Compute.** Template generation and voltage synthesis are CPU (breeze, 96 cores; cap BLAS threads, see
  `gpu-hosts-breeze-zephyr` memory). Decoder fits are GPU: ask Eric before launching, gate on idle GPUs
  inside the launch script, respect the 10-GPU cap and PAUSE file. Long runs go in self-driving tmux
  runners on /cumulus (VPN drops).
- **Reproducibility.** Every stage takes explicit seeds (templates, spike trains, convolution, noise) and
  writes a manifest with versions, seeds, input file digests and the layer's settings. The spyglass
  fixture generator (`tests/spikesorting/v2/fixtures/generate_mearec.py` on spyglass branch
  `spikesorting-v2`) is the model for this: probe registration with MEAutility, cached template library,
  seeded `gen_recordings`, provenance manifest. Borrow its structure; do not import spyglass.
- **Code location.** New code goes in `clusterless_high_d` with tests (`benchmark-code-goes-in-clusterless-high-d`
  memory), not as loose scripts in `/cumulus/edeno/lowocc`. One-off diagnostics that the report needs
  (`dependence.py`, `depth_test.py`, `hash_info.py` in `public/shank/`) are ported into the repo first,
  and the port must reproduce the real-data numbers above from the existing gio053 files before it is used
  on simulations.
- **Pushing.** The repo is public and the branch also touches unpublished recordings: commit locally, ask
  before pushing.

## Approaches considered

1. **Fully synthetic MEArec, one layer at a time (chosen by Eric, 2026-12-18).** Real-voltage summation
   gives overlaps and collisions for free; everything is known. Costs: NEURON template library and ~33 GB
   per layer; marks are near-Gaussian per unit.
2. **Hybrid:** plant units with known fields into the real gio053 voltage. Exact real noise, hash and
   overlap, but truth only for planted units, so it measures how much of one cell's information survives,
   not why the session decodes as it does. Kept as a later check if (1) cannot reproduce the real values.
3. **Extend the Dec 16 recorded-waveform simulator.** Cheapest and already runs, but overlap is pasted, not
   summed — the mechanism we most want to test.

## Design

### Population

- **Sorted-unit copies.** One simulated unit per gio053 sorted unit (398). Template chosen from the
  library so that its peak contact depth is within one row (20 µm) of the unit's `peak_y_um` and its peak
  amplitude within 10% of the unit's `avg_amp_uv` (`data/gio053_npI3_20190421_vr/unit_match_by_channel.json`).
  Rate and place field as `simulation.py` does now: the unit's own running rate and cross-validated
  spatial information, field of 1–3 bumps, on the recorded path (`position.npz`).
- **Unsorted population (hash).** Additional dim units, with templates placed along the whole in-brain
  shank, number and amplitude distribution set from the real detection rate and amplitude histogram per
  320 µm depth block at 60 and 100 µV after subtracting what the sorted copies produce. Their place
  fields: spatial information drawn from the sorted units of the same depth block (a stated assumption;
  the real hash carries ~20% of the information, which is an outcome to compare, not a calibration target).
- **Templates.** MEArec `gen_templates` on the registered probe with `min_amp` lowered below 50 µV so the
  dim population exists, enough templates per cell model to cover 3.2 mm. Smoke test first: time per
  template, then extrapolate before launching the full library. BBP cortical cell models stand in for MEC
  cells; note it in the report.

### Basic version first (Eric, 2026-12-18)

Before any full-size template library, recording or GPU decode, one small version runs end to end and its
outputs are checked by eye and by assertion: a few minutes of the recorded path, a few dozen sorted-unit
copies on a short stretch of the shank, L0 only, a small template library. It goes through every stage —
template build, matching, spike trains, `gen_recordings`, preprocessing, detection, clips, features, one
decode, every diagnostic — with checks that the known truth comes back (detected spikes line up with the
planted ones, simulated units measure at their target depth and amplitude, the oracle decode with true
fields is good, the manifest is complete). Only then are the full-size runs estimated and launched.

### Layer ladder

Each layer adds one thing to the one before. L0–L3 are required; L4 only if the measured drift is
non-negligible.

| Layer | Adds | Calibrated from |
|---|---|---|
| L0 | Sorted-unit copies only, independent Poisson trains, uncorrelated noise at the measured SD | unit table, noise SD |
| L1 | Unsorted population | detection rate + amplitude histogram per depth block |
| L2 | Realistic noise: MEArec `far-neurons` (or `distance-correlated`) mode | measured space-time noise covariance (`noise/`) |
| L3 | Dependent firing: the recording's own shared gain (`shared_gain`), then theta modulation and bursting | gain from the real population; theta from the real spikes |
| L4 | Drift (`drift_mode_probe`, rigid or non-rigid) | motion estimated on gio053 (SpikeInterface motion estimation; not yet measured) |

L3 is the most uncertain layer: the Dec 16 shared-gain simulation did not reproduce the evidence-weight
gap, so L3 may need dependence the current generator lacks (for example spikes of a unit locked to
other units, or gain that varies by depth). If L3 as specified does not reproduce it, report that and
propose the next form of dependence, rather than inventing one to fit.

### Measurements, per layer

Run on each layer exactly as on the real data (same detection, coincidence rule `coincidence_fraction`
0.75, folds 2 and 3 of the 5 blocked folds, same decoder settings, same seeds where defined):

- Realism checks (inputs, compared before any decode): detection rate and amplitude histogram per depth
  block, noise SD and covariance, fraction of clips containing another spike (real 65%), sorted-unit
  recall at 60 µV.
- Outcomes (the table): sorted decoding with true identities (and tempered); clusterless amplitudes on the
  whole shank with and without the 260 µm neighbourhood and distant-amplitude zeroing; ≥ 80 µV only;
  bottom 1 mm dropped; pca16 vs amplitudes; hash share of information; evidence weights at 2–500 ms.
- Simulation-only: the oracle decode with the true fields (upper bound), and the share of clusterless
  error due to overlapped clips (decode with and without spikes whose clips contain another true spike).

**What "reproduces" means (my call, 2026-12-18).** A layer reproduces an observation by its
*within-layer contrast*, not its absolute value. Absolute errors depend on every layer at once (true
templates will likely put L0 well below the real 9–13 cm), so an absolute rule could not attribute
anything. Each row of the table is restated as a contrast measured within one recording:

| Observation | Contrast |
|---|---|
| Clusterless vs sorted | clusterless error ÷ sorted error (real ≈ 1.7–2.4) |
| Overconfidence | sorted error at ×0.1 tempering ÷ untempered (real 0.65) |
| Neighbourhood | all-contacts error ÷ 260 µm + zeroing error |
| Low amplitudes | error with ≥ 80 µV only ÷ all spikes (real 0.80) |
| Bottom 1 mm | error without it ÷ with it (real 0.82–0.85), and its share of spikes vs share of information |
| PCA | pca16 error ÷ amplitude error (real 2.9–3.2) |
| Hash | hash share of information |
| Dependence | the evidence-weight curve, real vs independent-spike version, at 2, 10, 50, 200, 500 ms |

Absolute values are reported alongside as context. The tolerance per contrast goes in the run's RULE.md,
which Eric approves before it is committed and hashed, before the first layer is scored
(`prestated-rule-reused-checks` memory). Proposed default: the simulated contrast lies within the real
fold 2–fold 3 range widened by ±20%; for the evidence-weight curve, the ratio real ÷ independent at 10 and
50 ms within ±20% of the real ratio (real 0.41 at 10 ms).

**Calibration across layers (my call).** Layers are nested in mechanism, not in knob values. At every
layer the input calibrations (detection rate and amplitude histogram per depth block, noise SD and
covariance) are re-fitted, because they are measured inputs, not outcomes, and a layer that fails its
input checks says nothing about outcomes. So L2's `far-neurons` noise is followed by re-fitting L1's
hash count. The overlap fraction (real 65%) has no knob: it is an outcome, reported per layer, never a
stop. A layer whose input checks still fail after re-fitting is reported as such and not decoded.

**Hash rate vs count (my call).** The histogram fixes count × rate per amplitude bin, not each alone.
Per-unit rates and spatial information of the unsorted units are drawn from the sorted units of the same
320 µm depth block; the count is then the free number fitted to the histogram. Units peaking below 60 µV
come from L2's background noise model, not from L1.

**Template matching (my call).** Measure the simulated units exactly as the real ones were: run the
script that wrote `unit_match_by_channel.json` on the simulated, preprocessed voltage, so `avg_amp_uv`
means the same thing on both sides. A library template may be (a) shifted along the shank by multiples of
40 µm (two rows, which keeps the stagger pattern; edge rows excluded), and (b) scaled in amplitude by a
factor of 0.5–2 (equivalent to a modest change in distance). Templates need not be unique per unit after
a shift. Units no template can match within those limits are listed, kept with the nearest template, and
counted in the report.

**NP1.0 hardware (my call).** L0 includes the NP1.0 multiplexed ADC sample offsets and 10-bit
quantization at the real gain, and the simulated voltage goes through the same preprocessing as the real
(band-pass, phase-shift correction, in-brain median), so channel timing matches what the real clips see.
They are facts of the probe, not a layer. Sorted units are simulated as single units even if some are
multi-unit; the report notes that this moves information from "hash" to "sorted".

### GPU budget (Eric, 2026-12-18)

About 35 GPU-hours for decoding, estimated from gio053's real fit times (~20 min per clusterless fit at
640 Gaussians, 5.5 h for the all-contacts fit). Every arm runs at every layer on folds 2 and 3, except the
all-contacts (no-neighbourhood) arm, which runs only at L0 and the last layer run. If the smoke fits show
the estimate is off by more than half, stop and report before going on. CPU work (templates, voltage) is
outside this budget; its estimate comes from the template smoke test and is reported before the full
library is launched.

### Deliverables

- Code in `clusterless_high_d` with tests: probe registration, template library build, population
  matching, spike-train generation per layer, `gen_recordings` driver with manifest, and the ported
  diagnostics; `docs/` page describing the pipeline.
- Outputs on `/cumulus/edeno/lowocc/benchmark/public/sim_mearec/` (or the repo's gitignored `results/`).
- A report in non_local_detector's `docs/clusterless-benchmark-findings` branch,
  `.claude/docs/clusterless-benchmark-reports/`, with the per-layer table and the real-data check of each
  claimed cause.

## Left to the builder

- File formats, chunk size, how recordings are stored and deleted between layers.
- Exact template counts and placement grid, after the smoke test.
- Which MEArec noise mode in L2, decided by which one matches the measured covariance better.
- Order of work inside a layer, and whether to share a template library across layers (expected: yes).
