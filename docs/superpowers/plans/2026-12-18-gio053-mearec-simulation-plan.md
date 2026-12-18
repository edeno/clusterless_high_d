# MEArec copy of gio053 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a MEArec voltage simulation of gio053 that runs through the real extraction and decoders
unchanged, built first as a small basic version (Phase A) and only then at full size, layer by layer
(Phase B).

**Architecture:** generation code (MEArec, NEURON) runs in its own Python 3.11 environment and writes an
NWB file shaped like DANDI 000053's, with the planted sorted-unit copies in the `units` table. The
existing extraction (`/cumulus/edeno/lowocc/benchmark/public/extract/run_public.sh`) and the repo's
decoders then run on that file exactly as on the real one. Ground truth comes back through the same
scripts that check the real data (`compare_sorted.py`, `unit_match_by_channel.py`).

**Tech Stack:** MEArec 1.11, MEAutility, NEURON < 9, LFPy, pynwb, h5py (generation env, Python 3.11);
numpy, scipy, JAX, `non_local_detector` 9eaf0c42 (the worktree's `.venv`).

**Spec:** `docs/superpowers/specs/2026-12-18-gio053-mearec-simulation-design.md` (read it first; this
plan argues from it).

## How to work with this plan

- Each task gives the goal, what "done" means, fixed decisions with reasons, interfaces and named tests.
  The approach inside a task is yours; if you deviate from a fixed decision, stop and ask.
- Thresholds are marked **hard** (invariants: a miss is a bug) or **target** (statistical: a miss is
  reported, never loosened).
- Line numbers drift; find symbols by name.
- Everything runs on breeze (`ssh breeze`), in `/cumulus/edeno/clusterless_high_d-waveforms`, branch
  `waveform-features-and-overlap`. Nothing runs on the Mac (it crashed under parallel JAX agents).
- Commit after each task on the branch. Do not push (public repo; ask Eric).

## Global Constraints

- Session window: session time 0–727.1 s, contrast 100, trials 0–18; 400 cm loop, `teleport_cm: 20`.
- Probe: MEAutility `Neuropixels-384` geometry, contacts expressed in the real extraction's convention
  (`raw_nwb.np1_locations`: x 16/48 µm on even rows, 0/32 µm on odd rows, 20 µm rows); in brain = rel_y
  0–3,200 µm; channel 191 dropped as in the real spec.
- fs 30,000 Hz; stored as int16 counts with the real file's `conversion` (read it with
  `raw_nwb.series_info` on the real NWB; do not hard-code).
- Generation env: `uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec==1.11.0 --with LFPy
  --with MEAutility --with pynwb --with h5py --with pyyaml --with numpy --with scipy`. Generation code
  imports neither `non_local_detector` nor JAX.
- Decode env: the worktree's `.venv` (pins `non_local_detector` 9eaf0c42). Run tests with
  `JAX_PLATFORMS=cpu .venv/bin/python -m pytest`.
- Cap BLAS threads in every runner: `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`; pin
  cores with `taskset` (check `top` for free cores first).
- Every generated recording writes a manifest (JSON next to the NWB): package versions, all four MEArec
  seeds plus our spike-train seed, digests of every input file, the layer's settings, git commit.
- Outputs under `/cumulus/edeno/lowocc/benchmark/public/sim_mearec/<run name>/`; the template library
  under `/cumulus/edeno/lowocc/benchmark/public/sim_mearec/templates/`. Never `/tmp`.
- The extraction scripts in `public/extract/` are not modified. Spec files for simulated sessions live in
  the repo (`configs/sim_specs/`) and are passed to `run_public.sh` by path.
- GPU use needs Eric's go-ahead first. Phase A runs on CPU only.
- Knobs are set only from measured inputs, never from decoding outcomes (spec, Anti-goals).

## Review Focus

1. **Spikes and position on different clocks.** The simulated NWB must put spikes and position on one
   clock (`time_offset_s: 0`). Expected: a planted unit fires where its field is. Pinned by
   `test_planted_spikes_fall_in_their_field` (Task 5).
2. **Channel order.** MEArec's contact order differs from NP1.0 hardware order; a wrong mapping gives
   wrong ADC delays and wrong locations without any error. Expected: column *k* of the NWB is hardware
   channel *k* at `np1_locations`[*k*]. Pinned by `test_mearec_order_maps_to_hardware_order` (Task 1).
3. **Amplitude units and sign.** µV vs counts and peak sign errors make every amplitude row wrong.
   Expected: simulated units measure at their target amplitude. Pinned by the Task 6 truth check.
4. **Reproducibility.** MEArec uses the global `np.random` in places (June finding). Expected: the same
   seeds give the same recording. Pinned by `test_same_seeds_same_recording` (Task 5).
5. **Chunk edges.** Chunked generation and writing must not leave steps or lose spikes at chunk
   boundaries. Expected: a spike planted across a chunk edge is detected once with its full waveform.
   Pinned by `test_spike_across_chunk_edge` (Task 5).

---

## Phase A — basic version, end to end

Phase A done when: one small simulated session has gone through every stage, every truth check below
passes, and a short report to Eric (numbers with links) says so. The scope: 180 s of the recorded path
(session time 0–180 s), sorted-unit copies only on rel_y 1,000–1,640 µm (two 320 µm blocks), L0
(independent Poisson trains, uncorrelated noise), a small template library.

### Task 1: Probe, registration and a template smoke test

**Files:**
- Create: `src/clusterless_high_d/mearec_sim/__init__.py`, `src/clusterless_high_d/mearec_sim/probe.py`
- Create: `scripts/mearec_build_templates.py`
- Test: `tests/mearec_sim/test_probe.py`

**Interfaces:**
- Produces: `np1_hardware_locations() -> NDArray[np.float64]` shape (384, 2), x/y µm in the real
  extraction's convention; `mearec_to_hardware_order(mearec_positions: NDArray) -> NDArray[np.intp]`
  (index *k* gives the MEArec contact of hardware channel *k*); `register_np1_probe(name: str) -> Path`
  (writes the MEAutility YAML for the NP1.0 layout and returns its path);
  `in_brain_channels(y_range_um=(0.0, 3200.0), drop=(191,)) -> NDArray[np.intp]`.
- `scripts/mearec_build_templates.py --probe NAME --n-per-model N --seed S --min-amp UV --out DIR
  [--y-range LO HI]` builds a MEArec template library with `gen_templates` and writes a manifest.

**Fixed decisions:** register our own probe YAML from `np1_hardware_locations` rather than use the
built-in `Neuropixels-384` directly, so geometry and channel order are ours by construction (the June
branch found built-in probes and custom `add_mea` unreliable; see
`research/curse_of_dim/mearec_gen_neuropixels.py` on non_local_detector branch
`clusterless-curse-of-dimensionality` for the working recipe). Keep `min_amp` a parameter: Phase B needs
it below 50 µV.

- [ ] Write `test_np1_locations_match_real_extraction`: `np1_hardware_locations()` equals
      `raw_nwb.np1_locations` applied to hardware indices 0..383 (import from
      `/cumulus/edeno/lowocc/benchmark/public/extract`), **hard**, exact.
- [ ] Write `test_mearec_order_maps_to_hardware_order`: positions read back from the registered probe,
      reordered by `mearec_to_hardware_order`, equal `np1_hardware_locations()` (**hard**, to 1e-6 µm,
      after the axis mapping MEAutility uses for plane `yz`).
- [ ] Write `test_in_brain_channels`: 319 channels for the default range (320 contacts in rel_y
      0–3,200 µm minus 191; confirm the 320 against the real `resolved.json` stream channel lists).
- [ ] Run, see them fail; implement; run, see them pass.
- [ ] Smoke-build a library in the generation env: `--n-per-model 2`, all bundled cell models,
      `--y-range 1000 1640`. Record wall time per template and per model and peak memory.
      Done when the library loads with `MEArec.load_templates` and its positions lie on the probe.
- [ ] Commit.

### Task 2: Unit targets and template matching

**Files:**
- Create: `src/clusterless_high_d/mearec_sim/population.py`
- Test: `tests/mearec_sim/test_population.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class UnitTarget: unit_id: int; kind: Literal["sorted",
  "unsorted"]; peak_y_um: float; amp_uv: float; rate_hz: float; information_bits: float`;
  `sorted_unit_targets(unit_match_json: Path, spikes_and_position, y_range_um) -> list[UnitTarget]`
  (depth and amplitude from `unit_match_by_channel.json`; running rate and cross-validated spatial
  information as `simulation._tuning_information` computes them now);
  `@dataclass(frozen=True) class Match: template_index: int; shift_rows: int; scale: float;
  achieved_y_um: float; achieved_amp_uv: float; within_limits: bool`;
  `match_templates(peak_y_um: NDArray, peak_amp_uv: NDArray, targets: list[UnitTarget], *,
  depth_tol_um=20.0, amp_tol=0.10, scale_range=(0.5, 2.0), shift_step_um=40.0) -> list[Match]`.
  `peak_y_um`, `peak_amp_uv` describe the library (one value per template, measured as Task 6 measures
  units: most negative peak on the preprocessed trace).

**Fixed decisions (spec, Template matching):** shifts only in multiples of 40 µm (keeps the stagger);
a shift must not push the template's footprint off the in-brain contacts; amplitude scale 0.5–2;
templates may repeat after a shift; an unmatched unit keeps its nearest template with
`within_limits=False` and is counted, never dropped.

- [ ] Write `test_match_exact_template_needs_no_change` (target equal to a library entry → shift 0,
      scale 1), `test_match_uses_shift_and_scale_within_limits` (a target 80 µm deeper and 1.5× larger
      than the only template → shift 2 rows, scale 1.5, `within_limits`), `test_unmatchable_unit_is_kept`
      (target needing scale 3 → `within_limits=False`, still returned), `test_targets_from_real_units`
      (on the real `unit_match_by_channel.json`, rel_y 1,000–1,640 µm: every target's depth and amplitude
      equal the file's values; count equals the file's units in that range).
- [ ] Run, fail, implement, pass. Commit.

### Task 3: Spike trains from place fields

**Files:**
- Create: `src/clusterless_high_d/mearec_sim/spiketrains.py`
- Test: `tests/mearec_sim/test_spiketrains.py`

**Interfaces:**
- Consumes: `UnitTarget` (Task 2); `simulation.random_field`, `simulation.spatial_information`,
  `simulation.shared_gain` (existing).
- Produces: `place_field_trains(targets: list[UnitTarget], position_cm: NDArray, position_time: NDArray,
  *, rng: np.random.Generator, gain: NDArray | None = None, refractory_s: float = 0.002) ->
  tuple[list[NDArray[np.float64]], NDArray]` (spike times in seconds per unit, and the fields, shape
  (n_units, n_bins), on the loop grid of `simulation.GRID_CM`).

**Fixed decisions:** reuse the existing field generator; do not write a second one. L0 passes
`gain=None`. The refractory period is applied by removing spikes, and the test checks it does not bias
the rate beyond the target band.

- [ ] Write `test_rate_and_information_match_targets` (20 targets, 180 s of real path: each unit's
      running rate within 10% and information within 15% of target — **target**),
      `test_spikes_follow_the_field` (spike-weighted position histogram ∝ field × occupancy, KS
      p > 0.01 per unit — **target**), `test_refractory_period` (no inter-spike interval < 2 ms — **hard**),
      `test_seeded` (same rng seed → identical trains — **hard**).
- [ ] Run, fail, implement, pass. Commit.

### Task 4: Probe hardware and the NWB writer

**Files:**
- Create: `src/clusterless_high_d/mearec_sim/hardware.py`, `src/clusterless_high_d/mearec_sim/nwb.py`
- Create: `configs/sim_specs/` (spec template copied from the real
  `public/extract/specs/gio053_npI3_20190421_vr.yaml`, with `raw_nwb`, `position.nwb`, `session`,
  `nwb_file_name` replaced and `time_offset_s: 0`)
- Test: `tests/mearec_sim/test_hardware.py`, `tests/mearec_sim/test_nwb.py`

**Interfaces:**
- Produces: `apply_np1_adc_delays(traces: NDArray, fs: float) -> NDArray` (delays hardware channel *k*
  by `raw_nwb.np1_sample_shifts()[k]` samples — the inverse of the correction `preprocess_raw.py`
  applies); `to_counts(traces_uv: NDArray, uv_per_count: float) -> NDArray[np.int16]` (10-bit range,
  clipped and counted); `write_simulated_nwb(path: Path, read_chunk: Callable[[int, int], NDArray],
  n_samples: int, *, fs: float, uv_per_count: float, real_nwb: Path, window_s: tuple[float, float],
  sorted_units: list[tuple[UnitTarget, NDArray]], unsorted_units: list[tuple[UnitTarget, NDArray]])
  -> None` (acquisition ElectricalSeries int16 in hardware order with the real file's electrode-table
  columns; position SpatialSeries copied from the real file for the window, re-timed to start at 0;
  sorted copies in `units`; unsorted in a `ground_truth` processing module);
  `write_sim_spec(template: Path, out: Path, nwb: Path, session: str, y_range_um) -> Path`.

**Fixed decisions:** the NWB copies the real file's layout (paths `acquisition/ElectricalSeries`,
`processing/behavior/Position/position`, electrode columns incl. `shank_electrode_number`), because the
extraction is not to be modified. Spyglass's `tests/spikesorting/v2/fixtures/mearec_to_nwb.py` (branch
`spikesorting-v2`) is a reference for pynwb assembly and the ground-truth sidecar; borrow, don't import.

- [ ] Write `test_adc_delay_round_trip`: white noise plus spikes → `apply_np1_adc_delays` →
      `raw_nwb.filter_and_reference` with the same shifts returns the band-passed original within
      0.5 µV RMS in the interior (**hard**; edges excluded by the filter padding).
- [ ] Write `test_counts_clip_and_round` (values beyond the 10-bit range clip; round-trip error
      ≤ uv_per_count/2 — **hard**).
- [ ] Write `test_nwb_passes_resolver`: a 2 s synthetic file written by `write_simulated_nwb` runs
      through `resolve_public.py` and `preprocess_raw.py` with a spec from `write_sim_spec`, and the
      preprocessed traces equal those from calling `raw_nwb.preprocess_range` directly (**hard**).
- [ ] Write `test_units_table_round_trip` (unit spike times and ids read back with pynwb equal what was
      written — **hard**).
- [ ] Run, fail, implement, pass. Commit.

### Task 5: Generation driver

**Files:**
- Create: `scripts/mearec_generate_session.py`, `src/clusterless_high_d/mearec_sim/generate.py`
- Test: `tests/mearec_sim/test_generate.py` (marked to run in the generation env; tiny sizes)

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `generate_session(config: Path) -> Path` (returns the NWB path). The YAML config names the
  layer, window, y range, template library, seeds (`templates`, `spiketrains`, `convolution`, `noise`,
  `ours`), noise mode and level, and output folder. The script wraps it:
  `mearec_generate_session.py CONFIG.yaml`. MEArec gets our trains through `SpikeTrainGenerator(
  spiketrains=...)` and our choice of templates through `template_ids`; shifted and scaled templates are
  materialized into a derived template file before the call. `recordings.filter: false` (the extraction
  filters), `chunk_duration` set, `tmp_mode='memmap'` with `tmp_folder` under the run folder.

- [ ] Write `test_same_seeds_same_recording` (two 2 s generations with the same config → identical
      NWB data digests — **hard**; if MEArec's global `np.random` breaks this, seed it explicitly in the
      driver and record that in the manifest).
- [ ] Write `test_spike_across_chunk_edge` (a planted spike 0.5 ms before a chunk boundary appears
      with its full template, no step at the boundary above the noise — **hard**).
- [ ] Write `test_planted_spikes_fall_in_their_field` (in the written NWB, each sorted unit's spike
      times, mapped to position through the copied SpatialSeries, peak within one field width of the
      field's maximum — **target**).
- [ ] Run, fail, implement, pass.
- [ ] Generate the Phase A session: L0, 0–180 s, rel_y 1,000–1,640 µm, sorted copies only, the Task 1
      smoke library, uncorrelated noise at the median measured per-channel SD of the real
      preprocessed traces for those blocks (`data/gio053_npI3_20190421_vr/preproc/`), seeds fixed in
      `configs/sim/phaseA.yaml`. Record wall time and peak memory, and extrapolate to 727 s × 3.2 mm.
- [ ] Commit (config included; not the outputs).

### Task 5b: Decodes from the truth, before extraction (Eric, 2026-12-18)

A cheap end-to-end check of clock, position and fields before any time goes into extraction: decode
the Phase A session from the planted spikes themselves.

**Files:**
- Create: `src/clusterless_high_d/mearec_sim/oracle.py`, `scripts/decode_sim_truth.py`
- Test: `tests/mearec_sim/test_oracle.py`

**Interfaces:**
- Produces: `oracle_log_likelihood(fields: NDArray, spike_times: list[NDArray], time_edges: NDArray,
  bin_centers_cm: NDArray) -> NDArray` shape (n_time, n_bins), the Poisson likelihood with the true
  fields; `decode_sim_truth.py RUN_DIR FOLD OUT.json` scores (i) the oracle and (ii) a sorted-spikes
  decode fitted on the training folds with the true unit identities (the same sorted decoder and
  settings that gave 5.4–5.5 cm on real gio053; find them in `public/decode/` and state which), both
  through `comparison.loop.score_loop_fold`'s error rules (`loop_distance`, speed > 4 cm/s), from the
  NWB `units` table and position — no extraction outputs.

- [ ] Write `test_oracle_matches_poisson_by_hand` (3 units, 2 bins, by-hand values — **hard**, 1e-10).
- [ ] Implement; run both decodes on Phase A v2 on CPU, folds as the real data use them (blocked, the
      folds that fall inside 0–180 s; say which).
- [ ] Checks: oracle error ≤ sorted error (**target**); sorted error of the same order as real gio053's
      5.4–5.5 cm (**target**: tens of cm means a clock, position or field bug — stop and investigate).
- [ ] Commit.

### Task 6: Extraction and truth checks on the Phase A session

**Files:**
- Create: `scripts/sim_truth_report.py`
- Test: `tests/mearec_sim/test_truth_report.py`

**Interfaces:**
- Produces: `sim_truth_report.py RUN_DIR` → `RUN_DIR/truth.json` with: detection recall of planted
  spikes (by `compare_sorted.py` on the simulated NWB), per-unit measured depth and amplitude (by
  `unit_match_by_channel.py`) against target, noise SD per channel after preprocessing against the
  target, fraction of clips that contain another planted spike.

- [ ] Run the extraction unchanged: `run_public.sh configs/sim_specs/phaseA.yaml` (all steps), then
      `compare_sorted.py` and `unit_match_by_channel.py` on the run as `run_053_np1.sh` does for the real
      session.
- [ ] Write `test_truth_report_fields` on a toy run directory, then implement the report.
- [ ] Checks, all on the Phase A session: recall at 60 µV of planted spikes from units ≥ 100 µV
      ≥ 95% (**target**; real gio053 98% for all units); every matched unit's measured depth within
      20 µm and amplitude within 10% of its target (**target**, per spec; list the misses);
      preprocessed noise SD within 10% of target (**target**); no planted spike detected twice on one
      stream within 0.5 ms (**hard**).
- [ ] Commit.

### Task 7: Decodes and the oracle on the Phase A session

**Files:**
- Modify: `configs/comparison_datasets.yaml` (add `sim_phaseA` and `sim_phaseA_whole_shank` entries
  modelled on `npI3_20190421_vr` and `npI3_20190421_vr_whole_shank`)
- Create: `scripts/build_whole_shank_cache.py`
- Test: `tests/waveforms/test_whole_shank_cache.py`
- Consumes: Task 5b's oracle and true-identity sorted results for the order check.

**Interfaces:**
- Produces: `build_whole_shank_cache.py SESSION_DATA_DIR OUT_DIR [--radius-um 260] [--threshold 60]`
  builds the one-electrode whole-shank cache and noise file from a session's `preproc/sg*.npy` and
  block cache, using `waveforms.detection.detect_spikes` and `mask_distant_contacts` (the repo
  replacements of `public/shank/detect.py` and `prepare.py`; read both originals for the rules: every
  local peak is its own spike, marks are the voltage at the peak sample, amplitudes beyond the radius
  zeroed, probe-wide events dropped where the block extraction dropped them).

- [ ] Write `test_whole_shank_cache_reproduces_real` (run on the real gio053 session folder: spike
      samples, channels and marks equal `public/shank/session_r260/cache_thr60.npz` — **hard**, exact;
      a slice of the session is fine for the test, the full comparison is run once and logged).
- [ ] Implement; on the Phase A session run, on CPU, one clusterless decode (`decode_loop.py sim_phaseA_whole_shank 2
      'probe:64:geom:full:none:100@noise_covariances=measured,log_rate_smoothness_length=10.0,neighborhood_radius=260.0'`;
      reduce K or iterations if CPU time per fit exceeds 1 h, and say so).
- [ ] Checks: oracle error ≤ sorted error ≤ clusterless error (**target**: an inversion is reported and
      investigated before Phase B — it usually means a timing or position bug); every run's JSON records
      the data fingerprint and package digest.
- [ ] Commit.

### Task 8: Port the gio053 diagnostics and reproduce the real numbers

**Files:**
- Create: `src/clusterless_high_d/comparison/evidence_weight.py` (from `public/shank/dependence.py` and
  `decode/diag_gio053/evidence.py`), `src/clusterless_high_d/comparison/depth_and_hash.py` (from
  `depth_test.py`, `hash_info.py`)
- Test: `tests/comparison/test_evidence_weight.py`, `tests/comparison/test_depth_and_hash.py`

**Interfaces:**
- Produces: `best_evidence_weight(log_likelihood_per_spike, ..., windows_s=(0.002, 0.01, 0.05, 0.2,
  0.5)) -> dict[float, tuple[float, float]]` (weight, bits) and its shuffles (`independent`,
  `blocks_50ms`, `by_lap`) as the original computes them; `information_by_depth(...)` and
  `hash_information_share(...)`, taking a truth or a matched-to-sorted label per spike. Read the original
  scripts for the exact definitions; they are short (≤ 71 lines each) but exec-patch
  `decode/decode_public.py`, so trace what they actually compute.

**Fixed decisions:** each port must reproduce the real gio053 numbers from the stored real fits
(`public/shank/near_f{2,3}_K640.pkl` and the logs in `public/shank/`) before it is used on a
simulation — e.g. real 10 ms weight 0.24 (0.72 b) and independent 0.58 (1.68 b) on fold 2 at 640
Gaussians (`dependence_2_2_640_l10.log`). No refit is needed for this; if a needed stored fit is missing,
stop and ask rather than refit on GPU.

- [ ] Write `test_evidence_weight_on_independent_poisson` (simulated independent spikes with the true
      model → best weight ≈ 1 at every window, **target** within 0.1) and
      `test_reproduces_real_dependence_log` (on the stored fit, the 2/10/50/200/500 ms rows of
      `dependence_2_2_640_l10.log` reproduced to the printed precision — **hard**).
- [ ] Same pattern for the depth and hash ports against `depth_test_2.log` and the hash-share number.
- [ ] Run, fail, implement, pass. Run them on the Phase A session. Commit.

### Task 9: Phase A report

- [ ] Write `docs/sim_mearec_phaseA.md` in the repo: what ran, each check with its value and link,
      timings, and the extrapolated CPU cost of the full library and of a 727 s × 3.2 mm recording.
- [ ] Stop and report to Eric. Phase B starts only after he has seen it.

---

## Phase B — full size, layer by layer (planned in detail after Phase A)

Sizes (template counts, chunking, disk) depend on Phase A's timings, so Phase B's tasks are written
after Task 9. What they must deliver, from the spec:

- **B1 Full template library** on the in-brain shank with `min_amp` below 50 µV; CPU estimate approved
  by Eric before launch.
- **B2 Rule file.** `RULE.md` with the per-contrast tolerances (spec, "What reproduces means"), approved
  by Eric, committed and its hash recorded before any layer is scored.
- **B3 Layers L0–L3** (L4 only if gio053's motion, measured with SpikeInterface, is non-negligible),
  each a full 727 s recording, input calibrations re-fitted per layer, outcome arms on folds 2/3; the
  all-contacts arm at L0 and the last layer only. GPU: ~35 h in total (Eric, 2026-12-18); stop and report
  if smoke fits show the estimate off by more than half. Launch scripts gate on idle GPUs themselves.
- **B4 Real-data check** of each claimed cause on gio053.
- **B5 Report** in non_local_detector's `docs/clusterless-benchmark-findings` branch.
