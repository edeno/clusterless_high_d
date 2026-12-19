# gio053 MEArec simulation, Phase A report

Phase A is the basic version of the MEArec copy of gio053 (DANDI 000053, sub-npI3, ses-20190421, a 400 cm virtual
loop, 727.1 s), generated and decoded on CPU only. Its purpose is to find out why clusterless decoding on gio053 does
worse than sorted decoding. Design: `docs/superpowers/specs/2026-12-18-gio053-mearec-simulation-design.md`. Plan:
`docs/superpowers/plans/2026-12-18-gio053-mearec-simulation-plan.md`.

Paths below use two abbreviations. `SIM` is `/cumulus/edeno/lowocc/benchmark/public/sim_mearec`. `SDD` is
`.superpowers/sdd/2026-12-18-gio053-mearec-simulation-plan` (the task reports `task-N-report.md` and the ledger
`progress.md`). This repo is public and these paths are unpublished, so this file stays on the local branch.

## What was learned

1. **The simulation passes its input checks.** The probe, template placement, spike trains, NP1.0 hardware, NWB layout,
   population matching (110 of 110 within limits) and the extraction truth checks (recall, depth, noise) meet their
   targets. Exceptions that are stated rather than hidden: 5 of 109 units measure more than 10% low in amplitude, 11
   of 64 channels have noise more than 10% off, and the clip overlap is 8% against the real 65%, whose definition is
   unknown.
2. **The decode order holds.** Oracle (true fields) < sorted with true identities < clusterless, in every fold that
   has all three, in both the 180 s and the 727 s session.
3. **The 180 s error is mostly training length.** The simulation's sorted error falls from 10.4-12.8 cm at 180 s to
   6.8-7.2 cm at 727 s. The real spikes of the same units put through the same sorted recipe at 180 s (folds 0-4: 77.7,
   26.4, 15.9, 154.1, 10.2 cm) are worse than the simulation (12.79, 11.12, 12.45, 10.36, 11.35 cm) in four folds:
   by 15 to 144 cm in folds 0, 1 and 3 and by 3.5 cm in fold 2. Only fold 4 is close (10.2 vs 11.35 cm). This does
   not rule out a simulator fault; it shows training length is enough to explain the size of the errors.
4. **At 727 s the simulated sorted error matches the real error on the same units, on folds 2 and 3 only.** On folds
   2 and 3 the sorted error is within 0.2 cm of the real decode on the same 110 unit ids (7.06 vs 6.98 and 6.84 vs 6.99
   cm, both on the contiguous fifths). On folds 0, 1 and 4 the real error is 1.2 to 16 cm
   worse than the simulation's, and the simulation does not reproduce the real fold-0 outlier. The real session with
   all 398 units is about 1.6 cm better than with the
   same 110, so unit count is part of the sorted error and is not a simulator defect.
5. **Clusterless is 5 to 6 cm worse than sorted on folds 2 and 3** (12.15 and 12.46 vs 7.04 and 6.84 cm). This gap is
   provisional, because the 26-template smoke library gives 87 of 110 units a footprint shared with another unit.
   Eric decided this waits for Phase B.
6. **Two extrapolations, both with stated gaps (section 7).** The full template library is two scenarios, about 17
   minutes and about 3.0 hours of serial CPU, from the smoke build and one pair of runs; they are not bounds, and 3.0 h
   can be exceeded. A 727 s by 3.2 mm recording with the full sorted population costs about 49 minutes and about 184
   to 187 GB of RAM in one chunk (170 GB analytic plus the overhead measured at two sizes).

## 1. What ran

| run | what | where it came from |
|---|---|---|
| `phaseA`, 180 s | generation, extraction, truth checks, 5 truth decodes, one whole-shank clusterless decode (fold 2), diagnostics on fold 2, real-spike control | `SIM/phaseA/manifest.json`, `SIM/data/gio053_sim_phaseA_L0/truth.json`, `SIM/scratch/matched/` |
| `phaseA_full`, 727.1 s | the same configuration over the whole window, same seeds; started after Eric approved it on seeing the 180 s decodes ("these errors look big") | `SIM/phaseA_full/manifest.json`, `SIM/phaseA_full/RUN_REPORT.md` |

Configuration: layer L0 (no hash, no drift, no overlap, uncorrelated noise calibrated to the real extraction's SD),
110 sorted units at rel_y 1000-1640 um, y_range of the footprint 0-3200 um, library `SIM/templates/smoke_v2`.
Committed inputs: `configs/sim/phaseA.yaml` and `configs/sim_specs/phaseA.yaml` (180 s);
`configs/sim/phaseA_full.yaml`, `configs/sim_specs/phaseA_full.yaml` and the registry entries `sim_phaseA_full` and
`sim_phaseA_full_whole_shank` in `configs/comparison_datasets.yaml` (727 s). The RUN_REPORT commands passed the
727 s registry as `--registry SIM/phaseA_full/registry.yaml` under the names `sim_phaseA` and
`sim_phaseA_whole_shank`; in the repo the same entries are named `sim_phaseA_full[_whole_shank]`.
`configs/sim/phaseA_full.yaml` differs from the run's copy (`SIM/phaseA_full/config.yaml`, whose SHA-256 the manifest
records) only in its comment line 6, which named `configs/sim/phaseA.yaml` and now names itself. The 727 s run's
generation manifest records git 0460938 with uncommitted changes (Task 8's edits under `comparison/`, which the
generator does not read).

## 2. Checks against their targets

### Templates and probe (Task 1, `SDD/task-1-report.md`)

| check | value |
|---|---|
| contact layout stored in `templates.h5` vs the NP1.0 hardware layout | equal exactly (test) |
| in-brain contacts | 319, equal to the stream channel lists 0..319 minus 191 (test) |
| template shape | (26, 384, 224); soma hardware y 1075-1559 um; peak-channel y 1080-1580 um; peak amplitude 55-878 uV |
| channel order | soma depth vs peak-channel depth median 5 um, max 23 um (asserted < 12 and < 40); a 5- or 10-contact roll fails the test |
| library | 13 bundled L5 cell models x 2 = 26 templates, `SIM/templates/smoke_v2` |

Library amplitudes after the extraction band-pass, from Task 2: 40 to 688 uV, peak y 1080 to 1580 um.

### Population matching (Task 2, `SDD/task-2-report.md`; Task 5, `SDD/task-5-report.md`)

| check | target | value |
|---|---|---|
| units within matching limits (depth 20 um, amplitude 10%, scale 0.5-2) | all | 110 of 110, 727 s manifest `n_within_limits` and 180 s manifest (`SIM/phaseA*/manifest.json`) |
| derived templates measure as matched | exact | max depth difference 0 um, max relative amplitude difference 7e-8 (v1 build; the 110 derived peak depths equal the manifest in `truth.json`) |
| achieved vs target depth / amplitude, 180 s v2 | | max 20 um, max relative 4.3% |

Before ruling R9 (footprint limit set to the whole in-brain 0-3200 um) 101 of 110 were within limits; 9 edge units
failed only because of the narrower y range.

### Spike trains (Task 3, `SDD/task-3-report.md`; Task 5)

| check | value |
|---|---|
| running rate vs target, 20 test targets | -7.2% to +5.1% (Poisson noise at 5-25 Hz, 180 s) |
| KS test of spike position vs field, 20 units | p > 0.01 for all 20 |
| refractory | no ISI under 2 ms; rate compensated by rho / (1 - rho tau) |
| information target missed (achieved < 95%) | 0 of 91 units with a positive target; 19 units have a target of 0 and get flat fields (180 s manifest) |
| spikes and position on one clock | lag-scan likelihood argmax within 5 position samples (0.1 s); a 0.2 s offset is found at -10 +- 5 samples, a 0.25 s code mutation fails |

The 5-sample bound is ruling R11. A null simulation (100 draws per window) put the argmax within one sample only 74%
of the time at 300-360 s, so a one-sample bound would fail at random (`SDD/task-5-report.md`, fix round 1). Offsets
under 0.1 s go undetected.

### NP1.0 hardware (Task 4, `SDD/task-4-report.md`)

| check | value |
|---|---|
| ADC delay is the exact inverse of the extraction's `apply_fshift_sam` correction | interior RMS error 0.0000 uV after the round trip; wrong sign 3.94 uV, no delay 2.07 uV (both fail the 0.5 uV bound) |
| 10-bit counts, 2.34375 uV per count, clip to [-512, 511] | `n_clipped` 0 in both sessions (manifests) |
| chunked ADC delays vs whole array after the band-pass | max 0.0131 uV, RMS 4e-5 uV (Task 5) |

### NWB (Task 4)

The simulated NWB passes the real `resolve_public.py` and `preprocess_raw.py`: the stream files are bit-identical to
`raw_nwb.preprocess_range` called directly, and the electrodes, position and units tables round-trip. The file is
not byte-reproducible (pynwb object ids), so reproducibility is compared on data digests.

### Extraction truth checks (Task 6, `SDD/task-6-report.md`; `SIM/data/gio053_sim_phaseA_L0/truth.json`, `SIM/data/gio053_sim_phaseA_full_L0/truth.json`)

The extraction ran unchanged on the simulated NWB. Both columns come from the two `truth.json` files and
`SIM/phaseA_full/RUN_REPORT.md`, section (a). The final fix wave rewrote both `truth.json` files with the
depth-local truth matching (planted spikes and detections count as near only within 100 um of the unit's peak
contact); RUN_REPORT's doubles and clip-overlap rows predate it, and the earlier files are kept beside them as
`truth.pre_fixwave.json`.

| check | target | 180 s | 727 s |
|---|---|---|---|
| recall, `compare_sorted` found_low, units >= 100 uV | >= 95% | 99.9% (72 units) | 99.93% (88 units) |
| recall, `unit_match` found_thr60 on the unit's own channel, units >= 100 uV | >= 95% | 98.4% | 98.4% |
| recall, all units with 50+ spikes, found_low / found_thr60 | (real gio053 97.7-98%) | 91.8% / 89.7% (92 units) | 91.6% / 89.3% (109 units) |
| depth within 20 um | all | 92/92 | 109/109 |
| amplitude within 10% | all | 87/92, median error -3.4% | 104/109, median -3.3%, range -13.8% to -1.0% |
| noise SD, median measured / target | within 10% | 11.65 / 11.48 uV (+1.5%); 12 of 64 channels outside 10% | 11.64 / 11.48 uV (+1.4%); 11 of 64 outside 10% (max +16.5%) |
| same-channel pairs per 1,000 detections, simulated vs real, same window and depth | measurement only | 18.8 vs 22.8 | 19.9 vs 25.6 |
| detections followed by another within 0.5 ms (any channel), simulated vs real | measurement only | 24.8% vs 46.8% | 24.8% vs 49.2% |
| clip overlap within 100 um of the clip's peak contact, other planted spike in the clip / other detection on the same stream | real 65% | 8.4% / 40.4% | 8.4% / 40.2% |

Notes on the rows that miss or are not pass/fail:

- The five units below -10% in amplitude (727 s: units 215, 248, 256, 259, 403) are all low-amplitude and measure low.
  The cause of the -3.3% median bias is unknown. It cannot be band-pass attenuation: the library amplitudes are already
  measured after the extraction's band-pass (ruling R1). The 64-contact median reference (next note) is one
  hypothesis, untested.
- The 2-block extraction changes two rules of the real pipeline. (1) The `streams_median` reference
  (`resolve_public.py`, the `streams_median` branch; pinned by `test_nwb.py`) is the median of the kept stream
  contacts, which here are the 64 contacts at 1000-1640 um, against 319 on the real session. Its effect is not
  measured. (2) The coincidence filter removes chains of detections within 40 us that span more than 33% of the
  streams: 4 or more of the real session's 10, but both of the simulation's 2. At 727 s it removed 7,136 of the
  339,941 block detections in the window (2.1%; 1,788 of 85,134 at 180 s), as many as there are 40 us chains spanning
  both streams (my recount from `work/sg*_det.npz`), and the whole-shank cache dropped 6,968 of 340,201 detections as
  probe-wide (2.0%). The real whole-shank cache drops 610 of 3,728,619 (0.016%, Task 7 report).
- Low-amplitude units drive the all-units recall: units of 0-60 uV recall 58.6% and 60-80 uV 79.1% at 180 s.
- Same-channel doubles are a measurement with no pass or fail (ruling R15). The real rate includes two neurons firing
  within 0.5 ms (second-to-first amplitude ratio 1.07 real vs 0.67 simulated), so it is an upper bound on the
  detector's own doubles. At 180 s, 60.8% of the 1,139 isolated same-channel duplicates come from template 25
  (`truth.json`, `same_channel_duplicates.attribution`; 1,909 duplicated planted spikes in all, of 78,461).
- The clip-overlap target of 65% has no stated definition in the plan, and the two simulated definitions (8.4%, 40.4%)
  both fall below it. This is open (Task 6 report). Before the depth gate, which counted planted spikes anywhere on
  the 640 um and other detections anywhere on the 320 um stream, they were 27.9% and 44.6%.

### Whole-shank cache reproduces the real one (Task 7, `SDD/task-7-report.md`)

`scripts/build_whole_shank_cache.py` run on the real gio053 session reproduces the real `cache_thr60.npz` exactly:
3,674,401 spikes, identical times, channels, contact locations, track graph, `sort_groups`, and 0 of
3,674,401 x 319 mark entries differing. The noise file is not byte-equal (the repo estimator subtracts the mean): the
SD ratio is 0.9986 to 0.9996 and the max covariance difference is 0.0014 of the maximum.

### Diagnostics ports reproduce the real logs (Task 8, `SDD/task-8-report.md`)

| original log | cells | result |
|---|---|---|
| `dependence_2_2_640_l10.log`, main rows (real, independent, blocks, by lap, model x 5 windows) | 50 | all equal to printed precision |
| `dependence`, subset rows | 80 | 79 equal; one boundary cell pinned at the unrounded value (2.9951 vs printed 2.99) |
| `hash_info_2_1280.log` and arrays in `hash_shank_f2_K1280.npz` | full table | equal; 34.9 / 151.7 bits/s |
| `hash_info_2_640_l10.log` | full table | equal except one boundary cell (0.010053 vs 0.0100) |
| `depth_test_2.log` | every row | equal |

The by-lap and model rows need the original's stored GPU component labels; the port's own float64 components agree
in 99.946% of spikes, and with them by-lap differs by 0.01 in 2 cells and model by 0.01 in 3. Three mutations of the
ported code each made their hard test fail.

## 3. Decodes on the 180 s session

Median loop error in cm, 2 ms bins, speed above 4 cm/s, contiguous fifths as `decode_public` (files
`SIM/phaseA/truth_decodes/fold{0..4}.json`, 92 units with 50+ spikes).

| fold | oracle | sorted, true identities | chance (sorted decode, median) |
|---|---|---|---|
| 0 | 5.57 | 12.79 | 121.6 |
| 1 | 5.39 | 11.12 | 168.3 |
| 2 | 4.24 | 12.45 | 100.1 |
| 3 | 5.12 | 10.36 | 35.1 |
| 4 | 4.57 | 11.35 | 42.0 |

Clusterless, whole shank (`SIM/phaseA/clusterless_decodes/whole_shank_f2.json`), fold 2 only, on decode_loop's 4,235
bins: oracle 4.30, sorted 12.35, clusterless 18.75 cm (p75 7.69, 22.22, 36.74). The candidate is
`probe:64:geom:full:none:100@noise_covariances=measured,log_rate_smoothness_length=10.0,neighborhood_radius=260.0`,
fit 190.6 s on 4 cores. Files: `SIM/phaseA/truth_decodes_decode_loop_split/truth_split_f2.json`.

**Why 180 s is too short.** The real spikes of the same units, put through the same sorted recipe over the same 180 s
(`SIM/scratch/matched/{same,all}_f*.json`), give these loop medians:

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| real, same units (90) | 77.7 | 26.4 | 15.9 | 154.1 | 10.2 |
| real, all units (336) | 58.6 | 72.3 | 18.1 | 130.7 | 87.4 |
| simulated sorted | 12.79 | 11.12 | 12.45 | 10.36 | 11.35 |

Each simulated fold trains on 40 to 58 s of running, 1.8 to 3.1 laps, against 15 to 18 laps in the real 727 s decode
(ledger line, `SDD/progress.md`, entry for Eric's note of 2026-12-18; not re-derived for this report). Real data
under the same limit decodes worse than the simulation, so the 10-13 cm is set by training length. The oracle
(4.2-5.6 cm) shows that 3 cm place bins and 92 units limit even a perfect-field decoder.

## 4. Decodes on the 727 s session

Loop-distance median / p75, cm, five folds, 2 ms bins, speed above 4 cm/s, contiguous fifths
(`SIM/phaseA_full/RUN_REPORT.md` section (b); files `SIM/phaseA_full/truth_decodes/fold*.json` and
`SIM/phaseA_full/real_control_repo/{same,all}_fold*.json`). Oracle and simulated sorted use the 109 units with 50+
spikes; real "same" is the 110 unit ids of the simulation; real "all" is 398 units. The real columns come from
`scripts/decode_sim_truth.py SIM/phaseA_full FOLD OUT --real-spikes {same,all}`, which takes the spikes from
`/cumulus/edeno/lowocc/benchmark/public/decode/units_gio053.npz` (SHA-256 recorded in each JSON) and moves them by the config's `window_s[0]` (0 s
here). It reproduces the earlier scratch-script results in `SIM/phaseA_full/real_control/` exactly: the same decoded
positions in every bin of all ten runs. The 180 s real control (`SIM/scratch/matched/`) still comes from the scratch
script.

| fold | oracle | simulated sorted | real, same 110 | real, all 398 | chance (loop) | `decode_public` real (linear) |
|---|---|---|---|---|---|---|
| 0 | 5.09 / 8.92 | 6.99 / 11.98 | 22.97 / 109.61 | 13.66 / 99.60 | 112.5 | 14.5 |
| 1 | 5.11 / 8.84 | 7.22 / 12.26 | 8.41 / 19.51 | 5.95 / 11.94 | 138.0 | 6.2 |
| 2 | 4.84 / 8.59 | 7.06 / 12.32 | 6.98 / 13.70 | 5.33 / 9.77 | 130.6 | 5.5 |
| 3 | 5.42 / 9.46 | 6.84 / 12.24 | 6.99 / 13.58 | 5.42 / 10.04 | 123.9 | 5.5 |
| 4 | 5.34 / 9.41 | 6.84 / 12.59 | 9.78 / 28.63 | 6.44 / 12.21 | 152.4 | 6.7 |

- The real-all linear medians (14.52, 6.22, 5.51, 5.49, 6.66) reproduce the real `decode_public` values, so the control
  recipe is sound.
- On folds 2 and 3 the simulated sorted error equals the real same-110 error to within 0.2 cm. On folds 0, 1 and 4
  the real same-110 error is 1.2 to 16 cm higher than the simulation's (22.97, 8.41, 9.78 vs 6.99, 7.22, 6.84). The
  simulation does not reproduce the real fold-0 outlier (p75 about 100 cm in the real data).
- Real all is 1.65 and 1.57 cm better than real same-110 on folds 2 and 3 (6.98 vs 5.33, 6.99 vs 5.42).
- Oracle < simulated sorted in all five folds.

Clusterless on folds 2 and 3, on decode_loop's bins (`SIM/phaseA_full/clusterless_decodes/whole_shank_f{2,3}.json`,
`SIM/phaseA_full/truth_decodes_decode_loop_split/truth_split_f{2,3}.json`), one fit per fold, K = 64, 100 iterations,
nothing tuned:

| fold | scored bins | oracle | sorted | clusterless, full | clusterless, identity part | chance |
|---|---|---|---|---|---|---|
| 2 | 34,745 | 4.83 / 8.58 | 7.04 / 12.33 | 12.15 / 24.18 | 12.08 / 23.47 | 130.0 |
| 3 | 33,990 | 5.44 / 9.45 | 6.84 / 12.25 | 12.46 / 23.13 | 12.25 / 23.51 | 122.5 |

Clusterless minus sorted is +5.1 and +5.6 cm at the median and +11.9 and +10.9 cm at p75. At 180 s the fold-2 gap was
+6.4 cm (18.75 vs 12.35). Folds 0, 1 and 4 of the clusterless decode were not run. The truth numbers on decode_loop's
bins differ from the contiguous-fifth numbers by up to 0.2 cm because the bin lookup differs.

## 5. Caveats that limit Phase A

**Template reuse.** The smoke library has 26 templates (13 models x 2) for 110 units; 19 are used, template 4 by 39
units, and 87 of 110 units share a footprint (template plus shift) with another unit; 65 same-template pairs sit at
the same depth with amplitude ratio at most 1.2 (ledger entry from the side-agent check; re-counted from both manifests, which carry the same
matches). Units with the same footprint at nearby depths are nearly indistinguishable by mark, so clusterless is
penalised more than it would be with distinct neurons. Every clusterless gap in this report is provisional.
Sorted and oracle decodes use true identities and are unaffected. Eric decided this waits for Phase B, whose
library must give nearby units distinct footprints.

**Diagnostics formula.** The real fits have no background term beta q(m). The simulation diagnostics script
therefore defaults to the real formula (`--background none`) and records the choice as `evidence_formula` in its JSON.
The evidence formula with the package background (`--background package`) is also stored. It changes the independent
and model rows slightly and the matched hash share from 0.630 to 0.619 (`SIM/data/gio053_sim_phaseA_L0/diagnostics/phaseA_f2.json` and `phaseA_f2_package.json`).

**Hash share.** Each planted spike claims one detection within 0.5 ms and 100 um of its unit's peak contact, the
one nearest that contact in depth, then in time (`mearec_sim.truth.pair_detections_to_planted`). With that pairing,
18.0% of detections are second detections of a planted spike, 81.6% are a planted spike's own detection, and 0.45%
have no planted spike in reach (`phaseA_f2.json`, `truth_labels`). The simulated hash share is 0.620 by truth labels
and 0.630 by the real matching rule. Most of the simulation's "hash" information comes from the planted neurons' own
second detections, not from unsortable neurons. The value is one held-out lap (8.5 s of running time, 3,981 running
spikes): a ratio of small, nearly cancelling bits-per-second sums (all spikes 15.9 bits/s; by truth labels the sorted
100-150 uV band -16.2 and the 150+ band +16.6). Do not compare it with the real 0.23 (K1280) or 0.41 (l10). The same
one-lap limit makes the by-lap shuffle equal to the independent shuffle. The evidence-weight ratio real/independent at
10 ms is 0.36/0.53 = 0.68 in the simulation, against 0.24/0.58 = 0.41 on real gio053 as quoted in the Task 8 report.
Before the final fix wave the pairing had no depth gate and took the nearest detection in time on any contact; it
gave 81.5% / 18.1% / 0.36% and a truth hash share of 0.552 (0.552 with the package formula too, now 0.609).

**Provenance of the real "about 20% hash".** It comes from `hash_info_2_1280.log`, the K1280 fit: 34.9 / 151.7 bits/s =
0.23. The l10 K640 fit (`hash_info_2_640_l10.log`) gives 92.4 / 225.5 = 0.41. The brief for Task 8 named the near fits
`near_f{2,3}_K640.pkl`, but the logs were made with `l10_f2_K640.pkl` (Task 8 report, concern 1).

**Other limits.**

- L0 has no hash, drift or overlap, so it cannot show what those cost clusterless.
- The simulation has no units or detections at rel_y below 1000 um, so the diagnostics' 0-1 mm depth-band rows are empty.
- The sorted fit warns about a 401 cm tracking step (the loop wrap); not checked further, likely harmless for a loop
  decode.
- The oracle uses the stored target rates. The generator draws at the refractory-compensated rate rho / (1 - rho
  tau) and then removes spikes within tau = 2 ms, which brings the rate back to rho (exactly for a constant rate, to
  first order for a field), so the stored rates are the planted spikes' rates. The roughly 9% difference at the
  largest field's peak (42.6 Hz, Task 5b report) compares the drawn rate before the removal.
- Speed and the track graph are borrowed from the real session (position is asserted equal).
- The simulated NWB position is the real animal's, so the simulation reuses the real path.

## 6. Timings and resources

All CPU. Hosts are those recorded in the manifests and run reports.

| run | host | wall | peak memory |
|---|---|---|---|
| smoke_v2 template build (26 templates, serial, 16 cores pinned) | breeze | 713.7 s | 807 MB largest process (`SIM/templates/smoke_v2/manifest.json`) |
| `phaseA` generation | virga-05 | 572.4 s (targets 1.5, spike trains 0.5, noise calibration 55.4, `gen_recordings` 230.1, ADC delay and write 283.1) | 34,810 MiB (36.5 GB) |
| `phaseA_full` generation | virga-05 | 2,032.5 s (targets 1.9, spike trains 2.3, calibration 55.6, `gen_recordings` 905.2, ADC delay and write 1,064.0) | 138,026 MiB (144.7 GB) |
| `phaseA` extraction (resolve to unit_match) | virga6 | resolve 2.6 s, preprocess 75 s, extract 14.7 s per stream, features 35-39 s, all steps rc 0 (Task 6) | 7.4 GB (preprocess) |
| `phaseA_full` extraction | virga6 | resolve+preprocess 3:13, extract 0:30, features 1:07 / 0:55, truth reports 0:18 + 0:02 | 7.2 GB (preprocess) |
| `phaseA` truth decodes, 5 folds | breeze | fit about 2.6 s and predict about 3 s per fold | not recorded in a file |
| `phaseA_full` truth decodes, 5 folds | virga4, cores 0-3 | about 21 s each | 1.6 GB |
| real control, 5 folds x 2 | virga4, cores 4-7 | about 17 s each | about 1.5 GB |
| whole-shank cache, 727 s | virga6 | 0:40 | 5.7 GB |
| whole-shank cache, real session (reproduction test) | virga2 | 16.6 min (6.7 min user) | not recorded |
| `phaseA` clusterless fold 2 | breeze, 4 cores | 3.3 min (fit 190.6 s) | not recorded |
| `phaseA_full` clusterless fold 2 | virga4, cores 8-11 | 14:51 (fit 879 s) | 3.7 GB |
| `phaseA_full` clusterless fold 3 | virga4, cores 12-15 | 19:36 (fit 1,163 s) | 3.5 GB |
| diagnostics, 180 s fold 2 | virga6, 4 cores | 3:58 wall, 401 s user | 2.9 GB |
| diagnostics real-log reproduction tests | virga7, 4 cores | 8:14 to 8:51 wall (17 tests) | 6.0 GB |

Peak-memory units: the two generation rows are manifest `peak_rss_mb`, which is MiB (shown with the decimal-GB
conversion); the 807 MB template row is also MiB. The other rows are the run reports' "GB" from `/usr/bin/time`,
whose unit (GB or GiB) is not stated there, so read them as approximate.

Sources: manifests, `SIM/phaseA_full/RUN_REPORT.md` (hosts, tmux sessions, wall times), and the Task 5-8 reports. No
GPU was used. `/cumulus` writes ran at 230 and 236 MB/s from virga-05 and below 1 MB/s from breeze, which is why
generation ran on virga (ruling R6). No loadavg or memory limit of a virga host is recorded in the files used.

## 7. Extrapolated CPU cost

### (a) The full template library

Assumed count: **398 templates, one per sorted unit.** 398 is the number of units in the real units table with 50+
spikes in the 727.1 s window across the whole 3.2 mm shank (`SDD/task-2-report.md`; the same 398 is the unit factor in
the generation manifest's `extrapolation` block). One template per unit is the simplest rule that gives no two units
the same template, so no shared (template, shift) footprints, which Phase B requires. A cheaper floor exists: 398
units over 3.2 mm is about 125 units per mm, so a 0.4 mm neighbourhood holds about 50 units (my arithmetic, not a
measurement), which already exceeds the 26 templates in the smoke library; but matching also needs a template near
each unit's depth and amplitude, and I did not measure how many that takes. The library would still draw only on the 13
bundled L5 cell models; distinct footprints come from random soma position and orientation, not from 398 morphologies.

Per-template cost rests on two measurements, neither a bound:

- Smoke build, `SIM/templates/smoke_v2/manifest.json`: 713.7 s for 26 templates (27.45 s per template; the first model,
  L5_BP, took 253.5 s, against 90.1 s in the earlier v1 build, so it carries a cold-cache cost). Per-model wall for two
  templates runs from 19.6 to 39.9 s apart from L5_BP; the sum of per-model walls is 633.0 s.
- Marginal cost of an extra template: 28.8 s for one L5_STPC template against 29.6 s for two, in the v1 build
  (`SDD/task-1-report.md`). That is about 0.8 s per extra template. It is one pair of runs on one model and was not
  measured beyond n = 2, and 0.8 s is within run-to-run noise, so it is neither a floor nor an estimate.

| scenario | assumption | serial CPU time |
|---|---|---|
| scenario 1: small marginal cost | fixed per-model cost as in the smoke build (713.7 s) plus 0.8 s for each of the 372 extra templates | 1,011 s, about 17 min |
| scenario 2: no economy of scale: 398 x 27.45 s | 10,926 s, about 3.0 h |
| sensitivity: a pool of 1,194 (3x) templates for matching | same two scenarios | 1,648 s (27 min) to 32,778 s (9.1 h); the factor 3 is my choice, not sourced |

Serial because the smoke build ran one model at a time on pinned cores. Models run in separate subprocesses, so a
parallel build over models is possible, but its speedup was not measured. Peak memory per process was 0.8 GB at n = 2
and is unmeasured at 30 templates per model. Whether MEArec rejects templates below the `min_amp` cut (planned lower
than 50 uV for Phase B) at this scale is unmeasured: no rejections were seen at n = 2. Scenario 2 (3.0 h) can be exceeded
if MEArec rejects and retries templates; plan around it until a 10-template run on one model gives the marginal cost.

### (b) A 727 s x 3.2 mm recording with the full sorted population (398 units)

Source: the `extrapolation` block of `SIM/phaseA_full/manifest.json`, which scales this run's stages: MEArec setup
fixed, template preparation x units, convolution x units, noise x 1 (duration factor 0.99997), ADC delay and write x 1,
calibration fixed.

| stage | this run (110 units, measured) | 398 units (extrapolated) |
|---|---|---|
| `gen_recordings` | 905.2 s | 1,835 s |
| ADC delay and write | 1,064.0 s | 1,064 s (about 18 min: the NWB has 384 channels at any depth range) |
| noise calibration | 55.6 s | 55.6 s |
| total | 2,032.5 s | about 2,955 s plus about 4 s of target and train generation, **about 49 min** |

The full-run estimate adds only the convolution stage (337 s measured, 1,219 s scaled) and the template stage (18.3
to 66 s). Disk (manifest): MEArec memmaps 33.5 + 33.5 + 34.7 GB, NWB 16.8 GB.

**Check against the measured 727 s x 640 um run.**

- The 180 s run predicted this run's total as 1,963 s (my recomputation from the 180 s manifest stages: setup 42.7 +
  templates 12.3 + convolution 79.9 x 4.039 + noise 95.2 x 4.039, plus write 283.1 x 4.039, calibration 55.4 and
  targets 2.1). The measured total is 2,032.5 s, 3.4% higher. The errors cancel: `gen_recordings` was 905 s against 762
  s predicted (the MEArec setup stage grew from 42.7 s to 166.9 s, 3.9x, though the model holds it fixed), and the
  write stage was 1,064 s against 1,143.5 s predicted.
- So the setup stage scales with duration. If it also scales with units, the 398-unit total rises by 167 s x
  (3.618 - 1) = 437 s, to about 3,392 s, **about 57 min**. This is the largest assumption not tested by any run; no run
  varied the unit count.
- Convolution x units and template preparation x units are likewise untested: the 110-unit runs give the duration
  scaling (convolution 79.9 s to 337.0 s for 4.04x the duration, 4.2x) and no unit scaling.

**RAM.** The manifest's analytic model (`single_chunk_ram_gb`, from MEArec 1.11.0's code) gives, for one chunk:

| term | formula | 727 s, 110 units | 727 s, 398 units |
|---|---|---|---|
| convolution | (3 x 4 x 384 + 2 x 4 x units) bytes per sample | 119.7 GB | 170.0 GB |
| uncorrelated noise | 16 x 384 bytes per sample | 134.0 GB | 134.0 GB |
| memmap pages (file-backed, reclaimable) | (2 x 4 x 384 + 4 x units) bytes per sample | 76.6 GB | 101.7 GB |

The stored peaks are MiB (`provenance.peak_rss_mb` is `ru_maxrss` / 1024): 138,026 MiB for this run, which is 144.7
GB (decimal), and 34,810 MiB for the 180 s run, which is 36.5 GB. Against the noise terms (134.0 and 33.2 GB) the
measured peaks are 8.0% and 10.0% above; against this run's convolution term (119.7 GB) 20.9% above. So the noise
term is confirmed to within 8-10% at two sizes, not 3%, and the convolution term is not tested at all: it is below the measured peak at 110 units and only exceeds the noise term
beyond 192 units (set by the formulas). At 398 units the convolution term is the peak: **about 170 GB analytic, about 184 to 187 GB
with the 8 to 10% overhead measured on the noise term (170.0 x 1.08 and x 1.10).** Each added unsorted unit adds 174 MB in memory (2 x 4 bytes x 21.8 M samples) and
87 MB in a memmap (Task 5 report). The unsorted population is not included in any figure above. MEArec renders in
one chunk because chunking makes the jitter copies differ across chunk edges (ruling R8); a chunked render would
lower the RAM but change the voltage at chunk boundaries.

## 8. Open items for Phase B

The ledger (`SDD/progress.md`) holds 43 deferred-minor lines, one bundled 5b line listing five more, and one carried
to Task 5, about 49 items. The groups and counts below are my own sorting of those lines, approximate:

| group | count (approx.) | examples |
|---|---|---|
| Hard-coded absolute paths and missing skips in tests and scripts | 9 | `/cumulus` paths in tests (Tasks 1, 3, 4), `EXTRACTION_HELPERS` build-script path, session-specific defaults (`window_s`, `FULL_DURATION_S`) |
| Edge cases that raise or divide by zero | 8 | `amp_uv == 0`, empty planted array, `recall_summary` with no spikes, `pair_detections_to_planted` with one detection, NaN written into JSON |
| Test strength | 8 | seed-dependent rate test, refractory test blind to missing compensation, chunk-edge tests with own block sizes, `template_lobes`, `--split-dataset`, and the noise file untested |
| Provenance and reproducibility | 7 | seed = S + index among `--models` (not stable per model), `merge_models` copies the first part's info, noise-target input recorded by path only, `register_np1_probe` writes into the package directory, non-atomic `truth.json` rewrite |
| Measurement definitions | 7 | clip-overlap tolerance wider than the clip, 0.5 ms float edge, doubles counted once per stream, unit selection [lo, hi] vs noise channels [lo, hi), window end subtracting t[0] |
| Duplicated code and docstrings | 5 | tile/reshape state logic copied from `score_loop_fold`, duplicated `sys.path` appends, private `_count_within` import, evidence quoted in a docstring (`decode_sim_truth.py:12-13`) |
| Diagnostics port | 5 | boundary cell pinned at 1e-4 not 1e-5, `-inf` intensity without background, empty-group NaN, one held lap so by-lap equals independent, 401 cm step warning |

The final fix wave closed some of these: `pair_detections_to_planted` with one detection or empty planted spikes,
`template_lobes` untested and its reliance on caller-sorted spikes, the noise-target input recorded by path only,
the clip-overlap tolerance wider than the clip, doubles counted once per stream, the private `_count_within`
import, the evidence quoted in `decode_sim_truth.py`'s docstring, and the `-inf` intensity without background. The
counts above are from before it.

**Phase B prerequisites from the final whole-branch review.** These are Phase B design work, left for Eric to see
first, and not implemented:

- **One-to-one template matching.** The matcher can give many units the same template and shift; Phase B needs a
  one-to-one matcher, a gate on template reuse before any layer is generated, and `footprint_y_um` made a required
  argument of `match_templates`.
- **Build seeds and probe name.** Template build seeds are `S + index among --models`, and the NP1.0 probe YAML is
  written under one name into the MEAutility package folder; parallel builds need per-model seeds and a
  per-process probe name.
- **Score the stored fit.** `sim_diagnostics.py` refits the clusterless model on CPU and asserts a CPU backend; Phase
  B should score the stored GPU fit instead.
- **Extraction depth range.** Every Phase B extraction runs at depth range 0-3200 um, so the median reference and
  the coincidence rule are the real session's (section 2, notes).

Items that affect Phase B's design:

1. **Template diversity.** The library must give nearby units distinct footprints; check the reuse statistics
   before generating any layer (Eric's ruling, ledger). All clusterless gaps stay provisional until then.
2. **Memory and time of one-chunk rendering.** About 170 GB analytic, 184 to 187 GB with measured overhead, at 398
   units, set by ruling R8. `mearec_stages_s` indexed MEArec's printed stage markers before the NWB was written, so a
   missing marker raised `KeyError` and lost the whole render, not only the manifest. The final fix wave records a
   missing stage as null, after the write.
3. **Seeds.** Template seeds depend on the position among `--models`, so a different model list reshuffles a
   library (a review prerequisite above). The `templates` and `spiketrains` seeds are recorded but have no effect
   once selection and generation are bypassed. Generation now refuses uncommitted code under
   `src/clusterless_high_d/mearec_sim` unless `--allow-uncommitted`, and the manifest records the changed paths, the
   digest of `git diff HEAD`, the host's CPU count and RAM, and the digests of the noise-target inputs.
4. **Speed at full size.** `apply_refractory` is a Python loop, and position is read whole; neither matters at 110
   units and 727 s, and both are unmeasured at 398 units.
5. **Diagnostics need more than one held lap.** The hash share and the evidence-weight rows use one 8.5 s lap, and
   the by-lap shuffle cannot differ from the independent one. Use folds 2 and 3 over the full session at B3.
6. **Hash and unsorted units.** L0 has none; the unsorted population is unsized and adds 174 MB each in RAM. The
   truth matching reads `processing/ground_truth/unsorted_units` when the NWB has it.
7. **Clusterless coverage.** Folds 0, 1 and 4 were not run; the clusterless fit was one fit per fold with nothing
   tuned.
8. **Real-recording measurements the checks lean on.** The real clip overlap definition (65%), the amplitude bias of
   -3% median, and 11 noise channels outside 10% are open; the noise target estimator is the extraction's own
   spike-excluded SD (ruling R7).
9. **Rulings that carry forward.** R7 (noise target), R8 (one chunk), R9 (footprint limit 0-3200 um, spill onto noise
   contacts intended), R11 (lag bound 5 samples), R12 (sorted recipe), R15 (doubles are a measurement), R16 (same
   held-out bins for all arms), R17 (CPU only for Phase A).
10. **GPU.** Phase B budget is about 35 GPU hours (Eric, 2026-12-18); stop and report if smoke fits show the estimate
    off by more than half. Launch scripts gate on idle GPUs themselves.

## Reproducing the 727 s results

From the committed inputs: `configs/sim/phaseA_full.yaml` (generation), `configs/sim_specs/phaseA_full.yaml`
(extraction spec), the registry entries `sim_phaseA_full` and `sim_phaseA_full_whole_shank` in
`configs/comparison_datasets.yaml`. The commands are in `SIM/phaseA_full/RUN_REPORT.md`, section Commands. Seeds in the
config are 11, 12, 13, 14 and 15, the same as the 180 s run.
