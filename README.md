# clusterless_high_d

Tests which clusterless likelihoods from `non_local_detector` decode best on recordings
with many contacts per shank, and holds the tools that make the recordings comparable.

| Part | What it does |
|---|---|
| `clusterless_high_d.comparison` | Fits and scores likelihoods on held-out data, with a job runner and reports (below) |
| `clusterless_high_d.waveforms` | Spike detection, noise, whitened PCA and added overlap ([docs](docs/waveforms_and_loop_tracks.md)) |
| `clusterless_high_d.simulation` | Sessions with known place fields and recorded waveforms ([docs](docs/waveforms_and_loop_tracks.md)) |
| `clusterless_high_d.data_loaders` | Position and spikes from Spyglass |
| `clusterless_high_d.decode`, `cv`, `evaluation`, `marks` | Two-state (continuous, fragmented) decodes of Spyglass sessions with the KDE likelihood, bandwidth selection and error measures |

Use `comparison` to choose between likelihoods. Use `decode` for a quick 2D decode of a
session straight from Spyglass.

## Install

Needs [uv](https://github.com/astral-sh/uv) and Python 3.10 to 3.12.

```bash
uv sync --extra dev
uv run pytest --no-cov
```

`pyproject.toml` pins the `non_local_detector` commit. The loaders need a Spyglass
connection, and the tests do not. Keep credentials in environment variables or a gitignored
`.env.local`, never in git.

## Scripts

| Script | What it does |
|---|---|
| `python -m clusterless_high_d.comparison` | Runs, launches, checks and reports comparison jobs |
| `scripts/score_held_out_electrodes.py` | Scores fitted runs on shanks they did not see |
| `scripts/build_pca_features.py` | Fits PCA features on one fold's training spikes |
| `scripts/decode_loop.py` | Decodes one fold of a loop track |
| `scripts/add_overlap.py` | Adds overlapping spikes to recorded clips |
| `scripts/simulate_loop_session.py` | Simulates a loop session |

## Decode a Spyglass session

```python
from clusterless_high_d.data_loaders import load_position, load_spikes_by_area
from clusterless_high_d.decode import run_contfrag_decode

file = "my_session_.nwb"
position = load_position(file, "my interval")
spikes = load_spikes_by_area(file, position.index.to_numpy())
results, detector, environment = run_contfrag_decode(
    position, spikes, area_match="CA1", modality="clusterless", speed_threshold=4.0
)
```

`configs/datasets.yaml` lists Spyglass sessions with the names the loaders need, and
`configs/comparison_datasets.yaml` lists the recordings the comparison can load.

## Held-out likelihood comparison (`clusterless_high_d.comparison`)

Scores clusterless likelihoods from `non_local_detector` on real recordings, fold by fold,
with provenance on every number. It replaces the November scratch harness
(`/cumulus/edeno/lowocc/pr271/detsel_rs58.py`, `eval_metrics.py` and its job scripts) and
implements the primary score of `docs/superpowers/specs/2026-11-09-probe-likelihood-evaluation-design.md`
(the plan's `flat-referenced-score` package, without nested selection).

### Scoring rules

**Primary score:** held-out marginal log likelihood of the full detector (fit on the
training bins, each held-out run predicted separately, no EM) minus that of *the same
model with its position dependence removed*, in nats/s (`information_per_second`) and
nats/spike (`information_per_spike`).

The position-free reference is fixed by the likelihood family, not chosen per run:

| family | algorithm | primary reference | cross-check |
|---|---|---|---|
| `kde` | `clusterless_kde` | refit with `position_std=1e4` | – |
| `markglm` | `clusterless_mark_glm` | frozen-mark flat | refit with `log_rate_prior_std=1e-3` |
| `probe` | `clusterless_probe_mixture` (PR #271) | frozen-mark flat | not allowed |
| `flow` | `clusterless_flow_mixture` (PR #272) | frozen-mark flat | not allowed |

*Frozen-mark flat:* a copy of the fitted model in which every component's rate map is
replaced by its mean rate over the training trajectory. Model and reference then have
exactly the same mark density, so their difference is position information only.

*Why not a refit flat for every model:* the probe and flow mixtures learn their mark model
by EM jointly with position. Refit without spatial tuning, they converge to a different
mark density, and the score then mixes a mark-model difference into "position
information" (this inflated one RS58 fold by about 57 nats/s). The KDE refit keeps the
same kernels on the same spikes, and the mark GLM fits its mixture to marks before any
rate map, so their refit flats share the mark model; for the mark GLM the two references
agree to 0.17 nats/s on RS58 fold 1, and both are reported.

Supporting, descriptive outputs: Local-state information and bits/spike (against the same
reference), 50%/95% HPD coverage and median MAP error of `p(x | non-local)` while running,
non-local fraction while running (theta sequences make this legitimate: it is not a
score), state occupancy, fit and predict seconds, peak device memory, the encoding's EM
diagnostics.

### Choosing between likelihoods: held-out electrodes

The primary score changes meaning with the marks and the spike threshold, so it cannot
rank models that use different ones. `comparison.held_out_electrodes` uses one fixed
target instead: a decoder sees every other shank, and a fitted *judge* scores its posterior
by how well it predicts the spikes of the rest. Both directions are summed, and the
judge's position-free copy scores 0.

```bash
$PY scripts/score_held_out_electrodes.py scores.json \
    --judge <run dir> --decoders <run dir> <run dir> --rate-dataset <dataset>
```

The runs need `save_model: true` and must share one fold. Read two numbers:

- `identity_running`: which spikes fired, given how many, while the animal runs.
- `rate_adjusted_all`: everything, after telling every decoder the shared firing rate.

`full` and `count` mostly reward following the shared rate, so do not choose models by
them. Repeat with a second kind of judge, because the ranking can depend on it. Each
electrode must be one shank, with marks computed shank by shank: marks that pool shanks
let a decoder see its target, and the code cannot detect that. Leave out electrodes that
share a shank with `--exclude`.

### Running

The package under test comes first on `PYTHONPATH`; every result records its path, a
digest of its source tree and its git state. On breeze/zephyr, with a worktree of this
repo at `$WT` and the venv of the main checkout:

```bash
export PYTHONPATH=/cumulus/edeno/lowocc/pr271/pkg/src:$WT/src   # nld tree under test first
PY=/cumulus/edeno/clusterless_high_d/.venv/bin/python

# one job (claims its run directory; skipped if it already exists)
$PY -m clusterless_high_d.comparison run --dataset rs58_ep6 --fold 1 \
    --candidate markglm:32 --diagnostics decomposition,per_electrode \
    --results-root /cumulus/edeno/probe-eval/results/likelihood-comparison

# a grid, from the host it runs on: one tmux window per idle GPU (nvidia-smi),
# capped by --max-slots and by free cores / --threads
$PY -m clusterless_high_d.comparison launch configs/grids/rs58_regression.yaml \
    --session comparison --max-slots 3 --threads 8 --dry-run   # drop --dry-run to start
ssh zephyr "cd $WT && PYTHONPATH=$PYTHONPATH $PY -m clusterless_high_d.comparison launch ..."

$PY -m clusterless_high_d.comparison status configs/grids/rs58_regression.yaml
# from the laptop: poll until done; ssh failures are retried, never counted as outcomes
uv run python -m clusterless_high_d.comparison wait configs/grids/rs58_regression.yaml --host breeze
$PY -m clusterless_high_d.comparison report /cumulus/edeno/probe-eval/results/likelihood-comparison \
    --baseline markglm:32 --out report.md
```

A grid YAML holds `name`, `results_root`, `folds`, `candidates` (strings, or mappings with
`candidate` and per-candidate settings such as `diagnostics`, `references`, `save_model`)
and any job default (`dataset`, `n_folds`, `scheme`, `matmul_precision`, ...). See
`configs/grids/rs58_regression.yaml`.

**Run directories.** Each job holds exactly one candidate and writes to
`<results_root>/<dataset>/<scheme><n_folds>-fold<k>/<candidate>-<digest>/`: `claim.json`,
`run.log`, then `result.json` (written last) or `failed.json` (traceback), plus
`model.pkl` and one file per diagnostic when asked for. The digest covers everything that
changes the numbers (candidate, references, diagnostics, matmul precision, loaded model),
so two spellings of one candidate share a directory and different settings never do. A job
refuses a directory that is not its own tag, and `report` refuses a result whose directory,
recorded job and scored candidate disagree.

**Claims and resuming.** Creating the run directory claims the job (`mkdir` is atomic on
`/cumulus` and across hosts; file locks are not). A launch never starts a job whose
directory exists, so relaunching a grid resumes it, and slots on breeze and zephyr can
share one grid. To retry an incomplete or failed job, delete its directory.

**Launches are immutable.** A launch writes its job files, `env.sh` and a copy of the
runner script into `<results_root>/launches/<grid>-<time>-<host>-<pid>/` and makes them
read-only. Editing the code or rerunning a launch cannot change a running job. (Bash reads
a script as it runs, so overwriting a running wrapper once made jobs execute a fragment of
the new file.) Jobs run under `nice`, with BLAS/OpenMP threads capped (`--threads`),
`XLA_PYTHON_CLIENT_PREALLOCATE=false` and one GPU each; a `cpu` slot hides the GPUs.
Every job appends one line to `<results_root>/progress.log`.

**Precision.** `matmul_precision` defaults to `highest` (full float32), as the design
requires. The November runs used JAX's default (TF32 on A100s); set
`matmul_precision: default` to reproduce them.

### Adding a dataset

Add an entry to `configs/comparison_datasets.yaml` naming a registered loader and its
arguments. The `clusterless_cache_npz` loader reads the RS58 cache format (`time`, `xy`,
`speed`, `sort_groups`, `times_<i>`, `marks_<i>`, optional track graph arrays), an optional
geometry JSON (contacts in mark-column order) and an optional measured-noise `.npz`; a new
recording written in that format needs only the YAML entry. For another format, write a
function returning `build_recording(...)` and decorate it with
`@register_loader("<name>")` in `comparison/data.py`. `build_recording` puts any session on
the decode grid (bins at `arange(t0, t_end, bin_seconds)`, position interpolated) and checks
contact and noise shapes against the marks. Results record each input file's SHA-256 and a
fingerprint of the loaded arrays.

**Gaps.** Time when spikes could not be recorded must not count as silence. The cache's
`recording_gaps`, an entry's `artifacts` file and, with `max_tracking_gap`, long stretches of
lost tracking are left out of both training and scoring. A held-out stretch is decoded
straight through its gaps, with those bins marked as missing.

**Features per fold.** PCA features are fitted on training spikes, so each fold has its own
file. Put `{fold}` in `features` and the harness loads the right one; loading a file for
another fold is refused.

**Lab recordings.** This repository is public, so unpublished recordings are registered in
`/cumulus/edeno/lowocc/benchmark/comparison_datasets_lab.yaml` instead. Pass it with
`--registry` (or `registry:` in a grid). It leaves out the sessions reserved for final checks.

Noise covariances are measured with `comparison.noise.spyglass_sort_group_noise` (read-only;
it checks the traces reproduce the stored marks at the spike sample before sampling noise
away from spikes).

### Adding a candidate or likelihood

A candidate is a family plus `clusterless_algorithm_params`, written
`family@key=value,...` (extras separated by `,` or `+`; values parse as None, bool, int, float
or string; a string is always one candidate, never a list), positionally as in
November (`kde:24:2.0`, `markglm:32[:knot[:prior]]`,
`probe:<K>:<geom|nogeom>:<rank|full>:<tail_df|none>:<n_em>[:prior]`,
`flow:<K>:<geom|nogeom>:<noise|none>:<n_em>`, each with optional `@key=value` extras), or as
a YAML mapping with `family:`. `contact_positions=geometry` and `noise_covariances=measured`
take the recording's arrays. Parameter names are checked against the registered fit of the
`non_local_detector` build in use before anything is fitted; unknown names raise.

To add a likelihood family, add a `Family` to `FAMILIES` in `comparison/candidates.py`: its
algorithm name, a positional parser, whether its encoding is a component mixture
(`rate_coefficients`, `log_rate_maps`, `mark_mixtures`, `emission_design_info`; then the
frozen-mark flat and the decomposition work unchanged), its refit-flat overrides, and
whether that refit provably keeps the model's mark density. A family with neither a frozen
flat nor a mark-preserving refit cannot be scored until its reference is defined.

### Diagnostics

Ask for them per job (`diagnostics: [...]`); each writes a file in the run directory and a
summary into `result.json`.

- `per_electrode`: held-out Local LL predicted with one electrode's spikes at a time, for the
  model and its primary reference; exactly additive over electrodes.
- `decomposition`: identity vs multiunit information per electrode, from the model,
  `lambda_ek(x) -> Lambda_e(x) c_k / sum c` and the frozen flat. It evaluates each term as
  the detector's Local likelihood does and records how far it is from the detector's own
  Local LL (it should be float32 rounding).
- `mark_density`: held-out mark log density of the model's mixtures against its refit flat's.
- `pit`: per-channel 1-D marginal log score and PIT KS distance (Gaussian and probe mixtures).
- `within_unit`: burst and in-field amplitude effects per component.

### Tests

`uv run pytest tests/comparison tests/test_cv.py` runs the harness tests on simulated data
in seconds (no Spyglass, no real data, no GPU): candidate parsing, fold disjointness,
frozen flat against refit flat for the mark GLM (within 0.05 nats/s), decomposition
additivity and agreement with the detector, per-electrode additivity, provenance fields,
claims and the shared runner. On macOS create the environment with an arm64 Python
(`uv sync --extra dev --python cpython-3.12-macos-aarch64-none`).
