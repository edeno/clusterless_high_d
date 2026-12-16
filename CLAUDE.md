# CLAUDE.md

Start with `README.md`: what each part does, how to install, and the scoring rules.

## Layout

```
configs/comparison_datasets.yaml   recordings the comparison can load (lab ones: see README)
configs/datasets.yaml              Spyglass sessions, for data_loaders
configs/grids/                     job grids for `python -m clusterless_high_d.comparison launch`
src/clusterless_high_d/
    comparison/                    candidates, recordings, scoring, jobs, reports
    waveforms/                     detection, noise, PCA features, added overlap
    simulation.py                  sessions with known place fields
    data_loaders/                  position and spikes from Spyglass
    decode.py cv.py evaluation.py marks.py   KDE decodes of Spyglass sessions
scripts/                           one command per task, thin wrappers over the package
docs/                              how-to notes; docs/superpowers holds designs and plans
results/                           gitignored outputs
```

`SPYGLASS.md` describes Spyglass conventions.

## Rules

- Reusable code goes in `src/` with a test, not in loose scripts or notebooks.
- Choose between likelihoods on held-out electrodes (`comparison.held_out_electrodes`).
  Distance from the animal is a check: theta sequences and replay are real departures.
- An electrode is one physical shank or tetrode. Fit features on training spikes only.
- New PCA code uses `waveforms.features`, which scales by measured noise. `marks.py`
  scales by the spikes' own spread and is kept for the KDE decodes.
- Changing the `non_local_detector` pin can change results. Run all tests, and say so in
  the commit.
- Register unpublished recordings in the lab registry named in the README, never here.
- This repository's GitHub remote is public. Do not push unpublished recording details,
  credentials or results.

## Commands

```bash
uv run pytest --no-cov                  # no Spyglass, real data or GPU needed
uv run ruff check <files you changed>
uv run ruff format <files you changed>
```
