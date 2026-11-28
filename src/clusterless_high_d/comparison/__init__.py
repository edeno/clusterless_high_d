"""Held-out comparison of clusterless likelihoods on real recordings.

Modules
-------
data
    Recordings on a decode grid, the dataset registry and held-out splits.
candidates
    Candidate specifications, their references, and detector construction.
scoring
    The primary score against the frozen-mark or refit flat reference.
metrics
    Descriptive held-out metrics (coverage, MAP error, non-local fraction).
diagnostics
    Per-electrode split, identity/multiunit decomposition, mark-density
    comparison, marginal PIT calibration, within-unit structure.
noise
    Channel noise covariance of marks from the recording traces.
provenance
    Code, data and machine provenance of a result.
jobs
    Run directories, claims, launches over hosts and GPUs.
report
    Aggregation into markdown tables.

Run ``python -m clusterless_high_d.comparison --help`` for the command line.
"""
