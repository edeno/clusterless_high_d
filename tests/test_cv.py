"""Unit tests for the nested-CV fold logic (no GPU / Spyglass)."""

from __future__ import annotations

import numpy as np
import pytest

from clusterless_high_d.cv import contiguous_runs, fold_labels, time_series_folds


class TestFoldLabels:
    @pytest.mark.parametrize("n_samples", [10, 101, 600_003])
    def test_blocked_folds_partition_into_single_blocks(self, n_samples):
        fold = fold_labels(n_samples, 5, "blocked")
        held = np.stack([fold == k for k in range(5)])
        # every sample is held out by exactly one fold
        assert np.array_equal(held.sum(axis=0), np.ones(n_samples))
        for k in range(5):
            assert len(contiguous_runs(held[k])) == 1, f"fold {k} is not one block"
        sizes = held.sum(axis=1)
        assert sizes.max() - sizes.min() <= 1
        assert np.all(np.diff(fold) >= 0)  # folds run forward in time

    def test_blocked_matches_the_reference_formula(self):
        # The RS58 harness: np.minimum((np.arange(n) * 5) // n, 4)
        n = 600_121
        expected = np.minimum((np.arange(n) * 5) // n, 4)
        assert np.array_equal(fold_labels(n, 5, "blocked"), expected)

    def test_interleaved_cycles_chunks(self):
        fold = fold_labels(100, 5, "interleaved", chunk_samples=7)
        assert np.array_equal(fold[:14], [0] * 7 + [1] * 7)
        for k in range(5):
            runs = contiguous_runs(fold == k)
            assert len(runs) >= 2
            assert all(len(r) <= 7 for r in runs)

    def test_interleaved_needs_chunk(self):
        with pytest.raises(ValueError, match="chunk_samples"):
            fold_labels(10, 5, "interleaved")

    def test_contiguous_runs_empty_and_gaps(self):
        assert contiguous_runs(np.zeros(5, bool)) == []
        runs = contiguous_runs(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool))
        assert [r.tolist() for r in runs] == [[0, 1], [3], [6, 7, 8]]


class TestTimeSeriesFolds:
    def test_kfold_contiguous_test_blocks(self):
        folds = time_series_folds(100, 5, scheme="kfold")
        assert len(folds) == 5
        for _, test in folds:
            assert np.all(np.diff(test) == 1)  # contiguous
        # test blocks partition the range exactly once
        all_test = np.concatenate([t for _, t in folds])
        assert np.array_equal(np.sort(all_test), np.arange(100))

    def test_no_train_test_overlap(self):
        for tr, te in time_series_folds(60, 4, scheme="kfold"):
            assert len(np.intersect1d(tr, te)) == 0

    def test_embargo_removes_adjacent_train(self):
        emb = 5
        for tr, te in time_series_folds(100, 4, embargo=emb, scheme="kfold"):
            lo, hi = te.min() - emb, te.max() + emb
            assert not np.any((tr >= lo) & (tr <= hi))

    def test_timeseries_is_forward_only(self):
        for tr, te in time_series_folds(100, 4, scheme="timeseries"):
            assert tr.max() < te.min()  # train strictly precedes test

    def test_embargo_zero_is_full_complement(self):
        n = 50
        for tr, te in time_series_folds(n, 5, embargo=0, scheme="kfold"):
            assert len(tr) + len(te) == n
