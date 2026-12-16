"""Whitened PCA features of a cached session, fitted on one fold's training spikes.

Writes the ``features`` file read by the ``clusterless_cache_npz`` loader.

usage: python scripts/build_pca_features.py DATASET FOLD OUT.npz --clips 'clips/clips_thr60_s{i}_sg{sort_group}.npy'
           --clip-noise noise/noise60.npz [--components 16] [--samples 0 28]

--clips       per electrode, (n_spikes, clip_length, n_contacts), in the cache's spike order
--clip-noise  .npz with cov_st_<i>, the space-time noise of the flattened clips
--samples     use clip samples START..STOP-1 only; "14 15" is the detection sample
"""

import argparse

import numpy as np

from clusterless_high_d.comparison.data import HeldOutSplit, load_recording, on_grid, read_registry
from clusterless_high_d.waveforms.features import fit_whitened_pca, moments
from clusterless_high_d.waveforms.noise import clip_window

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("dataset")
parser.add_argument("fold", type=int)
parser.add_argument("out")
parser.add_argument("--clips", required=True)
parser.add_argument("--clip-noise", required=True)
parser.add_argument("--components", type=int, default=16)
parser.add_argument("--samples", type=int, nargs=2, default=(0, 28))
parser.add_argument("--registry", default="configs/comparison_datasets.yaml")
args = parser.parse_args()

recording = load_recording(args.dataset, args.registry)
split = HeldOutSplit.from_recording(recording, args.fold)
cache = np.load(read_registry(args.registry)[args.dataset]["cache"])
noise = np.load(args.clip_noise)
out = {"fold": split.fold, "n_folds": split.n_folds, "scheme": split.scheme}
start, stop = args.samples
if recording.electrode_ids != cache["sort_groups"].tolist():
    raise ValueError("fit features on a dataset that keeps every sort group of its cache")
for i, training in enumerate(split.training_spikes(recording)):
    path = args.clips.format(i=i, sort_group=recording.electrode_ids[i])
    clips = np.load(path, mmap_mode="r")
    inside = np.flatnonzero(on_grid(cache[f"times_{i}"], recording.time, recording.bin_seconds))
    if len(clips) != len(cache[f"times_{i}"]):
        raise ValueError(f"{path}: {len(clips)} clips != spikes in the cache")
    flat = np.asarray(clips[:, start:stop], np.float32).reshape(len(clips), -1)
    rows = np.array_split(inside[training], max(1, training.sum() // 150_000))
    _, mean, covariance = moments(flat[r] for r in rows)
    clip_noise = clip_window(noise[f"cov_st_{i}"], clips.shape[2], start, stop)
    pca = fit_whitened_pca(mean, covariance, clip_noise, args.components)
    out[f"extra_{i}"], out[f"noise_{i}"] = pca.transform(flat), pca.noise_covariance
    kept = pca.signal_fraction(args.components)
    print(f"electrode {i}: {len(flat)} spikes, share of signal kept {kept:.2f}", flush=True)
np.savez(args.out, **out)
