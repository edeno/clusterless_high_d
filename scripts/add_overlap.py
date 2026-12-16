"""Copy a cached session with extra overlapping spikes in its clips.

usage: python scripts/add_overlap.py CACHE.npz OUT_DIR --clips 'clips/clips_thr60_s{i}_sg{sort_group}.npy'
           --waveforms 'peel/session_s{i}.npz' --target 0.65 [--seed 0]

--waveforms  per electrode, .npz with templates (n_labels, clip_length, n_contacts), and the
             label (labels60) and scale (alpha60) of every recorded spike; an added spike
             copies the pair of a random recorded one
--target     share of running spikes with another spike inside the clip

Writes OUT_DIR/cache.npz, whose amplitudes include the added spikes, and
OUT_DIR/clips_s<i>.npy. Spike times and counts are unchanged, and so is the noise.
"""

import argparse
from pathlib import Path

import numpy as np

from clusterless_high_d.waveforms.overlap import add_spikes_to_clips, added_rate, shares_clip

CENTRE, RUN_SPEED = 14, 4.0

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("cache")
parser.add_argument("out_dir", type=Path)
parser.add_argument("--clips", required=True)
parser.add_argument("--waveforms", required=True)
parser.add_argument("--target", type=float, required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--sampling-rate", type=float, default=30_000.0)
args = parser.parse_args()

cache = np.load(args.cache)
out = {key: cache[key] for key in cache.files}
rng = np.random.default_rng(args.seed)
tracked, n_electrodes = cache["time"], len(cache["sort_groups"])
samples, running = [], []
for i in range(n_electrodes):
    times = cache[f"times_{i}"]
    samples.append(np.round((times - tracked[0]) * args.sampling_rate).astype(np.int64))
    nearest = np.clip(np.searchsorted(tracked, times), 0, tracked.size - 1)
    running.append(cache["speed"][nearest] > RUN_SPEED)
shared = [shares_clip(s) for s in samples]
current = np.concatenate([a[r] for a, r in zip(shared, running, strict=True)]).mean()
rate = added_rate(current, args.target)
args.out_dir.mkdir(parents=True, exist_ok=True)
reached = []
for i, sample in enumerate(samples):
    path = args.clips.format(i=i, sort_group=int(cache["sort_groups"][i]))
    clips = np.load(path).astype(np.float32)
    source = np.load(args.waveforms.format(i=i))
    n_added = rng.poisson(rate * (sample[-1] - sample[0]))
    added = np.sort(rng.integers(sample[0], sample[-1], n_added))
    donor = rng.integers(0, sample.size, n_added)
    mixed, has_added = add_spikes_to_clips(
        clips,
        sample,
        added,
        source["templates"],
        source["labels60"].astype(int)[donor],
        source["alpha60"][donor],
        cache[f"contact_locations_{i}"],
        centre=CENTRE,
    )
    change = mixed[:, CENTRE] - clips[:, CENTRE]
    out[f"marks_{i}"] = (cache[f"marks_{i}"] + change).astype(np.float32)
    np.save(args.out_dir / f"clips_s{i}.npy", mixed)
    reached.append((has_added | shared[i])[running[i]])
np.savez(args.out_dir / "cache.npz", **out)
print(f"share of clips with another spike: {current:.3f} -> {np.concatenate(reached).mean():.3f}")
