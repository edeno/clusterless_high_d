"""The best evidence weight is about 1 for independent spikes under the true model, and the port
reproduces ``public/shank/dependence.py``'s log on real gio053 from the stored fit."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from clusterless_high_d.comparison.evidence_weight import (
    WINDOWS_S,
    best_evidence_weight,
    dependence_subsets,
    dependence_table,
    identity_evidence,
    lap_index,
    shuffle_blocks,
    shuffle_by_lap,
    shuffle_independent,
    spike_log_intensity,
    total_rate,
)

from .conftest import GIO053_SHANK, real_gio053

BIN = 0.002
SIM_DIAGNOSTICS = Path(__file__).parents[2] / "scripts" / "sim_diagnostics.py"


def simulate_independent(
    seed: int = 0,
    n_positions: int = 20,
    n_components: int = 8,
    dwell_bins: int = 500,
    n_laps: int = 30,
    rate_hz: float = 100.0,
    kappa: float = 0.5,
) -> dict:
    """Independent Poisson spikes of components whose rates sum to ``rate_hz`` everywhere.

    The animal visits position bins 0, 1, ... around a loop, ``dwell_bins`` at each, so every window
    of up to ``dwell_bins`` bins sits at one position. With a constant summed rate the identity
    evidence ``log rate_k(x) - log Lambda`` of a spike of component ``k`` is its full log likelihood
    of position up to a constant.
    """
    rng = np.random.default_rng(seed)
    bin_position = np.tile(np.repeat(np.arange(n_positions), dwell_bins), n_laps)
    x = np.arange(n_positions)
    centre = np.linspace(0, n_positions, n_components, endpoint=False)
    shape = np.exp(kappa * np.cos(2 * np.pi * (x[None] - centre[:, None]) / n_positions))
    rates = rate_hz * shape / shape.sum(axis=0)
    log_rate_maps = np.log(rates)
    count = rng.poisson(rates[:, bin_position] * BIN)
    component, spike_bin = np.nonzero(count)
    repeats = count[component, spike_bin]
    component, spike_bin = np.repeat(component, repeats), np.repeat(spike_bin, repeats)
    evidence = log_rate_maps[component] - np.log(total_rate(log_rate_maps))
    return {
        "evidence": evidence,
        "spike_bin": spike_bin,
        "component": component,
        "running": np.ones(bin_position.size, bool),
        "bin_position": bin_position,
        "lap": np.repeat(np.arange(n_laps), n_positions * dwell_bins),
        "log_rate_maps": log_rate_maps,
    }


class _GaussianMixture:
    """Two one-dimensional unit Gaussians: the two members of a probe mixture the intensity uses."""

    weights = np.array([0.25, 0.75])
    means = np.array([-1.0, 2.0])

    def log_component_density(self, marks):
        return -0.5 * (marks - self.means) ** 2 - 0.5 * np.log(2 * np.pi)


def test_spike_log_intensity_sums_components_and_background():
    from scipy.special import logsumexp

    mixture = _GaussianMixture()
    marks = np.array([[-1.2], [1.5], [9.0]])
    log_rates = np.log(np.array([[1.0, 5.0, 2.0], [4.0, 1.0, 3.0]]))
    background = np.array([-30.0, -30.0, -2.0])
    log_f, component = spike_log_intensity(mixture, log_rates, marks, background, block=2)
    density = mixture.log_component_density(marks)
    expected = logsumexp(density[:, :, None] + log_rates[None], axis=1)
    np.testing.assert_allclose(log_f, np.logaddexp(expected, background[:, None]), rtol=1e-12)
    np.testing.assert_array_equal(component, [0, 1, 1])
    without, _ = spike_log_intensity(mixture, log_rates, marks)
    np.testing.assert_allclose(without, expected, rtol=1e-12)


def test_spike_log_intensity_refuses_a_zero_intensity_without_background():
    """A far mark's only component is silent at a bin: log f underflows to -inf there, NaN-poisoning the
    evidence weights, unless the background ``beta q(m)`` keeps it finite."""
    mixture = _GaussianMixture()
    marks = np.array([[-1.2], [1000.0]])  # the second mark is the second component's by ~3,000 nats
    log_rates = np.array([[0.0, 0.0], [0.0, -800.0]])  # which is e^-800 below the peak in bin 1
    with np.errstate(divide="ignore"), pytest.raises(ValueError, match="not finite for 1 spikes"):
        spike_log_intensity(mixture, log_rates, marks)
    with np.errstate(divide="ignore"):
        log_f, _ = spike_log_intensity(mixture, log_rates, marks, np.array([-30.0, -30.0]))
    assert np.isfinite(log_f).all()


@pytest.fixture(scope="module")
def independent() -> dict:
    return simulate_independent()


def test_evidence_weight_on_independent_poisson(independent):
    weight = best_evidence_weight(
        independent["evidence"],
        independent["spike_bin"],
        independent["running"],
        independent["bin_position"],
        BIN,
    )
    assert sorted(weight) == list(WINDOWS_S)
    for window, (best, bits) in weight.items():
        assert abs(best - 1) < 0.1, (window, best)  # target
        assert bits > 0


def test_duplicated_spikes_halve_the_weight_until_shuffled_apart(independent):
    """Every spike fired twice in its bin: the evidence is counted twice, so the best weight is about
    0.5; the independent shuffle separates the copies (about 1), the block shuffle keeps them (0.5)."""
    s = independent
    doubled = {
        "log_likelihood_per_spike": np.repeat(s["evidence"], 2, axis=0),
        "spike_bin": np.repeat(s["spike_bin"], 2),
        "running": s["running"],
        "bin_position": s["bin_position"],
        "lap": s["lap"],
        "spike_component": np.repeat(s["component"], 2),
        "log_rate_maps": s["log_rate_maps"],
    }
    rows = dependence_table(**doubled, windows_s=(0.01, 0.05))
    for window in (0.01, 0.05):
        assert abs(rows["real"][window][0] - 0.5) < 0.1, rows["real"]  # target
        assert abs(rows["blocks"][window][0] - 0.5) < 0.1, rows["blocks"]
        assert abs(rows["independent"][window][0] - 1) < 0.1, rows["independent"]
        assert abs(rows["model"][window][0] - 1) < 0.1, rows["model"]


def test_shuffles_keep_each_spike_at_its_position_in_running_time():
    rng = np.random.default_rng(1)
    n_time, n_positions, block_bins = 4000, 6, 25
    bin_position = np.repeat(np.arange(n_time // 100) % 5, 100)  # position 5 is never visited
    running = rng.random(n_time) > 0.3
    lap = np.arange(n_time) // 1000
    running_bins = np.flatnonzero(running)
    spike_bin = rng.choice(running_bins, 3000)
    component = rng.integers(0, 4, 3000)

    moved = shuffle_independent(spike_bin, running, bin_position, n_positions, rng)
    blocks = shuffle_blocks(spike_bin, running, bin_position, n_positions, block_bins, rng)
    laps = shuffle_by_lap(spike_bin, running, bin_position, n_positions, lap, component, 4, rng)
    for new in (moved, blocks, laps):
        assert running[new].all()
        np.testing.assert_array_equal(bin_position[new], bin_position[spike_bin])
    assert (moved != spike_bin).mean() > 0.9

    # spikes of one bin share a destination under the block shuffle
    for b in np.unique(spike_bin)[:50]:
        assert len(np.unique(blocks[spike_bin == b])) == 1
    # one component's spikes at one position in one lap all go to one lap
    key = np.stack([component, lap[spike_bin], bin_position[spike_bin]], 1)
    for k in np.unique(key, axis=0)[:50]:
        same = (key == k).all(1)
        assert len(np.unique(lap[laps[same]])) == 1

    again = shuffle_independent(
        spike_bin, running, bin_position, n_positions, np.random.default_rng(5)
    )
    np.testing.assert_array_equal(
        again,
        shuffle_independent(
            spike_bin, running, bin_position, n_positions, np.random.default_rng(5)
        ),
    )


def test_spikes_outside_running_time_are_refused(independent):
    running = independent["running"].copy()
    running[independent["spike_bin"][0]] = False
    with pytest.raises(ValueError, match="running bin"):
        best_evidence_weight(
            independent["evidence"], independent["spike_bin"], running, independent["bin_position"]
        )


def test_a_window_set_without_spikes_has_no_weight_and_no_information(independent):
    s = independent
    none = np.zeros(len(s["spike_bin"]), bool)
    weight = best_evidence_weight(
        s["evidence"][none], s["spike_bin"][none], s["running"], s["bin_position"], BIN
    )
    for best, bits in weight.values():
        assert np.isnan(best)
        assert bits == 0


def test_dependence_subsets_are_the_logged_bands():
    amplitude = np.array([55.0, 79.9, 80.0, 100.0, 300.0])
    depth = np.array([999.0, 1000.0, 2199.0, 2200.0, 500.0])
    subsets = dependence_subsets(amplitude, depth)
    assert list(subsets) == ["60-80 uV", "100+ uV", "0-1 mm", "1-2.2 mm"]
    np.testing.assert_array_equal(subsets["60-80 uV"], [True, True, False, False, False])
    np.testing.assert_array_equal(subsets["100+ uV"], [False, False, False, True, True])
    np.testing.assert_array_equal(subsets["0-1 mm"], [True, False, False, False, True])
    np.testing.assert_array_equal(subsets["1-2.2 mm"], [False, True, True, False, False])


@pytest.fixture(scope="module")
def sim_diagnostics():
    spec = importlib.util.spec_from_file_location("sim_diagnostics", SIM_DIAGNOSTICS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sim_diagnostics_scores_the_real_formula_by_default(sim_diagnostics):
    """By default the simulation's evidence is the real tests' ``log f - log Lambda`` (no background,
    no rate floor); ``--background package`` adds the package's ``beta q(m)`` and rate floor."""
    from non_local_detector.likelihoods.common import RATE_EPS_HZ

    rng = np.random.default_rng(0)
    log_f = rng.normal(size=(5, 4))
    log_background = rng.normal(size=5) - 3
    log_rate_maps = rng.normal(size=(3, 4))
    args = sim_diagnostics.build_parser().parse_args(["d", "2", "c", "r", "e", "o.json"])
    assert args.background == "none"

    f, total = sim_diagnostics.evidence_terms(log_f, log_background, log_rate_maps, "none")
    np.testing.assert_array_equal(f, log_f)
    np.testing.assert_array_equal(total, total_rate(log_rate_maps))
    np.testing.assert_array_equal(
        identity_evidence(f, total), (log_f - np.log(total_rate(log_rate_maps))).astype(np.float32)
    )
    f, total = sim_diagnostics.evidence_terms(log_f, log_background, log_rate_maps, "package")
    np.testing.assert_array_equal(f, np.logaddexp(log_f, log_background[:, None]))
    np.testing.assert_array_equal(total, total_rate(log_rate_maps) + RATE_EPS_HZ)


def test_sim_diagnostics_shifts_matched_units_by_the_extraction_sampling_rate(
    sim_diagnostics, tmp_path
):
    """The trough lag is in samples of the extraction (``resolved.json``), not a fixed 30 kHz."""
    (tmp_path / "resolved.json").write_text(json.dumps({"groups": [{"fs": 20_000.0}]}))
    units = [np.array([1.0, 2.0]), np.array([3.0])]
    matched = [{"unit": 1, "trough_lag_samples": 10}, {"unit": 0, "trough_lag_samples": -4}]
    shifted = sim_diagnostics.matched_unit_spikes(units, matched, tmp_path)
    np.testing.assert_allclose(shifted[0], [3.0005])
    np.testing.assert_allclose(shifted[1], [0.9998, 1.9998])


ROW = re.compile(r"^(\S.*?)\s{2,}(\d\.\d\d \(\d+\.\d\d b\)(?: \| \d\.\d\d \(\d+\.\d\d b\))*)$")
LOG_NAMES = {
    "real": "real",
    "matched, spikes independent": "independent",
    "matched, 50 ms blocks together": "blocks",
    "matched, each Gaussian by lap": "by_lap",
    "model spikes": "model",
}
# Cells whose GPU value sits within 0.001 of a rounding boundary: the original computed the mark
# densities on a GPU in TensorFloat-32 (up to 0.03 nats from float64), the port in float64.
BOUNDARY_CELLS = {("real, 100+ uV", 0.5, "bits"): 2.995}


def parse_dependence_log(path) -> dict[str, list[tuple[str, str]]]:
    """Row name to its printed ``(weight, bits)`` per window, in log order."""
    rows = {}
    for line in path.read_text().splitlines():
        match = ROW.match(line)
        if match:
            name = match.group(1).strip()
            name = LOG_NAMES.get(name, name.replace("matched, ", "independent, "))
            cells = re.findall(r"(\d\.\d\d) \((\d+\.\d\d) b\)", match.group(2))
            rows[name] = cells
    return rows


@real_gio053
def test_reproduces_real_dependence_log(gio053_fold2, gio053_l10_fold2):
    """``dependence.py 2 2 640 l10``: fit fold 2 scored on its own held-out span, seed 0.

    The shuffles by lap and the model spikes draw by component, so they take the original's
    components (``hash_l10_f2_K640.npz``, saved by ``hash_info.py`` from the same fit); the port's own
    differ in a few spikes whose two best components are within TensorFloat-32 rounding.
    """
    span, fit = gio053_fold2, gio053_l10_fold2
    log = parse_dependence_log(GIO053_SHANK / "dependence_2_2_640_l10.log")
    stored = np.load(GIO053_SHANK / "hash_l10_f2_K640.npz")
    np.testing.assert_array_equal(stored["xb"], span["place_bin_centers"])
    running = fit["running_spike"]
    assert running.sum() == 375_495  # "375495 spikes while running"
    original_component = stored["comp"][np.flatnonzero(span["is_held"])][running]
    assert np.mean(fit["component"] == original_component) > 0.999

    # dependence.py scores ident = LF - log Lambda as float32
    evidence = identity_evidence(fit["log_intensity"], total_rate(fit["log_rate_maps"]))
    amplitude = span["held_amplitude"][running]
    depth = span["depth"][span["is_held"]][running]
    rows = dependence_table(
        evidence,
        span["held_bin"][running],
        span["running"],
        span["bin_position"],
        lap_index(span["animal"]),
        original_component,
        fit["log_rate_maps"],
        subsets=dependence_subsets(amplitude, depth),
    )
    assert set(rows) == set(log)
    for name, cells in log.items():
        for window, (weight, bits), (printed_weight, printed_bits) in zip(
            WINDOWS_S, (rows[name][w] for w in WINDOWS_S), cells, strict=True
        ):
            assert f"{weight:.2f}" == printed_weight, (name, window)
            boundary = BOUNDARY_CELLS.get((name, window, "bits"))
            if boundary is None:
                assert f"{bits:.2f}" == printed_bits, (name, window, bits)
            else:
                assert abs(bits - boundary) < 1e-3, (name, window, bits)
