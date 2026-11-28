"""Candidate parsing, canonical forms, references and detector validation."""

from __future__ import annotations

import numpy as np
import pytest

from clusterless_high_d.comparison.candidates import FAMILIES, build_detector, parse_candidate


class TestPositional:
    def test_kde(self):
        c = parse_candidate("kde:24:2.0")
        assert c.algorithm == "clusterless_kde"
        assert dict(c.params) == {"waveform_std": 24.0, "position_std": 2.0, "block_size": 1000}

    @pytest.mark.parametrize(
        ("text", "params"),
        [
            ("markglm:32", {"n_mark_components": 32}),
            ("markglm:32:3.5", {"n_mark_components": 32, "emission_knot_spacing": 3.5}),
            ("markglm:32::0.001", {"n_mark_components": 32, "log_rate_prior_std": 0.001}),
        ],
    )
    def test_markglm(self, text, params):
        assert dict(parse_candidate(text).params) == params

    def test_probe_with_extras(self):
        c = parse_candidate(
            "probe:32:geom:4:none:100@noise_covariances=measured,neighborhood_radius=130"
        )
        assert c.algorithm == "clusterless_probe_mixture"
        assert dict(c.params) == {
            "n_mark_components": 32,
            "contact_positions": "geometry",
            "covariance_rank": 4,
            "tail_df": None,
            "n_em_iterations": 100,
            "noise_covariances": "measured",
            "neighborhood_radius": 130,
        }

    def test_probe_full_rank_tails_and_prior(self):
        c = parse_candidate("probe:16:nogeom:full:5:30:0.001")
        assert c.params["contact_positions"] is None
        assert c.params["covariance_rank"] is None
        assert c.params["tail_df"] == 5.0
        assert c.params["log_rate_prior_std"] == 0.001

    def test_flow(self):
        c = parse_candidate("flow:32:nogeom:noise:30@flow_mode=dense")
        assert c.algorithm == "clusterless_flow_mixture"
        assert c.params["noise_covariances"] == "measured"
        assert (
            c.params["flow_mode"] == "dense"
        )  # strings survive, unlike the old int/float-only parser

    @pytest.mark.parametrize(
        "text",
        [
            "kde:24",
            "markglm:",
            "markglm:32:1:2:3",
            "probe:32:geo:4:none:100",
            "flow:32:nogeom:yes:30",
        ],
    )
    def test_malformed_fields_raise(self, text):
        with pytest.raises(ValueError):
            parse_candidate(text)


class TestKeyValue:
    @pytest.mark.parametrize("separator", [",", "+"])
    def test_multi_extra_spec_is_one_candidate_with_every_extra(self, separator):
        text = (
            f"probe:32:geom:4:none:100@neighborhood_radius=130{separator}noise_covariances=measured"
        )
        c = parse_candidate(text)
        assert c.text == text
        assert c.params["neighborhood_radius"] == 130
        assert c.params["noise_covariances"] == "measured"
        again = parse_candidate(c.canonical)
        assert dict(again.params) == dict(c.params)

    def test_plus_inside_a_value_is_not_a_separator(self):
        c = parse_candidate("markglm:8@mark_reg_covar=1e+3+log_rate_prior_std=2.5e-1")
        assert c.params == {
            "n_mark_components": 8,
            "mark_reg_covar": 1000.0,
            "log_rate_prior_std": 0.25,
        }

    def test_value_types(self):
        c = parse_candidate(
            "markglm@n_mark_components=8,log_rate_prior_std=1e-3,mark_tol=None,flag=true,name=x"
        )
        assert c.params == {
            "n_mark_components": 8,
            "log_rate_prior_std": 0.001,
            "mark_tol": None,
            "flag": True,
            "name": "x",
        }

    def test_repeated_key_raises(self):
        with pytest.raises(ValueError, match="twice"):
            parse_candidate("markglm@n_mark_components=8,n_mark_components=9")

    def test_positional_and_extra_clash_raises(self):
        with pytest.raises(ValueError, match="both"):
            parse_candidate("markglm:32@n_mark_components=16")

    def test_missing_equals_raises(self):
        with pytest.raises(ValueError, match="key=value"):
            parse_candidate("markglm:32@n_em")

    def test_unknown_family_raises(self):
        with pytest.raises(ValueError, match="unknown family"):
            parse_candidate("gmm:3:1e-3")
        with pytest.raises(ValueError, match="unknown family"):
            parse_candidate({"family": "nope"})


class TestCanonical:
    @pytest.mark.parametrize(
        "text",
        [
            "kde:24:2.0",
            "markglm:32:3.5:0.01",
            "probe:32:geom:4:none:100@noise_covariances=measured",
            "flow:8:geom:none:10@hidden_width=64",
        ],
    )
    def test_canonical_round_trips(self, text):
        c = parse_candidate(text)
        again = parse_candidate(c.canonical)
        assert again.family == c.family and dict(again.params) == dict(c.params)
        assert again.canonical == c.canonical

    def test_mapping_equals_string(self):
        from_string = parse_candidate("probe:32:geom:4:none:100")
        from_mapping = parse_candidate(
            {
                "family": "probe",
                "n_mark_components": 32,
                "contact_positions": "geometry",
                "covariance_rank": 4,
                "tail_df": None,
                "n_em_iterations": 100,
            }
        )
        assert from_mapping.canonical == from_string.canonical
        assert from_mapping.digest == from_string.digest

    def test_slug_is_safe_and_distinguishes(self):
        a = parse_candidate("probe:32:geom:4:none:100@noise_covariances=measured")
        b = parse_candidate("probe:32:geom:4:none:100")
        for c in (a, b):
            assert all(ch.isalnum() or ch in "._-" for ch in c.slug)
        assert a.slug != b.slug
        assert (
            parse_candidate("markglm:32").slug
            == parse_candidate("markglm@n_mark_components=32").slug
        )


class TestReferences:
    def test_reference_rules(self):
        assert FAMILIES["kde"].references == ("refit",)
        assert FAMILIES["markglm"].references == ("frozen", "refit")
        assert FAMILIES["probe"].references == ("frozen",)
        assert FAMILIES["flow"].references == ("frozen",)

    def test_refit_flat_keeps_other_parameters(self):
        flat = parse_candidate("kde:24:2.0@block_size=500").refit_flat()
        assert dict(flat.params) == {"waveform_std": 24.0, "position_std": 1e4, "block_size": 500}
        flat = parse_candidate("markglm:32:3.5").refit_flat()
        assert dict(flat.params) == {
            "n_mark_components": 32,
            "emission_knot_spacing": 3.5,
            "log_rate_prior_std": 1e-3,
        }


class TestRecordingReferences:
    def test_resolves_geometry_and_noise(self, recording):
        c = parse_candidate("probe:4:geom:2:none:3@noise_covariances=measured")
        params = c.resolve_params(recording)
        assert params["contact_positions"] is recording.contact_positions
        assert params["noise_covariances"] is recording.noise_covariances
        assert c.params["contact_positions"] == "geometry"  # the candidate itself is unchanged

    def test_missing_recording_data_raises(self, recording):
        from dataclasses import replace

        bare = replace(recording, noise_covariances=None)
        with pytest.raises(ValueError, match="no noise_covariances"):
            parse_candidate("probe:4:nogeom:2:none:3@noise_covariances=measured").resolve_params(
                bare
            )


class TestBuildDetector:
    def test_builds_with_recording_rate(self, recording):
        detector = build_detector(parse_candidate("markglm:3"), recording)
        assert detector.clusterless_algorithm == "clusterless_mark_glm"
        assert np.isclose(detector.sampling_frequency, 500.0)

    def test_unknown_parameter_raises_before_fit(self, recording):
        from non_local_detector.exceptions import ValidationError

        with pytest.raises(ValidationError, match="unknown clusterless_mark_glm parameter"):
            build_detector(parse_candidate("markglm:3@n_mark_componets=3"), recording)
