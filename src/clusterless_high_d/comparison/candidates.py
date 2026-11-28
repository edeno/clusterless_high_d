"""Candidate likelihoods: parsed, validated specifications that build detectors.

A candidate is a likelihood family plus its ``clusterless_algorithm_params``. It
can be written three ways:

- canonical: ``"probe@n_mark_components=32,contact_positions=geometry"``
  (``family@key=value,...``; values are parsed as None, bool, int, float, else string);
- positional (the November harness strings, kept so old runs can be repeated):
  ``"kde:24:2.0"``, ``"markglm:32[:<knot cm>[:<log-rate prior std>]]"``,
  ``"probe:<K>:<geom|nogeom>:<rank|full>:<tail_df|none>:<n_em>[:<prior std>]"``,
  ``"flow:<K>:<geom|nogeom>:<noise|none>:<n_em>"``, each optionally followed by
  ``@key=value,...`` extras;
- a mapping, e.g. from YAML: ``{"family": "probe", "n_mark_components": 32, ...}``.

A string is always exactly one candidate: jobs, the command line and grids never
split a list of candidates out of one string (the November harness split its
``--cand`` list on commas, which also cut ``@a=1,b=2`` extras into two candidates).
Extras are separated by ``,`` or by ``+`` (the separator the November harness moved
to), a separator counting only when a ``key=`` follows it, so ``1e+3`` is one value.

Two parameter values refer to the recording instead of holding data:
``contact_positions=geometry`` takes the recording's contact positions and
``noise_covariances=measured`` its measured noise covariances.

Unknown parameter names raise when the detector is built: the names are checked
against the registered fit of the ``non_local_detector`` build in use, the same
rule the detector applies at fit.

Each family also declares its position-free references (see
:mod:`clusterless_high_d.comparison.scoring`):

- ``frozen``: the fitted model with every component's rate map replaced by its
  mean over the training trajectory. Defined for component-mixture encodings
  (mark GLM, probe mixture, flow mixture); it keeps the mark model fixed by
  construction.
- ``refit``: the family refit with spatial tuning removed (``refit_flat``
  overrides). Allowed as a reference only when the refit provably keeps the
  model's mark density: the KDE (same kernel, same spikes) and the mark GLM (its
  mixture is fit to marks before any rate map). The probe and flow mixtures
  learn the mark model jointly with position, so their refit flat ends at a
  different mark density; it may still be fitted as a diagnostic.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from clusterless_high_d.comparison.data import ClusterlessRecording

RECORDING_REFERENCES = {
    "contact_positions": "geometry",
    "noise_covariances": "measured",
}


@dataclass(frozen=True)
class Family:
    """A likelihood family the harness can build and score.

    Attributes
    ----------
    name : str
        Short name used in candidate strings.
    algorithm : str
        ``non_local_detector`` clusterless algorithm.
    positional : callable
        Parses the ``:``-separated fields after the family name into params.
    is_component_mixture : bool
        Whether the encoding stores per-component rate maps (``rate_coefficients``,
        ``mark_mixtures``), so a frozen-mark flat can be built.
    refit_flat : dict
        Parameter overrides giving the family's position-free refit.
    refit_shares_mark_model : bool
        Whether the refit flat provably keeps the model's mark density.
    positional_defaults : dict
        Parameters the positional form sets without a field (``key=value`` extras
        override them).
    """

    name: str
    algorithm: str
    positional: Callable[[list[str]], dict[str, Any]]
    is_component_mixture: bool
    refit_flat: Mapping[str, Any]
    refit_shares_mark_model: bool
    positional_defaults: Mapping[str, Any] = field(default_factory=dict)

    @property
    def references(self) -> tuple[str, ...]:
        """Allowed references, the default first."""
        allowed = []
        if self.is_component_mixture:
            allowed.append("frozen")
        if self.refit_shares_mark_model:
            allowed.append("refit")
        return tuple(allowed)


def _none_or(cast: Callable[[str], Any], text: str, none_words: tuple[str, ...]) -> Any:
    return None if text in none_words else cast(text)


def _kde_positional(fields: list[str]) -> dict[str, Any]:
    if len(fields) != 2:
        raise ValueError("kde takes kde:<waveform_std>:<position_std>")
    return {"waveform_std": float(fields[0]), "position_std": float(fields[1])}


def _markglm_positional(fields: list[str]) -> dict[str, Any]:
    if not 1 <= len(fields) <= 3:
        raise ValueError("markglm takes markglm:<K>[:<knot spacing cm>[:<log-rate prior std>]]")
    params: dict[str, Any] = {"n_mark_components": int(fields[0])}
    if len(fields) > 1 and fields[1]:
        params["emission_knot_spacing"] = float(fields[1])
    if len(fields) > 2:
        params["log_rate_prior_std"] = float(fields[2])
    return params


def _geometry_flag(text: str) -> str | None:
    if text not in ("geom", "nogeom"):
        raise ValueError(f"expected geom or nogeom, got {text!r}")
    return "geometry" if text == "geom" else None


def _probe_positional(fields: list[str]) -> dict[str, Any]:
    if len(fields) not in (5, 6):
        raise ValueError(
            "probe takes probe:<K>:<geom|nogeom>:<rank|full>:<tail_df|none>:<n_em>[:<prior std>]"
        )
    params = {
        "n_mark_components": int(fields[0]),
        "contact_positions": _geometry_flag(fields[1]),
        "covariance_rank": _none_or(int, fields[2], ("full",)),
        "tail_df": _none_or(float, fields[3], ("none",)),
        "n_em_iterations": int(fields[4]),
    }
    if len(fields) == 6 and fields[5]:
        params["log_rate_prior_std"] = float(fields[5])
    return params


def _flow_positional(fields: list[str]) -> dict[str, Any]:
    if len(fields) != 4:
        raise ValueError("flow takes flow:<K>:<geom|nogeom>:<noise|none>:<n_em>")
    if fields[2] not in ("noise", "none"):
        raise ValueError(f"expected noise or none, got {fields[2]!r}")
    params: dict[str, Any] = {
        "n_mark_components": int(fields[0]),
        "contact_positions": _geometry_flag(fields[1]),
        "n_em_iterations": int(fields[3]),
    }
    if fields[2] == "noise":
        params["noise_covariances"] = "measured"
    return params


FAMILIES: dict[str, Family] = {
    family.name: family
    for family in (
        Family(
            "kde",
            "clusterless_kde",
            _kde_positional,
            False,
            {"position_std": 1e4},
            True,
            positional_defaults={"block_size": 1000},
        ),
        Family(
            "markglm",
            "clusterless_mark_glm",
            _markglm_positional,
            True,
            {"log_rate_prior_std": 1e-3},
            True,
        ),
        Family(
            "probe",
            "clusterless_probe_mixture",
            _probe_positional,
            True,
            {"log_rate_prior_std": 1e-3},
            False,
        ),
        Family(
            "flow",
            "clusterless_flow_mixture",
            _flow_positional,
            True,
            {"log_rate_prior_std": 1e-3},
            False,
        ),
    )
}


def parse_value(text: str) -> Any:
    """Parse one ``key=value`` value: None, bool, int, float, else the string."""
    lowered = text.lower()
    if lowered == "none":
        return None
    if lowered in ("true", "false"):
        return lowered == "true"
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


EXTRA_SEPARATOR = re.compile(r"[,+](?=[A-Za-z_]\w*=)|,")


def _parse_extras(text: str) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    for item in filter(None, EXTRA_SEPARATOR.split(text)):
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {item!r}")
        if key in extras:
            raise ValueError(f"parameter {key!r} given twice")
        extras[key] = parse_value(value)
    return extras


@dataclass(frozen=True)
class Candidate:
    """A likelihood family and its algorithm parameters.

    Attributes
    ----------
    family : str
        A key of :data:`FAMILIES`.
    params : dict
        ``clusterless_algorithm_params``; ``contact_positions`` and
        ``noise_covariances`` may hold the strings ``"geometry"`` and
        ``"measured"`` (resolved against a recording by :meth:`resolve_params`).
    text : str
        The specification as written.
    """

    family: str
    params: Mapping[str, Any]
    text: str

    @property
    def spec(self) -> Family:
        """The family record."""
        return FAMILIES[self.family]

    @property
    def algorithm(self) -> str:
        """``non_local_detector`` clusterless algorithm name."""
        return self.spec.algorithm

    @property
    def canonical(self) -> str:
        """``family@key=value,...`` with keys sorted: equal for equal candidates.

        It parses back to the same candidate (:func:`parse_candidate`).
        """
        items = ",".join(f"{k}={self.params[k]}" for k in sorted(self.params))
        return f"{self.family}@{items}"

    @property
    def digest(self) -> str:
        """First 10 hex digits of the SHA-256 of :attr:`canonical`."""
        return hashlib.sha256(self.canonical.encode()).hexdigest()[:10]

    @property
    def slug(self) -> str:
        """File-name-safe tag from the canonical form (so equal candidates share it), plus its digest."""
        readable = re.sub(r"[^A-Za-z0-9.]+", "_", self.canonical).strip("_")[:80]
        return f"{readable}-{self.digest}"

    def with_params(self, overrides: Mapping[str, Any], text: str) -> Candidate:
        """A copy with some parameters replaced."""
        return Candidate(self.family, {**self.params, **overrides}, text)

    def refit_flat(self) -> Candidate:
        """The family's position-free refit, keeping every other parameter."""
        return self.with_params(self.spec.refit_flat, f"refit flat of {self.text}")

    def resolve_params(self, recording: ClusterlessRecording) -> dict[str, Any]:
        """Algorithm params with recording references replaced by the recording's arrays."""
        params = dict(self.params)
        for key, word in RECORDING_REFERENCES.items():
            if params.get(key) != word:
                continue
            value = getattr(recording, key)
            if value is None:
                raise ValueError(f"{self.text}: recording {recording.name!r} has no {key}")
            params[key] = value
        return params

    def to_json(self) -> dict[str, Any]:
        """JSON-able record of the candidate."""
        return {
            "family": self.family,
            "algorithm": self.algorithm,
            "params": json.loads(json.dumps(dict(self.params), default=repr)),
            "text": self.text,
            "canonical": self.canonical,
        }


def parse_candidate(spec: str | Mapping[str, Any]) -> Candidate:
    """Parse a canonical, positional or mapping candidate specification.

    Parameters
    ----------
    spec : str or mapping
        See the module docstring.

    Returns
    -------
    Candidate

    Raises
    ------
    ValueError
        For an unknown family, malformed fields or a repeated parameter.
    """
    if isinstance(spec, Mapping):
        params = dict(spec)
        family = params.pop("family", None)
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
        text = f"{family}@" + ",".join(f"{k}={params[k]}" for k in sorted(params))
        return Candidate(family, params, text)
    text = spec.strip()
    head, _, extras_text = text.partition("@")
    family, *fields = head.split(":")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r} in {text!r}; known: {sorted(FAMILIES)}")
    params = FAMILIES[family].positional(fields) if fields else {}
    extras = _parse_extras(extras_text)
    if repeated := sorted(set(params) & set(extras)):
        raise ValueError(f"{text!r} sets {repeated} both positionally and as key=value")
    defaults = FAMILIES[family].positional_defaults if fields else {}
    return Candidate(family, {**defaults, **params, **extras}, text)


def build_detector(candidate: Candidate, recording: ClusterlessRecording) -> Any:
    """An unfitted ``NonLocalClusterlessDetector`` for a candidate on a recording.

    Raises
    ------
    non_local_detector.exceptions.ValidationError
        If a parameter is not a fit parameter of the algorithm in this
        ``non_local_detector`` build (checked now, not after a long fit).
    """
    from non_local_detector.models import NonLocalClusterlessDetector

    detector = NonLocalClusterlessDetector(
        environments=recording.make_environment(),
        clusterless_algorithm=candidate.algorithm,
        clusterless_algorithm_params=candidate.resolve_params(recording),
        sampling_frequency=recording.sampling_frequency,
    )
    detector._resolve_clusterless_algorithm_params()  # raises on unknown keys
    return detector
