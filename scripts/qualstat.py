#!/usr/bin/env python3
"""Legacy-compatible QualStat analysis with YAML/CSV input."""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

import rbfe_to_abfe
from qualstat_metrics import (
    Dataset,
    METRIC_DESCRIPTIONS,
    MetricContext,
    build_metric_context,
    evaluate_metric,
    exceeds_cutoff,
)


_CANONICAL_METRICS = {name.casefold(): name for name in METRIC_DESCRIPTIONS}
_CONFIG_KEYS = frozenset(
    {
        "input_file",
        "experimental_file",
        "edge_weights",
        "output_file",
        "analysis_type",
        "energy_unit",
        "bootstrap_rounds",
        "bootstrap_method",
        "random_seed",
        "significance_multiplier",
        "statistics",
        "cycle_analysis",
    }
)

ABFE_HEADER = (
    "ligand",
    "calculated",
    "calculated_uncertainty",
    "experimental",
    "experimental_uncertainty",
)
RBFE_HEADER = (
    "ligand_a",
    "ligand_b",
    "calculated",
    "calculated_uncertainty",
    "experimental",
    "experimental_uncertainty",
)
# The two documented network_parametric experimental CSV headers. The
# uncertainty column is optional, so any other header is rejected: a
# misspelt or padded uncertainty column must not read as "no uncertainties".
EXPERIMENTAL_HEADERS = (
    ("ligand", "DG_exp_kJ_mol"),
    ("ligand", "DG_exp_kJ_mol", "DG_exp_uncertainty_kJ_mol"),
)

# Safety factor on a network fit's own first-order roundoff estimate. The SVD
# fit cannot return mathematically equal energies exactly, and a difference
# that equals a taux cutoff can come out just above or below it.
# network_parametric therefore treats a fitted difference as zero (a tie), or
# as on the cutoff, when it lies within FIT_ROUNDOFF_FACTOR times the roundoff
# estimated from this fit's condition number and closure roundoff (see
# read_network_dataset and _network_metric_context). The estimate covers one
# energy and is first order; a decision compares a difference of two
# energies, so ten times leaves room for both. For well-conditioned fits the
# resulting tolerance is about 1e-13 kJ/mol, so real differences far below
# the input resolution still count.
FIT_ROUNDOFF_FACTOR = 10.0

TEMPLATE_TEXT = """# CSV file containing ABFE values or directed RBFE transformations.
input_file: results.csv

# Plain-text analysis report. A .log suffix is recommended.
output_file: qualstat_results.log

# Select abfe or rbfe; this determines the required CSV columns.
analysis_type: rbfe

# Unit label printed in the report; input values are not converted.
energy_unit: kJ/mol

# Each CSV uncertainty is the one-sigma uncertainty of the reported value.
# For a mean of n independent repeats estimated from their sample SD s, use
# the standard error s / sqrt(n); for triplicates, use s / sqrt(3).

# Number of rounds and sampling method: replacement, parametric, or
# network_parametric (ABFE only, uses the original RBFE network in input_file).
# Parametric draws both energies from their CSV one-sigma uncertainties.
bootstrap_rounds: 1000
bootstrap_method: replacement

# network_parametric only: experimental values used to align the fitted network.
# Experimental uncertainty is optional in that CSV (DG_exp_uncertainty_kJ_mol).
# experimental_file: experimental.csv
# network_parametric only: uncertainty (default, 1/SD^2 weights as in Cinnabar)
# or equal (every RBFE edge weighted the same, as in FEP+ cycle closure).
# edge_weights: uncertainty

# Integer seed for reproducible results, or null for a random seed.
random_seed: 2026

# Multiplier used by taux and taurx (1.645 = 90%; 1.96 = 95%).
significance_multiplier: 1.645

# Every supported metric is listed. Change values to true or false.
statistics:
  MAD: true
  MADtr: false
  r2: false
  PI: false
  RMSD: true
  MSD: false
  Median: false
  MQ: false
  Q: false
  slope: false
  inter: false
  multi: false
  AbsMed: false
  tau: false
  regMAD: false
  ROCar: false
  taux: false
  taur: false
  taurx: true
  r22: true
  slope2: false
  max: false
  R: false
  rho: false
  rho2: false

# RBFE only: enumerate unique simple cycles and calculate closure errors.
cycle_analysis: true
"""


@dataclass(frozen=True)
class Config:
    input_file: Path
    output_file: Path
    analysis_type: str
    energy_unit: str
    bootstrap_rounds: int
    random_seed: int | None
    significance_multiplier: float
    statistics: tuple[str, ...]
    cycle_analysis: bool
    bootstrap_method: str = "replacement"
    experimental_file: Path | None = None
    # Network fit weighting for network_parametric: "uncertainty" or "equal".
    edge_weights: str = "uncertainty"


@dataclass(frozen=True)
class MetricResult:
    name: str
    estimate: float
    bootstrap_sd: float
    valid_bootstraps: int


@dataclass(frozen=True)
class CycleResult:
    ligands: tuple[str, ...]
    closure: float
    uncertainty: float


@dataclass(frozen=True)
class NetworkBootstrap:
    """Fixed linear fit used to transform repeated independent edge draws.

    ``experimental_uncertainty_supplied`` records whether the experimental
    CSV had an uncertainty column (False means its SDs were set to zero), so
    the report can say which.
    """

    operator: np.ndarray
    edge_values: tuple[float, ...]
    edge_uncertainties: tuple[float, ...]
    # Precision of this fit, used to tell roundoff from real differences.
    # operator_error bounds the error of the computed operator,
    # eps * condition_number * ||operator||_F (a perturbed inverse is off by
    # about eps * kappa times its norm). fit_roundoff (kJ/mol) is the
    # first-order closure roundoff from rbfe_to_abfe.
    operator_error: float
    fit_roundoff: float
    experimental_uncertainty_supplied: bool = True


def write_template(
    path: Path = Path("qualstat_template.yaml"), *, force: bool = False
) -> Path:
    path = Path(path)
    try:
        with path.open("w" if force else "x", encoding="utf-8") as handle:
            handle.write(TEMPLATE_TEXT)
    except FileExistsError as exc:
        raise ValueError(f"{path} already exists; use --force to overwrite it") from exc
    return path


def _require_mapping(document: object) -> dict:
    if not isinstance(document, dict):
        raise ValueError("YAML root must be a mapping")
    return document


def _validate_yaml_keys(root: yaml.Node | None) -> None:
    """Reject unknown or duplicate config and metric keys before YAML construction."""
    if not isinstance(root, yaml.MappingNode):
        return

    seen = set()
    for key_node, value_node in root.value:
        key = key_node.value if isinstance(key_node, yaml.ScalarNode) else "<non-scalar key>"
        line = key_node.start_mark.line + 1
        if key in seen:
            raise ValueError(f"duplicate YAML setting: {key} at line {line}")
        seen.add(key)
        if key not in _CONFIG_KEYS:
            raise ValueError(f"unknown YAML setting: {key} at line {line}")
        if key == "statistics":
            _validate_statistic_yaml_keys(value_node)


def _validate_statistic_yaml_keys(node: yaml.Node) -> None:
    """Reject unknown and repeated statistic names while their YAML lines are available."""
    if not isinstance(node, yaml.MappingNode):
        return

    seen = set()
    for key_node, _ in node.value:
        key = key_node.value if isinstance(key_node, yaml.ScalarNode) else "<non-scalar key>"
        line = key_node.start_mark.line + 1
        normalized = key.casefold()
        if normalized in seen:
            raise ValueError(f"duplicate statistic: {key} at line {line}")
        seen.add(normalized)
        if normalized not in _CANONICAL_METRICS:
            raise ValueError(f"unknown statistic: {key} at line {line}")


def _required(document: dict, key: str):
    if key not in document:
        raise ValueError(f"missing required YAML setting: {key}")
    return document[key]


def load_config(path: Path) -> Config:
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        source = handle.read()
    _validate_yaml_keys(yaml.compose(source, Loader=yaml.SafeLoader))
    document = _require_mapping(yaml.safe_load(source))

    analysis_type = str(_required(document, "analysis_type")).lower()
    if analysis_type not in {"abfe", "rbfe"}:
        raise ValueError("analysis_type must be 'abfe' or 'rbfe'")

    rounds = _required(document, "bootstrap_rounds")
    if type(rounds) is not int or rounds < 2:
        raise ValueError("bootstrap_rounds must be an integer of at least 2")
    bootstrap_method = document.get("bootstrap_method", "replacement")
    valid_methods = ("replacement", "parametric", "network_parametric")
    if type(bootstrap_method) is not str or bootstrap_method not in valid_methods:
        raise ValueError(
            "bootstrap_method must be 'replacement', 'parametric', or 'network_parametric'"
        )
    if bootstrap_method == "network_parametric":
        if analysis_type != "abfe":
            raise ValueError("network_parametric requires analysis_type: abfe")
        if "experimental_file" not in document:
            raise ValueError("missing required YAML setting: experimental_file")
        raw_experimental_file = document["experimental_file"]
        if (
            not isinstance(raw_experimental_file, str)
            or not raw_experimental_file.strip()
        ):
            raise ValueError("experimental_file must be a non-empty path")
    elif "experimental_file" in document:
        raise ValueError(
            "experimental_file is only valid with bootstrap_method: network_parametric"
        )
    # Edge weighting only matters when an RBFE network is fitted, so reject
    # the key for direct ABFE/RBFE bootstraps, like experimental_file.
    edge_weights = document.get("edge_weights", "uncertainty")
    if bootstrap_method != "network_parametric" and "edge_weights" in document:
        raise ValueError(
            "edge_weights is only valid with bootstrap_method: network_parametric"
        )
    if type(edge_weights) is not str or edge_weights not in rbfe_to_abfe.EDGE_WEIGHT_MODES:
        raise ValueError("edge_weights must be 'uncertainty' or 'equal'")

    raw_statistics = _required(document, "statistics")
    if not isinstance(raw_statistics, dict):
        raise ValueError("statistics must be a mapping of metric names to booleans")
    selected = []
    seen = set()
    for raw_name, enabled in raw_statistics.items():
        key = str(raw_name).casefold()
        if key not in _CANONICAL_METRICS:
            raise ValueError(f"unknown statistic: {raw_name}")
        canonical = _CANONICAL_METRICS[key]
        if canonical in seen:
            raise ValueError(f"duplicate statistic: {raw_name}")
        seen.add(canonical)
        if type(enabled) is not bool:
            raise ValueError(f"statistics.{raw_name} must be true or false")
        if enabled:
            selected.append(canonical)
    if not selected:
        raise ValueError("at least one statistic must be true")

    random_seed = document.get("random_seed", 2026)
    if random_seed is not None and type(random_seed) is not int:
        raise ValueError("random_seed must be an integer or null")

    multiplier = document.get("significance_multiplier", 1.645)
    if type(multiplier) not in {int, float} or not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("significance_multiplier must be a positive finite number")

    energy_unit = document.get("energy_unit", "kJ/mol")
    if not isinstance(energy_unit, str) or not energy_unit.strip():
        raise ValueError("energy_unit must be a non-empty string")
    if bootstrap_method == "network_parametric" and energy_unit.strip() != "kJ/mol":
        raise ValueError("network_parametric requires energy_unit: kJ/mol")

    cycle_analysis = document.get("cycle_analysis", False)
    if type(cycle_analysis) is not bool:
        raise ValueError("cycle_analysis must be true or false")

    base = path.parent
    input_file = (base / str(_required(document, "input_file"))).expanduser().resolve()
    output_file = (base / str(_required(document, "output_file"))).expanduser().resolve()
    experimental_file = (
        (base / document["experimental_file"]).expanduser().resolve()
        if bootstrap_method == "network_parametric"
        else None
    )
    protected_inputs = [input_file, path]
    if experimental_file is not None:
        protected_inputs.append(experimental_file)
    if any(_same_file(output_file, protected) for protected in protected_inputs):
        if bootstrap_method == "network_parametric":
            raise ValueError("output_file must differ from all input files")
        raise ValueError("output_file must differ from the input CSV and YAML configuration")
    return Config(
        input_file=input_file,
        output_file=output_file,
        analysis_type=analysis_type,
        energy_unit=energy_unit.strip(),
        bootstrap_rounds=rounds,
        random_seed=random_seed,
        significance_multiplier=float(multiplier),
        statistics=tuple(selected),
        cycle_analysis=cycle_analysis,
        bootstrap_method=bootstrap_method,
        experimental_file=experimental_file,
        edge_weights=edge_weights,
    )


def _same_file(first: Path, second: Path) -> bool:
    if first == second:
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def _parse_number(value: str, row_number: int, field: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"row {row_number}: {field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"row {row_number}: {field} must be finite")
    if field.endswith("uncertainty") and number < 0:
        raise ValueError(f"row {row_number}: {field} must be non-negative")
    return number


def read_dataset(config: Config) -> Dataset:
    expected_header = ABFE_HEADER if config.analysis_type == "abfe" else RBFE_HEADER
    ligand_a = []
    ligand_b = [] if config.analysis_type == "rbfe" else None
    calculated = []
    calculated_uncertainty = []
    experimental = []
    experimental_uncertainty = []
    pairs = set()
    abfe_ligands = set()

    with config.input_file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != expected_header:
            raise ValueError(
                "CSV header must be exactly: " + ",".join(expected_header)
            )
        for row_number, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != len(expected_header):
                raise ValueError(
                    f"row {row_number}: expected {len(expected_header)} columns, got {len(row)}"
                )
            first = row[0].strip()
            if not first:
                raise ValueError(f"row {row_number}: {expected_header[0]} must not be blank")
            ligand_a.append(first)
            offset = 1
            if ligand_b is not None:
                second = row[1].strip()
                if not second:
                    raise ValueError(f"row {row_number}: ligand_b must not be blank")
                if first == second:
                    raise ValueError(f"row {row_number}: RBFE self-edge {first} -> {second} is invalid")
                pair = frozenset((first, second))
                if pair in pairs:
                    raise ValueError(f"row {row_number}: duplicate RBFE pair {first}, {second}")
                pairs.add(pair)
                ligand_b.append(second)
                offset = 2
            elif first in abfe_ligands:
                raise ValueError(f"row {row_number}: duplicate ABFE ligand {first}")
            else:
                abfe_ligands.add(first)
            numeric_fields = expected_header[offset:]
            values = [
                _parse_number(value.strip(), row_number, field)
                for value, field in zip(row[offset:], numeric_fields)
            ]
            calculated.append(values[0])
            calculated_uncertainty.append(values[1])
            experimental.append(values[2])
            experimental_uncertainty.append(values[3])

    if not calculated:
        raise ValueError("CSV contains no data records")
    return Dataset(
        ligand_a=tuple(ligand_a),
        ligand_b=tuple(ligand_b) if ligand_b is not None else None,
        calculated=tuple(calculated),
        calculated_uncertainty=tuple(calculated_uncertainty),
        experimental=tuple(experimental),
        experimental_uncertainty=tuple(experimental_uncertainty),
    )


def _merge_numerical_ties(values: np.ndarray, tolerance: float) -> np.ndarray:
    """Give fitted energies that agree within roundoff one shared value.

    The values are sorted and split into runs wherever the gap to the
    previous value exceeds ``tolerance``. A run is a tie only if its whole
    span (largest minus smallest) is within ``tolerance``. Its members then
    receive the run mean, so ties are exact for the metrics (average ranks,
    constant-vector checks, tie rules of tau and PI) and the overall mean,
    hence the alignment, is unchanged up to rounding. A wider run is left as
    computed: roundoff cannot spread equal energies that far, so at least
    one of its gaps is a real difference, and chaining the gaps together
    would invent ties between clearly different energies. Sorting makes the
    result independent of the order of ``values``.
    """
    order = np.argsort(values, kind="stable")
    merged = values.copy()
    start = 0
    for end in range(1, len(order) + 1):
        if end == len(order) or values[order[end]] - values[order[end - 1]] > tolerance:
            group = order[start:end]
            if values[group[-1]] - values[group[0]] <= tolerance:
                merged[group] = math.fsum(values[group].tolist()) / len(group)
            start = end
    return merged


def read_network_dataset(config: Config) -> tuple[Dataset, NetworkBootstrap]:
    """Fit the original RBFE network and align its energies to experimental means.

    ``config.edge_weights`` selects the fit (``uncertainty`` or ``equal``).
    The same operator gives the point estimates and is reused for every
    bootstrap draw, so both always use the same weighting.
    """
    if config.experimental_file is None:
        raise ValueError("experimental_file is required for network_parametric")
    # Check the raw header before pandas reads the file, so duplicate names
    # are seen as written rather than renamed to "name.1".
    with config.experimental_file.open(newline="", encoding="utf-8-sig") as handle:
        experimental_header = tuple(next(csv.reader(handle), ()))
    if experimental_header not in EXPERIMENTAL_HEADERS:
        raise ValueError(
            "experimental_file header must be exactly "
            + " or ".join(",".join(header) for header in EXPERIMENTAL_HEADERS)
            + f"; got {list(experimental_header)!r}"
        )

    network, experimental = rbfe_to_abfe.read_inputs(
        config.input_file, config.experimental_file
    )
    rbfe_to_abfe._validate_inputs(network, experimental)
    rbfe_to_abfe._check_connected(network)
    # Fit the edges in one fixed order, sorted by ligand labels (each
    # unordered pair occurs once, so the order is unique). float64 roundoff
    # in the fit depends on the row order, so without this the CSV row order
    # could decide ties and taux pairs that sit on a tolerance. Sorting makes
    # every reported number, including which random draw each edge receives,
    # independent of the row order.
    network = network.sort_values(
        ["ligand_A", "ligand_B"], key=lambda column: column.astype(str), ignore_index=True
    )

    ligands, operator, condition_number, fit_roundoff = (
        rbfe_to_abfe._energy_operator_with_precision(network, config.edge_weights)
    )
    edge_values = pd.to_numeric(network["DDG_kJ_mol"], errors="coerce").to_numpy(
        dtype=float
    )
    edge_uncertainties = pd.to_numeric(
        network["DDG_uncertainty_kJ_mol"], errors="coerce"
    ).to_numpy(dtype=float)

    # No uniqueness check here: rbfe_to_abfe._validate_inputs (called above, and
    # it must stay first) already rejects duplicate experimental ligands.
    by_ligand = experimental.set_index("ligand").loc[ligands]
    experimental_values = pd.to_numeric(
        by_ligand["DG_exp_kJ_mol"], errors="coerce"
    ).to_numpy(dtype=float)
    experimental_uncertainty_supplied = len(experimental_header) == 3
    if experimental_uncertainty_supplied:
        experimental_uncertainties = pd.to_numeric(
            by_ligand["DG_exp_uncertainty_kJ_mol"], errors="coerce"
        ).to_numpy(dtype=float)
        if (
            not np.isfinite(experimental_uncertainties).all()
            or np.any(experimental_uncertainties < 0.0)
        ):
            raise ValueError(
                "Experimental uncertainties must contain finite non-negative numbers"
            )
    else:
        experimental_uncertainties = np.zeros(len(ligands), dtype=float)

    calculated_values = operator @ edge_values
    calculated_uncertainties = np.hypot.reduce(
        operator * edge_uncertainties[None, :], axis=1
    )
    experimental_mean = math.fsum(experimental_values.tolist()) / len(ligands)
    calculated_mean = math.fsum(calculated_values.tolist()) / len(ligands)
    calculated_values += experimental_mean - calculated_mean
    # Roundoff of one aligned energy, in kJ/mol: the operator error applied to
    # the edge values, one rounding of the aligned value, and the fit's
    # closure roundoff. Energies closer than FIT_ROUNDOFF_FACTOR times this
    # are mathematically equal for all the fit can tell.
    eps = np.finfo(float).eps
    operator_error = eps * condition_number * float(np.linalg.norm(operator))
    tie_tolerance = FIT_ROUNDOFF_FACTOR * (
        operator_error * float(np.linalg.norm(edge_values))
        + eps * float(np.abs(calculated_values).max())
        + fit_roundoff
    )
    calculated_values = _merge_numerical_ties(calculated_values, tie_tolerance)

    data = Dataset(
        ligand_a=tuple(str(ligand) for ligand in ligands),
        ligand_b=None,
        calculated=tuple(float(value) for value in calculated_values),
        calculated_uncertainty=tuple(float(value) for value in calculated_uncertainties),
        experimental=tuple(float(value) for value in experimental_values),
        experimental_uncertainty=tuple(
            float(value) for value in experimental_uncertainties
        ),
    )
    bootstrap = NetworkBootstrap(
        operator=operator,
        edge_values=tuple(float(value) for value in edge_values),
        edge_uncertainties=tuple(float(value) for value in edge_uncertainties),
        operator_error=operator_error,
        fit_roundoff=fit_roundoff,
        experimental_uncertainty_supplied=experimental_uncertainty_supplied,
    )
    return data, bootstrap


def _resample_rows(data: Dataset, indices: Sequence[int]) -> Dataset:
    """Copy whole paired records in the sampled order."""

    def pick(values: Sequence):
        return tuple(values[index] for index in indices)

    return Dataset(
        ligand_a=pick(data.ligand_a),
        ligand_b=pick(data.ligand_b) if data.ligand_b is not None else None,
        calculated=pick(data.calculated),
        calculated_uncertainty=pick(data.calculated_uncertainty),
        experimental=pick(data.experimental),
        experimental_uncertainty=pick(data.experimental_uncertainty),
    )


def _draw_parametric(data: Dataset, rng: random.Random) -> Dataset:
    """Draw each energy independently from its reported normal uncertainty."""
    return replace(
        data,
        calculated=tuple(
            rng.gauss(mean, sigma)
            for mean, sigma in zip(data.calculated, data.calculated_uncertainty)
        ),
        experimental=tuple(
            rng.gauss(mean, sigma)
            for mean, sigma in zip(data.experimental, data.experimental_uncertainty)
        ),
    )


def _draw_network_parametric(
    data: Dataset, rng: random.Random, bootstrap: NetworkBootstrap
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Draw independent RBFE edges, apply the fixed fit, and align the same experimental draw."""
    edge_draw = np.asarray(
        [
            rng.gauss(mean, sigma)
            for mean, sigma in zip(
                bootstrap.edge_values, bootstrap.edge_uncertainties
            )
        ],
        dtype=float,
    )
    experimental_draw = tuple(
        rng.gauss(mean, sigma)
        for mean, sigma in zip(data.experimental, data.experimental_uncertainty)
    )
    calculated_draw = bootstrap.operator @ edge_draw

    # The operator is mean-centered. Recenter numerically against this exact
    # experimental draw so every round has zero mean signed residual.
    experimental_mean = math.fsum(experimental_draw) / len(experimental_draw)
    calculated_mean = math.fsum(calculated_draw.tolist()) / len(calculated_draw)
    calculated_draw += experimental_mean - calculated_mean
    return tuple(float(value) for value in calculated_draw), experimental_draw


def _network_metric_context(
    data: Dataset, multiplier: float, bootstrap: NetworkBootstrap
) -> MetricContext:
    """Freeze metric eligibility, using correlated fit errors for ``taux`` pairs.

    The calculated side keeps the strict ``>`` rule, but a margin over the
    cutoff that lies within this fit's roundoff counts as on the cutoff, so
    roundoff cannot decide a pair that sits on it. The fitted difference
    comes straight from the operator rows and the edge values, so it does
    not depend on the experimental alignment offset.

    The roundoff allowance has two parts. The computed operator is off by
    at most about ``bootstrap.operator_error`` (eps * kappa * ||operator||_F),
    so the computed difference is off by about that times ||d|| and the
    computed cutoff by about that times multiplier * max(sd). Cycles that do
    not close add the fit's closure roundoff once for the difference and
    once, scaled by the multiplier, for its SD. FIT_ROUNDOFF_FACTOR covers
    the two energies in each difference and the first-order estimates. The
    allowance is the same for every pair. The experimental side uses the
    direct-input rule, ``exceeds_cutoff``.
    """
    context = build_metric_context(data, multiplier)
    operator = bootstrap.operator
    edge_values = np.asarray(bootstrap.edge_values, dtype=float)
    edge_uncertainties = np.asarray(bootstrap.edge_uncertainties, dtype=float)
    allowance = FIT_ROUNDOFF_FACTOR * (
        bootstrap.operator_error
        * (
            float(np.linalg.norm(edge_values))
            + multiplier * float(edge_uncertainties.max())
        )
        + (1.0 + multiplier) * bootstrap.fit_roundoff
    )
    taux_pairs = []
    for i in range(len(data.calculated)):
        for j in range(i + 1, len(data.calculated)):
            difference_row = operator[i] - operator[j]
            calculated_difference = abs(float(difference_row @ edge_values))
            calculated_cutoff = multiplier * float(
                np.hypot.reduce(difference_row * edge_uncertainties)
            )
            if calculated_difference - calculated_cutoff > allowance and exceeds_cutoff(
                data.experimental[i],
                data.experimental[j],
                data.experimental_uncertainty[i],
                data.experimental_uncertainty[j],
                multiplier,
            ):
                taux_pairs.append((i, j))
    return replace(context, taux_pairs=tuple(taux_pairs))


def run_statistics(
    data: Dataset,
    metric_names: Sequence[str],
    rounds: int,
    seed: int | None,
    multiplier: float,
    method: str = "replacement",
    *,
    network_bootstrap: NetworkBootstrap | None = None,
) -> tuple[MetricResult, ...]:
    """Estimate metrics and their spread across the selected bootstrap draws."""
    if method not in ("replacement", "parametric", "network_parametric"):
        raise ValueError(
            "method must be 'replacement', 'parametric', or 'network_parametric'"
        )
    if method == "network_parametric" and network_bootstrap is None:
        raise ValueError("network_bootstrap is required for network_parametric")
    if method != "network_parametric" and network_bootstrap is not None:
        raise ValueError("network_bootstrap is only valid for network_parametric")
    context = (
        _network_metric_context(data, multiplier, network_bootstrap)
        if network_bootstrap is not None and "taux" in metric_names
        else build_metric_context(data, multiplier)
    )
    estimates = {
        name: evaluate_metric(name, data.calculated, data.experimental, context)
        for name in metric_names
    }
    samples = {name: [] for name in metric_names}
    rng = random.Random(seed)
    n_records = len(data.calculated)
    for _ in range(rounds):
        if method == "replacement":
            indices = rng.choices(range(n_records), k=n_records)
            sampled = _resample_rows(data, indices)
            sampled_context = build_metric_context(sampled, multiplier)
        elif method == "parametric":
            sampled = _draw_parametric(data, rng)
            sampled_context = context  # Fortran init() fixes pair selections before the draws.
        else:
            calculated, experimental = _draw_network_parametric(
                data, rng, network_bootstrap
            )
            sampled = replace(
                data, calculated=calculated, experimental=experimental
            )
            sampled_context = context
        for name in metric_names:
            value = evaluate_metric(
                name, sampled.calculated, sampled.experimental, sampled_context
            )
            if math.isfinite(value):
                samples[name].append(value)

    return tuple(
        MetricResult(
            name=name,
            estimate=estimates[name],
            bootstrap_sd=(
                statistics.stdev(samples[name])
                if len(samples[name]) >= 2
                else math.nan
            ),
            valid_bootstraps=len(samples[name]),
        )
        for name in metric_names
    )


def canonical_cycle(nodes: Sequence[str]) -> tuple[str, ...]:
    sequence = tuple(nodes)
    rotations = [sequence[index:] + sequence[:index] for index in range(len(sequence))]
    reversed_sequence = tuple(reversed(sequence))
    rotations.extend(
        reversed_sequence[index:] + reversed_sequence[:index]
        for index in range(len(reversed_sequence))
    )
    return min(rotations)


def find_cycles(data: Dataset) -> tuple[CycleResult, ...]:
    if data.ligand_b is None:
        raise ValueError("cycle analysis requires RBFE data")

    adjacency: dict[str, set[str]] = {}
    edges = {}
    for ligand_a, ligand_b, value, uncertainty in zip(
        data.ligand_a,
        data.ligand_b,
        data.calculated,
        data.calculated_uncertainty,
    ):
        adjacency.setdefault(ligand_a, set()).add(ligand_b)
        adjacency.setdefault(ligand_b, set()).add(ligand_a)
        edges[frozenset((ligand_a, ligand_b))] = (
            ligand_a,
            ligand_b,
            value,
            uncertainty,
        )

    cycles: set[tuple[str, ...]] = set()

    for start in sorted(adjacency):
        path = [start]
        visited = {start}
        stack = [(start, iter(sorted(adjacency[start])))]
        while stack:
            _, neighbors = stack[-1]
            try:
                neighbor = next(neighbors)
            except StopIteration:
                stack.pop()
                departed = path.pop()
                if departed != start:
                    visited.remove(departed)
                continue
            if neighbor == start:
                if len(path) >= 3:
                    cycles.add(canonical_cycle(path))
                continue
            if neighbor in visited:
                continue
            path.append(neighbor)
            visited.add(neighbor)
            stack.append((neighbor, iter(sorted(adjacency[neighbor]))))

    results = []
    for cycle in sorted(cycles):
        closure_terms = []
        errors = []
        pairs = zip(cycle, cycle[1:] + cycle[:1])
        for source, target in pairs:
            stored_source, stored_target, value, uncertainty = edges[
                frozenset((source, target))
            ]
            closure_terms.append(
                value if (source, target) == (stored_source, stored_target) else -value
            )
            errors.append(uncertainty)
        results.append(
            CycleResult(
                ligands=cycle,
                closure=math.fsum(closure_terms),
                uncertainty=math.sqrt(math.fsum(error * error for error in errors)),
            )
        )
    return tuple(results)


def _format_number(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.10g}"


def render_report(
    config: Config,
    data: Dataset,
    results: Sequence[MetricResult],
    cycles: Sequence[CycleResult],
    network_bootstrap: NetworkBootstrap | None = None,
) -> str:
    """Format the report. ``network_bootstrap`` is given for network_parametric runs."""
    seed = "random" if config.random_seed is None else str(config.random_seed)
    lines = [
        "Python QualStat",
        f"Analysis: {config.analysis_type.upper()}",
        f"Input: {config.input_file}",
        f"Energy unit: {config.energy_unit}",
        f"Records: {len(data.calculated)}",
        f"Bootstrap rounds: {config.bootstrap_rounds}",
        f"Bootstrap method: {config.bootstrap_method}",
        f"Significance multiplier: {config.significance_multiplier}",
        f"Seed: {seed}",
    ]
    if config.bootstrap_method == "network_parametric":
        # Name the fit as it is: the default text is unchanged, and "equal"
        # says so instead of calling an unweighted fit "weighted".
        fit_name = (
            "equal-weight NumPy fit"
            if config.edge_weights == "equal"
            else "weighted NumPy fit"
        )
        lines.extend(
            [
                f"Point estimates: {fit_name} of the original RBFE network, "
                "mean-aligned to the original experimental values",
                f"Experimental input: {config.experimental_file}",
            ]
        )
        if network_bootstrap is not None:
            lines.append(
                "Experimental uncertainties: "
                + (
                    "supplied"
                    if network_bootstrap.experimental_uncertainty_supplied
                    else "not supplied; treated as zero"
                )
            )
        lines.extend(
            [
                f"Edge weights: {config.edge_weights}",
                "Uncertainty method: independent Gaussian draws per RBFE edge, "
                f"fixed {fit_name}, and one experimental draw per ligand "
                "used for both alignment and scoring",
                "Assumption: RBFE edge errors are independent. Experimental "
                "uncertainties are independent across ligands",
            ]
        )
    else:
        lines.append(
            "Uncertainty method: paired records sampled with replacement"
            if config.bootstrap_method == "replacement"
            else "Uncertainty method: independent Gaussian draws per record"
        )
    lines.extend(
        [
            "",
            f"{'Metric':<8}{'Estimate':>16}{'Bootstrap SD':>16}{'Valid rounds':>14}",
            "-" * 54,
        ]
    )
    for result in results:
        lines.append(
            f"{result.name:<8}"
            f"{_format_number(result.estimate):>16}"
            f"{_format_number(result.bootstrap_sd):>16}"
            f"{result.valid_bootstraps:>14}"
        )

    undefined = [
        result.name
        for result in results
        if not math.isfinite(result.estimate) or not math.isfinite(result.bootstrap_sd)
    ]
    if undefined:
        lines.extend(
            (
                "",
                "Note: undefined value(s) reported as nan for: " + ", ".join(undefined),
            )
        )

    if config.analysis_type == "abfe" and config.cycle_analysis:
        lines.extend(("", "Note: cycle_analysis ignored for ABFE data."))
    elif config.analysis_type == "rbfe" and config.cycle_analysis:
        lines.extend(("", "RBFE cycle analysis", "==================="))
        if not cycles:
            lines.append("No cycles found.")
        for number, cycle in enumerate(cycles, start=1):
            path = " -> ".join(cycle.ligands + cycle.ligands[:1])
            lines.extend(
                (
                    "",
                    f"Cycle #{number}",
                    "",
                    f"{path} = {cycle.closure:.3f} +/- "
                    f"{cycle.uncertainty:.3f} {config.energy_unit}",
                )
            )
    return "\n".join(lines) + "\n"


def run(config_path: Path) -> str:
    config = load_config(config_path)
    network_bootstrap = None
    if config.bootstrap_method == "network_parametric":
        data, network_bootstrap = read_network_dataset(config)
    else:
        data = read_dataset(config)
    results = run_statistics(
        data=data,
        metric_names=config.statistics,
        rounds=config.bootstrap_rounds,
        seed=config.random_seed,
        multiplier=config.significance_multiplier,
        method=config.bootstrap_method,
        network_bootstrap=network_bootstrap,
    )
    cycles = (
        find_cycles(data)
        if config.analysis_type == "rbfe" and config.cycle_analysis
        else ()
    )
    report = render_report(config, data, results, cycles, network_bootstrap)
    config.output_file.write_text(report, encoding="utf-8")
    print(report, end="")
    return report


def _help_epilog() -> str:
    metrics = "\n".join(
        f"  {name:<7} {description}" for name, description in METRIC_DESCRIPTIONS.items()
    )
    return f"""CSV schemas:
  ABFE: ligand,calculated,calculated_uncertainty,experimental,experimental_uncertainty
  RBFE: ligand_a,ligand_b,calculated,calculated_uncertainty,experimental,experimental_uncertainty
  Network-parametric ABFE input_file: ligand_A,ligand_B,DDG_kJ_mol,DDG_uncertainty_kJ_mol
  Network-parametric ABFE experimental_file: ligand,DG_exp_kJ_mol[,DG_exp_uncertainty_kJ_mol]

Metrics:
{metrics}

RBFE cycle analysis enumerates all simple cycles; their number can grow rapidly
for dense graphs.

For ABFE, bootstrap_method: network_parametric reads an RBFE edge network from
input_file and ligand experiments from experimental_file. The fixed NumPy
network fit (weighting set by edge_weights) maps independent Gaussian edge
draws to correlated ligand energies.
An optional DG_exp_uncertainty_kJ_mol column supplies experimental one-sigma
uncertainties. Omitted or zero values stay fixed. All inputs are in kJ/mol.
The optional edge_weights setting selects uncertainty (default, 1/SD^2
weights) or equal (every edge weighted the same, as in FEP+ cycle closure).
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qualstat.py",
        add_help=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Legacy-compatible QualStat analysis for ABFE and RBFE data.",
        epilog=_help_epilog(),
    )
    parser.add_argument("-h", "-help", "--help", action="help", help="show this help message")
    parser.add_argument(
        "--write-template",
        nargs="?",
        const="qualstat_template.yaml",
        metavar="PATH",
        help="write a commented YAML template and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow --write-template to replace an existing file",
    )
    parser.add_argument("config", nargs="?", help="YAML configuration file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.force and args.write_template is None:
        parser.error("--force requires --write-template")
    if args.config is None:
        if args.write_template is None:
            parser.error("a YAML configuration file is required")
    try:
        if args.write_template is not None:
            path = write_template(Path(args.write_template), force=args.force)
            print(f"Wrote {path}")
            return 0
        run(Path(args.config))
        return 0
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
