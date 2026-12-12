#!/usr/bin/env python3
"""Reconstruct mean-aligned ligand binding free energies from an RBFE network."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import math
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


NETWORK_COLUMNS = {
    "ligand_A",
    "ligand_B",
    "DDG_kJ_mol",
    "DDG_uncertainty_kJ_mol",
}
EXPERIMENTAL_COLUMNS = {"ligand", "DG_exp_kJ_mol"}
KCAL_TO_KJ = 4.184
# Direct weighted fits remain reliable for substantially larger condition
# numbers than normal-equation pseudoinverses. Beyond this limit, reject the
# result instead of returning values dominated by floating-point noise.
MAX_WEIGHTED_CONDITION_NUMBER = 1.0e9
# Largest accepted first-order roundoff (kJ/mol) from closure error in
# precisely weighted cycles. 1e-6 kJ/mol matches the six decimals written to
# the output CSVs. See _energy_operator for the estimate and its limits.
MAX_FIT_ROUNDOFF_KJ_MOL = 1.0e-6
# Edge weighting modes for the network fit. "uncertainty" (the default) weights
# each edge by 1/SD^2, which is Cinnabar's maximum-likelihood estimator.
# "equal" gives every edge the same weight (ordinary least squares), which is
# how FEP+ cycle closure spreads closure error. Only NumPy fits "equal".
EDGE_WEIGHT_MODES = ("uncertainty", "equal")
CINNABAR_ENERGY_RTOL = 1.0e-8
CINNABAR_ENERGY_ATOL_KJ_MOL = 1.0e-7
CINNABAR_UNCERTAINTY_RTOL = 1.0e-7
CYCLE_COLUMNS = [
    "source",
    "cycle",
    "cc_unc_normalized",
    "cc_kJ_mol",
    "cc_per_sqrt_edge_kJ_mol",
]
CYCLE_EDGE_COLUMNS = [
    "source",
    "ligandA",
    "ligandB",
    "n_cycles",
    "mean_cc_per_sqrt_edge_kJ_mol",
    "max_cc_per_sqrt_edge_kJ_mol",
]


class CinnabarUnavailableError(RuntimeError):
    """Raised only when the optional OpenFreeEnergy backend cannot be imported."""


class CinnabarMismatchError(ValueError):
    """Raised when Cinnabar's numbers disagree with the stable weighted fit.

    Only numeric disagreement uses this class, so ``auto`` can fall back to
    NumPy. Structural problems in Cinnabar's output stay plain ``ValueError``.
    """


class CinnabarMismatchWarning(RuntimeWarning):
    """Emitted when ``auto`` replaces a mismatched Cinnabar fit with NumPy."""


def _require_columns(data: pd.DataFrame, required: set[str], name: str) -> None:
    """Fail early when an input CSV is missing required columns."""
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{name} CSV is missing columns: {', '.join(sorted(missing))}")


def _validate_inputs(network: pd.DataFrame, experimental: pd.DataFrame) -> None:
    """Check reconstruction and alignment inputs."""
    _validate_network(network)
    _require_columns(experimental, EXPERIMENTAL_COLUMNS, "Experimental")

    if experimental.empty:
        raise ValueError("Experimental CSV must not be empty")
    if any(pd.isna(value) or not str(value).strip() for value in experimental["ligand"]):
        raise ValueError("Experimental ligand names must be non-empty")
    if experimental["ligand"].duplicated().any():
        raise ValueError("Experimental ligand names must be unique")
    if not np.isfinite(pd.to_numeric(experimental["DG_exp_kJ_mol"], errors="coerce")).all():
        raise ValueError("Experimental energies must contain finite numbers")

    # Mean alignment requires one experimental value for every network ligand.
    network_ligands = set(network["ligand_A"]) | set(network["ligand_B"])
    experimental_ligands = set(experimental["ligand"])
    if network_ligands != experimental_ligands:
        missing_exp = sorted(network_ligands - experimental_ligands)
        extra_exp = sorted(experimental_ligands - network_ligands)
        raise ValueError(
            "Ligand mismatch between CSV files; "
            f"missing experimental={missing_exp}, extra experimental={extra_exp}"
        )


def _validate_network(network: pd.DataFrame) -> None:
    """Check the RBFE network before fitting or cycle analysis."""
    _require_columns(network, NETWORK_COLUMNS, "Network")

    if network.empty:
        raise ValueError("Network CSV must not be empty")
    if any(
        pd.isna(value) or not str(value).strip()
        for column in (network["ligand_A"], network["ligand_B"])
        for value in column
    ):
        raise ValueError("Network ligand names must be non-empty")
    if (network["ligand_A"] == network["ligand_B"]).any():
        raise ValueError("Self-transformations are not allowed")

    # Energies must be finite; edge uncertainties must also be positive.
    numeric_columns = [
        network["DDG_kJ_mol"],
        network["DDG_uncertainty_kJ_mol"],
    ]
    if any(not np.isfinite(pd.to_numeric(column, errors="coerce")).all() for column in numeric_columns):
        raise ValueError("Energy and uncertainty columns must contain finite numbers")
    if (pd.to_numeric(network["DDG_uncertainty_kJ_mol"]) <= 0).any():
        raise ValueError("Every RBFE uncertainty must be greater than zero")

    seen_pairs: set[frozenset[object]] = set()
    repeated_pairs: set[frozenset[object]] = set()
    for row in network.itertuples(index=False):
        pair = frozenset((row.ligand_A, row.ligand_B))
        if pair in seen_pairs:
            repeated_pairs.add(pair)
        seen_pairs.add(pair)
    if repeated_pairs:
        labels = ["-".join(sorted(map(str, pair))) for pair in repeated_pairs]
        raise ValueError(
            "Use one aggregated edge per unordered ligand pair; "
            f"repeated pairs: {', '.join(sorted(labels))}"
        )


def _network_ligands(network: pd.DataFrame) -> list[object]:
    """Return stable, deterministically ordered ligand labels."""
    return sorted(set(network["ligand_A"]) | set(network["ligand_B"]), key=str)


def _check_connected(network: pd.DataFrame) -> None:
    """Require one weakly connected component without relying on Cinnabar."""
    ligands = _network_ligands(network)
    adjacency = {ligand: set() for ligand in ligands}
    for row in network.itertuples(index=False):
        adjacency[row.ligand_A].add(row.ligand_B)
        adjacency[row.ligand_B].add(row.ligand_A)

    visited = set()
    pending = [ligands[0]]
    while pending:
        ligand = pending.pop()
        if ligand in visited:
            continue
        visited.add(ligand)
        pending.extend(adjacency[ligand] - visited)
    if len(visited) != len(ligands):
        raise ValueError("The RBFE network is disconnected")


def _build_femap(network: pd.DataFrame):
    """Build and connectivity-check a Cinnabar FEMap."""
    if find_spec("cinnabar") is None or find_spec("openff") is None:
        raise CinnabarUnavailableError(
            "OpenFreeEnergy Cinnabar is required. Install it from conda-forge; "
            "do not use the unrelated PyPI package named 'cinnabar'."
        )

    # Once the optional packages are present, import/runtime errors indicate a
    # broken installation and must not be disguised as an unavailable backend.
    from cinnabar.femap import FEMap
    from openff.units import unit

    # Build the directed RBFE network in the units supplied by the CSV.
    femap = FEMap()
    for row in network.itertuples(index=False):
        femap.add_relative_calculation(
            labelA=row.ligand_A,
            labelB=row.ligand_B,
            value=float(row.DDG_kJ_mol) * unit.kilojoule_per_mole,
            uncertainty=float(row.DDG_uncertainty_kJ_mol) * unit.kilojoule_per_mole,
            source="ATM-RBFE",
        )

    # Cinnabar cannot reconstruct a common scale from disconnected components.
    if not femap.check_weakly_connected():
        raise ValueError("The RBFE network is disconnected")
    return femap


def _energy_operator(
    network: pd.DataFrame, edge_weights: str = "uncertainty"
) -> tuple[list[object], np.ndarray]:
    """Return ``(ligands, operator)``; see ``_energy_operator_with_precision``."""
    ligands, operator, _, _ = _energy_operator_with_precision(network, edge_weights)
    return ligands, operator


def _energy_operator_with_precision(
    network: pd.DataFrame, edge_weights: str = "uncertainty"
) -> tuple[list[object], np.ndarray, float, float]:
    """Map edge differences to zero-mean energies using a stable weighted fit.

    Returns ``(ligands, operator, condition_number, roundoff)``. The last
    two describe the precision of this fit: ``condition_number`` is that of
    the weighted reduced incidence matrix, and ``roundoff`` (kJ/mol) is the
    first-order closure roundoff estimate checked below. ``qualstat.py``
    uses them to tell roundoff from real differences.

    ``edge_weights`` selects the objective. ``uncertainty`` minimises
    sum(((d - A G)_i / sigma_i)^2) with the supplied edge SDs sigma_i.
    ``equal`` minimises sum((d - A G)_i^2), so every edge has weight one and
    the SDs do not change the energies. Both modes use the same solve and
    the same stability checks.

    One ligand is fixed temporarily at zero to remove the additive null mode.
    The weighted reduced incidence matrix is solved directly by SVD, rather
    than forming normal equations whose condition number is squared. The
    returned operator maps the unweighted edge values directly to
    mean-centered ligand energies and has shape ``(n_ligands, n_edges)``.

    ``analyze`` builds this fit before running any backend, so its stability
    checks (finite weight ratios, full rank, condition number at most
    ``MAX_WEIGHTED_CONDITION_NUMBER``, estimated cycle roundoff at most
    ``MAX_FIT_ROUNDOFF_KJ_MOL``) apply to NumPy and Cinnabar alike.
    ``qualstat.py`` reuses the operator for its network bootstrap. Error
    messages stay backend-neutral because QualStat has no backend option;
    ``analyze`` adds the backend qualification.
    """
    ligands = _network_ligands(network)
    ligand_index = {ligand: index for index, ligand in enumerate(ligands)}
    # Anchor the first (deterministically ordered) ligand and omit its column.
    design = np.zeros((len(network), len(ligands) - 1), dtype=float)
    for row_index, row in enumerate(network.itertuples(index=False)):
        index_a = ligand_index[row.ligand_A]
        index_b = ligand_index[row.ligand_B]
        if index_a:
            design[row_index, index_a - 1] = -1.0
        if index_b:
            design[row_index, index_b - 1] = 1.0

    if edge_weights not in EDGE_WEIGHT_MODES:
        raise ValueError("edge_weights must be 'uncertainty' or 'equal'")
    # Name the fit in error messages by its weighting, so a failure under
    # "equal" does not read as if the setting had been ignored.
    fit_name = "equal-weight" if edge_weights == "equal" else "weighted"
    uncertainties = network["DDG_uncertainty_kJ_mol"].to_numpy(dtype=float)
    if edge_weights == "equal":
        # Ordinary least squares: every row keeps weight one, so the
        # "weighted" design below is the plain reduced incidence matrix.
        relative_weights = np.ones(len(network), dtype=float)
    else:
        # Only uncertainty ratios affect a weighted fit. Scaling every
        # whitened row by the same factor avoids overflow for uniformly tiny
        # uncertainties.
        relative_weights = uncertainties.min() / uncertainties
    if not np.isfinite(relative_weights).all() or np.any(relative_weights == 0.0):
        raise ValueError(
            "The weighted RBFE fit is numerically unresolved: uncertainty "
            "ratios exceed float64 precision"
        )
    weighted_design = design * relative_weights[:, None]

    # Direct SVD reveals numerical rank and conditioning before constructing
    # the edge-to-energy operator. A connected graph has n_ligands - 1
    # independent columns after anchoring one ligand.
    left_vectors, singular_values, right_vectors = np.linalg.svd(
        weighted_design, full_matrices=False
    )
    if not np.isfinite(singular_values).all() or singular_values.size == 0:
        raise ValueError(f"The {fit_name} RBFE fit is numerically unresolved")
    rank_tolerance = (
        np.finfo(float).eps
        * max(weighted_design.shape)
        * singular_values[0]
    )
    if singular_values[-1] <= rank_tolerance:
        raise ValueError(
            f"The {fit_name} RBFE fit is numerically unresolved: reduced "
            "incidence matrix is rank deficient"
        )
    condition_number = singular_values[0] / singular_values[-1]
    if condition_number > MAX_WEIGHTED_CONDITION_NUMBER:
        raise ValueError(
            f"The {fit_name} RBFE fit is numerically unsafe: "
            f"reduced incidence condition number {condition_number:.3g} exceeds "
            f"{MAX_WEIGHTED_CONDITION_NUMBER:.3g}"
        )

    # Roundoff check for cycles that do not close. Even a
    # backward-stable least-squares solve has a first-order error term
    # eps * kappa**2 * |r| / |X| when the weighted residual r is nonzero
    # (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
    # Thm 20.1). It appears when precisely weighted edges form a cycle whose
    # closure error is large relative to their SDs: the closure then leaks
    # into weakly coupled edges, and the result depends on the row order.
    # Trees and exactly closing cycles have r = 0 and pass automatically.
    # The other term of the bound, eps * kappa * |x|, is left to the
    # condition-number limit above, so exact high-kappa trees stay accepted.
    # This is a first-order estimate, not a guarantee.
    #
    # uncertainty_scale is the noise SD per row of the fitted system, used
    # for the bootstrap term below. Under "uncertainty" every row is divided
    # by sigma_i / sigma_min, so each row carries noise with the same SD,
    # sigma_min. Under "equal" the rows are not rescaled and row i carries its
    # own SD sigma_i. The projected noise then has expected squared norm
    # sum_i P_ii sigma_i^2 <= sigma_max^2 * trace(P) = redundant_edges *
    # sigma_max^2, where P is the projector on the residual space. Using
    # sigma_max therefore keeps the estimate an upper bound for "equal".
    if edge_weights == "equal":
        uncertainty_scale = uncertainties.max()
    else:
        uncertainty_scale = uncertainties.min()
    weighted_values = (
        network["DDG_kJ_mol"].to_numpy(dtype=float) * relative_weights
    )
    anchored_fit = right_vectors.T @ (
        (left_vectors.T @ weighted_values) / singular_values
    )
    residual_norm = float(
        np.linalg.norm(weighted_values - weighted_design @ anchored_fit)
    )
    # qualstat.py applies this operator to noisy edge draws. In the units of
    # the fitted system each draw adds independent noise to every row, and
    # its projection on the (n_edges - n_ligands + 1)-dimensional residual
    # space has expected squared norm at most
    # redundant_edges * uncertainty_scale**2 (exactly that under
    # "uncertainty"; see uncertainty_scale above for "equal").
    # Using the root-mean-square residual over the draws covers them too.
    redundant_edges = len(network) - (len(ligands) - 1)
    rms_residual = math.hypot(
        residual_norm, math.sqrt(redundant_edges) * uncertainty_scale
    )
    roundoff = (
        np.finfo(float).eps
        * condition_number**2
        * rms_residual
        / singular_values[0]
    )
    if not math.isfinite(roundoff) or roundoff > MAX_FIT_ROUNDOFF_KJ_MOL:
        # Under "uncertainty" the usual cause is a precise cycle that does
        # not close. Under "equal" no row is up-weighted, so only very large
        # edge SDs (large bootstrap draws) or closures can reach the limit.
        cause = (
            "closure error or large edge uncertainties in equally weighted cycles"
            if edge_weights == "equal"
            else "closure error in precisely weighted cycles"
        )
        raise ValueError(
            f"The {fit_name} RBFE fit is numerically unsafe: {cause} "
            "can shift fitted energies by about "
            f"{roundoff:.3g} kJ/mol through float64 roundoff (limit "
            f"{MAX_FIT_ROUNDOFF_KJ_MOL:.0e} kJ/mol). Check the cycle closures "
            "and the edge uncertainties"
        )

    # x = V S^-1 U.T diag(relative_weights) d is the anchored fit. Add the
    # anchor row, then subtract each column mean to set the gauge without
    # constructing an edge-by-edge matrix.
    anchored_operator = (
        right_vectors.T / singular_values
    ) @ (left_vectors.T * relative_weights[None, :])
    operator = np.vstack((np.zeros((1, len(network))), anchored_operator))
    operator -= operator.mean(axis=0, keepdims=True)
    if not np.isfinite(operator).all():
        raise ValueError(f"The {fit_name} RBFE fit is numerically unresolved")
    return ligands, operator, float(condition_number), float(roundoff)


def _fit_network_numpy(
    network: pd.DataFrame, edge_weights: str = "uncertainty"
) -> pd.DataFrame:
    """Fit zero-mean ligand energies and uncertainties by least squares.

    ``edge_weights`` is passed to ``_energy_operator``. In both modes the
    supplied edge SDs are propagated through the fitted linear map, so under
    ``equal`` the uncertainties still come from the edge SDs, not from the
    cycle closures.
    """
    ligands, operator = _energy_operator(network, edge_weights)
    differences = network["DDG_kJ_mol"].to_numpy(dtype=float)
    uncertainties = network["DDG_uncertainty_kJ_mol"].to_numpy(dtype=float)
    energies = operator @ differences
    # Propagate the independent edge uncertainties through the same linear
    # map. hypot accumulation avoids squaring large but finite uncertainties.
    fitted_uncertainties = np.hypot.reduce(
        operator * uncertainties[None, :], axis=1
    )
    if not np.isfinite(energies).all() or not np.isfinite(fitted_uncertainties).all():
        fit_name = "equal-weight" if edge_weights == "equal" else "weighted"
        raise ValueError(f"The {fit_name} RBFE fit produced non-finite results")
    return pd.DataFrame(
        {
            "ligand": ligands,
            "DG_calc_kJ_mol": energies,
            "DG_calc_uncertainty_kJ_mol": fitted_uncertainties,
        }
    )


def _fit_network_cinnabar(network: pd.DataFrame) -> pd.DataFrame:
    """Fit ligand energies with the OpenFreeEnergy Cinnabar MLE backend."""
    femap = _build_femap(network)
    femap.generate_absolute_values()
    calculated = femap.get_absolute_dataframe()
    calculated = calculated[calculated["computational"]].copy()

    # Cinnabar's dataframe API reports kcal/mol, so convert back to kJ/mol.
    calculated = calculated.rename(columns={"label": "ligand"})
    calculated["DG_calc_kJ_mol"] = calculated["DG (kcal/mol)"] * KCAL_TO_KJ
    calculated["DG_calc_uncertainty_kJ_mol"] = (
        calculated["uncertainty (kcal/mol)"] * KCAL_TO_KJ
    )
    return calculated


def _check_cinnabar_fit(
    calculated: pd.DataFrame, stable_fit: pd.DataFrame
) -> None:
    """Reject Cinnabar results that disagree with the stable weighted fit.

    Cinnabar's reported zero-mean gauge can differ by a common offset, so
    energies are centered before comparing. The tolerances are intentionally
    tight for the shared float64, kJ/mol calculation; uncertainties must agree
    as well because a plausible mean with a lost covariance is still unsafe.

    Numeric disagreement raises ``CinnabarMismatchError``. A non-finite value
    names the affected quantity but gives no numerical difference. Duplicate or
    missing ligands raise a plain ``ValueError`` because they point to a broken
    installation rather than lost precision, so neither backend that calls
    Cinnabar (``auto`` or ``cinnabar``) may ignore them.
    """
    # Structural checks: fatal for both modes that call Cinnabar (auto and cinnabar).
    if calculated["ligand"].duplicated().any():
        raise ValueError("Cinnabar returned duplicate ligand estimates")
    reference = stable_fit.set_index("ligand")
    observed = calculated.set_index("ligand")
    if set(reference.index) != set(observed.index):
        raise ValueError("Cinnabar returned an incomplete ligand fit")
    observed = observed.loc[reference.index]

    reference_energy = reference["DG_calc_kJ_mol"].to_numpy(dtype=float).copy()
    observed_energy = observed["DG_calc_kJ_mol"].to_numpy(dtype=float).copy()
    # Numeric checks: auto may replace the Cinnabar fit with NumPy on these.
    # Check finiteness before centering: inf - inf would otherwise raise
    # FloatingPointError under np.errstate(invalid="raise") before the
    # mismatch is classified.
    if not np.isfinite(observed_energy).all():
        raise CinnabarMismatchError("Cinnabar returned non-finite energies")
    reference_energy -= reference_energy.mean()
    observed_energy -= observed_energy.mean()
    # Very large finite energies can still overflow while centering.
    if not np.isfinite(observed_energy).all():
        raise CinnabarMismatchError(
            "Cinnabar energies became non-finite when mean-centered"
        )
    if not np.allclose(
        observed_energy,
        reference_energy,
        rtol=CINNABAR_ENERGY_RTOL,
        atol=CINNABAR_ENERGY_ATOL_KJ_MOL,
    ):
        largest = np.abs(observed_energy - reference_energy).max()
        raise CinnabarMismatchError(
            "Cinnabar energies disagree with the stable weighted fit: largest "
            f"mean-centered difference {largest:.3g} kJ/mol (tolerance "
            f"{CINNABAR_ENERGY_ATOL_KJ_MOL:.0e} kJ/mol absolute, "
            f"{CINNABAR_ENERGY_RTOL:.0e} relative)"
        )

    reference_uncertainty = reference[
        "DG_calc_uncertainty_kJ_mol"
    ].to_numpy(dtype=float)
    observed_uncertainty = observed[
        "DG_calc_uncertainty_kJ_mol"
    ].to_numpy(dtype=float)
    if not np.isfinite(observed_uncertainty).all():
        raise CinnabarMismatchError("Cinnabar returned non-finite uncertainties")
    if not np.allclose(
        observed_uncertainty,
        reference_uncertainty,
        rtol=CINNABAR_UNCERTAINTY_RTOL,
        atol=0.0,
    ):
        largest = np.abs(observed_uncertainty / reference_uncertainty - 1.0).max()
        raise CinnabarMismatchError(
            "Cinnabar uncertainties disagree with the stable weighted fit's "
            f"edge-propagated uncertainties: largest relative difference "
            f"{largest:.3g} (tolerance {CINNABAR_UNCERTAINTY_RTOL:.0e})"
        )


def _canonical_cycle(nodes: Sequence[object]) -> tuple[object, ...]:
    """Canonicalize an undirected simple cycle up to rotation and reversal."""
    sequence = tuple(nodes)
    candidates = [
        sequence[index:] + sequence[:index] for index in range(len(sequence))
    ]
    reversed_sequence = tuple(reversed(sequence))
    candidates.extend(
        reversed_sequence[index:] + reversed_sequence[:index]
        for index in range(len(reversed_sequence))
    )
    return min(candidates, key=lambda cycle: tuple(map(str, cycle)))


def _find_simple_cycles(
    network: pd.DataFrame, max_cycle_length: int
) -> tuple[tuple[object, ...], ...]:
    """Enumerate unique undirected simple cycles within the requested limit."""
    ligands = _network_ligands(network)
    adjacency = {ligand: set() for ligand in ligands}
    for row in network.itertuples(index=False):
        adjacency[row.ligand_A].add(row.ligand_B)
        adjacency[row.ligand_B].add(row.ligand_A)

    cycles: set[tuple[object, ...]] = set()
    for start in ligands:
        path = [start]
        visited = {start}
        stack = [(start, iter(sorted(adjacency[start], key=str)))]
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
                if 3 <= len(path) <= max_cycle_length:
                    cycles.add(_canonical_cycle(path))
                continue
            if neighbor in visited or len(path) >= max_cycle_length:
                continue
            path.append(neighbor)
            visited.add(neighbor)
            stack.append((neighbor, iter(sorted(adjacency[neighbor], key=str))))
    return tuple(sorted(cycles, key=lambda cycle: (len(cycle), tuple(map(str, cycle)))))


def _cycle_closure_numpy(
    network: pd.DataFrame, max_cycle_length: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate Cinnabar-compatible cycle and edge summaries in kJ/mol."""
    edge_data = {}
    for row in network.itertuples(index=False):
        edge_data[frozenset((row.ligand_A, row.ligand_B))] = (
            row.ligand_A,
            row.ligand_B,
            float(row.DDG_kJ_mol),
            float(row.DDG_uncertainty_kJ_mol),
        )

    cycle_rows = []
    edge_values: dict[frozenset[object], list[float]] = {
        pair: [] for pair in edge_data
    }
    for cycle in _find_simple_cycles(network, max_cycle_length):
        signed_values = []
        uncertainties = []
        cycle_pairs = []
        for source, target in zip(cycle, cycle[1:] + cycle[:1]):
            pair = frozenset((source, target))
            stored_source, stored_target, value, uncertainty = edge_data[pair]
            signed_values.append(
                value if (source, target) == (stored_source, stored_target) else -value
            )
            uncertainties.append(uncertainty)
            cycle_pairs.append(pair)
        closure = abs(math.fsum(signed_values))
        propagated_uncertainty = math.sqrt(
            math.fsum(value * value for value in uncertainties)
        )
        scaled_closure = closure / math.sqrt(len(cycle))
        cycle_rows.append(
            {
                "source": "ATM-RBFE",
                "cycle": cycle,
                "cc_unc_normalized": closure / propagated_uncertainty,
                "cc_kJ_mol": closure,
                "cc_per_sqrt_edge_kJ_mol": scaled_closure,
            }
        )
        for pair in cycle_pairs:
            edge_values[pair].append(scaled_closure)

    cycles = pd.DataFrame(cycle_rows, columns=CYCLE_COLUMNS)
    edge_rows = []
    for pair, values in edge_values.items():
        if not values:
            continue
        ligand_a, ligand_b = sorted(pair, key=str)
        edge_rows.append(
            {
                "source": "ATM-RBFE",
                "ligandA": ligand_a,
                "ligandB": ligand_b,
                "n_cycles": len(values),
                "mean_cc_per_sqrt_edge_kJ_mol": math.fsum(values) / len(values),
                "max_cc_per_sqrt_edge_kJ_mol": max(values),
            }
        )
    edges = pd.DataFrame(edge_rows, columns=CYCLE_EDGE_COLUMNS)
    if not edges.empty:
        edges = edges.sort_values(["ligandA", "ligandB"], kind="stable").reset_index(drop=True)
    return cycles, edges


def cycle_closure_diagnostics(
    network: pd.DataFrame, max_cycle_length: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cycle- and edge-level closure diagnostics in kJ/mol."""
    _validate_network(network)
    if max_cycle_length < 3:
        raise ValueError("Maximum cycle length must be at least 3")

    return _cycle_closure_numpy(network, max_cycle_length)


def analyze(
    network: pd.DataFrame,
    experimental: pd.DataFrame,
    backend: str = "auto",
    edge_weights: str = "uncertainty",
) -> pd.DataFrame:
    """Fit network energies and align their mean to the experimental mean.

    ``backend`` is ``auto``, ``numpy`` or ``cinnabar``. ``auto`` uses Cinnabar
    when it is installed and agrees with the stable NumPy fit. Without
    Cinnabar it uses the NumPy fit silently; on a numeric mismatch it uses
    the NumPy fit and emits a ``CinnabarMismatchWarning``. ``cinnabar`` raises
    on a mismatch instead. ``numpy`` never calls Cinnabar. In ``auto`` and
    ``cinnabar``, structural problems in Cinnabar's output and errors raised
    by Cinnabar itself are fatal. The estimator used is stored in
    ``result.attrs["estimator"]``.

    ``edge_weights`` is ``uncertainty`` (default, 1/SD^2 weights, the
    Cinnabar estimator) or ``equal`` (every edge weighted the same, as in
    FEP+ cycle closure). Cinnabar always weights by the edge SDs, so
    ``equal`` uses only the NumPy fit: ``auto`` then never calls Cinnabar,
    and ``cinnabar`` raises ``ValueError``. The mode is stored in
    ``result.attrs["edge_weights"]``.
    """
    _validate_inputs(network, experimental)
    _check_connected(network)
    if backend not in {"auto", "numpy", "cinnabar"}:
        raise ValueError("backend must be 'auto', 'numpy', or 'cinnabar'")
    if edge_weights not in EDGE_WEIGHT_MODES:
        raise ValueError("edge_weights must be 'uncertainty' or 'equal'")
    if backend == "cinnabar" and edge_weights == "equal":
        raise ValueError(
            "Cinnabar supports only uncertainty weighting. Use "
            "backend='numpy' or backend='auto' with edge_weights='equal'."
        )

    # Keep one stable reference fit for every backend. Besides providing the
    # NumPy result, it detects Cinnabar outputs that lose a weak but resolvable
    # edge or report an inconsistent covariance.
    try:
        stable_fit = _fit_network_numpy(network, edge_weights)
    except ValueError as exc:
        # Inputs were validated above, so every error here is numerical. The
        # stable fit runs before any backend, so it stops all of them.
        raise ValueError(
            f"{exc}. This applies to every backend, because the stable NumPy "
            "fit runs first"
        ) from exc
    calculated = stable_fit
    if edge_weights == "equal":
        # Cinnabar has no equal-weight mode, so the NumPy fit is the result
        # for numpy and auto alike (cinnabar + equal was rejected above).
        estimator = "NumPy least squares (equal edge weights)"
    else:
        estimator = "NumPy weighted least squares"
    if backend == "cinnabar":
        cinnabar_fit = _fit_network_cinnabar(network)
        try:
            _check_cinnabar_fit(cinnabar_fit, stable_fit)
        except CinnabarMismatchError as exc:
            # An explicit request never falls back; point to the options that do.
            raise CinnabarMismatchError(
                f"{exc}. Use backend='auto' or backend='numpy' to get the "
                "stable NumPy fit."
            ) from exc
        calculated = cinnabar_fit
        estimator = "OpenFreeEnergy Cinnabar"
    elif backend == "auto" and edge_weights == "uncertainty":
        try:
            cinnabar_fit = _fit_network_cinnabar(network)
            _check_cinnabar_fit(cinnabar_fit, stable_fit)
        except CinnabarUnavailableError:
            pass
        except CinnabarMismatchError as exc:
            # The NumPy fit is valid, so keep it and say why Cinnabar was dropped.
            warnings.warn(
                f"{exc}. Using NumPy weighted least squares instead.",
                CinnabarMismatchWarning,
                stacklevel=2,
            )
        else:
            calculated = cinnabar_fit
            estimator = "OpenFreeEnergy Cinnabar"

    # Join by ligand name, then fit the single undetermined additive constant.
    result = experimental[["ligand", "DG_exp_kJ_mol"]].merge(
        calculated[["ligand", "DG_calc_kJ_mol", "DG_calc_uncertainty_kJ_mol"]],
        on="ligand",
        validate="one_to_one",
    )
    shift = (result["DG_exp_kJ_mol"] - result["DG_calc_kJ_mol"]).mean()
    result["DG_calc_kJ_mol"] += shift

    # Stable ordering makes output comparisons reproducible.
    result = result.sort_values("ligand", kind="stable").reset_index(drop=True)
    result.attrs["mean_shift_kJ_mol"] = float(shift)
    result.attrs["estimator"] = estimator
    result.attrs["edge_weights"] = edge_weights
    return result


def _write_csvs_atomically(outputs: list[tuple[pd.DataFrame, Path]]) -> None:
    """Stage every CSV before replacing any requested output file."""
    staged: list[tuple[Path, Path]] = []
    try:
        for data, destination in outputs:
            destination = destination.resolve()
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as handle:
                data.to_csv(handle, index=False, float_format="%.6f")
                staged.append((Path(handle.name), destination))

        # Each replacement is atomic, and calculation/serialization finishes first.
        for temporary, destination in staged:
            os.replace(temporary, destination)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def _same_file(first: Path, second: Path) -> bool:
    """Compare paths safely even when a requested output does not exist yet."""
    first = first.resolve()
    second = second.resolve()
    if first == second:
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def _validate_output_paths(inputs: Sequence[Path], outputs: Sequence[Path]) -> None:
    """Prevent any main or derived output from replacing an input CSV."""
    if any(_same_file(output, input_path) for output in outputs for input_path in inputs):
        raise ValueError("Output files must differ from both input CSV files")


def read_inputs(
    network_path: Path, experimental_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both CSVs while preserving ligand identifiers exactly as written."""
    network = pd.read_csv(
        network_path,
        dtype={"ligand_A": str, "ligand_B": str},
        keep_default_na=False,
    )
    experimental = pd.read_csv(
        experimental_path,
        dtype={"ligand": str},
        keep_default_na=False,
    )
    return network, experimental


def _report_warnings(caught: Sequence[warnings.WarningMessage]) -> None:
    """Print warnings recorded during ``analyze`` on stderr.

    A ``CinnabarMismatchWarning`` becomes one ``Warning: ...`` line. Other
    warnings keep Python's usual ``file:line`` format.
    """
    for warning in caught:
        if issubclass(warning.category, CinnabarMismatchWarning):
            print(f"Warning: {warning.message}", file=sys.stderr)
        else:
            warnings.showwarning(
                warning.message, warning.category, warning.filename, warning.lineno
            )


def main() -> None:
    """Read CSV inputs, run the analysis, and write the requested CSV files.

    CLI warning policy: a ``CinnabarMismatchWarning`` from ``auto`` is always
    printed as one ``Warning: ...`` line on stderr, even under ``-W ignore``,
    because it says which estimator produced the output. Other warnings follow
    Python's filters. Warnings recorded before a failure are still printed,
    ahead of the error message.
    """
    parser = argparse.ArgumentParser(
        description="Reconstruct and mean-align ligand free energies from an RBFE network."
    )
    parser.add_argument("network_csv", type=Path, help="RBFE edge CSV in kJ/mol")
    parser.add_argument("experimental_csv", type=Path, help="Experimental DG CSV in kJ/mol")
    parser.add_argument("-o", "--output", type=Path, default=Path("calculated_abfe.csv"))
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "cinnabar"),
        default="auto",
        help=(
            "network estimator (default: auto; Cinnabar when installed and "
            "consistent with the NumPy fit, otherwise NumPy; a broken "
            "Cinnabar installation or a Cinnabar error stops the run)"
        ),
    )
    parser.add_argument(
        "--edge-weights",
        choices=EDGE_WEIGHT_MODES,
        default="uncertainty",
        help=(
            "edge weighting of the network fit (default: uncertainty, weights "
            "1/SD^2 as in Cinnabar; equal gives every edge the same weight, as "
            "FEP+ cycle closure does, and uses only the NumPy fit)"
        ),
    )
    parser.add_argument(
        "--cycle-closure",
        type=int,
        metavar="N",
        help="Assess all cycles containing at most N ligands (N must be at least 3)",
    )
    args = parser.parse_args()
    # analyze rejects this pair with a hint that names the Python arguments;
    # stop here first so the CLI hint names the flags instead.
    if args.backend == "cinnabar" and args.edge_weights == "equal":
        parser.error(
            "Cinnabar supports only uncertainty weighting. Use --backend numpy "
            "or --backend auto with --edge-weights equal."
        )

    try:
        if args.cycle_closure is not None and args.cycle_closure < 3:
            raise ValueError("--cycle-closure must be at least 3")
        cycle_path = args.output.with_name(f"{args.output.stem}_cycle_closure.csv")
        edge_path = args.output.with_name(
            f"{args.output.stem}_cycle_closure_edges.csv"
        )
        requested_paths = [args.output]
        if args.cycle_closure is not None:
            requested_paths.extend((cycle_path, edge_path))
        _validate_output_paths(
            (args.network_csv, args.experimental_csv), requested_paths
        )
        network, experimental = read_inputs(args.network_csv, args.experimental_csv)
        caught: list[warnings.WarningMessage] = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", CinnabarMismatchWarning)
                result = analyze(
                    network,
                    experimental,
                    backend=args.backend,
                    edge_weights=args.edge_weights,
                )
        finally:
            # Replay even when analyze fails, so earlier warnings are not lost.
            _report_warnings(caught)
        outputs = [(result, args.output)]

        if args.cycle_closure is not None:
            cycles, cycle_edges = cycle_closure_diagnostics(
                network, max_cycle_length=args.cycle_closure
            )
            outputs.extend([(cycles, cycle_path), (cycle_edges, edge_path)])

        # Do not touch output files until every requested calculation has succeeded.
        _write_csvs_atomically(outputs)
    except CinnabarMismatchError as exc:
        # analyze's hint names the Python argument; give the CLI flags instead.
        detail = exc.__cause__ if exc.__cause__ is not None else exc
        parser.error(
            f"{detail}. Use --backend auto or --backend numpy to get the "
            "stable NumPy fit."
        )
    except Exception as exc:
        parser.error(str(exc))

    print(f"Ligands: {len(result)}")
    print(f"Estimator: {result.attrs['estimator']}")
    print(f"Mean alignment shift: {result.attrs['mean_shift_kJ_mol']:.6f} kJ/mol")
    print(f"Output: {args.output}")
    if args.cycle_closure is not None:
        print(f"Cycles detected: {len(cycles)}")
        if cycles.empty:
            print(f"No cycles containing 3-{args.cycle_closure} ligands were found")
        else:
            largest = cycles["cc_unc_normalized"].max()
            print(f"Largest normalized closure error: {largest:.6f}")
        print(f"Cycle output: {cycle_path}")
        print(f"Cycle-edge output: {edge_path}")


if __name__ == "__main__":
    main()
