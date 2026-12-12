"""Reconstruction tests for rbfe_to_abfe.analyze, its backends and the Cinnabar check."""

from __future__ import annotations

import itertools
import math
import unittest
from unittest import mock
import warnings

import numpy as np
import pandas as pd

from tests.support import load_script_module


try:
    from cinnabar.femap import FEMap  # noqa: F401
    from openff.units import unit  # noqa: F401
except ImportError:
    HAS_CINNABAR = False
else:
    HAS_CINNABAR = True


class RbfeToAbfeReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rbfe = load_script_module("rbfe_to_abfe.py", "rbfe_to_abfe_reconstruction_test")

    def network(self):
        # Hidden ligand energies are L1=0, L2=2, L3=-1, and L4=3.
        return pd.DataFrame(
            [
                ["L1", "L2", 2.0, 0.20],
                ["L2", "L3", -3.0, 0.30],
                ["L3", "L1", 1.0, 0.25],
                ["L2", "L4", 1.0, 0.40],
                ["L4", "L1", -3.0, 0.35],
                ["L3", "L4", 4.0, 0.30],
            ],
            columns=["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
        )

    def experimental(self, offset: float = -20.0):
        hidden = {"L1": 0.0, "L2": 2.0, "L3": -1.0, "L4": 3.0}
        return pd.DataFrame(
            [[ligand, value + offset] for ligand, value in hidden.items()],
            columns=["ligand", "DG_exp_kJ_mol"],
        )

    def test_consistent_network_reproduces_pairwise_differences_and_alignment(self):
        network = self.network()
        result = self.rbfe.analyze(network, self.experimental())
        values = result.set_index("ligand")["DG_calc_kJ_mol"].to_dict()

        self.assertEqual(list(result["ligand"]), ["L1", "L2", "L3", "L4"])
        self.assertEqual(
            list(result.columns),
            [
                "ligand",
                "DG_exp_kJ_mol",
                "DG_calc_kJ_mol",
                "DG_calc_uncertainty_kJ_mol",
            ],
        )
        for row in network.itertuples(index=False):
            self.assertAlmostEqual(values[row.ligand_B] - values[row.ligand_A], row.DDG_kJ_mol, places=10)

        self.assertAlmostEqual(
            result["DG_calc_kJ_mol"].mean(),
            result["DG_exp_kJ_mol"].mean(),
            places=10,
        )
        self.assertTrue(result["DG_calc_uncertainty_kJ_mol"].map(math.isfinite).all())
        self.assertTrue((result["DG_calc_uncertainty_kJ_mol"] > 0.0).all())

    def test_explicit_numpy_backend_is_reported(self):
        result = self.rbfe.analyze(
            self.network(), self.experimental(), backend="numpy"
        )

        self.assertEqual(result.attrs["estimator"], "NumPy weighted least squares")

    @unittest.skipUnless(HAS_CINNABAR, "OpenFreeEnergy Cinnabar is not installed")
    def test_explicit_cinnabar_backend_is_exercised_when_installed(self):
        network = self.network()
        # Break one edge so the connected, unequal-uncertainty network has
        # nonzero cycle closure and tests a genuine weighted compromise.
        network.loc[5, "DDG_kJ_mol"] += 0.5
        cycles, _ = self.rbfe.cycle_closure_diagnostics(
            network, max_cycle_length=4
        )
        self.assertTrue((cycles["cc_kJ_mol"] > 0.0).any())

        experimental = self.experimental()
        numpy_result = self.rbfe.analyze(
            network, experimental, backend="numpy"
        )
        cinnabar_result = self.rbfe.analyze(
            network, experimental, backend="cinnabar"
        )

        self.assertEqual(numpy_result.attrs["estimator"], "NumPy weighted least squares")
        self.assertEqual(cinnabar_result.attrs["estimator"], "OpenFreeEnergy Cinnabar")
        columns = [
            "ligand",
            "DG_calc_kJ_mol",
            "DG_calc_uncertainty_kJ_mol",
        ]
        pd.testing.assert_frame_equal(
            cinnabar_result[columns],
            numpy_result[columns],
            check_exact=False,
            rtol=1.0e-10,
            atol=1.0e-10,
        )

    def test_positive_a_to_b_edge_has_positive_reconstructed_difference(self):
        result = self.rbfe.analyze(self.network(), self.experimental())
        values = result.set_index("ligand")["DG_calc_kJ_mol"]

        # The input convention is DDG(A -> B) = G(B) - G(A).
        self.assertGreater(values["L2"] - values["L1"], 0.0)
        self.assertAlmostEqual(values["L2"] - values["L1"], 2.0, places=10)

    def test_common_experimental_offset_shifts_only_the_aligned_values(self):
        network = self.network()
        first = self.rbfe.analyze(network, self.experimental(-20.0))
        shifted = self.rbfe.analyze(network, self.experimental(-10.0))

        for column in ("DG_calc_kJ_mol",):
            for left, right in zip(first[column], shifted[column]):
                self.assertAlmostEqual(right - left, 10.0, places=10)
        for left, right in zip(
            first["DG_calc_uncertainty_kJ_mol"],
            shifted["DG_calc_uncertainty_kJ_mol"],
        ):
            self.assertAlmostEqual(left, right, places=12)

        first_values = first.set_index("ligand")["DG_calc_kJ_mol"]
        shifted_values = shifted.set_index("ligand")["DG_calc_kJ_mol"]
        for row in network.itertuples(index=False):
            first_difference = first_values[row.ligand_B] - first_values[row.ligand_A]
            shifted_difference = shifted_values[row.ligand_B] - shifted_values[row.ligand_A]
            self.assertAlmostEqual(first_difference, shifted_difference, places=12)

    def test_reversing_edge_storage_direction_does_not_change_the_fit(self):
        network = self.network()
        reversed_network = network.copy()
        rows_to_reverse = [0, 3, 5]
        for index in rows_to_reverse:
            ligand_a = reversed_network.loc[index, "ligand_A"]
            reversed_network.loc[index, "ligand_A"] = reversed_network.loc[index, "ligand_B"]
            reversed_network.loc[index, "ligand_B"] = ligand_a
            reversed_network.loc[index, "DDG_kJ_mol"] *= -1.0

        original = self.rbfe.analyze(network, self.experimental())
        reversed_result = self.rbfe.analyze(reversed_network, self.experimental())

        pd.testing.assert_frame_equal(original, reversed_result, atol=1e-12, rtol=1e-12)

    def test_scaling_all_edge_uncertainties_scales_only_output_uncertainties(self):
        network = self.network()
        scaled_network = network.copy()
        scaled_network["DDG_uncertainty_kJ_mol"] *= 2.0

        original = self.rbfe.analyze(network, self.experimental())
        scaled = self.rbfe.analyze(scaled_network, self.experimental())

        self.assertTrue(
            (original["DG_calc_kJ_mol"] - scaled["DG_calc_kJ_mol"])
            .abs()
            .lt(1e-12)
            .all()
        )
        for first, second in zip(
            original["DG_calc_uncertainty_kJ_mol"],
            scaled["DG_calc_uncertainty_kJ_mol"],
        ):
            self.assertAlmostEqual(second, 2.0 * first, places=12)

    def test_three_ligand_chain_matches_analytic_fit_across_uncertainty_ratios(self):
        """numpy and auto return the exact tree fit at every ratio; only cinnabar may reject."""
        # A-B-C is a tree, so its edge differences determine all energies
        # exactly, independent of weights. The formulas below independently
        # propagate both independent edge uncertainties through the zero-mean
        # gauge. Both directions are covered: a loose B->C edge and, as in
        # issue #11, a very precise A->B edge.
        experimental = pd.DataFrame(
            [["A", 0.0], ["B", 1.0], ["C", 3.0]],
            columns=["ligand", "DG_exp_kJ_mol"],
        )
        backends = ["numpy", "auto"]
        if HAS_CINNABAR:
            backends.append("cinnabar")

        uncertainty_pairs = [
            (1.0, sigma_bc)
            for sigma_bc in (1.0e-4, 1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e6, 1.0e8)
        ] + [
            (sigma_ab, 1.0)
            # 2e-9 (kappa about 5e8) is the smallest value: 1e-9 gives
            # kappa = 999999999.9999999, one rounding step from the 1e9 limit.
            for sigma_ab in (1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8, 2.0e-9)
        ]
        for sigma_ab, sigma_bc in uncertainty_pairs:
            network = pd.DataFrame(
                [["A", "B", 1.0, sigma_ab], ["B", "C", 2.0, sigma_bc]],
                columns=[
                    "ligand_A",
                    "ligand_B",
                    "DDG_kJ_mol",
                    "DDG_uncertainty_kJ_mol",
                ],
            )
            expected_sd = {
                "A": math.hypot(2.0 * sigma_ab / 3.0, sigma_bc / 3.0),
                "B": math.hypot(sigma_ab / 3.0, sigma_bc / 3.0),
                "C": math.hypot(sigma_ab / 3.0, 2.0 * sigma_bc / 3.0),
            }
            ratio = max(sigma_ab, sigma_bc) / min(sigma_ab, sigma_bc)
            for backend in backends:
                with self.subTest(
                    sigma_ab=sigma_ab, sigma_bc=sigma_bc, backend=backend
                ):
                    try:
                        # auto may warn that it replaced Cinnabar with NumPy;
                        # the returned values are checked below either way.
                        with warnings.catch_warnings():
                            warnings.simplefilter(
                                "ignore", self.rbfe.CinnabarMismatchWarning
                            )
                            result = self.rbfe.analyze(
                                network, experimental, backend=backend
                            )
                    except self.rbfe.CinnabarMismatchError:
                        # Cinnabar solves through the normal matrix and loses
                        # precision at large uncertainty ratios. Only an
                        # explicit cinnabar request may stop on that; numpy
                        # and auto must always return the exact tree fit.
                        if backend != "cinnabar":
                            raise
                        self.assertGreater(ratio, 1.0e4)
                        continue

                    values = result.set_index("ligand")
                    for ligand, expected_energy in (("A", 0.0), ("B", 1.0), ("C", 3.0)):
                        self.assertAlmostEqual(
                            values.loc[ligand, "DG_calc_kJ_mol"],
                            expected_energy,
                            delta=1.0e-7,
                        )
                    self.assertAlmostEqual(
                        values.loc["B", "DG_calc_kJ_mol"]
                        - values.loc["A", "DG_calc_kJ_mol"],
                        1.0,
                        delta=1.0e-7,
                    )
                    self.assertAlmostEqual(
                        values.loc["C", "DG_calc_kJ_mol"]
                        - values.loc["B", "DG_calc_kJ_mol"],
                        2.0,
                        delta=1.0e-7,
                    )
                    for ligand in ("A", "B", "C"):
                        self.assertTrue(
                            math.isclose(
                                values.loc[ligand, "DG_calc_uncertainty_kJ_mol"],
                                expected_sd[ligand],
                                rel_tol=1.0e-7,
                                abs_tol=1.0e-7,
                            )
                        )

    def test_energy_operator_maps_edge_values_to_zero_mean_energies(self):
        network = pd.DataFrame(
            [["A", "B", 1.0, 1.0e-8], ["B", "C", 2.0, 1.0]],
            columns=[
                "ligand_A",
                "ligand_B",
                "DDG_kJ_mol",
                "DDG_uncertainty_kJ_mol",
            ],
        )
        ligands, operator = self.rbfe._energy_operator(network)

        self.assertEqual(ligands, ["A", "B", "C"])
        np.testing.assert_allclose(
            operator,
            [[-2.0 / 3.0, -1.0 / 3.0],
             [1.0 / 3.0, -1.0 / 3.0],
             [1.0 / 3.0, 2.0 / 3.0]],
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(operator.sum(axis=0), [0.0, 0.0], atol=1.0e-12)

    def test_cinnabar_check_allows_gauge_shift_and_rejects_bad_uncertainty(self):
        stable_fit = self.rbfe._fit_network_numpy(self.network())
        candidate = stable_fit.copy()
        candidate["DG_calc_kJ_mol"] += 12.5

        # A common offset is an arbitrary gauge; uncertainty changes are not.
        self.rbfe._check_cinnabar_fit(candidate, stable_fit)
        candidate.loc[0, "DG_calc_uncertainty_kJ_mol"] *= 1.01
        # The subclass matters: auto falls back only on CinnabarMismatchError.
        with self.assertRaisesRegex(
            self.rbfe.CinnabarMismatchError, "edge-propagated uncertainties"
        ):
            self.rbfe._check_cinnabar_fit(candidate, stable_fit)

    def test_numeric_cinnabar_errors_fall_back_under_strict_floating_point(self):
        """NaN, infinity and SD-only errors are mismatches in both modes.

        Under ``np.errstate(all="raise")`` a mismatch must still be classified
        as ``CinnabarMismatchError``, not surface as ``FloatingPointError``.
        """
        def corrupt(column, value=None, factor=None):
            """Return a fake Cinnabar fit with one value of ``column`` changed."""
            def fit(network):
                """Copy the stable fit and corrupt its first ligand."""
                calculated = self.rbfe._fit_network_numpy(network)
                if factor is None:
                    calculated.loc[0, column] = value
                else:
                    calculated.loc[0, column] *= factor
                return calculated
            return fit

        cases = {
            "nan energy": (corrupt("DG_calc_kJ_mol", np.nan), "non-finite energies"),
            "+inf energy": (corrupt("DG_calc_kJ_mol", np.inf), "non-finite energies"),
            "-inf energy": (corrupt("DG_calc_kJ_mol", -np.inf), "non-finite energies"),
            "nan SD": (
                corrupt("DG_calc_uncertainty_kJ_mol", np.nan),
                "non-finite uncertainties",
            ),
            "inf SD": (
                corrupt("DG_calc_uncertainty_kJ_mol", np.inf),
                "non-finite uncertainties",
            ),
            "SD only": (
                corrupt("DG_calc_uncertainty_kJ_mol", factor=1.01),
                "edge-propagated uncertainties",
            ),
        }
        network, experimental = self.network(), self.experimental()
        expected = self.rbfe.analyze(network, experimental, backend="numpy")
        for name, (fit, message) in cases.items():
            with self.subTest(case=name, backend="auto"), \
                    mock.patch.object(self.rbfe, "_fit_network_cinnabar", fit), \
                    np.errstate(all="raise"):
                with self.assertWarnsRegex(self.rbfe.CinnabarMismatchWarning, message):
                    result = self.rbfe.analyze(network, experimental, backend="auto")
                self.assertEqual(result.attrs["estimator"], "NumPy weighted least squares")
                pd.testing.assert_frame_equal(result, expected)
            with self.subTest(case=name, backend="cinnabar"), \
                    mock.patch.object(self.rbfe, "_fit_network_cinnabar", fit), \
                    np.errstate(all="raise"):
                with self.assertRaisesRegex(
                    self.rbfe.CinnabarMismatchError, message
                ) as caught:
                    self.rbfe.analyze(network, experimental, backend="cinnabar")
                self.assertIs(type(caught.exception), self.rbfe.CinnabarMismatchError)


    def fake_cinnabar(self, energy_error: float = 0.0, gauge_offset: float = 12.5):
        """Patch the Cinnabar boundary with a shifted copy of the stable fit.

        ``gauge_offset`` mimics Cinnabar's arbitrary zero point, which the check
        must ignore. ``energy_error`` moves one ligand to mimic lost precision.
        This lets the fallback run in the pip job, which has no Cinnabar.
        """
        def fit(network):
            """Return the stable fit, shifted and optionally perturbed."""
            calculated = self.rbfe._fit_network_numpy(network)
            calculated["DG_calc_kJ_mol"] += gauge_offset
            calculated.loc[0, "DG_calc_kJ_mol"] += energy_error
            return calculated

        return mock.patch.object(self.rbfe, "_fit_network_cinnabar", fit)

    def test_auto_warns_and_uses_numpy_when_cinnabar_disagrees(self):
        """auto keeps the NumPy fit and warns when Cinnabar is off by 1e-3 kJ/mol."""
        network, experimental = self.network(), self.experimental()
        expected = self.rbfe.analyze(network, experimental, backend="numpy")

        with self.fake_cinnabar(energy_error=1.0e-3):
            with self.assertWarnsRegex(
                self.rbfe.CinnabarMismatchWarning,
                "Cinnabar energies disagree with the stable weighted fit",
            ):
                result = self.rbfe.analyze(network, experimental, backend="auto")

        self.assertEqual(result.attrs["estimator"], "NumPy weighted least squares")
        pd.testing.assert_frame_equal(result, expected)

    def test_explicit_cinnabar_backend_rejects_a_mismatch(self):
        """An explicit cinnabar request raises and names the API alternatives."""
        with self.fake_cinnabar(energy_error=1.0e-3):
            with self.assertRaisesRegex(
                self.rbfe.CinnabarMismatchError,
                "backend='auto' or backend='numpy'",
            ) as caught:
                self.rbfe.analyze(
                    self.network(), self.experimental(), backend="cinnabar"
                )
        # CLI flags belong to the command line, not the Python API.
        self.assertNotIn("--backend", str(caught.exception))

    def test_matching_cinnabar_fit_is_kept_by_both_backends(self):
        """A Cinnabar fit that differs only by a gauge offset is used without a warning."""
        network, experimental = self.network(), self.experimental()
        expected = self.rbfe.analyze(network, experimental, backend="numpy")
        columns = ["ligand", "DG_exp_kJ_mol", "DG_calc_kJ_mol"]

        for backend in ("auto", "cinnabar"):
            with self.subTest(backend=backend), self.fake_cinnabar():
                with warnings.catch_warnings():
                    warnings.simplefilter("error", self.rbfe.CinnabarMismatchWarning)
                    result = self.rbfe.analyze(network, experimental, backend=backend)
                self.assertEqual(result.attrs["estimator"], "OpenFreeEnergy Cinnabar")
                pd.testing.assert_frame_equal(
                    result[columns], expected[columns], atol=1.0e-12, rtol=0.0
                )

    def test_incomplete_cinnabar_output_is_fatal_even_for_auto(self):
        """Missing ligands in Cinnabar output are a structural error, not a mismatch."""
        def fit(network):
            """Return the stable fit without its first ligand."""
            return self.rbfe._fit_network_numpy(network).iloc[1:]

        with mock.patch.object(self.rbfe, "_fit_network_cinnabar", fit):
            with self.assertRaisesRegex(ValueError, "incomplete ligand fit") as caught:
                self.rbfe.analyze(self.network(), self.experimental(), backend="auto")
        self.assertNotIsInstance(caught.exception, self.rbfe.CinnabarMismatchError)

    def test_condition_number_error_says_it_applies_to_every_backend(self):
        """The condition-number stop names every backend, not only NumPy."""
        # kappa = 1e10 exceeds the 1e9 limit; the check runs before Cinnabar.
        network = pd.DataFrame(
            [["A", "B", 1.0, 1.0e-10], ["B", "C", 2.0, 1.0]],
            columns=["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
        )
        experimental = pd.DataFrame(
            [["A", 0.0], ["B", 1.0], ["C", 3.0]], columns=["ligand", "DG_exp_kJ_mol"]
        )
        for backend in ("numpy", "auto", "cinnabar"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(
                    ValueError,
                    "numerically unsafe: .*This applies to every backend",
                ):
                    self.rbfe.analyze(network, experimental, backend=backend)

    def test_energy_operator_message_names_no_backend(self):
        """The shared fit is also used by QualStat, which has no backend option."""
        network = pd.DataFrame(
            [["A", "B", 1.0, 1.0e-10], ["B", "C", 2.0, 1.0]],
            columns=["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
        )
        with self.assertRaisesRegex(ValueError, "numerically unsafe") as caught:
            self.rbfe._energy_operator(network)
        self.assertNotIn("backend", str(caught.exception))

    # Precise edges B->C, C->D, D->B form a triangle with closure
    # +1 kJ/mol (1e8 times their SD of 1e-8 kJ/mol); A joins only through the
    # loose edge A->B. The exact fit spreads the closure over the triangle,
    # (2/3, 2/3, -4/3), and fits A->B = 1 exactly. Before the roundoff check,
    # the SVD fit leaked the closure into A->B (1.54 or 0.91 kJ/mol,
    # depending on row order) while passing the condition-number limit.
    B1_ROWS = (
        ("C", "D", 1.0, 1.0e-8),
        ("B", "C", 1.0, 1.0e-8),
        ("A", "B", 1.0, 1.0),
        ("D", "B", -1.0, 1.0e-8),
    )
    B1_EXPERIMENTAL = (("A", -1.0), ("B", 0.0), ("C", 1.0), ("D", 2.0))

    def b1_networks(self, rows):
        """Yield every row order of ``rows`` as a network DataFrame."""
        for order in itertools.permutations(rows):
            yield pd.DataFrame(
                list(order),
                columns=[
                    "ligand_A",
                    "ligand_B",
                    "DDG_kJ_mol",
                    "DDG_uncertainty_kJ_mol",
                ],
            )

    def assert_fit_matches_edges(self, network, exact):
        """Check every fitted edge difference against ``exact`` within 1e-7 kJ/mol."""
        result = self.rbfe.analyze(
            network,
            pd.DataFrame(self.B1_EXPERIMENTAL, columns=["ligand", "DG_exp_kJ_mol"]),
            backend="numpy",
        ).set_index("ligand")["DG_calc_kJ_mol"]
        for row in network.itertuples(index=False):
            self.assertAlmostEqual(
                result[row.ligand_B] - result[row.ligand_A],
                exact[(row.ligand_A, row.ligand_B)],
                delta=1.0e-7,
            )

    def test_inconsistent_precise_cycle_is_rejected_in_every_order(self):
        """Every backend refuses the inconsistent precise cycle, whatever the row order."""
        experimental = pd.DataFrame(
            self.B1_EXPERIMENTAL, columns=["ligand", "DG_exp_kJ_mol"]
        )
        for order, network in enumerate(self.b1_networks(self.B1_ROWS)):
            for backend in ("numpy", "auto", "cinnabar"):
                with self.subTest(order=order, backend=backend):
                    # The check runs before Cinnabar, so no install is needed.
                    with self.assertRaisesRegex(
                        ValueError, "closure error in precisely weighted cycles"
                    ):
                        self.rbfe.analyze(network, experimental, backend=backend)

    def test_consistent_precise_cycle_is_accepted_and_accurate(self):
        """The same high-kappa topology passes when its precise cycle closes."""
        rows = list(self.B1_ROWS)
        rows[3] = ("D", "B", -2.0, 1.0e-8)
        exact = {("C", "D"): 1.0, ("B", "C"): 1.0, ("A", "B"): 1.0, ("D", "B"): -2.0}
        for order, network in enumerate(self.b1_networks(rows)):
            with self.subTest(order=order):
                self.assert_fit_matches_edges(network, exact)

    def test_roundoff_limit_separates_nearby_triangle_sds(self):
        """The roundoff check rejects and accepts on either side of its limit.

        With the inconsistent triangle at SD 2.5e-5 kJ/mol the estimate is
        about 1.07e-6 kJ/mol (above the 1e-6 limit); at SD 3e-5 it is about
        7.4e-7. The margins (7% and 26%) are far larger than differences
        between linear algebra libraries. A loosened limit or a dropped
        residual term would make the first case pass.
        """
        for triangle_sd, rejected in ((2.5e-5, True), (3.0e-5, False)):
            # Keep the loose bridge A->B at SD 1; only the triangle changes.
            rows = [
                (a, b, value, 1.0 if (a, b) == ("A", "B") else triangle_sd)
                for a, b, value, _ in self.B1_ROWS
            ]
            for order, network in enumerate(self.b1_networks(rows)):
                with self.subTest(triangle_sd=triangle_sd, order=order):
                    if rejected:
                        with self.assertRaisesRegex(
                            ValueError, "closure error in precisely weighted cycles"
                        ):
                            self.rbfe._energy_operator(network)
                    else:
                        self.rbfe._energy_operator(network)

    def test_inconsistent_cycle_with_moderate_weights_is_accepted(self):
        """With an SD ratio of 1e3 the same closure is fitted accurately."""
        rows = [
            (a, b, value, 1.0 if sd == 1.0 else 1.0e-3)
            for a, b, value, sd in self.B1_ROWS
        ]
        exact = {
            ("C", "D"): 2.0 / 3.0,
            ("B", "C"): 2.0 / 3.0,
            ("A", "B"): 1.0,
            ("D", "B"): -4.0 / 3.0,
        }
        for order, network in enumerate(self.b1_networks(rows)):
            with self.subTest(order=order):
                self.assert_fit_matches_edges(network, exact)


class EdgeWeightsTests(unittest.TestCase):
    """Tests for the ``edge_weights`` option of ``analyze``.

    The triangle A->B = 1, B->C = 1, A->C = 3 has closure error 1. The
    numbers are the worked example in docs/rbfe_to_abfe_docs.md. With equal
    weights ordinary least squares moves every edge by 1/3. With SDs
    0.1 / 0.1 / 1 the weighted fit moves each edge in proportion to its
    variance: A->B and B->C by 0.01/1.02, A->C by 1/1.02.
    """

    TRIANGLE = (("A", "B", 1.0), ("B", "C", 1.0), ("A", "C", 3.0))
    EXPERIMENTAL = pd.DataFrame(
        [["A", 0.0], ["B", 1.0], ["C", 3.0]], columns=["ligand", "DG_exp_kJ_mol"]
    )

    @classmethod
    def setUpClass(cls):
        cls.rbfe = load_script_module("rbfe_to_abfe.py", "rbfe_to_abfe_edge_weights_test")

    def triangle(self, sds, order=(0, 1, 2)):
        """Return the triangle with per-edge ``sds`` and rows in ``order``."""
        rows = [self.TRIANGLE[index] + (sds[index],) for index in order]
        return pd.DataFrame(
            rows,
            columns=["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
        )

    def fitted_edges(self, result):
        """Return fitted A->B, B->C and A->C differences from an analyze result."""
        energy = result.set_index("ligand")["DG_calc_kJ_mol"]
        return (
            energy["B"] - energy["A"],
            energy["C"] - energy["B"],
            energy["C"] - energy["A"],
        )

    def test_triangle_fit_for_both_modes_in_every_row_order(self):
        """equal splits the closure evenly; uncertainty follows the edge variances."""
        cases = (
            # (edge_weights, SDs, expected A->B, B->C, A->C)
            ("equal", (0.1, 0.1, 1.0), (4.0 / 3.0, 4.0 / 3.0, 8.0 / 3.0)),
            ("equal", (0.5, 0.5, 0.5), (4.0 / 3.0, 4.0 / 3.0, 8.0 / 3.0)),
            (
                "uncertainty",
                (0.1, 0.1, 1.0),
                (1.0 + 0.01 / 1.02, 1.0 + 0.01 / 1.02, 3.0 - 1.0 / 1.02),
            ),
            ("uncertainty", (0.5, 0.5, 0.5), (4.0 / 3.0, 4.0 / 3.0, 8.0 / 3.0)),
        )
        for edge_weights, sds, expected in cases:
            for order in itertools.permutations(range(3)):
                with self.subTest(edge_weights=edge_weights, sds=sds, order=order):
                    result = self.rbfe.analyze(
                        self.triangle(sds, order),
                        self.EXPERIMENTAL,
                        backend="numpy",
                        edge_weights=edge_weights,
                    )
                    np.testing.assert_allclose(
                        self.fitted_edges(result), expected, rtol=0.0, atol=1.0e-12
                    )

    def test_equal_energies_ignore_a_common_sd_scale(self):
        """Scaling every SD keeps equal-weight energies and scales uncertainties."""
        sds = (0.1, 0.2, 0.3)
        base = self.rbfe.analyze(
            self.triangle(sds), self.EXPERIMENTAL, backend="numpy", edge_weights="equal"
        )
        scaled = self.rbfe.analyze(
            self.triangle(tuple(7.0 * sd for sd in sds)),
            self.EXPERIMENTAL,
            backend="numpy",
            edge_weights="equal",
        )
        np.testing.assert_allclose(
            scaled["DG_calc_kJ_mol"], base["DG_calc_kJ_mol"], rtol=0.0, atol=1.0e-12
        )
        np.testing.assert_allclose(
            scaled["DG_calc_uncertainty_kJ_mol"],
            7.0 * base["DG_calc_uncertainty_kJ_mol"],
            rtol=1.0e-12,
        )

    def test_equal_weights_ignore_unequal_sds_for_energies(self):
        """Under equal weights, very different SDs give the same energies."""
        results = [
            self.rbfe.analyze(
                self.triangle(sds), self.EXPERIMENTAL, backend="numpy", edge_weights="equal"
            )["DG_calc_kJ_mol"]
            for sds in ((0.1, 0.1, 1.0), (1.0, 0.01, 0.3))
        ]
        np.testing.assert_allclose(results[0], results[1], rtol=0.0, atol=1.0e-12)

    def test_equal_uncertainties_match_the_ols_operator_rows(self):
        """Propagated SDs equal the hand-derived OLS triangle formula.

        For a triangle, the centered OLS energies are
        G_A = -(d_AB + d_AC) / 3, G_B = (d_AB - d_BC) / 3 and
        G_C = (d_AC + d_BC) / 3, so for example
        sigma_A = sqrt(s_AB^2 + s_AC^2) / 3.
        """
        s_ab, s_bc, s_ac = 0.1, 0.2, 0.3
        result = self.rbfe.analyze(
            self.triangle((s_ab, s_bc, s_ac)),
            self.EXPERIMENTAL,
            backend="numpy",
            edge_weights="equal",
        ).set_index("ligand")["DG_calc_uncertainty_kJ_mol"]
        expected = {
            "A": math.hypot(s_ab, s_ac) / 3.0,
            "B": math.hypot(s_ab, s_bc) / 3.0,
            "C": math.hypot(s_ac, s_bc) / 3.0,
        }
        for ligand, value in expected.items():
            with self.subTest(ligand=ligand):
                self.assertAlmostEqual(result[ligand], value, places=12)

    def test_default_edge_weights_is_uncertainty(self):
        """Omitting edge_weights gives exactly the uncertainty-weighted result."""
        network = self.triangle((0.1, 0.1, 1.0))
        default = self.rbfe.analyze(network, self.EXPERIMENTAL, backend="numpy")
        explicit = self.rbfe.analyze(
            network, self.EXPERIMENTAL, backend="numpy", edge_weights="uncertainty"
        )
        pd.testing.assert_frame_equal(default, explicit, check_exact=True)
        self.assertEqual(default.attrs["edge_weights"], "uncertainty")
        self.assertEqual(default.attrs["estimator"], "NumPy weighted least squares")

    def test_auto_with_equal_never_calls_cinnabar(self):
        """auto + equal uses the NumPy fit without touching the Cinnabar boundary."""
        cinnabar = mock.Mock(side_effect=AssertionError("Cinnabar must not be called"))
        with mock.patch.object(self.rbfe, "_fit_network_cinnabar", cinnabar), \
                warnings.catch_warnings():
            warnings.simplefilter("error")
            result = self.rbfe.analyze(
                self.triangle((0.1, 0.1, 1.0)),
                self.EXPERIMENTAL,
                backend="auto",
                edge_weights="equal",
            )
        cinnabar.assert_not_called()
        self.assertEqual(
            result.attrs["estimator"], "NumPy least squares (equal edge weights)"
        )
        self.assertEqual(result.attrs["edge_weights"], "equal")
        np.testing.assert_allclose(
            self.fitted_edges(result), (4.0 / 3.0, 4.0 / 3.0, 8.0 / 3.0), atol=1.0e-12
        )

    def test_cinnabar_with_equal_is_rejected_with_api_hint(self):
        """cinnabar + equal raises and names the Python backend alternatives."""
        cinnabar = mock.Mock(side_effect=AssertionError("Cinnabar must not be called"))
        with mock.patch.object(self.rbfe, "_fit_network_cinnabar", cinnabar):
            with self.assertRaisesRegex(
                ValueError, "Cinnabar supports only uncertainty weighting.*backend='numpy'"
            ) as caught:
                self.rbfe.analyze(
                    self.triangle((0.1, 0.1, 1.0)),
                    self.EXPERIMENTAL,
                    backend="cinnabar",
                    edge_weights="equal",
                )
        self.assertNotIn("--backend", str(caught.exception))
        cinnabar.assert_not_called()

    def test_equal_roundoff_check_uses_the_largest_edge_sd(self):
        """Under equal weights the bootstrap noise scale is the largest edge SD.

        The triangle closes exactly, so only the bootstrap term of the
        roundoff estimate is nonzero. Equal weights do not shrink the loose
        edge, so its draws (SD 1e10 kJ/mol) give an estimate of about
        3.9e-6 kJ/mol, above the 1e-6 limit; SD 1e9 gives about 3.9e-7.
        Using the smallest SD (1 kJ/mol) would accept both. The uncertainty
        mode down-weights the loose edge and accepts both.
        """
        for loose_sd, rejected in ((1.0e9, False), (1.0e10, True)):
            network = pd.DataFrame(
                [["A", "B", 1.0, 1.0], ["B", "C", 1.0, 1.0], ["A", "C", 2.0, loose_sd]],
                columns=["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
            )
            with self.subTest(loose_sd=loose_sd):
                self.rbfe._energy_operator(network, "uncertainty")
                if rejected:
                    with self.assertRaisesRegex(
                        ValueError, "numerically unsafe: .*large edge uncertainties"
                    ):
                        self.rbfe._energy_operator(network, "equal")
                else:
                    self.rbfe._energy_operator(network, "equal")

    def test_unknown_edge_weights_is_rejected(self):
        """Only the two documented modes are accepted."""
        for invalid in ("Equal", "inverse_variance", None):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "edge_weights must be"):
                    self.rbfe.analyze(
                        self.triangle((0.1, 0.1, 1.0)),
                        self.EXPERIMENTAL,
                        backend="numpy",
                        edge_weights=invalid,
                    )


if __name__ == "__main__":
    unittest.main()
