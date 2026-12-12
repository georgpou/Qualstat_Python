"""Regression tests for floating-point decisions in network_parametric runs.

Every test goes through the public ``qualstat.run(settings.yaml)`` entry
point and reads the metric table from the written report, so it checks what
a user sees. Expected values are derived by hand in each docstring from the
exact network algebra, never recomputed the way the code computes them.

Point estimates are compared across edge orders. QualStat fits the edges in
one sorted order, so bootstrap SDs are identical across orders too; one test
checks the whole metric table.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tests.support import load_script_module, write_csv

NETWORK_HEADER = ["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"]
EXPERIMENTAL_HEADER = ["ligand", "DG_exp_kJ_mol", "DG_exp_uncertainty_kJ_mol"]
WEIGHTINGS = ("uncertainty", "equal")


class NetworkNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load QualStat once for every test in this module."""
        cls.qs = load_script_module("qualstat.py", "qualstat_network_numerics_test")

    def run_report(self, edges, experimental, *, edge_weights="uncertainty", rounds=2):
        """Write one network case, run QualStat and return {metric: (estimate, valid)}.

        ``edges`` and ``experimental`` are row lists for the two CSVs. Only a
        few bootstrap rounds are run: these tests check point estimates and,
        for taux, whether any pair is eligible (valid rounds > 0).
        """
        return {
            name: (float(estimate), int(valid))
            for name, estimate, _, valid in self.run_table_rows(
                edges, experimental, edge_weights=edge_weights, rounds=rounds
            )
        }

    def run_table_rows(self, edges, experimental, *, edge_weights="uncertainty", rounds=2):
        """Run one network case and return the metric table rows as printed.

        Each row is (metric, estimate, bootstrap SD, valid rounds) as text.
        """
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_csv(directory / "network.csv", NETWORK_HEADER, edges)
            write_csv(directory / "experimental.csv", EXPERIMENTAL_HEADER, experimental)
            settings = directory / "settings.yaml"
            settings.write_text(
                yaml.safe_dump(
                    {
                        "analysis_type": "abfe",
                        "energy_unit": "kJ/mol",
                        "input_file": "network.csv",
                        "experimental_file": "experimental.csv",
                        "output_file": "report.log",
                        "bootstrap_method": "network_parametric",
                        "bootstrap_rounds": rounds,
                        "edge_weights": edge_weights,
                        "random_seed": 2026,
                        "significance_multiplier": 1.645,
                        "statistics": {
                            name: True
                            for name in ("MAD", "RMSD", "R", "rho", "tau", "taux", "PI")
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                report = self.qs.run(settings)
        return [
            tuple(line.split())
            for line in report.splitlines()
            if len(line.split()) == 4 and line.split()[3].isdigit()
        ]

    def assert_every_order(self, edges, experimental, expected):
        """Check ``expected`` {metric: value or nan} for all edge orders and weightings."""
        for edge_weights in WEIGHTINGS:
            for order in itertools.permutations(edges):
                table = self.run_report(list(order), experimental, edge_weights=edge_weights)
                for name, value in expected.items():
                    with self.subTest(weights=edge_weights, order=order, metric=name):
                        actual = table[name][0]
                        if math.isnan(value):
                            self.assertTrue(math.isnan(actual), actual)
                        else:
                            self.assertAlmostEqual(actual, value, places=9)

    def test_tied_fitted_energies_rank_as_ties_in_every_edge_order(self):
        """A closed cycle whose fit makes A and C equal must rank them as tied.

        Edges A->B 5, B->C -5, C->D -1, D->A 1 close exactly, so every
        weighting returns them unchanged: relative energies A 0, B 5, C 0,
        D -1. Mean alignment to the experimental mean -29 gives A -30,
        B -25, C -30, D -31 against experimental A -30, B -25, C -29, D -32.

        rho: calculated ranks D 1, A 2.5, C 2.5, B 4; experimental ranks
        D 1, A 2, C 3, B 4; Pearson of the ranks = 4.5 / sqrt(4.5 * 5)
        = 0.9486832981.
        tau: AC is a calculated tie and counts as discordant, the other five
        pairs are concordant: (5 - 1) / 6.
        PI: experimental separations AB 5, AD 2, BC 4, BD 7, CD 3 are all
        concordant and AC (separation 1) is a tie that adds no numerator:
        21 / 22.
        """
        edges = [["A", "B", 5, 0.5], ["B", "C", -5, 0.5], ["C", "D", -1, 0.5], ["D", "A", 1, 0.5]]
        experimental = [["A", -30, 1], ["B", -25, 1], ["C", -29, 1], ["D", -32, 1]]
        self.assert_every_order(
            edges,
            experimental,
            {"rho": 0.9486832981, "tau": 4 / 6, "PI": 21 / 22, "MAD": 0.5},
        )

    def test_constant_fitted_energies_give_undefined_correlations(self):
        """A fit that makes every energy equal must leave R and rho undefined.

        The cycle A->B 1, B->C 1, C->A 1 has closure 3 and three equal SDs,
        so both weightings remove 1 from each edge and A = B = C. The tree
        edge C->D 0 then gives D = C. All aligned energies equal the
        experimental mean -25. A constant prediction has no variance, so R
        and rho are nan. Legacy tau counts each calculated tie as discordant
        and no experimental pair is tied except CD (excluded), so tau = -1.
        PI gets no numerator from ties: 0.
        """
        edges = [["A", "B", 1, 1], ["B", "C", 1, 1], ["C", "A", 1, 1], ["C", "D", 0, 0.01]]
        experimental = [["A", -30, 1], ["B", -26, 1], ["C", -22, 1], ["D", -22, 1]]
        self.assert_every_order(
            edges,
            experimental,
            {"R": math.nan, "rho": math.nan, "tau": -1.0, "PI": 0.0, "MAD": 3.0},
        )

    def test_energies_one_input_step_apart_stay_distinct(self):
        """Negative control: a 0.001 kJ/mol fitted difference is not a tie.

        As the tied case, but B->C -4.999 and C->D -1.001 (still closing
        exactly), so C = A + 0.001. Aligned: A -30.00025, B -25.00025,
        C -29.99925, D -31.00025. The calculated order D < A < C < B now
        matches the experimental order, so rho = tau = PI = 1.
        """
        edges = [
            ["A", "B", 5, 0.5],
            ["B", "C", -4.999, 0.5],
            ["C", "D", -1.001, 0.5],
            ["D", "A", 1, 0.5],
        ]
        experimental = [["A", -30, 1], ["B", -25, 1], ["C", -29, 1], ["D", -32, 1]]
        self.assert_every_order(edges, experimental, {"rho": 1.0, "tau": 1.0, "PI": 1.0})

    def test_fitted_difference_of_1e5_ranks_the_same_in_every_edge_order(self):
        """A real fitted difference of exactly 1e-5 kJ/mol is not a tie.

        Edges A->B -0.001 (SD 0.1), B->C 5 (SD 0.1), C->D 3 (SD 0.7) and
        A->D 8.1 (SD 0.7) form one cycle with closure 7.999 - 8.1 = -0.101
        and total variance 0.01 + 0.01 + 0.49 + 0.49 = 1. Under uncertainty
        weighting A->B absorbs 0.01 of the closure: B - A = -0.001 + 0.00101
        = 1e-5. Under equal weighting it absorbs a quarter: B - A = 0.02425.
        Either way the fitted order A < B < C < D matches experimental
        -30, -29, -28, -27, so rho = tau = 1 in all 24 edge orders.
        """
        edges = [
            ["A", "B", -0.001, 0.1],
            ["B", "C", 5, 0.1],
            ["C", "D", 3, 0.7],
            ["A", "D", 8.1, 0.7],
        ]
        experimental = [["A", -30, 0], ["B", -29, 0], ["C", -28, 0], ["D", -27, 0]]
        self.assert_every_order(edges, experimental, {"rho": 1.0, "tau": 1.0})

    def test_report_is_identical_for_every_edge_order(self):
        """The CSV row order of the edges must not change any reported number.

        The fit runs on the edges in one fixed order (sorted by ligand
        labels), so the point estimates, the tie and taux decisions and the
        assignment of random draws to edges are the same for every row
        order. The whole metric table, bootstrap SDs included, must then be
        identical across all 24 orders of the cycle used above.
        """
        edges = [
            ["A", "B", -0.001, 0.1],
            ["B", "C", 5, 0.1],
            ["C", "D", 3, 0.7],
            ["A", "D", 8.1, 0.7],
        ]
        experimental = [["A", -30, 0], ["B", -29, 0], ["C", -28, 0], ["D", -27, 0]]
        for edge_weights in WEIGHTINGS:
            reference = self.run_table_rows(edges, experimental, edge_weights=edge_weights, rounds=20)
            for order in itertools.permutations(edges):
                with self.subTest(weights=edge_weights, order=order):
                    self.assertEqual(
                        self.run_table_rows(
                            list(order), experimental, edge_weights=edge_weights, rounds=20
                        ),
                        reference,
                    )

    def test_small_real_energy_differences_are_not_chained_into_one_tie(self):
        """Fitted gaps of 6.8e-6 kJ/mol are real and must not merge.

        Edges A->B, B->C, C->D 0.010 (SD 0.1) and A->D -1.441 (SD 1.2) form
        one cycle with closure 0.030 + 1.441 = 1.471. Under uncertainty
        weighting each SD-0.1 edge absorbs 0.01 / 1.47 of the closure:
        0.010 - 1.471 * 0.01 / 1.47 = -1/147000 = -6.8027e-6 kJ/mol. So
        A > B > C > D in equal steps, and A - D = 2.04e-5. Under equal
        weighting each edge absorbs a quarter of the closure, so the steps
        are -0.35775. Experimental A -27, B -28, C -29, D -30 has the same
        order and equal steps, so R = rho = tau = PI = 1 in both weightings.
        """
        edges = [
            ["A", "B", 0.010, 0.1],
            ["B", "C", 0.010, 0.1],
            ["C", "D", 0.010, 0.1],
            ["A", "D", -1.441, 1.2],
        ]
        experimental = [["A", -27, 0], ["B", -28, 0], ["C", -29, 0], ["D", -30, 0]]
        self.assert_every_order(
            edges, experimental, {"R": 1.0, "rho": 1.0, "tau": 1.0, "PI": 1.0}
        )

    def test_merging_never_forms_a_tie_wider_than_the_tolerance(self):
        """A run of values whose gaps are each within tolerance is merged
        only if the whole run spans no more than the tolerance.

        This calls the merge helper directly: through a full run the
        tolerance is about 1e-13 kJ/mol, too small to build a chain on
        purpose. With tolerance 1: 0, 0.625, 1.25 span 1.25 and stay apart;
        0, 0.25, 0.5 span 0.5 and all become their mean 0.25; 5 and 5.5 form
        a second, separate tie at 5.25. Input order does not matter. The
        values are binary fractions, so every mean is exact in float64.
        """
        merge = self.qs._merge_numerical_ties
        self.assertEqual(
            merge(np.array([1.25, 0.0, 0.625]), 1.0).tolist(), [1.25, 0.0, 0.625]
        )
        self.assertEqual(
            merge(np.array([0.5, 5.5, 0.0, 5.0, 0.25]), 1.0).tolist(),
            [0.25, 5.25, 0.25, 5.25, 0.25],
        )

    def test_taux_pair_exactly_at_the_cutoff_is_excluded_at_any_offset(self):
        """A pair whose fitted difference equals the cutoff is not significant.

        The chain A->B, B->C 0.1, C->D 0.1 with unit SDs is a tree, so the
        fit returns every edge unchanged and the SD of a fitted difference
        along one edge is that edge's SD, 1. With multiplier 1.645 the AB
        cutoff is 1.645, and inclusion needs |AB| > 1.645. Every other pair
        is far from its cutoff (BC 0.1 vs 1.645; AC about 1.745 vs
        1.645 * sqrt(2) = 2.326; AD about 1.845 vs 1.645 * sqrt(3) = 2.849).
        Experimental SDs are zero, so every experimental pair qualifies.

        AB 1.644 and 1.645: no pair qualifies, taux = nan with 0 valid rounds.
        AB 1.646: only AB qualifies; A is lower in both, taux = 1.
        Shifting all experimental values by -10 kJ/mol changes nothing.
        """
        for edge_weights in WEIGHTINGS:
            for ab, expected in ((1.644, math.nan), (1.645, math.nan), (1.646, 1.0)):
                for offset in (0, -10):
                    edges = [["A", "B", ab, 1], ["B", "C", 0.1, 1], ["C", "D", 0.1, 1]]
                    experimental = [
                        ["A", -30 + offset, 0],
                        ["B", -25 + offset, 0],
                        ["C", -29 + offset, 0],
                        ["D", -32 + offset, 0],
                    ]
                    with self.subTest(weights=edge_weights, ab=ab, offset=offset):
                        estimate, valid = self.run_report(
                            edges, experimental, edge_weights=edge_weights, rounds=20
                        )["taux"]
                        if math.isnan(expected):
                            self.assertTrue(math.isnan(estimate), estimate)
                            self.assertEqual(valid, 0)
                        else:
                            self.assertEqual(estimate, expected)
                            self.assertEqual(valid, 20)

    def test_taux_pairs_below_at_and_above_a_six_decimal_cutoff(self):
        """The network taux rule keeps strict ">" for margins far below 1e-5.

        As the chain above, but A->B has SD 0.231, so the AB cutoff is
        1.645 * 0.231 = 0.379995 exactly. AB 0.379990 (below) and 0.379995
        (at) are not significant: taux = nan with 0 valid rounds. AB 0.380000
        exceeds the cutoff by 5e-6 and is significant; B is higher in both
        columns, so taux = 1 in every round. The other pairs stay far below
        their cutoffs (AC 0.48 vs 1.645 * hypot(0.231, 1) = 1.688).
        """
        for edge_weights in WEIGHTINGS:
            for ab, expected in ((0.379990, math.nan), (0.379995, math.nan), (0.380, 1.0)):
                for offset in (0, -10):
                    edges = [["A", "B", ab, 0.231], ["B", "C", 0.1, 1], ["C", "D", 0.1, 1]]
                    experimental = [
                        ["A", -30 + offset, 0],
                        ["B", -25 + offset, 0],
                        ["C", -29 + offset, 0],
                        ["D", -32 + offset, 0],
                    ]
                    with self.subTest(weights=edge_weights, ab=ab, offset=offset):
                        estimate, valid = self.run_report(
                            edges, experimental, edge_weights=edge_weights, rounds=20
                        )["taux"]
                        if math.isnan(expected):
                            self.assertTrue(math.isnan(estimate), estimate)
                            self.assertEqual(valid, 0)
                        else:
                            self.assertEqual(estimate, expected)
                            self.assertEqual(valid, 20)

    def test_taux_experimental_pair_at_the_cutoff_is_excluded_at_any_offset(self):
        """The experimental side of the taux rule obeys the same boundary.

        A tree with one edge A->B 5 (SD 0.1, cutoff 0.1645) makes the
        calculated AB pair clearly significant. Experimental A = -28.355 and
        B = -30 with SDs 1 and 0 differ by exactly 1.645 = 1.645 * hypot(1, 0),
        so the pair is not significant and taux = nan. In float64,
        -38.355 - (-40) rounds above 1.645, so the -10 kJ/mol shift used to
        flip the decision.
        """
        for edge_weights in WEIGHTINGS:
            for offset in (0, -10):
                with self.subTest(weights=edge_weights, offset=offset):
                    estimate, valid = self.run_report(
                        [["A", "B", 5, 0.1]],
                        # Three-decimal text: -28.355 + -10 is not -38.355 in float64.
                        [["A", f"{-28.355 + offset:.3f}", 1], ["B", -30 + offset, 0]],
                        edge_weights=edge_weights,
                        rounds=20,
                    )["taux"]
                    self.assertTrue(math.isnan(estimate), estimate)
                    self.assertEqual(valid, 0)


if __name__ == "__main__":
    unittest.main()
