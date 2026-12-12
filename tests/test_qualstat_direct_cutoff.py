"""taux cutoff boundary for direct ABFE and RBFE input (no network fit).

The direct path selects taux pairs from the CSV values with
|difference| > multiplier * hypot(sd_i, sd_j). Float subtraction of
three-decimal values can land just above or below an exact decimal cutoff,
so a common energy shift could change which pairs count. A pair on the
cutoff must be excluded, and a pair above it by any real margin (here 5e-6
or 9e-6) must count. Each test drives the public
``qualstat.run(settings.yaml)`` entry point.
"""

from __future__ import annotations

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

import yaml

from tests.support import load_script_module, write_csv

ABFE_HEADER = [
    "ligand",
    "calculated",
    "calculated_uncertainty",
    "experimental",
    "experimental_uncertainty",
]
RBFE_HEADER = ["ligand_a", "ligand_b", *ABFE_HEADER[1:]]


class DirectCutoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load QualStat once for every test in this module."""
        cls.qs = load_script_module("qualstat.py", "qualstat_direct_cutoff_test")

    def taux(self, rows, method, analysis_type="abfe"):
        """Run direct ABFE or RBFE input and return (taux estimate, valid rounds).

        RBFE rows carry ligand_a and ligand_b in their first two cells.
        """
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            # Write numbers as three-decimal text: -28.355 + -10 is
            # -38.355000000000004 in float64, which would hide the boundary.
            rows = [
                [cell if isinstance(cell, str) else f"{cell:.3f}" for cell in row]
                for row in rows
            ]
            header = ABFE_HEADER if analysis_type == "abfe" else RBFE_HEADER
            write_csv(directory / "data.csv", header, rows)
            settings = directory / "settings.yaml"
            settings.write_text(
                yaml.safe_dump(
                    {
                        "analysis_type": analysis_type,
                        "input_file": "data.csv",
                        "output_file": "report.log",
                        "bootstrap_method": method,
                        "bootstrap_rounds": 20,
                        "random_seed": 2026,
                        "significance_multiplier": 1.645,
                        "statistics": {"taux": True},
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                report = self.qs.run(settings)
        parts = next(line for line in report.splitlines() if line.startswith("taux")).split()
        return float(parts[1]), int(parts[3])

    def check(self, make_rows, expected):
        """Check ``expected`` taux for offsets 0 and -10 and both direct bootstraps."""
        for method in ("replacement", "parametric"):
            for offset in (0, -10):
                with self.subTest(method=method, offset=offset):
                    estimate, valid = self.taux(make_rows(offset), method)
                    if math.isnan(expected):
                        self.assertTrue(math.isnan(estimate), estimate)
                        self.assertEqual(valid, 0)
                    else:
                        self.assertEqual(estimate, expected)

    def test_calculated_pair_at_the_cutoff_is_excluded(self):
        """Calculated A - B = 1.645 with SDs 1 and 0: cutoff 1.645, not significant.

        Experimental values -30 and -25 with zero SDs are clearly separated,
        so only the calculated side decides. A shift of -10 kJ/mol applied
        to the calculated values must not change that.
        """
        self.check(
            lambda offset: [
                ["A", -28.355 + offset, 1, -30, 0],
                ["B", -30 + offset, 0, -25, 0],
            ],
            math.nan,
        )

    def test_experimental_pair_at_the_cutoff_is_excluded(self):
        """Experimental A - B = 1.645 with SDs 1 and 0: not significant at any offset."""
        self.check(
            lambda offset: [
                ["A", -30, 0, -28.355 + offset, 1],
                ["B", -25, 0, -30 + offset, 0],
            ],
            math.nan,
        )

    def test_pair_one_input_step_past_the_cutoff_still_counts(self):
        """Control: A - B = 1.646 exceeds 1.645 by 0.001 and is kept.

        Calculated A > B but experimental A < B, so the single pair is
        discordant and taux = -1.
        """
        self.check(
            lambda offset: [
                ["A", -28.354 + offset, 1, -30, 0],
                ["B", -30 + offset, 0, -25, 0],
            ],
            -1.0,
        )

    def test_pairs_below_at_and_above_a_six_decimal_cutoff(self):
        """SDs 0.231 and 0 give the cutoff 1.645 * 0.231 = 0.379995 exactly.

        Calculated B - A = 0.379990 (below) and 0.379995 (at) are not
        significant, so taux = nan. 0.380000 (above, by 5e-6) is
        significant; B is higher in both columns, so taux = 1. The
        experimental pair (-30, -25, zero SDs) always qualifies. Numbers are
        written with six decimals so the cutoff is exact in the input.
        """
        for calculated_b, expected in (
            (0.379990, math.nan),
            (0.379995, math.nan),
            (0.380000, 1.0),
        ):
            with self.subTest(calculated_b=calculated_b):
                self.check(
                    lambda offset: [
                        ["A", f"{offset:.6f}", "0.231000", -30, 0],
                        ["B", f"{offset + calculated_b:.6f}", "0.000000", -25, 0],
                    ],
                    expected,
                )

    def test_significant_pair_counts_for_abfe_and_rbfe_rows(self):
        """Reported control: only the first pair is significant; taux = 1.

        Calculated 0, 0.247, 0.1, 0.2 with SDs 0.100, 0.112, 1, 1 and
        experimental 0, 1, 2, 3 with zero SDs. The first pair differs by
        0.247; its cutoff is 1.645 * hypot(0.100, 0.112) = 0.2469910 (to
        7 digits), about 9e-6 lower. Every other calculated pair is far below
        its cutoff (for example 0.1 against 1.645 * hypot(0.1, 1) = 1.653).
        The first pair is concordant, so taux = 1. RBFE rows X->A ... X->D
        hold the same numbers and give the same pairs.
        """
        values = ((0.0, 0.100, 0), (0.247, 0.112, 1), (0.1, 1, 2), (0.2, 1, 3))
        abfe_rows = [
            [name, calculated, sd, experimental, 0]
            for name, (calculated, sd, experimental) in zip("ABCD", values)
        ]
        rbfe_rows = [["X", *row] for row in abfe_rows]
        for analysis_type, rows in (("abfe", abfe_rows), ("rbfe", rbfe_rows)):
            for method in ("replacement", "parametric"):
                with self.subTest(analysis_type=analysis_type, method=method):
                    estimate, _ = self.taux(rows, method, analysis_type)
                    self.assertEqual(estimate, 1.0)


if __name__ == "__main__":
    unittest.main()
