"""taux cutoff boundary for direct ABFE input (no network fit).

The direct path selects taux pairs from the CSV values with
|difference| > multiplier * hypot(sd_i, sd_j). Float subtraction of
three-decimal values can land just above or below an exact decimal cutoff,
so before the fix a common energy shift could change which pairs count.
Each test drives the public ``qualstat.run(settings.yaml)`` entry point.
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


class DirectCutoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load QualStat once for every test in this module."""
        cls.qs = load_script_module("qualstat.py", "qualstat_direct_cutoff_test")

    def taux(self, rows, method):
        """Run direct ABFE input and return (taux estimate, valid rounds)."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            # Write numbers as three-decimal text: -28.355 + -10 is
            # -38.355000000000004 in float64, which would hide the boundary.
            rows = [
                [cell if isinstance(cell, str) else f"{cell:.3f}" for cell in row]
                for row in rows
            ]
            write_csv(directory / "data.csv", ABFE_HEADER, rows)
            settings = directory / "settings.yaml"
            settings.write_text(
                yaml.safe_dump(
                    {
                        "analysis_type": "abfe",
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


if __name__ == "__main__":
    unittest.main()
