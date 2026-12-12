"""Experimental CSV schema checks for network_parametric runs.

The experimental uncertainty column is optional, so a misspelt or padded
header must not be mistaken for "no uncertainties supplied" and replaced by
zeros. Each test drives the public ``qualstat.run(settings.yaml)`` entry point.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import yaml

from tests.support import load_script_module, write_csv, write_text

NETWORK_HEADER = ["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"]
UNCERTAINTY = "DG_exp_uncertainty_kJ_mol"


class ExperimentalSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load QualStat once for every test in this module."""
        cls.qs = load_script_module("qualstat.py", "qualstat_experimental_schema_test")

    def run_case(self, directory: Path, experimental_text: str, ligands=("A", "B", "C")):
        """Write a chain network over ``ligands`` plus the given experimental CSV text.

        Returns the path of the report so callers can check whether it exists.
        Raises whatever ``qualstat.run`` raises.
        """
        edges = [[a, b, 1.0, 0.1] for a, b in zip(ligands, ligands[1:])]
        write_csv(directory / "network.csv", NETWORK_HEADER, edges)
        write_text(directory / "experimental.csv", experimental_text)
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
                    "bootstrap_rounds": 5,
                    "random_seed": 2026,
                    "statistics": {"MAD": True},
                }
            ),
            encoding="utf-8",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.qs.run(settings)
        return directory / "report.log"

    def assert_rejected(self, experimental_text: str, *message_parts: str):
        """The run fails with a ValueError naming ``message_parts`` and writes no report."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaises(ValueError) as caught:
                self.run_case(directory, experimental_text)
            for part in message_parts:
                self.assertIn(part, str(caught.exception))
            self.assertFalse((directory / "report.log").exists())

    def test_trailing_space_in_uncertainty_header_is_rejected(self):
        """A padded uncertainty header must fail, not silently become zero SDs."""
        self.assert_rejected(
            f"ligand,DG_exp_kJ_mol,{UNCERTAINTY} \nA,-30,1\nB,-28,1\nC,-31,1\n",
            "experimental_file header",
            repr(UNCERTAINTY + " "),
        )

    def test_other_malformed_headers_are_rejected(self):
        """Misspelt, duplicated or extra columns cannot pass as an omitted SD column.

        An unknown column is rejected too: it cannot be told apart from a
        misspelt uncertainty column.
        """
        headers = {
            "misspelt": "ligand,DG_exp_kJ_mol,DG_exp_uncertainity_kJ_mol",
            "duplicate": f"ligand,DG_exp_kJ_mol,{UNCERTAINTY},{UNCERTAINTY}",
            "extra column": f"ligand,DG_exp_kJ_mol,{UNCERTAINTY},smiles",
            "leading space": f"ligand,DG_exp_kJ_mol, {UNCERTAINTY}",
        }
        for label, header in headers.items():
            columns = header.count(",") + 1
            rows = "".join(f"{name},-30{',1' * (columns - 2)}\n" for name in "ABC")
            with self.subTest(label):
                self.assert_rejected(f"{header}\n{rows}", "experimental_file header")

    def test_missing_or_invalid_uncertainty_values_are_rejected(self):
        """Blank, non-numeric, NA, negative and infinite SDs stop the run."""
        for value in ("", "abc", "NA", "-1", "inf"):
            with self.subTest(value=value):
                self.assert_rejected(
                    f"ligand,DG_exp_kJ_mol,{UNCERTAINTY}\nA,-30,1\nB,-28,{value}\nC,-31,1\n",
                    "Experimental uncertainties",
                )

    def test_literal_ligand_identifiers_are_preserved(self):
        """IDs such as 007 and NA match the network literally in both schemas."""
        for text in (
            "ligand,DG_exp_kJ_mol\n007,-30\nNA,-28\nC,-31\n",
            f"ligand,DG_exp_kJ_mol,{UNCERTAINTY}\n007,-30,1\nNA,-28,1\nC,-31,1\n",
        ):
            with self.subTest(header=text.splitlines()[0]):
                with tempfile.TemporaryDirectory() as temporary:
                    report = self.run_case(Path(temporary), text, ligands=("007", "NA", "C"))
                    self.assertIn("Records: 3\n", report.read_text(encoding="utf-8"))

    def report_text(self, experimental_text: str) -> str:
        """Run a valid case and return the report text."""
        with tempfile.TemporaryDirectory() as temporary:
            return self.run_case(Path(temporary), experimental_text).read_text(encoding="utf-8")

    def test_report_states_whether_experimental_uncertainties_were_supplied(self):
        """Two-column input is reported as zero SDs; three-column input as supplied.

        Explicit zeros in a three-column file are supplied values, not a default.
        """
        cases = {
            "ligand,DG_exp_kJ_mol\nA,-30\nB,-28\nC,-31\n": (
                "Experimental uncertainties: not supplied; treated as zero"
            ),
            f"ligand,DG_exp_kJ_mol,{UNCERTAINTY}\nA,-30,1\nB,-28,0.5\nC,-31,1\n": (
                "Experimental uncertainties: supplied"
            ),
            f"ligand,DG_exp_kJ_mol,{UNCERTAINTY}\nA,-30,0\nB,-28,0\nC,-31,0\n": (
                "Experimental uncertainties: supplied"
            ),
        }
        for text, line in cases.items():
            with self.subTest(header=text.splitlines()[0], first_row=text.splitlines()[1]):
                self.assertIn(line + "\n", self.report_text(text))


if __name__ == "__main__":
    unittest.main()
