"""End-to-end checks that the committed examples and docs still match the scripts."""

from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tests.support import REPO_ROOT, normalize_input_line, run_python


class QualStatExampleTests(unittest.TestCase):
    def run_copied_example(self, name: str, expected_placeholder: str):
        source = REPO_ROOT / "examples" / name
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / name
            shutil.copytree(source, copied)
            expected = (copied / "expected.log").read_text(encoding="utf-8")
            completed = run_python(
                [str(REPO_ROOT / "scripts" / "qualstat.py"), str(copied / "settings.yaml")],
                cwd=REPO_ROOT,
            )
            actual = (copied / "expected.log").read_text(encoding="utf-8")
            return completed, expected, actual

    def test_abfe_example_runs_and_matches_reference_log(self):
        completed, expected, actual = self.run_copied_example(
            "qualstat_abfe", "<ABSOLUTE_PATH_TO_ABFE_DATA>"
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Analysis: ABFE", actual)
        self.assertIn("Metric", actual)
        self.assertEqual(
            normalize_input_line(actual, "<ABSOLUTE_PATH_TO_ABFE_DATA>"),
            expected,
        )

    def test_rbfe_example_runs_and_matches_reference_log(self):
        completed, expected, actual = self.run_copied_example(
            "qualstat_rbfe", "<ABSOLUTE_PATH_TO_RBFE_DATA>"
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Analysis: RBFE", actual)
        self.assertIn("RBFE cycle analysis", actual)
        self.assertIn("Cycle #1", actual)
        self.assertEqual(
            normalize_input_line(actual, "<ABSOLUTE_PATH_TO_RBFE_DATA>"),
            expected,
        )

    def test_network_parametric_example_runs_and_matches_reference_log(self):
        """The network example matches its reference log apart from paths and float noise.

        Text lines must match exactly. Metric values are compared with a tight
        tolerance: the MSD bootstrap SD is floating-point noise around zero, and
        BLAS rounding can change the last printed digit on another CPU.
        """
        source = REPO_ROOT / "examples" / "rbfe_to_abfe"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "rbfe_to_abfe"
            shutil.copytree(source, copied)
            log = copied / "network_parametric_expected.log"
            expected = log.read_text(encoding="utf-8")
            completed = run_python(
                [str(REPO_ROOT / "scripts" / "qualstat.py"), str(copied / "network_parametric.yaml")],
                cwd=REPO_ROOT,
            )
            actual = log.read_text(encoding="utf-8")

        self.assertEqual(completed.returncode, 0, completed.stderr)
        # Any warning (such as a pandas deprecation) would appear on stderr.
        self.assertEqual(completed.stderr, "")
        # Replace the two machine-specific path lines with the committed placeholders.
        actual = normalize_input_line(actual, "<ABSOLUTE_PATH_TO_NETWORK_DATA>")
        actual = normalize_input_line(
            actual, "<ABSOLUTE_PATH_TO_EXPERIMENTAL_DATA>", label="Experimental input"
        )
        expected_lines = expected.splitlines()
        actual_lines = actual.splitlines()
        self.assertEqual(len(actual_lines), len(expected_lines))

        # Everything up to and including the table's dashed rule is compared as text.
        header_end = expected_lines.index("-" * 54) + 1
        self.assertEqual(actual_lines[:header_end], expected_lines[:header_end])

        # Each metric row is "name estimate sd valid_rounds".
        self.assertEqual(
            [line.split()[0] for line in expected_lines[header_end:]], ["MAD", "RMSD", "MSD"]
        )
        for expected_row, actual_row in zip(
            expected_lines[header_end:], actual_lines[header_end:]
        ):
            name, *expected_values, expected_rounds = expected_row.split()
            actual_name, *actual_values, actual_rounds = actual_row.split()
            with self.subTest(metric=name):
                self.assertEqual(actual_name, name)
                self.assertEqual(actual_rounds, expected_rounds)
                for want, got in zip(expected_values, actual_values):
                    self.assertTrue(
                        math.isclose(float(got), float(want), rel_tol=1e-9, abs_tol=1e-12),
                        f"{name}: {got} != {want}",
                    )

    def test_example_readme_documents_both_qualstat_commands(self):
        readme = (REPO_ROOT / "examples" / "README.md").read_text(encoding="utf-8")

        self.assertIn("python scripts/qualstat.py examples/qualstat_abfe/settings.yaml", readme)
        self.assertIn("python scripts/qualstat.py examples/qualstat_rbfe/settings.yaml", readme)
        self.assertIn("python scripts/rbfe_to_abfe.py", readme)
        self.assertIn("DDG(A -> B) = G(B) - G(A)", readme)
        self.assertIn("not independent absolute-binding-free-energy simulations", readme)
        self.assertIn("Input:", readme)

    def test_project_docs_describe_the_canonical_workflow(self):
        readme = (REPO_ROOT / "readme.md").read_text(encoding="utf-8")
        qualstat_docs = (REPO_ROOT / "docs" / "qualstat_docs.md").read_text(encoding="utf-8")
        rbfe_docs = (REPO_ROOT / "docs" / "rbfe_to_abfe_docs.md").read_text(encoding="utf-8")
        environment = (REPO_ROOT / "environment.yml").read_text(encoding="utf-8")

        self.assertIn("python -m unittest discover -s tests -v", readme)
        self.assertIn("examples/README.md", readme)
        self.assertIn("conda activate qualstat", readme)
        self.assertIn("name: qualstat", environment)
        self.assertNotIn("qualstat-python", readme + qualstat_docs + rbfe_docs)
        self.assertIn("cinnabar=0.6.1", environment)

    def test_qualstat_docs_explain_what_each_bootstrap_sd_describes(self):
        """The bootstrap docs keep the issue #12 explanation of SD meaning and reporting."""
        docs = (REPO_ROOT / "docs" / "qualstat_docs.md").read_text(encoding="utf-8")

        self.assertIn("### What the bootstrap SD describes", docs)
        # Replacement varies the ligand set; parametric methods vary the energies.
        self.assertIn("`replacement` changes which ligands are in the set", docs)
        self.assertIn("SDs from different methods should not be compared", docs)
        # Recommended reporting form names the method next to the SD.
        self.assertIn("(`network_parametric` bootstrap SD 0.063, 1,000 rounds)", docs)

    def test_rbfe_to_abfe_example_runs_and_matches_committed_tables(self):
        source = REPO_ROOT / "examples" / "rbfe_to_abfe"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "rbfe_to_abfe"
            shutil.copytree(source, copied)
            run_log = (copied / "run.log").read_text(encoding="utf-8")
            expected_main = pd.read_csv(copied / "calculated_abfe.csv")
            expected_cycles = pd.read_csv(copied / "calculated_abfe_cycle_closure.csv")
            expected_edges = pd.read_csv(copied / "calculated_abfe_cycle_closure_edges.csv")
            completed = run_python(
                [
                    str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                    str(copied / "network.csv"),
                    str(copied / "experimental.csv"),
                    "-o",
                    str(copied / "calculated_abfe.csv"),
                    "--cycle-closure",
                    "4",
                ],
                cwd=REPO_ROOT,
            )
            actual_main = pd.read_csv(copied / "calculated_abfe.csv")
            actual_cycles = pd.read_csv(copied / "calculated_abfe_cycle_closure.csv")
            actual_edges = pd.read_csv(copied / "calculated_abfe_cycle_closure_edges.csv")

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Cycles detected: 7", completed.stdout)
        self.assertIn("Largest normalized closure error: 0.331295", run_log)
        pd.testing.assert_frame_equal(actual_main, expected_main, check_exact=False, rtol=1e-10, atol=1e-10)
        pd.testing.assert_frame_equal(actual_cycles, expected_cycles, check_exact=False, rtol=1e-10, atol=1e-10)
        pd.testing.assert_frame_equal(actual_edges, expected_edges, check_exact=False, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
