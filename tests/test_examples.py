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
    def run_settings_and_read_log(self, settings: Path, log: Path):
        """Run QualStat on ``settings`` and return (process, reference, new log).

        The copied reference log is read and then deleted before the run, so the
        test fails if QualStat does not write a new report to that path. Without
        this, a run that wrote nowhere would compare the reference to itself.
        """
        expected = log.read_text(encoding="utf-8")
        log.unlink()
        completed = run_python(
            [str(REPO_ROOT / "scripts" / "qualstat.py"), str(settings)],
            cwd=REPO_ROOT,
        )
        self.assertTrue(log.exists(), f"QualStat did not write {log.name}: {completed.stderr}")
        return completed, expected, log.read_text(encoding="utf-8")

    def assert_input_path(self, report: str, label: str, expected_path: Path):
        """Require exactly one ``label:`` line naming ``expected_path``.

        This runs before the path is replaced by a placeholder, so a report that
        read the wrong file cannot pass the comparison.
        """
        prefix = f"{label}: "
        lines = [line for line in report.splitlines() if line.startswith(prefix)]
        self.assertEqual(len(lines), 1, f"expected one {label!r} line")
        self.assertEqual(
            Path(lines[0][len(prefix):]).resolve(), expected_path.resolve()
        )

    def run_copied_example(self, name: str, expected_placeholder: str):
        """Run a copied example and return (process, reference, normalized log)."""
        source = REPO_ROOT / "examples" / name
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / name
            shutil.copytree(source, copied)
            completed, expected, actual = self.run_settings_and_read_log(
                copied / "settings.yaml", copied / "expected.log"
            )
            self.assert_input_path(actual, "Input", copied / "data.csv")
            return completed, expected, normalize_input_line(actual, expected_placeholder)

    def test_abfe_example_runs_and_matches_reference_log(self):
        completed, expected, actual = self.run_copied_example(
            "qualstat_abfe", "<ABSOLUTE_PATH_TO_ABFE_DATA>"
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Analysis: ABFE", actual)
        self.assertIn("Metric", actual)
        self.assertEqual(actual, expected)

    def test_rbfe_example_runs_and_matches_reference_log(self):
        completed, expected, actual = self.run_copied_example(
            "qualstat_rbfe", "<ABSOLUTE_PATH_TO_RBFE_DATA>"
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Analysis: RBFE", actual)
        self.assertIn("RBFE cycle analysis", actual)
        self.assertIn("Cycle #1", actual)
        self.assertEqual(actual, expected)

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
            completed, expected, actual = self.run_settings_and_read_log(
                copied / "network_parametric.yaml",
                copied / "network_parametric_expected.log",
            )
            self.assert_input_path(actual, "Input", copied / "network.csv")
            self.assert_input_path(
                actual, "Experimental input", copied / "experimental.csv"
            )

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

        # Each metric row is exactly "name estimate sd valid_rounds". Unpacking
        # four fields fails loudly if a column, such as the SD, goes missing.
        self.assertEqual(
            [line.split()[0] for line in expected_lines[header_end:]], ["MAD", "RMSD", "MSD"]
        )
        for expected_row, actual_row in zip(
            expected_lines[header_end:], actual_lines[header_end:], strict=True
        ):
            name, expected_estimate, expected_sd, expected_rounds = expected_row.split()
            actual_name, actual_estimate, actual_sd, actual_rounds = actual_row.split()
            with self.subTest(metric=name):
                self.assertEqual(actual_name, name)
                self.assertEqual(actual_rounds, expected_rounds)
                for want, got in (
                    (expected_estimate, actual_estimate),
                    (expected_sd, actual_sd),
                ):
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
        # Replacement resamples rows: ligands for ABFE, directed edges for RBFE.
        self.assertIn(
            "A row is one ligand for direct ABFE input and one directed edge for RBFE input",
            docs,
        )
        self.assertIn("The SDs are not interchangeable estimates of one", docs)
        self.assertIn("0.0001 (985 valid rounds)", docs)
        # Only the expectations are guaranteed; R has no general direction.
        self.assertIn("These results concern the expected value over repeated draws", docs)
        self.assertIn("Correlation metrics have no general direction", docs)
        # Superseded claims: SD ratios name no physical source, and Jensen's
        # inequality bounds the expected value, not a finite mean over rounds.
        self.assertNotIn("can show which source of variation is", docs)
        self.assertNotIn("the mean `MAD` over the rounds is at least", docs)
        self.assertNotIn("`replacement` changes which ligands are in the set", docs)
        self.assertNotIn("SDs from different methods should not be compared", docs)
        self.assertNotIn("sits above the estimate", docs)
        self.assertNotIn("noise weakens the association", docs)
        # Recommended reporting form names the method next to the SD.
        self.assertIn("(`network_parametric` bootstrap SD 0.063, 1,000 rounds)", docs)

    def test_docs_explain_the_two_edge_weighting_modes(self):
        """The docs name both keywords, the triangle numbers and the FEP+ caveats."""
        rbfe_docs = (REPO_ROOT / "docs" / "rbfe_to_abfe_docs.md").read_text(encoding="utf-8")
        qualstat_docs = (REPO_ROOT / "docs" / "qualstat_docs.md").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "readme.md").read_text(encoding="utf-8")

        self.assertIn("### Edge weighting", rbfe_docs)
        # Both objective functions and the worked triangle, as the code produces it.
        self.assertIn("sum_i (d_i - (A G)_i)^2", rbfe_docs)
        self.assertIn("1.33 / 1.33 / 2.67", rbfe_docs)
        self.assertIn("1.01 / 1.01 / 2.02", rbfe_docs)
        self.assertIn("--edge-weights equal", rbfe_docs)
        self.assertIn("`--backend cinnabar` with `--edge-weights equal` is an error", rbfe_docs)
        # The FEP+ link is an inference from public data, not a vendor claim.
        self.assertIn("public_binding_free_energy_benchmark", rbfe_docs)
        self.assertIn("within 0.006 kcal/mol", rbfe_docs)
        self.assertIn("not FEP+'s CCC standard errors", rbfe_docs)

        self.assertIn("edge_weights: equal", qualstat_docs)
        self.assertIn(
            "`edge_weights` is only valid with `bootstrap_method: network_parametric`",
            qualstat_docs,
        )
        for keyword in (
            "--edge-weights equal",
            'edge_weights="equal"',
            "edge_weights: equal",
        ):
            with self.subTest(keyword=keyword):
                self.assertIn(keyword, readme)

    def test_rbfe_to_abfe_example_runs_and_matches_committed_tables(self):
        """A fresh run reproduces the committed example tables and run.log.

        Only the two input CSVs are copied, so every compared table and the
        terminal output must come from this run. The temporary directory mirrors
        the repository layout and the command uses the same relative paths as
        the committed run, so stdout must equal run.log line for line. NumPy is
        forced because the estimator line depends on whether Cinnabar exists.
        """
        source = REPO_ROOT / "examples" / "rbfe_to_abfe"
        expected_log = (source / "run.log").read_text(encoding="utf-8")
        expected = {
            name: pd.read_csv(source / name)
            for name in (
                "calculated_abfe.csv",
                "calculated_abfe_cycle_closure.csv",
                "calculated_abfe_cycle_closure_edges.csv",
            )
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example = root / "examples" / "rbfe_to_abfe"
            example.mkdir(parents=True)
            for name in ("network.csv", "experimental.csv"):
                shutil.copy(source / name, example / name)
            completed = run_python(
                [
                    str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                    "examples/rbfe_to_abfe/network.csv",
                    "examples/rbfe_to_abfe/experimental.csv",
                    "-o",
                    "examples/rbfe_to_abfe/calculated_abfe.csv",
                    "--cycle-closure",
                    "4",
                    "--backend",
                    "numpy",
                ],
                cwd=root,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            # A missing file fails here instead of silently matching a copy.
            actual = {name: pd.read_csv(example / name) for name in expected}

        self.assertEqual(completed.stdout, expected_log)
        for name, table in expected.items():
            with self.subTest(table=name):
                pd.testing.assert_frame_equal(
                    actual[name], table, check_exact=False, rtol=1e-10, atol=1e-10
                )


if __name__ == "__main__":
    unittest.main()
