"""Command-line tests for scripts/rbfe_to_abfe.py."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import pandas as pd

from tests.support import REPO_ROOT, load_script_module, run_python, write_csv
from tests.test_rbfe_to_abfe_reconstruction import HAS_CINNABAR


NETWORK_HEADER = ["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"]
EXPERIMENTAL_HEADER = ["ligand", "DG_exp_kJ_mol"]


class RbfeToAbfeCliTests(unittest.TestCase):
    def write_inputs(self, directory: Path, rows=None, experimental=None):
        if rows is None:
            rows = [["A", "B", 2.0, 0.3], ["B", "C", -3.0, 0.4], ["C", "A", 1.5, 0.5]]
        if experimental is None:
            experimental = [["A", -10.0], ["B", -8.0], ["C", -11.0]]
        network = write_csv(directory / "network.csv", NETWORK_HEADER, rows)
        experiment = write_csv(directory / "experimental.csv", EXPERIMENTAL_HEADER, experimental)
        return network, experiment

    def run_cli(self, directory: Path, *extra, rows=None, experimental=None):
        """Write the requested input rows and invoke the reconstruction CLI."""
        network, experiment = self.write_inputs(
            directory, rows=rows, experimental=experimental
        )
        output = directory / "calculated_abfe.csv"
        completed = run_python(
            [
                str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                str(network),
                str(experiment),
                "-o",
                str(output),
                *map(str, extra),
            ],
            cwd=directory,
        )
        return completed, output

    def test_valid_cli_serializes_kj_output_without_index(self):
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(Path(directory), "--cycle-closure", 3)
            cycle_output = Path(directory) / "calculated_abfe_cycle_closure.csv"
            edge_output = Path(directory) / "calculated_abfe_cycle_closure_edges.csv"

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Cycles detected: 1", completed.stdout)
            self.assertIn("Largest normalized closure error", completed.stdout)
            self.assertTrue(output.exists())
            self.assertTrue(cycle_output.exists())
            self.assertTrue(edge_output.exists())

            result = pd.read_csv(output)
            self.assertEqual(
                list(result.columns),
                [
                    "ligand",
                    "DG_exp_kJ_mol",
                    "DG_calc_kJ_mol",
                    "DG_calc_uncertainty_kJ_mol",
                ],
            )
            self.assertNotIn("Unnamed: 0", result.columns)
            self.assertTrue(result.select_dtypes(include="number").notna().all().all())
            self.assertIn("-10.000000", output.read_text(encoding="utf-8"))

    def test_numpy_backend_can_be_selected_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(
                Path(directory), "--backend", "numpy"
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Estimator: NumPy weighted least squares", completed.stdout)
            self.assertTrue(output.exists())

    def test_equal_edge_weights_option_reports_its_estimator(self):
        """--edge-weights equal runs and names the equal-weight estimator."""
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(
                Path(directory), "--edge-weights", "equal"
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn(
                "Estimator: NumPy least squares (equal edge weights)", completed.stdout
            )
            # Default rows: A->B = 2, B->C = -3, C->A = 1.5, closure 0.5. Equal
            # weights move each edge by -0.5/3, so fitted B - A = 2 - 1/6.
            result = pd.read_csv(output).set_index("ligand")["DG_calc_kJ_mol"]
            self.assertAlmostEqual(result["B"] - result["A"], 2.0 - 1.0 / 6.0, places=5)

    def test_invalid_edge_weights_and_cinnabar_equal_fail_with_cli_hints(self):
        """An unknown mode and cinnabar + equal exit with code 2."""
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(
                Path(directory), "--edge-weights", "variance"
            )
            self.assertEqual(completed.returncode, 2)
            self.assertIn("invalid choice: 'variance'", completed.stderr)
            self.assertFalse(output.exists())

            completed, output = self.run_cli(
                Path(directory), "--backend", "cinnabar", "--edge-weights", "equal"
            )
            self.assertEqual(completed.returncode, 2)
            self.assertIn("Cinnabar supports only uncertainty weighting", completed.stderr)
            self.assertIn("--backend numpy or --backend auto", completed.stderr)
            self.assertNotIn("backend='numpy'", completed.stderr)
            self.assertFalse(output.exists())

    def test_cinnabar_mismatch_prints_one_warning_line_and_uses_numpy(self):
        """A Cinnabar mismatch under auto prints one Warning: line and reports NumPy."""
        # Run main() in-process with a Cinnabar fit that is off by 1e-3 kJ/mol
        # for one ligand, so the fallback is tested without Cinnabar installed.
        rbfe = load_script_module("rbfe_to_abfe.py", "rbfe_to_abfe_cli_warning_test")

        def mismatched_fit(network):
            """Return the stable fit with one ligand moved by 1e-3 kJ/mol."""
            calculated = rbfe._fit_network_numpy(network)
            calculated.loc[0, "DG_calc_kJ_mol"] += 1.0e-3
            return calculated

        with tempfile.TemporaryDirectory() as directory:
            network, experiment = self.write_inputs(Path(directory))
            output = Path(directory) / "calculated_abfe.csv"
            argv = ["rbfe_to_abfe.py", str(network), str(experiment), "-o", str(output)]
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.object(rbfe, "_fit_network_cinnabar", mismatched_fit), \
                    mock.patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                rbfe.main()

            self.assertIn("Estimator: NumPy weighted least squares", stdout.getvalue())
            lines = stderr.getvalue().splitlines()
            self.assertEqual(len(lines), 1, stderr.getvalue())
            self.assertTrue(
                lines[0].startswith(
                    "Warning: Cinnabar energies disagree with the stable weighted fit"
                ),
                lines[0],
            )
            self.assertTrue(lines[0].endswith("Using NumPy weighted least squares instead."))
            self.assertTrue(output.exists())

    def run_main_in_process(self, rbfe, directory: Path, *extra):
        """Run ``rbfe.main()`` in-process and return (exit code, stdout, stderr)."""
        network, experiment = self.write_inputs(directory)
        output = directory / "calculated_abfe.csv"
        argv = ["rbfe_to_abfe.py", str(network), str(experiment), "-o", str(output), *extra]
        stdout, stderr = io.StringIO(), io.StringIO()
        code = 0
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            try:
                rbfe.main()
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_mismatch_error_names_flags_and_keeps_earlier_warnings(self):
        """A failed run still prints warnings raised before it."""
        rbfe = load_script_module("rbfe_to_abfe.py", "rbfe_to_abfe_cli_failure_test")

        def warning_then_mismatch(network):
            """Warn about something unrelated, then return a mismatched fit."""
            warnings.warn("unrelated backend notice", UserWarning)
            calculated = rbfe._fit_network_numpy(network)
            calculated.loc[0, "DG_calc_kJ_mol"] += 1.0e-3
            return calculated

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(rbfe, "_fit_network_cinnabar", warning_then_mismatch):
            code, _, stderr = self.run_main_in_process(
                rbfe, Path(directory), "--backend", "cinnabar"
            )
            output_exists = (Path(directory) / "calculated_abfe.csv").exists()

        self.assertEqual(code, 2)
        self.assertFalse(output_exists)
        self.assertIn("unrelated backend notice", stderr)
        self.assertIn("Cinnabar energies disagree", stderr)
        self.assertIn("Use --backend auto or --backend numpy", stderr)
        self.assertNotIn("backend='auto'", stderr)
        # The replayed warning comes before the error message.
        self.assertLess(
            stderr.index("unrelated backend notice"),
            stderr.index("Cinnabar energies disagree"),
        )

    @unittest.skipUnless(HAS_CINNABAR, "OpenFreeEnergy Cinnabar is not installed")
    def test_auto_falls_back_on_the_issue_11_chain_with_real_cinnabar(self):
        """With real Cinnabar 0.6.1, the issue #11 chain falls back to NumPy."""
        # At a 1e8 uncertainty ratio Cinnabar 0.6.1 drops the weak mode and
        # returns C - B of about -0.5 kJ/mol instead of 2, a clear mismatch.
        # NumPy still resolves the chain, so auto must succeed with NumPy.
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(
                Path(directory),
                rows=[["A", "B", 1.0, 1.0e-8], ["B", "C", 2.0, 1.0]],
                experimental=[["A", 0.0], ["B", 1.0], ["C", 3.0]],
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Estimator: NumPy weighted least squares", completed.stdout)
            # Exactly one fallback line; unrelated stderr lines are tolerated.
            # The mocked test above checks the exact formatting.
            fallback_lines = [
                line
                for line in completed.stderr.splitlines()
                if line.startswith("Warning: Cinnabar energies disagree")
            ]
            self.assertEqual(len(fallback_lines), 1, completed.stderr)
            result = pd.read_csv(output).set_index("ligand")["DG_calc_kJ_mol"]
            self.assertAlmostEqual(result["C"] - result["B"], 2.0, delta=1.0e-7)

    def test_cycle_length_below_three_returns_exit_code_two(self):
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(Path(directory), "--cycle-closure", 2)

        self.assertEqual(completed.returncode, 2)
        self.assertIn("--cycle-closure must be at least 3", completed.stderr)
        self.assertFalse(output.exists())

    def test_output_cannot_overwrite_either_input_file(self):
        for target in ("network", "experiment"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                network, experiment = self.write_inputs(directory)
                original_network = network.read_bytes()
                original_experiment = experiment.read_bytes()
                output = network if target == "network" else experiment
                completed = run_python(
                    [
                        str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                        str(network),
                        str(experiment),
                        "-o",
                        str(output),
                    ],
                    cwd=directory,
                )
                self.assertEqual(completed.returncode, 2)
                self.assertIn(
                    "Output files must differ from both input CSV files",
                    completed.stderr,
                )
                self.assertEqual(network.read_bytes(), original_network)
                self.assertEqual(experiment.read_bytes(), original_experiment)

    def test_late_cycle_failure_preserves_existing_output_and_leaves_no_partial_files(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rows = [
                ["A", "B", 1.0, 0.2],
                ["B", "A", -1.0, 0.2],
                ["B", "C", 2.0, 0.3],
            ]
            network, experiment = self.write_inputs(
                directory,
                rows=rows,
                experimental=[["A", -10.0], ["B", -9.0], ["C", -7.0]],
            )
            output = directory / "calculated_abfe.csv"
            output.write_text("SENTINEL\n", encoding="utf-8")

            completed = run_python(
                [
                    str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                    str(network),
                    str(experiment),
                    "-o",
                    str(output),
                    "--cycle-closure",
                    "3",
                ],
                cwd=directory,
            )

            self.assertEqual(completed.returncode, 2)
            self.assertIn("one aggregated edge per unordered ligand pair", completed.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), "SENTINEL\n")
            self.assertFalse((directory / "calculated_abfe_cycle_closure.csv").exists())
            self.assertFalse((directory / "calculated_abfe_cycle_closure_edges.csv").exists())

    def test_unresolved_weighted_fit_preserves_all_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rows = [
                ["A", "B", 1.0, 1.0e-250],
                ["B", "C", 2.0, 1.0e250],
            ]
            network, experiment = self.write_inputs(
                directory,
                rows=rows,
                experimental=[["A", 0.0], ["B", 1.0], ["C", 3.0]],
            )
            output = directory / "calculated_abfe.csv"
            cycle_output = directory / "calculated_abfe_cycle_closure.csv"
            edge_output = directory / "calculated_abfe_cycle_closure_edges.csv"
            sentinels = {
                output: "MAIN SENTINEL\n",
                cycle_output: "CYCLE SENTINEL\n",
                edge_output: "EDGE SENTINEL\n",
            }
            for path, content in sentinels.items():
                path.write_text(content, encoding="utf-8")

            completed = run_python(
                [
                    str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                    str(network),
                    str(experiment),
                    "-o",
                    str(output),
                    "--cycle-closure",
                    "3",
                ],
                cwd=directory,
            )

            self.assertEqual(completed.returncode, 2)
            self.assertIn("numerically unresolved", completed.stderr)
            for path, content in sentinels.items():
                self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_tree_cli_succeeds_and_reports_no_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            network, experiment = self.write_inputs(
                directory,
                rows=[["A", "B", 2.0, 0.3], ["B", "C", -3.0, 0.4]],
            )
            output = directory / "calculated_abfe.csv"
            completed = run_python(
                [
                    str(REPO_ROOT / "scripts" / "rbfe_to_abfe.py"),
                    str(network),
                    str(experiment),
                    "-o",
                    str(output),
                    "--cycle-closure",
                    "3",
                ],
                cwd=directory,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("No cycles containing 3-3 ligands were found", completed.stdout)
            self.assertTrue((directory / "calculated_abfe_cycle_closure.csv").read_text(encoding="utf-8").startswith("source,cycle"))

    def test_numeric_looking_and_na_ligand_ids_survive_fitting_and_cycle_reports(self):
        """Keep literal IDs in fitted results and cycle diagnostics."""
        cases = [
            ("literal NA", ["01", "1", "NA"]),
            ("all numeric-looking", ["01", "1", "2"]),
        ]
        for name, ligands in cases:
            first, second, third = ligands
            rows = [
                [first, second, 1.0, 0.2],
                [second, third, 2.0, 0.3],
                [third, first, -3.0, 0.4],
            ]
            experimental = [
                [ligand, -10.0 + index] for index, ligand in enumerate(ligands)
            ]
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                completed, output = self.run_cli(
                    Path(directory),
                    "--backend",
                    "numpy",
                    "--cycle-closure",
                    "3",
                    rows=rows,
                    experimental=experimental,
                )

                self.assertEqual(completed.returncode, 0, completed.stderr)
                result = pd.read_csv(
                    output, dtype={"ligand": str}, keep_default_na=False
                )
                self.assertEqual(result["ligand"].tolist(), sorted(ligands))

                cycles = pd.read_csv(
                    Path(directory) / "calculated_abfe_cycle_closure.csv",
                    dtype=str,
                    keep_default_na=False,
                )
                self.assertEqual(len(cycles), 1)
                for ligand in ligands:
                    self.assertIn(repr(ligand), cycles.loc[0, "cycle"])

                edges = pd.read_csv(
                    Path(directory) / "calculated_abfe_cycle_closure_edges.csv",
                    dtype=str,
                    keep_default_na=False,
                )
                self.assertEqual(
                    set(zip(edges["ligandA"], edges["ligandB"])),
                    {
                        tuple(sorted((first, second))),
                        tuple(sorted((second, third))),
                        tuple(sorted((third, first))),
                    },
                )

    def test_numeric_looking_ids_report_missing_value_then_disconnected_network(self):
        """Do not merge ``01`` and ``1`` during coverage or connectivity checks."""
        rows = [["01", "2", 1.0, 1.0], ["1", "3", 2.0, 1.0]]
        experimental = [["1", 0.0], ["2", 1.0], ["3", 2.0]]
        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(
                Path(directory),
                "--backend",
                "numpy",
                rows=rows,
                experimental=experimental,
            )

            self.assertEqual(completed.returncode, 2)
            self.assertIn("missing experimental=['01']", completed.stderr)
            self.assertFalse(output.exists())

        with tempfile.TemporaryDirectory() as directory:
            completed, output = self.run_cli(
                Path(directory),
                "--backend",
                "numpy",
                rows=rows,
                experimental=[["01", -1.0], *experimental],
            )

            self.assertEqual(completed.returncode, 2)
            self.assertIn("The RBFE network is disconnected", completed.stderr)
            self.assertFalse(output.exists())

    def test_cli_rejects_blank_ligand_ids_and_invalid_numeric_fields(self):
        """Reject blank names and nonnumeric measurements after literal reads."""
        valid_rows = [["A", "B", 2.0, 0.3], ["B", "C", -3.0, 0.4]]
        valid_experimental = [["A", -10.0], ["B", -8.0], ["C", -11.0]]
        cases = [
            (
                "blank network identifier",
                [["", "B", 2.0, 0.3], ["B", "C", -3.0, 0.4]],
                valid_experimental,
                "Network ligand names must be non-empty",
            ),
            (
                "blank experimental identifier",
                valid_rows,
                [["", -10.0], ["B", -8.0], ["C", -11.0]],
                "Experimental ligand names must be non-empty",
            ),
            (
                "invalid edge energy",
                [["A", "B", "invalid", 0.3], ["B", "C", -3.0, 0.4]],
                valid_experimental,
                "Energy and uncertainty columns must contain finite numbers",
            ),
            (
                "invalid uncertainty",
                [["A", "B", 2.0, "invalid"], ["B", "C", -3.0, 0.4]],
                valid_experimental,
                "Energy and uncertainty columns must contain finite numbers",
            ),
            (
                "invalid experimental energy",
                valid_rows,
                [["A", "invalid"], ["B", -8.0], ["C", -11.0]],
                "Experimental energies must contain finite numbers",
            ),
        ]
        for name, rows, experimental, message in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                completed, output = self.run_cli(
                    Path(directory),
                    "--backend",
                    "numpy",
                    rows=rows,
                    experimental=experimental,
                )

                self.assertEqual(completed.returncode, 2)
                self.assertIn(message, completed.stderr)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
