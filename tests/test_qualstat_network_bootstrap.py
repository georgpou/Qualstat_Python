from __future__ import annotations

import math
import random
import statistics
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tests.support import REPO_ROOT, load_script_module, run_python, write_csv


class QualStatNetworkBootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load QualStat once for the focused network bootstrap tests."""
        cls.qs = load_script_module(
            "qualstat.py", "qualstat_network_bootstrap_test"
        )

    def write_case(
        self, directory: Path, *, experimental_uncertainty=True, edge_weights=None
    ):
        """Write a small triangle network and deliberately reordered experiments.

        ``edge_weights``, when given, is written to the YAML settings.
        """
        network = write_csv(
            directory / "network.csv",
            ["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
            [
                ["A", "B", 1.2, 0.2],
                ["B", "C", -2.0, 0.3],
                ["C", "A", 0.5, 0.4],
            ],
        )
        experiment_header = ["ligand", "DG_exp_kJ_mol"]
        if experimental_uncertainty:
            experiment_header.append("DG_exp_uncertainty_kJ_mol")
        experiment_rows = [["C", -4.0], ["A", -8.0], ["B", -6.0]]
        if experimental_uncertainty:
            experiment_rows = [["C", -4.0, 0.2], ["A", -8.0, 0.0], ["B", -6.0, 0.1]]
        experiment = write_csv(
            directory / "experimental.csv", experiment_header, experiment_rows
        )
        settings = directory / "settings.yaml"
        document = {
            "input_file": network.name,
            "experimental_file": experiment.name,
            "output_file": "report.log",
            "analysis_type": "abfe",
            "energy_unit": "kJ/mol",
            "bootstrap_rounds": 200,
            "bootstrap_method": "network_parametric",
            "random_seed": 2026,
            "statistics": {"MAD": True, "RMSD": True, "MSD": True},
        }
        if edge_weights is not None:
            document["edge_weights"] = edge_weights
        settings.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        return settings, network, experiment

    def test_equal_edge_weights_use_the_ols_fit_and_are_reported(self):
        """edge_weights: equal fits the triangle by OLS and says so in the report.

        The triangle A->B = 1.2, B->C = -2.0, C->A = 0.5 has closure -0.3,
        so OLS adds 0.1 to every edge in the cycle direction. Centered OLS
        energies are G_A = -0.7/3, G_B = 3.2/3, G_C = -2.5/3; the
        experimental mean -6 is then added. Propagated SDs follow
        sigma_A = sqrt(s_AB^2 + s_CA^2) / 3 and so on.
        """
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings, _, _ = self.write_case(directory, edge_weights="equal")
            config = self.qs.load_config(settings)
            data, fit = self.qs.read_network_dataset(config)

            self.assertEqual(data.ligand_a, ("A", "B", "C"))
            np.testing.assert_allclose(
                data.calculated,
                (-6.0 - 0.7 / 3.0, -6.0 + 3.2 / 3.0, -6.0 - 2.5 / 3.0),
                rtol=0.0,
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                data.calculated_uncertainty,
                (
                    math.hypot(0.2, 0.4) / 3.0,
                    math.hypot(0.2, 0.3) / 3.0,
                    math.hypot(0.3, 0.4) / 3.0,
                ),
                rtol=1.0e-12,
            )
            # The bootstrap reuses the same equal-weight operator.
            np.testing.assert_allclose(
                fit.operator @ np.asarray(fit.edge_values),
                (-0.7 / 3.0, 3.2 / 3.0, -2.5 / 3.0),
                rtol=0.0,
                atol=1.0e-12,
            )

            completed = run_python(
                [str(REPO_ROOT / "scripts" / "qualstat.py"), str(settings)],
                cwd=directory,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = (directory / "report.log").read_text(encoding="utf-8")
        self.assertIn("\nEdge weights: equal\n", report)
        self.assertIn("Point estimates: equal-weight NumPy fit", report)
        self.assertIn("fixed equal-weight NumPy fit", report)

    def test_default_network_report_names_uncertainty_weights(self):
        """Without the key the report states the default weighting."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings, _, _ = self.write_case(directory)
            completed = run_python(
                [str(REPO_ROOT / "scripts" / "qualstat.py"), str(settings)],
                cwd=directory,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = (directory / "report.log").read_text(encoding="utf-8")
        self.assertIn("\nEdge weights: uncertainty\n", report)

    def test_reads_literal_ids_and_aligns_reordered_experimental_rows(self):
        """Preserve literal ligand IDs and align experimental rows by ID."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            network = write_csv(
                directory / "network.csv",
                ["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
                [["01", "1", 1.0, 0.2], ["1", "NA", 2.0, 0.3]],
            )
            experiment = write_csv(
                directory / "experimental.csv",
                ["ligand", "DG_exp_kJ_mol"],
                [["NA", -7.0], ["01", -10.0], ["1", -9.0]],
            )
            settings = directory / "settings.yaml"
            settings.write_text(
                yaml.safe_dump(
                    {
                        "input_file": network.name,
                        "experimental_file": experiment.name,
                        "output_file": "report.log",
                        "analysis_type": "abfe",
                        "bootstrap_method": "network_parametric",
                        "bootstrap_rounds": 20,
                        "statistics": {"MAD": True},
                    }
                ),
                encoding="utf-8",
            )

            config = self.qs.load_config(settings)
            data, fit = self.qs.read_network_dataset(config)
            rng = random.Random(config.random_seed)
            for _ in range(config.bootstrap_rounds):
                calculated, experimental = self.qs._draw_network_parametric(
                    data, rng, fit
                )
                self.assertEqual(experimental, data.experimental)
                self.assertAlmostEqual(
                    math.fsum(c - e for c, e in zip(calculated, experimental)),
                    0.0,
                    delta=1e-12,
                )
            result, = self.qs.run_statistics(
                data,
                ("MSD",),
                config.bootstrap_rounds,
                config.random_seed,
                config.significance_multiplier,
                method="network_parametric",
                network_bootstrap=fit,
            )

        self.assertEqual(data.ligand_a, ("01", "1", "NA"))
        self.assertEqual(data.experimental, (-10.0, -9.0, -7.0))
        self.assertEqual(data.experimental_uncertainty, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(sum(data.calculated) / len(data.calculated), -26.0 / 3.0)
        self.assertAlmostEqual(result.bootstrap_sd, 0.0, delta=1e-12)

    def test_fixed_seed_example_uses_original_reconstruction_inputs(self):
        """Keep the documented example tied to the reconstruction CSVs."""
        example = REPO_ROOT / "examples" / "rbfe_to_abfe" / "network_parametric.yaml"
        config = self.qs.load_config(example)

        self.assertEqual(config.bootstrap_method, "network_parametric")
        self.assertEqual(config.random_seed, 2026)
        self.assertEqual(config.input_file, example.parent / "network.csv")
        self.assertEqual(config.experimental_file, example.parent / "experimental.csv")

    def test_uncertain_experiments_draw_once_and_align_every_round(self):
        """Use each experimental draw for both alignment and scoring."""
        with tempfile.TemporaryDirectory() as temporary:
            settings, _, _ = self.write_case(Path(temporary))
            config = self.qs.load_config(settings)
            data, fit = self.qs.read_network_dataset(config)
            rng = random.Random(config.random_seed)

            for _ in range(config.bootstrap_rounds):
                calculated, experimental = self.qs._draw_network_parametric(
                    data, rng, fit
                )
                self.assertAlmostEqual(
                    math.fsum(c - e for c, e in zip(calculated, experimental)),
                    0.0,
                    delta=1e-12,
                )
                self.assertEqual(experimental[0], data.experimental[0])

    def test_fixed_seed_repeats_and_cli_reports_both_network_paths(self):
        """Keep results reproducible and describe point and bootstrap fits."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings, _, _ = self.write_case(directory)
            config = self.qs.load_config(settings)
            data, fit = self.qs.read_network_dataset(config)
            first = self.qs.run_statistics(
                data,
                config.statistics,
                config.bootstrap_rounds,
                config.random_seed,
                config.significance_multiplier,
                method=config.bootstrap_method,
                network_bootstrap=fit,
            )
            repeated = self.qs.run_statistics(
                data,
                config.statistics,
                config.bootstrap_rounds,
                config.random_seed,
                config.significance_multiplier,
                method=config.bootstrap_method,
                network_bootstrap=fit,
            )
            self.assertEqual(first, repeated)

            completed = run_python(
                [str(REPO_ROOT / "scripts" / "qualstat.py"), str(settings)],
                cwd=directory,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = (directory / "report.log").read_text(encoding="utf-8")

        self.assertIn("Bootstrap method: network_parametric", report)
        self.assertIn("Point estimates: weighted NumPy fit of the original RBFE network", report)
        self.assertIn("one experimental draw per ligand used for both alignment and scoring", report)
        self.assertIn("Assumption: RBFE edge errors are independent", report)
        metric_line = next(line for line in report.splitlines() if line.startswith("MSD "))
        self.assertAlmostEqual(float(metric_line.split()[2]), 0.0, delta=1e-12)
        self.assertEqual(int(metric_line.split()[3]), config.bootstrap_rounds)

    def test_inconsistent_precise_cycle_stops_the_cli(self):
        """QualStat refuses an unsafe network fit instead of writing wrong metrics."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings, network, experiment = self.write_case(
                directory, experimental_uncertainty=False
            )
            # Precise triangle B, C, D with closure +1 kJ/mol; A joins loosely.
            write_csv(
                network,
                ["ligand_A", "ligand_B", "DDG_kJ_mol", "DDG_uncertainty_kJ_mol"],
                [
                    ["C", "D", 1.0, 1.0e-8],
                    ["B", "C", 1.0, 1.0e-8],
                    ["A", "B", 1.0, 1.0],
                    ["D", "B", -1.0, 1.0e-8],
                ],
            )
            write_csv(
                experiment,
                ["ligand", "DG_exp_kJ_mol"],
                [["A", -1.0], ["B", 0.0], ["C", 1.0], ["D", 2.0]],
            )
            completed = run_python(
                [str(REPO_ROOT / "scripts" / "qualstat.py"), str(settings)],
                cwd=directory,
            )
            report_written = (directory / "report.log").exists()

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("closure error in precisely weighted cycles", completed.stderr)
        self.assertNotIn("backend", completed.stderr)
        self.assertFalse(report_written)

    def test_repeated_fixed_operator_matches_explicit_weighted_refits_and_covariance(self):
        """Match explicit weighted refits, covariance, and metric SDs."""
        with tempfile.TemporaryDirectory() as temporary:
            settings, _, _ = self.write_case(Path(temporary))
            config = self.qs.load_config(settings)
            data, fit = self.qs.read_network_dataset(config)

            # Explicitly rebuild the anchored weighted least-squares problem.
            ligands = data.ligand_a
            edge_rows = [("A", "B"), ("B", "C"), ("C", "A")]
            design = np.zeros((len(edge_rows), len(ligands) - 1), dtype=float)
            indices = {ligand: index for index, ligand in enumerate(ligands)}
            for row, (source, target) in enumerate(edge_rows):
                if indices[source]:
                    design[row, indices[source] - 1] = -1.0
                if indices[target]:
                    design[row, indices[target] - 1] = 1.0
            edge_sd = np.asarray(fit.edge_uncertainties, dtype=float)
            weighted_design = design / edge_sd[:, None]
            rng_linear = random.Random(config.random_seed)
            rng_refit = random.Random(config.random_seed)
            linear_draws = []
            refit_draws = []
            metric_draws = {name: [] for name in ("MAD", "RMSD", "MSD")}
            context = self.qs._network_metric_context(
                data, config.significance_multiplier, fit
            )
            # In this triangle the A-C variance is the parallel combination
            # of its direct edge variance and that of the path through B.
            # SD = sqrt(0.16 * 0.13 / 0.29) = 0.268. The fitted difference
            # (0.666) falls below 3 SD. Ignoring covariance would include it.
            result, = self.qs.run_statistics(
                data, ("taux",), 10, config.random_seed, 3.0,
                method="network_parametric", network_bootstrap=fit,
            )
            # A-B agrees with experiment and B-C disagrees, giving zero.
            self.assertAlmostEqual(result.estimate, 0.0)

            for _ in range(config.bootstrap_rounds):
                linear_calculated, linear_experimental = self.qs._draw_network_parametric(
                    data, rng_linear, fit
                )

                edge_draw = np.asarray(
                    [
                        rng_refit.gauss(mean, sigma)
                        for mean, sigma in zip(fit.edge_values, fit.edge_uncertainties)
                    ]
                )
                experimental_draw = tuple(
                    rng_refit.gauss(mean, sigma)
                    for mean, sigma in zip(data.experimental, data.experimental_uncertainty)
                )
                coefficients, *_ = np.linalg.lstsq(
                    weighted_design,
                    edge_draw / edge_sd,
                    rcond=None,
                )
                anchored = np.concatenate(([0.0], coefficients))
                explicit_calculated = anchored - anchored.mean()
                explicit_calculated += (
                    math.fsum(experimental_draw) / len(experimental_draw)
                    - math.fsum(explicit_calculated.tolist()) / len(explicit_calculated)
                )
                explicit_calculated = tuple(float(value) for value in explicit_calculated)

                np.testing.assert_allclose(linear_calculated, explicit_calculated, atol=1e-12)
                self.assertEqual(linear_experimental, experimental_draw)
                linear_draws.append(linear_calculated)
                refit_draws.append(explicit_calculated)
                self.assertAlmostEqual(
                    math.fsum(c - e for c, e in zip(linear_calculated, linear_experimental)),
                    0.0,
                    delta=1e-12,
                )
                for name in metric_draws:
                    metric_draws[name].append(
                        self.qs.evaluate_metric(
                            name, explicit_calculated, experimental_draw, context
                        )
                    )

            np.testing.assert_allclose(
                np.cov(np.asarray(linear_draws).T),
                np.cov(np.asarray(refit_draws).T),
                atol=1e-12,
            )
            observed = self.qs.run_statistics(
                data,
                tuple(metric_draws),
                config.bootstrap_rounds,
                config.random_seed,
                config.significance_multiplier,
                method="network_parametric",
                network_bootstrap=fit,
            )

        for result in observed:
            self.assertAlmostEqual(
                result.bootstrap_sd,
                statistics.stdev(metric_draws[result.name]),
                delta=1e-12,
                msg=result.name,
            )
        self.assertAlmostEqual(observed[-1].bootstrap_sd, 0.0, delta=1e-12)

    def test_experimental_uncertainties_must_be_finite_and_non_negative(self):
        """Reject non-finite or negative experimental standard uncertainties."""
        for bad_value in ("-0.1", "nan", "inf"):
            with self.subTest(bad_value=bad_value), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                settings, _, experiment = self.write_case(directory)
                write_csv(
                    experiment,
                    ["ligand", "DG_exp_kJ_mol", "DG_exp_uncertainty_kJ_mol"],
                    [["C", -4.0, bad_value], ["A", -8.0, 0.0], ["B", -6.0, 0.1]],
                )
                with self.assertRaisesRegex(ValueError, "Experimental uncertainties"):
                    self.qs.read_network_dataset(self.qs.load_config(settings))


if __name__ == "__main__":
    unittest.main()
