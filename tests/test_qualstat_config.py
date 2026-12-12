"""Tests for loading and validating QualStat YAML settings."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import yaml

from tests.support import load_script_module, write_text


class QualStatConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = load_script_module("qualstat.py", "qualstat_config_test")

    def base_document(self):
        return {
            "input_file": "data.csv",
            "output_file": "report.log",
            "analysis_type": "abfe",
            "energy_unit": "kJ/mol",
            "bootstrap_rounds": 10,
            "random_seed": 2026,
            "significance_multiplier": 1.645,
            "statistics": {"MAD": True, "R": False},
            "cycle_analysis": False,
        }

    def write_config(self, directory: Path, document: object, name: str = "settings.yaml") -> Path:
        path = directory / name
        write_text(path, yaml.safe_dump(document, sort_keys=False))
        return path

    def write_config_text(
        self, directory: Path, text: str, name: str = "settings.yaml"
    ) -> Path:
        """Write literal YAML so duplicate keys can be tested."""
        path = directory / name
        write_text(path, text)
        return path

    def test_yaml_root_must_be_a_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            write_text(path, "- not a mapping\n")
            with self.assertRaisesRegex(ValueError, "YAML root must be a mapping"):
                self.qs.load_config(path)

    def test_required_settings_are_required(self):
        required = ("input_file", "output_file", "analysis_type", "bootstrap_rounds", "statistics")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for key in required:
                with self.subTest(key=key):
                    document = self.base_document()
                    document.pop(key)
                    path = self.write_config(directory, document, f"missing_{key}.yaml")
                    with self.assertRaisesRegex(ValueError, f"missing required YAML setting: {key}"):
                        self.qs.load_config(path)

    def test_invalid_analysis_type_and_bootstrap_rounds_are_rejected(self):
        cases = (
            ("analysis_type", "not-an-analysis", "analysis_type must be 'abfe' or 'rbfe'"),
            ("bootstrap_rounds", 1, "bootstrap_rounds must be an integer of at least 2"),
            ("bootstrap_rounds", 2.5, "bootstrap_rounds must be an integer of at least 2"),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for key, value, message in cases:
                with self.subTest(key=key, value=value):
                    document = self.base_document()
                    document[key] = value
                    path = self.write_config(directory, document, f"invalid_{key}_{value}.yaml")
                    with self.assertRaisesRegex(ValueError, message):
                        self.qs.load_config(path)

    def test_statistics_mapping_and_metric_switches_are_validated(self):
        cases = (
            ({"statistics": ["MAD"]}, "statistics must be a mapping"),
            ({"statistics": {"unknown": True}}, "unknown statistic: unknown"),
            ({"statistics": {"MAD": True, "mad": True}}, "duplicate statistic: mad"),
            ({"statistics": {"MAD": "yes"}}, "statistics.MAD must be true or false"),
            ({"statistics": {"MAD": False, "R": False}}, "at least one statistic must be true"),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for change, message in cases:
                with self.subTest(change=change):
                    document = self.base_document()
                    document.update(change)
                    path = self.write_config(directory, document, f"statistics_{len(list(directory.iterdir()))}.yaml")
                    with self.assertRaisesRegex(ValueError, message):
                        self.qs.load_config(path)

    def test_seed_multiplier_unit_and_cycle_flag_are_validated(self):
        cases = (
            ("random_seed", "2026", "random_seed must be an integer or null"),
            ("significance_multiplier", 0, "significance_multiplier must be a positive finite number"),
            ("significance_multiplier", -1, "significance_multiplier must be a positive finite number"),
            ("significance_multiplier", math.inf, "significance_multiplier must be a positive finite number"),
            ("energy_unit", "", "energy_unit must be a non-empty string"),
            ("cycle_analysis", "yes", "cycle_analysis must be true or false"),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for index, (key, value, message) in enumerate(cases):
                with self.subTest(key=key, value=value):
                    document = self.base_document()
                    document[key] = value
                    path = self.write_config(directory, document, f"invalid_{index}.yaml")
                    with self.assertRaisesRegex(ValueError, message):
                        self.qs.load_config(path)

    def test_output_cannot_overwrite_input_csv_or_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_text(directory / "data.csv", "header\n")
            for output_name, message in (
                ("data.csv", "output_file must differ from the input CSV and YAML configuration"),
                ("settings.yaml", "output_file must differ from the input CSV and YAML configuration"),
            ):
                with self.subTest(output_name=output_name):
                    document = self.base_document()
                    document["output_file"] = output_name
                    path = self.write_config(directory, document)
                    with self.assertRaisesRegex(ValueError, message):
                        self.qs.load_config(path)

    def test_input_and_output_paths_are_relative_to_yaml_location(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            settings_directory = directory / "nested" / "analysis"
            settings_directory.mkdir(parents=True)
            path = self.write_config(settings_directory, self.base_document())

            config = self.qs.load_config(path)

        self.assertEqual(config.input_file, settings_directory / "data.csv")
        self.assertEqual(config.output_file, settings_directory / "report.log")
        self.assertEqual(config.statistics, ("MAD",))
        self.assertEqual(config.analysis_type, "abfe")
        self.assertEqual(config.bootstrap_method, "replacement")

    def test_bootstrap_method_accepts_only_named_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            document = self.base_document()
            document["bootstrap_method"] = "parametric"
            self.assertEqual(
                self.qs.load_config(self.write_config(directory, document)).bootstrap_method,
                "parametric",
            )
            for invalid in ("unknown", 1, None):
                with self.subTest(invalid=invalid):
                    document["bootstrap_method"] = invalid
                    with self.assertRaisesRegex(ValueError, "bootstrap_method must be"):
                        self.qs.load_config(self.write_config(directory, document))

    def test_network_parametric_requires_abfe_and_experimental_file_in_kj_per_mol(self):
        """Accept only the ABFE network mode with a required kJ/mol input."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            document = self.base_document()
            document["bootstrap_method"] = "network_parametric"
            document["experimental_file"] = "experiment.csv"
            config = self.qs.load_config(self.write_config(directory, document))
            self.assertEqual(config.experimental_file, directory / "experiment.csv")

            for change, message in (
                ({"experimental_file": None}, "experimental_file must be a non-empty path"),
                ({"experimental_file": "experiment.csv", "analysis_type": "rbfe"}, "network_parametric requires analysis_type: abfe"),
                ({"experimental_file": "experiment.csv", "energy_unit": "kcal/mol"}, "network_parametric requires energy_unit: kJ/mol"),
                ({"experimental_file": "experiment.csv", "energy_unit": "kJ/mol", "bootstrap_method": "parametric"}, "experimental_file is only valid with bootstrap_method: network_parametric"),
            ):
                with self.subTest(change=change):
                    invalid = dict(document)
                    invalid.update(change)
                    with self.assertRaisesRegex(ValueError, message):
                        self.qs.load_config(self.write_config(directory, invalid, f"invalid_{len(list(directory.iterdir()))}.yaml"))

    def test_edge_weights_is_validated_and_only_valid_for_network_parametric(self):
        """edge_weights defaults to uncertainty and belongs to network_parametric only."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            document = self.base_document()
            document["bootstrap_method"] = "network_parametric"
            document["experimental_file"] = "experiment.csv"
            config = self.qs.load_config(self.write_config(directory, document))
            self.assertEqual(config.edge_weights, "uncertainty")
            for value in ("uncertainty", "equal"):
                with self.subTest(value=value):
                    config = self.qs.load_config(
                        self.write_config(directory, dict(document, edge_weights=value))
                    )
                    self.assertEqual(config.edge_weights, value)
            for invalid in ("Equal", "variance", 1, True, None):
                with self.subTest(invalid=invalid):
                    with self.assertRaisesRegex(
                        ValueError, "edge_weights must be 'uncertainty' or 'equal'"
                    ):
                        self.qs.load_config(
                            self.write_config(directory, dict(document, edge_weights=invalid))
                        )

            # Direct ABFE/RBFE bootstraps fit no network, so the key is rejected.
            for method in ("replacement", "parametric"):
                for value in ("uncertainty", "equal"):
                    with self.subTest(method=method, value=value):
                        invalid = self.base_document()
                        invalid.update(bootstrap_method=method, edge_weights=value)
                        with self.assertRaisesRegex(
                            ValueError,
                            "edge_weights is only valid with bootstrap_method: network_parametric",
                        ):
                            self.qs.load_config(self.write_config(directory, invalid))

    def test_template_documents_edge_weights(self):
        """The template shows the commented key next to experimental_file."""
        template = self.qs.TEMPLATE_TEXT
        self.assertIn("# edge_weights: uncertainty", template)
        self.assertLess(
            template.index("# experimental_file:"), template.index("# edge_weights:")
        )

    def test_network_parametric_requires_experimental_file_and_cannot_overwrite_its_input(self):
        """Require the second input and protect every input path from output."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            document = self.base_document()
            document["bootstrap_method"] = "network_parametric"
            with self.assertRaisesRegex(ValueError, "missing required YAML setting: experimental_file"):
                self.qs.load_config(self.write_config(directory, document))

            document["experimental_file"] = "experiment.csv"
            (directory / "experiment-alias.csv").symlink_to(directory / "experiment.csv")
            for output in ("data.csv", "experiment.csv", "settings.yaml"):
                with self.subTest(output=output):
                    invalid = dict(document, output_file=output)
                    with self.assertRaisesRegex(ValueError, "output_file must differ from all input files"):
                        self.qs.load_config(self.write_config(directory, invalid))
            alias_config = dict(document, output_file="experiment-alias.csv")
            with self.assertRaisesRegex(ValueError, "output_file must differ from all input files"):
                self.qs.load_config(self.write_config(directory, alias_config))

    def test_omitted_optional_settings_keep_the_documented_defaults(self):
        document = self.base_document()
        document.pop("significance_multiplier")
        with tempfile.TemporaryDirectory() as directory:
            config = self.qs.load_config(self.write_config(Path(directory), document))

        self.assertEqual(config.bootstrap_method, "replacement")
        self.assertEqual(config.significance_multiplier, 1.645)

    def test_unknown_and_duplicate_yaml_settings_are_rejected_with_line_numbers(self):
        prefix = (
            "input_file: data.csv\n"
            "output_file: report.log\n"
            "analysis_type: abfe\n"
            "bootstrap_rounds: 10\n"
        )
        cases = (
            (
                "bootstrap_methd: parametric\nstatistics: {MAD: true}\n",
                "unknown YAML setting: bootstrap_methd at line 5",
            ),
            (
                "significane_multiplier: 1.96\nstatistics: {MAD: true}\n",
                "unknown YAML setting: significane_multiplier at line 5",
            ),
            (
                "bootstrap_method: parametric\nbootstrap_method: replacement\n"
                "statistics: {MAD: true}\n",
                "duplicate YAML setting: bootstrap_method at line 6",
            ),
            (
                "statistics:\n  MAD: true\n  mad: false\n",
                "duplicate statistic: mad at line 7",
            ),
            (
                "statistics:\n  MAD: true\n  unknown_metric: false\n",
                "unknown statistic: unknown_metric at line 7",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for index, (text, message) in enumerate(cases):
                with self.subTest(message=message):
                    path = self.write_config_text(
                        directory, prefix + text, f"invalid_{index}.yaml"
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        self.qs.load_config(path)

    def test_yaml_merge_key_is_rejected_as_an_unknown_setting(self):
        """A merge key (``<<: *anchor``) is not a setting, so loading must fail."""
        text = (
            "input_file: data.csv\noutput_file: report.log\nanalysis_type: abfe\n"
            "bootstrap_rounds: 10\n"
            "statistics: &stats {MAD: true}\n"
            "<<: {statistics: *stats}\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_config_text(Path(directory), text)
            with self.assertRaisesRegex(ValueError, "unknown YAML setting: << at line 6"):
                self.qs.load_config(path)

    def test_statistics_duplicate_yaml_keys_are_rejected_before_construction(self):
        text = (
            "input_file: data.csv\noutput_file: report.log\nanalysis_type: abfe\n"
            "bootstrap_rounds: 10\nstatistics:\n  MAD: true\n  MAD: false\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_config_text(Path(directory), text)
            with self.assertRaisesRegex(ValueError, "duplicate statistic: MAD at line 7"):
                self.qs.load_config(path)


if __name__ == "__main__":
    unittest.main()
