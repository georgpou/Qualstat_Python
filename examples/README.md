# Examples

These small files show the two command-line programs with deterministic dummy
data. They are demonstrations of the file formats and report layout, not
evidence that a molecular simulation has converged physically.

Run the examples from the repository root after installing the environment in
`environment.yml`:

```bash
python scripts/qualstat.py examples/qualstat_abfe/settings.yaml
python scripts/qualstat.py examples/qualstat_rbfe/settings.yaml
python scripts/qualstat.py examples/rbfe_to_abfe/network_parametric.yaml
python scripts/rbfe_to_abfe.py \
  examples/rbfe_to_abfe/network.csv \
  examples/rbfe_to_abfe/experimental.csv \
  -o examples/rbfe_to_abfe/calculated_abfe.csv \
  --cycle-closure 4
```

`rbfe_to_abfe/run.log` is the terminal output of the last command above with
the NumPy estimator (for example in the pip environment, or with
`--backend numpy`). With Cinnabar installed, `auto` uses Cinnabar and the
`Estimator:` line changes; the three CSV files are the same.

Each QualStat settings file uses paths relative to its own directory. The
committed `expected.log` files and `rbfe_to_abfe/network_parametric_expected.log`
are reference reports generated with the fixed seed in the corresponding YAML
file. In those logs the machine-specific path lines are replaced by
placeholders: `Input:` in every report, and also `Experimental input:` in the
network report. The rest of each report is unchanged. Running the commands in
the checkout overwrites these reference logs, so copy the example directory
first if you want to keep them.

Every uncertainty in these examples is the one-sigma uncertainty of the value
reported on the same row. If your row is the mean of `n` independent repeats
and you have their sample standard deviation `s`, supply `s / sqrt(n)`. For
triplicates, this is `s / sqrt(3)`.

## QualStat ABFE

`qualstat_abfe/` contains six independent ligand binding free energies with
non-zero calculated and experimental uncertainties. It demonstrates the ABFE
CSV schema, replacement bootstrap, and common error/correlation metrics.

## QualStat RBFE

`qualstat_rbfe/` contains four ligands and five directed transformations. The
edges form several simple cycles, so the report also shows directed cycle
closure and root-sum-square uncertainty. Its selected statistics are the
project's preferred orientation-independent set: MAD, RMSD, taurx, and r22.

## Input conventions

QualStat expects calculated and experimental values in the same energy unit.
The RBFE convention is the directed difference from `ligand_a` to
`ligand_b`; reversed duplicate pairs are not allowed. Zero uncertainty is valid
in direct ABFE and RBFE QualStat inputs and in the optional experimental
uncertainties of network input, and is useful for deterministic tests. RBFE
network edge uncertainties used for reconstruction must be positive, because
they set the fit weights.

## RBFE-to-ABFE reconstruction

`rbfe_to_abfe/` uses a connected four-ligand network with cycles and a small
deliberate closure inconsistency. The input sign convention is:

```text
DDG(A -> B) = G(B) - G(A)
```

The three output CSV files contain network-reconstructed values, their network
uncertainties, and cycle diagnostics. The fitted values come from Cinnabar or
the numerically equivalent NumPy fit, and the terminal output states which
estimator was used. The cycle diagnostics always come from this project's own
code. The calculated energies are mean-aligned to the
experimental values; they are reconstructed relative-network energies and are
not independent absolute-binding-free-energy simulations. Cycle closure is a
diagnostic and does not change or reject the fitted values.

`rbfe_to_abfe/network_parametric.yaml` uses the same original network and
experimental CSVs to report ABFE statistics with the `network_parametric`
bootstrap. It uses a fixed seed, leaves the optional experimental
uncertainties at zero, and writes its report to `network_parametric_expected.log`.
The MSD bootstrap SD in that report (about 1e-16) is floating-point noise: the
mean alignment makes MSD zero in every round, and the last digits can differ
between CPUs.
