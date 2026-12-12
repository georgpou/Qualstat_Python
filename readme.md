# QualStat Python

Two command-line tools for analysing alchemical binding free energies:

| Program | Purpose |
|---|---|
| `scripts/qualstat.py` | Compare calculated and experimental ABFE or RBFE values with legacy QualStat metrics, Spearman statistics, selectable bootstrap sampling, and optional cycle closure. |
| `scripts/rbfe_to_abfe.py` | Reconstruct one mean-aligned binding free energy per ligand from a connected RBFE network. |

The project preserves the numerical definitions of the original
[QualStat](https://signe.teokem.lu.se/ulf/Methods/qual-stat.html) program where
compatibility matters. Legacy metrics are labelled explicitly in the detailed
documentation.

## Installation

### Standard Python environment

With Python 3.10 or newer, this route runs QualStat and the built-in NumPy
network estimator:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

### Conda/Mamba environment with Cinnabar

The supplied environment also installs OpenFreeEnergy Cinnabar 0.6.1:

```bash
mamba env create -f environment.yml
mamba activate qualstat
```

The equivalent Conda commands are:

```bash
conda env create -f environment.yml
conda activate qualstat
```

Do not run `pip install cinnabar`; that PyPI name belongs to an unrelated
package. The default `--backend auto` uses OpenFreeEnergy Cinnabar when it is
installed and its result agrees with the included mathematically equivalent
NumPy weighted-least-squares implementation. When either top-level package
(`cinnabar` or `openff`) is missing, `auto` uses the NumPy fit silently; when Cinnabar's numbers disagree, it uses
the NumPy fit and prints a warning. A broken Cinnabar installation or a
Cinnabar error stops the analysis. Select `--backend cinnabar` or
`--backend numpy` when a workflow must require one implementation. The terminal
summary reports which estimator was used.

The network fit weights each edge by its uncertainty by default
(`--edge-weights uncertainty`), which is the Cinnabar maximum-likelihood
approach. To split cycle closure error evenly over the edges, as FEP+ cycle
closure does, use `--edge-weights equal` on the command line,
`analyze(..., edge_weights="equal")` from Python, or `edge_weights: equal` in a
QualStat `network_parametric` configuration. The equal-weight fit uses only
NumPy. See `docs/rbfe_to_abfe_docs.md`, section "Edge weighting".

## Quick start

Create a fully commented QualStat configuration:

```bash
python scripts/qualstat.py --write-template
python scripts/qualstat.py qualstat_template.yaml
```

Template generation will not replace an existing file. Add `--force` only when
you intentionally want to overwrite it.

Reconstruct ligand energies from an RBFE network:

```bash
python scripts/rbfe_to_abfe.py network.csv experimental.csv \
  -o calculated_abfe.csv --cycle-closure 5
```

Paths in a QualStat YAML file are resolved relative to that YAML file.

## Input schemas

QualStat ABFE:

```text
ligand,calculated,calculated_uncertainty,experimental,experimental_uncertainty
```

QualStat RBFE:

```text
ligand_a,ligand_b,calculated,calculated_uncertainty,experimental,experimental_uncertainty
```

RBFE network reconstruction:

```text
ligand_A,ligand_B,DDG_kJ_mol,DDG_uncertainty_kJ_mol
```

with experimental values:

```text
ligand,DG_exp_kJ_mol
```

For both RBFE interfaces, the sign convention is

```text
DDG(A -> B) = G(B) - G(A)
```

## Uncertainty convention

Every uncertainty column must contain the **one-sigma uncertainty of the value
reported in the corresponding energy column**.

If the reported energy is the mean of `n` independent repeats and `s` is their
sample standard deviation, supply the standard error of the mean:

```text
SEM = s / sqrt(n)
```

For triplicates, this is `s / sqrt(3)`. If the value supplied by the simulation
or assay software is already the uncertainty of the reported mean, do not
divide it again.

Set `bootstrap_method: replacement` (the default) to sample complete paired
CSV rows with replacement, or `bootstrap_method: parametric` to keep every row
and draw independent calculated and experimental values from normal
distributions centered on their reported energies, using their respective
uncertainties as standard deviations. A zero uncertainty leaves that value
fixed. For network-based ABFE statistics, `network_parametric` fits the
original RBFE edge network, draws independent edge errors, and applies a fixed
weighted-fit operator to preserve the fitted ligand covariance. It requires a
separate `experimental_file` and `energy_unit: kJ/mol`. Its optional
`DG_exp_uncertainty_kJ_mol` column is matched by literal ligand ID. Each
experimental value is drawn once per round and used for both alignment and
scoring. `Bootstrap SD` is the sample standard deviation of the metric across
valid rounds. See [QualStat documentation](docs/qualstat_docs.md#bootstrap-sampling)
for the sampling details and input schemas.

`scripts/qualstat.py` handles configuration, input, resampling, and reports.
`scripts/qualstat_metrics.py` defines each metric in its own small function.
Run the entry point with `python scripts/qualstat.py <settings.yaml>`.

## Metric recommendations

For direct ABFE comparisons, use `MAD` and `RMSD` for error magnitude, `MSD`
for signed bias, and `R` and `rho` for linear and rank association.

For raw directed RBFE edges, use the default set `MAD`, `RMSD`, `taurx`, and
`r22`. The first two measure errors and are orientation-invariant. `taurx` is
the legacy sign-agreement score restricted by uncertainty. `r22` is the legacy
signed squared Pearson statistic calculated after adding sign-negated edges.
Ordinary `R`, `rho`, and `tau` depend on the arbitrary direction assigned to
edges and should not be reported for raw edge sets. `rho2` is an optional
orientation-invariant custom Spearman extension. It retains sign information
by adding the sign-negated copy of every edge. State its definition when
reporting it.

For ligand energies reconstructed from RBFE, use `rho` for ranking and `R` for
linear association. Mean alignment constrains `MSD` to zero, so it cannot validate
the absolute energy offset. Use `MAD` and `RMSD` to summarize errors after
alignment. For bootstrap errors propagated from the RBFE edges, use
`network_parametric` so the fit-induced correlations between ligand values are
preserved. See [RBFE network bootstrap details](docs/qualstat_docs.md#fit-an-rbfe-network-for-abfe-statistics).

## Documentation, examples, and tests

- [QualStat usage and metric definitions](docs/qualstat_docs.md)
- [RBFE-to-ABFE reconstruction and cycle closure](docs/rbfe_to_abfe_docs.md)
- [Runnable dummy datasets and expected outputs](examples/README.md)

Run the complete suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests verify formulas, orientation behavior, replacement sampling,
input validation, network reconstruction, cycle closure, CLI behavior, and the
committed examples. They do not establish physical convergence of a molecular
simulation.

The lightweight Python environment skips the optional Cinnabar integration
test when Cinnabar is absent. To require that backend locally, create and
activate the supplied Conda environment, then run:

```bash
python -m tests.require_cinnabar_integration
python -m unittest discover -s tests -v
```

CI runs both environments on pull requests and on pushes to `main`. The
Conda job fails if either backend dependency is unavailable or the explicit
Cinnabar integration test is skipped.
