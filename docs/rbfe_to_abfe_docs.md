# RBFE network reconstruction and cycle closure

`scripts/rbfe_to_abfe.py` fits one internally consistent free energy per ligand
from a connected RBFE network, then applies one common shift so that the mean
calculated energy equals the mean experimental energy.

These are reconstructed relative-network energies. They are **not** independent
ABFE simulations, and the experimental values supply the otherwise
undetermined overall offset.

## Installation and estimators

For the built-in NumPy estimator:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For OpenFreeEnergy Cinnabar 0.6.1:

```bash
mamba env create -f environment.yml
mamba activate qualstat
```

Do not install the unrelated PyPI package named `cinnabar`.

Both backends implement the Gaussian maximum-likelihood model documented by
[Cinnabar](https://cinnabar.openfree.energy/en/stable/concepts/estimators.html).
The script always fits the network with the included NumPy weighted least
squares first. That fit carries the stability check: a network whose weighted
fit is rank deficient, has a condition number above `1e9`, or fails the cycle
roundoff check described under "Statistical model" stops the analysis whichever
backend you choose. Cinnabar output is then compared with
the NumPy fit (mean-centered energies and propagated uncertainties, tolerances
under "Statistical model"). Cinnabar 0.6.1 solves through the normal
matrix, so it can lose precision when edge uncertainties differ by large
factors, while the NumPy fit may still resolve those networks. On the three-ligand chain in
the tests, discrepancies above the tolerance appeared at uncertainty ratios
around `1e5`. The exact point depends on the network topology, the edge order
and the linear algebra library.

The default `--backend auto` uses Cinnabar when the top-level `cinnabar` and
`openff` packages are installed and its result agrees with the NumPy fit. If
either package is missing, `auto` uses the NumPy fit without a warning. If both
are present but importing `cinnabar.femap` or `openff.units` fails, the
installation is broken and the analysis stops. If Cinnabar's numbers disagree,
`auto` prints one `Warning:` line on stderr and uses the NumPy fit. The line
gives the size of the mismatch, or names the affected quantity when Cinnabar
returned a non-finite value. `--backend numpy` always uses the NumPy fit and
never calls Cinnabar. `--backend cinnabar` never falls back: a mismatch stops
the analysis with an error that suggests `auto` or `numpy`.

In the two modes that call Cinnabar (`auto` and `cinnabar`), the analysis also
stops when Cinnabar returns duplicate, missing or extra ligands, or when
Cinnabar raises an error instead of returning a fit. For example, with every
edge uncertainty near `1e-160` kJ/mol, Cinnabar's inverse variances overflow
and it raises `LinAlgError`, while the NumPy fit still succeeds. `auto` falls
back only when Cinnabar returns a fit whose numbers disagree; use
`--backend numpy` for such inputs. The terminal summary names the estimator
used.

The `Warning:` line for the fallback is printed even under `python -W ignore`,
because it says which estimator produced the output. Other warnings follow
Python's warning filters. Warnings raised before an error are printed ahead of
the error message. From Python, `analyze` emits the fallback as a
`CinnabarMismatchWarning`, and its mismatch error suggests `backend='auto'` or
`backend='numpy'`.

## Input files

### RBFE network

```csv
ligand_A,ligand_B,DDG_kJ_mol,DDG_uncertainty_kJ_mol
LIG1,LIG2,2.40,0.50
LIG2,LIG3,-1.80,0.60
LIG3,LIG1,-0.30,0.55
```

The direction convention is

```text
DDG(A -> B) = G(B) - G(A)
```

The graph must be connected. Self-transformations, non-finite values,
non-positive uncertainties, and repeated unordered pairs are rejected. Combine
repeats into one row before running the program.

### Experimental values

```csv
ligand,DG_exp_kJ_mol
LIG1,-25.20
LIG2,-22.90
LIG3,-27.10
```

Every network ligand must occur exactly once. Missing, extra, or duplicate
ligands are rejected.

Ligand identifiers are read as literal strings, so leading zeros and names such
as `NA` are preserved exactly. QualStat rejects blank identifiers and preserves
whitespace in nonblank names.

All input and output energies are in kJ/mol.

## Uncertainty convention

`DDG_uncertainty_kJ_mol` is the **one-sigma uncertainty of the reported mean
RBFE**, because that value controls the statistical weight of its edge.

For `n` independent repeats with sample standard deviation `s`, use

```text
SEM = s / sqrt(n)
```

For triplicates, use `s / sqrt(3)`. Do not divide again if the upstream result
already reports the standard error or uncertainty of the mean. Shared
trajectories, common references, and other correlations are not represented by
this one-column independent-error model.

## Run the calculation

```bash
python scripts/rbfe_to_abfe.py network.csv experimental.csv \
  -o calculated_abfe.csv
```

To require Cinnabar, for example in a reproducibility workflow:

```bash
python scripts/rbfe_to_abfe.py network.csv experimental.csv \
  -o calculated_abfe.csv --backend cinnabar
```

Add cycle diagnostics for cycles containing at most five ligands:

```bash
python scripts/rbfe_to_abfe.py network.csv experimental.csv \
  -o calculated_abfe.csv --cycle-closure 5
```

The main output contains:

```text
ligand,DG_exp_kJ_mol,DG_calc_kJ_mol,DG_calc_uncertainty_kJ_mol
```

## Statistical model

For an edge from ligand `i` to ligand `j`, the model is

```text
DDG_ij ~ Normal(G_j - G_i, sigma_ij^2)
```

Writing all edge equations as `d = A G + error`, the fit minimizes

```text
sum_i ((d_i - (A G)_i) / sigma_i)^2
```

Thus smaller-uncertainty edges receive more weight. Adding a constant to every
ligand energy changes no relative difference, so one ligand is temporarily
anchored at zero. The NumPy estimator scales the edge equations by
`min(sigma) / sigma`, solves the reduced system directly with SVD, then
subtracts the mean to set the gauge. It rejects numerically rank-deficient fits
and fits whose weighted reduced incidence matrix has condition number above
`1e9`, for every backend. This avoids losing weak edges through a pseudoinverse of the normal
matrix.

A direct solve can still lose accuracy when very precise edges form a cycle
that does not close. The closure error is then far larger than those edges'
SDs, and float64 roundoff can move part of it into weakly connected edges. The
size of the shift depends on the row order of the CSV. For example, a triangle
with edge SDs of `1e-8` kJ/mol and a closure error of 1 kJ/mol, plus one loose
edge with SD 1 kJ/mol, gave the loose edge 1.54 or 0.91 kJ/mol instead of
1.00, depending on row order. The fit therefore estimates this shift with the
first-order least-squares error term

```text
eps * kappa^2 * r_rms / s_max
```

where `eps` is float64 machine precision, `kappa` and `s_max` are the
condition number and largest singular value of the weighted reduced matrix,
and `r_rms` is the weighted residual norm combined with the typical residual of
a bootstrap draw (see Higham, *Accuracy and Stability of Numerical Algorithms*,
2nd ed., Theorem 20.1). If the estimate exceeds `1e-6` kJ/mol, the precision
of the output CSVs, every backend stops with an error. Trees and cycles that
close exactly have zero residual, so they are not affected by this check
however large `kappa` is. The estimate is a heuristic: it can reject a fit that
was accurate in practice, and it does not guarantee the accuracy of a fit it
accepts. If the error appears, check the cycle closures of the most precise
edges and whether their uncertainties are realistic.

The same fit builds a linear map from edge differences to zero-mean ligand
energies. Each output standard deviation is the norm of that ligand's row in
the map after scaling each column by its edge uncertainty. This propagates the
independent edge uncertainties without constructing an edge-by-edge
covariance matrix. Cinnabar values are accepted only when mean-centered
energies agree with NumPy within `1e-8` relative / `1e-7` kJ/mol absolute
tolerance and uncertainties agree within `1e-7` relative tolerance (zero
absolute tolerance).

The script then applies

```text
shift = mean(DG_exp - DG_calc)
```

to all fitted energies. This shift changes neither pairwise differences nor
their ranking.

### What the output uncertainty includes

`DG_calc_uncertainty_kJ_mol` propagates the independent uncertainties assigned
to the RBFE edges through the network fit.

It does not include:

- experimental uncertainty or uncertainty in the mean-alignment shift;
- force-field or assay systematic error;
- correlated edge errors;
- pose, protonation, mapping, or sampling problems absent from the input
  uncertainties.

Because experiment supplies the common offset, MSD/bias of the mean-aligned
values is constrained and must not be interpreted as an independent ABFE
validation result.

## Cycle closure

For a cycle `A -> B -> C -> A`, the signed edge sum should be zero. The program
reports its absolute value:

```text
cc = abs(DDG_AB + DDG_BC + DDG_CA)
```

Assuming independent edges:

```text
cycle_uncertainty = sqrt(sigma_AB^2 + sigma_BC^2 + sigma_CA^2)
cc_unc_normalized = cc / cycle_uncertainty
cc_per_sqrt_edge = cc / sqrt(number_of_edges)
```

The cycle table contains:

| Column | Meaning |
|---|---|
| `cycle` | Canonical ligand sequence for the unique simple cycle. |
| `cc_kJ_mol` | Absolute closure error. |
| `cc_per_sqrt_edge_kJ_mol` | Closure error scaled by cycle length. |
| `cc_unc_normalized` | Closure error divided by combined edge uncertainty. |

The companion edge table reports how many assessed cycles contain each edge,
plus the mean and maximum scaled closure errors for those cycles.

A normalized value below one means only that the closure error is smaller than
the supplied combined uncertainty. It does not prove convergence; errors can
cancel, and the supplied uncertainties may themselves be inaccurate. Large
values identify cycles and shared edges to inspect, not a uniquely guilty edge.

Cycle diagnostics do not alter or reject fitted ligand energies.

## Validation and output safety

The script validates all inputs and completes every requested calculation
before replacing output files. If cycle analysis fails, an existing main output
is preserved rather than being partially overwritten.

Empty cycle results still produce CSV files with stable headers. Simple-cycle
enumeration can grow rapidly for dense networks, so a maximum length of four or
five is a practical starting point.

## Example and tests

The directory `examples/rbfe_to_abfe/` contains a connected four-ligand network,
mean-aligned output, and both cycle tables.

```bash
python -m unittest discover -s tests -v
```

The lightweight Python environment skips the optional Cinnabar integration
test when Cinnabar is absent. To require and check the explicit backend test,
create and activate the supplied Conda environment, then run:

```bash
mamba env create -f environment.yml
mamba activate qualstat
python -m tests.require_cinnabar_integration
python -m unittest discover -s tests -v
```

The tests cover sign conventions, analytical reconstruction cases, uncertainty
scaling, arbitrary edge reversals, Cinnabar-reference output, cycle formulas,
validation, and atomic file handling. CI runs the lightweight suite and a
separate Conda suite. The Conda job first checks both Cinnabar imports and
requires its explicit integration test to run exactly once without a skip.

Further reading:

- [Cinnabar estimators](https://cinnabar.openfree.energy/en/stable/concepts/estimators.html)
- [Cinnabar cycle-closure tutorial](https://cinnabar.openfree.energy/en/latest/tutorials/cycle-closure.html)
- [Binding-affinity benchmark best practices](https://pubmed.ncbi.nlm.nih.gov/36382113/)
