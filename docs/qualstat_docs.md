# QualStat: usage and statistical definitions

`scripts/qualstat.py` compares calculated and experimental ABFE or RBFE values.
It preserves legacy QualStat definitions, adds ordinary Spearman `rho` and the
orientation-independent extension `rho2`, supports three bootstrap methods, and can
inspect RBFE cycle closure.

## Run the program

```bash
python scripts/qualstat.py --write-template
python scripts/qualstat.py qualstat_template.yaml
python scripts/qualstat.py --help
```

The template lists every metric. Input and output paths are relative to the
YAML file, not the shell's current directory.

Unknown or repeated YAML settings are rejected with the offending key and line
number. YAML merge keys (`<<: *anchor`) are not supported and are rejected
as unknown settings. Metric names are case-insensitive, and duplicate names
differing only by case are rejected. If omitted, `bootstrap_method` defaults
to `replacement` and `significance_multiplier` defaults to `1.645`. Both
selected values appear in the report.

Template generation refuses to replace an existing file. To replace one
intentionally, run `python scripts/qualstat.py --write-template --force`, or
place `--force` after an explicit template path.

## Input CSV files

Headers and their order are exact.

ABFE:

```csv
ligand,calculated,calculated_uncertainty,experimental,experimental_uncertainty
Lig1,-25.1,0.8,-24.3,0.4
```

Ligand names must be unique in ABFE mode.

RBFE:

```csv
ligand_a,ligand_b,calculated,calculated_uncertainty,experimental,experimental_uncertainty
Lig1,Lig2,-3.0,0.5,-2.6,0.3
```

Each RBFE row is directed from `ligand_a` to `ligand_b`:

```text
DDG(A -> B) = G(B) - G(A)
```

Self-edges and repeated unordered ligand pairs are rejected. Thus `A -> B` and
`B -> A` cannot both occur in one input file.

Calculated and experimental values must use the same unit. The program prints
the `energy_unit` label but does not convert values.

### Fit an RBFE network for ABFE statistics

For `analysis_type: abfe`, the optional `bootstrap_method: network_parametric`
uses `input_file` for the original RBFE network and requires a separate
`experimental_file`. This method requires `energy_unit: kJ/mol`. The network
CSV uses the `rbfe_to_abfe` schema:

```csv
ligand_A,ligand_B,DDG_kJ_mol,DDG_uncertainty_kJ_mol
A,B,2.0,0.3
```

The experimental CSV has one row per network ligand and can include an
optional uncertainty column:

```csv
ligand,DG_exp_kJ_mol,DG_exp_uncertainty_kJ_mol
A,-25.0,0.4
B,-23.0,0.0
```

Ligand IDs are matched literally, so the experimental rows can use any order.
The header must be exactly one of these two lines, with no extra, repeated or
space-padded column names:

```csv
ligand,DG_exp_kJ_mol
ligand,DG_exp_kJ_mol,DG_exp_uncertainty_kJ_mol
```

Any other header stops the run before a report is written, so a misspelt
uncertainty column cannot be mistaken for an omitted one. If the uncertainty
column is absent, its values are treated as zero, and the report says
`Experimental uncertainties: not supplied; treated as zero` (otherwise
`Experimental uncertainties: supplied`). Supplied experimental uncertainties
must be finite and non-negative. RBFE edge
uncertainties must be positive as in `rbfe_to_abfe`.

Point estimates use the weighted NumPy fit of the original network and are
shifted so their mean matches the original experimental mean. Each bootstrap
round draws every RBFE edge once from its reported Gaussian uncertainty, then
uses the precomputed weighted-fit operator to produce correlated ligand
energies. Edge errors are assumed independent. Each experimental ligand is
also drawn once per round. That same draw sets the alignment mean and is used
to score the metrics. A zero experimental uncertainty leaves that ligand
fixed. The mean signed residual is therefore zero in every round up to
floating-point precision. Metric eligibility is fixed from the original
values, as for the existing parametric method. For `taux`, calculated pair
cutoffs use uncertainty propagated through the difference between the two
fit-operator rows.

The float64 fit cannot return mathematically equal energies exactly, and its
roundoff depends on the order of the edges. QualStat therefore fits the edges
in one fixed order, sorted by ligand labels, so every reported number,
including the bootstrap SDs, is the same for any row order of the network
CSV. Fitted energies that agree within ten times this fit's own roundoff
estimate (from its condition number and closure roundoff; about 1e-13 kJ/mol
for well-conditioned networks) are given one shared value before the metrics
are scored. Ties then rank as ties for `rho`, `tau` and `PI`, and a constant
prediction leaves `R` and `rho` undefined. A run of energies is merged only if
its whole range is within that tolerance, so small real differences are never
chained into one tie. For the same reason a calculated `taux` pair counts only
if its difference exceeds its cutoff by more than the fit's roundoff, so a
pair exactly at the cutoff is excluded whatever the edge order or the
experimental offset, while a pair above it by any real margin counts. The
experimental side uses the rule for direct input described under "Metric
definitions". Bootstrap draws are not merged, because random draws do not
produce exact ties.

The optional `edge_weights` key selects the network fit. The default,
`edge_weights: uncertainty`, weights each edge by 1/SD^2 (the Cinnabar
maximum-likelihood fit). `edge_weights: equal` gives every edge the same
weight, which is how FEP+ cycle closure spreads closure error. The bootstrap
still draws every edge from its own SD and applies the chosen fit, so edge SDs
stay required.
`edge_weights` is only valid with `bootstrap_method: network_parametric`; any
other method rejects it. The report header prints the
choice as `Edge weights: uncertainty` or `Edge weights: equal`. See
`rbfe_to_abfe_docs.md`, section "Edge weighting", for the two objectives and
when to choose each.

This method avoids treating correlated fitted ligand energies as independent
draws. The other methods remain available: `replacement` resamples complete
rows, and `parametric` independently draws each calculated and experimental
row energy from the supplied uncertainties.

## What belongs in an uncertainty column?

Use the **one-sigma standard uncertainty of the reported energy**, not
automatically the raw spread across repeats.

If an energy is the mean of `n` independent repeats and `s` is their sample
standard deviation, the standard error of that mean is

```text
SEM = s / sqrt(n)
```

For three repeats, use `s / sqrt(3)`. If an upstream program already reports
the uncertainty or standard error of the mean, use it unchanged. This is the
same SD-versus-SEM distinction described by
[SciPy's `sem` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.sem.html).

This conversion assumes independent repeats. Correlated repeats contain less
independent information, so `s / sqrt(n)` may then be too optimistic.

## Bootstrap sampling

Choose `bootstrap_method: replacement` (the default),
`bootstrap_method: parametric`, or (for network-based ABFE) `network_parametric`
in the YAML file. All use `bootstrap_rounds` rounds and report the method in
the output log.

- **Replacement:** Draw as many complete CSV rows as the input contains, with
  replacement. For example, three rows might yield `(2, 2, 0)`. Names, values,
  and uncertainties remain paired. Rebuild metric pair/significance selections
  for each sample.
- **Parametric (original Fortran method):** Keep each row exactly once. For each
  row, independently draw calculated and experimental energies from
  `Normal(reported energy, reported uncertainty)` using the CSV uncertainties
  as one-sigma standard deviations. Zero uncertainty leaves that energy fixed.
  Metric pair/significance selections are determined from the original values
  and held fixed over the draws, as in the Fortran `init()` routine. Zero
  experimental uncertainty freezes those draws, but significance selections
  still use the experimental values (including ties and zeros).
- **Network parametric (ABFE):** Use the original RBFE network in `input_file`
  and a separate `experimental_file`. Draw independent Gaussian errors for
  each edge and apply one fixed weighted fit to each draw. Draw each
  experimental ligand once per round, use the same draw for alignment and
  scoring, and hold metric eligibility fixed at the original values. See the
  preceding section for the input schemas and alignment details.

The `Estimate` column uses the original input under each method.
`Bootstrap SD` is the sample standard deviation across finite round values;
`Valid rounds` counts rounds where that metric was defined. If fewer than two
rounds have finite values, the SD is `nan`.

With replacement, uncertainty columns do not perturb energies; they still
determine significant pairs for `taux` and `taurx` and contribute to RBFE cycle
uncertainties. For raw RBFE data, cycle closure uses the original input values
and uncertainties. `random_seed` reproduces the same draws; set it to `null`
for a random seed.

### What the bootstrap SD describes

The methods vary different things, so their SDs answer different questions.

`replacement` resamples whole CSV rows and keeps the values on each row paired.
A row is one ligand for direct ABFE input and one directed edge for RBFE input.
Its SD describes how much a metric would vary across new datasets of the same
size only if the rows are representative and effectively independent sampling
units. RBFE edges that share ligands, or ligand values that come from one fitted
network, can violate that assumption.

`parametric` and `network_parametric` keep every row and redraw the calculated
and experimental energies from the stated uncertainties. Their SD describes how
much a metric would change if the same ligands were recalculated and remeasured
with those uncertainties, given the observed values. It does not include
systematic error, error in the supplied uncertainties, or variation from a
different set of ligands.

Comparing the SDs of different methods shows which resampling procedure
produces more spread for the observed data. The ratio does not identify a
physical source of variation: measurement noise alone makes residuals differ
between ligands, so `replacement` gives a nonzero SD even when every ligand has
the same true error. The SDs are not interchangeable estimates of one
uncertainty, so do not report one in place of another.

The four-ligand network in `examples/rbfe_to_abfe` shows the size of the
difference. The `network_parametric` column comes from
`network_parametric.yaml` with `R` also enabled. The `replacement` column
comes from the same reconstructed ligand values (`calculated_abfe.csv`, zero
experimental uncertainty) run as direct ABFE input, so it resamples ligand rows
and does not refit the network or redo the mean alignment in each round. Both
use 1,000 rounds and seed 2026.

| Metric | Estimate | `network_parametric` SD | `replacement` SD |
|---|---:|---:|---:|
| MAD (kJ/mol) | 0.032 | 0.063 | 0.012 |
| RMSD (kJ/mol) | 0.040 | 0.072 | 0.012 |
| R | 0.9999 | 0.0045 | 0.0001 (985 valid rounds) |

`R` is undefined in replacement rounds that draw the same ligand four times,
which is why only 985 of its 1,000 rounds are valid. With four ligands there
are only 35 distinct replacement samples, so these SD ratios describe this
example only and should not be generalized.

The parametric methods raise the expected error magnitudes. Each round adds
zero-mean noise `e` to the residuals `d`. For each row (a ligand, or an edge
for direct RBFE input) `E|d + e| >= |d|` (Jensen's inequality), so the expected
`MAD` over repeated draws is at least the estimate. For the residual vector
`E||d + e|| >= ||d||`, so the expected `RMSD` is also at least the estimate.
These results concern the expected value over repeated draws. The mean of a
finite number of rounds can still fall below the estimate, especially with few
rounds or uncertainties that are small compared with the residuals. They do not
say what fraction of rounds lies above the estimate, and with zero
uncertainties nothing changes. In 20,000 `network_parametric` rounds of the
example, the mean `MAD` is 0.140 kJ/mol against an estimate of 0.032 kJ/mol,
and the mean `RMSD` is 0.162 kJ/mol against 0.040 kJ/mol. Fewer than 2% of
rounds fall below the estimate.

Correlation metrics have no general direction: depending on the data, noise
can raise or lower the mean `R`. In this example it lowers it. The `R` estimate
is 0.99989, the mean over the same rounds is 0.9960, and about 97% of rounds
fall below the estimate.

Name the method and the number of rounds next to any reported SD, for example
"MAD 0.032 kJ/mol (`network_parametric` bootstrap SD 0.063, 1,000 rounds)".
Avoid writing "MAD = 0.03 ± 0.06 kJ/mol". That form implies a symmetric
interval around the estimate, which the skewed parametric distributions in
this example do not support.

## Metric recommendations

### Direct ABFE comparisons

For independently calculated ABFE values, use `MAD` and `RMSD` to summarize
error magnitude, `MSD` for signed bias, and `R` and `rho` for linear and rank
association.

### Raw directed RBFE edges

For RBFE edges, the default template uses `MAD`, `RMSD`, `taurx`, and `r22`,
matching this project's established practice. All four are invariant to
reversing any edge, which negates both its calculated and experimental
values. Use `MAD` and `RMSD` as the main accuracy measures.

| Metric class | Metrics | Orientation behavior |
|---|---|---|
| Recommended accuracy | `MAD`, `RMSD` | Invariant |
| Preferred legacy RBFE | `taurx`, `r22` | Invariant |
| Optional project extension | `rho2` | Invariant |
| Other invariant summaries | `MQ`, `Q`, `AbsMed`, `taur`, `slope2`, `max` | Invariant |
| Direction-sensitive on raw edges | `MADtr`, `r2`, `PI`, `MSD`, `Median`, `slope`, `inter`, `multi`, `tau`, `taux`, `regMAD`, `ROCar`, `R`, `rho` | Depends on chosen edge directions |

Hahn et al. show that ordinary correlation values for an RBFE edge set can be
changed simply by reversing edge definitions and recommend accuracy measures
such as RMSE and MUE instead
([Living Journal of Computational Molecular Science, 2022](https://pubmed.ncbi.nlm.nih.gov/36382113/)).

### `rho2`: origin-symmetric Spearman correlation

There is no widely accepted standard orientation-independent Spearman
coefficient for RBFE edges. This repository therefore provides a clearly
labelled custom extension:

1. Start with every pair `(calculated_i, experimental_i)`.
2. Add `(-calculated_i, -experimental_i)`.
3. Calculate ordinary Spearman correlation on the doubled data.

Reversing one stored edge only swaps its two mirrored points, leaving the
doubled dataset—and therefore `rho2`—unchanged. Unlike Spearman correlation of
absolute magnitudes, `rho2` retains whether the calculated and experimental
signs agree. Because it is not a standard statistic, publications should state
this definition explicitly rather than calling it ordinary Spearman `rho`.

### Reconstructed ligand values from an RBFE network

Use Spearman `rho` for ranking and Pearson `R` for linear association. The common shift
is chosen to match the experimental mean, so `MSD` is zero by construction
and does not validate the absolute energy offset. `MAD` and `RMSD` describe
errors after this alignment. Use `network_parametric` when bootstrap errors
should propagate RBFE edge uncertainties through the network fit and retain
the resulting correlations between ligand values. See
[network parametric sampling](#fit-an-rbfe-network-for-abfe-statistics).

## Metric definitions

Let `c_i` be calculated values, `e_i` experimental values, and
`d_i = c_i - e_i`.

| Name | Definition and interpretation |
|---|---|
| `MAD` | Mean `abs(d_i)`; often called MAE or MUE elsewhere. |
| `RMSD` | Square root of mean `d_i^2`; often called RMSE. |
| `MSD` | Mean signed error, mean `d_i`. |
| `max` | Maximum `abs(d_i)`. |
| `R` | Standard Pearson correlation. |
| `rho` | Standard Spearman correlation using average ranks for ties. |
| `rho2` | Spearman correlation after adding sign-negated data; custom orientation-independent extension. |
| `r2` | Legacy signed `R * abs(R)`, not conventional non-negative `R^2`. |
| `r22` | Legacy `r2` after adding sign-negated data. |
| `taur` | Legacy sign-agreement score over non-zero experimental RBFEs. |
| `taurx` | `taur` restricted to edges significant relative to both supplied uncertainties. |
| `tau` | Legacy ordering score; experimental ties are omitted and calculated ties count as discordant. It is not Kendall tau-b. |
| `taux` | Legacy `tau` restricted to significant pairs. |
| `MADtr` | MAD after subtracting the mean signed error. |
| `Median` | Lower median of signed errors for an even-sized sample. |
| `AbsMed` | Lower median of absolute prediction errors; not median absolute deviation about a sample median. |
| `PI` | Legacy pair-ordering index weighted by experimental separation. |
| `MQ` | Mean calculated-to-experimental quotient. |
| `Q` | Sum of squared errors divided by sum of squared experimental values. |
| `slope`, `inter` | Regression of calculated values on experimental values. |
| `multi` | Legacy slope multiplied by the mean experimental value. |
| `slope2` | Regression slope after adding sign-negated data. |
| `regMAD` | MAD around the regression of experimental on calculated values. |
| `ROCar` | Compatibility-only 21-threshold legacy ROC quantity. Do not use it for continuous ABFE/RBFE energies. |

`tau`, `taux`, `taur`, and `taurx` return `nan` when no eligible comparisons
exist. A `taux` pair is significant when both its calculated and its
experimental difference exceed `significance_multiplier` times the combined
uncertainty. The comparison is strict, but a margin over the cutoff that lies
within float64 roundoff counts as on the cutoff: the difference must exceed
the cutoff by more than 4 x machine epsilon x (|x_i| + |x_j| + cutoff), about
3e-14 for energies near 30. A pair exactly at the cutoff is therefore excluded
even when float64 subtraction rounds it slightly above (for example,
-38.355 - -40 gives 1.6450000000000031), and a pair above the cutoff by any
real margin counts. Other mathematically undefined values, such as correlation with a
constant vector, also appear as `nan` without stopping the remaining metrics.

## RBFE cycle analysis

With `analysis_type: rbfe` and `cycle_analysis: true`, the program enumerates
unique simple cycles containing at least three ligands. Traversing a stored edge
forward adds its value; traversing it backward subtracts it. With independent
edge uncertainties, the cycle uncertainty is

```text
sqrt(sigma_1^2 + sigma_2^2 + ...)
```

Cycle enumeration can become expensive in dense networks because the number of
simple cycles may grow exponentially.
