# LOGOS · Spatial dosing simulations

**v0.5.2** · CPython 3.12.x · [MIT](LICENSE) · [Changelog](CHANGELOG.md)

LOGOS compares periodic dosing regimens that deliver the same total dose and the same cumulative exposure at every tissue location. It solves a reaction–diffusion model for drug concentration, sensitivity and tissue injury. The outputs quantify mean therapeutic effect and maximum injury over one cycle.

| Role | Name |
| --- | --- |
| Code author | Vangelis D. Karalis |
| Study contributor | Georgia Karali (Department of Mathematics, National and Kapodistrian University of Athens) |

The examples below compare broad and narrow spatial bands at D = 2, L = 0.5 and ρ = 0.35. The black contour marks injury Z = 1. Both schedules use the same distribution of local concentration histories.

![Concentration and tissue injury for broad and narrow spatial bands](reference/histories.png)

## Run on GitHub

1. Open **Actions → Reproduce LOGOS** in a repository where you can run workflows. You can use a fork with Actions enabled.
2. Select **Run workflow**, choose **full**, and start the calculation.
3. After the job succeeds, download **logos-v0.5.2-full** under **Artifacts**. Extract it and open `full/report.md` in a Markdown viewer.

The [workflow](.github/workflows/reproduce.yml) runs the full calculation on pushes to `main`, `master` and version tags. Pull requests trigger the quick calculation. A failed job may include diagnostic logs.

## Run locally

Use **CPython 3.12.x**. The full calculation also needs a C++17 compiler with `__int128`. Use `g++` on Linux, Apple Command Line Tools on macOS, or Ubuntu under WSL on Windows. Set `CXX=clang++` if needed.

Download the source ZIP and extract it, or clone the repository. Open a terminal in the directory containing `reproduce.py` and create a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py
```

A successful full run reports **11 numerical checks**. Open `results/full/report.md`. A full run on Apple Silicon takes about 2–3 minutes. The first run may take longer while Matplotlib prepares its fonts. Computations run offline once the dependencies are installed.

| Command | Calculation | Output under the current directory |
| --- | --- | --- |
| `python reproduce.py` | All checks, fields, tables and four figures | `results/full/` |
| `python reproduce.py --quick` | Independent solution on two grids, field checks and two plots | `results/quick/` |
| `python reproduce.py --search` | Two optional five-stage L-BFGS-B searches | `results/search/` |

Quick and search modes run without a compiler. Add `--output another_directory` to keep a separate run. Use separate output directories for concurrent runs of the same mode. Run `python -m unittest discover -s tests -v` for the unit tests.

For the optional installed command, run `python -m pip install .` in the same environment. You can then use `logos-simulate` from any working directory. Check the installed version with `logos-simulate --version`.

## Check the results

The full run produces 13 CSV tables, four NumPy field archives and four figures in both PNG and PDF. The quick run produces two tables, the same four field archives and two figures in both formats. The search produces two coefficient tables and two solver logs.

The driver checks the output files and records their SHA-256 digests and the completion time in `run.json`. A rerun removes the previous completion record and report for that mode before it checks the inputs. If the run fails, older data files may remain. Only use results with a completed `run.json`. The digests identify files from a specific run. Compare numerical values across platforms using the tolerances in the [verification guide](verification/README.md).

For D = 2 and L = 0.26, the uniform solution has mean effect J = 0.3 and peak injury T = 1. These are four of the six comparisons in `tables/outcomes.csv`.

| Quantity | Three frequencies, u_S | 22 frequencies, u_F |
| --- | ---: | ---: |
| Mean effect J | [0.3007, 0.3008] | [0.3046, 0.3047] |
| Increase in J (%) | [0.25, 0.26] | [1.53, 1.55] |
| T at ρ = 0.01 | [0.8528, 0.8529] | [0.8751, 0.8753] |
| T at ρ = 0.35 | [0.9639, 0.9640] | [0.9944, 0.9946] |

The interval **(0.1972, 0.1977)** brackets the crossing of the fixed u_F alone. At D = 2, without an injury ceiling, the bounds for the full class are **(0.0842, 0.1977)**. The plot combines analytical bounds with sign checks for individual schedules.

### Explore the output

Paths are relative to `results/full/`. Figures are available in PNG and PDF.

| Question | Results |
| --- | --- |
| How does spatial compression change effect and injury? | `figures/histories.png`, `tables/covariance.csv` |
| Where do the fixed schedules cross the uniform reference? | `figures/thresholds.png`, `tables/crossings.csv`, `tables/fixed_crossing.csv` |
| How do local dose rate and concentration differ? | `figures/regimen.png`, `fields/u_F.npz` |
| What changes with recovery strength or recovery law? | `tables/recovery_strength.csv`, `tables/recovery_law.csv` |
| Does knowing the profile change the preferred schedule? | `figures/profiles.png`, `tables/profile.csv`, `tables/profile_comparison.csv` |
| How sensitive are estimates to parameter changes or grid resolution? | `tables/sensitivity_pct.csv`, `tables/diagnostic_grids.csv`, `tables/independent_grids.csv` |
| Do the saved fields satisfy the discrete equations? | `tables/field_residuals.csv` |
| How do the analytical exponents depend on dimension? | `tables/analytical_orders.csv` |

The [model and verification guide](verification/README.md) explains the equations, parameters and numerical error checks. The [data guide](data/README.md) describes the signed coefficients and loading of the fields. Each run records software versions, input hashes and timings in `run.json`. The [reference targets](reference/targets.json) are used for comparison.

The [optional searches](search/README.md) can return different coefficients. A printed identity test of `False` means that the new proposal differs from the fixed integers. The verification runs always use the supplied coefficients.

All quantities are dimensionless model outputs. This software is for mathematical research and provides no clinical dosing recommendations.

## License and citation

The [MIT License](LICENSE) covers the source code, documentation and numerical data distributed with this project, including the Fourier coefficients and reference values. You may reproduce, modify and reuse them under its terms. Software citation metadata are in [CITATION.cff](CITATION.cff).

## Topics

`logos` · `dose-optimization` · `dosing-regimens` · `mathematical-modeling` · `computational-pharmacology` · `model-informed-precision-dosing` · `treatment-optimization` · `drug-safety` · `reaction-diffusion` · `fourier-analysis` · `scientific-computing` · `reproducible-research`

Maintainers can list the keywords with `python tools/topics.py`. To add them to an existing GitHub repository, use `python tools/topics.py --apply OWNER/REPO` with an authenticated GitHub CLI and repository administration access.
