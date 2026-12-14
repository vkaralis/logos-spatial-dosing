# Changelog

## [0.5.2] - 2026-12-14

- Distinguished software authorship from the contribution to the study. Updated the software citation and Python package details.
- Removed embedded software and creator information from the preview and disabled automatic attribution and timestamps in figure exports.

## [0.5.1] - 2026-12-14

### Fixed

- Failed input or compiler checks now invalidate the previous report and completion record. A rerun uses a fresh directory for calculations, so old files cannot complete an incomplete run.
- The Python source distribution includes the dependency list, version file, workflow, citation, documentation, preview and topic helper used by the repository.

### Added

- SHA-256 verification of the reference targets, output checks for all three run modes, and file digests and a UTC completion time in `run.json`.
- Links to the four field archives in each simulation report and a GitHub Actions check of the installed command.

The equations, parameters, fixed coefficients and numerical tolerances are unchanged.

## [0.5.0] - 2026-12-14

### Added

- Full and quick runs of the spatial dosing model with fixed, checksum-verified Fourier inputs.
- Separate five-stage searches for three-frequency and 22-frequency regimens.
- Numerical interval checks, an independent Fourier evaluation of the field equations, and exact rational exponents for dimensions one through three.
- CSV results, NumPy field archives, four plots in PDF and PNG, a Markdown report and machine-readable run metadata.
- GitHub Actions for automated checks and downloadable results.
- Python package metadata, a command-line entry point, software citation information and project topics.

### Reproducibility

- CPython 3.12.x is the supported interpreter series. The reproducible environment pins both direct and indirect dependencies.
- The full run uses a C++17 compiler with 128-bit integer support. The quick and search modes require only the Python environment.

### License

- The MIT License covers the code, documentation and included numerical data.
