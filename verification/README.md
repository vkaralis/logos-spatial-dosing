# Model and verification guide

## Equations and parameters

Tissue position x ranges from 0 to π, the period is π, and diffusing states have zero normal derivative at both ends. The angle y = 2t runs over one full circle. Brackets denote the mean over tissue and time. The average dose rate over either variable is 8 at each point of the other variable. The examples use 0 ≤ u ≤ 16 and 0.1 ≤ c ≤ 1.9.

The concentration c, its deviation ξ and the retained sensitivity a satisfy

$$
c_t-0.1c_{xx}+8c=u,\qquad \xi=c-1,
$$

$$
a_t-Da_{xx}=r_L(c)(1-a)-d(c)a,\qquad d(c)=0.7+0.2\xi,
$$

$$
r_L(c)=1-d(c)+Lh(c),\qquad h(c)=W(c)-W(1),\qquad W(c)=[1+(c/\chi)^n]^{-1}.
$$

The reference values are χ = 0.18 and n = 8. The local effect and mean effect are

$$
f(x,c)=1+(0.6+0.15\cos x)\xi-\kappa\xi^2,\qquad J=\langle af\rangle,\qquad \kappa=0.20.
$$

The injury state Z and its maximum satisfy

$$
Z_t-Z_{xx}=\rho\left(\frac{2c}{1+c}-\frac{2Z}{1+c^2}\right),\qquad T_{\rho}=\max_{x,t}Z.
$$

At uniform dosing u = 8, the solution is c = 1, a = 0.3 and Z = 1. Gain is G = J − 0.3. We compare mean effect by 100 G / 0.3 and peak reduction by 100(1 − T). The [input guide](../data/README.md) defines the four main schedules and two additional comparators.

## Quick calculation

1. [Grid evaluation](check_independent.py) uses a spatially even extension and double-precision real Fourier transforms on 256² and 512² grids. The initial states are a = 0.3 and Z = 1. Both grids use the same fixed iteration counts.
2. [Field checks](check_fields.py) reload the 512² arrays. Full complex NumPy transforms evaluate the unshifted differential equations, using the physical time multiplier 2ik. The checks also compare spatial symmetry, both marginals, response values, means and maxima. The residual limits of 10⁻⁹ for concentration and injury and 10⁻⁶ for sensitivity are regression tolerances on these nodes. Continuous enclosures use the separate residual and interpolation estimates below.

| State | Right-hand side at the preceding iterate | Divisor for mode (m,k) | Steps |
| --- | --- | --- | ---: |
| a | 0.3 − 0.2ξ + Lh + (L/2 − Lh)a | 1 + L/2 + Dm² + 2ik | 25 |
| Z | ρ [2c/(1+c) + (1.25 − 2/(1+c²))Z] | 1.25ρ + m² + 2ik | 33 |

Both grids use D = 2. The product patterns u₁ and u₃ use L = 0.5 and ρ = 0.35. The Fourier schedules u_S and u_F use L = 0.26 and both ρ = 0.01 and 0.35. At each resolution the code checks J and the nodal maxima against reference intervals. The largest absolute difference between grids must be below 4 × 10⁻⁹ for J and 7 × 10⁻⁶ for T.

## Full calculation

The full run adds nine checks. The driver validates input hashes, limits numerical libraries to one thread where supported, enables assertions in child processes and records each check's output. Temporary directories hold intermediate states, signed trial polynomials and the compiled kernel.

| Check | Calculation |
| --- | --- |
| [Lower bounds](check_bounds.py) | Checks 9,000 and 18,000 cells, the full-class lower endpoint 0.0842 and rounded residual estimates. |
| [Single frequency](check_single.py) | Uses rational and integer arithmetic for 219 amplitude cells, 4,096 angular intervals, heat-kernel estimates and the final loss bound. |
| [Fixed crossing](check_fixed_crossing.py) | Recomputes four gain enclosures for u_F and checks opposite signs at L = 0.1972 and 0.1977. |
| [Outcomes](verify_outcomes.py) | Reconstructs sensitivity and injury, checks twelve outward-rounded intervals, and compares 512² and 1024² diagnostics. |
| [Frequency pairs](check_pair_bounds.py) | Checks rational inequalities and the count of candidate frequency pairs. |
| [Spatial injury](check_spatial_injury.py) | Verifies the two product schedules by integer convolution and a 1024² peak grid. |
| [Sensitivity](check_sensitivity.py) | Checks ten percentage estimates on each of two grids and the exact inequalities for a change in curvature. |
| [Peak rounding](check_peak_rounding.py) | Constructs two u_S trials at ρ = 0.35 with different Fourier transforms and verifies the common enclosure. |
| [Regimen comparisons](check_comparisons.py) | Computes the covariance contribution, recovery strengths and recovery laws, fixed crossings and the two-profile comparisons. |

### Continuous bounds and diagnostics

- [check_grid.py](check_grid.py) generates sensitivity trials on 1024² grids for product schedules and 2048² grids for the supplied Fourier designs. It uses 22 iterations when L ≤ 0.7 and floor(24(1 + L)) otherwise. [kernel.cpp](kernel.cpp) evaluates rounded Fourier polynomials and residuals using fixed-point arithmetic and 128-bit intermediate products. The product schedules attain the concentration limits by construction.
- [propose.py](propose.py) generates injury trials for u_S and u_F. [verify_peaks.py](verify_peaks.py) checks their residuals and interpolation corrections using integer and rational arithmetic. For u_F at ρ = 0.01, the stored rounded residual gives an upper estimate of 4278 in units of 10⁻⁹. Using the full residual can give 4277. Both give the same displayed outcome interval.
- [diagnose_table.py](diagnose_table.py) separately solves for the inactive fraction and injury. A maximum over grid nodes is an estimate of the continuous maximum. The enclosures account for the spaces between nodes.
- [figures.py](../figures.py) uses the computed fields to draw histories and the dosing regimen. The threshold plot combines crossing endpoints with full-class and single-frequency inequalities. The profile plot uses interval centers rounded to three decimal places and conservative endpoints for its lower bound.

For dimensions m = 1, 2, 3 and a common small scale η, the analytical orders file lists the exponents of η for the threshold shift m/[2(m+1)], spatial cap −1/2 and temporal cap −m/(m+1). The code evaluates these expressions as exact fractions. It does not estimate exponents by fitting simulation data or prove the underlying asymptotic statements.

### Reference data

[targets.json](../reference/targets.json) stores decimal intervals as strings to preserve their precision. The injury residual rows hold the regimen, 100ρ, two grid sizes, two degrees, scaled nodal peak, residual bound, state error and interpolation correction. The sensitivity rows give the reference, κ = 0.21, χ = 0.162, and moving averages of 1/16 and 1/12 of the period.

The [input checks](inputs.py) verify the SHA-256 digests of the three coefficient files and the reference targets. The [output checks](outputs.py) require the expected tables, row counts, field archives and figure files for the selected mode. A failed numerical check stops the driver and leaves diagnostic output in the run's `logs/` directory. Floating-point trial coefficients can vary slightly across platforms. The same bounds must hold for every accepted trial.
