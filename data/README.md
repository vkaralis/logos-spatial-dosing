# Input data and model fields

The three files contain the signed integers defining the comparison regimens. The driver validates every file against the SHA-256 digests in [inputs.py](../verification/inputs.py). The [MIT License](../LICENSE) applies to these data. Files have no headers. Preserve LF line endings and the final newline.

| Input | Regimen | Ordering |
| --- | --- | --- |
| [three.csv](three.csv) | u_S | 60 rows of A,B. Spatial m = 1,…,20, then k = 1, 2, 4 within each m |
| [trial.csv](trial.csv) | u_F | 880 rows of A,B. Spatial m = 1,…,40, then k = 1,…,22 within each m |
| [first.txt](first.txt) | u_even | Two space-separated 10 × 10 matrices. Cosine C above sine S. Rows index m and columns index k |

## Reconstruction

Space is extended evenly from [0, π]. The period in time is π. With y = 2t, the concentration is c = 1 + ξ. For u_S and u_F sum over the indices in the table above.

$$
\xi(x,t)=4\cdot10^{-10}\sum_{m,k}\cos(mx)\,[A_{mk}\cos(ky)-B_{mk}\sin(ky)].
$$

For u_even the spatial frequencies are 2m. This comparator uses a **positive** sine term.

$$
\xi_{\mathrm{even}}(x,t)=10^{-6}\sum_{m,k=1}^{10}\cos(2mx)\,[C_{mk}\cos(ky)+S_{mk}\sin(ky)].
$$

For u₁, u₂ and u₃ use ξ = −0.9 P(cos(jx)) P(cos(y)), where P(v) = (3v − v³)/2. The corresponding rate is u = 8 + (∂ₜ − 0.1 ∂ₓₓ + 8) ξ. All nonconstant terms have nonzero indices on both axes, preserving both dose equalities.

## Inspect a computed field

After a full run, execute the following Python from the project root.

```python
import numpy as np

with np.load("results/full/fields/u_F.npz", allow_pickle=False) as data:
    print("Mean effect", np.mean(data["a"] * data["f"]))
    print("Nodal peak at rho = 0.35", np.max(data["Z_35"]))
    print("Maximum rate marginal error", np.max(np.abs(data["u"].mean(axis=1) - 8)))
    tissue = data["x"] <= np.pi
    concentration = data["c"][tissue, :]
    print(concentration.shape)  # (257, 512)
```

The four files `u_1.npz`, `u_3.npz`, `u_S.npz` and `u_F.npz` store the 512 × 512 grid evaluations. Arrays use space on axis 0 and time on axis 1. The vector `x` runs over [0, 2π) including the reflected half. The vector `t` runs over [0, π). The mean over the entire reflected array supplies the correct spatial quadrature. On the physical half alone, half-weight both spatial endpoints.

| Key | Quantity |
| --- | --- |
| `D`, `L` | Sensitivity diffusivity and recovery strength |
| `c`, `u` | Concentration and dose rate |
| `a`, `f` | Retained sensitivity and effect at full sensitivity. The local effect is a × f |
| `Z_35` | Injury at ρ = 0.35 for all four schedules |
| `Z_01` | Injury at ρ = 0.01 for u_S and u_F |

The CSV files report J = mean(a f), gain G = J − 0.3, change in mean effect 100 G / 0.3, and peak injury T = max Z. The outcome table reports a **reduction** in peak injury, 100(1 − T). A positive reduction means a lower peak. Where the output is an interval, the CSV contains one quoted field with two endpoints.
