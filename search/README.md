# Candidate search

The two heuristic searches start from the [fixed inputs](../data/README.md). Their proposals stay separate from the coefficients used for [verification](../verification/README.md).

## Running the searches

From the package root, with the dependencies in `requirements.txt`, run

    python reproduce.py --search

The driver copies the three coefficient files into a temporary directory and checks their SHA-256 digests against the input manifest. It runs each script in a temporary directory. The CSV proposals and the two console logs are written to `results/search/`. Running the driver again replaces these exploratory outputs. The driver leaves the coefficient tables and reference logs intact.

| Regimen | Script | Initial data | Comparison file | Proposed output |
| --- | --- | --- | --- | --- |
| u_F | [search.py](search.py) | first.txt, from u_even | trial.csv | proposal.csv |
| u_S | [search_three.py](search_three.py) | trial.csv, from the fixed u_F | three.csv | proposal_three.csv |

Each script has one deterministic initialization and five successive calls to SciPy's L-BFGS-B solver. There are no random restarts. The scripts specify one invocation of each search.

## Variables and initial values

The variables are the real and imaginary parts of the positive-index Fourier coefficients of $(u-8)/8$. A rate coefficient in this normalization gives a concentration deviation coefficient on multiplication by $8/(8+0.1m^2+2\mathrm{i}k)$. The spatial expansion is even, and time is measured by $y=2t$. Both marginal constraints follow from omitting the zero modes.

- For $u_F$, use the two matrices for $u_{\rm even}$ to form $10^{-6}(C_{mk}-\mathrm{i}S_{mk})/4$ at indices $(2m,k)$ for $1\le m,k\le10$. Fill the remaining entries of the $40\times22$ concentration array with zeros and convert to rate coefficients.
- For $u_S$, take the reference concentration coefficients $10^{-10}(A_{mk}^{(F)}+\mathrm{i}B_{mk}^{(F)})$ of the fixed $u_F$ for $m\le20$ and $k\in\{1,2,4\}$. Convert to rate coefficients and keep excluded modes at zero. This step always uses the fixed $u_F$, even if the first script has just generated a new proposal.

## Grid objective and stage parameters

With $D=2$, $\xi=c-1$ and $[v]_+=\max(v,0)$, the objective at a stage is

$$
-\widehat G + \gamma\left\langle
\left[\frac{|u-8|}{8}-(1-\delta)\right]_+^2
+\left[|\xi|-0.9(1-\delta)\right]_+^2
\right\rangle_h,
\qquad \widehat G=\langle af\rangle_h-0.3.
$$

The average uses trapezoidal weights on $x_j=j\pi/n_x$ for $0\le j\le n_x$ and equal weights on $y_l=2\pi l/n_t$ for $0\le l<n_t$. The factor $\gamma$ weights the penalties. The margin $\delta$ tightens the two bounds. Peak injury is assessed separately. Each stage passes its final coefficient vector to the next stage. The forward and adjoint iterations start at 0.3 and 1, respectively, in each stage and reuse the previous states between evaluations within the stage. The gradient is approximate.

| Regimen | Stage | n_x | n_t | L | γ | δ | Steps per state per evaluation | Iteration cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| u_F | 1 | 90 | 120 | 0.30 | 1 | 0 | 4 | 360 |
| u_F | 2 | 96 | 144 | 0.21 | 6 | 0 | 4 | 380 |
| u_F | 3 | 120 | 192 | 0.21 | 50 | 0.0001 | 4 | 510 |
| u_F | 4 | 180 | 256 | 0.21 | 100 | 0.0004 | 3 | 420 |
| u_F | 5 | 240 | 360 | 0.21 | 450 | 0.0006 | 3 | 350 |
| u_S | 1 | 60 | 80 | 0.33 | 2 | 0 | 4 | 270 |
| u_S | 2 | 60 | 96 | 0.275 | 10 | 0 | 4 | 300 |
| u_S | 3 | 80 | 120 | 0.26 | 40 | 0.0001 | 4 | 340 |
| u_S | 4 | 100 | 144 | 0.26 | 200 | 0.0001 | 4 | 400 |
| u_S | 5 | 140 | 192 | 0.26 | 900 | 0.00025 | 4 | 450 |

Each call uses `maxcor=14`, relative objective decrease tolerance `ftol=1e-14`, projected gradient infinity norm tolerance `gtol=1e-9` and the stated `maxiter`. Either tolerance can stop the solver early. Reaching the iteration cap does not imply convergence. The search updates are separate from the 25 and 33 iterations used in the independent grid evaluation.

## Rescaling, rounding and interpretation

On the final sampling grid the scripts multiply the candidate deviation coefficients by the smaller of the two ratios $b_u/\max|u-8|$ and $b_c/\max|c-1|$. They then multiply the positive-index concentration coefficients by $10^{10}$ and round the real and imaginary parts to integers.

| Regimen | Final grid including spatial endpoints | b_u | b_c |
| --- | --- | ---: | ---: |
| u_F | 1025 × 2048 | 7.978 | 0.8975 |
| u_S | 401 × 640 | 7.99 | 0.8988 |

The printed intermediate diagnostics for $u_F$ use a separate grid and rescaling. They do not feed into later stages. Sampled margins alone cannot certify feasibility between grid points.

The final identity tests compare new proposals against the fixed arrays. A result of `False` means that the search produced different coefficients. Such a proposal needs its own feasibility and performance checks. To verify the fixed schedules, use `python reproduce.py` from the package root.
