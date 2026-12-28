# Surrogate-Assisted Reliability Analysis of Circular Tunnels

A pure Python (`NumPy`, `SciPy`, `scikit-learn`) computational replication and Exploratory Data Analysis extension of **Verma et al. (2022)**, *"Reliability analysis of circular tunnel in Mohr–Coulomb and Generalized Hoek–Brown rock masses using machine learning and stochastic response surface methods."*

## Overview

Evaluating rare tunnel failure probabilities ($P_f \sim 10^{-5}$) via direct Monte Carlo simulation on nonlinear Finite Element Models requires up to $10^6$ runs. This pipeline replaces high-cost mechanical evaluations with polynomial chaos and machine learning surrogates trained on $128\text{–}700$ correlated Latin Hypercube samples—achieving a **$1,000\times\text{–}1,600\times$ reduction** in physics evaluations while maintaining $R^2 > 0.999$.

## Implemented Pipeline

1. **Module 1 — Correlated Sampling (`CorrelatedLHS`):** Stratified Latin Hypercube Sampling (`scipy.stats.qmc`) coupled with a Gaussian Copula and Cholesky decomposition ($\mathbf{R} = \mathbf{L}\mathbf{L}^T$) to enforce $\rho_{\phi, c} = -0.50$ across Normal and Lognormal marginals.
2. **Module 2 — Physics Engine (`DuncanFamaEngine`):** Vectorized closed-form Duncan–Fama (1993) elastoplastic convergence–confinement solver evaluating dual limit states:
   * **Plastic Zone Limit:** $G_1(\mathbf{x}) = 2.00 - R_{PL}/a_0$
   * **Wall Convergence Limit:** $G_2(\mathbf{x}) = 0.02 - u_r/a_0$
3. **Module 3 — CSRSM Surrogate (`CSRSMSurrogate`):** 3rd-order Probabilists' Hermite Polynomial Chaos Expansion (35 basis functions) fitted via OLS over a $5^4 = 625$-point Hermite root collocation grid.
4. **Module 4 — ML Surrogates (`MARSSurrogate`, `MGGPSurrogate`):**
   * **MARS:** Piecewise-linear hinge basis (`SplineTransformer`) + cubic interactions + Generalized Cross-Validation (`RidgeCV`), zero external dependencies (no `py-earth`).
   * **MGGP:** 8-gene nonlinear symbolic tree selection via Forward Orthogonal Least Squares.
5. **Module 5 — Robustness & Tail Sensitivity:** 50-dataset Gaussian white noise stress test ($p = 0.01$) and Normal vs. Lognormal reliability comparison across support pressures.
6. **Exploratory Data Analysis (EDA):** Correlation heatmap verifying Cholesky orthogonality and physical decoupling ($\rho_{G_1, E_{\text{mass}}} \approx 0$), plus KDE safe/failed boundary mapping.

## Benchmark Verification (Table 3 — Mohr–Coulomb)

Failure probabilities $P_f\ (\%)$ for $G_1$ (Plastic Zone) / $G_2$ (Convergence):

| Support Pressure $p_i$ (MPa) | MCS Runs ($N$) | Lu & Low (2011) | Direct LHS-MCS (Ours) | CSRSM (Ours) | MARS (Ours) | MGGP (Ours) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.0** | $10^4$ | 99.51 / 99.49 | **99.55 / 99.49** | **99.56 / 99.63** | **99.53 / 99.45** | **99.60 / 99.96** |
| **0.4** | $10^5$ | 4.544 / 3.942 | **4.513 / 3.966** | **4.576 / 4.106** | **4.546 / 4.027** | **4.312 / 3.288** |
| **0.8** | $10^6$ | 0.007 / 0.008 | **0.0074 / 0.0053** | **0.0067 / 0.0042** | **0.0053 / 0.0024** | **0.0013 / 0.0001** |

* **CSRSM Accuracy:** $R^2 \in [0.9995, 1.0000]$ using 625 collocation evaluations.
* **MARS Accuracy:** $R^2 \in [0.9994, 1.0000]$ across Table 6 optimum sample sizes ($128\text{–}1,024$).
* **MGGP Accuracy (Table 5, $G_2$ at $p_i = 0.4$ MPa):** Train $R^2 = 0.9764$ ($\text{RMSE} = 0.000444$), Test $R^2 = 0.9732$ ($\text{RMSE} = 0.000482$).

## Key Visuals

### Correlation Structure & Failure Boundary (EDA)
![EDA Correlation and Failure Boundary](figures/eda_correlation_boundary.png)

### MARS Sample-Size Convergence (Fig. 13)
![MARS Convergence](figures/fig13_mars_convergence.png)

## Quickstart

```bash
git clone [https://github.com/drdrunkistein/tunnel-reliability-surrogates.git](https://github.com/drdrunkistein/tunnel-reliability-surrogates.git)
cd tunnel-reliability-surrogates
pip install -r requirements.txt
jupyter notebook notebooks/tunnel_reliability.ipynb
```

## References

* Verma, M., et al. (2022). *Reliability analysis of circular tunnels using surrogate modeling approaches.*
* Duncan-Fama, M. E. (1993). *Numerical modelling of yield zones in weak rock.* Comprehensive Rock Engineering, Vol. 2, pp. 49–75.
* Lu, Q., & Low, B. K. (2011). *Probabilistic analysis of underground rock excavations using response surface method and SORM.* Computers and Geotechnics, 38(8), 1008–1021.