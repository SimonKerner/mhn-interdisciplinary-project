### A. Exact genotypes, network known

| kappa | pairs | reps | mean | median | bias | RMSE | RMSE % | coverage % | new events seen | P(reject kappa = 0) % |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 15 | 300 | 0.052 | 0.049 | 0.0021 | 0.0272 | 54 | 93.3 | 4.0 | 96.7 |
| 0.05 | 50 | 300 | 0.050 | 0.051 | 0.0001 | 0.0134 | 27 | 95.0 | 13.3 | 100.0 |
| 0.05 | 150 | 300 | 0.050 | 0.050 | 0.0004 | 0.0082 | 16 | 93.7 | 39.9 | 100.0 |
| 0.1 | 15 | 300 | 0.107 | 0.106 | 0.0074 | 0.0405 | 40 | 93.7 | 8.1 | 100.0 |
| 0.1 | 50 | 300 | 0.100 | 0.099 | -0.0002 | 0.0185 | 19 | 97.0 | 25.4 | 100.0 |
| 0.1 | 150 | 300 | 0.100 | 0.100 | -0.0003 | 0.0116 | 12 | 93.7 | 76.5 | 100.0 |
| 0.25 | 15 | 300 | 0.249 | 0.242 | -0.0011 | 0.0599 | 24 | 96.3 | 17.5 | 100.0 |
| 0.25 | 50 | 300 | 0.249 | 0.251 | -0.0006 | 0.0331 | 13 | 95.7 | 58.5 | 100.0 |
| 0.25 | 150 | 300 | 0.251 | 0.252 | 0.0011 | 0.0190 | 8 | 95.0 | 176.5 | 100.0 |

### B. Misclassified second genotype (15 % FN, 0.5 % FP)

| pairs | reps | sampled | estimator | mean | median | bias | RMSE | RMSE % | coverage % |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 300 | 50.0 | modelled | 0.099 | 0.097 | -0.0010 | 0.0233 | 23 | 94.3 |
| 50 | 300 | 50.0 | naive | 0.091 | 0.089 | -0.0091 | 0.0215 | 22 | 91.3 |
| 150 | 300 | 150.0 | modelled | 0.099 | 0.098 | -0.0008 | 0.0125 | 13 | 96.0 |
| 150 | 300 | 150.0 | naive | 0.091 | 0.090 | -0.0089 | 0.0137 | 14 | 88.3 |

- 50 pairs: the likelihood-ratio test of kappa = 0 (modelled errors) rejects in 100.0 % of replicates.
- 150 pairs: the likelihood-ratio test of kappa = 0 (modelled errors) rejects in 100.0 % of replicates.

### C. Death before the second sample

| death_scale | beta_scale | reps | sampled | estimator | mean | median | bias | RMSE | RMSE % | coverage % |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 200 | 137.6 | modelled | 0.099 | 0.099 | -0.0009 | 0.0118 | 12 | 96.0 |
| 1 | 1 | 200 | 137.6 | naive | 0.098 | 0.098 | -0.0017 | 0.0117 | 12 | 96.0 |
| 10 | 3 | 200 | 38.8 | modelled | 0.102 | 0.098 | 0.0020 | 0.0261 | 26 | 95.5 |
| 10 | 3 | 200 | 38.8 | naive | 0.078 | 0.076 | -0.0219 | 0.0295 | 30 | 84.5 |

### D. Biopsy timing triggered by the genotype

| rho | reps | sampled | estimator | mean | median | bias | RMSE | RMSE % | coverage % |
|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 150 | 107.3 | modelled | 0.100 | 0.101 | -0.0003 | 0.0135 | 14 | 94.7 |
| 0.8 | 150 | 107.3 | naive | 0.107 | 0.107 | 0.0074 | 0.0163 | 16 | 91.3 |
| 3 | 150 | 133.2 | modelled | 0.101 | 0.102 | 0.0009 | 0.0139 | 14 | 94.7 |
| 3 | 150 | 133.2 | naive | 0.117 | 0.119 | 0.0174 | 0.0238 | 24 | 78.0 |

- rho = 0.8: estimated rho has mean 0.834 (SD 0.356); sampled within 3 years: 107.3 of 150.
- rho = 3: estimated rho has mean 3.050 (SD 0.334); sampled within 3 years: 133.2 of 150.

### E. Ten event-specific speeds from 150 pairs (truth: all 0.1)

| event | mean | median | SD | coverage % |
|---|---|---|---|---|
| TP53_mut | 0.104 | 0.101 | 0.027 | 95.0 |
| KRAS_mut | 0.097 | 0.092 | 0.035 | 92.0 |
| KEAP1_mut | 0.099 | 0.100 | 0.032 | 98.0 |
| CDKN2A_del | 0.103 | 0.101 | 0.036 | 95.0 |
| STK11_mut | 0.111 | 0.104 | 0.040 | 94.0 |
| NKX2-1_amp | 0.090 | 0.091 | 0.034 | 99.0 |
| TERT_amp | 0.106 | 0.100 | 0.040 | 95.0 |
| EGFR_mut | 0.099 | 0.090 | 0.044 | 96.0 |
| NF1_mut | 0.097 | 0.099 | 0.043 | 97.0 |
| SMARCA4_mut | 0.107 | 0.104 | 0.048 | 94.0 |

### F. Network estimated from 2,000 tumours; which gauge moves at speed kappa?

| truth | reps | estimator | mean kappa | new events in 1 y (truth) | mean abs. error | LR test rejects this gauge % |
|---|---|---|---|---|---|---|
| cmhn | 40 | kappa only, omhn gauge | 0.041 | 0.157 (0.167) | 0.098 | 85.0 |
| cmhn | 40 | kappa only, cmhn gauge | 0.097 | 0.162 (0.167) | 0.032 | 12.5 |
| cmhn | 40 | kappa and delta | 0.104 | 0.166 (0.167) | 0.070 | |
| omhn | 40 | kappa only, omhn gauge | 0.110 | 0.407 (0.417) | 0.059 | 12.5 |
| omhn | 40 | kappa only, cmhn gauge | 0.269 | 0.387 (0.417) | 0.222 | 100.0 |
| omhn | 40 | kappa and delta | 0.108 | 0.413 (0.417) | 0.121 | |
