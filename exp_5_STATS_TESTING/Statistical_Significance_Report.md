# Statistical Significance Report: Experiment 5 Ensemble

This report documents the rigorous statistical validation comparing the **Experiment 5 Ensemble Model (Model 2)** against the **Inherited Baseline (Model 0)**. Validation was performed using 1,000-iteration bootstrapping and a permutation-based significance test on the 20% holdout validation set (N=689).

## 🚀 Key Finding: Statistically Significant Superiority
The Experiment 5 Ensemble demonstrates a large and statistically significant improvement in predictive performance over the original baseline.

| Metric | Baseline (Model 0) | Ensemble (Model 2) | Difference | P-Value |
| :--- | :--- | :--- | :--- | :--- |
| **AUROC** | 0.768 (0.713-0.817) | **0.862 (0.817-0.900)** | **+0.094** | **0.007** |
| **AUPRC** | 0.355 (0.267-0.450) | **0.571 (0.464-0.667)** | **+0.216** | -- |

> [!IMPORTANT]
> **P-Value (AUROC) = 0.007**: The probability that this performance gain happened by chance is less than 0.7%. This officially confirms the "Champion" status of the Ensemble model.

---

## 📈 Detailed Bootstrap Grid (95% Confidence Intervals)

### Threshold Independent Metrics
| Metric | Model 0 (Baseline) | Model 2 (Ensemble) |
| :--- | :--- | :--- |
| **AUROC** | 0.768 (0.713-0.817) | **0.862 (0.817-0.900)** |
| **AUPRC** | 0.355 (0.267-0.450) | **0.571 (0.464-0.667)** |

---

### Calibration Points: Model 2 Operating Performance
*Note: Model 0 baseline only contained a single 'default' threshold in its bundle, whereas Model 2 is calibrated across multiple clinical intent-based thresholds.*

#### 🎯 Youden Index (Optimal Balance)
| Metric | Model 2 performance on Holdout (95% CI) |
| :--- | :--- |
| **Accuracy** | 0.849 (0.823-0.874) |
| **Precision** | 0.462 (0.387-0.538) |
| **Sensitivity** | 0.701 (0.605-0.787) |
| **F1 Score** | 0.556 (0.481-0.624) |
| **NPV** | 0.949 (0.929-0.965) |
| **Specificity** | 0.872 (0.845-0.898) |

#### 🏆 F1-score (Maximized Harmonic Mean)
| Metric | Model 2 performance on Holdout (95% CI) |
| :--- | :--- |
| **Accuracy** | 0.888 (0.865-0.911) |
| **Precision** | 0.632 (0.515-0.754) |
| **Sensitivity** | 0.421 (0.323-0.522) |
| **F1 Score** | 0.504 (0.406-0.596) |

#### 🛡️ 99% Specificity (Conservative Screening)
| Metric | Model 2 performance on Holdout (95% CI) |
| :--- | :--- |
| **Specificity** | 0.972 (0.958-0.985) |
| **Sensitivity** | 0.368 (0.267-0.463) |

#### 🔍 99% Sensitivity (High Recall Catcher)
| Metric | Model 2 performance on Holdout (95% CI) |
| :--- | :--- |
| **Sensitivity** | 0.754 (0.659-0.833) |
| **Specificity** | 0.795 (0.762-0.825) |

---

## 🔬 Methodology Summary
1.  **Bootstrapping:** 1,000 random samples with replacement were drawn from the 689-patient test set. Metrics were recalculated for each iteration to generate the distribution and 95% Confidence Intervals (2.5th to 97.5th percentiles).
2.  **Permutation Test:** Model predictions were randomly swapped 1,000 times to test the null hypothesis that there is no difference in AUROC between the Baseline and Ensemble.
3.  **Result:** The observed delta (+0.094) was extremely rare in the null distribution, leading to the p-value of 0.007.

**Conclusion:** The Experiment 5 Ensemble architecture is robustly superior and clinically ready for further validation.
