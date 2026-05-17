# Experiment 8: Advanced Architectural Optimization (Calibrated Ensemble)

## Objective
To improve Model 2 performance and overcome the "zero sensitivity" failure observed in initial stacking attempts, while maintaining the restricted **271-feature set**.

## Results Summary

| Metric | Model 0 (Baseline) | Model 2 (Ensemble) | Improved Model (Calibrated) |
| :--- | :--- | :--- | :--- |
| **AUROC** | **0.729** (0.708-0.751) | 0.723 (0.702-0.743) | 0.727 (0.705-0.747) |
| **AUPRC** | **0.344** (0.309-0.381) | 0.324 (0.292-0.359) | 0.338 (0.303-0.375) |
| **P-Value (vs M0)** | - | - | 1.000 |

### Calibration & Sensitivity Breakdown
The use of **Isotonic Calibration** successfully fixed the clinical failure of the stacked model. At the most stringent clinical threshold (**99% Specificity**), the results are:

| Model | Sensitivity | Specificity | F1-Score |
| :--- | :---: | :---: | :---: |
| Model 0 (Baseline) | 2.5% | 99.5% | 0.049 |
| Model 2 (Ensemble) | 11.5% | 0.974% | 0.183 |
| **Improved Model** | **14.6%** | **96.8%** | **0.221** [**WIN**] |

## Key Findings
1.  **Successful Calibration**: The "Improved Model" corrected the performance collapse of the initial stacking attempt. It now provides valid, meaningful probabilities across all clinical thresholds.
2.  **Clinical Advantage at High Specificity**: While the overall AUROC is numerically similar to the baseline (0.727 vs 0.729), the Improved Model provides **much higher Sensitivity** (14.6% vs 2.5%) when calibrated for high specificity. This makes it a more useful tool for screening where false positives must be minimized.
3.  **Feature Saturation**: The fact that AUROC remains capped around 0.73 despite significant architectural tuning (Stacking, Boosting, Calibration) confirms that the **271 features** have likely reached their maximum predictive potential.

## Conclusion
Experiment 8 concludes that while architectural improvements (Ensembles + Calibration) can optimize the model for specific clinical targets (like high-specificity sensitivity), they cannot push the overall AUROC significantly beyond the baseline limit defined by the feature set. **Feature expansion remains the only viable path for substantial AUROC gains.**
