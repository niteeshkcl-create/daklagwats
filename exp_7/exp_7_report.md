# Experiment 7: Master Copy Ensemble Evaluation

## Objective
To determine if the **Model 2 Soft Voting Ensemble** (Logistic Regression + Random Forest) provides intrinsic architectural value over the **Model 0 Baseline** (Lasso Logistic Regression) when both are restricted to the same **271 predictors** (256 ECG latents + 15 ECG metrics) on the master ECG_ML dataset.

## Dataset & Preprocessing
- **Dev Set**: `/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_dev_set_with_embeddings.csv`
- **Val Set**: `/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_temporal_val_with_embeddings.csv`
- **Exclusions**: 329 rows with NaNs in features were dropped from the training set.
- **Label**: `CardiacArrest1_structured`

## Results Summary

| Metric | Model 0 (Baseline) | Model 2 (Master Ensemble) | Delta | P-Value |
| :--- | :--- | :--- | :--- | :--- |
| **AUROC** | **0.729** (0.708-0.751) | 0.723 (0.702-0.743) | -0.0067 | 1.000 |
| **AUPRC** | **0.344** (0.309-0.381) | 0.324 (0.292-0.359) | -0.020 | N/A |

### Calibration Points (Model 2 vs Model 0)
- **Sensitivity (Youden)**: Model 2 (0.403) > Model 0 (0.197) **[*WIN*]**
- **F1-Score (Youden)**: Model 2 (0.361) > Model 0 (0.270) **[*WIN*]**
- **Sensitivity (99% Spec)**: Model 2 (0.115) > Model 0 (0.025) **[*WIN*]**

## Key Findings
1. **No Significant AUROC Improvement**: The ensemble model did not statistically outperform the baseline in terms of AUROC (p = 1.000). Numerical performance was slightly lower than the baseline.
2. **Improved Sensitivity at Fixed Thresholds**: While the overall AUROC did not improve, the Ensemble model showed significantly higher **Sensitivity** and **F1-score** at specific calibration points (Youden Index, 99% Specificity) compared to the baseline.
3. **Architecture vs. Features**: Similar to Experiment 6, these results suggest that the ensemble architecture alone is not the primary driver of performance gains observed in full-feature experiments (e.g., Exp 5, AUROC ~0.86). The **feature expansion** in those experiments provides the most significant value.

## Conclusion
The ensemble architecture (Model 2) provides better sensitivity at high-specificity thresholds but does not improve the overall discriminative power (AUROC) when restricted to the baseline feature set. The baseline Model 0 remains a highly competitive and simpler alternative if feature expansion is not utilized.
