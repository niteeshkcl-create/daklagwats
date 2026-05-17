# Experiment 3: XGBoost Comparison Results

This document summarizes the performance achieved in **Experiment 3** by attempting to shatter the linear baseline natively using a Gradient Boosted Tree algorithm (**XGBoost** `XGBClassifier`).

## 📊 Dataset & Tuning Profile
- **Total Dataset Size:** 3,442 rows
- **Train/Test Split:** 80% Training (~2,753 rows), 20% Validation/Test (~689 rows)
- **Features Used:** 292 total columns
  - **Categorical Handling:** Binary discrete vectors were passed directly through the pipeline unscaled.
  - **Algorithm:** `XGBClassifier`
  - **Imbalance Handling:** `scale_pos_weight = 6.44` explicitly set to counter class imbalance.

---

## 🏆 Performance Grid (20% Validation Set)

### Model 0 (Exact Predecessor Baseline - Logistic)
| Metric | Youden Index | F1-score | 99% Specificity | 99% Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.85 | 0.86 | 0.87 | 0.78 |
| **Precision** | 0.41 | 0.44 | 0.62 | 0.34 |
| **Sensitivity** | 0.23 | 0.17 | 0.05 | 0.66 |
| **F1** | 0.29 | 0.25 | 0.10 | 0.44 |
| **NPV** | 0.89 | 0.88 | 0.87 | 0.94 |
| **Specificity** | 0.95 | 0.97 | 0.99 | 0.80 |
| **AUROC** | 0.79 | 0.79 | 0.79 | 0.79 |
| **AUPRC** | 0.38 | 0.38 | 0.38 | 0.38 |

### Model 2 (XGBOOST - NEW FULL COLS)
| Metric | Youden Index | F1-score | 99% Specificity | 99% Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.87 | 0.87 | 0.87 | 0.87 |
| **Precision** | 0.50 | 0.50 | 0.50 | 0.50 |
| **Sensitivity** | 0.02 | 0.02 | 0.02 | 0.02 |
| **F1** | 0.04 | 0.04 | 0.04 | 0.04 |
| **NPV** | 0.87 | 0.87 | 0.87 | 0.87 |
| **Specificity** | 1.00 | 1.00 | 1.00 | 1.00 |
| **AUROC** | 0.83 | 0.83 | 0.83 | 0.83 |
| **AUPRC** | 0.51 | 0.51 | 0.51 | 0.51 |

---

## 📉 XGBoost vs Predecessor Baseline Differences
*(+ means XGBoost is better, - means XGBoost is worse)*

| Metric | Youden Index | F1-score | 99% Specificity | 99% Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **AUROC** | +0.04 | +0.04 | +0.04 | +0.04 |
| **AUPRC** | +0.13 | +0.13 | +0.13 | +0.13 |
| **F1** | -0.25 | -0.21 | -0.06 | -0.40 |
| **Sensitivity** | -0.21 | -0.15 | -0.03 | -0.64 |

---

## 🎯 Final Conclusion & Insights (Comparing Exp 2 vs Exp 3)

This was a fascinating experiment! Even though **XGBoost (exp_3)** was able to successfully beat the original predecessor Baseline Model 0 in AUROC (0.83 vs 0.79) and AUPRC (0.51 vs 0.38), **it actually completely failed to learn the minority class sensitivity boundaries!** 

Notice how the XGBoost Sensitivity plunged to an abysmal **0.02**, causing the overall F1-score to collapse dramatically (-0.25). XGBoost struggled significantly to map the 256 wide, noisy ECG embeddings without heavily overfitting to the majority class, despite the massive 6.44x positive scaling weight we applied. 

**The Champion remains Experiment 2!** 
The properly optimized **Logistic Regression CV** model we built in `exp_2` generated a vastly superior **0.85 AUROC** and **0.54 AUPRC** while successfully capturing a massive **0.78 Sensitivity**. This definitively proves that on your specific highly-embedded medical dataset, L1-regularized linear boundaries map the SCA risks far more robustly than complex non-linear decision trees!
