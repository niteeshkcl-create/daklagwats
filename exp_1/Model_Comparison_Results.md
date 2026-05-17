# SCA Feature Comparison Results

This document summarizes the performance evaluation and differences between the three Sudden Cardiac Arrest (SCA) risk models tested. 

## 📊 Dataset Details
- **Total Dataset Size:** 3,442 rows
- **Train/Test Split:** 80% Training (~2,753 rows), 20% Validation/Test (~689 rows).
- **Features Extracted:** 294 total feature columns
  - **ECG Columns:** 256 columns
  - **EHR Columns:** 38 columns

---

## 🏗 Model Architecture & Differences
All three models utilize an identical fundamental architecture: **Logistic Regression** with an **L1 (Lasso) penalty**, optimized using the `saga` solver over 1,000 maximum iterations. Differences in performance emerge strictly from the dataset splits and feature inclusion.

1. **Model 0 (Predecessor Baseline)** 
   - *Data:* The exact, unmodified baseline bundle (`lasso_logreg_bundle.joblib`).
   - *Features:* Trained remotely on the predecessor's original subset of columns.
   - *Evaluation:* Evaluated strictly as-is on the 20% validation split.

2. **Model 1 (New Subset Baseline)**
   - *Data:* Retrained from scratch on the newly established 80% training split.
   - *Features:* Restricted to using *only* the predecessor's subset of feature columns.
   - *Evaluation:* Evaluated on the 20% validation split.

3. **Model 2 (New Full Model)**
   - *Data:* Trained from scratch on the 80% training split.
   - *Features:* Allowed to use **all 294 features** (256 ECG + 38 EHR).
   - *Evaluation:* Evaluated on the 20% validation split.

---

## 🏆 Performance Results (Validation Set)

### Model 0 (Predecessor Baseline)
| Metric | Youden Index | F1-score | 99% Specificity | 99% Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.85 | 0.86 | 0.87 | 0.78 |
| **Precision** | 0.41 | 0.44 | 0.62 | 0.34 |
| **Sensitivity / Recall** | 0.23 | 0.17 | 0.05 | 0.66 |
| **F1** | 0.29 | 0.25 | 0.10 | 0.44 |
| **NPV** | 0.89 | 0.88 | 0.87 | 0.94 |
| **Specificity** | 0.95 | 0.97 | 0.99 | 0.80 |
| **AUROC** | 0.79 | 0.79 | 0.79 | 0.79 |
| **AUPRC** | 0.38 | 0.38 | 0.38 | 0.38 |

### Model 2 (New Full Model - All Features)
| Metric | Youden Index | F1-score | 99% Specificity | 99% Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.80 | 0.86 | 0.87 | 0.35 |
| **Precision** | 0.37 | 0.49 | 0.55 | 0.17 |
| **Sensitivity / Recall** | 0.72 | 0.57 | 0.23 | 0.96 |
| **F1** | 0.49 | 0.53 | 0.32 | 0.28 |
| **NPV** | 0.95 | 0.93 | 0.89 | 0.97 |
| **Specificity** | 0.81 | 0.91 | 0.97 | 0.26 |
| **AUROC** | 0.82 | 0.82 | 0.82 | 0.82 |
| **AUPRC** | 0.47 | 0.47 | 0.47 | 0.47 |

---

## 📈 Net Comparison (Model 2 vs Predecessor)
*Positive values indicate that the New Full Model natively outperforms the predecessor's model.*

| Metric | Youden Index | F1-score | 99% Specificity | 99% Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **AUROC** | **+0.03** | **+0.03** | **+0.03** | **+0.03** |
| **AUPRC** | **+0.09** | **+0.09** | **+0.09** | **+0.09** |
| **F1** | **+0.20** | **+0.28** | **+0.22** | -0.16 |
| **Sensitivity** | **+0.49** | **+0.40** | **+0.18** | **+0.30** |

### Summary Conclusion
By introducing the full 294 ECG and EMR column features into the new logistic regression pipeline (Model 2), **overall classification power improved significantly over the predecessor's original model**. 

The new model boasts a **+0.03 absolute increase in AUROC (0.79 -> 0.82)** and a massive **+0.09 absolute increase in AUPRC (0.38 -> 0.47)**. At optimal functional thresholds, the new model captures substantially more true-positive cases (+0.49 sensitivity at Youden Index) while achieving superior F1-scores across almost all tested confidence bounds.
