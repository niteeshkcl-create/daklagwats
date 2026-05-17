# Experiment 5: The Soft Voting Ensemble
**Date Finished:** 2026-04-02

## 🎯 Primary Objective
The objective of `exp_5` is to perfectly balance the probability math between ultra-high sensitivity matrices (Logistic Regression balanced) and ultra-high specificity environments (Random Forest Tree matrices) to generate universally positive improvements against the predecessor baseline.

## 🧠 Architecture
- **Model 2 Target:** `VotingClassifier`
- **Internal Array:**
  - `LogisticRegressionCV` (class_weight='balanced')
  - `RandomForestClassifier` (n_estimators=1000)

## 📈 Triumphs
This logic flawlessly shattered prior ceilings, hitting **`0.86` AUROC** and **`0.56` AUPRC**.

Please refer to `Model_Comparison_Results.md` inside this directory to view the fully populated golden performance grid.
