# Experiment 2: Improving Full Model Performance
**Date Started:** 2026-04-02

## 🎯 Primary Objective
The aim of this experiment folder is to formulate new models, modify hyperparameters, and experiment with different algorithms (e.g. XGBoost) or data sampling techniques to strictly **improve upon the performance in all metrics** from the full-feature Model 2 established in `exp_1`.

### ⏱ Current Targets to Beat (from `exp_1/Model 2`)
- **AUROC**: > 0.82
- **AUPRC**: > 0.47
- **F1-Score**: > 0.53
- **Sensitivity**: > 0.72 (at Youden Index)
- **Specificity**: > 0.81 (at Youden Index)

## 📁 Pipeline & Next Steps
- [ ] Bring in a more powerful algorithm (e.g. Random Forest, XGBoost, or deep learning) designed to handle 294+ sparse EMR/ECG features better than Logistic Regression.
- [ ] Perform Hyperparameter Tuning.
- [ ] Handle class imbalance if testing on real incidence ratios.
