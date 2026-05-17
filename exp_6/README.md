# Experiment 6: Subset Ensemble Comparison

This experiment compares the performance of a **Soft Voting Ensemble** (Logistic Regression + Random Forest) against the baseline Model 0, using **only the feature subset** from the baseline.

## 🚀 Running the Training (Hyak)

Run the following command on your allocated GPU node (`g3118`):

```bash
python exp_6/train_compare.py \
  --data exp_1/val_ECG+EMR.csv \
  --baseline_bundle exp_1/lasso_logreg_bundle.joblib \
  --out_dir exp_6/expo_6
```

## 📊 Running Statistical Testing

After training completes, execute the statistical validation:

```bash
python exp_6/exp_6_stats_testing/run_stats.py \
  --data_path exp_1/val_ECG+EMR.csv \
  --m0_path exp_1/lasso_logreg_bundle.joblib \
  --m2_path exp_6/expo_6/bundle_model2_subset_ensemble/lasso_logreg_bundle.joblib
```

## 🎯 Objective
If the Ensemble model (Model 2) outperforms the baseline (Model 0) even on the restricted feature set, it confirms that the **architecture upgrade** (stacking RF + LR with Soft Voting) provides intrinsic value beyond just increasing the feature count.
