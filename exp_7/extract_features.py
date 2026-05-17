import joblib
bundle = joblib.load('/gscratch/cardss/nksp2/daklagwats/exp_1/lasso_logreg_bundle.joblib')
print(f"Number of features: {len(bundle['feature_names'])}")
print(",".join(bundle['feature_names']))
