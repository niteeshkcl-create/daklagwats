import joblib
import pandas as pd

bundle_0_path = "/gscratch/cardss/nksp2/daklagwats/exp_1/lasso_logreg_bundle.joblib"
bundle_2_path = "/gscratch/cardss/nksp2/daklagwats/exp_5/expo_5/bundle_model2_full_optimized.joblib"

print("--- Model 0 (Baseline) ---")
try:
    bundle_0 = joblib.load(bundle_0_path)
    print(f"Features: {len(bundle_0['feature_names'])}")
    print(bundle_0['feature_names'])
except Exception as e:
    print(f"Error loading Model 0: {e}")

print("\n--- Model 2 (Ensemble) ---")
try:
    bundle_2 = joblib.load(bundle_2_path)
    # The ensemble might have features stored differently
    if 'feature_names' in bundle_2:
        print(f"Features: {len(bundle_2['feature_names'])}")
        print(bundle_2['feature_names'])
    else:
        # If it's a VotingClassifier, we might need to check sub-models
        model = bundle_2.get('model')
        if hasattr(model, 'feature_names_in_'):
            print(f"Features: {len(model.feature_names_in_)}")
            print(model.feature_names_in_)
except Exception as e:
    print(f"Error loading Model 2: {e}")
