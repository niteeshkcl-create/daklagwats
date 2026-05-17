import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve
import sys
sys.path.append('/gscratch/cardss/nksp2/daklagwats/exp_9')
from model_io import load_bundle, align_features
from sklearn.utils import resample

def get_spec_threshold(y_true, y_pred_prob, target_spec):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    spec = 1 - fpr
    idx = np.where(spec >= target_spec)[0]
    if len(idx) == 0:
        return thresholds[0]
    return thresholds[idx[-1]]

def predict(bundle, X_raw):
    X_aligned = align_features(X_raw, bundle['feature_names'])
    if 'scaler' in bundle and bundle['scaler'] is not None:
        X_scaled = bundle['scaler'].transform(X_aligned)
    else:
        X_scaled = X_aligned
    if hasattr(bundle['model'], 'predict_proba'):
        return bundle['model'].predict_proba(X_scaled)[:, 1]
    return bundle['model'].predict(X_scaled)

def main():
    data_path = "/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_temporal_val_with_embeddings.csv"
    m0_path = "/gscratch/cardss/nksp2/daklagwats/exp_1/lasso_logreg_bundle.joblib"
    m9_path = "/gscratch/cardss/nksp2/daklagwats/exp_9/expo_9_extreme/bundle_model_extreme/lasso_logreg_bundle.joblib"
    
    df = pd.read_csv(data_path)
    label_col = "CardiacArrest1_structured" if "CardiacArrest1_structured" in df.columns else "y_true"
    
    b0 = load_bundle(m0_path)
    b9 = load_bundle(m9_path)
    
    all_f = set(b0['feature_names']) | set(b9['feature_names'])
    df = df.dropna(subset=[label_col] + list(all_f))
    X, y = df, df[label_col].values
    
    p0 = predict(b0, X)
    p9 = predict(b9, X)
    
    n_bootstraps = 1000
    np.random.seed(42)
    
    results = {
        "Model 0": {0.99: [], 0.995: []},
        "Model 9": {0.99: [], 0.995: []}
    }
    
    print("Running optimized bootstrapping with sample-specific thresholds...")
    for i in range(n_bootstraps):
        X_res, y_res, p0_res, p9_res = resample(X, y, p0, p9, random_state=i)
        
        # Model 0
        t0_99 = get_spec_threshold(y_res, p0_res, 0.99)
        t0_995 = get_spec_threshold(y_res, p0_res, 0.995)
        
        y_pred_99 = (p0_res >= t0_99).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_res, y_pred_99, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        results["Model 0"][0.99].append([tn, fp, fn, tp, sens, prec])
        
        y_pred_995 = (p0_res >= t0_995).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_res, y_pred_995, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        results["Model 0"][0.995].append([tn, fp, fn, tp, sens, prec])
            
        # Model 9
        t9_99 = get_spec_threshold(y_res, p9_res, 0.99)
        t9_995 = get_spec_threshold(y_res, p9_res, 0.995)
        
        y_pred_99 = (p9_res >= t9_99).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_res, y_pred_99, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        results["Model 9"][0.99].append([tn, fp, fn, tp, sens, prec])
        
        y_pred_995 = (p9_res >= t9_995).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_res, y_pred_995, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        results["Model 9"][0.995].append([tn, fp, fn, tp, sens, prec])

    for model_name in ["Model 0", "Model 9"]:
        print(f"\n=== {model_name} ===")
        for spec in [0.99, 0.995]:
            arr = np.array(results[model_name][spec])
            means = np.mean(arr, axis=0)
            ci_low = np.percentile(arr, 2.5, axis=0)
            ci_high = np.percentile(arr, 97.5, axis=0)
            
            print(f"  Spec Level: {spec*100:.1f}%")
            print(f"    TN: {means[0]:.1f} ({ci_low[0]:.1f} - {ci_high[0]:.1f})")
            print(f"    FP: {means[1]:.1f} ({ci_low[1]:.1f} - {ci_high[1]:.1f})")
            print(f"    FN: {means[2]:.1f} ({ci_low[2]:.1f} - {ci_high[2]:.1f})")
            print(f"    TP: {means[3]:.1f} ({ci_low[3]:.1f} - {ci_high[3]:.1f})")
            print(f"    Sens: {means[4]*100:.2f}% ({ci_low[4]*100:.2f}% - {ci_high[4]*100:.2f}%)")
            print(f"    Prec: {means[5]*100:.2f}% ({ci_low[5]*100:.2f}% - {ci_high[5]*100:.2f}%)")

if __name__ == "__main__":
    main()
