import pandas as pd
import numpy as np
import sys
import os

sys.path.append('/gscratch/cardss/nksp2/daklagwats/exp_8')
sys.path.append('/gscratch/cardss/nksp2/daklagwats/exp_9')

from model_io import load_bundle, align_features
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import glob

def get_specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0

def get_sensitivity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tp / (tp + fn) if (tp + fn) > 0 else 0

def find_threshold_for_spec(y_true, y_pred_prob, target_spec):
    thresholds = np.sort(np.unique(y_pred_prob))
    best_thresh = 1.0
    for t in thresholds:
        y_pred = (y_pred_prob >= t).astype(int)
        spec = get_specificity(y_true, y_pred)
        if spec >= target_spec:
            best_thresh = t
            break
    return best_thresh

def predict_from_bundle(bundle, X_raw):
    # Depending on model_io from exp_8 or exp_9
    X_aligned = align_features(X_raw, bundle['feature_names'])
    if 'scaler' in bundle and bundle['scaler'] is not None:
        X_scaled = bundle['scaler'].transform(X_aligned)
    else:
        X_scaled = X_aligned
    
    # Try different prediction methods
    if hasattr(bundle['model'], 'predict_proba'):
        try:
            preds = bundle['model'].predict_proba(X_scaled)[:, 1]
        except:
            preds = bundle['model'].predict_proba(X_scaled)
    elif hasattr(bundle['model'], 'predict'):
        preds = bundle['model'].predict(X_scaled)
    else:
        raise ValueError("Model has no predictive function")
    return preds

def main():
    data_path = "/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_temporal_val_with_embeddings.csv"
    m0_path = "/gscratch/cardss/nksp2/daklagwats/exp_1/lasso_logreg_bundle.joblib"
    m2_path = "/gscratch/cardss/nksp2/daklagwats/exp_7/expo_7/bundle_model2/lasso_logreg_bundle.joblib"
    m_imp_path = "/gscratch/cardss/nksp2/daklagwats/exp_8/expo_8_improved/bundle_model_improved/lasso_logreg_bundle.joblib"
    m_ext_path = "/gscratch/cardss/nksp2/daklagwats/exp_9/expo_9_extreme/bundle_model_extreme/lasso_logreg_bundle.joblib"
    
    df = pd.read_csv(data_path)
    label_col = "CardiacArrest1_structured" if "CardiacArrest1_structured" in df.columns else "y_true"
    
    b0 = load_bundle(m0_path)
    b2 = load_bundle(m2_path)
    b_imp = load_bundle(m_imp_path)
    b_ext = load_bundle(m_ext_path)
    
    all_f = set(b0['feature_names']) | set(b2['feature_names']) | set(b_imp['feature_names']) | set(b_ext['feature_names'])
        
    df = df.dropna(subset=[label_col] + list(all_f))
    X, y = df, df[label_col].values
    
    models = {
        "Model 0 (Baseline)": b0,
        "Model 2 (Exp 7)": b2,
        "Improved (Exp 8)": b_imp,
        "Extreme (Exp 9)": b_ext
    }
        
    print("\n--- SENSITIVITY AT EXACTLY 99.5% SPECIFICITY ---")
    print(f"{'Model':<25} | {'Threshold':<13} | {'Specificity':<15} | {'Sensitivity':<15}")
    print("-" * 80)
    for name, bundle in models.items():
        try:
            preds = predict_from_bundle(bundle, X)
            t = find_threshold_for_spec(y, preds, 0.995)
            y_pred = (preds >= t).astype(int)
            spec = get_specificity(y, y_pred)
            sens = get_sensitivity(y, y_pred)
            print(f"{name:<25} | {t:<13.5f} | {spec*100:>6.2f}%         | {sens*100:>6.2f}%")
        except Exception as e:
            print(f"{name:<25} | ERROR: {e}")

if __name__ == '__main__':
    main()
