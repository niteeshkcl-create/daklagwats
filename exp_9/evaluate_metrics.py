import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, brier_score_loss
import sys
sys.path.append('/gscratch/cardss/nksp2/daklagwats/exp_9')
from model_io import load_bundle, align_features

def get_spec_threshold(y_true, y_pred_prob, target_spec):
    thresholds = np.sort(np.unique(y_pred_prob))
    best_thresh = 1.0
    for t in thresholds:
        y_pred = (y_pred_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        spec = tn / (tn + fp) if (tn+fp)>0 else 0
        if spec >= target_spec:
            best_thresh = t
            break
    return best_thresh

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
    
    for name, probs in [("Model 0 (Baseline)", p0), ("New Model v3 (Exp 9)", p9)]:
        brier = brier_score_loss(y, probs)
        print(f"\\n=== {name} ===")
        print(f"Brier Score: {brier:.5f}")
        
        for spec_target in [0.99, 0.995]:
            t = get_spec_threshold(y, probs, spec_target)
            preds = (probs >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
            spec = tn / (tn + fp)
            sens = tp / (tp + fn)
            prec = tp / (tp + fp) if (tp+fp)>0 else 0
            
            print(f"  Target Spec: {spec_target*100:.1f}% -> Actual Spec: {spec*100:.2f}%, Threshold: {t:.4f}")
            print(f"    Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
            print(f"    Sens={sens*100:.2f}%, Prec={prec*100:.2f}%")

if __name__ == "__main__":
    main()
