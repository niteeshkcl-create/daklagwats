import argparse
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from model_io import save_bundle

# Try importing LightGBM, fallback to XGBoost
try:
    from lightgbm import LGBMClassifier
    has_lgbm = True
except ImportError:
    has_lgbm = False
    from xgboost import XGBClassifier

def compute_thresholds(y_true, y_prob):
    fpr, tpr, thr_roc = roc_curve(y_true, y_prob)
    prec, rec, thr_prc = precision_recall_curve(y_true, y_prob)
    youden_idx = np.argmax(tpr - fpr)
    thr_youden = thr_roc[youden_idx]
    f1_scores = np.divide(2 * prec * rec, (prec + rec), out=np.zeros_like(prec), where=(prec+rec)!=0)
    f1_idx = np.argmax(f1_scores)
    thr_f1 = thr_prc[f1_idx] if f1_idx < len(thr_prc) else 1.0
    spec_indices = np.where(fpr <= 0.01)[0]
    spec_idx = spec_indices[-1] if len(spec_indices) > 0 else 0
    thr_spec99 = thr_roc[spec_idx]
    sens_indices = np.where(tpr >= 0.99)[0]
    sens_idx = sens_indices[0] if len(sens_indices) > 0 else len(thr_roc) - 1
    thr_sens99 = thr_roc[sens_idx]
    return {
        "Youden Index": float(thr_youden),
        "F1-score": float(thr_f1),
        "99% specificity": float(thr_spec99),
        "99% sensitivity": float(thr_sens99)
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_dev_set_with_embeddings.csv")
    ap.add_argument("--out_dir", default="expo_8_improved")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)

    label_col = "CardiacArrest1_structured"
    latents = [f"latent_{i}" for i in range(256)]
    ecg_metrics = [
        "HeartRateMin", "HeartRateMax", "HeartRateMean",
        "ECG_PRintervalMin", "ECG_PRintervalMax", "ECG_PRintervalMean",
        "ECG_QRSDurationMin", "ECG_QRSDurationMax", "ECG_QRSDurationMean",
        "ECG_QTIntervalMin", "ECG_QTIntervalMax", "ECG_QTIntervalMean",
        "ECG_QTCCalculationMin", "ECG_QTCCalculationMax", "ECG_QTCCalculationMean"
    ]
    features = latents + ecg_metrics
    
    print(f"Dropping 329 known NaN rows...")
    df = df.dropna(subset=[label_col] + features)
    X = df[features]
    y = df[label_col].values

    preprocessor = ColumnTransformer([('num', StandardScaler(), features)])
    X_processed = preprocessor.fit_transform(X)

    print("\nInitializing Improved Model Components...")
    
    # 1. Baseline Logistic Regression (Robust)
    clf_lr = LogisticRegressionCV(
        cv=5, penalty='l1', solver='saga', class_weight='balanced', 
        scoring='roc_auc', max_iter=1000, random_state=42, n_jobs=-1
    )

    # 2. Advanced Booster with Calibration
    if has_lgbm:
        print("Using LightGBM with Calibration...")
        base_booster = LGBMClassifier(
            n_estimators=1000, learning_rate=0.01, num_leaves=31, 
            class_weight='balanced', random_state=42, n_jobs=-1
        )
    else:
        print("Using XGBoost with Calibration...")
        base_booster = XGBClassifier(
            n_estimators=1000, learning_rate=0.01, max_depth=6, 
            scale_pos_weight=(len(y)-sum(y))/sum(y), 
            random_state=42, n_jobs=-1
        )
    
    # Calibrate probabilities to ensure valid thresholds
    clf_calibrated = CalibratedClassifierCV(base_booster, method='isotonic', cv=5)

    # 3. Weighted Ensemble (Soft Voting)
    # We give slightly more weight to LR to keep it grounded, but booster handles non-linearity
    ensemble = VotingClassifier(
        estimators=[('lr', clf_lr), ('booster', clf_calibrated)],
        voting='soft',
        weights=[1, 1.5], # Favor the boosted model slightly if calibrated
        n_jobs=-1
    )
    
    print("Training Calibrated Ensemble...")
    ensemble.fit(X_processed, y)
    
    y_prob = ensemble.predict_proba(X_processed)[:, 1]
    thresholds = compute_thresholds(y, y_prob) 
    
    bundle_path = save_bundle(f"{args.out_dir}/bundle_model_improved", ensemble, preprocessor, features, thresholds=thresholds)
    print(f"\nDone! Bundle saved to {bundle_path}")

if __name__ == "__main__":
    main()
