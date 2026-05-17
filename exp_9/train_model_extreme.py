import argparse
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from model_io import save_bundle

# Try importing advanced boosters
try:
    from lightgbm import LGBMClassifier
    has_lgbm = True
except ImportError:
    has_lgbm = False

try:
    from xgboost import XGBClassifier
    has_xgb = True
except ImportError:
    has_xgb = False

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
    ap.add_argument("--out_dir", default="expo_9_extreme")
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
    
    print(f"Filtering to 271 features and dropping NaNs...")
    df = df.dropna(subset=[label_col] + features)
    X = df[features]
    y = df[label_col].values

    # Advanced Preprocessing: Add interaction terms for clinical metrics only
    # This captures non-linear clinical states without blowing up the feature space with latents
    poly_transformer = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ('clinical_poly', poly_transformer, ecg_metrics),
        ('latents_std', StandardScaler(), latents)
    ])
    
    print("Fitting preprocessor (including clinical interactions)...")
    X_processed = preprocessor.fit_transform(X)
    print(f"Final feature count after interactions: {X_processed.shape[1]}")

    print("\n--- Initializing Extreme Ensemble Components ---")
    
    # 1. Baseline: LR with Cross-Validation
    clf_lr = LogisticRegressionCV(
        cv=5, penalty='l1', solver='saga', class_weight='balanced', 
        scoring='roc_auc', max_iter=2000, random_state=42, n_jobs=-1
    )

    # 2. Booster: Calibrated LightGBM or XGBoost
    if has_lgbm:
        print("Adding Calibrated LightGBM...")
        booster = LGBMClassifier(
            n_estimators=1000, learning_rate=0.01, num_leaves=63, 
            reg_alpha=0.1, reg_lambda=0.1,
            class_weight='balanced', random_state=42, n_jobs=-1
        )
    elif has_xgb:
        print("Adding Calibrated XGBoost...")
        booster = XGBClassifier(
            n_estimators=1000, learning_rate=0.01, max_depth=8, 
            alpha=0.1, lambda_reg=0.1,
            scale_pos_weight=(len(y)-sum(y))/sum(y), 
            random_state=42, n_jobs=-1
        )
    else:
        booster = None
    
    # 3. Deep Learning: MLP (Neural Network)
    # 256 inputs -> 128 -> 64 -> 32 -> Output
    print("Adding Calibrated MLP (Neural Network)...")
    clf_mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation='relu', solver='adam',
        alpha=0.01, batch_size=64, learning_rate_init=0.001,
        early_stopping=True, validation_fraction=0.1,
        random_state=42, max_iter=500
    )

    # Assemble and Calibrate
    estimators = [('lr', clf_lr), ('mlp', CalibratedClassifierCV(clf_mlp, cv=5))]
    if booster:
        estimators.append(('booster', CalibratedClassifierCV(booster, cv=5)))

    ensemble = VotingClassifier(
        estimators=estimators,
        voting='soft',
        weights=[1, 1, 1.5] if booster else [1, 1],
        n_jobs=-1
    )
    
    print("\nTraining Extreme Ensemble (This may take several minutes)...")
    ensemble.fit(X_processed, y)
    
    print("Computing thresholds...")
    y_prob = ensemble.predict_proba(X_processed)[:, 1]
    thresholds = compute_thresholds(y, y_prob) 
    
    bundle_path = save_bundle(f"{args.out_dir}/bundle_model_extreme", ensemble, preprocessor, features, thresholds=thresholds)
    print(f"\nDone! Extreme bundle saved to {bundle_path}")

if __name__ == "__main__":
    main()
