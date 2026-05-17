import argparse
import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, roc_curve, precision_recall_curve, confusion_matrix, precision_score, recall_score
from model_io import save_bundle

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
    ap.add_argument("--out_dir", default="expo_7")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)

    # Label column logic
    label_col = "CardiacArrest1_structured"
    if label_col not in df.columns:
        alternatives = ["y_true", "CardiacArrest1"]
        for alt in alternatives:
            if alt in df.columns:
                label_col = alt
                break
    
    print(f"Using label column: {label_col}")

    # 271 features: 256 latents + 15 ECG metrics
    latents = [f"latent_{i}" for i in range(256)]
    ecg_metrics = [
        "HeartRateMin", "HeartRateMax", "HeartRateMean",
        "ECG_PRintervalMin", "ECG_PRintervalMax", "ECG_PRintervalMean",
        "ECG_QRSDurationMin", "ECG_QRSDurationMax", "ECG_QRSDurationMean",
        "ECG_QTIntervalMin", "ECG_QTIntervalMax", "ECG_QTIntervalMean",
        "ECG_QTCCalculationMin", "ECG_QTCCalculationMax", "ECG_QTCCalculationMean"
    ]
    features = latents + ecg_metrics
    
    # 1. Drop rows with NaNs in lables first
    initial_count = len(df)
    df = df.dropna(subset=[label_col])
    after_label_drop = len(df)
    
    # 2. Drop rows with NaNs in features (the ~329 rows)
    df = df.dropna(subset=features)
    final_count = len(df)
    
    print(f"Initial row count: {initial_count}")
    print(f"Rows dropped due to missing label: {initial_count - after_label_drop}")
    print(f"Rows dropped due to NaNs in features: {after_label_drop - final_count}")
    print(f"Final training set size: {final_count}")

    X = df[features]
    y = df[label_col].values

    # Determine numeric vs categorical
    # (Latents and ECG metrics are numeric, but ColumnTransformer is safer)
    cat_cols = [c for c in features if set(X[c].unique()).issubset({0, 1, 0.0, 1.0})]
    cont_cols = [c for c in features if c not in cat_cols]
    
    print(f"Preprocessing: {len(cont_cols)} continuous, {len(cat_cols)} categorical.")
    
    preprocessor = ColumnTransformer(
        transformers=[('num', StandardScaler(), cont_cols)],
        remainder='passthrough'
    )
    
    X_processed = preprocessor.fit_transform(X)

    print("\n--- Training Model 2 Ensemble (LR + RF) ---")
    clf_lr = LogisticRegressionCV(
        cv=5, penalty='l1', solver='saga', class_weight='balanced', 
        scoring='roc_auc', max_iter=1000, random_state=42, n_jobs=1
    )
    clf_rf = RandomForestClassifier(
        n_estimators=1000, max_depth=12, min_samples_split=5, 
        min_samples_leaf=2, class_weight='balanced_subsample', 
        random_state=42, n_jobs=1
    )

    ensemble = VotingClassifier(
        estimators=[('lr', clf_lr), ('rf', clf_rf)],
        voting='soft',
        n_jobs=-1
    )
    
    ensemble.fit(X_processed, y)
    
    y_prob = ensemble.predict_proba(X_processed)[:, 1]
    thresholds = compute_thresholds(y, y_prob) 
    
    bundle_path = save_bundle(f"{args.out_dir}/bundle_model2", ensemble, preprocessor, features, thresholds=thresholds)
    print(f"\nDone! Bundle saved to {bundle_path}")

if __name__ == "__main__":
    main()
