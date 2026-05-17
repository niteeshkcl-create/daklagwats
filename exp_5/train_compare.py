import argparse
import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, roc_curve, precision_recall_curve, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

from model_io import save_bundle, load_bundle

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

def evaluate_thresholds(y_true, y_prob, thresholds):
    results = {}
    auc_val = roc_auc_score(y_true, y_prob)
    auprc_val = average_precision_score(y_true, y_prob)

    for name, thr in thresholds.items():
        if thr is None:
            results[name] = {k: np.nan for k in ["Accuracy","Precision","Sensitivity","F1","NPV","Specificity","AUROC","AUPRC"]}
            continue

        y_pred = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = len(y_true) - np.sum(y_true)
            fp = 0; fn = np.sum(y_true); tp = 0

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        sens = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan

        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Sensitivity": sens,
            "F1": f1,
            "NPV": npv,
            "Specificity": spec,
            "AUROC": auc_val,
            "AUPRC": auprc_val,
        }

    return pd.DataFrame(results).round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to your unified CSV/Parquet")
    ap.add_argument("--baseline_bundle", required=True, help="Path to predecessor joblib")
    ap.add_argument("--out_dir", default="expo_5", help="Folder to save the new model bundles")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading data...")
    df = pd.read_parquet(args.data) if args.data.endswith('.parquet') else pd.read_csv(args.data)

    label_col = "y_true"
    id_col = "sample_id"
    if label_col not in df.columns:
        print(f"[ERROR] Could not find '{label_col}' in {args.data}.")
        return

    drop_cols = [c for c in [id_col, label_col] if c in df.columns]
    X_full = df.drop(columns=drop_cols)
    y_full = df[label_col].values

    print(f"\n==========================================")
    print(f"DATASET DETAILS:")
    print(f"- Total Rows: {len(df)}")
    print(f"- Total Feature Columns: {len(X_full.columns)}")
    print(f"==========================================\n")

    print("Splitting dataset into 80% Train / 20% Test for Models 1 & 2...")
    X_train_full, X_val_full, y_train, y_val = train_test_split(X_full, y_full, test_size=0.2, random_state=42, stratify=y_full)

    print(f"\n--- Loading EXACT predecessor Model 0 from {args.baseline_bundle} ---")
    baseline_b = load_bundle(args.baseline_bundle)
    pred_model = baseline_b["model"]
    pred_scaler = baseline_b["scaler"]
    pred_features = baseline_b["feature_names"]
    
    if "thresholds" in baseline_b:
        pred_thresholds = baseline_b["thresholds"]
    else:
        y_prob0_eval = pred_model.predict_proba(pred_scaler.transform(X_val_full[pred_features]))[:, 1]
        pred_thresholds = compute_thresholds(y_val, y_prob0_eval)

    # ---------------------------------------------------------
    # MODEL 0: PREDECESSOR EVALUATION ONLY
    # ---------------------------------------------------------
    X_val_base = X_val_full[pred_features]
    X_val_base_s_pred = pred_scaler.transform(X_val_base)
    y_prob0 = pred_model.predict_proba(X_val_base_s_pred)[:, 1]
    
    metrics_m0 = evaluate_thresholds(y_val, y_prob0, pred_thresholds)

    # ---------------------------------------------------------
    # MODEL 1: RETRAINED ON PREDECESSOR'S SUBSET FEATURES
    # ---------------------------------------------------------
    print("\n--- Training NEW Model 1 (Retrained on Subset features ONLY - Logistic Regression) ---")
    X_tr_base = X_train_full[pred_features]
    scaler1 = StandardScaler().fit(X_tr_base)
    X_tr_base_s = scaler1.transform(X_tr_base)
    
    lr1 = LogisticRegression(penalty='l1', solver='saga', max_iter=1000, random_state=42)
    lr1.fit(X_tr_base_s, y_train)

    y_prob1_train = lr1.predict_proba(X_tr_base_s)[:, 1]
    thresholds1 = compute_thresholds(y_train, y_prob1_train) 
    
    y_prob1_val = lr1.predict_proba(scaler1.transform(X_val_full[pred_features]))[:, 1]
    metrics_m1 = evaluate_thresholds(y_val, y_prob1_val, thresholds1)
    
    save_bundle(f"{args.out_dir}/bundle_model1_subset", lr1, scaler1, pred_features, thresholds=thresholds1)

    # ---------------------------------------------------------
    # MODEL 2: OPTIMIZED ON ALL FEATURES (EXP 5 - ENSEMBLE CLASSIFIER)
    # ---------------------------------------------------------
    print(f"--- Training NEW OPTIMIZED Model 2 (All {len(X_train_full.columns)} features) ---")
    print(" -> Upgrade 1: Building a completely bespoke Ensemble 'Soft Voting Classifier'")
    print(" -> Upgrade 2: Combining LogisticRegressionCV (Massively High Sensitivity)")
    print(" -> Upgrade 3: Combining RandomForestClassifier (Elite High Specificity)")
    print(" -> Goal: Averages probabilities natively to build a pure-positive metric wall globally.")

    all_features = list(X_train_full.columns)
    
    cat_cols = [c for c in all_features if set(X_train_full[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})]
    cont_cols = [c for c in all_features if c not in cat_cols]
    
    scaler2 = ColumnTransformer(
        transformers=[('num', StandardScaler(), cont_cols)],
        remainder='passthrough'
    )
    scaler2.fit(X_train_full)
    X_tr_full_s = scaler2.transform(X_train_full)
    X_val_full_s = scaler2.transform(X_val_full)

    # Core 1: High Sensitivity Catcher
    clf_lr = LogisticRegressionCV(
        cv=5, penalty='l1', solver='saga', class_weight='balanced', 
        scoring='roc_auc', max_iter=1000, random_state=42, n_jobs=1
    )
    # Core 2: High Specificity Validator
    clf_rf = RandomForestClassifier(
        n_estimators=1000, max_depth=12, min_samples_split=5, 
        min_samples_leaf=2, class_weight='balanced_subsample', 
        random_state=42, n_jobs=1
    )

    # The Golden Mean Algorithm
    lr2 = VotingClassifier(
        estimators=[('lr', clf_lr), ('rf', clf_rf)],
        voting='soft',   # Effectively averages the probability math directly 1-to-1
        n_jobs=-1
    )
    
    lr2.fit(X_tr_full_s, y_train)

    y_prob2_train = lr2.predict_proba(X_tr_full_s)[:, 1]
    thresholds2 = compute_thresholds(y_train, y_prob2_train) 
    
    y_prob2_val = lr2.predict_proba(X_val_full_s)[:, 1]
    metrics_m2 = evaluate_thresholds(y_val, y_prob2_val, thresholds2)
    
    save_bundle(f"{args.out_dir}/bundle_model2_full_optimized", lr2, scaler2, all_features, thresholds=thresholds2)

    # ---------------------------------------------------------
    # DISPLAY
    # ---------------------------------------------------------
    print("\n=======================================================")
    print("      MODEL 0 (Exact Predecessor) METRICS (20% VAL)")
    print("=======================================================")
    print(metrics_m0)

    print("\n=======================================================")
    print("      MODEL 1 (Newly Retrained on Subset) METRICS")
    print("=======================================================")
    print(metrics_m1)

    print("\n=======================================================")
    print("      MODEL 2 (NEW FULL COLS - SOFT VOTING ENSEMBLE) METRICS")
    print("=======================================================")
    print(metrics_m2)

    print("\n=======================================================")
    print("  DIFFERENCE (Model 2 Ensemble OPTIMIZED  MINUS  Model 0 Original)  ")
    print("              (+ means your new model is better)       ")
    print("=======================================================")
    print((metrics_m2 - metrics_m0).round(3))

    print(f"\n[OK] Done! New Ensemble models saved in {args.out_dir}.")

if __name__ == "__main__":
    main()
