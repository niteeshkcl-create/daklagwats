import pandas as pd
import numpy as np
import os
import joblib
import re
import argparse
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, roc_curve
from model_io import load_bundle, align_features

def normalize_key(k):
    k = str(k).lower()
    k = re.sub(r'[^a-z0-9.]', '', k)  # keep dot so '99.5' survives
    if 'youden' in k: return 'youden'
    if 'f1' in k: return 'f1'
    if '99.5' in k or 'spec995' in k or 'spec99.5' in k: return 'spec99_5'
    if 'spec' in k or '99' in k: return 'spec99'
    return k


def find_spec_threshold(y_true, y_pred_prob, target_specificity=0.995):
    """Return the lowest decision threshold that achieves >= target_specificity on y_true."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    specificities = 1.0 - fpr
    # Walk from high-specificity end; pick first threshold that meets target
    eligible = np.where(specificities >= target_specificity)[0]
    if len(eligible) == 0:
        return thresholds[0]  # fallback: most conservative threshold
    # Among eligible, prefer the one with highest sensitivity (lowest index in eligible)
    idx = eligible[np.argmax(tpr[eligible])]
    return float(thresholds[idx])

def permutation_test_roc(y_true, y_pred1, y_pred2, n_permutations=1000):
    base_auc_1 = roc_auc_score(y_true, y_pred1)
    base_auc_2 = roc_auc_score(y_true, y_pred2)
    observed_delta = base_auc_2 - base_auc_1
    if observed_delta <= 0: return 1.0, observed_delta
    count_exceed = 0
    np.random.seed(42)
    for _ in range(n_permutations):
        swap_mask = np.random.randint(0, 2, size=len(y_true)).astype(bool)
        sim_pred1 = np.where(swap_mask, y_pred2, y_pred1)
        sim_pred2 = np.where(swap_mask, y_pred1, y_pred2)
        sim_delta = roc_auc_score(y_true, sim_pred2) - roc_auc_score(y_true, sim_pred1)
        if sim_delta >= observed_delta: count_exceed += 1
    return (count_exceed + 1) / (n_permutations + 1), observed_delta

def get_discrete_metrics(y_true, y_pred_prob, threshold):
    y_pred = (y_pred_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0
    return acc, prec, sens, f1, npv, spec

def bootstrap_comprehensive(y_true, y_preds, raw_thresholds, n_iterations=1000):
    y_true = np.array(y_true)
    y_preds = np.array(y_preds)
    norm_thresh = {normalize_key(k): v for k, v in raw_thresholds.items()}
    hist_auc, hist_auprc = [], []
    hist_discrete = {tk: { 'acc':[], 'prec':[], 'sens':[], 'f1':[], 'npv':[], 'spec':[] } for tk in norm_thresh.keys()}
    np.random.seed(42)
    for _ in range(n_iterations):
        indices = np.random.randint(0, len(y_preds), len(y_preds))
        y_t, y_p = y_true[indices], y_preds[indices]
        if len(np.unique(y_t)) < 2: continue
        hist_auc.append(roc_auc_score(y_t, y_p)); hist_auprc.append(average_precision_score(y_t, y_p))
        for tk, tv in norm_thresh.items():
            a, p, s, f, n, sp = get_discrete_metrics(y_t, y_p, tv)
            hist_discrete[tk]['acc'].append(a); hist_discrete[tk]['prec'].append(p); hist_discrete[tk]['sens'].append(s)
            hist_discrete[tk]['f1'].append(f); hist_discrete[tk]['npv'].append(n); hist_discrete[tk]['spec'].append(sp)
    results = {'auroc': (np.mean(hist_auc), np.percentile(hist_auc, 2.5), np.percentile(hist_auc, 97.5)),
               'auprc': (np.mean(hist_auprc), np.percentile(hist_auprc, 2.5), np.percentile(hist_auprc, 97.5)),
               'thresholds': {}}
    for tk in norm_thresh.keys():
        results['thresholds'][tk] = {}
        for mk in hist_discrete[tk].keys():
            results['thresholds'][tk][mk] = (np.mean(hist_discrete[tk][mk]), np.percentile(hist_discrete[tk][mk], 2.5), np.percentile(hist_discrete[tk][mk], 97.5))
    return results

def predict_from_bundle(bundle, X_raw):
    # For exp_9, features include latents and ecg_metrics, preprocessor handles them correctly
    X_aligned = align_features(X_raw, bundle['feature_names'])
    X_processed = bundle['scaler'].transform(X_aligned)
    preds = bundle['model'].predict_proba(X_processed)[:, 1]
    return preds, bundle['thresholds']

def fmt_ci(stat_slice): return f"{stat_slice[0]:.3f} ({stat_slice[1]:.3f}-{stat_slice[2]:.3f})"

def print_comprehensive_report(stats_0, stats_imp, stats_ext):
    print("\n" + "="*110)
    print(f"{'BOOTSTRAP 95% CI GRID COMPARISON':^110}")
    print("="*110)
    print(f"\n{'Metric':<15} | {'Model 0 (Baseline)':<28} | {'Exp 8 (Improved)':<28} | {'Exp 9 (EXTREME)':<28}")
    print("-" * 110)
    print(f"{'AUROC':<15} | {fmt_ci(stats_0['auroc']):<28} | {fmt_ci(stats_imp['auroc']):<28} | {fmt_ci(stats_ext['auroc']):<28}")
    print(f"{'AUPRC':<15} | {fmt_ci(stats_0['auprc']):<28} | {fmt_ci(stats_imp['auprc']):<28} | {fmt_ci(stats_ext['auprc']):<28}")
    
    calibration_points = {
        'youden':   'Youden Index',
        'f1':       'F1-score',
        'spec99':   '99% Specificity',
        'spec99_5': '99.5% Specificity',
    }
    for tk_internal, tk_pretty in calibration_points.items():
        if tk_internal not in stats_ext['thresholds']: continue
        print(f"\n--- CALIBRATION POINT: {tk_pretty} ---")
        print(f"{'Metric':<15} | {'Model 0 (Baseline)':<28} | {'Exp 8 (Improved)':<28} | {'Exp 9 (EXTREME)':<28}")
        print("-" * 110)
        for mk in ['acc', 'prec', 'sens', 'f1', 'spec']:
            m_label = {'acc':'Accuracy','prec':'Precision','sens':'Sensitivity','f1':'F1 Score','spec':'Specificity'}[mk]
            v0 = fmt_ci(stats_0['thresholds'][tk_internal][mk]) if tk_internal in stats_0['thresholds'] else "N/A"
            v8 = fmt_ci(stats_imp['thresholds'][tk_internal][mk]) if tk_internal in stats_imp['thresholds'] else "N/A"
            vext = stats_ext['thresholds'][tk_internal][mk]

            win = ""
            if tk_internal in stats_0['thresholds']:
                if vext[1] > stats_0['thresholds'][tk_internal][mk][2]: win = " [***WIN***]"

            print(f"{m_label:<15} | {v0:<28} | {v8:<28} | {fmt_ci(vext)}{win}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="/gscratch/cardss/nksp2/daklagwats/backup/master_copy/with_embeddings/deident_temporal_val_with_embeddings.csv")
    parser.add_argument("--m0_path", default="/gscratch/cardss/nksp2/daklagwats/exp_1/lasso_logreg_bundle.joblib")
    parser.add_argument("--m8_path", default="/gscratch/cardss/nksp2/daklagwats/exp_8/expo_8_improved/bundle_model_improved/lasso_logreg_bundle.joblib")
    parser.add_argument("--m9_path", default="/gscratch/cardss/nksp2/daklagwats/exp_9/expo_9_extreme/bundle_model_extreme/lasso_logreg_bundle.joblib")
    args = parser.parse_args()
    
    df = pd.read_csv(args.data_path)
    label_col = "CardiacArrest1_structured" if "CardiacArrest1_structured" in df.columns else "y_true"
    
    print("Loading bundles...")
    b0, b8, b9 = load_bundle(args.m0_path), load_bundle(args.m8_path), load_bundle(args.m9_path)
    all_f = list(set(b0['feature_names']) | set(b8['feature_names']) | set(b9['feature_names']))
    
    df = df.dropna(subset=[label_col] + all_f)
    print(f"Validation rows after filtering: {len(df)}")
    X, y = df, df[label_col].values
    
    print("Computing predictions...")
    p0, t0 = predict_from_bundle(b0, X)
    p8, t8 = predict_from_bundle(b8, X)
    p9, t9 = predict_from_bundle(b9, X)

    # Inject 99.5% specificity threshold (computed from ROC on validation data)
    print("Computing 99.5% specificity thresholds...")
    t0['99.5% Specificity'] = find_spec_threshold(y, p0, target_specificity=0.995)
    t8['99.5% Specificity'] = find_spec_threshold(y, p8, target_specificity=0.995)
    t9['99.5% Specificity'] = find_spec_threshold(y, p9, target_specificity=0.995)
    print(f"  M0  threshold @ 99.5% spec: {t0['99.5% Specificity']:.4f}")
    print(f"  Exp8 threshold @ 99.5% spec: {t8['99.5% Specificity']:.4f}")
    print(f"  Exp9 threshold @ 99.5% spec: {t9['99.5% Specificity']:.4f}")

    print("Running Bootstrap...")
    s0 = bootstrap_comprehensive(y, p0, t0)
    s8 = bootstrap_comprehensive(y, p8, t8)
    s9 = bootstrap_comprehensive(y, p9, t9)
    
    print_comprehensive_report(s0, s8, s9)
    
    p_val, d = permutation_test_roc(y, p0, p9, 1000)
    print(f"\nAUROC Delta (Extreme vs M0): +{d:.4f} | P-Value: {p_val:.4f}")

if __name__ == '__main__': main()
