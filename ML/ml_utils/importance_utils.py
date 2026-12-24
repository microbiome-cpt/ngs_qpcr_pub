import math
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import (
    average_precision_score, brier_score_loss, roc_auc_score,
    accuracy_score, precision_recall_fscore_support, 
    balanced_accuracy_score, log_loss, precision_score,
    recall_score, f1_score, confusion_matrix
)
from sklearn.utils import check_random_state
from sklearn.svm import SVC



def save_feature_importances(model, feature_names, out_prefix: str, class_names=None, positive_index=None):
    """Export native importance or equally weighted multiclass coefficient magnitudes."""
    details = None
    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_, dtype=float)
        method = "feature_importances_"
    elif hasattr(model, "coef_"):
        coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))
        if coef.ndim != 2:
            raise ValueError(f"Unexpected coefficient shape {coef.shape}")
        classes = list(model.classes_) if class_names is None else list(class_names)
        if len(classes) == 2 and len(coef) == 1:
            # Binary sklearn coefficients point towards model.classes_[1].
            reverse = positive_index is not None and model.classes_[0] == positive_index
            importance = -coef[0] if reverse else coef[0]
            method = "signed_coefficient"
        else:
            if isinstance(model, SVC):
                labels = [f"{a} vs {b}" for a, b in combinations(classes, 2)]
                unit = "class_pair"
            else:
                labels = classes
                unit = "class"
            if len(labels) != len(coef):
                raise ValueError(f"Expected {len(labels)} coefficient rows, got {len(coef)}")
            importance = np.mean(np.abs(coef), axis=0)
            method = f"mean_absolute_coefficient_by_{unit}"
            details = labels, unit, coef
    else:
        return "unavailable"

    names = list(feature_names) if feature_names is not None else [
        f"f{i}" for i in range(len(importance))
    ]
    if importance.shape != (len(names),) or not np.isfinite(importance).all():
        raise ValueError(f"Invalid feature importance for {len(names)} features: {importance.shape}")
    pd.DataFrame({"feature": names, "importance": importance}).to_csv(
        f"{out_prefix}_feature_importances.csv", index=False
    )
    if details is not None:
        labels, unit, coef = details
        pd.DataFrame({
            "feature": np.tile(names, len(labels)),
            unit: np.repeat(labels, len(names)),
            "coefficient": coef.ravel(),
        }).to_csv(f"{out_prefix}_coefficients_by_{unit}.csv", index=False)
    return method


def compute_basic_metrics(y_true, proba, pred=None):
    m = {}
    try:
        if proba.ndim == 1 or proba.shape[1] == 1:
            p = proba.ravel()
            m["roc_auc"] = roc_auc_score(y_true, p)
            m["pr_auc"] = average_precision_score(y_true, p)
            m["brier"] = brier_score_loss(y_true, p)
        else:
            m["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovo")
            m["pr_auc"] = np.nan
            bs = np.mean(np.sum((proba - np.eye(proba.shape[1])[y_true]) ** 2, axis=1))
            m["brier"] = bs
    except Exception:
        m["roc_auc"] = np.nan
        m["pr_auc"] = np.nan
        m["brier"] = np.nan
    if pred is not None:
        m["accuracy"] = np.mean(pred == y_true)
    return m


def compute_multiclass_metrics(y_true, y_proba, class_names, pred=None):
    """
    Compute comprehensive multiclass metrics including calibration
    
    Args:
        y_true: True labels (1D array)
        y_proba: Predicted probabilities (2D array, shape: [n_samples, n_classes])  
        class_names: List of class names
    
    Returns:
        dict: Comprehensive metrics dictionary
    """
    y_pred = np.argmax(y_proba, axis=1) if pred is None else np.asarray(pred).ravel()
    n_classes = len(class_names)
    
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    weighted_precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    try:
        logloss = log_loss(y_true, y_proba)
    except:
        logloss = np.nan
    
    try:
        if n_classes == 2:
            roc_auc_ovr = roc_auc_score(y_true, y_proba[:, 1])
            roc_auc_macro = roc_auc_ovr
        else:
            roc_auc_ovr = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
            roc_auc_macro = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
    except:
        roc_auc_ovr = np.nan
        roc_auc_macro = np.nan
    
    pr_auc_scores = []
    for i in range(n_classes):
        y_binary = (y_true == i).astype(int)
        if len(np.unique(y_binary)) > 1:
            pr_auc_i = average_precision_score(y_binary, y_proba[:, i])
            pr_auc_scores.append(pr_auc_i)
        else:
            pr_auc_scores.append(0.0)
    
    macro_pr_auc = np.mean(pr_auc_scores)
    weighted_pr_auc = np.average(pr_auc_scores, weights=support)
    
    macro_ece = multiclass_expected_calibration_error(y_true, y_proba)
    
    y_true_onehot = np.eye(n_classes)[y_true]
    brier_score = np.mean(np.sum((y_proba - y_true_onehot) ** 2, axis=1))
    
    max_proba = np.max(y_proba, axis=1)
    confidence_mean = np.mean(max_proba)
    confidence_std = np.std(max_proba)
    
    per_class_metrics = {}
    for i, class_name in enumerate(class_names):
        per_class_metrics[class_name] = {
            'precision': precision[i],
            'recall': recall[i], 
            'f1': f1[i],
            'support': int(support[i]),
            'roc_auc': roc_auc_score((y_true == i).astype(int), y_proba[:, i]) 
                      if len(np.unique((y_true == i).astype(int))) > 1 else 0.0,
            'pr_auc': pr_auc_scores[i]
        }
    
    cm = confusion_matrix(y_true, y_pred)
    
    metrics_dict = {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'macro_roc_auc': roc_auc_macro,
        'macro_pr_auc': macro_pr_auc,
        
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'weighted_roc_auc': roc_auc_ovr,
        'weighted_pr_auc': weighted_pr_auc,
        
        'log_loss': logloss,
        'brier_score': brier_score,
        
        'macro_ece': macro_ece,
        
        'confidence_mean': confidence_mean,
        'confidence_std': confidence_std,
        
        'per_class': per_class_metrics,
        
        'confusion_matrix': cm.tolist(),
        'class_names': class_names,
        'support': support.tolist(),
    }
    
    return metrics_dict


def save_calibration_table(y_true, proba, bins=10, out_csv=None):
    try:
        p = proba[:, 1] if proba.ndim == 2 else proba.ravel()
        cuts = np.linspace(0, 1, bins + 1)
        idx = np.maximum(1, np.digitize(p, cuts, right=True))
        rows = []
        for b in range(1, bins + 1):
            mask = idx == b
            if mask.any():
                rows.append({
                    "bin": b,
                    "p_mean": float(p[mask].mean()),
                    "y_rate": float(y_true[mask].mean()),
                    "count": int(mask.sum()),
                })

        df = pd.DataFrame(rows)
        if out_csv:
            df.to_csv(out_csv, index=False)
        return df
    except Exception:
        return None


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> Optional[float]:
    """Binary Expected Calibration Error"""
    try:
        p = proba[:, 1] if proba.ndim == 2 else proba.ravel()
        bins = np.linspace(0, 1, n_bins + 1)
        idx = np.maximum(1, np.digitize(p, bins, right=True))
        ece = 0.0
        for b in range(1, n_bins + 1):
            mask = idx == b
            if not mask.any():
                continue
            conf = p[mask].mean()
            acc = (y_true[mask] == 1).mean()
            w = mask.mean()
            ece += w * abs(acc - conf)
        return float(ece)
    except Exception:
        return None


def multiclass_expected_calibration_error(y_true, y_proba, n_bins=10):
    """
    Compute macro-averaged Expected Calibration Error for multiclass
    """
    n_classes = y_proba.shape[1]
    ece_values = []
    
    for k in range(n_classes):
        y_binary = (y_true == k).astype(int)
        p_k = y_proba[:, k]
        
        if len(np.unique(y_binary)) > 1:
            try:
                p_k_2d = np.column_stack([1 - p_k, p_k])
                ece_k = expected_calibration_error(y_binary, p_k_2d, n_bins)
                if ece_k is not None:
                    ece_values.append(ece_k)
            except:
                continue
    
    return float(np.nanmean(ece_values)) if ece_values else 0.0


def probability_shap(model, X, feature_names, *, seed=42, rounds=8, background_size=16):
    """Explain every class on the probability scale using antithetic permutations."""
    import shap
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(feature_names) or not np.isfinite(X).all():
        raise ValueError("SHAP input must be finite and match the feature names")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X), min(background_size, len(X)), replace=False)
    background = X[indices]

    class ExactMatchMasker(shap.maskers.Independent):
        def invariants(self, x):
            # Tiny relative abundances can be distinct even when np.isclose is true.
            return self.data == x

    masker = ExactMatchMasker(background, max_samples=len(background))
    # SHAP's permutation implementation seeds NumPy's global RNG.
    state = np.random.get_state()
    try:
        explainer = shap.PermutationExplainer(
            model.predict_proba, masker, feature_names=list(feature_names), seed=seed
        )
        explanation = explainer(X, max_evals=rounds * (2 * X.shape[1] + 1), silent=True)
    finally:
        np.random.set_state(state)
    values = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values)
    probabilities = model.predict_proba(X)
    if values.shape != (*X.shape, probabilities.shape[1]) or base.shape != probabilities.shape:
        raise ValueError(f"Unexpected SHAP dimensions: {values.shape}, {base.shape}")
    reconstructed = base + values.sum(axis=1)
    if not np.isfinite(reconstructed).all() or not np.allclose(
            reconstructed, probabilities, atol=1e-6, rtol=1e-5):
        raise ValueError("SHAP contributions do not reconstruct predict_proba")
    return values, base, indices, float(np.max(np.abs(reconstructed - probabilities)))


def save_probability_shap(model, X, feature_names, classes, prefix, sample_ids, seed):
    values, base, indices, error = probability_shap(model, X, feature_names, seed=seed)
    if values.shape[2] != len(classes):
        raise ValueError("SHAP class count does not match the label encoder")
    per_class = np.abs(values).mean(axis=0)
    scores = per_class.mean(axis=1)
    ranking = pd.DataFrame({"shap_feature": feature_names, "mean_abs_shap": scores})
    for k, label in enumerate(classes):
        ranking[f"mean_abs_shap_{label}"] = per_class[:, k]
    ranking = ranking.sort_values("mean_abs_shap", ascending=False, kind="stable")
    ranking.head(20).to_csv(f"{prefix}_shap_top20.csv", index=False)
    ranking.to_csv(f"{prefix}_shap_all.csv", index=False)
    np.savez_compressed(f"{prefix}_shap_values.npz", values=values, base_values=base,
                        features=np.asarray(feature_names, dtype=str),
                        classes=np.asarray(classes, dtype=str), background_indices=indices,
                        sample_ids=np.asarray(sample_ids, dtype=str))
    return {"method": "PermutationExplainer", "output": "predict_proba",
            "samples": len(X), "features": len(feature_names), "classes": list(classes),
            "background_size": len(indices), "seed": seed, "max_additivity_error": error}


def conditional_group_permutation_importance(
    estimator, X, y, groups, scorer, n_repeats=3, rng=None
):
    rng = check_random_state(rng)
    base_score = scorer(estimator, X, y)
    results = []
    for g_idx, inds in enumerate(groups):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(X.shape[0])
            Xp[:, inds] = Xp[perm[:, None], inds]
            drops.append(base_score - scorer(estimator, Xp, y))
        results.append(
            {
                "group": g_idx,
                "features_idx": inds,
                "drop_mean": float(np.mean(drops)),
                "drop_std": float(np.std(drops)),
            }
        )
    df = pd.DataFrame(results).sort_values("drop_mean", ascending=False)
    return df


def safe_auc_scorer(estimator, X, y, positive_index):
    try:
        proba = estimator.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            column = list(estimator.classes_).index(positive_index)
            return float(roc_auc_score(y == positive_index, proba[:, column]))
        return float(roc_auc_score(y, proba, multi_class="ovo"))
    except Exception:
        return float("nan")


def _mean_std_ci(vals, alpha=0.05):
    vals = [float(v) for v in vals if np.isfinite(v)]
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, (np.nan, np.nan)
    if n == 1:
        return vals[0], np.nan, (np.nan, np.nan)
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1))
    tcrit = float(t.ppf(1 - alpha / 2, df=n - 1))
    half = tcrit * s / math.sqrt(n)
    lo, hi = max(0.0, m - half), min(1.0, m + half)
    return m, s, (lo, hi)


def _fmt(m, s, ci):
    return f"{m:.3f} ± {s:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
