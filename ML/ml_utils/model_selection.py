import os, inspect
if os.getenv("ML_THREADS_ONE","0")=="1":
    os.environ["OMP_NUM_THREADS"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    os.environ["MKL_NUM_THREADS"]="1"
    os.environ["NUMEXPR_NUM_THREADS"]="1"
import platform
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import argparse

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    accuracy_score, 
    precision_recall_fscore_support,
    balanced_accuracy_score,
    precision_recall_curve,
)
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


from ml_utils.transforms import SafeSMOTE, build_preprocessor
from ml_utils.io_utils import (
    load_data,
    patient_groups,
    encode_target,
    select_feature_blocks,
)
from ml_utils.models import iter_model_specs
from ml_utils.importance_utils import (
    compute_basic_metrics,
    compute_multiclass_metrics,
    save_feature_importances,
    save_probability_shap,
    save_calibration_table,
    expected_calibration_error,
    conditional_group_permutation_importance,
    safe_auc_scorer,
    _mean_std_ci,
    _fmt,
)


def log(msg: str):
    """Print timestamped log message."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def make_pipe(pre, estimator, seed, use_smote=False):
    steps = [("pre", pre)]
    if use_smote:
        steps.append(("smote", SafeSMOTE(random_state=seed)))
    if isinstance(estimator, QuadraticDiscriminantAnalysis):
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def per_class_and_macro(y_true, y_pred, n_classes: int) -> Dict[str, Any]:
    """Compute per-class and macro-averaged precision, recall, F1."""
    P, R, F1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), zero_division=0
    )
    return {
        "P": P.astype(float),
        "R": R.astype(float),
        "F1": F1.astype(float),
        "P_macro": float(np.nanmean(P)),
        "R_macro": float(np.nanmean(R)),
        "F1_macro": float(np.nanmean(F1)),
    }


def expand_inputs(paths):
    files = []
    for path in paths:
        if not path.is_dir():
            files.append(path)
            continue
        batch = sorted(csv for csv in path.glob("*.csv") if csv.is_file())
        if not batch:
            raise ValueError(f"No eligible CSV files in {path}")
        files.extend(batch)
    return files


def resolve_columns(path, columns, target, identifier):
    tags = set(path.stem.lower().split("."))
    if target == "auto":
        candidates = {"Disease", "Заболевание", "Method", "KitType"}
        if "met" in tags:
            candidates &= {"Method", "KitType"}
        if "dis" in tags:
            candidates &= {"Disease", "Заболевание"}
        matches = candidates.intersection(columns)
        if len(matches) != 1:
            raise ValueError(f"{path.name}: cannot determine target. Specify --target-col.")
        target = matches.pop()
    if target == "Disease" and target not in columns and "Заболевание" in columns:
        target = "Заболевание"
    if identifier == "auto":
        matches = {"SampleID", "Sample", "Name", "PatientID"}.intersection(columns)
        if "PatientID" in matches:
            identifier = "PatientID"
        elif len(matches) == 1:
            identifier = matches.pop()
        else:
            raise ValueError(f"{path.name}: cannot determine group ID. Specify --id-col.")
    if target not in columns or identifier not in columns or target == identifier:
        raise ValueError(f"{path.name}: invalid --target-col {target} or --id-col {identifier}")
    return target, identifier


def data_loading_and_preprocessing(csv_path: Path, args) -> Dict[str, Any]:
    log("Loading data")
    df = load_data(csv_path).dropna(how="all").reset_index(drop=True)

    log("Encoding target")
    y, le, target_resolved = encode_target(df, args.target_col)
    class_names = [str(c) for c in le.classes_]

    log("Selecting feature blocks")
    micro_cols, covs = select_feature_blocks(
        df, target_resolved, args.id_col, args.exclude_cols,
        include_covariates=getattr(args, "include_covariates", ()),
    )
    log(f"Training covariates: {', '.join(covs) or 'none'}")

    if args.id_col not in df.columns:
        raise ValueError(f"id-col '{args.id_col}' not found in {csv_path.name}")
    groups = patient_groups(df, args.id_col)
    log(f"Grouped {len(df)} samples into {len(np.unique(groups))} patients")

    norm = args.norm.upper()
    log(f"Building preprocessor for norm={norm}")
    # Infer scale from study conventions, never from held-out abundance values.
    scale = getattr(args, "qpcr_scale", "auto")
    qpcr = any(col.startswith(("PCR_", "GE_GR_")) for col in micro_cols)
    absolute_qpcr = qpcr and (
        scale == "absolute" or (scale == "auto" and "_rel" not in csv_path.stem.lower())
    )
    log10_pseudocount = 1.0 if absolute_qpcr else 1e-6
    if norm == "LOG10":
        log(f"log10 pseudocount: {log10_pseudocount:g}")
    pre = build_preprocessor(
        norm=args.norm,
        micro_cols=micro_cols,
        covariate_cols=covs,
        deicode_components=args.deicode_components,
        corr_threshold=args.corr_threshold,
        prefer=args.prefer,
        log10_pseudocount=log10_pseudocount,
    )
    return {
        "df": df,
        "y": y,
        "groups": groups,
        "class_names": class_names,
        "pre": pre,
        "norm": norm,
        "micro_cols": micro_cols,
        "covs": covs,
        "label_encoder": le,
    }


def parse_metric_and_group(token):
    if '[' in token and token.endswith(']'):
        metric = token[:token.index('[')].strip()
        group = token[token.index('[')+1:-1].strip()
        return metric, group
    else:
        return token.strip(), None


def _find_best_threshold(y_true, y_scores, metric_type="f1", min_precision=None):
    if len(np.unique(y_true)) < 2:
        return 0.5

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)

    if metric_type == "f1":
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)

        if min_precision is not None:
            valid_mask = precisions >= min_precision
            if np.any(valid_mask):
                valid_f1 = f1_scores[valid_mask]
                valid_thresholds = thresholds[valid_mask[:-1]]
                if len(valid_thresholds) > 0:
                    best_idx = np.argmax(valid_f1)
                    return valid_thresholds[best_idx]

        if len(thresholds) > 0:
            best_idx = np.argmax(f1_scores[:-1])
            return thresholds[best_idx]

    elif metric_type == "recall":
        # The last PR point has no corresponding decision threshold.
        valid = np.flatnonzero(precisions[:-1] >= min_precision)
        if not valid.size:
            raise ValueError(f"No training threshold reaches precision >= {min_precision}")
        best = valid[recalls[valid] == recalls[valid].max()]
        return thresholds[best[np.argmax(precisions[best])]]

    return 0.5

def resolve_scoring(args, micro_cols, label_encoder):
    """Resolve one dataset without changing CLI defaults for subsequent files."""
    local = argparse.Namespace(**vars(args))
    classes = list(label_encoder.classes_)
    local.scoring_mode = "auto" if args.scoring == "auto" else "manual"
    if local.scoring_mode == "auto":
        if args.target_col in {"Disease", "Заболевание"}:
            local.scoring = "macro_pr_auc+macro_f1"
        elif args.target_col in {"Method", "KitType"}:
            pcr = any(c.startswith(("PCR_", "GE_GR_")) for c in micro_cols)
            ngs = any(c.startswith(("k_", "p_", "c_", "o_", "f_", "g_", "s_"))
                      for c in micro_cols)
            if pcr == ngs:
                raise ValueError("Ambiguous PCR/NGS features. Specify --scoring explicitly.")
            local.scoring = "roc_auc+f1" if pcr else "pr_auc+f1"
        else:
            raise ValueError(f"Unknown target {args.target_col!r}. Specify --scoring explicitly.")
    if local.main_group is None:
        local.main_group = next((c for c in ("FS", "Fast DNA Stool") if c in classes), None)
    local.positive_class = None
    if len(classes) == 2:
        # A uniquely named scoring target also determines the default for
        # unqualified metrics and binary reports. Macro scores stay symmetric.
        named = {group if group in classes else group.strip("()")
                 for mode, _, group, _ in get_custom_scorer(local.scoring, label_encoder, None).metrics
                 if mode == "group" and group}
        if args.main_group is None and len(named) == 1:
            local.main_group = named.pop()
        positive = local.main_group or max(classes)
        if positive not in classes:
            positive = positive.strip("()")
        if positive not in classes:
            raise ValueError(f"Invalid --main_group, expected one of {classes}")
        local.positive_class = str(positive)
    scorer = get_custom_scorer(local.scoring, label_encoder, local.main_group)
    for mode, _, group, _ in scorer.metrics:
        if mode == "group" and (not group or
                                (group not in classes and group.strip("()") not in classes)):
            raise ValueError(f"Invalid scoring class {group!r}. Use --main_group or "
                             f"metric[ClassName] with one of {classes}")
    if all(mode == "macro" for mode, *_ in scorer.metrics):
        local.main_group = None
    return local


def encoded_probabilities(estimator, X, n_classes):
    """Align predict_proba columns with the integer labels used by LabelEncoder."""
    probabilities = np.asarray(estimator.predict_proba(X))
    labels = np.asarray(estimator.classes_)
    order = np.argsort(labels)
    if probabilities.shape != (len(X), n_classes) or not np.array_equal(labels[order], np.arange(n_classes)):
        raise ValueError("Expected a probability column for each encoded class")
    return probabilities[:, order]


def get_custom_scorer(scoring_arg, label_encoder, main_group):
    tokens = scoring_arg.split("+")
    parsed_metrics = []
    
    def _parse_token(tok):
        tok = tok.strip()
        weight = 1.0
        
        if "*" in tok:
            tok, w_str = tok.rsplit("*", 1)
            weight = float(w_str)
            tok = tok.strip()
        
        if tok.startswith("macro_"):
            metric = tok[len("macro_"):]
            return ("macro", metric, None, weight)
        
        if "[" in tok and "]" in tok:
            metric = tok.split("[")[0].strip()
            group = tok.split("[")[1].split("]")[0].strip()
            return ("group", metric, group, weight)
        
        return ("group", tok, main_group, weight)

    for token in tokens:
        parsed_metrics.append(_parse_token(token))
    
    def _metric_value(metric, y_bin, y_pred_bin, y_scores, threshold):
        if len(np.unique(y_bin)) < 2:
            return 0.0
        
        if metric == "roc_auc":
            return roc_auc_score(y_bin, y_scores)
        elif metric == "pr_auc":
            return average_precision_score(y_bin, y_scores)
        elif metric == "f1":
            return f1_score(y_bin, y_pred_bin, zero_division=0)
        elif metric == "f1_tuned":
            if threshold is None:
                raise ValueError("f1_tuned requires a threshold fitted on training patients")
            y_pred_tuned = (y_scores >= threshold).astype(int)
            return f1_score(y_bin, y_pred_tuned, zero_division=0)
        elif metric == "precision":
            return precision_score(y_bin, y_pred_bin, zero_division=0)
        elif metric == "recall":
            return recall_score(y_bin, y_pred_bin, zero_division=0)
        elif metric == "recall_tuned":
            if threshold is None:
                raise ValueError("recall_tuned requires a threshold fitted on training patients")
            y_pred_tuned = (y_scores >= threshold).astype(int)
            return recall_score(y_bin, y_pred_tuned, zero_division=0)
        elif metric == "accuracy":
            return accuracy_score(y_bin, y_pred_bin)
        elif metric == "balanced_accuracy":
            return balanced_accuracy_score(y_bin, y_pred_bin)
        else:
            raise ValueError(f"Unknown metric {metric}")
    
    class CustomScorer:
        def __init__(self, metrics):
            self.metrics = metrics
        
        def __call__(self, estimator, X, y_true, **kwargs):
            vals, weights = [], []
            proba = encoded_probabilities(estimator, X, len(label_encoder.classes_))
            y_pred = estimator.predict(X)
            classes = label_encoder.classes_
            thresholds = getattr(estimator, "training_thresholds_", {})
            
            for mode, metric, group_or_none, weight in self.metrics:
                limits = thresholds.get(metric, {})
                if mode == "group":
                    if group_or_none in classes:
                        grp_idx = label_encoder.transform([group_or_none])[0]
                    elif group_or_none.strip("()") in classes:
                        grp_idx = label_encoder.transform([group_or_none.strip("()")])[0]
                    else:
                        raise ValueError(f"Group '{group_or_none}' not found in classes: {list(classes)}")
                    
                    y_bin = (y_true == grp_idx).astype(int)
                    y_pred_bin = (y_pred == grp_idx).astype(int)
                    y_scores = proba[:, grp_idx]
                    
                    val = _metric_value(metric, y_bin, y_pred_bin, y_scores,
                                        limits.get(str(classes[grp_idx])))
                
                elif mode == "macro":
                    per_class_vals = []
                    for k, class_label in enumerate(classes):
                        y_bin = (y_true == k).astype(int)
                        y_pred_bin = (y_pred == k).astype(int)
                        y_scores = proba[:, k]
                        
                        class_val = _metric_value(metric, y_bin, y_pred_bin, y_scores,
                                                  limits.get(str(class_label)))
                        per_class_vals.append(class_val)
                    
                    val = float(np.nanmean(per_class_vals))
                
                vals.append(val)
                weights.append(weight)
            
            return float(np.average(vals, weights=weights))
    
    return CustomScorer(parsed_metrics)


def build_model_specs(
    seed: int, skip: List[str]
) -> List[Tuple[str, Any, Dict[str, Any]]]:
    return [
        (n, e, g)
        for (n, e, g) in iter_model_specs(seed=seed)
        if n not in (set(skip) if skip else set())
    ]


def smote_counts(pipe, n_classes):
    sampler = pipe.named_steps["smote"]
    counts = {"neighbors": sampler.effective_k_}
    for k in range(n_classes):
        counts[f"before_{k}"] = sampler.before_.get(k, 0)
        counts[f"after_{k}"] = sampler.after_.get(k, 0)
    return counts


def smote_report(counts, classes):
    before = {str(c): int(counts[f"before_{k}"]) for k, c in enumerate(classes)}
    after = {str(c): int(counts[f"after_{k}"]) for k, c in enumerate(classes)}
    added = sum(after.values()) - sum(before.values())
    skipped = [c for c, n in before.items() if n == 1 and n < max(before.values())]
    status = "applied" if added else "already_balanced"
    if skipped:
        status = "partial" if added else "insufficient_samples"
    return {"status": status, "k_neighbors": int(counts["neighbors"]) or None,
            "before": before, "after": after, "synthetic": added,
            "skipped_singletons": skipped}


def fitted_balance(est, classes):
    if isinstance(est, CalibratedClassifierCV):
        return {"calibration_folds": [
            {"fold": i, **fitted_balance(item.estimator, classes)}
            for i, item in enumerate(est.calibrated_classifiers_, 1)
        ]}
    return smote_report(smote_counts(est, len(classes)), classes)


def grouped_splits(X, y, groups, classes, n_splits, seed, stage):
    """Randomize group order, never the class histograms detached from their groups."""
    groups = np.asarray(groups)
    y = np.asarray(y)
    patients, codes = np.unique(groups, return_inverse=True)
    if not 2 <= n_splits <= len(patients):
        raise ValueError(f"{stage}: cannot form {n_splits} folds from {len(patients)} patients")
    # Work around the StratifiedGroupKFold shuffle bug in sklearn < 1.8.
    shuffled_ids = np.random.RandomState(seed).permutation(len(patients))[codes]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    splits = list(cv.split(X, y, shuffled_ids))
    names = list(map(str, classes))
    totals = np.bincount(y, minlength=len(names))
    expected = totals / len(y)
    seen = np.zeros(len(y), dtype=int)
    rows = []
    for fold, (train, val) in enumerate(splits, 1):
        overlap = np.intersect1d(groups[train], groups[val])
        if overlap.size:
            raise ValueError(f"{stage} fold {fold}: {overlap.size} patients in both partitions")
        seen[val] += 1
        row = {"fold": fold, "patient_overlap": int(overlap.size)}
        for part, idx in (("train", train), ("validation", val)):
            counts = np.bincount(y[idx], minlength=len(names))
            minimum = 2 if stage == "inner" else 1
            if np.any(counts < minimum):
                raise ValueError(f"{stage} fold {fold} {part}: need at least {minimum} "
                                 f"samples per class, got {dict(zip(names, counts.tolist()))}")
            ratios = counts / len(idx)
            factor = 1 if part == "validation" else n_splits - 1
            # An indivisible patient may force counts outside floor/ceil of an equal share.
            uneven = np.abs(counts * n_splits - totals * factor) >= n_splits
            row[part] = {
                "samples": len(idx), "patients": len(np.unique(groups[idx])),
                "counts": dict(zip(names, counts.tolist())),
                "fractions": dict(zip(names, ratios.tolist())),
                "max_deviation_pp": float(100 * np.max(np.abs(ratios - expected))),
                "outside_equal_share": [name for name, flag in zip(names, uneven) if flag],
            }
        rows.append(row)
    if len(splits) != n_splits or not np.all(seen == 1):
        raise ValueError(f"{stage}: each sample must be validated exactly once")
    return splits, rows


def calibrate(est, X_tr, y_tr, groups_tr, args, classes, audit):
    if os.getenv("CALIB", "0") != "0":
        splits, audit["calibration_distribution"] = grouped_splits(
            X_tr, y_tr, groups_tr, classes, int(os.getenv("CALIB_FOLDS", "3")),
            args.seed, "calibration")
        param = "estimator" if "estimator" in inspect.signature(CalibratedClassifierCV).parameters else "base_estimator"
        kwargs = {
            param: est,
            "method": os.getenv("CALIB_METHOD", "isotonic"),
            "cv": splits,
        }
        est = CalibratedClassifierCV(**kwargs)
        est.fit(X_tr, y_tr)
    return est


def training_thresholds(pipe, splits, X, y, groups, args, metrics, class_names, calibrated, audit):
    """Estimate a fixed threshold per requested class from held-out training patients."""
    classes = list(class_names)
    targets = {}
    for mode, metric, group, _ in metrics:
        if metric in ("f1_tuned", "recall_tuned"):
            indices = targets.setdefault(metric, set())
            if mode == "macro":
                indices.update(range(len(classes)))
            else:
                indices.add(classes.index(group if group in classes else group.strip("()")))
    if not targets:
        return {}
    labels, probabilities = [], []
    for tr, va in splits:
        est = clone(pipe)
        if calibrated and os.getenv("CALIB", "0") != "0":
            calibration = {}
            est = calibrate(est, X.iloc[tr], y[tr], groups[tr], args, classes, calibration)
            audit.setdefault("threshold_calibration", []).append(calibration["calibration_distribution"])
        else:
            est.fit(X.iloc[tr], y[tr])
        if args.use_smote:
            audit.setdefault("threshold_folds", []).append(
                {"fold": len(labels) + 1, **fitted_balance(est, classes)}
            )
        probabilities.append(encoded_probabilities(est, X.iloc[va], len(classes)))
        labels.append(y[va])
    truth, scores = np.concatenate(labels), np.vstack(probabilities)
    thresholds = {}
    for metric, indices in targets.items():
        thresholds[metric] = {}
        for k in sorted(indices):
            binary = truth == k
            if binary.all() or not binary.any():
                raise ValueError(f"Insufficient training labels for {classes[k]}")
            threshold = (_find_best_threshold(binary, scores[:, k], "recall", min_precision=0.1)
                         if metric == "recall_tuned" else _find_best_threshold(binary, scores[:, k]))
            thresholds[metric][str(classes[k])] = float(threshold)
    return thresholds


def threshold_predictions(proba, thresholds, classes):
    """Resolve competing positives by largest margin; otherwise use the best untuned class."""
    limits = np.array([thresholds.get(str(c), np.inf) for c in classes])
    margins = proba - limits
    fallback = np.isinf(limits)
    if not fallback.any():
        fallback[:] = True
    return np.where(margins.max(axis=1) >= 0, margins.argmax(axis=1),
                    np.where(fallback, proba, -np.inf).argmax(axis=1))


class ThresholdSearchPipeline(ImbPipeline):
    """GridSearchCV slices patient_ids along with X and y before calling fit."""

    def __init__(self, steps, options, class_names, metrics):
        super().__init__(steps)
        self.options = options
        self.class_names = class_names
        self.metrics = metrics

    def fit(self, X, y, *, patient_ids):
        groups = np.asarray(patient_ids)
        classes = self.class_names
        args = self.options
        # Keep each threshold subfold independent of the inner validation fold.
        support = min(len(np.unique(groups[y == k])) for k in range(len(classes)))
        if support < 2:
            raise ValueError("Threshold tuning needs at least two training patients per class")
        splits, _ = grouped_splits(X, y, groups, classes, min(args.inner_folds, support),
                                   args.seed, "threshold")
        # Plain pipelines avoid recursive threshold fitting. Each clone fits its
        # own preprocessing and optional SMOTE on the subfold training set.
        self.training_thresholds_ = training_thresholds(
            ImbPipeline(self.steps), splits, X, y, groups, args, self.metrics, classes, False, {})
        self.threshold_folds_ = len(splits)
        return super().fit(X, y)


def select_inner(X, y, groups, pre, model_specs, args, label_encoder, *, calibrated=False):
    """Compare all families on identical patient splits, then refit only the winner."""
    n_classes = len(label_encoder.classes_)
    if np.unique(y).size != n_classes:
        raise ValueError("Training partition lacks a target class")
    n_splits = min(args.inner_folds, len(np.unique(groups)), max(2, np.bincount(y).min()))
    splits, distribution = grouped_splits(
        X, y, groups, label_encoder.classes_, n_splits, args.seed, "inner")
    scorer = get_custom_scorer(args.scoring, label_encoder, args.main_group)

    tuned_metrics = {metric for _, metric, _, _ in scorer.metrics
                     if metric in ("f1_tuned", "recall_tuned")}
    tune_thresholds = bool(tuned_metrics)
    audited = args.use_smote or tune_thresholds
    # Return observed counts through cv_results_ even with parallel workers.
    # Only the objective participates in candidate selection.
    def audited_score(estimator, X_val, y_val):
        result = {"objective": scorer(estimator, X_val, y_val)}
        if args.use_smote:
            result.update(smote_counts(estimator, n_classes))
        if tune_thresholds:
            result["threshold_folds"] = estimator.threshold_folds_
            for metric, limits in estimator.training_thresholds_.items():
                key = "threshold" if metric == "f1_tuned" else "recall_threshold"
                for k, label in enumerate(label_encoder.classes_):
                    if label in limits:
                        result[f"{key}_{k}"] = limits[label]
        return result

    winner = None
    scores = {}
    for name, estimator, grid in model_specs:
        model = clone(estimator)
        if n_classes > 2:
            if CatBoostClassifier is not None and isinstance(model, CatBoostClassifier):
                model.set_params(loss_function="MultiClass", eval_metric="MultiClass")
            if XGBClassifier is not None and isinstance(model, XGBClassifier):
                model.set_params(objective="multi:softprob", num_class=n_classes)
        pipe = make_pipe(clone(pre), model, seed=args.seed, use_smote=args.use_smote)
        candidate = (ThresholdSearchPipeline(pipe.steps, args, label_encoder.classes_, scorer.metrics)
                     if tune_thresholds else pipe)
        search = GridSearchCV(candidate, grid or {}, scoring=audited_score if audited else scorer, cv=splits,
                              n_jobs=-1, refit=False)
        try:
            search.fit(X, y, **({"patient_ids": groups} if tune_thresholds else {}))
        except ValueError as exc:
            log(f"Inner search failed for {name}: {exc}")
            continue
        values = search.cv_results_["mean_test_objective" if audited else "mean_test_score"]
        if not np.isfinite(values).any():
            log(f"No finite inner scores for {name}")
            continue
        idx = int(np.argmax(np.where(np.isfinite(values), values, -np.inf)))
        scores[name] = float(values[idx])
        if winner is None or scores[name] > scores[winner[0]]:
            winner = name, pipe, search.cv_results_["params"][idx], search.cv_results_, idx
    if winner is None:
        raise ValueError(f"No valid inner scores. Check models and scoring: {args.scoring}")
    name, pipe, params, results, idx = winner
    pipe.set_params(**params).fit(X, y)
    audit = {"enabled": args.use_smote}
    if args.use_smote:
        classes = label_encoder.classes_
        audit["refit"] = fitted_balance(pipe, classes)
        audit["inner_folds"] = []
        for i in range(len(splits)):
            counts = {key: results[f"split{i}_test_{key}"][idx]
                      for key in smote_counts(pipe, n_classes)}
            audit["inner_folds"].append({"fold": i + 1, **smote_report(counts, classes)})
    # Recall tuning is only a selection criterion. Only F1 tunes outer decisions.
    thresholds = training_thresholds(
        pipe, splits, X, y, groups, args, [term for term in scorer.metrics if term[1] == "f1_tuned"],
        label_encoder.classes_, calibrated, audit
    ).get("f1_tuned", {})
    selection = {"inner_distribution": distribution}
    if tune_thresholds:
        for i, row in enumerate(distribution):
            prefix = f"split{i}_test_"
            row["threshold_folds"] = int(results[prefix + "threshold_folds"][idx])
            for metric in tuned_metrics:
                key = "threshold" if metric == "f1_tuned" else "recall_threshold"
                row[metric.replace("_tuned", "_thresholds")] = {
                    str(label): float(results[prefix + f"{key}_{k}"][idx])
                    for k, label in enumerate(label_encoder.classes_)
                    if prefix + f"{key}_{k}" in results
                }
    if "threshold_calibration" in audit:
        selection["threshold_calibration"] = audit.pop("threshold_calibration")
    return pipe, {**selection, "smote": audit, "f1_thresholds": thresholds, "model": name, "params": params, "inner_scores": scores,
                  "inner_folds_used": len(splits)}


def fit_training_partition(X_tr, y_tr, groups_tr, pre, model_specs, args, label_encoder):
    """Select, refit and optionally calibrate using only the supplied patients."""
    est, selection = select_inner(
        X_tr, y_tr, groups_tr, pre, model_specs, args, label_encoder, calibrated=True
    )
    est = calibrate(est, X_tr, y_tr, groups_tr, args, label_encoder.classes_, selection)
    if args.use_smote and isinstance(est, CalibratedClassifierCV):
        selection["smote"].update(fitted_balance(est, label_encoder.classes_))
    return est, selection


def run_nested_loo(df, y, groups, pre, model_specs, args, label_encoder):
    """Leave out all samples of one patient, scoring accuracy per sample."""
    predictions = np.full(len(y), -1, dtype=int)
    selections = []
    logo = LeaveOneGroupOut()
    total = logo.get_n_splits(groups=groups)
    for fold, (tr, te) in enumerate(logo.split(df, y, groups), 1):
        patient = str(groups[te[0]])
        log(f"LOO {fold}/{total}: selecting family and parameters")
        try:
            est, selection = fit_training_partition(
                df.iloc[tr], y[tr], groups[tr], pre, model_specs, args, label_encoder
            )
        except ValueError as exc:
            raise ValueError(f"LOO fold {fold} (patient {patient}): {exc}") from exc
        if selection["f1_thresholds"]:
            predictions[te] = threshold_predictions(
                encoded_probabilities(est, df.iloc[te], len(label_encoder.classes_)), selection["f1_thresholds"], label_encoder.classes_
            )
        else:
            predictions[te] = np.asarray(est.predict(df.iloc[te])).ravel()
        selections.append({"patient": patient, "samples": len(te),
                           "correct": int(np.sum(predictions[te] == y[te])), **selection})
    if np.any(predictions < 0):
        raise RuntimeError("Incomplete LOO predictions")
    return {"accuracy": float(accuracy_score(y, predictions)), "selections": selections}


def run_nested_cv_and_eval(
    df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    pre,
    model_specs: List[Tuple[str, Any, Dict[str, Any]]],
    class_names=None,
    args=None,
    label_encoder=None,
):
    """Run nested cross-validation and return evaluation results."""
    y_ser = pd.Series(y)
    min_count = int(y_ser.value_counts().min())
    n_outer = min(args.outer_folds, max(2, min_count))
    outer_splits, outer_distribution = grouped_splits(
        df, y, groups, class_names, n_outer, args.seed, "outer")

    n_samples = df.shape[0]
    n_classes_all = int(np.unique(y).size)

    positive_idx = None
    if n_classes_all == 2:
        positive = getattr(args, "positive_class", None) or args.main_group or max(class_names)
        positive_idx = list(class_names).index(positive)

    # Keep both binary outputs: 1 - p can round a small nonzero probability to zero.
    class_proba = np.full((n_samples, n_classes_all), np.nan)
    oof_proba = class_proba if positive_idx is None else class_proba[:, positive_idx]
    oof_pred = np.full(n_samples, np.nan)
    aucs, accs, pr_aucs_macro = [], [], []
    pr_auc_by_class = {k: [] for k in range(n_classes_all)}
    prec_by_class = {k: [] for k in range(n_classes_all)}
    rec_by_class = {k: [] for k in range(n_classes_all)}
    f1_by_class = {k: [] for k in range(n_classes_all)}
    prec_macro_vals, rec_macro_vals, f1_macro_vals = [], [], []


    selections = []
    tuned = {}
    fold_ids = np.zeros(n_samples, dtype=int)
    for fold_id, (tr_idx, va_idx) in enumerate(outer_splits, 1):
        X_tr, y_tr, groups_tr = df.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        est, selection = fit_training_partition(
            X_tr, y_tr, groups_tr, pre, model_specs, args, label_encoder
        )
        selections.append({"fold": fold_id, **selection})
        fold_ids[va_idx] = fold_id
        log(f"Outer fold {fold_id}: inner CV selected {selection['model']}")
        X_va, y_va = df.iloc[va_idx], y[va_idx]
        proba = encoded_probabilities(est, X_va, n_classes_all)
        thresholds = selection["f1_thresholds"]
        if thresholds:
            y_pred = threshold_predictions(proba, thresholds, class_names)
            fold_f1 = {}
            for k, label in enumerate(class_names):
                if label in thresholds:
                    decisions = proba[:, k] >= thresholds[label]
                    if label not in tuned:
                        tuned[label] = np.zeros(n_samples, dtype=bool)
                    tuned[label][va_idx] = decisions
                    fold_f1[label] = float(f1_score(y_va == k, decisions, zero_division=0))
            selections[-1]["outer_f1_tuned"] = fold_f1
        else:
            y_pred = np.asarray(est.predict(X_va)).ravel()

        try:
            if positive_idx is not None:
                auc = roc_auc_score(y_va == positive_idx, proba[:, positive_idx])
            else:
                auc = roc_auc_score(y_va, proba, multi_class="ovo")
        except ValueError:
            auc = np.nan

        pr_fold_vals = []
        for k in range(n_classes_all):
            y_k = y_va == k
            prk = average_precision_score(y_k, proba[:, k]) if y_k.any() else np.nan
            pr_fold_vals.append(prk)
            pr_auc_by_class[k].append(prk)
        prc_macro = float(np.nanmean(pr_fold_vals)) if len(pr_fold_vals) else np.nan

        acc = accuracy_score(y_va, y_pred)

        try:
            prf = per_class_and_macro(y_va, y_pred, n_classes_all)
            for k in range(n_classes_all):
                prec_by_class[k].append(float(prf["P"][k]))
                rec_by_class[k].append(float(prf["R"][k]))
                f1_by_class[k].append(float(prf["F1"][k]))
            prec_macro_vals.append(prf["P_macro"])
            rec_macro_vals.append(prf["R_macro"])
            f1_macro_vals.append(prf["F1_macro"])
        except Exception:
            pass

        aucs.append(float(auc))
        accs.append(float(acc))
        pr_aucs_macro.append(float(prc_macro))

        class_proba[va_idx] = proba
        oof_pred[va_idx] = y_pred


    if not np.isfinite(class_proba).all() or not np.isfinite(oof_pred).all():
        raise RuntimeError("Incomplete outer predictions")
    oof_pred = oof_pred.astype(int)
    if n_classes_all > 2:
        oof_metrics = compute_basic_metrics(y, oof_proba, pred=oof_pred)
        oof_metrics.update(compute_multiclass_metrics(
            y, oof_proba, class_names, pred=oof_pred
        ))
        oof_metrics["pr_auc"] = oof_metrics["macro_pr_auc"]
        oof_metrics["multiclass_ece"] = oof_metrics["macro_ece"]
    else:
        truth = (y == positive_idx).astype(int)
        oof_metrics = compute_basic_metrics(truth, oof_proba, pred=(oof_pred == positive_idx))
        oof_metrics["positive_class"] = class_names[positive_idx]
        oof_metrics["positive_index"] = positive_idx
        oof_metrics["ece"] = expected_calibration_error(truth, oof_proba)
    if tuned:
        oof_metrics["f1_tuned"] = {
            label: float(f1_score(y == k, tuned[label], zero_division=0))
            for k, label in enumerate(class_names) if label in tuned
        }
    oof_metrics["source"] = "pooled_outer_cv"
    oof_metrics["class_names"] = list(class_names)
    oof_metrics["n_samples"] = len(y)
    oof_store = {"proba": oof_proba, "class_proba": class_proba, "pred": oof_pred, "metrics": oof_metrics,
                 "fold": fold_ids, "tuned": tuned}
    evaluation = {
        "outer_distribution": outer_distribution,
        "splitter": "StratifiedGroupKFold with seeded patient ID permutation",
        "seed": args.seed, "sklearn_version": sklearn.__version__,
        "selections": selections,
        "fold_metrics": {
            "auc": aucs,
            "acc": accs,
            "pr_macro": pr_aucs_macro,
            "pr_by_class": pr_auc_by_class,
            "precision_by_class": prec_by_class,
            "recall_by_class": rec_by_class,
            "f1_by_class": f1_by_class,
            "precision_macro": prec_macro_vals,
            "recall_macro": rec_macro_vals,
            "f1_macro": f1_macro_vals,
            "class_names": class_names,
        },
    }
    # Deployment and interpretation only. Outer scores never enter this search.
    final_est, final_selection = select_inner(
        df, y, groups, pre, model_specs, args, label_encoder
    )
    return evaluation, oof_store, final_est, final_selection


def fold_distribution_table(evaluation):
    """One row per class and partition, before any training-only resampling."""
    rows = []
    for outer, selection in zip(evaluation["outer_distribution"], evaluation["selections"]):
        for fold in [outer, *selection["inner_distribution"]]:
            for part in ("train", "validation"):
                data = fold[part]
                for label, count in data["counts"].items():
                    rows.append({
                        "OuterFold": outer["fold"],
                        "InnerFold": "" if fold is outer else fold["fold"],
                        "Partition": part, "Patients": data["patients"],
                        "Samples": data["samples"], "Class": label, "Count": count,
                        "Fraction": data["fractions"][label],
                        "OutsideEqualShare": label in data["outside_equal_share"],
                        "PatientOverlap": fold["patient_overlap"],
                    })
    return pd.DataFrame(rows)


def outer_cv_summary(evaluation, csv_path, args):
    """One row per metric and class, with equal weight for each outer fold."""
    fold = evaluation["fold_metrics"]
    rows = []

    def add(metric, values, label=""):
        mean, sd, (lower, upper) = _mean_std_ci(values)
        rows.append({
            "Dataset": csv_path.name, "Target": args.target_col, "Normalization": args.norm,
            "Metric": metric, "Class": label, "N_folds": int(np.isfinite(values).sum()),
            "Total_folds": len(evaluation["selections"]),
            "Mean": mean, "SD": sd, "CI_lower": lower, "CI_upper": upper,
        })

    for key in ("auc", "acc", "pr_macro", "precision_macro", "recall_macro", "f1_macro"):
        add(key, fold[key])
    for key in ("pr_by_class", "precision_by_class", "recall_by_class", "f1_by_class"):
        for index, label in enumerate(fold["class_names"]):
            add(key, fold[key][index], label)
    for label in fold["class_names"]:
        tuned = [row["outer_f1_tuned"][label] for row in evaluation["selections"]
                 if label in row.get("outer_f1_tuned", {})]
        if tuned:
            add("f1_tuned", tuned, label)
    return pd.DataFrame(rows)


def posthoc_and_reporting(csv_path: Path, args, pack, loo):
    (
        df,
        y,
        groups,
        class_names,
        pre,
        norm,
        micro_cols,
        covs,
        evaluation, best_oof, best_est_full, final_selection,
    ) = pack
    best_name = final_selection["model"]
    best_params = final_selection["params"]

    out_dir = args.output_root / csv_path.stem.replace(".", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.target_col)
    fold_summary = outer_cv_summary(evaluation, csv_path, args)
    fold_summary.to_csv(
        out_dir / f"{csv_path.stem}_{target_tag}_{args.norm}_outer_cv_summary.csv",
        index=False, encoding="utf-8-sig",
    )
    distribution = fold_distribution_table(evaluation)
    distribution.to_csv(
        out_dir / f"{csv_path.stem}_{target_tag}_{args.norm}_fold_distribution.csv",
        index=False, encoding="utf-8-sig",
    )
    uneven = distribution.query("Partition == 'validation' and OutsideEqualShare")
    if not uneven.empty:
        log(f"Class counts outside rounded equal shares in {len(uneven)} validation "
            "class/fold combinations. See fold_distribution.csv for grouped splits.")
    metrics = best_oof["metrics"]
    proba = best_oof["proba"]
    prefix = f"{csv_path.stem}_{args.norm}_nested_oof"
    df_oof = pd.DataFrame({
        args.id_col: df[args.id_col].astype(str).values,
        "y_true": y, "pred": best_oof["pred"],
        "outer_fold": best_oof["fold"], "PatientID": groups,
    })
    if len(class_names) == 2:
        df_oof["proba"] = proba
        df_oof["positive_class"] = metrics["positive_class"]
        df_oof["positive_index"] = metrics["positive_index"]
        df_oof["y_positive"] = (y == metrics["positive_index"]).astype(int)
        save_calibration_table(df_oof["y_positive"].to_numpy(), proba, bins=10, out_csv=str(out_dir / f"{prefix}_calibration.csv"))
        ece_key = "ece"
    else:
        ece_key = "multiclass_ece"
    for k, name in enumerate(class_names):
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
        col = f"p_{safe}"
        if col in df_oof:
            raise ValueError(f"Duplicate probability column: {col}")
        df_oof[col] = best_oof["class_proba"][:, k]
    for label, decisions in best_oof["tuned"].items():
        df_oof[f"f1_pred_{label}"] = decisions.astype(int)
    df_oof.to_csv(out_dir / f"{prefix}_preds.csv", index=False, encoding="utf-8")
    (out_dir / f"{prefix}_{ece_key}.txt").write_text(f"{metrics[ece_key]:.6f}\n", encoding="utf-8")
    payload = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    for filename in ("metrics.json", f"{prefix}_metrics.json"):
        (out_dir / filename).write_text(payload, encoding="utf-8")

    pre_fitted = best_est_full.named_steps["pre"]

    try:
        if norm == "DEICODE":
            dec = pre_fitted.named_transformers_["microbiome"].named_steps["deicode"]
            loadings = dec.get_loadings()
            pc_cols = [f"PC{i+1}" for i in range(loadings.shape[0])]
            load_df = pd.DataFrame(loadings.T, index=micro_cols, columns=pc_cols).reset_index()
            load_df.rename(columns={"index": "feature"}, inplace=True)
            load_df.to_csv(out_dir / f"{csv_path.stem}_{args.norm}_deicode_loadings.csv", index=False)
    except Exception as e:
        log(f"WARNING: DEICODE loadings: {e}")

    if norm == "DEICODE":
        micro_tf = pre_fitted.named_transformers_["microbiome"].named_steps["deicode"]
        names = getattr(micro_tf, "get_feature_names_out", lambda: None)()
        kept_micro = list(names) if names is not None else [f"DEICODE_PC{i+1}" for i in range(int(getattr(micro_tf, "n_components", 10)))]
    else:
        micro_tf = pre_fitted.named_transformers_["microbiome"].named_steps["dedup"]
        keep_idx = getattr(micro_tf, "keep_idx_", None)
        kept_micro = [micro_cols[i] for i in keep_idx] if keep_idx is not None else micro_cols

    final_feature_names = kept_micro + covs

    try:
        if norm != "DEICODE":
            dedup = pre_fitted.named_transformers_["microbiome"].named_steps["dedup"]
            rep_idx = getattr(dedup, "rep_idx_", None)
            groups_for_cpi = [[i] for i in range(len(rep_idx))] if rep_idx is not None else [[i] for i in range(len(kept_micro))]
            Xp = pre_fitted.transform(df)
            def scorer(estimator, X, labels):
                return safe_auc_scorer(estimator, X, labels, metrics.get("positive_index"))
            cpi_df = conditional_group_permutation_importance(best_est_full[1:], Xp, y, groups_for_cpi, scorer, n_repeats=5, rng=args.seed)
            cpi_df.to_csv(out_dir / f"{csv_path.stem}_{args.norm}_{best_name}_cpi.csv", index=False)
    except Exception as e:
        log(f"WARNING: CPI failed: {e}")

    out_prefix = out_dir / f"{csv_path.stem}_{args.norm}_{best_name}"
    fi_method = save_feature_importances(
        best_est_full.named_steps["model"], final_feature_names, str(out_prefix), class_names,
        positive_index=metrics.get("positive_index"),
    )
    shap_info = None
    if args.shap:
        # The fitted tail includes PCA for QDA. Resampling is skipped at prediction.
        shap_info = save_probability_shap(
            best_est_full[1:], pre_fitted.transform(df), final_feature_names, class_names,
            str(out_prefix), df[args.id_col], args.seed
        )

    loo_acc = loo["accuracy"] if loo is not None else None

    def _triplet(xs):
        return _fmt(*_mean_std_ci(xs))

    md = []
    md.append(f"# Evaluation Report — `{csv_path.stem}`\n")
    if norm == "LOG10":
        md.append(f"Log transformation: `log10(x + {micro_tf.log10_pseudocount:g})`\n")
    md.append(
        f"**Software:** Python {platform.python_version()}, "
        f"scikit-learn {sklearn.__version__}, "
        f"Scipy {scipy.__version__}, "
        f"NumPy {np.__version__}, "
        f"pandas {pd.__version__}."
    )
    if args.shap:
        from importlib.metadata import version
        md.append(f"SHAP enabled (version {version('shap')}).")
    else:
        md.append("SHAP disabled.")

    md.append(
        f"**Validation:** {len(evaluation['selections'])} outer patient folds. "
        f"Family and parameters selected by grouped inner CV using {args.scoring} "
        f"({args.scoring_mode}, default class {args.main_group or 'N/A'}).\n"
    )
    md.append(f"Feature importance for the full-data model: `{fi_method}`.")
    md.append("SMOTE: enabled (training only)" if args.use_smote else "SMOTE: disabled")
    for row in evaluation["selections"]:
        md.append(f"- Fold {row['fold']}: {row['model']} {row['params']}")
        if args.use_smote:
            audit = row["smote"]
            for stage, stats in [("Outer refit", audit["refit"])] + [
                (f"Inner {f['fold']}", f) for f in audit["inner_folds"]
            ]:
                md.append(f"  - {stage} SMOTE {stats['status']}, k={stats['k_neighbors']}, "
                          f"{stats['before']} → {stats['after']}, added {stats['synthetic']}")
        if row["f1_thresholds"]:
            md.append(f"  - Inner thresholds {row['f1_thresholds']}, outer F1 {row['outer_f1_tuned']}")
    md.append(f"\nFull-data selection for interpretation: {best_name}\n")
    fold = evaluation["fold_metrics"]
    if fold:
        md.append("## Cross-validation (outer folds, mean ± SD [95% CI])\n")
        md.append(f"- **CV ROC AUC:** {_triplet(fold['auc'])}")
        md.append(f"- **CV Accuracy:** {_triplet(fold['acc'])}")
        md.append(f"- **PR AUC (macro, CV):** {_triplet(fold['pr_macro'])}\n")
        for k, cname in enumerate(fold["class_names"]):
            clean_name = cname.strip('()')
            md.append(f"- **PR AUC (CV), {clean_name}:** {_triplet(fold['pr_by_class'][k])}")
        md.append("\n### Macro-averaged (OVR) — CV")
        md.append(f"- **Precision (macro):** {_triplet(fold['precision_macro'])}")
        md.append(f"- **Recall / Sensitivity (macro):** {_triplet(fold['recall_macro'])}")
        md.append(f"- **F1 (macro):** {_triplet(fold['f1_macro'])}\n")
        md.append("### Per-class metrics (CV)")
        for metric_key, title in [
            ("precision_by_class", "Precision"),
            ("recall_by_class", "Recall (Sensitivity)"),
            ("f1_by_class", "F1"),
        ]:
            for k, cname in enumerate(fold["class_names"]):
                clean_name = cname.strip('()')
                md.append(f"- **{title}, {clean_name}:** {_triplet(fold[metric_key][k])}")
        md.append("")

    if loo is not None:
        md.append(f"- **Nested LOO accuracy (per sample, family and parameters reselected for each held-out patient):** {loo_acc:.3f}\n")
    else:
        md.append("Nested LOO disabled.\n")

    md.append("## Pooled outer CV predictions")
    md.append(f"- **Accuracy:** {metrics['accuracy']:.3f}")
    if len(class_names) == 2:
        md.append(f"- **Positive class:** {metrics['positive_class']} (code {metrics['positive_index']})")
        md.append(f"- **ROC AUC:** {metrics['roc_auc']:.3f}")
        md.append(f"- **PR AUC:** {metrics['pr_auc']:.3f}")
        md.append(f"- **Brier score:** {metrics['brier']:.3f}")
        md.append(f"- **ECE:** {metrics['ece']:.3f}")
    else:
        multiclass_metrics = metrics
        multiclass_ece = metrics["multiclass_ece"]
        md.append("## Multiclass Metrics (pooled outer CV)")
        md.append(f"- **Macro ROC AUC:** {multiclass_metrics.get('macro_roc_auc', 'N/A'):.3f}")
        md.append(f"- **Macro PR AUC:** {multiclass_metrics.get('macro_pr_auc', 'N/A'):.3f}")
        md.append(f"- **Macro F1:** {multiclass_metrics.get('macro_f1', 'N/A'):.3f}")
        md.append(f"- **Balanced Accuracy:** {multiclass_metrics.get('balanced_accuracy', 'N/A'):.3f}")
        md.append(f"- **Multiclass ECE:** {multiclass_ece:.3f}")
        md.append(f"- **Brier Score:** {multiclass_metrics.get('brier_score', 'N/A'):.3f}")
        md.append(f"- **Log Loss:** {multiclass_metrics.get('log_loss', 'N/A'):.3f}\n")
        md.append("### Per-Class Performance (pooled outer CV)")
        for class_name, class_metrics in multiclass_metrics.get('per_class', {}).items():
            clean_name = class_name.strip('()')
            md.append(f"**{clean_name}:**")
            md.append(f"  - Precision: {class_metrics.get('precision', 'N/A'):.3f}")
            md.append(f"  - Recall: {class_metrics.get('recall', 'N/A'):.3f}")
            md.append(f"  - F1: {class_metrics.get('f1', 'N/A'):.3f}")
            md.append(f"  - ROC AUC: {class_metrics.get('roc_auc', 'N/A'):.3f}")
            md.append(f"  - PR AUC: {class_metrics.get('pr_auc', 'N/A'):.3f}")
            md.append(f"  - Support: {class_metrics.get('support', 'N/A')}")
            md.append("")

    (out_dir / f"{csv_path.stem}_{args.norm}_{best_name}_report.md").write_text(
        "\n".join(md), encoding="utf-8"
    )

    summary = {
        "file": csv_path.name,
        "target_col": args.target_col,
        "id_col": args.id_col,
        "norm": args.norm,
        "log10_pseudocount": micro_tf.log10_pseudocount if norm == "LOG10" else None,
        "micro_features": len(micro_cols),
        "covariates": covs,
        "smote_enabled": args.use_smote,
        "feature_importance_method": fi_method,
        "shap_enabled": args.shap,
        "shap": shap_info,
        "scoring": args.scoring,
        "scoring_mode": args.scoring_mode,
        "main_group": args.main_group,
        "positive_class": metrics.get("positive_class"),
        "positive_index": metrics.get("positive_index"),
        "nested_cv": evaluation,
        "final_selection": final_selection,
        "loo_accuracy": loo_acc,
        "loo_enabled": args.loo,
        "loo_selections": loo["selections"] if loo is not None else [],
    }

    summary["oof_metrics"] = metrics
    if len(class_names) > 2:
        summary["multiclass_metrics"] = metrics

    (out_dir / "report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "best_params.json").write_text(
        json.dumps(
            {"model": best_name, "params": best_params, "f1_thresholds": final_selection["f1_thresholds"]}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    log(f"Finished {csv_path.name}, full-data selection={best_name}")
    return fold_summary


def run_for_file(csv_path: Path, args):
    log(f"Start {csv_path.name}")
    out_dir = args.output_root / csv_path.stem.replace(".", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    d = data_loading_and_preprocessing(csv_path, args)
    label_encoder = d["label_encoder"]
    args = resolve_scoring(args, d["micro_cols"], label_encoder)
    log(f"Scoring ({args.scoring_mode}): {args.scoring}, default class={args.main_group}")
    model_specs = build_model_specs(seed=args.seed, skip=args.skip_models)

    results = run_nested_cv_and_eval(
            d["df"],
            d["y"],
            d["groups"],
            d["pre"],
            model_specs,
            d["class_names"],
            args,
            label_encoder=label_encoder,
    )
    pack = (
        d["df"],
        d["y"],
        d["groups"],
        d["class_names"],
        d["pre"],
        d["norm"],
        d["micro_cols"],
        d["covs"],
        *results,
    )
    loo = None
    if args.loo:
        loo = run_nested_loo(
            d["df"], d["y"], d["groups"], d["pre"], model_specs, args, label_encoder
        )
    return posthoc_and_reporting(csv_path, args, pack, loo)


def parse_args():
    p = argparse.ArgumentParser(
        description="Run models with nested CV; CLR/log10/DEICODE; train-only dedup; group-wise CV."
    )
    p.add_argument("--data", type=Path, nargs="+", required=True, help="CSV files or folders")
    p.add_argument("--target-col", default="auto", help="Default: infer from .met./.dis. and columns")
    p.add_argument('--scoring', default='auto',
                   help='Default auto: PCR kit roc_auc+f1, NGS kit pr_auc+f1, disease '
                        'macro_pr_auc+macro_f1. Override with e.g. "pr_auc[PF]+f1_tuned[PF]".')
    p.add_argument('--main_group', help='Default class for unqualified metrics (FS or Fast DNA Stool)')

    p.add_argument("--id-col", default="auto", help="Default: infer patient or sample ID column")
    p.add_argument("--include-covariates", nargs="+", default=[],
                   choices=["Age", "BMI", "Sex", "Sex_enc", "Пол", "all"],
                   help="Include selected available demographics (default: none). "
                        "Use all for Age, BMI and Sex. --exclude-cols takes priority.")
    p.add_argument("--exclude-cols", nargs="*", default=[],
                   help="Columns to exclude. Sex, Пол and Sex_enc exclude all sex representations.")
    p.add_argument(
        "--norm",
        dest="norm_modes", nargs="+", action="extend",
        choices=["log10", "CLR", "DEICODE", "NONE"],
        help="One or more normalization modes per dataset (default: NONE).",
    )
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--qpcr-scale", choices=["auto", "absolute", "relative"], default="auto",
                   help="Input scale for log10 on files with PCR_ or GE_GR_ features. "
                        "Auto treats filenames containing _rel as relative.")
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--loo", action=argparse.BooleanOptionalAction, default=False,
                   help="Run nested leave-one-patient-out evaluation (default: off)")
    p.add_argument("--shap", action=argparse.BooleanOptionalAction, default=False,
                   help="Explain the final classifier using SHAP (default: off)")
    p.add_argument("--use-smote", action="store_true", help="Enable SMOTE for balancing")
    p.add_argument(
        "--corr-threshold", type=float, default=0.98, help="|corr(CLR)| threshold"
    )
    p.add_argument("--prefer", choices=["prevalence", "variance"], default="prevalence")
    p.add_argument(
        "--deicode-components", type=int, default=3, help="DEICODE RPCA rank (default 3)"
    )
    p.add_argument("--output-root", type=Path, default=Path("msel_out"))
    p.add_argument(
        "--skip-models", nargs="+", default=[], help="Model names to exclude"
    )

    args = p.parse_args()
    args.norm_modes = args.norm_modes or ["NONE"]
    if len(set(args.norm_modes)) != len(args.norm_modes):
        p.error("Each normalization mode may be specified only once.")
    args.norm = args.norm_modes[0]
    return args


def main():
    args = parse_args()
    args.data = expand_inputs(args.data)
    folders = [path.stem.replace(".", "_").casefold() for path in args.data]
    if len(set(folders)) != len(folders):
        raise ValueError("Input files share an output folder. Use distinct dataset names.")
    # Resolve the entire batch before starting any expensive model searches.
    tasks = [(path, *resolve_columns(path, load_data(path, verbose=False).columns,
                                    args.target_col, args.id_col)) for path in args.data]
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path, target, identifier in tasks:
        log(f"{path.name}: target={target}, id={identifier}")
        for mode in args.norm_modes:
            run = argparse.Namespace(**vars(args))
            run.target_col, run.id_col = target, identifier
            run.norm = mode
            if len(args.norm_modes) > 1:
                # Isolate report.json, metrics.json and other mode-independent names.
                run.output_root = args.output_root / mode
            log(f"Processing {path.name} with normalization {mode}")
            summaries.append(run_for_file(path, run))
    if len(summaries) > 1:
        # Only include this invocation, in CLI order, without re-averaging datasets.
        combined = pd.concat(summaries, ignore_index=True)
        output = args.output_root / "all_datasets_outer_cv_summary.csv"
        combined.to_csv(output, index=False, encoding="utf-8-sig")
        log(f"Saved {len(combined)} rows for {len(args.data)} datasets "
            f"and {len(args.norm_modes)} normalization modes to {output}")


if __name__ == "__main__":
    main()
