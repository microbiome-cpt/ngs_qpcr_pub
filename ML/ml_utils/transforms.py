import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from scipy.linalg import svd
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline

from imblearn.over_sampling import SMOTE
from imblearn.utils import check_sampling_strategy


class SafeSimpleImputer(SimpleImputer):
    def transform(self, X):
        try:
            return super().transform(X)
        except Exception:
            return X


class SafeStandardScaler(StandardScaler):
    def transform(self, X):
        try:
            return super().transform(X)
        except Exception:
            return X


class SafeSMOTE(SMOTE):
    """Use the largest feasible neighborhood for this training partition."""

    def fit_resample(self, X, y):
        labels, counts = np.unique(y, return_counts=True)
        self.before_ = dict(zip(labels, counts))
        requested = check_sampling_strategy(self.sampling_strategy, y, "over-sampling")
        targets = {c: int(self.before_[c] + extra) for c, extra in requested.items()
                   if extra > 0 and self.before_[c] >= 2}
        self.effective_k_ = 0
        if targets:
            self.effective_k_ = min(int(self.k_neighbors),
                                    min(int(self.before_[c]) - 1 for c in targets))
            sampler = SMOTE(sampling_strategy=targets, random_state=self.random_state,
                            k_neighbors=self.effective_k_)
            X, y = sampler.fit_resample(X, y)
        labels, counts = np.unique(y, return_counts=True)
        self.after_ = dict(zip(labels, counts))
        return X, y


def multiplicative_replacement(X, delta: float = 1e-6):
    """Close each row, then assign delta to zeros while preserving nonzero ratios."""
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")
    X_adj = np.array(X, dtype=float, copy=True)
    X_adj[X_adj < 0] = 0.0
    # Preserve the uniform fallback for empty samples (zero CLR vector).
    X_adj[~X_adj.any(axis=1)] = 1.0
    X_adj /= X_adj.sum(axis=1, keepdims=True)

    zeros = X_adj == 0
    remaining = 1.0 - delta * zeros.sum(axis=1, keepdims=True)
    if np.any(remaining <= 0):
        raise ValueError("delta leaves no mass for nonzero features")
    X_adj *= remaining
    X_adj[zeros] = delta
    return X_adj


def clr_transform(X):
    X = np.asarray(X, dtype=float)
    X[X <= 0] = 1e-12
    gm = np.exp(np.mean(np.log(X), axis=1, keepdims=True))
    return np.log(X / gm)


class MicrobiomeNormalizer(BaseEstimator, TransformerMixin):
    def __init__(self, mode="CLR", delta=1e-6):
        self.mode = mode
        self.delta = float(delta)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        Z = np.asarray(X, dtype=float)
        mode = str(self.mode).lower()
        if mode in ("none", "raw", "identity"):
            return Z
        if mode == "log10":
            Z = np.clip(Z, 0, None)
            Z = np.log10(Z + self.delta)
            Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
            return Z
        if mode == "clr":
            Z = multiplicative_replacement(Z, delta=self.delta)
            Z = clr_transform(Z)
            Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
            return Z
        raise ValueError(f"Unknown norm mode for MicrobiomeNormalizer: {self.mode}")



def _deicode_backend():
    try:
        from deicode import optspace
        from deicode.matrix_completion import MatrixCompletion
        from deicode.preprocessing import rclr
    except ImportError as exc:
        raise ImportError("DEICODE requires deicode==0.2.4 and scikit-bio") from exc
    # DEICODE 0.2.4 uses np.int. Keep the compatibility alias local to OptSpace.
    if not hasattr(optspace.np, "int"):
        from types import SimpleNamespace
        optspace.np = SimpleNamespace(**vars(np), int=int)
    return MatrixCompletion, rclr


class DeicodeTransformer(BaseEstimator, TransformerMixin):
    """DEICODE RPCA with inductive projection for unseen samples."""

    def __init__(self, n_components=3, max_iterations=5):
        self.n_components = n_components
        self.max_iterations = max_iterations

    def fit(self, X, y=None):
        MatrixCompletion, rclr = _deicode_backend()
        X = check_array(X, dtype=float)
        if (X < 0).any() or not (X > 0).any(axis=1).all():
            raise ValueError("DEICODE requires nonnegative, nonempty training samples")
        self.n_features_in_ = X.shape[1]
        self.active_ = (X > 0).any(axis=0)
        raw = X[:, self.active_]
        k = self.n_components
        if not isinstance(k, int) or not 2 <= k < min(raw.shape):
            raise ValueError(f"DEICODE rank must be 2 to {min(raw.shape)-1} "
                             f"for training shape {raw.shape}, got {k}")
        with np.errstate(divide="ignore"):
            observed = rclr(raw)
        if not np.any(np.nan_to_num(observed)):
            raise ValueError("DEICODE requires variation in observed log ratios")
        opt = MatrixCompletion(n_components=k, max_iterations=self.max_iterations)
        completed = opt.fit(observed).solution
        # Match deicode.rpca.rpca after OptSpace completion. Retain the
        # training center, which the public ordination result does not expose.
        self.center_ = completed.mean(axis=0)
        centered = completed - self.center_
        centered -= centered.mean(axis=1, keepdims=True)
        u, singular, vt = svd(centered, full_matrices=False)
        if singular[k-1] <= singular[0] * max(raw.shape) * np.finfo(float).eps:
            raise ValueError("DEICODE solution is rank deficient. Reduce the rank.")
        self.singular_values_ = singular[:k]
        self.loadings_ = np.zeros((k, self.n_features_in_))
        self.loadings_[:, self.active_] = vt[:k]
        self.sample_scores_ = u[:, :k]
        self.training_rows_ = {row.tobytes(): i for i, row in enumerate(raw)}
        return self

    def transform(self, X):
        check_is_fitted(self, "loadings_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_ or (X < 0).any():
            raise ValueError("Expected nonnegative data with the fitted feature count")
        raw = X[:, self.active_]
        axes = self.loadings_[:, self.active_].T
        result = np.zeros((len(raw), self.n_components))
        for i, row in enumerate(raw):
            known = self.training_rows_.get(row.tobytes())
            if known is not None:
                result[i] = self.sample_scores_[known]
                continue
            # Inductive extension: remove the unknown row offset on observed
            # entries only. With fewer than two entries there is no log ratio.
            seen = row > 0
            if seen.sum() < 2:
                continue
            values = np.log(row[seen]) - self.center_[seen]
            design = axes[seen]
            scores = np.linalg.lstsq(design - design.mean(axis=0),
                                     values - values.mean(), rcond=1e-10)[0]
            result[i] = scores / self.singular_values_
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "loadings_")
        return np.array([f"DEICODE_PC{i+1}" for i in range(self.n_components)])

    def get_loadings(self):
        check_is_fitted(self, "loadings_")
        return self.loadings_


class CLRRedundancyFilter(BaseEstimator, TransformerMixin):
    """Fit on raw abundances. Normalize each full row before selecting columns."""

    def __init__(self, corr_threshold=0.98, prefer="prevalence", delta=1e-6, mode="NONE",
                 log10_pseudocount=1e-6):
        self.mode = mode
        self.log10_pseudocount = log10_pseudocount
        self.corr_threshold = corr_threshold
        self.prefer = prefer
        self.delta = delta
        self.keep_idx_ = None
        self.groups_ = None
        self.rep_idx_ = None

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        thr = float(self.corr_threshold)
        prefer = str(self.prefer)
        offset = self.log10_pseudocount if self.mode.lower() == "log10" else self.delta
        self.normalizer_ = MicrobiomeNormalizer(self.mode, offset).fit(X)
        X_clr = MicrobiomeNormalizer("CLR", self.delta).fit_transform(X)
        n = X_clr.shape[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            C = (np.abs(np.corrcoef(X_clr, rowvar=False))
                 if min(X_clr.shape) > 1 else np.zeros((n, n)))
        C = np.nan_to_num(C, nan=0.0, posinf=1.0, neginf=1.0)
        np.fill_diagonal(C, 0.0)

        visited = np.zeros(n, dtype=bool)
        groups = []
        for i in range(n):
            if visited[i]:
                continue
            comp = [i]
            visited[i] = True
            stack = [i]
            while stack:
                u = stack.pop()
                neigh = np.where((C[u] >= thr) & (np.arange(n) != u))[0]
                for v in neigh:
                    if not visited[v]:
                        visited[v] = True
                        comp.append(v)
                        stack.append(v)
            groups.append(sorted(comp))

        prevalence = (X_df.values > 0).sum(axis=0)
        variance = X_df.values.var(axis=0)

        keep_mask = np.zeros(n, dtype=bool)
        rep_idx = []
        for comp in groups:
            if len(comp) == 1:
                keep_mask[comp[0]] = True
                rep_idx.append(int(comp[0]))
                continue
            cand = np.array(comp, dtype=int)
            scores = prevalence[cand] if prefer == "prevalence" else variance[cand]
            best = cand[int(np.argmax(scores))]
            keep_mask[best] = True
            rep_idx.append(int(best))

        self.keep_idx_ = np.where(keep_mask)[0]
        self.groups_ = groups
        self.rep_idx_ = rep_idx
        return self

    def transform(self, X):
        if self.keep_idx_ is None:
            raise RuntimeError("CLRRedundancyFilter is not fitted")
        return self.normalizer_.transform(X)[:, self.keep_idx_]


def build_preprocessor(
    norm: str,
    micro_cols,
    covariate_cols,
    deicode_components: int = 3,
    corr_threshold: float = 0.98,
    prefer: str = "prevalence",
    log10_pseudocount: float = 1e-6,
):
    norm_up = (norm or "").upper()
    if norm_up == "DEICODE":
        micro_pipe = SkPipeline([
            ("imputer", SafeSimpleImputer(strategy="constant", fill_value=0)),
            ("deicode", DeicodeTransformer(n_components=deicode_components)),
        ])
    elif norm_up in {"NONE", "LOG10", "CLR"}:
        micro_pipe = SkPipeline([
            ("imputer", SafeSimpleImputer(strategy="constant", fill_value=0)),
            ("dedup", CLRRedundancyFilter(corr_threshold=float(corr_threshold),
                                          prefer=prefer, mode=norm_up,
                                          log10_pseudocount=log10_pseudocount)),
        ])
    else:
        raise ValueError(f"Unknown normalization mode: {norm}")
    cov_pipe = SkPipeline(
        steps=[
            ("imputer", SafeSimpleImputer(strategy="median")),
            ("scaler", SafeStandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("microbiome", micro_pipe, list(micro_cols)),
            ("covariates", cov_pipe, list(covariate_cols) if covariate_cols else []),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        n_jobs=None,
        verbose_feature_names_out=False,
    )
    return preprocessor
