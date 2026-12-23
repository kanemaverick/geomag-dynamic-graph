"""Frozen interpretable L2 Logistic Regression and auxiliary fixed shallow GBT models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class FrozenPreprocessor:
    """Strictly training-fitted median imputation, continuous z-score scaling, and missing masks."""

    continuous_cols: tuple[str, ...]
    mask_cols: tuple[str, ...]
    all_input_cols: tuple[str, ...]
    train_medians: np.ndarray  # (P,)
    train_means: np.ndarray  # (P,)
    train_stds: np.ndarray  # (P,)
    train_missing_counts: np.ndarray  # (P,) int64
    n_train_rows: int

    @classmethod
    def fit(cls, train_df: pd.DataFrame, continuous_cols: tuple[str, ...]) -> "FrozenPreprocessor":
        X_raw = train_df.loc[:, list(continuous_cols)].to_numpy(dtype=np.float64)
        n_rows, n_feat = X_raw.shape
        if n_rows == 0:
            raise ValueError("Cannot fit preprocessor on empty training set")

        is_na = ~np.isfinite(X_raw)
        missing_counts = is_na.sum(axis=0).astype(np.int64)
        if np.any(missing_counts == n_rows):
            bad = [continuous_cols[i] for i in np.flatnonzero(missing_counts == n_rows)]
            raise ValueError(f"Features completely missing in training set: {bad}")

        medians = np.nanmedian(X_raw, axis=0)
        X_imp = np.where(is_na, medians[None, :], X_raw)
        means = X_imp.mean(axis=0)
        stds = X_imp.std(axis=0, ddof=0)
        if np.any(stds <= 1e-12):
            bad = [continuous_cols[i] for i in np.flatnonzero(stds <= 1e-12)]
            raise ValueError(f"Zero-variance continuous features in training set: {bad}")

        mask_cols = tuple(f"{c}_isna" for c in continuous_cols)
        return cls(
            continuous_cols=tuple(continuous_cols),
            mask_cols=mask_cols,
            all_input_cols=tuple(continuous_cols) + mask_cols,
            train_medians=medians,
            train_means=means,
            train_stds=stds,
            train_missing_counts=missing_counts,
            n_train_rows=int(n_rows),
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame into [z_scored_continuous, binary_missing_masks] without fitting."""
        X_raw = df.loc[:, list(self.continuous_cols)].to_numpy(dtype=np.float64)
        is_na = ~np.isfinite(X_raw)
        X_imp = np.where(is_na, self.train_medians[None, :], X_raw)
        X_std = (X_imp - self.train_means[None, :]) / self.train_stds[None, :]
        M = is_na.astype(np.float64)  # Unstandardized binary {0.0, 1.0} missingness masks
        return np.hstack([X_std, M])


@dataclass(frozen=True)
class FittedModelBundle:
    """Frozen fitted model with preprocessor, coefficients/importances, and convergence diagnostics."""

    model_id: str
    family: str  # "logreg" or "gbt"
    tier: str  # "A", "B", "C"
    preprocessor: FrozenPreprocessor
    estimator: Any
    diagnostics: dict[str, Any]
    coef_table: pd.DataFrame

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(df)
        return self.estimator.predict_proba(X)[:, 1].astype(np.float64)


def _make_l2_logreg(*, C: float, solver: str, max_iter: int, tol: float, random_state: int) -> LogisticRegression:
    """Create L2 LogisticRegression without deprecation warnings across scikit-learn 1.5..1.10+."""
    kwargs: dict[str, Any] = {
        "class_weight": None,
        "fit_intercept": True,
        "solver": solver,
        "max_iter": max_iter,
        "tol": tol,
        "random_state": random_state,
    }
    if "alpha" in LogisticRegression().get_params():
        kwargs["alpha"] = 1.0 / float(C)
    else:
        kwargs["C"] = float(C)
    return LogisticRegression(**kwargs)


def fit_frozen_logreg(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    continuous_cols: tuple[str, ...],
    *,
    tier: str,
    C: float = 1.0,
    max_iter: int = 2000,
    tol: float = 1e-8,
    random_state: int = 42,
) -> FittedModelBundle:
    """Fit fixed L2-regularized Logistic Regression (C=1, no class weight) and verify stability."""
    prep = FrozenPreprocessor.fit(train_df, continuous_cols)
    X_train = prep.transform(train_df)
    y = np.asarray(y_train, dtype=np.int64)

    clf = _make_l2_logreg(C=C, solver="lbfgs", max_iter=max_iter, tol=tol, random_state=random_state)
    clf.fit(X_train, y)

    w = clf.coef_.ravel().astype(np.float64)
    b = float(clf.intercept_.ravel()[0])
    n_iter = int(np.asarray(clf.n_iter_).ravel()[0])
    converged = n_iter < max_iter

    # Independently verify exact L2-penalized log-likelihood gradient optimality
    logits = X_train @ w + b
    probs = expit(logits)
    resid = probs - y.astype(np.float64)
    grad_w = X_train.T @ resid + (1.0 / C) * w
    grad_b = float(np.sum(resid))
    max_abs_grad = float(max(np.max(np.abs(grad_w)), abs(grad_b)))
    grad_l2_norm = float(np.sqrt(np.sum(grad_w ** 2) + grad_b ** 2))

    # Condition number of continuous standardized block & active non-constant design matrix
    n_cont = len(continuous_cols)
    X_cont = X_train[:, :n_cont]
    s_cont = np.linalg.svd(X_cont, compute_uv=False)
    cond_cont = float(s_cont[0] / s_cont[-1]) if s_cont[-1] > 0 else float("inf")

    nonconst_cols = np.flatnonzero(np.std(X_train, axis=0) > 0)
    s_all = np.linalg.svd(X_train[:, nonconst_cols], compute_uv=False)
    cond_active = float(s_all[0] / s_all[-1]) if s_all[-1] > 0 else float("inf")

    # Cross-solver stability check against newton-cg (exact Hessian solver for convex L2 LR)
    clf_alt = _make_l2_logreg(C=C, solver="newton-cg", max_iter=max_iter, tol=tol, random_state=random_state)
    clf_alt.fit(X_train, y)
    w_alt = clf_alt.coef_.ravel().astype(np.float64)
    b_alt = float(clf_alt.intercept_.ravel()[0])
    p_alt = clf_alt.predict_proba(X_train)[:, 1]
    max_coef_diff_newton = float(max(np.max(np.abs(w - w_alt)), abs(b - b_alt)))
    max_prob_diff_newton = float(np.max(np.abs(probs - p_alt)))

    # Coefficient table (exact absolute input columns + intercept)
    rows: list[dict[str, Any]] = [
        {
            "model_id": f"logreg_{tier}",
            "tier": tier,
            "col_index": -1,
            "input_column": "__intercept__",
            "column_kind": "intercept",
            "standardized": False,
            "train_median": np.nan,
            "train_mean_after_impute": np.nan,
            "train_std_after_impute": np.nan,
            "train_missing_count": 0,
            "coefficient": b,
            "abs_coefficient": abs(b),
            "odds_ratio_per_unit": float(np.exp(b)),
        }
    ]
    for i, col in enumerate(prep.all_input_cols):
        is_cont = i < n_cont
        rows.append(
            {
                "model_id": f"logreg_{tier}",
                "tier": tier,
                "col_index": i,
                "input_column": col,
                "column_kind": "continuous_zscore" if is_cont else "missing_mask_01",
                "standardized": bool(is_cont),
                "train_median": float(prep.train_medians[i]) if is_cont else np.nan,
                "train_mean_after_impute": float(prep.train_means[i]) if is_cont else np.nan,
                "train_std_after_impute": float(prep.train_stds[i]) if is_cont else np.nan,
                "train_missing_count": int(prep.train_missing_counts[i]) if is_cont else int(prep.train_missing_counts[i - n_cont]),
                "coefficient": float(w[i]),
                "abs_coefficient": float(abs(w[i])),
                "odds_ratio_per_unit": float(np.exp(np.clip(w[i], -50.0, 50.0))),
            }
        )

    diagnostics = {
        "model_id": f"logreg_{tier}",
        "family": "logreg",
        "tier": tier,
        "C": float(C),
        "penalty": "l2",
        "class_weight": None,
        "solver": "lbfgs",
        "max_iter": int(max_iter),
        "tol": float(tol),
        "n_train_rows": int(X_train.shape[0]),
        "n_train_pos": int(y.sum()),
        "n_continuous_features": int(n_cont),
        "n_mask_features": int(len(prep.mask_cols)),
        "n_total_input_columns": int(X_train.shape[1]),
        "n_nonzero_variance_masks_in_train": int((prep.train_missing_counts > 0).sum()),
        "n_iter": n_iter,
        "converged": bool(converged),
        "intercept": b,
        "coef_l2_norm": float(np.linalg.norm(w)),
        "coef_linf_norm": float(np.max(np.abs(w))),
        "max_abs_grad_at_solution": max_abs_grad,
        "grad_l2_norm_at_solution": grad_l2_norm,
        "cond_continuous_block": cond_cont,
        "cond_active_design": cond_active,
        "stability_max_coef_diff_vs_newton_cg": max_coef_diff_newton,
        "stability_max_prob_diff_vs_newton_cg": max_prob_diff_newton,
    }

    return FittedModelBundle(
        model_id=f"logreg_{tier}",
        family="logreg",
        tier=tier,
        preprocessor=prep,
        estimator=clf,
        diagnostics=diagnostics,
        coef_table=pd.DataFrame(rows),
    )


def fit_frozen_gbt(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    continuous_cols: tuple[str, ...],
    *,
    tier: str,
    n_estimators: int = 120,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    min_samples_leaf: int = 20,
    random_state: int = 42,
) -> FittedModelBundle:
    """Fit auxiliary fixed shallow GradientBoostingClassifier (no early stopping, fixed seed)."""
    prep = FrozenPreprocessor.fit(train_df, continuous_cols)
    X_train = prep.transform(train_df)
    y = np.asarray(y_train, dtype=np.int64)

    clf = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=1.0,
        min_samples_leaf=min_samples_leaf,
        n_iter_no_change=None,
        random_state=random_state,
    )
    clf.fit(X_train, y)

    importances = clf.feature_importances_.astype(np.float64)
    n_cont = len(continuous_cols)
    rows: list[dict[str, Any]] = []
    for i, col in enumerate(prep.all_input_cols):
        is_cont = i < n_cont
        rows.append(
            {
                "model_id": f"gbt_{tier}",
                "tier": tier,
                "col_index": i,
                "input_column": col,
                "column_kind": "continuous_zscore" if is_cont else "missing_mask_01",
                "standardized": bool(is_cont),
                "train_median": float(prep.train_medians[i]) if is_cont else np.nan,
                "train_mean_after_impute": float(prep.train_means[i]) if is_cont else np.nan,
                "train_std_after_impute": float(prep.train_stds[i]) if is_cont else np.nan,
                "train_missing_count": int(prep.train_missing_counts[i]) if is_cont else int(prep.train_missing_counts[i - n_cont]),
                "feature_importance": float(importances[i]),
            }
        )

    diagnostics = {
        "model_id": f"gbt_{tier}",
        "family": "gbt",
        "tier": tier,
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
        "min_samples_leaf": int(min_samples_leaf),
        "early_stopping": False,
        "random_state": int(random_state),
        "n_train_rows": int(X_train.shape[0]),
        "n_train_pos": int(y.sum()),
        "n_continuous_features": int(n_cont),
        "n_mask_features": int(len(prep.mask_cols)),
        "n_total_input_columns": int(X_train.shape[1]),
        "n_estimators_fitted": int(len(clf.estimators_)),
        "converged": True,
    }

    return FittedModelBundle(
        model_id=f"gbt_{tier}",
        family="gbt",
        tier=tier,
        preprocessor=prep,
        estimator=clf,
        diagnostics=diagnostics,
        coef_table=pd.DataFrame(rows),
    )
