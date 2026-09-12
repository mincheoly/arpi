from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from arpi.data import extract_feature_matrix

_MEMORY_CACHE: dict[str, dict] = {}
_CACHE_VERSION = 1


def _slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_") or "value"


def _activation_fn(name: str):
    if name == "identity":
        return lambda x: x
    if name == "logistic":
        return lambda x: 1.0 / (1.0 + np.exp(-x))
    if name == "tanh":
        return np.tanh
    if name == "relu":
        return lambda x: np.maximum(x, 0.0)
    raise ValueError(f"Unsupported activation {name!r}.")


def _hidden_activations(clf: MLPClassifier, X_scaled: np.ndarray) -> np.ndarray:
    activation = _activation_fn(clf.activation)
    hidden = np.asarray(X_scaled, dtype=float)
    for weights, intercept in zip(clf.coefs_[:-1], clf.intercepts_[:-1]):
        hidden = activation(hidden @ weights + intercept)
    return hidden


def _cache_key(
    *,
    data_tag: str,
    target_label: str,
    feature_source: str,
    feature_key: str | None,
    hidden_layer_sizes: tuple[int, ...],
    activation: str,
    alpha: float,
    max_iter: int,
    cv_folds: int,
    random_state: int | None,
    n_obs: int,
    n_features: int,
) -> str:
    payload = {
        "version": _CACHE_VERSION,
        "data_tag": data_tag,
        "target_label": target_label,
        "feature_source": feature_source,
        "feature_key": feature_key,
        "hidden_layer_sizes": list(hidden_layer_sizes),
        "activation": activation,
        "alpha": alpha,
        "max_iter": max_iter,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "n_obs": n_obs,
        "n_features": n_features,
    }
    data = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:20]


def _cache_paths(cache_dir: Path, target_label: str, key: str) -> dict[str, Path]:
    base = cache_dir / "perturbation_mlps" / _slugify(target_label) / key
    return {
        "base_dir": base,
        "model_path": base / "model.joblib",
        "scores_path": base / "scores.joblib",
    }


def _load_cached_result(paths: dict[str, Path]) -> dict | None:
    scores_path = paths["scores_path"]
    model_path = paths["model_path"]
    if scores_path.exists() and model_path.exists():
        return joblib.load(scores_path)
    return None


def _save_cached_result(paths: dict[str, Path], payload: dict) -> None:
    paths["base_dir"].mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, paths["scores_path"])
    joblib.dump(payload["full_model"], paths["model_path"])


def _prepare_feature_matrix(adata, feature_source: str, feature_key: str | None) -> np.ndarray:
    X = extract_feature_matrix(adata, feature_source=feature_source, feature_key=feature_key)
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=float)


def _learn_perturbation_representation_from_matrix(
    X: np.ndarray,
    labels: np.ndarray,
    data_tag: str,
    target_label: str,
    feature_source: str = "X",
    feature_key: str | None = None,
    hidden_layer_sizes: tuple[int, ...] = (32,),
    activation: str = "relu",
    alpha: float = 1e-4,
    max_iter: int = 200,
    cv_folds: int = 5,
    random_state: int | None = 0,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> dict:
    if target_label not in set(labels):
        raise ValueError(f"Target label {target_label!r} is not present in the provided labels.")

    y = (labels == target_label).astype(int)
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if n_pos < 2 or n_neg < 2:
        return {
            "target_label": target_label,
            "feature_source": feature_source,
            "feature_key": feature_key,
            "representation": None,
            "oof_probability": None,
            "oof_auc": float("nan"),
            "filtered_out": True,
            "filter_reason": "insufficient class counts for cross-validation",
            "n_positive": n_pos,
            "n_negative": n_neg,
            "cache_key": None,
            "cache_paths": {},
            "full_model": None,
            "representation_dim": None,
            "cv_folds": 0,
        }

    cv_folds = int(min(max(2, cv_folds), n_pos, n_neg))
    cache_key = _cache_key(
        data_tag=data_tag,
        target_label=target_label,
        feature_source=feature_source,
        feature_key=feature_key,
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        cv_folds=cv_folds,
        random_state=random_state,
        n_obs=X.shape[0],
        n_features=X.shape[1],
    )
    paths = _cache_paths(cache_dir, target_label, cache_key) if cache_dir is not None else {}

    memory_key = f"{target_label}:{cache_key}"
    if use_cache and memory_key in _MEMORY_CACHE:
        return _MEMORY_CACHE[memory_key]
    if use_cache and paths:
        cached = _load_cached_result(paths)
        if cached is not None:
            _MEMORY_CACHE[memory_key] = cached
            return cached

    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probability = np.empty(X.shape[0], dtype=float)
    hidden_chunks: list[tuple[np.ndarray, np.ndarray]] = []
    rep_dim: int | None = None

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            max_iter=max_iter,
            random_state=None if random_state is None else random_state + fold_index,
            shuffle=True,
            early_stopping=False,
        )
        clf.fit(X_train, y[train_idx])
        hidden = _hidden_activations(clf, X_test)
        if rep_dim is None:
            rep_dim = hidden.shape[1]
        hidden_chunks.append((test_idx, hidden))
        oof_probability[test_idx] = clf.predict_proba(X_test)[:, 1]

    assert rep_dim is not None
    representation = np.empty((X.shape[0], rep_dim), dtype=float)
    for test_idx, hidden in hidden_chunks:
        representation[test_idx] = hidden

    try:
        oof_auc = float(roc_auc_score(y, oof_probability))
    except ValueError:
        oof_auc = float("nan")

    scaler = StandardScaler()
    X_full = scaler.fit_transform(X)
    full_clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
        shuffle=True,
        early_stopping=False,
    )
    full_clf.fit(X_full, y)
    full_model = {
        "scaler": scaler,
        "classifier": full_clf,
        "feature_source": feature_source,
        "feature_key": feature_key,
        "target_label": target_label,
        "cache_key": cache_key,
    }

    payload = {
        "target_label": target_label,
        "feature_source": feature_source,
        "feature_key": feature_key,
        "representation": representation,
        "oof_probability": oof_probability,
        "oof_auc": oof_auc,
        "filtered_out": False,
        "filter_reason": None,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "cache_key": cache_key,
        "cache_paths": {k: str(v) for k, v in paths.items()},
        "full_model": full_model,
        "representation_dim": rep_dim,
        "cv_folds": cv_folds,
        "hidden_layer_sizes": hidden_layer_sizes,
        "activation": activation,
        "alpha": alpha,
        "max_iter": max_iter,
        "random_state": random_state,
    }

    if cache_dir is not None and use_cache:
        _save_cached_result(paths, payload)

    _MEMORY_CACHE[memory_key] = payload
    return payload


def learn_perturbation_representation(
    adata,
    perturbation_key: str,
    target_label: str,
    feature_source: str = "X",
    feature_key: str | None = None,
    hidden_layer_sizes: tuple[int, ...] = (32,),
    activation: str = "relu",
    alpha: float = 1e-4,
    max_iter: int = 200,
    cv_folds: int = 5,
    random_state: int | None = 0,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> dict:
    if perturbation_key not in adata.obs:
        raise KeyError(f"adata.obs does not contain perturbation_key={perturbation_key!r}.")

    labels = adata.obs[perturbation_key].astype(str).to_numpy()
    X = _prepare_feature_matrix(adata, feature_source=feature_source, feature_key=feature_key)
    data_tag = str(
        getattr(adata, "filename", None)
        or adata.uns.get("dataset_name")
        or f"{adata.n_obs}x{X.shape[1]}"
    )
    return _learn_perturbation_representation_from_matrix(
        X=X,
        labels=labels,
        data_tag=data_tag,
        target_label=target_label,
        feature_source=feature_source,
        feature_key=feature_key,
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        cv_folds=cv_folds,
        random_state=random_state,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )


def learn_perturbation_representations(
    adata,
    perturbation_key: str,
    feature_source: str = "X",
    feature_key: str | None = None,
    labels: list[str] | None = None,
    exclude_labels: tuple[str, ...] = (),
    hidden_layer_sizes: tuple[int, ...] = (32,),
    activation: str = "relu",
    alpha: float = 1e-4,
    max_iter: int = 200,
    cv_folds: int = 5,
    random_state: int | None = 0,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    if perturbation_key not in adata.obs:
        raise KeyError(f"adata.obs does not contain perturbation_key={perturbation_key!r}.")

    series = adata.obs[perturbation_key].astype(str)
    X = _prepare_feature_matrix(adata, feature_source=feature_source, feature_key=feature_key)
    labels_array = series.to_numpy()
    data_tag = str(
        getattr(adata, "filename", None)
        or adata.uns.get("dataset_name")
        or f"{adata.n_obs}x{X.shape[1]}"
    )
    if labels is None:
        unique_labels = list(pd.Index(series).unique())
        labels = [label for label in unique_labels if label not in set(exclude_labels)]
    else:
        labels = [str(label) for label in labels if str(label) not in set(exclude_labels)]

    rows: list[dict] = []
    for target_label in labels:
        learned = _learn_perturbation_representation_from_matrix(
            X=X,
            labels=labels_array,
            data_tag=data_tag,
            target_label=target_label,
            feature_source=feature_source,
            feature_key=feature_key,
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            max_iter=max_iter,
            cv_folds=cv_folds,
            random_state=random_state,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
        summary = learned_quality_summary(learned)
        summary.update(
            {
                "perturbation_key": perturbation_key,
                "feature_source": feature_source,
                "feature_key": feature_key,
                "representation_mode": "learned_mlp",
                "hidden_layer_sizes": hidden_layer_sizes,
                "activation": activation,
                "alpha": alpha,
                "max_iter": max_iter,
                "cv_folds": learned["cv_folds"],
                "random_state": random_state,
            }
        )
        rows.append(summary)

    return pd.DataFrame(rows)


def check_representation_quality(
    learned_t1: dict,
    learned_t2: dict,
    auc_cutoff: float,
) -> tuple[bool, str | None]:
    if learned_t1["filtered_out"]:
        return True, f"{learned_t1['target_label']} could not be trained: {learned_t1['filter_reason']}"
    if learned_t2["filtered_out"]:
        return True, f"{learned_t2['target_label']} could not be trained: {learned_t2['filter_reason']}"
    if not np.isfinite(learned_t1["oof_auc"]) or not np.isfinite(learned_t2["oof_auc"]):
        return True, "oof_auc is not finite for one or both perturbations"
    if learned_t1["oof_auc"] < auc_cutoff or learned_t2["oof_auc"] < auc_cutoff:
        return True, (
            "perturbation predictor ROC-AUC below cutoff "
            f"{auc_cutoff}: {learned_t1['target_label']}={learned_t1['oof_auc']:.3f}, "
            f"{learned_t2['target_label']}={learned_t2['oof_auc']:.3f}"
        )
    return False, None


def learned_quality_summary(learned: dict) -> dict:
    return {
        "target_label": learned["target_label"],
        "oof_auc": learned["oof_auc"],
        "n_positive": learned["n_positive"],
        "n_negative": learned["n_negative"],
        "filtered_out": learned["filtered_out"],
        "filter_reason": learned["filter_reason"],
        "representation_dim": learned["representation_dim"],
        "cache_key": learned["cache_key"],
        "cache_paths": learned["cache_paths"],
    }
