from __future__ import annotations

import numpy as np
import pandas as pd

from arpi.utils import ensure_2d_matrix, to_dense_vector


def validate_groups(
    labels: pd.Series,
    treatment_1: str,
    treatment_2: str,
    control_label: str,
    min_cells_per_group: int,
) -> dict[str, int]:
    counts = {
        "control": int((labels == control_label).sum()),
        "treatment_1": int((labels == treatment_1).sum()),
        "treatment_2": int((labels == treatment_2).sum()),
    }
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Missing required perturbation group(s): {', '.join(missing)}.")
    too_small = [
        f"{name}={count}"
        for name, count in counts.items()
        if count < min_cells_per_group
    ]
    if too_small:
        raise ValueError(
            "Each group must have at least "
            f"{min_cells_per_group} cells; observed {', '.join(too_small)}."
        )
    return counts


def subset_single_perturbation_design(
    adata,
    perturbation_key: str,
    treatment_1: str,
    treatment_2: str,
    control_label: str,
    min_cells_per_group: int,
):
    if perturbation_key not in adata.obs:
        raise KeyError(f"adata.obs does not contain perturbation_key={perturbation_key!r}.")

    labels = adata.obs[perturbation_key]
    keep = labels.isin([control_label, treatment_1, treatment_2]).to_numpy()
    if not np.any(keep):
        raise ValueError("No cells match the requested control/treatment labels.")

    sub_labels = labels.iloc[np.flatnonzero(keep)]
    counts = validate_groups(
        sub_labels,
        treatment_1=treatment_1,
        treatment_2=treatment_2,
        control_label=control_label,
        min_cells_per_group=min_cells_per_group,
    )

    T1 = (sub_labels.to_numpy() == treatment_1).astype(float)
    T2 = (sub_labels.to_numpy() == treatment_2).astype(float)
    control = sub_labels.to_numpy() == control_label
    return keep, sub_labels.reset_index(drop=True), T1, T2, control, counts


def extract_embedding(adata, embedding_key: str, keep: np.ndarray) -> np.ndarray:
    if embedding_key not in adata.obsm:
        raise KeyError(f"adata.obsm does not contain embedding_key={embedding_key!r}.")

    embedding = ensure_2d_matrix(adata.obsm[embedding_key], embedding_key)
    if embedding.shape[0] != adata.n_obs:
        raise ValueError(
            f"Embedding {embedding_key!r} has {embedding.shape[0]} rows, "
            f"but adata has {adata.n_obs} observations."
        )
    return embedding[keep]


def extract_feature_matrix(
    adata,
    feature_source: str = "X",
    feature_key: str | None = None,
) -> np.ndarray:
    if feature_source == "X":
        return ensure_2d_matrix(adata.X, "adata.X")

    if feature_source == "obsm" or feature_source in adata.obsm:
        key = feature_key if feature_source == "obsm" else feature_source
        if key is None:
            raise ValueError(
                "feature_key is required when feature_source='obsm'."
            )
        if key not in adata.obsm:
            raise KeyError(f"adata.obsm does not contain feature_key={key!r}.")
        return ensure_2d_matrix(adata.obsm[key], key)

    raise ValueError(
        "feature_source must be 'X' or 'obsm'; "
        f"got {feature_source!r}."
    )


def extract_outcome(
    adata,
    keep: np.ndarray,
    outcome_key: str | None = None,
    outcome_source: str = "X",
    outcome: np.ndarray | None = None,
) -> np.ndarray:
    if outcome is not None:
        y = to_dense_vector(outcome)
        if y.shape[0] != adata.n_obs:
            raise ValueError(
                f"Provided outcome has length {y.shape[0]}, "
                f"but adata has {adata.n_obs} observations."
            )
        return y[keep].astype(float)

    if outcome_key is None:
        raise ValueError("outcome_key is required when outcome is not provided.")

    if outcome_source == "obs":
        if outcome_key not in adata.obs:
            raise KeyError(f"adata.obs does not contain outcome_key={outcome_key!r}.")
        return to_dense_vector(adata.obs[outcome_key].to_numpy())[keep].astype(float)

    if outcome_key not in adata.var_names:
        raise KeyError(f"adata.var_names does not contain outcome_key={outcome_key!r}.")

    var_idx = int(adata.var_names.get_loc(outcome_key))
    if outcome_source == "X":
        matrix = adata.X
    else:
        if outcome_source not in adata.layers:
            raise KeyError(f"adata.layers does not contain outcome_source={outcome_source!r}.")
        matrix = adata.layers[outcome_source]

    return to_dense_vector(matrix[keep, var_idx]).astype(float)
