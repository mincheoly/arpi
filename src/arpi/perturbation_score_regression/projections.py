from __future__ import annotations

import numpy as np


def _mean_shift_direction(
    Z: np.ndarray,
    treatment: np.ndarray,
    control: np.ndarray,
    direction_reference: str,
) -> np.ndarray:
    treatment_mask = treatment.astype(bool)
    if direction_reference == "not_treatment":
        reference_mask = ~treatment_mask
    elif direction_reference == "control":
        reference_mask = control.astype(bool)
    else:
        raise ValueError(
            "direction_reference must be 'not_treatment' or 'control'; "
            f"got {direction_reference!r}."
        )
    return Z[treatment_mask].mean(axis=0) - Z[reference_mask].mean(axis=0)


def _score_from_direction(
    Z: np.ndarray,
    u: np.ndarray,
    treatment: np.ndarray,
    control: np.ndarray,
    direction_reference: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    score = Z @ u
    treatment_mask = treatment.astype(bool)
    comparison_mask = (
        ~treatment_mask if direction_reference == "not_treatment" else control.astype(bool)
    )
    flipped = False
    if score[treatment_mask].mean() < score[comparison_mask].mean():
        score = -score
        u = -u
        flipped = True
    return score, u, flipped


def _standardize_score(score: np.ndarray, name: str, eps: float) -> np.ndarray:
    std = float(score.std(ddof=1))
    if not np.isfinite(std) or std <= eps:
        raise ValueError(f"Projection score {name} has near-zero variance.")
    return (score - score.mean()) / std


def compute_projection_scores(
    Z1: np.ndarray,
    Z2: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    control: np.ndarray,
    direction_reference: str = "not_treatment",
    standardize_scores: bool = True,
    variance_epsilon: float = 1e-12,
) -> dict:
    if Z1.shape[0] != Z2.shape[0] or Z1.shape[0] != T1.shape[0] or T1.shape != T2.shape:
        raise ValueError("Embeddings and treatment indicators must have matching rows.")

    u1 = _mean_shift_direction(Z1, T1, control, direction_reference)
    u2 = _mean_shift_direction(Z2, T2, control, direction_reference)

    s1, u1, s1_flipped = _score_from_direction(Z1, u1, T1, control, direction_reference)
    s2, u2, s2_flipped = _score_from_direction(Z2, u2, T2, control, direction_reference)

    s1_std_before = float(s1.std(ddof=1))
    s2_std_before = float(s2.std(ddof=1))
    if standardize_scores:
        s1 = _standardize_score(s1, "s1", variance_epsilon)
        s2 = _standardize_score(s2, "s2", variance_epsilon)
    else:
        if s1_std_before <= variance_epsilon:
            raise ValueError("Projection score s1 has near-zero variance.")
        if s2_std_before <= variance_epsilon:
            raise ValueError("Projection score s2 has near-zero variance.")

    return {
        "s1": s1,
        "s2": s2,
        "u1": u1,
        "u2": u2,
        "s1_flipped": s1_flipped,
        "s2_flipped": s2_flipped,
        "s1_std_before_standardization": s1_std_before,
        "s2_std_before_standardization": s2_std_before,
    }
