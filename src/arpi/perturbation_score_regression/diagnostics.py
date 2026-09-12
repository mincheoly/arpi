from __future__ import annotations

import warnings

import numpy as np


def summarize_scores(
    s1: np.ndarray,
    s2: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    control: np.ndarray,
    s1_flipped: bool,
    s2_flipped: bool,
) -> dict:
    control_mask = control.astype(bool)
    return {
        "s1_mean_control": float(s1[control_mask].mean()),
        "s1_mean_treatment_1": float(s1[T1.astype(bool)].mean()),
        "s1_std": float(s1.std(ddof=1)),
        "s2_mean_control": float(s2[control_mask].mean()),
        "s2_mean_treatment_2": float(s2[T2.astype(bool)].mean()),
        "s2_std": float(s2.std(ddof=1)),
        "u1_norm": float(np.linalg.norm(u1)),
        "u2_norm": float(np.linalg.norm(u2)),
        "s1_flipped": bool(s1_flipped),
        "s2_flipped": bool(s2_flipped),
    }


def regression_diagnostics(fit, design, cov_type: str) -> dict:
    rank = int(np.linalg.matrix_rank(design.to_numpy(dtype=float)))
    condition_number = float(np.linalg.cond(design.to_numpy(dtype=float)))
    if rank < design.shape[1]:
        warnings.warn("Interaction regression design matrix is rank deficient.", RuntimeWarning)
    if condition_number > 1e8:
        warnings.warn(
            "Interaction regression design matrix has a high condition number.",
            RuntimeWarning,
        )
    return {
        "condition_number": condition_number,
        "r_squared": float(fit.rsquared),
        "rank": rank,
        "cov_type": cov_type,
    }
