import numpy as np
import pytest

from arpi.projections import compute_projection_scores


def test_projection_scores_orient_and_standardize():
    Z = np.array(
        [
            [0.0, 0.0],
            [0.2, 0.1],
            [2.0, 0.0],
            [2.2, 0.1],
            [0.0, 3.0],
            [0.1, 3.2],
        ]
    )
    T1 = np.array([0, 0, 1, 1, 0, 0], dtype=float)
    T2 = np.array([0, 0, 0, 0, 1, 1], dtype=float)
    control = np.array([1, 1, 0, 0, 0, 0], dtype=bool)

    scores = compute_projection_scores(Z, Z, T1, T2, control)

    assert scores["s1"][T1.astype(bool)].mean() > scores["s1"][~T1.astype(bool)].mean()
    assert scores["s2"][T2.astype(bool)].mean() > scores["s2"][~T2.astype(bool)].mean()
    assert np.isclose(scores["s1"].mean(), 0.0)
    assert np.isclose(scores["s2"].std(ddof=1), 1.0)
    assert scores["s1_flipped"] is False
    assert scores["s2_flipped"] is False


def test_projection_scores_can_use_control_reference():
    Z = np.array(
        [
            [0.0],
            [0.1],
            [1.0],
            [1.1],
            [3.0],
            [3.1],
        ]
    )
    T1 = np.array([0, 0, 1, 1, 0, 0], dtype=float)
    T2 = np.array([0, 0, 0, 0, 1, 1], dtype=float)
    control = np.array([1, 1, 0, 0, 0, 0], dtype=bool)

    scores = compute_projection_scores(
        Z, Z, T1, T2, control, direction_reference="control", standardize_scores=False
    )

    assert np.allclose(scores["u1"], np.array([1.0]))
    assert np.allclose(scores["u2"], np.array([3.0]))


def test_projection_scores_reject_near_zero_variance():
    Z = np.ones((6, 2))
    T1 = np.array([0, 0, 1, 1, 0, 0], dtype=float)
    T2 = np.array([0, 0, 0, 0, 1, 1], dtype=float)
    control = np.array([1, 1, 0, 0, 0, 0], dtype=bool)

    with pytest.raises(ValueError, match="near-zero variance"):
        compute_projection_scores(Z, Z, T1, T2, control)
