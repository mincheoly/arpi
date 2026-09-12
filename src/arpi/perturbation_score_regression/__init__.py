"""Automatic Representation Projection for Interaction Testing."""

from arpi.api import test_interaction
from arpi.learned import learn_perturbation_representation, learn_perturbation_representations
from arpi.projections import compute_projection_scores
from arpi.regression import (
    build_design_matrix,
    fit_interaction_regression,
    wald_test_interaction,
)
from arpi.results import InteractionTestResult

__all__ = [
    "InteractionTestResult",
    "build_design_matrix",
    "compute_projection_scores",
    "fit_interaction_regression",
    "learn_perturbation_representation",
    "learn_perturbation_representations",
    "test_interaction",
    "wald_test_interaction",
]
