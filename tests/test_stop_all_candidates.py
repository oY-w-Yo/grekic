"""Test that STOP_ALL_CANDIDATES triggers when max_centers > available candidates."""

import sys

import numpy as np
import pytest

sys.path.insert(0, "..")

from grekic import (
    GreKInterpolator,
    build_training_data,
    GaussianKernel,
    point_selection_rule_from_config,
)
from grekic.greedy.process import STOP_ALL_CANDIDATES


@pytest.fixture
def standard_data():
    """3 training points — trivial case."""
    X = np.array([[0.0], [0.5], [1.0]])
    y = np.array([0.0, 1.0, 0.0])
    return build_training_data(X, y)


@pytest.fixture
def gaussian_kernel():
    return GaussianKernel(gamma=1.0)


class TestGreKInterpolatorStopAllCandidates:
    """Solver should stop with STOP_ALL_CANDIDATES when n_trial < max_centers."""

    def test_all_candidates_selected(self, standard_data, gaussian_kernel):
        solver = GreKInterpolator(
            kernel=gaussian_kernel,
            point_selection_rule=point_selection_rule_from_config("f_greedy"),
            max_centers=100,  # >> n_trial = 3
            power_tol=0.0,
        )
        solver.fit(standard_data.X_candidates, standard_data.y_candidates)
        assert solver.stop_reason_ == STOP_ALL_CANDIDATES
        assert solver.n_selected_full_ == 3

    def test_max_centers_honored_when_smaller(self, standard_data, gaussian_kernel):
        solver = GreKInterpolator(
            kernel=gaussian_kernel,
            point_selection_rule=point_selection_rule_from_config("f_greedy"),
            max_centers=2,  # < n_trial = 3
        )
        solver.fit(standard_data.X_candidates, standard_data.y_candidates)
        assert solver.stop_reason_ == "max_centers"
        assert solver.n_selected_full_ == 2
