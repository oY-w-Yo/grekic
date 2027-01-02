"""Public identities and the two solver entry points."""

import inspect

import numpy as np
import pytest

import grekic as g
from grekic import greedy, kernel
from grekic.analysis import verify_iteration
from grekic.utils import estimate_cond


def test_public_imports_and_optional_scores():
    for package in (greedy, kernel):
        for name in package.__all__:
            assert getattr(g, name) is getattr(package, name)
    for name in (
        "_Solver",
        "GreedyFitResult",
        "fit_greedy_model",
        "NewtonBasis",
        "NewtonExpansion",
        "FunctionalPairRegistry",
        "PolynomialKernel",
    ):
        assert not hasattr(g, name)
    assert callable(verify_iteration)
    new = g.PointSelectionResult(2, abs_residual=1.0, power=4.0, rule_name="external")
    assert new == g.PointSelectionResult(2, None, None, 1.0, 4.0, "external", None)
    with pytest.raises(TypeError):
        g.PointSelectionResult(0)


@pytest.mark.parametrize(
    "cls,budget,fit_names",
    [
        (g.GreKInterpolator, "max_centers", ["X", "y"]),
        (g.GreKCollocator, "max_functionals", ["X", "L", "y"]),
    ],
)
def test_signatures_and_delivery(cls, budget, fit_names):
    params = inspect.signature(cls).parameters
    assert list(params)[:3] == ["kernel", "selection_rule", budget]
    assert all(p.default == inspect.Parameter.empty for p in list(params.values())[:3])
    assert all(p.kind == p.KEYWORD_ONLY for p in list(params.values())[3:])
    args = (g.GaussianKernel(), g.point_selection_rule_from_config("f_greedy"), 2)
    with pytest.raises(TypeError):
        cls(*args, g.KeepLastModelSelectionRule())
    model = cls(**dict(zip(params, args)))
    assert not model.is_fitted_
    fit = inspect.signature(model.fit).parameters
    assert list(fit) == fit_names + (["names"] if cls is g.GreKCollocator else []) + [
        "preselected_indices",
        "step_observer",
    ]
    for k in set(fit) - set(fit_names):
        assert fit[k].kind == inspect.Parameter.KEYWORD_ONLY
    inputs = {"X": [[0], [1]], "y": [1, 2], "L": g.Operator(value=1)}
    model.fit(**{k: inputs[k] for k in fit_names})
    assert model.n_selected_ == 2
    assert model.fit_config_[budget] == 2
    assert model.retained_quality_ == model.history_.records[-1].quality()
    assert model.get_kernel_expansion().eval(inputs["X"]) == pytest.approx([1, 2])
    for key in (
        "terminal_quality_",
        "selected_condition_scales_",
        "condition_scales_",
        "selected_functionals_",
        "get_newton_expansion",
        "estimate_cond",
        "verify_iteration",
    ):
        assert not hasattr(model, key)


def test_estimate_cond_uses_requested_matrix():
    assert estimate_cond([[3, 1], [1, 3]]) == pytest.approx(2)
    assert estimate_cond(np.diag([1e308, 5e307])) == pytest.approx(2)
    for matrix in (np.diag([1.0, -1.0]), np.ones((2, 2))):
        with pytest.warns(RuntimeWarning):
            assert np.isnan(estimate_cond(matrix))
    for matrix in ([[1, 2]], [[True]], [[1j]], [[np.nan]], np.empty((0, 0))):
        with pytest.raises(ValueError):
            estimate_cond(matrix)
