import inspect

import numpy as np
import pytest

import grekic
from grekic.greedy import (
    BaseModelSelectionRule,
    BasePointSelectionRule,
    BestScoreModelSelectionRule,
    BetaGreedyPointSelectionRule,
    PointSelectionResult,
    path_construction,
    process,
)
from grekic.interpolation import GreKInterpolator
from grekic.kernel import GaussianKernel


def test_process_compatibility_and_optional_scores():
    for name in (
        "GreedyState",
        "run_greedy_process",
        "compute_newton_basis_values",
        "PowerTooSmallError",
        "GreedyProcessResult",
    ):
        assert getattr(process, name) is getattr(path_construction, name)
    assert issubclass(BetaGreedyPointSelectionRule, BasePointSelectionRule)
    assert issubclass(BestScoreModelSelectionRule, BaseModelSelectionRule)
    new = PointSelectionResult(2, abs_residual=1.0, power=4.0, rule_name="custom")
    assert new == PointSelectionResult(2, None, None, 1.0, 4.0, "custom", None)
    with pytest.raises(TypeError):
        PointSelectionResult(0)


def _solver() -> GreKInterpolator:
    return GreKInterpolator(
        kernel=GaussianKernel(gamma=0.8),
        point_selection_rule=grekic.point_selection_rule_from_config("f_greedy"),
        max_centers=2,
    )


def test_grek_interpolator_constructor_signature():
    parameters = inspect.signature(GreKInterpolator).parameters

    assert list(parameters) == [
        "kernel",
        "point_selection_rule",
        "max_centers",
        "model_selection_rule",
        "power_tol",
        "residual_tol",
        "verbose",
        "report_every",
        "store_cond",
        "retain_fit_state",
        "residual_max_tol",
        "power_max_tol",
        "stopping_mode",
    ]
    assert parameters["power_tol"].default == 1e-14
    assert parameters["residual_tol"].default == 0.0
    assert parameters["verbose"].default is False
    assert parameters["report_every"].default == 10
    assert parameters["store_cond"].default is False
    assert parameters["retain_fit_state"].default is False

    for name, value in (
        ("residual_max_tol", 0.0),
        ("power_max_tol", 0.0),
        ("stopping_mode", "all"),
    ):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default == value


def test_grek_interpolator_fit_and_predict_signatures():
    assert list(inspect.signature(GreKInterpolator.fit).parameters) == [
        "self",
        "X",
        "y",
        "preselected_indices",
    ]
    assert list(inspect.signature(GreKInterpolator.predict).parameters) == [
        "self",
        "X",
    ]

    p = inspect.signature(GreKInterpolator.fit).parameters["preselected_indices"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None


def test_fitted_interpolator_keeps_public_result_surface():
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([-0.5, 1.0, 0.25])
    solver = GreKInterpolator(
        kernel=_solver().kernel,
        point_selection_rule=_solver().point_selection_rule,
        max_centers=_solver().max_centers,
        retain_fit_state=True,
    )

    returned = solver.fit(X, y)

    assert returned is solver
    for name in [
        "is_fitted_",
        "n_selected_",
        "n_selected_full_",
        "retained_iteration_",
        "stop_reason_",
        "history_",
        "retained_state_",
        "training_data_",
        "selected_centers_",
        "selected_kernel_coefficients_",
        "fit_time_sec",
    ]:
        assert hasattr(solver, name), name
    for method_name in [
        "fit",
        "predict",
        "estimate_cond",
        "predict_summary",
        "result_summary",
    ]:
        assert callable(getattr(solver, method_name))


def test_public_imports_preserve_identity_across_move():
    """B0. The baseline includes the root, subpackages and defining modules."""
    import importlib
    import json
    from pathlib import Path

    baseline = json.loads(Path(__file__).with_name("public_d42e234.json").read_text())
    removed = {"PolynomialKernel"}
    seen = {}
    for path, names in baseline.items():
        module = importlib.import_module(path)
        expected = set(names.split()) - removed
        assert not any(hasattr(module, name) for name in removed)
        for name in expected:
            obj = getattr(module, name)
            if name in {"LaplacianFunctional", "ValueFunctional"}:
                assert obj.__name__ == name
            assert seen.setdefault(name, obj) is obj, (name, path)
        if hasattr(module, "__all__"):
            assert expected <= set(module.__all__)
            assert removed.isdisjoint(module.__all__)
    new = {"PartialDerivativeFunctional", "NewtonBasis", "NewtonExpansion", "KernelExpansion"}
    assert len(grekic.__all__) == 55
    assert set(grekic.__all__) == (set(baseline["grekic"].split()) - removed) | new
    for name in new:
        package = grekic.kernel if name == "PartialDerivativeFunctional" else grekic.expansion
        assert getattr(grekic, name) is getattr(package, name)
    assert grekic.interpolation.data.TrainingData is grekic.interpolation.samples.TrainingData
    assert grekic.greedy.process.GreedyState is grekic.greedy.path_construction.GreedyState
