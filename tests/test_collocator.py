import json

import numpy as np
import pytest

import grekic
from grekic.collocation import (
    CollocationData,
    FunctionalConditions,
    LaplacianFunctional,
    ValueFunctional,
    neumann_functional,
    robin_functional,
    second_order_elliptic_functional,
)
from grekic.collocation import GeneralizedKernelEvaluator, GreKCollocator
from grekic import GaussianKernel, Matern52Kernel, point_selection_rule_from_config
from grekic.greedy import KeepLastModelSelectionRule


def _data():
    X = np.array([[-1.0], [-0.25], [0.4], [1.0]])
    y = np.array([0.2, 1.1, -0.3, 0.7])
    return CollocationData(
        conditions=(
            FunctionalConditions(
                name="values",
                collocation_points=X,
                targets=y,
                functional=ValueFunctional(),
            ),
        )
    )


def _collocator(**kwargs):
    options = {
        "generalized_kernel_evaluator": GeneralizedKernelEvaluator(GaussianKernel(gamma=0.9)),
        "point_selection_rule": point_selection_rule_from_config("f_greedy"),
        "max_terms": 3,
    }
    options.update(kwargs)
    return GreKCollocator(**options)


def test_collocator_is_exported_from_package_root():
    assert grekic.GreKCollocator is GreKCollocator


def test_fit_returns_self_and_exposes_canonical_selected_model():
    data = _data()
    collocator = _collocator()

    returned = collocator.fit(data)

    assert returned is collocator
    assert collocator.is_fitted_ is True
    assert collocator.n_selected_ == len(collocator.selected_condition_indices_)
    assert collocator.n_selected_ == len(
        collocator.selected_representer_coefficients_
    )
    assert not hasattr(collocator, "selected_conditions_")
    for attr in ("collocation_data_", "retained_state_", "condition_scales_"):
        with pytest.raises(RuntimeError, match="requires retain_fit_state=True"):
            getattr(collocator, attr)


def test_selected_result_arrays_are_returned_as_copies():
    collocator = _collocator().fit(_data())

    indices = collocator.selected_condition_indices_
    coefficients = collocator.selected_representer_coefficients_
    indices[:] = -1
    coefficients[:] = 0.0

    assert np.all(collocator.selected_condition_indices_ >= 0)
    assert np.any(collocator.selected_representer_coefficients_ != 0.0)


@pytest.mark.parametrize(
    "operation",
    [
        lambda solver: solver.selected_condition_indices_,
        lambda solver: solver.selected_representer_coefficients_,
        lambda solver: solver.condition_scales_,
        lambda solver: solver.selected_condition_scales_,
        lambda solver: solver.fit_time_sec,
        lambda solver: solver.result_summary(),
        lambda solver: solver.predict(np.array([[0.0]])),
        lambda solver: solver.evaluate(ValueFunctional(), np.array([[0.0]])),
    ],
)
def test_fitted_result_access_is_rejected_before_fit(operation):
    with pytest.raises(RuntimeError, match="before fit"):
        operation(_collocator())


def test_max_terms_larger_than_condition_count_selects_each_condition_once():
    data = _data()
    collocator = _collocator(max_terms=20).fit(data)

    assert collocator.n_selected_full_ == data.n_conditions
    assert len(np.unique(collocator.history_.get_field_values(
        "selected_candidate_index"
    ))) == data.n_conditions


def test_mixed_value_laplacian_conditions_run_through_collocator():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])

    def exact(X):
        x = X[:, 0]
        return np.sin(1.2 * x) + 0.2 * x

    def exact_laplacian(X):
        x = X[:, 0]
        return -(1.2**2) * np.sin(1.2 * x)

    data = CollocationData((
        FunctionalConditions(
            "interior_laplacian",
            X_laplacian,
            exact_laplacian(X_laplacian),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "boundary_values",
            X_value,
            exact(X_value),
            ValueFunctional(),
        ),
    ))
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(GaussianKernel(gamma=0.8)),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
    ).fit(data)

    assert collocator.n_selected_ == data.n_conditions
    np.testing.assert_allclose(
        collocator.evaluate(LaplacianFunctional(), X_laplacian),
        exact_laplacian(X_laplacian),
        rtol=0.0,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        collocator.predict(X_value),
        exact(X_value),
        rtol=0.0,
        atol=1e-11,
    )


def test_condition_normalization_gives_unit_initial_power_and_same_solution():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])

    def exact(X):
        x = X[:, 0]
        return np.sin(1.2 * x) + 0.2 * x

    data = CollocationData((
        FunctionalConditions(
            "interior_laplacian",
            X_laplacian,
            -(1.2**2) * np.sin(1.2 * X_laplacian[:, 0]),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "boundary_values",
            X_value,
            exact(X_value),
            ValueFunctional(),
        ),
    ))
    kernel = GaussianKernel(gamma=0.8)
    options = dict(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(kernel),
        point_selection_rule=point_selection_rule_from_config("p_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
    )
    unnormalized = GreKCollocator(**options).fit(data)
    normalized = GreKCollocator(
        **options,
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(data)

    expected_scales = np.sqrt(
        GeneralizedKernelEvaluator(kernel).assemble_diagonal(data)
    )
    np.testing.assert_allclose(
        normalized.condition_scales_,
        expected_scales,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        normalized.retained_state_.initial_power_candidates_sq,
        1.0,
        rtol=0.0,
        atol=2e-16,
    )
    np.testing.assert_allclose(
        normalized.selected_condition_scales_,
        expected_scales[normalized.selected_condition_indices_],
        rtol=0.0,
        atol=0.0,
    )

    X_query = np.linspace(-0.9, 0.9, 21)[:, None]
    np.testing.assert_allclose(
        normalized.predict(X_query),
        unnormalized.predict(X_query),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        normalized.evaluate(LaplacianFunctional(), X_query),
        unnormalized.evaluate(LaplacianFunctional(), X_query),
        rtol=1e-11,
        atol=1e-11,
    )


def test_condition_normalization_flag_must_be_bool():
    with pytest.raises(TypeError, match="normalize_conditions must be a bool"):
        _collocator(normalize_conditions=1)


def test_result_summary_reports_group_selection_and_normalization():
    X_laplacian = np.array([[-0.6], [0.0], [0.55]])
    X_value = np.array([[-1.0], [1.0]])
    data = CollocationData((
        FunctionalConditions(
            "interior",
            X_laplacian,
            np.array([0.4, -0.2, 0.7]),
            LaplacianFunctional(),
        ),
        FunctionalConditions(
            "dirichlet",
            X_value,
            np.array([0.1, -0.3]),
            ValueFunctional(),
        ),
    ))
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(GaussianKernel(gamma=0.8)),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
    ).fit(data)

    summary = collocator.result_summary()

    json.dumps(summary, allow_nan=False)
    assert collocator.fit_time_sec >= 0.0
    assert summary["solver_type"] == "GreKCollocator"
    assert summary["config"]["normalize_conditions"] is True
    assert summary["model"]["n_selected_conditions"] == data.n_conditions
    assert summary["model"]["condition_group_counts"] == {
        "available": {"interior": 3, "dirichlet": 2},
        "selected": {"interior": 3, "dirichlet": 2},
    }
    assert len(summary["model"]["selected_condition_names"]) == data.n_conditions
    assert summary["model"]["condition_scales"]["count"] == data.n_conditions
    assert "values" not in summary["model"]["condition_scales"]
    assert "values" in summary["model"]["selected_condition_scales"]
    assert summary["config"]["retain_fit_state"] is False
    assert len(summary["training_history"]) == collocator.n_selected_full_


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernel(gamma=1.5),
        Matern52Kernel(gamma=2.0),
    ],
)
@pytest.mark.parametrize("bc_mode", ["mixed_dirichlet_neumann", "pure_robin", "mixed_dirichlet_robin"])
def test_2d_elliptic_bvp_with_neumann_and_robin_bcs(kernel, bc_mode):
    # Exact solution: u(x, y) = sin(pi x) * cos(pi y / 2) + 0.2 * x^2
    def u_exact(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.sin(np.pi * x) * np.cos(0.5 * np.pi * y) + 0.2 * x * x

    def grad_u_exact(pts):
        x, y = pts[:, 0], pts[:, 1]
        ux = np.pi * np.cos(np.pi * x) * np.cos(0.5 * np.pi * y) + 0.4 * x
        uy = -0.5 * np.pi * np.sin(np.pi * x) * np.sin(0.5 * np.pi * y)
        return np.column_stack((ux, uy))

    def op_u_exact(pts):
        # (-Delta + 1.5 I) u
        x, y = pts[:, 0], pts[:, 1]
        lap = -1.25 * (np.pi**2) * np.sin(np.pi * x) * np.cos(0.5 * np.pi * y) + 0.4
        return -lap + 1.5 * u_exact(pts)

    ax = np.linspace(0.0, 1.0, 13)[1:-1]
    xx, yy = np.meshgrid(ax, ax, indexing="ij")
    X_int = np.column_stack((xx.ravel(), yy.ravel()))

    b_ax = np.linspace(0.0, 1.0, 13)[1:-1]
    X_left = np.column_stack((np.zeros_like(b_ax), b_ax))
    X_right = np.column_stack((np.ones_like(b_ax), b_ax))
    X_bottom = np.column_stack((b_ax, np.zeros_like(b_ax)))
    X_top = np.column_stack((b_ax, np.ones_like(b_ax)))
    N_left = np.tile([-1.0, 0.0], (len(X_left), 1))
    N_right = np.tile([1.0, 0.0], (len(X_right), 1))
    N_bottom = np.tile([0.0, -1.0], (len(X_bottom), 1))
    N_top = np.tile([0.0, 1.0], (len(X_top), 1))

    op = second_order_elliptic_functional(diffusion=1.0, reaction=1.5)
    groups = [
        FunctionalConditions("interior", X_int, op_u_exact(X_int), op),
    ]

    if bc_mode == "mixed_dirichlet_neumann":
        X_dir = np.vstack((X_left, X_bottom))
        X_neu = np.vstack((X_right, X_top))
        N_neu = np.vstack((N_right, N_top))
        groups.append(FunctionalConditions("dirichlet", X_dir, u_exact(X_dir), ValueFunctional()))
        groups.append(
            FunctionalConditions(
                "neumann",
                X_neu,
                np.sum(N_neu * grad_u_exact(X_neu), axis=1),
                neumann_functional(N_neu),
            )
        )
    elif bc_mode == "pure_robin":
        X_rob = np.vstack((X_left, X_right, X_bottom, X_top))
        N_rob = np.vstack((N_left, N_right, N_bottom, N_top))
        alpha, beta = 2.0, 1.0
        targets_rob = alpha * u_exact(X_rob) + beta * np.sum(N_rob * grad_u_exact(X_rob), axis=1)
        groups.append(
            FunctionalConditions(
                "robin",
                X_rob,
                targets_rob,
                robin_functional(N_rob, alpha=alpha, beta=beta),
            )
        )
    else:
        X_dir = np.vstack((X_left, X_right))
        X_rob = np.vstack((X_bottom, X_top))
        N_rob = np.vstack((N_bottom, N_top))
        alpha, beta = 1.5, 0.75
        targets_rob = alpha * u_exact(X_rob) + beta * np.sum(N_rob * grad_u_exact(X_rob), axis=1)
        groups.append(FunctionalConditions("dirichlet", X_dir, u_exact(X_dir), ValueFunctional()))
        groups.append(
            FunctionalConditions(
                "robin",
                X_rob,
                targets_rob,
                robin_functional(N_rob, alpha=alpha, beta=beta),
            )
        )

    data = CollocationData(tuple(groups))
    collocator = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(kernel),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
        power_tol=1e-12,
        residual_tol=1e-10,
    ).fit(data)

    test_pts = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.25], [0.3, 0.7]])
    pred = collocator.predict(test_pts)
    tol = 1e-4 if isinstance(kernel, GaussianKernel) else 5e-3
    np.testing.assert_allclose(pred, u_exact(test_pts), rtol=0.0, atol=tol)

    # Also verify grouped evaluate() on Neumann & elliptic functionals
    n_test = np.array([[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8], [0.5, -0.5]])
    neu_pred = collocator.evaluate(neumann_functional(n_test), test_pts)
    neu_exact = np.sum(n_test * grad_u_exact(test_pts), axis=1)
    np.testing.assert_allclose(neu_pred, neu_exact, rtol=0.0, atol=5e-2 if isinstance(kernel, Matern52Kernel) else 2e-3)


def test_collocator_predict_summary_and_pickle_modes():
    import pickle

    X_int = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]])
    X_bc = np.array([[0.0, 0.5], [1.0, 0.5]])
    normals = np.array([[-1.0, 0.0], [1.0, 0.0]])
    data = CollocationData((
        FunctionalConditions(
            "interior",
            X_int,
            np.array([1.0, 2.0, 1.5]),
            second_order_elliptic_functional(1.0, 0.5),
        ),
        FunctionalConditions(
            "robin",
            X_bc,
            np.array([0.2, -0.3]),
            robin_functional(normals, alpha=1.0, beta=0.5),
        ),
    ))
    solver = GreKCollocator(
        generalized_kernel_evaluator=GeneralizedKernelEvaluator(GaussianKernel(gamma=1.0)),
        point_selection_rule=point_selection_rule_from_config("f_greedy"),
        max_terms=data.n_conditions,
        model_selection_rule=KeepLastModelSelectionRule(),
        normalize_conditions=True,
        retain_fit_state=True,
    ).fit(data)

    X_query = np.array([[0.3, 0.4], [0.6, 0.7]])
    pred_ref = solver.predict(X_query)
    p_sum = solver.predict_summary()
    assert p_sum["n_points"] == 2
    assert p_sum["n_selected_conditions"] == solver.n_selected_
    assert p_sum["predict_wall_time_sec"] >= 0.0
    json.dumps(p_sum, allow_nan=False)

    op = second_order_elliptic_functional(1.0, 0.5)
    op_ref = solver.evaluate(op, X_query)

    # Default pickle: compact evaluation-only state
    restored_default = pickle.loads(pickle.dumps(solver))
    assert not hasattr(restored_default, "_retained_state")
    assert not hasattr(restored_default, "_collocation_data")
    assert not hasattr(restored_default, "history_")
    np.testing.assert_allclose(restored_default.predict(X_query), pred_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(restored_default.evaluate(op, X_query), op_ref, rtol=1e-14, atol=1e-14)

    # Full pickle: preserves retained_state_, collocation_data_, history_
    solver._pickle_mode = "full"
    restored_full = pickle.loads(pickle.dumps(solver))
    assert restored_full.collocation_data_.n_conditions == data.n_conditions
    assert restored_full.retained_state_.basis_values.shape[1] == restored_full.n_selected_
    json.dumps(restored_full.result_summary(), allow_nan=False)
    np.testing.assert_allclose(restored_full.predict(X_query), pred_ref, rtol=1e-14, atol=1e-14)
