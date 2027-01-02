"""Fresh solver instances and input tuples for unit and behavior tests."""

import numpy as np

import grekic as g


def value_conditions():
    x = np.array([[-1.0], [-0.25], [0.4], [1.0]])
    y = np.array([0.2, 1.1, -0.3, 0.7])
    return x, g.Operator(value=1.0), y


def value_collocator(**kwargs):
    options = {
        "kernel": g.GaussianKernel(gamma=0.9),
        "selection_rule": g.point_selection_rule_from_config("f_greedy"),
        "max_functionals": 3,
    }
    options.update(kwargs)
    return g.GreKCollocator(**options)


def interpolator(max_centers, *, gamma=1.0, **options):
    return g.GreKInterpolator(
        kernel=g.GaussianKernel(gamma=gamma),
        selection_rule=g.point_selection_rule_from_config("f_greedy"),
        max_centers=max_centers,
        **options,
    )


def solver_for_values(
    kind, x, y, *, kernel=None, beta=1, budget=None, rule=None, **options
):
    kernel = g.GaussianKernel() if kernel is None else kernel
    args = (
        g.BetaGreedyPointSelectionRule(beta) if rule is None else rule,
        len(x) if budget is None else budget,
    )
    if kind == "point":
        return g.GreKInterpolator(kernel, *args, **options), (x, y)
    if kind == "normalize_conditions":
        options["normalize_conditions"] = True
    elif kind != "raw":
        raise ValueError(f"Unknown solver kind {kind!r}.")
    return g.GreKCollocator(kernel, *args, **options), (x, g.Operator(value=1.0), y)
