"""C. Candidate scores, their units and the prefix selected across steps."""

import math

import numpy as np
import pytest

import grekic as g
from grekic.greedy import BetaGreedyPointSelectionRule

from ..factories import solver_for_values
from ..kernels import FeatureKernel


@pytest.mark.parametrize("beta", [0.0, 1e-16, 0.25, 0.3, 0.5, 1.0, 1.25, 4.0, np.inf])
def test_scores_against_independent_high_precision_products(beta):
    from decimal import Decimal, localcontext

    # Competing small and large inputs. A mask removes one mathematically
    # dominant candidate. Decimal exponents operate on the original floats.
    x = np.array([1e-200, 1e-120, 1.0, 1e200, 3.0, 1.5])
    p = np.array([1e-190, 1e-180, 1e10, 1e160, 1e-140, 1.0])
    mask = [False, False, False, True, False, False]
    with localcontext() as ctx:
        ctx.prec = 100
        expected = {}
        for i in np.flatnonzero(~np.array(mask)):
            a, q, b = (Decimal.from_float(float(z)) for z in (x[i], p[i], beta))
            expected[i] = a / q if beta == np.inf else a**b * q ** (1 - b)
        best = max(expected, key=expected.get)
        score = float(expected[best])
        log_score = float(expected[best].ln())
    actual = BetaGreedyPointSelectionRule(beta).select(x, p, mask)
    assert actual.candidate_index == best
    eps = 8 * np.finfo(float).eps
    assert actual.log_score == pytest.approx(log_score, rel=eps, abs=eps)
    if np.isfinite(score):
        assert actual.score == pytest.approx(score, rel=eps * 4, abs=0.0)
    else:
        assert actual.score == np.inf


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("scalar", [int, np.int64, np.uint64])
def test_custom_integer_scores_keep_their_order(kind, scalar):
    class Sequence:
        rule_name = "sequence"

        def select(self, a, p, mask):
            i = int(np.flatnonzero(~mask)[0])
            return g.PointSelectionResult(
                i,
                score=scalar(2**53 + 1 - i),
                abs_residual=a[i],
                power=p[i],
                rule_name=self.rule_name,
            )

        def to_dict(self):
            return {"name": self.rule_name}

    x = np.eye(2)
    model, data = solver_for_values(
        kind,
        x,
        [1.0, 2.0],
        kernel=FeatureKernel(),
        rule=Sequence(),
        model_selection_rule=g.BestScoreModelSelectionRule("selection_score"),
    )
    model.fit(*data)
    assert [r.selection_score for r in model.history_.records] == [2**53 + 1, 2**53]
    assert model.retained_iteration_ == 2
    np.testing.assert_array_equal(model.predict(x).ravel(), [1.0, 2.0])


@pytest.mark.parametrize("kind", ["point", "raw"])
@pytest.mark.parametrize("beta", [0.1, 1e-17, 1.75])
def test_finite_score_near_float_max(kind, beta):
    from decimal import Decimal, localcontext

    high = float(np.finfo(float).max)
    previous = float(np.nextafter(high, 0.0))
    y, floor = {
        0.1: (high, previous),
        1e-17: (high / 4, high),
        1.75: (previous, float(np.nextafter(previous, 0.0))),
    }[beta]
    with localcontext() as ctx:
        ctx.prec = 100
        x, p, b = map(Decimal.from_float, (y, floor, beta))
        expected = float(x**b * p ** (1 - b))
    model, data = solver_for_values(
        kind,
        [[0.0]],
        [y],
        rule=BetaGreedyPointSelectionRule(beta, power_floor=floor),
        model_selection_rule=g.BestScoreModelSelectionRule("selection_score"),
    )
    model.fit(*data)
    assert model.history_.records[0].selection_score == expected
    assert model.result_summary()["history"][0]["selection_score"] == expected


@pytest.mark.parametrize("beta", [65 / 64, 65 / 128, 65.0, 1 / 128])
def test_score_order_on_either_side_of_an_algebraic_tie(beta):
    # The exponents cancel exactly at the middle point. Away from the
    # rounding boundary the exact monotonicity in a determines the winner.
    m, n = beta.as_integer_ratio()
    p = [2.0**-9, 2.0 ** (m - 9)]
    rule = BetaGreedyPointSelectionRule(beta)
    for sign in (-1, 1):
        a = [2.0**-9, 2.0 ** (m - n - 9) * (1 + sign * 2.0**-24)]
        for step in (1, -1):
            selected = rule.select(a[::step], p[::step], [False, False])
            assert selected.candidate_index == int(sign == step)


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_finite_beta_keeps_the_power_factor_for_equal_ratios(factor):
    # Even though the ordinary scores both overflow or underflow, log(2)
    # still separates the two finite-beta scores at this scale.
    power = np.array([1.0, 2.0])
    args = (factor * power, power, [False, False])
    assert BetaGreedyPointSelectionRule(2048).select(*args).candidate_index == 1
    assert BetaGreedyPointSelectionRule(np.inf).select(*args).candidate_index == 0


def test_small_positive_beta_breaks_a_power_tie_with_residual():
    power = np.array([2.0, 2.0, 1.99])
    args = ([1.0, 2.0, 3.0], power, [False] * 3)
    assert BetaGreedyPointSelectionRule(1e-10).select(*args).candidate_index == 1
    assert BetaGreedyPointSelectionRule(0.0).select(*args).candidate_index == 0


@pytest.mark.parametrize("scale", ["raw", "normalize_conditions"])
def test_history_uses_actual_scoring_units(scale):
    class Report(g.BetaGreedyPointSelectionRule):
        def select(self, a, p, mask):
            a[:] = p[:] = 0
            mask[:] = True
            return g.PointSelectionResult(0, 0.0, -np.inf, -7.0, np.nan, "custom")

    solver = g.GreKCollocator(
        g.GaussianKernel(gamma=0.5),
        Report(1.0),
        1,
        normalize_conditions=scale == "normalize_conditions",
    ).fit([[0.0], [1.0]], g.Operator(gradient=[[2.0], [1.0]]), [6.0, 1.0])
    row = solver.history_.records[0]
    assert row.selected_abs_residual == (6 if scale == "raw" else 3)
    assert row.selected_power == (2 if scale == "raw" else 1)
    assert row.normalizer == (1 if scale == "normalize_conditions" else 2)
    assert row.selection_log_score == -np.inf and row.selection_rule_name == "custom"


@pytest.mark.parametrize(
    "p,y",
    [([25.0, 1.0], [5.0, 1.0]), ([49.0, np.nextafter(3249.0, math.inf)], [7.0, 57.0])],
)
@pytest.mark.parametrize("field", ["selection_score", "selection_log_score"])
def test_close_scores_use_the_requested_record(p, y, field):
    model, data = solver_for_values(
        "point",
        np.diag(p),
        y,
        beta=2,
        kernel=FeatureKernel(),
        model_selection_rule=g.BestScoreModelSelectionRule(field),
    )
    model.fit(*data)
    values = [getattr(row, field) for row in model.history_.records]
    assert len(values) == 2
    assert model.retained_iteration_ == 1 + np.argmin(values)


def test_score_selection_uses_the_configured_scale():
    model, data = solver_for_values(
        "normalize_conditions",
        np.diag([4.0, 1.0]),
        [2, 1],
        kernel=FeatureKernel(),
        model_selection_rule=g.BestScoreModelSelectionRule("selection_score"),
    )
    model.fit(*data)
    assert [r.selected_candidate_index for r in model.history_.records] == [1, 0]
    assert [r.selection_score for r in model.history_.records] == [1, 0.5]
    assert model.retained_iteration_ == 2


@pytest.mark.parametrize("metric", ["selection_score", "selection_log_score"])
def test_small_ratio_factor_does_not_change_retained_prefix(metric):
    # Orthogonal rows make the selected scores 2**-674.25 and 2**-674.5.
    beta = 1075.5
    x = np.diag([2.0**401, 1.0])
    y = [2.0**400, 2.0 ** (-674.25 / beta)]
    model, data = solver_for_values(
        "raw",
        x,
        y,
        kernel=FeatureKernel(),
        beta=beta,
        model_selection_rule=g.BestScoreModelSelectionRule(metric),
    )
    model.fit(*data)
    records = model.history_.records
    assert [r.selected_candidate_index for r in records] == [1, 0]
    assert records[1].selection_score == pytest.approx(2.0**-674.5, rel=1e-12, abs=0)
    assert model.retained_iteration_ == 2
    assert model.predict([[1, 0]]).item() == pytest.approx(0.5)


@pytest.mark.parametrize(
    "beta,powers,targets",
    [
        (2.0**52, [1.5, 3.5], [np.nextafter(1.5, np.inf), 3.5]),
        (3.45e18, [1.25, 2.25], np.nextafter([1.25, 2.25], 0.0)),
        (
            7.0e18,
            [1.5 * 2.0**500, 2.0**450],
            np.nextafter([1.5 * 2.0**500, 2.0**450], 0.0),
        ),
    ],
)
@pytest.mark.parametrize("field", ["selection_score", "selection_log_score"])
def test_large_exponents_preserve_representable_scores_and_retained_model(
    beta, powers, targets, field
):
    # Each candidate is orthogonal to the other. The second score is unchanged
    # by the first update. Use the actual stored floats in the reference.
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 90
        scores = [
            float(Decimal(p) * (Decimal(float(r)) / Decimal(p)) ** Decimal(beta))
            for p, r in zip(powers, targets)
        ]
    model, data = solver_for_values(
        "raw",
        np.diag(powers),
        targets,
        kernel=FeatureKernel(),
        beta=beta,
        model_selection_rule=g.BestScoreModelSelectionRule(field),
    )
    model.fit(*data)
    records = model.history_.records
    assert [r.selected_candidate_index for r in records] == list(
        np.argsort(scores)[::-1]
    )
    np.testing.assert_allclose(
        [r.selection_score for r in records],
        sorted(scores, reverse=True),
        rtol=1.0e-12,
        atol=0.0,
    )
    assert model.retained_iteration_ == 2
    np.testing.assert_allclose(model.predict(np.diag(powers)), targets, rtol=1.0e-14)
