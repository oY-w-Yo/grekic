"""One-step selection rules for greedy kernel methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

from ..utils.validation import (
    _as_1d_bool_array,
    _as_1d_finite_array,
    validate_nonnegative_float,
)


@dataclass(frozen=True)
class PointSelectionResult:
    """One selected observation, in scoring units.

    Scores and beta can be omitted by custom rules. The argument order
    preserves the original seven-positional-argument constructor.
    """

    candidate_index: int
    score: float | None = None
    log_score: float | None = None
    abs_residual: float | None = None
    power: float | None = None
    rule_name: str | None = None
    beta: float | None = None

    def __post_init__(self):
        if self.abs_residual is None or self.power is None or self.rule_name is None:
            raise TypeError("abs_residual, power and rule_name are required.")


class BasePointSelectionRule(ABC):
    """Interface for choosing one unselected candidate, independent of fitting."""

    @property
    @abstractmethod
    def rule_name(self) -> str: ...

    @abstractmethod
    def select(self, abs_residual, power, selected_mask) -> PointSelectionResult: ...

    @abstractmethod
    def to_dict(self) -> dict: ...


_RULE_NAMES = {
    0.0: "p_greedy",
    0.5: "f_times_p_greedy",
    1.0: "f_greedy",
    np.inf: "f_over_p_greedy",
}


class NoEligibleCandidateError(ValueError):
    """A rule that divides by power has no positive-power candidate left."""


@dataclass(frozen=True)
class BetaGreedyPointSelectionRule(BasePointSelectionRule):
    """Maximize abs(r)**beta * P**(1-beta), or abs(r)/P for beta=inf.

    Rules with beta > 1 require positive power, even with explicit numerical
    floors. Ties prefer positive power, then the earliest candidate. The
    default leaves exact zero scores at zero, with logarithm -inf. Explicit
    floors affect ranking for mixed rules and only reporting for pure f and P.
    """

    beta: float
    power_floor: float | None = None
    residual_floor: float | None = None
    rule_name_override: str | None = None

    def __post_init__(self) -> None:
        beta = self.beta
        if isinstance(beta, (float, np.floating)) and beta == np.inf:
            object.__setattr__(self, "beta", float("inf"))
        else:
            object.__setattr__(self, "beta", validate_nonnegative_float(beta, name="beta"))
        for name in ("power_floor", "residual_floor"):
            value = getattr(self, name)
            if value is not None:
                value = validate_nonnegative_float(value, name=name)
                if name == "power_floor" and value == 0:
                    raise ValueError("power_floor must be finite and > 0.")
                object.__setattr__(self, name, value)

    @property
    def rule_name(self) -> str:
        if self.rule_name_override:
            return self.rule_name_override
        return _RULE_NAMES.get(self.beta, "beta_greedy")

    def to_dict(self) -> dict:
        return {
            "rule_name": self.rule_name,
            "beta": "inf" if np.isinf(self.beta) else self.beta,
            "power_floor": self.power_floor,
            "residual_floor": self.residual_floor,
        }

    def select(self, abs_residual, power, selected_mask) -> PointSelectionResult:
        """Choose the maximum over the domain of the rule."""
        a = _as_1d_finite_array(abs_residual, name="abs_residual")
        p = _as_1d_finite_array(power, name="power")
        mask = _as_1d_bool_array(selected_mask, name="selected_mask")
        if a.shape != p.shape or a.shape != mask.shape:
            raise ValueError(
                "abs_residual, power, and selected_mask must have the same shape; "
                f"got {a.shape}, {p.shape}, and {mask.shape}."
            )
        if a.min(initial=0.0) < 0.0 or p.min(initial=0.0) < 0.0:
            raise ValueError("abs_residual and power must be non-negative.")
        if mask.all():
            raise ValueError(
                "Cannot select a candidate because all candidates are already selected."
            )
        idx, score, log_score = self._rank(a, p, mask)
        return PointSelectionResult(
            idx, score, log_score, float(a[idx]), float(p[idx]), self.rule_name, self.beta
        )

    def _rank(self, a, p, mask):
        """Finite nonnegative scoring vectors, aligned mask, at least one free row."""
        if self.beta in (0.0, 1.0):
            values, floor = (p, self.power_floor) if self.beta == 0 else (a, self.residual_floor)
            # Most previous pivots already have zero power and tiny residuals.
            # Only materialize masked scores when the first maximum is excluded.
            idx = int(values.argmax())
            if mask[idx]:
                idx = int(np.where(mask, -np.inf, values).argmax())
            if p[idx] == 0 and self.beta == 1:
                # A non-tied f winner stays selected, even if it cannot extend.
                preferred = ~mask & (values == values[idx]) & (p > 0)
                if preferred.any():
                    idx = int(preferred.argmax())
            score = max(float(values[idx]), floor or 0.0)
            log_score = float(np.log(score)) if score else -np.inf
        else:
            eligible = ~mask
            if self.beta > 1:
                eligible &= p > 0
                if not eligible.any():
                    raise NoEligibleCandidateError(
                        "No eligible candidate with positive power for a rule dividing by power."
                    )
            idx, score, log_score = self._mixed_maximum(a, p, eligible)
        return idx, score, log_score

    def _mixed_maximum(self, a, p, eligible):
        """Compare logs before exponentiation so underflow retains its rank."""
        indices = np.flatnonzero(eligible)
        x, y = a[indices], p[indices]
        if self.residual_floor is not None:
            np.maximum(x, self.residual_floor, out=x)
        if self.power_floor is not None:
            np.maximum(y, self.power_floor, out=y)
        b = self.beta
        with np.errstate(divide="ignore", under="ignore", over="ignore"):
            if b < 1:
                logs = b * np.log(x) + (1 - b) * np.log(y)
            else:
                # Avoid cancellation when x and y are close. Separate logs
                # avoid over/underflow for extreme ratios.
                log_y = np.log(y)
                ratio = np.log(x) - log_y
                close = np.abs(ratio) < 0.5
                ratio[close] = np.log1p((x[close] - y[close]) / y[close])
                logs = ratio if b == np.inf else log_y + b * ratio
        peak = logs.max()
        # A losing candidate may have an unrepresentably negative log.
        # Only a true zero can be reported with log_score = -inf.
        if np.isnan(peak) or peak == np.inf or (peak == -np.inf and np.any((x > 0) & (y > 0))):
            raise ValueError("Winning log-score exceeds the supported floating-point range.")
        if peak == -np.inf:
            # All scores are genuinely zero. Use actual power even if an
            # explicit floor was supplied for computing the scores.
            positive = indices[p[indices] > 0]
            idx = positive[0] if positive.size else indices[0]
            return int(idx), 0.0, -np.inf

        # Logs of positive binary64 inputs have magnitude < 745. Recheck
        # potential ordering changes from log rounding and the multiply-adds.
        # This margin only triggers refinement; it never declares a tie.
        scale = 1.0 if b == np.inf else max(1.0, b)
        margin = 16 * 745 * np.finfo(float).eps * scale
        possible = np.flatnonzero(logs >= peak - margin)
        if possible.size > 1:
            # Visit positive-power candidates first. A strict comparison still
            # allows a zero-power candidate with a higher score to win.
            pos = p[indices[possible]] > 0
            if not np.all(pos):
                possible = np.concatenate((possible[pos], possible[~pos]))
            i = _refine_maximum(x, y, b, possible)
        else:
            i = possible[0]
        score = self._raw_score(x[i], y[i], logs[i])
        return int(indices[i]), float(score), float(logs[i])

    def _raw_score(self, x, y, log_score):
        """Evaluate the ordinary score only for the winning candidate."""
        b = self.beta
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if b == np.inf:
                return x / y
            if x == y:
                return x
            # A rounded logarithm can exponentiate to infinity even when
            # the exact score is the largest representable number. Resolve
            # the two range boundaries from the original winning inputs.
            if log_score > 711:
                return np.inf
            if log_score < -750:
                return 0.0
            if abs(log_score) >= 700:
                with localcontext() as ctx:
                    ctx.prec = 64
                    a, p = Decimal.from_float(float(x)), Decimal.from_float(float(y))
                    return float(p * (a / p) ** Decimal.from_float(b))
            if b == 0.5:
                return np.sqrt(x) * np.sqrt(y)
            if b < 1:
                # A weighted geometric mean lies between the inputs.
                return min(max(x**b * y ** (1 - b), min(x, y)), max(x, y))
            # P * (a/P)**beta avoids multiplying zero by infinity. A high
            # exponent amplifies ratio rounding, so use the refined log.
            if b <= 64:
                factor = (x / y) ** b
                result = y * factor
                if np.isfinite(result) and factor >= np.finfo(float).tiny:
                    return result
            return np.exp(log_score)


def _refine_maximum(x, y, beta, candidates):
    """Distinguish close scores, keeping the first index on an exact tie."""
    if beta == np.inf and np.array_equal(x[candidates], y[candidates]):
        return candidates[0]
    if np.all(y[candidates] == y[candidates[0]]):
        return candidates[x[candidates].argmax()]
    if np.all(x[candidates] == x[candidates[0]]):
        values = y[candidates]
        return candidates[values.argmax() if beta < 1 else values.argmin()]

    # Comparing the nth powers removes roots for beta=m/n. For f/P,
    # (m,n)=(1,0) directly yields x/y. Fraction uses the exact input bits.
    m, n = (1, 0) if beta == np.inf else beta.as_integer_ratio()
    # For distinct pairs to tie, the ratios of the two x values and
    # the two y values must be t**(m-n) and t**m for one rational t,
    # since gcd(m,n)=1. A reduced ratio of positive binary64 inputs
    # has numerator and denominator below 2**2098, so a nontrivial
    # tie cannot require exponents of magnitude 2098 or greater.
    if max(m, abs(n - m)) < 2098:

        def score(i):
            return Fraction(float(x[i])) ** m * Fraction(float(y[i])) ** (n - m)

        return max(candidates, key=score)

    # A general binary64 beta can have a denominator exceeding 2**1000.
    # Avoid huge integer powers by refining logarithms at higher precision.
    with localcontext() as ctx:
        b = Decimal.from_float(beta)
        # With equal ratios and large beta, log(P) decides the order. For
        # tiny beta and equal P, the smaller ratio term breaks the tie.
        ctx.prec = 60 + abs(b.adjusted())

        def log_score(i):
            a = Decimal.from_float(float(x[i]))
            p = Decimal.from_float(float(y[i]))
            return p.ln() + b * (a / p).ln()

        return max(candidates, key=log_score)


def point_selection_rule_from_config(
    rule: str, *, beta=None, **kwargs
) -> BetaGreedyPointSelectionRule:
    """Construct a beta-greedy selection rule from a stable config key."""
    key = str(rule).strip().lower()
    if key == "p_greedy":
        return BetaGreedyPointSelectionRule(beta=0.0, rule_name_override="p_greedy", **kwargs)
    if key == "f_times_p_greedy":
        return BetaGreedyPointSelectionRule(
            beta=0.5, rule_name_override="f_times_p_greedy", **kwargs
        )
    if key == "f_greedy":
        return BetaGreedyPointSelectionRule(beta=1.0, rule_name_override="f_greedy", **kwargs)
    if key == "f_over_p_greedy":
        return BetaGreedyPointSelectionRule(
            beta=np.inf, rule_name_override="f_over_p_greedy", **kwargs
        )
    if key == "beta_greedy":
        if beta is None:
            raise ValueError("point_selection_rule_from_config('beta_greedy') requires beta=...")
        return BetaGreedyPointSelectionRule(beta=beta, rule_name_override="beta_greedy", **kwargs)
    raise ValueError(
        f"Unsupported selection rule '{rule}'. "
        "Supported rules: p_greedy, f_times_p_greedy, f_greedy, f_over_p_greedy, beta_greedy."
    )
