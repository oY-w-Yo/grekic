"""Greedy approximation subject to linear functional conditions."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .._solver import _Solver, _stats
from ..expansion import KernelExpansion
from ..greedy.candidate_selection import BasePointSelectionRule
from ..greedy.model_fitting import fit_greedy_model
from ..greedy.model_selection import BaseModelSelectionRule, BestScoreModelSelectionRule
from ..kernel.functionals import LinearFunctional, ObservationGroup, Observations
from ..kernel.generalized_kernel import GeneralizedKernelEvaluator
from ..utils.validation import _checked_result, _divide_by_scales
from .conditions import CollocationData


@dataclass(repr=False)
class GreKCollocator(_Solver):
    """Fit one generalized interpolation problem with optional normalization.

    normalize_selection_only changes the residuals and powers supplied to the
    point selector. normalize_conditions rescales the entire linear system.
    """

    generalized_kernel_evaluator: GeneralizedKernelEvaluator
    point_selection_rule: BasePointSelectionRule
    max_terms: int
    model_selection_rule: BaseModelSelectionRule = field(
        default_factory=lambda: BestScoreModelSelectionRule(
            score_name="residual_max", rule_name="keep_best_rmax"
        )
    )
    power_tol: float = 1e-14
    residual_tol: float = 0.0
    normalize_conditions: bool = False
    retain_fit_state: bool = False
    normalize_selection_only: bool = field(default=False, kw_only=True)
    residual_max_tol: float = field(default=0.0, kw_only=True)
    power_max_tol: float = field(default=0.0, kw_only=True)
    stopping_mode: str = field(default="all", kw_only=True)

    _size_key = "n_selected_conditions"
    _config_names = ("max_terms", "normalize_conditions", "normalize_selection_only")
    _compact_fields = (
        "generalized_kernel_evaluator",
        "_data_dim",
        "_selected_condition_indices",
        "_selected_representer_coefficients",
        "_selected_condition_scales",
        "_selected_groups",
    )

    _switches = ("normalize_conditions", "normalize_selection_only")

    def __post_init__(self):
        self._initialize()

    def _check_options(self):
        super()._check_options()
        if not isinstance(self.generalized_kernel_evaluator, GeneralizedKernelEvaluator):
            raise TypeError("generalized_kernel_evaluator must be a GeneralizedKernelEvaluator.")
        if self.normalize_conditions and self.normalize_selection_only:
            raise ValueError(
                "normalize_conditions and normalize_selection_only are mutually exclusive."
            )

    def fit(self, collocation_data: CollocationData, *, preselected_indices=None) -> GreKCollocator:
        """Fit a set of grouped observations using global (flattened) indices."""
        started = self._start()
        if not isinstance(collocation_data, CollocationData):
            raise TypeError("collocation_data must be CollocationData.")
        data = collocation_data
        evaluator = self.generalized_kernel_evaluator
        config, options = self._prepare_fit(evaluator.kernel, preselected_indices)
        normalize = config["normalize_conditions"]
        evaluator.validate_observations(data)
        diagonal = evaluator.assemble_diagonal(data)
        if type(evaluator) is not GeneralizedKernelEvaluator:
            diagonal = _checked_result(diagonal, (data.n_conditions,), "Generalized diagonal")
        original_targets = targets = data.targets
        scales = None
        if normalize or config["normalize_selection_only"]:
            if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0):
                raise ValueError(
                    "Condition normalization requires a finite positive "
                    "generalized-kernel diagonal."
                )
            scales = np.sqrt(diagonal)
        if normalize:
            diagonal = np.ones_like(diagonal)
            targets = _divide_by_scales(targets, scales, name="Target normalization")

        def column(index):
            if type(evaluator) is GeneralizedKernelEvaluator:
                raw = evaluator._column(data.observations, index)
            else:
                raw = _checked_result(
                    evaluator.assemble_column(data, index),
                    (data.n_conditions,),
                    "Generalized column",
                )
            if not normalize:
                return raw
            return raw / scales[index] / scales

        result = fit_greedy_model(
            targets=targets,
            diagonal=diagonal,
            column=column,
            scales=scales,
            normalize_conditions=normalize,
            original_targets=original_targets,
            **options,
        )
        indices = result.selected_indices
        divisors = scales if normalize else np.ones(data.n_conditions)
        selected_scales = divisors[indices]
        observations = data.observations.restrict(indices)
        coefficients = result.coefficients
        if normalize:
            coefficients = _divide_by_scales(
                coefficients, selected_scales, name="Original representer coefficient"
            )
        expansion = KernelExpansion.from_generalized_kernel(evaluator, observations, coefficients)

        available = {group.name: group.n_conditions for group in data.conditions}
        counts = dict.fromkeys(available, 0)
        names = data.condition_names[indices].tolist()
        for name in names:
            counts[name] += 1
        self._publish(
            started,
            config,
            result,
            expansion,
            data,
            _selected_condition_indices=indices,
            _selected_representer_coefficients=result.coefficients,
            _selected_condition_scales=selected_scales,
            _selected_condition_names=names,
            _condition_group_counts=dict(available=available, selected=counts),
            _condition_scales_stats=_stats(divisors, include_values=False),
            _data_dim=data.dim,
            _collocation_data=data if config["retain_fit_state"] else None,
            _condition_scales=divisors if config["retain_fit_state"] else None,
            _verification_scales=scales if config["retain_fit_state"] else None,
        )
        return self

    def _legacy_expansion(self):
        # Old pickles stored compact blocks in training group order. Within
        # each block, columns follow selection order, even for interleaved rows.
        by_group = np.argsort(self._selected_condition_indices)
        groups, positions = [], []
        offset = 0
        for points, functional, _ in self._selected_groups:
            groups.append(ObservationGroup._from_bound(functional, points))
            positions.append(np.sort(by_group[offset : offset + len(points)]))
            offset += len(points)
        coefficients = self._selected_representer_coefficients / self._selected_condition_scales
        return KernelExpansion.from_generalized_kernel(
            self.generalized_kernel_evaluator,
            Observations(tuple(groups), tuple(positions)),
            coefficients,
        )

    @property
    def collocation_data_(self):
        self._require_fit_state("collocation_data_")
        return self._collocation_data

    @property
    def selected_condition_indices_(self):
        self._require_fitted("selected_condition_indices_")
        return self._selected_condition_indices.copy()

    @property
    def selected_representer_coefficients_(self):
        """Return coefficients in the solve scale, in selection order."""
        self._require_fitted("selected_representer_coefficients_")
        return self._selected_representer_coefficients.copy()

    @property
    def selected_condition_scales_(self):
        self._require_fitted("selected_condition_scales_")
        return self._selected_condition_scales.copy()

    @property
    def condition_scales_(self):
        self._require_fit_state("condition_scales_")
        return self._condition_scales.copy()

    def predict(self, collocation_points):
        return self._predict(collocation_points)

    def _basis_scales(self, k):
        return self._selected_condition_scales[:k]

    def _prefix_expansion(self, terms, k, coeff):
        raw = _divide_by_scales(
            coeff, self._basis_scales(k), name="Prefix representer coefficient"
        )
        return KernelExpansion.from_generalized_kernel(
            terms.backend, terms.observations.restrict(np.arange(k)), raw
        )

    def _verification_inputs(self):
        data = self._collocation_data
        observations = data.observations

        def evaluate(expansion):
            result = np.empty(observations.n_conditions)
            for group, positions in zip(observations.groups, observations.positions):
                result[positions] = expansion._evaluate_bound(Observations((group,)))
            return result

        return data.targets, evaluate, self._verification_scales

    def evaluate(self, functional: LinearFunctional, collocation_points):
        """Evaluate a functional without replacing the last point prediction record."""
        self._require_fitted("evaluate")
        return self.kernel_expansion_.evaluate(functional, collocation_points)

    def _model_fields(self):
        return dict(
            n_selected_conditions=self.n_selected_,
            n_selected_full=self.n_selected_full_,
            retained_iteration=self.retained_iteration_,
            selected_condition_indices=self._selected_condition_indices.tolist(),
            selected_condition_names=self._selected_condition_names,
            condition_group_counts=self._condition_group_counts,
            representer_coefficients=_stats(self._selected_representer_coefficients),
            condition_scales=self._condition_scales_stats,
            selected_condition_scales=_stats(self._selected_condition_scales),
        )
