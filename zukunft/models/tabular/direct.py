"""Fit one independent regressor per horizon step or block."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence

import polars as pl
from attrs import converters, field, frozen

from zukunft.features import rolling_source
from zukunft.frames import name_tuple
from zukunft.panel import Panel

from .base import Tabular
from .estimators import adapter
from .fitted import FittedTabular
from .frames import positive_steps, training_grid


def _horizon_features(
    mapping: Mapping[int, Sequence[str]] | None,
) -> dict[int, tuple[str, ...]] | None:
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise ValueError("horizon_features must map steps to column names")
    result = {}
    for step, columns in mapping.items():
        if type(step) is not int or step < 1:
            raise ValueError("horizon_features keys must be positive integers")
        if (
            not isinstance(columns, Sequence)
            or isinstance(columns, str)
            or any(not isinstance(name, str) or not name for name in columns)
        ):
            raise ValueError("horizon_features values must be sequences of column names")
        result[step] = tuple(dict.fromkeys(columns))
    return result


def _match_templates(
    known: tuple[str, ...], templates: tuple[str, ...]
) -> dict[int, tuple[str, ...]]:
    matched: dict[str, int] = {}
    for template in templates:
        before, after = template.split("{h}")
        pattern = re.compile(re.escape(before) + r"([1-9]\d*)" + re.escape(after))
        for name in known:
            if match := pattern.fullmatch(name):
                step = int(match[1])
                if matched.setdefault(name, step) != step:
                    raise ValueError(f"Conflicting horizon templates for {name!r}")
    if not matched:
        raise ValueError("No known columns matched horizon_feature_templates")
    groups: dict[int, list[str]] = {}
    for name, step in matched.items():
        groups.setdefault(step, []).append(name)
    return {step: tuple(names) for step, names in groups.items()}


@frozen(kw_only=True, slots=False)
class Direct(Tabular):
    """Fit one independent regressor per horizon step or block.

    Each regressor learns to predict its target directly from the history
    available at the forecast origin and any known inputs. All steps can
    be predicted independently because none uses an earlier forecast as
    an input. Steps in a block share a regressor and use the lag limits
    of the last step in that block.

    Parameters
    ----------
    estimator
        A regressor with fit and predict methods.
    block
        Number of steps sharing an estimator or "all" for a single estimator.
    steps
        Optional list of steps to forecast instead of the full horizon.
    horizon_features
        Map one-based forecast steps to the known columns specific to those steps.
        Other known columns and derived features stay shared. Supply known values
        through each column's declared lead. Requires block=1.
    horizon_feature_templates
        Match known columns by name, with one ``{h}`` per template, such as
        ``temperature_h{h}``. Use this shorthand in place of horizon_features.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    by
        Key or static columns defining estimator groups.
    min_series
        Minimum series per group. Smaller groups share a pooled estimator.
    history
        Limit training rows per series after building features.
    exclude
        Omit the named columns from the estimator input.
    dropna
        Drop training rows with null inputs. Rows with missing targets are always
        removed.
    weight
        Weight expression multiplied by any sample weights on the panel.
    early_stopping
        Optional holdout split for selecting the number of boosting rounds.
    refit_full
        Refit on all eligible rows after choosing an iteration count.
    monotone
        Feature names mapped to decreasing (-1), unrestricted (0) or increasing (1)
        effects.
    fit_kwargs
        Extra keyword arguments passed to the estimator's fit method.
    dtype
        Numeric type of the estimator matrix.

    Returns
    -------
    Direct
        Estimator strategy for a Forecaster.

    References
    ----------
    [Souhaib Ben Taieb et al. (2012). "A review and comparison of strategies
    for multi-step ahead time series forecasting based on the NN5 forecasting
    competition"](https://doi.org/10.1016/j.eswa.2012.01.039).
    """

    block: int | str = 1
    steps: tuple[int | str, ...] | None = field(default=None, converter=converters.optional(tuple))
    horizon_features: Mapping[int, tuple[str, ...]] | None = field(
        default=None, converter=_horizon_features
    )
    horizon_feature_templates: tuple[str, ...] = field(default=(), converter=name_tuple)

    # Horizon models consume whole matrices. Preserve column layout for
    # backends that accept it.
    _column_major = True

    def __attrs_post_init__(self) -> None:
        """Check the selected steps and block width."""
        super().__attrs_post_init__()
        if self.steps is not None and (
            self.block != 1 or not self.steps or len(set(self.steps)) != len(self.steps)
        ):
            raise ValueError("Direct steps must be nonempty and unique, with no block")
        if isinstance(self.block, int) and self.block < 1:
            raise ValueError("Direct block must be positive or 'all'")
        if self.horizon_features is not None and self.horizon_feature_templates:
            raise ValueError("Choose only one of horizon_features and horizon_feature_templates")
        if (self.horizon_features or self.horizon_feature_templates) and self.block != 1:
            raise ValueError("Direct horizon-specific features require block=1")
        for template in self.horizon_feature_templates:
            if not isinstance(template, str) or template.count("{h}") != 1:
                raise ValueError("Each horizon feature template needs exactly one {h}")

    def _mapping(self, panel: Panel) -> Mapping[int, tuple[str, ...]]:
        if self.horizon_feature_templates:
            return _match_templates(panel.known, self.horizon_feature_templates)
        return self.horizon_features or {}

    def validate_roles(self, panel: Panel) -> None:
        """Check that step-specific features are available known columns."""
        super().validate_roles(panel)
        for step, columns in self._mapping(panel).items():
            for name in columns:
                if name not in panel.known or name in self.exclude:
                    raise ValueError(f"horizon_features requires a known input column: {name!r}")
                if panel.lead.get(name, step) < step:
                    raise ValueError(f"Known input {name!r} has a lead shorter than step {step}")

    def estimator_columns(
        self, panel: Panel, names: tuple[str, ...], targets: list[str], step: int
    ) -> tuple[tuple[str, ...], list[str]]:
        """Keep common inputs and the known columns assigned to this step."""
        mapping = self._mapping(panel)
        if not mapping:
            return names, targets
        specific = {name for columns in mapping.values() for name in columns}
        specific.difference_update(mapping.get(step, ()))
        selected = tuple(name for name in names if name not in specific)
        if not selected:
            raise ValueError(f"Direct has no inputs for step {step}")
        return selected, targets

    def plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        """Group horizon steps by the last step in each estimator's block."""
        mapping = self._mapping(p)
        if self.steps:
            chosen = sorted(positive_steps(x, p.freq) for x in self.steps)
            if chosen[-1] > h or len(set(chosen)) != len(chosen):
                raise ValueError("Direct steps must be distinct and inside h")
            if mapping and max(mapping) > chosen[-1]:
                raise ValueError("horizon_features exceed the largest requested step")
            return {n: [n] for n in chosen}
        if mapping and max(mapping) > h:
            raise ValueError("horizon_features exceed h")
        width = h if self.block == "all" else positive_steps(self.block, p.freq)
        return {
            min(i + width, h): list(range(i + 1, min(i + width, h) + 1)) for i in range(0, h, width)
        }

    def clamp(self, panel: Panel, step: int, h: int | None) -> int:
        """Return the last step of the block that contains the requested step."""
        if not h:
            return step
        return next(end for end, block in self.plan(panel, h).items() if step in block)

    def check_quantile(self, q: float) -> None:
        """Check that the estimator can optimize the requested quantile."""
        adapter(self.estimator).quantile_params(q)

    def training_frames(self, fitted: FittedTabular) -> Iterator[tuple[int, pl.DataFrame]]:
        """Build each block's training rows and cache reusable future features."""
        if len(fitted.plan) == 1:
            yield from super().training_frames(fitted)
            return
        panel, names, h = fitted.training, fitted.names, fitted.h
        grid = training_grid(panel, h)
        training = panel.replace(frame=grid)
        future_steps = None
        if panel.known and panel._masked is not None and rolling_source(panel) is None:
            future_steps = grid["__step"]
        for clamp, forecast_steps in fitted.plan.items():
            features = None
            if future_steps is not None:
                # The feature pass for training already evaluated the future
                # covariates on the masked panel. Keep only the rows assigned
                # to this estimator, never the full training matrix.
                inputs, _ = self.estimator_columns(training, names, [panel.target], clamp)
                matrix = self.feature_inputs(training, inputs, clamp).collect()
                fitted.future_rows[clamp] = matrix[future_steps.is_in(forecast_steps).arg_true()]
                features = matrix.lazy()
            yield (
                clamp,
                self.training_rows(
                    training, names, clamp, h, indexed=True, features=features
                ).collect(),
            )

    def predict_steps(
        self,
        fitted: FittedTabular,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Predict each block, reusing cached features for the original horizon."""
        if panel is fitted.training and h == fitted.h and fitted.future_rows:
            parts = [
                fitted.predict_groups(frame, [*panel.keys, panel.time], clamp, quantiles)
                for clamp, frame in fitted.future_rows.items()
            ]
            return fitted.combine_predictions(panel, parts)
        return super().predict_steps(fitted, panel, h, quantiles, errors)
