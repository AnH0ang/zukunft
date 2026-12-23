"""Shared horizon windows anchored to first-step inputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import polars as pl

from zukunft.features import feature_names, featurize
from zukunft.panel import Panel

from .base import Tabular
from .fitted import FittedTabular
from .frames import GroupKey, partition_groups, validate_finite


class HorizonWindow(Tabular, ABC):
    """Use complete training horizons and one feature row per forecast origin."""

    def targets(self, p: Panel, h: int) -> list[str]:
        """Name one training target for each step of the forecast horizon."""
        additional = [f"_zk_target_{i}" for i in range(1, h)]
        used = {*p.frame.collect_schema(), *feature_names(self.features)}
        if used.intersection(additional):
            raise ValueError(
                "Generated horizon target names conflict with panel columns or features"
            )
        return [p.target, *additional]

    @abstractmethod
    def predict_window(
        self, fitted: FittedTabular, group: GroupKey, frame: pl.DataFrame, h: int
    ) -> tuple[np.ndarray, pl.Series]:
        """Return one row of predictions and an unseen category count per series."""
        ...

    def predict_steps(
        self,
        fitted: FittedTabular,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Align each group's forecasts to the requested timestamps."""
        ids = [*panel.keys, panel.time]
        names = fitted.prediction_columns(panel)
        parts = []
        index = panel.indexed()
        future = index.filter(pl.col("__step").is_between(1, h))
        bounded = panel.replace(frame=index.filter(pl.col("__step") <= h).drop("cutoff", "__step"))
        frame = (
            featurize(bounded, self.features, ordered=True)
            .select(names)
            .join(
                future.filter(pl.col("__step") == 1).select(ids),
                on=ids,
                how="semi",
                nulls_equal=True,
            )
            .collect()
        )
        validate_finite(frame, fitted.names)
        times = future.select(*ids, "__step").collect()
        for group, df in partition_groups(frame, self.by, fitted.merged).items():
            if (1, group) not in fitted.models:
                raise ValueError(f"No fitted estimator for group {group}, refit the model")
            values, unseen = self.predict_window(fitted, group, df, h)
            wide = df.select(panel.keys).with_columns(
                unseen,
                pl.Series("pred", values).arr.to_list(),
                pl.int_ranges(1, h + 1).alias("__step"),
            )
            long = wide.explode("pred", "__step")
            parts.append(
                times.join(long, on=[*panel.keys, "__step"], nulls_equal=True).drop("__step")
            )
        return fitted.combine_predictions(panel, parts)
