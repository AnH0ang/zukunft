"""Select relevant historical features using the FRESH procedure."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from .scopes import iter_features


def select_relevant(features: Sequence[Any], df: pl.DataFrame, target: str) -> set[str]:
    """Return FRESH candidates excluded by testing on this fold's labels."""
    groups: dict[float, list[str]] = {}
    for expr, scope in iter_features(features):
        if scope is not None and scope.fdr is not None and expr.meta.output_name() in df:
            groups.setdefault(scope.fdr, []).append(expr.meta.output_name())
    if not groups:
        return set()
    import numpy as np
    from scipy import stats

    excluded = set()
    for fdr, columns in groups.items():
        pvalues = []
        for name in columns:
            x, y = df.select(name, target).drop_nulls().to_numpy().T
            xvals, yvals = np.unique(x), np.unique(y)
            if min(xvals.size, yvals.size) < 2:
                p = 1.0
            elif xvals.size == yvals.size == 2:
                p = stats.fisher_exact(stats.contingency.crosstab(x, y).count).pvalue
            elif xvals.size == 2:
                p = stats.ks_2samp(*(y[x == v] for v in xvals)).pvalue
            elif yvals.size == 2:
                p = stats.mannwhitneyu(*(x[y == v] for v in yvals)).pvalue
            else:
                p = stats.kendalltau(x, y).pvalue
            pvalues.append(p if np.isfinite(p) else 1.0)
        adjusted = stats.false_discovery_control(pvalues, method="by")
        excluded.update(name for name, val in zip(columns, adjusted, strict=True) if val > fdr)
    return excluded
