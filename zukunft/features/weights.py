"""Observation weights for model training."""

from __future__ import annotations

import polars as pl


def recency(half_life: int | float) -> pl.Expr:
    """Return exponentially decaying weights relative to the cutoff.

    Parameters
    ----------
    half_life
        Number of time steps after which a weight halves.

    Returns
    -------
    Expr
        Row weight relative to the forecast cutoff.

    Examples
    --------
    >>> import zukunft as zk
    >>> pl.DataFrame({'__step': [-7, 0]}).select(zk.recency(7)).to_series().to_list()
    [0.5, 1.0]
    """
    if half_life <= 0:
        raise ValueError("recency requires a positive half_life")
    return pl.lit(2.0).pow(pl.col("__step") / half_life)
