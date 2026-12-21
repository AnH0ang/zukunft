"""Declarative benchmark coverage. Every combination is a separate process."""

from __future__ import annotations

from dataclasses import dataclass

STATISTICAL = ("SeasonalNaive", "AutoETS", "AutoARIMA", "AutoTheta", "AutoCES", "Croston", "MSTL")
TABULAR = ("Recursive", "Direct")
NETWORKS = ("NHITS", "NBEATS", "PatchTST", "TFT")
DATASETS = {
    "statistical": (
        "m3.monthly",
        "m3.quarterly",
        "m3.yearly",
        "m3.other",
        "m4.yearly",
        "m4.quarterly",
        "m4.monthly",
        "m4.weekly",
        "m4.daily",
        "m4.hourly",
        "vn1",
    ),
    "tabular": ("m4.daily", "m4.hourly", "vn1"),
    "features": ("m4.daily", "vn1"),
    "backtest": ("m4.monthly", "m4.daily", "vn1"),
    "neural": ("m4.monthly", "m4.hourly"),
    "smoke": ("m3.monthly",),
}
MODELS = {
    "statistical": STATISTICAL,
    "tabular": TABULAR,
    "features": ("lags", "efficient"),
    "backtest": (*STATISTICAL, *TABULAR),
    "neural": NETWORKS,
}
SMOKE = {
    "statistical": "SeasonalNaive",
    "tabular": "Recursive",
    "features": "lags",
    "backtest": "SeasonalNaive",
    "neural": "NHITS",
}


@dataclass(frozen=True)
class Cell:
    """One algorithm and library on one competition split."""

    suite: str
    model: str
    library: str
    dataset: str
    threads: int = 1
    sample: int | None = None
    smoke: bool = False

    @property
    def folds(self) -> int:
        return (2 if self.smoke else 5) if self.suite == "backtest" else 1


def libraries(suite: str, model: str) -> tuple[str, ...]:
    if suite == "features":
        return ("zukunft", "mlforecast" if model == "lags" else "tsfresh")
    if model in NETWORKS:
        return ("zukunft", "neuralforecast")
    return ("zukunft", "mlforecast" if model in TABULAR else "statsforecast")


def cells(
    suite: str,
    *,
    dataset: str | None = None,
    threads: int = 1,
    sample: int | None = None,
    library: str | None = None,
    model: str | None = None,
) -> list[Cell]:
    if threads <= 0 or (sample is not None and sample < 1):
        raise ValueError("threads and sample must be positive")
    data = (dataset,) if dataset else DATASETS[suite]
    smoke = suite == "smoke"
    tasks = SMOKE.items() if smoke else [(suite, m) for m in MODELS[suite]]
    return [
        Cell(
            task,
            name,
            lib,
            d,
            threads,
            sample or (4 if smoke else 128 if task == "neural" else None),
            smoke,
        )
        for task, name in tasks
        if not model or model == name
        for d in data
        for lib in (("zukunft",) if smoke else libraries(task, name))
        if not library or lib == library
    ]
