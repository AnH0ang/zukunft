"""Matched forecasting workloads for pytest and the release report."""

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

# Largest common samples in the December 2026 release report. Fixing both sides
# up front keeps a slower machine from silently changing the comparison.
SAMPLES = {
    ("statistical", "AutoARIMA"): {
        **dict.fromkeys(DATASETS["statistical"], 32),
        "m3.other": None,
        "m4.hourly": 1,
        "m4.monthly": 8,
        "vn1": 8,
    },
    ("statistical", "AutoCES"): dict.fromkeys(("m4.monthly", "m4.quarterly", "vn1"), 32),
    ("statistical", "AutoETS"): dict.fromkeys(
        ("m3.monthly", "m4.daily", "m4.hourly", "m4.monthly", "m4.quarterly", "m4.yearly", "vn1"),
        32,
    ),
    ("statistical", "AutoTheta"): {
        **dict.fromkeys(
            ("m4.hourly", "m4.monthly", "m4.quarterly", "m4.weekly", "m4.yearly", "vn1"), 32
        ),
        "m4.daily": 8,
    },
    ("statistical", "MSTL"): dict.fromkeys(
        ("m4.daily", "m4.monthly", "m4.quarterly", "m4.yearly", "vn1"), 32
    ),
    ("backtest", "AutoARIMA"): {"m4.daily": 8, "m4.monthly": 2, "vn1": 2},
    ("backtest", "AutoTheta"): {"m4.daily": 8, "m4.monthly": 32, "vn1": 32},
    ("backtest", "Recursive"): {"m4.daily": 32, "m4.monthly": 32},
    **{
        ("backtest", m): dict.fromkeys(DATASETS["backtest"], 32)
        for m in ("AutoCES", "AutoETS", "Direct", "MSTL")
    },
    ("features", "efficient"): dict.fromkeys(DATASETS["features"], 32),
    ("tabular", "Direct"): {"m4.daily": 32},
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

    @property
    def rounds(self) -> int:
        # Smoke workloads can be shorter than a millisecond.
        return 21 if self.smoke else 3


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
    default = 4 if smoke else 128 if suite == "neural" else None
    return [
        Cell(
            task,
            name,
            lib,
            d,
            threads,
            sample or default or SAMPLES.get((task, name), {}).get(d),
            smoke,
        )
        for task, name in tasks
        if not model or model == name
        for d in data
        for lib in (("zukunft",) if smoke else libraries(task, name))
        if not library or lib == library
    ]
