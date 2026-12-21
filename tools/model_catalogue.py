"""Regenerate the model capability tables from the public classes."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from types import ModuleType

from zukunft.models import combined, neural, pretrained, statistical, tabular


def _row(module: ModuleType, name: str) -> tuple[str, str, str]:
    cls = getattr(module, name)
    if module is statistical:
        roles = "Target"
        if any(f.init and f.name == "known" for f in fields(cls)):
            roles += " and selected known columns"
        return "Local", roles, "Native, bootstrap"
    if module is tabular:
        roles = "Static, known and features. Target and observed values through lags"
        intervals = {
            "Recursive": "Bootstrap",
            "Direct": "Quantile regression",
            "MultiOutput": "Conformal only",
        }
        return "Tabular", roles, intervals[name]
    if module is neural:
        roles = "Target, static, known and observed" if cls.covariates else "Target"
        return (
            ("Multivariate" if cls.multivariate else "Univariate"),
            roles,
            "Quantile and distribution losses",
        )
    if module is pretrained:
        m = (
            cls()
            if name == "TimeGPT"
            else cls("amazon/chronos-2" if name == "Chronos" else "checkpoint")
        )
        roles = "Target"
        if name == "TimesFM":
            roles += ", plus static and known with JAX and scikit-learn"
        elif m.capabilities.known:
            roles += ", known and observed"
            if name == "Chronos":
                roles += " (Chronos-2 and Chronos-3)"
        return (
            ("Hosted" if name == "TimeGPT" else "Checkpoint"),
            roles,
            ("Native with a multi-quantile head" if name == "TTM" else "Native"),
        )
    roles = {
        "Stack": "Member predictions",
        "Ensemble": "Member predictions",
        "Hurdle": "Static, known and features",
        "Bag": "Nested model inputs",
        "Residual": "Base model inputs and residuals",
    }
    return "Combined", roles[name], ("Conformal only" if name == "Hurdle" else "From members")


def catalogue() -> str:
    """Describe each public forecasting class in definition order."""
    lines = [
        "# Model catalogue",
        "",
        "Choose a model by the information available at prediction time. "
        "Use the forecaster’s input report to see the resolved columns for a particular panel. "
        "Conformal calibration is available across families. The tables list the other ways "
        "to request uncertainty when supported. Class names link to the full "
        "parameter reference. The [dependency table](dependencies.md) lists the optional packages.",
        "",
    ]
    for title, module, note in [
        (
            "Statistical models",
            statistical,
            "Each series has its own fitted state. A regressor must be declared "
            "in both the panel and the model.",
        ),
        (
            "Tabular strategies",
            tabular,
            "A cloned estimator trains across series or within the groups selected by the model. "
            "Quantile regression requires a supported estimator.",
        ),
        (
            "Neural networks",
            neural,
            "Install the torch extra. Multivariate networks need aligned series and the same "
            "set of keys at prediction time. Point losses require conformal calibration "
            "for intervals.",
        ),
        (
            "Pretrained models",
            pretrained,
            "Choose the extra matching the lowercase class name. Native quantiles can be "
            "interpolated within the checkpoint’s range. TimeGPT sends its inputs to Nixtla.",
        ),
        (
            "Combined models",
            combined,
            "Fit named members in the same forecaster. Nested models use the enclosing "
            "forecaster’s uncertainty method.",
        ),
    ]:
        lines.extend(
            [
                f"## {title}",
                "",
                note,
                "",
                "| Class | Family | Inputs | Intervals |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name in module.__all__:
            if isinstance(getattr(module, name), type):
                link = f"[{name}](api/models.md#zukunft.models.{name})"
                lines.append("| " + " | ".join([link, *_row(module, name)]) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/reference/models.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(catalogue(), encoding="utf-8")
