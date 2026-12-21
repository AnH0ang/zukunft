"""Model discovery and compatibility with saved forecasts."""

from importlib import import_module

import pytest

from zukunft import models, spaces
from zukunft.models import combined, neural, pretrained, statistical, tabular


def test_each_model_has_one_module_and_two_public_imports():
    modules = set()
    exported = set()
    for family in (combined, neural, pretrained, statistical, tabular):
        for name in family.__all__:
            model = getattr(family, name)
            assert model is getattr(models, name)
            assert model.__module__.startswith(f"{family.__name__}.")
            assert model.__module__ not in modules
            modules.add(model.__module__)
            exported.add(name)

    assert exported == {name for name in models.__all__ if isinstance(getattr(models, name), type)}


@pytest.mark.parametrize("name", [name for name in neural.__all__ if name != "TimeLLM"])
def test_neural_search_space_lives_with_its_model(name):
    model = getattr(neural, name)
    search = getattr(spaces, name.lower())
    assert search.__module__ == model.__module__


@pytest.mark.parametrize(
    "original, current, names",
    [
        ("models.combined", "models.combined.hurdle", ("_Positive", "_Probability")),
        ("models._estimators", "models.tabular._estimators", ("Encoder", "_LightGBMPoint")),
        ("models.tabular", "models.tabular._fitted", ("_EstimatorSet", "_Fitted")),
        ("models.pretrained", "models.pretrained._base", ("_Fitted",)),
        ("models._training", "models.neural._training", ("FittedNetwork",)),
    ],
)
def test_saved_state_resolves_original_class_paths(original, current, names):
    if original == "models._training":
        pytest.importorskip("lightning")

    # Pickle resolves the module and class names recorded when the forecast was saved.
    old = import_module(f"zukunft.{original}")
    new = import_module(f"zukunft.{current}")
    for name in names:
        assert getattr(old, name) is getattr(new, name)
