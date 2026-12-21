"""Model discovery and compatibility with saved forecasts."""

import json
from importlib import import_module

import pytest

from zukunft import models, spaces
from zukunft.forecaster.persistence import restore, version_stamp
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
    "original, old_name, current, name",
    [
        ("base", "Batch", "base.batches", "Batch"),
        ("base", "Capabilities", "base.contracts", "Capabilities"),
        ("base", "Kernel", "base.expressions", "Kernel"),
        ("forecaster", "Forecaster", "forecaster.procedure", "Forecaster"),
        ("fitted", "Fitted", "forecaster.fitted", "Fitted"),
        ("_fitted", "Fitted", "forecaster.fitted", "Fitted"),
        ("engine", "Leaf", "forecaster.engine", "Leaf"),
        ("_engine", "Leaf", "forecaster.engine", "Leaf"),
        ("datasets", "Dataset", "datasets.bundle", "Dataset"),
        ("models.combined", "_Positive", "models.combined.hurdle", "PositiveRegressor"),
        ("_engine", "_Probability", "models.combined.hurdle", "ProbabilityRegressor"),
        ("models._estimators", "Encoder", "models.tabular.estimators", "Encoder"),
        ("models._estimators", "_LightGBMPoint", "models.tabular.lightgbm", "LightGBMPoint"),
        ("models.tabular", "_EstimatorSet", "models.tabular.fitted", "EstimatorSet"),
        ("models.tabular", "_Fitted", "models.tabular.fitted", "FittedTabular"),
        ("models.pretrained", "_Fitted", "models.pretrained.base", "FittedPretrained"),
        ("models._training", "FittedNetwork", "models.neural.training", "FittedNetwork"),
        ("models.neural._training", "_Module", "models.neural.module", "ForecastModule"),
        ("models.neural._networks.dense", "_Dense", "torch.nn", "Module"),
        ("models.neural.networks.dense", "JointMLP", "torch.nn", "Module"),
        ("transforms._scale", "_Scale", "transforms.scaling", "Scale"),
        ("panel", "_Offsets", "panel", "Offsets"),
    ],
)
def test_saved_state_resolves_original_class_paths(tmp_path, original, old_name, current, name):
    if current.startswith("models.neural"):
        pytest.importorskip("lightning")
    if current == "torch.nn":
        module = pytest.importorskip(current)
    else:
        module = import_module(f"zukunft.{current}")

    # A protocol 0 GLOBAL instruction records the original module and class.
    (tmp_path / "versions.json").write_text(json.dumps(version_stamp()))
    (tmp_path / "spec.bin").write_bytes(f"czukunft.{original}\n{old_name}\n.".encode())
    assert restore(tmp_path) is getattr(module, name)
