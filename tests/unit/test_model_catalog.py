"""Public model families and their entries in the forecasting reference."""

import inspect
import re
from pathlib import Path

from zukunft import models


def test_catalog_links_every_exported_model_once():
    families = (
        models.statistical,
        models.multivariate,
        models.statespace,
        models.external,
        models.tabular,
        models.neural,
        models.pretrained,
        models.combined,
    )
    exported = {name for name in models.__all__ if inspect.isclass(getattr(models, name))}
    members = {name: getattr(family, name) for family in families for name in family.__all__}
    assert exported == members.keys()
    for name in exported:
        assert getattr(models, name) is members[name]

    catalog = Path(__file__).parents[2] / "docs" / "reference" / "models.md"
    links = re.findall(r"api/models\.md#zukunft\.models\.(\w+)\)", catalog.read_text())
    assert sorted(links) == sorted(exported)
