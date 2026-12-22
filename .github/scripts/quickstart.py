"""Run the README's first forecast against the installed wheel."""

import math
import re
from pathlib import Path

readme = Path(__file__).resolve().parents[2] / "README.md"
example = re.search(r"^```python\n(.*?)^```$", readme.read_text(encoding="utf-8"), re.M | re.S)
assert example, "Missing Python quickstart in README.md"

scope = {}
exec(compile(example[1], str(readme), "exec"), scope)

assert scope["pred"].height == 12
scores = scope["scores"]
# The monthly differences between 1959 and 1960 total 574 thousand passengers.
assert math.isclose(scores["mae"].item(), 574 / 12)
assert math.isfinite(scores["mase"].item())
