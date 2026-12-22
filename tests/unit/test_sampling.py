import numpy as np
import pytest

from zukunft.uncertainty.sampling import draw_errors


@pytest.mark.parametrize(
    "distribution, residuals, expected",
    [
        ("bootstrap", [-3.0, 1.0, 7.0], [-3.0, 1.0, 7.0]),
        ("normal", [2.0, 2.0], [2.0, 2.0, 2.0]),
    ],
    ids=["bootstrap", "constant-normal"],
)
def test_draw_errors_at_median_and_endpoints(distribution, residuals, expected):
    result = draw_errors(np.array(residuals), distribution, np.array([0.0, 0.5, 1.0]))

    np.testing.assert_array_equal(result, expected)


def test_sampling_requires_residuals():
    with pytest.raises(ValueError, match="residuals"):
        draw_errors(np.array([]), "normal", np.array([0.5]))
