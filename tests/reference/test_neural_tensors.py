"""CPU values from NeuralForecast 3.4.1 temporal scalers and PyTorch losses (torch 2.16)."""

import pytest

torch = pytest.importorskip("torch")

from zukunft.models.neural.losses import location_scale, normalize, training_loss  # noqa: E402


@pytest.fixture
def history():
    # A constant, a partially masked series, a zero-MAD series and a fully masked series.
    return torch.tensor([[[7.0] * 5, [-1, 2, 3, 5, 9]], [[3, 1, 1, 1, 1], [2, 2, 5, 6, 8]]])


@pytest.fixture
def history_mask(history):
    mask = torch.ones_like(history)
    mask[0, 1, :2] = 0
    mask[1, 1] = 0
    return mask


@pytest.mark.parametrize(
    "scaler,expected",
    [
        (
            "standard",
            [
                [[0.0] * 5, [-2.67261124, -1.46993613, -1.06904447, -0.26726106, 1.33630574]],
                [
                    [1.99999738, -0.49999928, -0.49999928, -0.49999928, -0.49999928],
                    [1.99999809, 1.99999809, 4.99999523, 5.99999428, 7.99999237],
                ],
            ],
        ),
        (
            "robust",
            [
                [[0.0] * 5, [-2.99999857, -1.49999928, -0.99999952, 0.0, 1.99999905]],
                [
                    [3.70649815, 0.0, 0.0, 0.0, 0.0],
                    [1.99999809, 1.99999809, 4.99999523, 5.99999428, 7.99999237],
                ],
            ],
        ),
        (
            "invariant",
            [
                [[0.0] * 5, [-1.81844604, -1.19476283, -0.88137323, 0.0, 1.44363511]],
                [
                    [2.02095461, 0.0, 0.0, 0.0, 0.0],
                    [1.44363463, 1.44363463, 2.3124373, 2.49177885, 2.77647138],
                ],
            ],
        ),
        (
            "minmax",
            [
                [[0.0] * 5, [-0.66666657, -0.16666664, 0.0, 0.33333328, 0.99999982]],
                [
                    [0.99999952, 0.0, 0.0, 0.0, 0.0],
                    [1.99999809, 1.99999809, 4.99999523, 5.99999428, 7.99999237],
                ],
            ],
        ),
        (
            "minmax1",
            [
                [[-1.0] * 5, [-2.33333302, -1.33333325, -1.0, -0.33333343, 0.99999964]],
                [
                    [0.99999905, -1.0, -1.0, -1.0, -1.0],
                    [2.99999619, 2.99999619, 8.99999046, 10.99998856, 14.99998474],
                ],
            ],
        ),
        (
            None,
            [
                [[7.0] * 5, [-1.0, 2.0, 3.0, 5.0, 9.0]],
                [[3.0, 1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 5.0, 6.0, 8.0]],
            ],
        ),
    ],
    ids=["standard", "robust", "invariant", "minmax", "minmax1", "identity"],
)
def test_neuralforecast_scaler(history, history_mask, scaler, expected):
    center, scale = location_scale(history, scaler, history_mask)
    actual = normalize(history, center, scale, scaler)

    # NeuralForecast excludes masked values from the statistics but still transforms them.
    torch.testing.assert_close(actual, torch.tensor(expected), rtol=1e-6, atol=0)


@pytest.fixture
def forecast_batch():
    rng = torch.Generator().manual_seed(82)
    targets = torch.randint(0, 7, (2, 2, 4), generator=rng).float()
    draws = torch.rand((*targets.shape, 9), generator=rng) * 5 + 0.1
    mask = torch.ones_like(targets)
    mask[0, 0, 1:] = 0
    mask[1, 1] = 0
    return targets, draws, mask


@pytest.fixture(
    params=[
        ("mae", 1, 1.81936133),
        ("mse", 1, 3.91798449),
        ("rmse", 1, 1.97938991),
        ("mape", 1, 0.63566279),
        ("smape", 1, 0.73011547),
        ("mase", 1, 1.5597527),
        ("huber", 1, 1.33763313),
        ("tukey", 1, 1.01154578),
        ("quantile", 3, 0.94101059),
        ("huber_quantile", 3, 0.62048137),
        ("normal", 2, 2.5595715),
        ("student_t", 3, 2.62696576),
        ("negative_binomial", 2, 2.570117),
        ("poisson", 1, 2.54354906),
        ("tweedie", 1, 7.97637606),
        ("gmm", 9, 2.48981261),
        ("pmm", 6, 2.44487047),
        ("nbmm", 9, 2.52397585),
    ],
    ids=lambda loss: loss[0],
)
def objective(request, forecast_batch, history):
    name, width, expected = request.param
    targets, draws, mask = forecast_batch
    forecast = draws[..., :width].requires_grad_()
    levels = torch.tensor([0.1, 0.5, 0.9])
    loss = training_loss(name, forecast, targets, history, levels, mask)
    return loss, expected, forecast, mask


def test_training_loss(objective):
    loss, expected, _, _ = objective
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-6, atol=0)


def test_masked_targets_have_zero_gradient(objective):
    loss, _, forecast, mask = objective
    loss.backward()

    assert torch.isfinite(forecast.grad).all()
    assert not forecast.grad[mask == 0].any()
