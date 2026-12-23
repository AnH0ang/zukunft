"""Network dimensions, parameter checks and small exact forward passes."""

import math

import pytest

from zukunft import models
from zukunft.models.neural.base import NetworkShape


@pytest.mark.parametrize("width", [-3, 0, 4, True, 3.5])
def test_dlinear_odd_width(width):
    with pytest.raises(ValueError, match="moving_avg_window"):
        models.DLinear().replace(moving_avg_window=width)


@pytest.mark.parametrize("gamma", [0, -1, math.inf, math.nan])
def test_rbf_scale(gamma):
    with pytest.raises(ValueError, match="gamma"):
        models.RBF(gamma=gamma)


def test_rbf_unknown_kernel():
    with pytest.raises(ValueError, match="rbf_type"):
        models.RBF(rbf_type="unknown")


@pytest.mark.parametrize(
    "options,error",
    [
        ({"kernel_size": 0}, "kernel_size"),
        ({"n_layers": 1.5}, "n_layers"),
        ({"context": 6, "n_layers": 2}, "divisible"),
    ],
)
def test_scinet_dimensions(options, error):
    with pytest.raises(ValueError, match=error):
        models.SCINet(**options)


def test_dlinear_decomposition_preserves_endpoints():
    torch = pytest.importorskip("torch")
    model = models.DLinear(context=3, moving_avg_window=3)
    net = model.build_network(NetworkShape(3, 2, 1, 1, (0, 0, 0)))
    # Select the trend at the first time step and residual at the last one.
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.trend.weight[0, 0] = 1
        net.residual.weight[1, 2] = 1
    result = net(torch.tensor([[[1.0, 4.0, 10.0]]]))
    torch.testing.assert_close(result, torch.tensor([[[[2.0], [2.0]]]]))


@pytest.mark.parametrize(
    "kernel,expected",
    [
        ("gaussian", math.exp(-3.0)),
        ("multiquadric", 2.0),
        ("inverse_multiquadric", 0.5),
    ],
)
def test_rbf_distance_to_learned_center(kernel, expected):
    torch = pytest.importorskip("torch")
    model = models.RBF(context=2, hidden_size=1, gamma=0.6, rbf_type=kernel)
    net = model.build_network(NetworkShape(2, 1, 1, 1, (0, 0, 0)))
    with torch.no_grad():
        net.centers.fill_(1)
        for layer in net.decoder:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.fill_(1)
                layer.bias.zero_()
    result = net(torch.tensor([[[2.0, 3.0]]]))
    assert result.item() == pytest.approx(expected)


def test_scinet_interleaves_subsequences_in_original_order():
    torch = pytest.importorskip("torch")
    model = models.SCINet(context=8, n_layers=3, hidden_size=2)
    net = model.build_network(NetworkShape(8, 8, 1, 2, (0, 0, 0)))
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.decoder.weight.copy_(torch.eye(8))
    # Zero scales and shifts leave both branches unchanged before the skip connection.
    values = torch.arange(16.0).reshape(1, 2, 8)
    torch.testing.assert_close(net(values).squeeze(-1), 2 * values)
