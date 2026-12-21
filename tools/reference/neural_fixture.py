"""Identify the PyTorch CPU reduction used by NeuralForecast for short windows."""


def fixture_stem() -> str:
    """Choose a reference independently of the model, its inputs and its output."""
    import torch

    # Older ARM builds accumulate float32 values in a different order from
    # x86 and newer ARM builds. Even a constant 12-step signal distinguishes
    # the two implementations. The PyTorch version alone cannot do this.
    probe = torch.full((5, 12), 0.1, dtype=torch.float32, device="cpu")
    if torch.equal(probe.nanmean(-1), probe[:, 0]):
        return "neural_windows_arm_legacy"
    return "neural_windows"
