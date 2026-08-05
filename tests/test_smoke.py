import numpy as np
import torch

from jwrnet import JWRNet, configure_field_model, stationary_operator
from jwrnet.field import window_starts


def test_operator_shape_and_peak():
    operator = stationary_operator(64, 35.0)
    assert operator.shape == (64, 64)
    assert np.isclose(np.max(np.abs(operator[:, 32])), 1.0, atol=1e-5)


def test_model_forward_shapes():
    model = JWRNet(n_samples=64, n_blocks=2, proximal_steps=1)
    seismic = torch.zeros(64, 3)
    result = model(seismic, torch.tensor([40.0]))
    reflectivity, reconstruction, operator, path, theta, _ = result
    assert reflectivity.shape == seismic.shape
    assert reconstruction.shape == seismic.shape
    assert operator.shape == (64, 64)
    assert path.shape == (64,)
    assert 15.0 <= float(theta[0].detach()) <= 80.0


def test_field_configuration_and_window_coverage():
    model = configure_field_model(n_samples=64)
    analysis, correction, threshold, wavelet_step = model.stage_parameters()
    assert torch.allclose(analysis, correction)
    assert np.isclose(float(analysis[0, 0].detach()), 0.99, atol=1e-6)
    assert np.isclose(float(wavelet_step[0].detach()), 0.5, atol=1e-6)
    assert np.isclose(float(threshold[0, 0].detach()), 0.01, atol=1e-6)
    assert np.isclose(float(threshold[-1, 0].detach()), 0.001, atol=1e-6)
    assert window_starts(501) == [0, 128, 245]
