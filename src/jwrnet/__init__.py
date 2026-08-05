"""JWRNet: physics-informed self-supervised joint wavelet-reflectivity estimation."""
from .model import JWRNet, self_supervised_loss
from .field import configure_field_model, infer_field_section, load_section
from .wavelet import (
    DifferentiableFrequencyOperator,
    local_frequency_operator,
    peak_normalize,
    ricker,
    stationary_operator,
)

__all__ = [
    "JWRNet",
    "self_supervised_loss",
    "configure_field_model",
    "infer_field_section",
    "load_section",
    "DifferentiableFrequencyOperator",
    "local_frequency_operator",
    "peak_normalize",
    "ricker",
    "stationary_operator",
]
