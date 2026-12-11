"""MoR configuration; independent of T-BOLT and every other method."""
from dataclasses import dataclass
import math
from .model_config import ModelConfig, native_options, validate_native_options

@dataclass
class MoRConfig(ModelConfig):
    method: str = "mor"
    prelude_layers: int = 1
    coda_layers: int = 1
    core_layers: int = 0
    retained_decoder_fraction: float | None = None
    mor_retained_block_fraction: float | None = None
    mor_boundary_fraction: float | None = None
    mor_router_type: str = "linear"
    mor_router_function: str = "softmax"
    mor_balancing: str = "loss"
    mor_gating: str = "weighted"
    mor_balance_weight: float = 0.1
    mor_z_loss_weight: float = 1e-5
    mor_gate_scale: float = 1.0
    mor_warmup_steps: int = 0
    mor_bias_update_rate: float = 0.001

    def validate(self):
        super().validate()
        options = native_options(self)
        boundary_fraction = options.pop("mor_boundary_fraction")
        if boundary_fraction is not None and (isinstance(boundary_fraction, bool)
                or not isinstance(boundary_fraction, (int, float))
                or not math.isfinite(boundary_fraction) or not 0 <= boundary_fraction < 1):
            raise ValueError("mor_boundary_fraction must be finite in [0,1) or None")
        if boundary_fraction is not None and self.mor_retained_block_fraction is not None and boundary_fraction >= self.mor_retained_block_fraction:
            raise ValueError("MoR retained fraction must exceed its boundary fraction")
        value = options.pop("mor_retained_block_fraction")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int))
                                  or not math.isfinite(value) or value <= 0):
            raise ValueError("mor_retained_block_fraction must be positive finite numeric data or None")
        if self.mor_retained_block_fraction is not None:
            if self.mor_retained_block_fraction > 1 or self.retained_decoder_fraction is not None or self.core_layers:
                raise ValueError("mor_retained_block_fraction must be <=1 and cannot combine with retained_decoder_fraction/core_layers")
        choices = {
            "mor_router_type": {"linear", "mlp", "wide_mlp"},
            "mor_router_function": {"softmax", "sigmoid", "random"},
            "mor_balancing": {"loss", "loss_free"},
            "mor_gating": {"weighted", "unweighted"},
        }
        for key, allowed in choices.items():
            value = options.pop(key)
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(f"{key} must be one of {sorted(allowed)}")
        validate_native_options(options)
        for key in ("mor_z_loss_weight", "mor_bias_update_rate"):
            if options[key] < 0:
                raise ValueError(f"{key} must be nonnegative")
        if type(self.mor_warmup_steps) is not int or self.mor_warmup_steps < 0:
            raise ValueError("mor_warmup_steps must be a nonnegative integer")
        if self.router_hidden_size:
            raise ValueError("MoR router widths are fixed by mor_router_type; router_hidden_size must be 0")
        if self.mor_router_function == "random" and self.mor_balancing == "loss_free":
            raise ValueError("Random routing has no learned router to balance with a loss-free bias")
