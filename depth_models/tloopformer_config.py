"""TLoopFormer configuration; independent of T-BOLT and every other method."""
from dataclasses import dataclass
from .model_config import ModelConfig, native_options, validate_native_options

@dataclass
class TLoopFormerConfig(ModelConfig):
    method: str = "tloopformer"
    prelude_layers: int = 0
    coda_layers: int = 0
    core_layers: int = 0
    retained_decoder_fraction: float | None = None
    shortcut_weight: float = 0.1
    alignment_weight: float = 0.1
    tloop_routing: str = "token_choice"
    tloop_router_type: str = "linear"
    tloop_router_gradient: str = "hard"
    tloop_control_precision: str = "float32"
    tloop_modulation_init: str = "auto"
    tloop_router_beta: float = 0.8
    tloop_router_aux_weight: float = 0.01

    def validate(self):
        super().validate()
        options = native_options(self)
        for key, choices in {
            "tloop_routing": {"token_choice", "expert_choice", "none"},
            "tloop_router_type": {"linear", "mlp"},
            "tloop_router_gradient": {"straight_through", "hard"},
            "tloop_control_precision": {"float32", "native"},
            "tloop_modulation_init": {"auto", "pretrained_identity", "source"},
        }.items():
            value = options.pop(key)
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{key} must be one of {sorted(choices)}")
        validate_native_options(options)
        if not 0 < self.tloop_router_beta <= 1 or self.tloop_router_aux_weight < 0:
            raise ValueError("T-LoopFormer requires beta in (0,1] and nonnegative router auxiliary weight")
        if self.router_hidden_size:
            raise ValueError("T-LoopFormer uses the source linear or H//4 ReLU router; router_hidden_size must be 0")
