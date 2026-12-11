"""PonderLM3 configuration; independent of T-BOLT and every other method."""
from dataclasses import dataclass
from .model_config import ModelConfig, native_options, validate_native_options

@dataclass
class PonderLM3Config(ModelConfig):
    method: str = "ponderlm3"
    ponder_steps: int = 3
    jacobi_iterations: int = 3
    ponder_penalty: float = 0.01
    halt_threshold: float = 1e-4
    random_jacobi_iterations: bool = True
    ponder_embedding_scale: str = "auto"
    ponder_eval_mode: str = "cached"
    ponder_attention: str = "bias"
    ponder_penalty_population: str = "supervised"
    ponder_penalty_reduction: str = "global"
    ponder_penalty_rounding: str = "floor"
    ponder_warmup_mask: str = "router"

    def validate(self):
        super().validate()
        choices = {
            "ponder_embedding_scale": {"auto", "none", "predecessor"},
            "ponder_eval_mode": {"cached", "recompute", "jacobi"},
            "ponder_attention": {"bias", "augmented"},
            "ponder_penalty_population": {"supervised", "valid"},
            "ponder_penalty_reduction": {"local", "global"},
            "ponder_penalty_rounding": {"floor", "fractional_mean", "fractional_mass"},
            "ponder_warmup_mask": {"router", "unmasked"},
        }
        if self.router_hidden_size != 0:
            raise ValueError("PonderLM-3 uses a linear router; router_hidden_size must be 0")
        if type(self.random_jacobi_iterations) is not bool:
            raise ValueError("random_jacobi_iterations must be a boolean")
        if type(self.jacobi_iterations) is not int or self.jacobi_iterations < 0:
            raise ValueError("jacobi_iterations must be a nonnegative integer")
        for name, values in choices.items():
            if not isinstance(getattr(self, name), str) or getattr(self, name) not in values:
                raise ValueError(f"{name} must be one of {sorted(values)}")
        validate_native_options({k: v for k, v in native_options(self).items()
                                 if k not in choices and k not in {"random_jacobi_iterations", "jacobi_iterations"}})
