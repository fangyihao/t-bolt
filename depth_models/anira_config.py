"""ANIRA configuration; independent of T-BOLT and every other method."""
from dataclasses import dataclass
import math
from .model_config import ModelConfig, native_options, validate_native_options

@dataclass
class ANIRAConfig(ModelConfig):
    method: str = "anira"
    prelude_layers: int = 1
    coda_layers: int = 1
    core_layers: int = 0
    retained_decoder_fraction: float | None = None
    anira_variant: str = "early"
    prior_base: float = 2.0
    compute_regularizer: float = 0.01
    anira_depth_prior: list[float] | None = None
    anira_prior_compute_target: float | None = None
    anira_inference_mode: str = "argmax"
    anira_cumulative_threshold: float = 0.5
    anira_kl_mask: str = "valid"
    anira_weight_sharing: bool = True
    anira_router_init: str = "auto"
    anira_routing_precision: str = "float32"
    anira_position_mode: str = "valid"

    def validate(self):
        super().validate()
        options = native_options(self)
        for key, choices in {
            "anira_inference_mode": {"argmax", "mean", "median", "cumulative_threshold"},
            "anira_kl_mask": {"valid", "all", "labeled", "next_token"},
            "anira_router_init": {"auto", "scratch", "warm_start"},
            "anira_routing_precision": {"float32", "native"},
            "anira_position_mode": {"valid", "absolute"},
        }.items():
            value = options.pop(key)
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{key} must be one of {sorted(choices)}")
        prior = options.pop("anira_depth_prior")
        target = options.pop("anira_prior_compute_target")
        if target is not None:
            if (isinstance(target, bool) or not isinstance(target, (int, float))
                    or not math.isfinite(target) or target <= 0 or self.max_executions != 2
                    or prior is not None or not self.anira_weight_sharing):
                raise ValueError("anira_prior_compute_target requires a positive finite target, two shared depths and no explicit depth prior")
        sharing = options.pop("anira_weight_sharing")
        if type(sharing) is not bool:
            raise ValueError("anira_weight_sharing must be a boolean")
        if not sharing and (self.core_layers != self.max_executions or self.retained_decoder_fraction is not None):
            raise ValueError("Unshared ANIRA requires core_layers=max_executions and no retained_decoder_fraction")
        validate_native_options(options)
        if not 0 < self.anira_cumulative_threshold < 1:
            raise ValueError("anira_cumulative_threshold must be in (0,1)")
        if prior is not None:
            if (not isinstance(prior, list) or len(prior) != self.max_executions
                    or any(not isinstance(p, (int, float)) or isinstance(p, bool)
                           or not math.isfinite(p) or p <= 0 for p in prior)
                    or not math.isclose(math.fsum(prior), 1.0, rel_tol=1e-6, abs_tol=1e-8)):
                raise ValueError("anira_depth_prior must contain max_executions positive probabilities summing to 1")
        if self.router_hidden_size:
            raise ValueError("ANIRA uses the backbone intermediate_size; router_hidden_size must be 0")
