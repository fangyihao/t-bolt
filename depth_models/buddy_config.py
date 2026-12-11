"""BUDDY controls: fixed evaluation budgets and multi-budget router training."""

from dataclasses import dataclass
import math
from .model_config import ModelConfig


@dataclass
class BUDDYConfig(ModelConfig):
    method: str = "buddy"
    buddy_budget: float = 0.75
    buddy_training_budgets: tuple = (0.5, 0.625, 0.75, 0.875, 1.0)
    buddy_routing: str = "request"
    buddy_feature_source: str = "value"
    buddy_feature_layer: int = 0
    buddy_rotary_precision: str = "native"
    buddy_min_middle_layers: int = 0
    buddy_prior: tuple = ()
    buddy_prior_weight: float = 0.1
    buddy_prior_metadata: str = ""
    buddy_stage_metadata: str = ""
    buddy_train_stage: str = "router"
    buddy_predict_budget: bool = False
    buddy_predictor_budgets: tuple = ()  # Empty: every middle-layer count 1..L-2.
    buddy_grpo_samples: int = 4
    buddy_grpo_performance_weight: float = 5.0
    buddy_grpo_cost_weight: float = 0.05
    buddy_grpo_entropy_weight: float = 0.01

    def validate(self):
        super().validate()

        def number(x):
            return (
                isinstance(x, (int, float))
                and not isinstance(x, bool)
                and math.isfinite(x)
            )

        if not number(self.buddy_budget) or not 0 < self.buddy_budget <= 1:
            raise ValueError("buddy_budget must be in (0,1]")
        for key in ("buddy_training_budgets", "buddy_predictor_budgets"):
            values = getattr(self, key)
            if (
                not isinstance(values, (tuple, list))
                or (key == "buddy_training_budgets" and not values)
                or any(not number(v) or not 0 < v <= 1 for v in values)
                or list(values) != sorted(set(values))
            ):
                raise ValueError(f"{key} must be sorted, unique fractions in (0,1]")
            setattr(self, key, tuple(float(v) for v in values))
        if self.buddy_routing not in {"causal", "request"}:
            raise ValueError("buddy_routing must be causal or request")
        if self.buddy_feature_source not in {"value", "key", "key_value"}:
            raise ValueError("buddy_feature_source must be value, key or key_value")
        if type(self.buddy_feature_layer) is not int or self.buddy_feature_layer < 0:
            raise ValueError("buddy_feature_layer must be a nonnegative layer index")
        if self.buddy_rotary_precision not in {"native", "fp32"}:
            raise ValueError("buddy_rotary_precision must be native or fp32")
        if type(
            self.buddy_min_middle_layers
        ) is not int or self.buddy_min_middle_layers not in {0, 1}:
            raise ValueError(
                "buddy_min_middle_layers must be 0 (main equation) or 1 (Appendix C.2)"
            )
        if not isinstance(self.buddy_prior, (tuple, list)) or any(
            not number(x) for x in self.buddy_prior
        ):
            raise ValueError(
                "buddy_prior must contain finite normalized middle-layer scores"
            )
        self.buddy_prior = tuple(float(x) for x in self.buddy_prior)
        if not isinstance(self.buddy_prior_metadata, str) or not isinstance(
            self.buddy_stage_metadata, str
        ):
            raise ValueError("BUDDY provenance metadata must be a string")
        if (
            self.buddy_train_stage not in {"router", "predictor"}
            or type(self.buddy_predict_budget) is not bool
        ):
            raise ValueError("Invalid BUDDY training stage or predictor switch")
        if type(self.buddy_grpo_samples) is not int or self.buddy_grpo_samples < 2:
            raise ValueError("buddy_grpo_samples must be an integer >=2")
        for key in (
            "buddy_prior_weight",
            "buddy_grpo_performance_weight",
            "buddy_grpo_cost_weight",
            "buddy_grpo_entropy_weight",
        ):
            if not number(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be nonnegative finite numeric data")
