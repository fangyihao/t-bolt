"""Method-neutral configuration fields and validation; no model imports."""
from dataclasses import dataclass, asdict, fields
from typing import Optional
import math

METHODS = ("tbolt", "dense", "mor", "anira", "ponderlm3", "buddy", "tloopformer", "xmod")
MODEL_CONFIG_VERSION = 8
METHOD_LABELS = {"tbolt": "T-BOLT", "dense": "Dense", "mor": "MoR", "anira": "ANIRA", "ponderlm3": "PonderLM-3", "buddy": "BUDDY", "tloopformer": "T-LoopFormer", "xmod": "X-MoD"}



@dataclass(frozen=True)
class ComparisonTargets:
    category: str = ""
    compute_target: Optional[float] = None
    active_parameter_target: Optional[float] = None

    def validate(self):
        if not isinstance(self.category, str):
            raise ValueError("Comparison category must be a string")
        values = (self.compute_target, self.active_parameter_target)
        if self.category:
            if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in values) or values[1] > 1:
                raise ValueError("A comparison category requires positive compute/active-parameter targets, with active target <=1")
        elif any(v is not None for v in values):
            raise ValueError("Comparison targets require --comparison-category")

@dataclass
class ModelConfig:
    """Shared execution controls. Each concrete config fixes its own method."""
    method: str = ""
    max_executions: int = 8
    router_hidden_size: int = 0
    temperature: float = 1.0
    initialization: str = "pretrained"
    initialization_recipe: str = "hf"
    initialization_std: Optional[float] = None
    target_protocol: str = "next-token"
    conditioning_tokens: int = 0
    comparison_category: str = ""
    comparison_compute_target: Optional[float] = None
    comparison_active_parameter_target: Optional[float] = None
    config_schema_version: int = MODEL_CONFIG_VERSION

    @property
    def comparison_targets(self):
        return ComparisonTargets(self.comparison_category, self.comparison_compute_target,
                                 self.comparison_active_parameter_target)

    def validate(self):
        expected = type(self).__dataclass_fields__["method"].default
        if not expected or self.method != expected:
            raise ValueError(f"{type(self).__name__} requires method={expected!r}")
        if type(self.config_schema_version) is not int or self.config_schema_version != MODEL_CONFIG_VERSION:
            raise ValueError("Unsupported model configuration schema")
        if self.initialization not in {"pretrained", "random"}:
            raise ValueError("initialization must be pretrained or random")
        if self.initialization_recipe not in {"hf", "ponderlm2"}:
            raise ValueError("initialization_recipe must be hf or ponderlm2")
        if self.initialization_recipe == "ponderlm2" and (self.initialization != "random" or self.initialization_std is not None):
            raise ValueError("ponderlm2 initialization recipe requires random initialization without initialization_std")
        if self.initialization_std is not None:
            if (self.initialization != "random" or isinstance(self.initialization_std, bool)
                    or not isinstance(self.initialization_std, (int, float))
                    or not math.isfinite(self.initialization_std) or self.initialization_std <= 0):
                raise ValueError("initialization_std requires random initialization and a positive finite value")
        if self.target_protocol not in {"next-token", "shifted-labels"}:
            raise ValueError("target_protocol must be next-token or shifted-labels")
        if type(self.conditioning_tokens) is not int or self.conditioning_tokens < 0:
            raise ValueError("conditioning_tokens must be a nonnegative integer")
        self.comparison_targets.validate()
        if (type(self.max_executions) is not int or self.max_executions < 1
                or type(self.router_hidden_size) is not int or self.router_hidden_size < 0
                or not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool)
                or not math.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("Invalid depth, temperature or router width")


def native_options(config):
    """Only fields owned by this method, excluding shared execution controls."""
    common = {f.name for f in fields(ModelConfig)}
    return {k: v for k, v in asdict(config).items() if k not in common}

def validate_native_options(values):
    for key, value in values.items():
        if key == "anira_variant":
            if not isinstance(value, str):
                raise ValueError("anira_variant must be a string")
            continue
        if key == "retained_decoder_fraction" and value is None:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite numeric data, not a boolean")
    for key in ("dense_prefix", "prelude_layers", "coda_layers", "core_layers", "ponder_steps"):
        if key in values and (type(values[key]) is not int or values[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("sparse_span", "jacobi_iterations"):
        if key in values and (type(values[key]) is not int or values[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("capacity", "buddy_budget"):
        if key in values and not 0 < values[key] <= 1:
            raise ValueError(f"{key} must be in (0,1]")
    retained = values.get("retained_decoder_fraction")
    if retained is not None and (not 0 < retained <= 1 or values["core_layers"]):
        raise ValueError("retained_decoder_fraction must be in (0,1] and requires core_layers=0")
    if "anira_variant" in values and values["anira_variant"] not in {"early", "online"}:
        raise ValueError("anira_variant must be early or online")
    if "prior_base" in values and values["prior_base"] < 1:
        raise ValueError("prior_base must be >=1")
    if "halt_threshold" in values and not 0 < values["halt_threshold"] < 1:
        raise ValueError("halt_threshold must be in (0,1)")
    for key in ("routing_aux_weight", "balance_strength", "compute_regularizer", "mor_balance_weight",
                "mor_gate_scale", "ponder_penalty", "shortcut_weight", "alignment_weight"):
        if key in values and values[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
