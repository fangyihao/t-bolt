"""XMoD configuration; independent of T-BOLT and every other method."""
from dataclasses import dataclass
from typing import Optional
import math
from .model_config import ModelConfig, native_options, validate_native_options

@dataclass
class XMoDConfig(ModelConfig):
    method: str = "xmod"
    capacity: float = 0.5
    xmod_training_active_fraction: Optional[float] = None
    routing_aux_weight: float = 1e-4
    dense_prefix: int = 4
    sparse_span: int = 2
    balance_strength: float = 1.0
    xmod_router_init_std: float = 0.006
    xmod_layer_types: Optional[list[str]] = None
    xmod_precision: str = "source"

    def validate(self):
        super().validate()
        options = native_options(self)
        target = options.pop("xmod_training_active_fraction")
        if target is not None and (isinstance(target, bool) or not isinstance(target, (int, float))
                or not math.isfinite(target) or not 0 < target <= 1):
            raise ValueError("xmod_training_active_fraction must be finite in (0,1] or None")
        layout = options.pop("xmod_layer_types")
        precision = options.pop("xmod_precision")
        if not isinstance(precision, str) or precision not in {"source", "native"}:
            raise ValueError("xmod_precision must be source or native")
        validate_native_options(options)
        if self.xmod_router_init_std < 0:
            raise ValueError("xmod_router_init_std must be nonnegative")
        if self.router_hidden_size != 0:
            raise ValueError("X-MoD uses a scalar linear router; router_hidden_size must be 0")
        if layout is not None and (not isinstance(layout, list) or not layout
                                   or any(not isinstance(kind, str) or kind not in {"dense", "sparse"} for kind in layout)
                                   or "sparse" not in layout):
            raise ValueError("xmod_layer_types must be a nonempty list of dense/sparse entries with a sparse layer")
