"""Dense configuration; independent of T-BOLT and every other method."""
from dataclasses import dataclass
from .model_config import ModelConfig, native_options, validate_native_options

@dataclass
class DenseConfig(ModelConfig):
    method: str = "dense"

    def validate(self):
        super().validate()
        validate_native_options(native_options(self))
