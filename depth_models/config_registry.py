"""Uniform construction and strict loading for all model configurations."""
from dataclasses import fields
from .model_config import (ModelConfig, METHODS, METHOD_LABELS, MODEL_CONFIG_VERSION,
                          ComparisonTargets, native_options)
from .tbolt_config import TBoltConfig
from .dense_config import DenseConfig
from .mor_config import MoRConfig
from .anira_config import ANIRAConfig
from .ponderlm3_config import PonderLM3Config
from .buddy_config import BUDDYConfig
from .tloopformer_config import TLoopFormerConfig
from .xmod_config import XMoDConfig

CONFIG_CLASSES = {"tbolt": TBoltConfig, "dense": DenseConfig, "mor": MoRConfig, "anira": ANIRAConfig, "ponderlm3": PonderLM3Config, "buddy": BUDDYConfig, "tloopformer": TLoopFormerConfig, "xmod": XMoDConfig}

def make_model_config(method="tbolt", options=None, **settings):
    if method not in CONFIG_CLASSES:
        raise ValueError(f"Unknown method: {method}")
    if options is not None and not isinstance(options, dict):
        raise ValueError("Method options must be a JSON object")
    cls = CONFIG_CLASSES[method]
    options = options or {}
    owned = set(native_options(cls()))
    unused = set(options) - owned
    if unused:
        raise ValueError(f"Options not used by {METHOD_LABELS[method]}: {sorted(unused)}")
    conflicts = {k for k in options.keys() & settings.keys() if options[k] != settings[k]}
    if conflicts:
        raise ValueError(f"Conflicting method settings: {sorted(conflicts)}")
    values = {**settings, **options, "method": method}
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {METHOD_LABELS[method]} config fields: {sorted(unknown)}")
    cfg = cls(**values)
    cfg.validate()
    return cfg


def validate_method_options(method, options, **settings):
    return make_model_config(method, options, **settings)


def load_model_config(state):
    """Load the current serialized configuration; no implicit schema conversion."""
    if not isinstance(state, dict):
        raise ValueError("Model configuration must be an object")
    version = state.get("config_schema_version")
    if type(version) is not int or version != MODEL_CONFIG_VERSION:
        raise ValueError(f"Expected model config schema {MODEL_CONFIG_VERSION}, got {version!r}")
    if "method" not in state:
        raise ValueError("Model configuration must contain method")
    cls = CONFIG_CLASSES.get(state["method"])
    if cls is not None:
        missing = {f.name for f in fields(cls)} - state.keys()
        if missing:
            raise ValueError(f"Incomplete current model configuration: {sorted(missing)}; start a fresh run")
    values = dict(state)
    method = values.pop("method")
    return make_model_config(method, **values)


def read_model_config(record):
    if not isinstance(record, dict) or "model_config" not in record:
        raise ValueError("Record must contain model_config")
    return load_model_config(record["model_config"])
