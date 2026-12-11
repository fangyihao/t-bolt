"""Shared runtime for all eight peer CausalLM implementations, including T-BOLT."""
from __future__ import annotations
from types import SimpleNamespace
from typing import Any
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model_outputs import CausalLMResult, causal_ce
from .backbone_adapters import make_backbone_adapter
from .model_config import METHOD_LABELS

def normalize_hf_token(token: Any) -> Any:
    """Treat blank credentials as unspecified; preserve Hub bool/None semantics.

    An explicit empty string otherwise becomes an invalid ``Bearer `` header.
    None lets Hugging Face use its normal environment/cached-login policy.
    Never log or include the credential in an error message.
    """
    return (token.strip() or None) if isinstance(token, str) else token

def _hf_from_pretrained(loader: Any, name: str, **kwargs: Any) -> Any:
    """Load locally first, retrying known cache-loading failures once online."""
    options = dict(kwargs)
    if "token" in options:
        options["token"] = normalize_hf_token(options["token"])
    requested_local = options.pop("local_files_only", False)
    try:
        return loader(name, local_files_only=True, **options)
    except (OSError, ValueError) as exc:
        # A cached tokenizer_config.json without tokenizer.json can reach the
        # fast-tokenizer constructor, which raises ValueError rather than the
        # usual missing-file OSError. Its generic conversion advice does not
        # establish that sentencepiece/tiktoken is needed. Let the normal Hub
        # loader fetch missing assets, but do not retry unrelated ValueErrors.
        if isinstance(exc, ValueError) and not str(exc).startswith(
            "Couldn't instantiate the backend tokenizer from one of:"
        ):
            raise
        if requested_local or Path(name).exists():
            raise
        from huggingface_hub import constants
        if constants.HF_HUB_OFFLINE:
            raise
    print(f"HF cache incomplete for {name}; allowing remote download.", flush=True)
    return loader(name, local_files_only=False, **options)

def tail_sum(p):
    return p.flip(-1).cumsum(-1).flip(-1)

def masked_mean(x, valid):
    return (x * valid.to(x.dtype)).sum() / valid.sum().clamp_min(1)

def token_topk(scores, valid, capacity):
    """Per-sequence capacity, excluding padding; stable tie order."""
    selected = torch.zeros_like(valid)
    for b in range(scores.shape[0]):
        idx = valid[b].nonzero(as_tuple=True)[0]
        n = int(math.floor(idx.numel() * capacity))
        if n:
            order = torch.argsort(scores[b, idx], descending=True, stable=True)[:n]
            selected[b, idx[order]] = True
    return selected

class RoutingStats:
    """Native method metrics; absent T-BOLT losses are not fabricated."""
    def __init__(self, aux, compute, parameter, metrics, auxiliary_losses=None):
        self.aux_loss = aux
        self.expected_compute_ratio = compute
        self.expected_parameter_ratio = parameter
        self.metrics = metrics
        self.auxiliary_losses = auxiliary_losses or {}

    def detached_metrics(self):
        out = {"routing/aux_loss": float(self.aux_loss.detach()),
               "routing/expected_block_ratio": float(self.expected_compute_ratio.detach()),
               "routing/unique_block_ratio": float(self.expected_parameter_ratio.detach())}
        out.update({k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in self.metrics.items()})
        out.update(getattr(self, "comparison_metrics", {}))
        return out

class DepthCausalLM(nn.Module):
    """Shared trainer interface, backbone adapters and records for all model methods.

    Each concrete class owns its architecture and forward algorithm. This base
    does not dispatch on a method name. Checkpoints retain base_model/extra keys.
    """
    method_name = None
    requires_prefix_scoring = False
    uses_request_history = False
    supports_zero3 = False
    include_eval_auxiliary_loss = False
    evaluation_options = ()

    def configure_evaluation(self, options):
        """Apply only method-declared inference controls, never learned shapes."""
        from dataclasses import replace
        if not isinstance(options, dict) or set(options) - set(self.evaluation_options):
            raise ValueError(f"Allowed evaluation options for {self.method_name}: {self.evaluation_options}")
        config = replace(self.depth_config, **options)
        config.validate()
        self.depth_config = config

    @property
    def auxiliary_loss_scale(self):
        return 1.0

    @classmethod
    def from_pretrained(cls, model_name, config, **kwargs):
        from .model_registry import load_pretrained_model
        config.validate()
        if cls.method_name != config.method:
            raise ValueError(f"{cls.__name__} requires method={cls.method_name}")
        return load_pretrained_model(model_name, config, **kwargs)

    def set_activation_checkpointing(self, enabled):
        self.activation_checkpointing = enabled

    def training_metrics(self, stats):
        return {}

    def configure_training(self, *, gradient_accumulation_steps):
        """Optional method-owned training state; shared trainer calls all peers."""

    def set_accumulation_progress(self, *, completed_updates):
        """Optional update-clock hook when the trainer varies accumulation."""

    @classmethod
    def prepare_training_config(cls, config, *, model_name, seed, artifacts):
        """Validate optional training assets; return an initial state dict if any."""
        # Shared data provenance is metadata, not a model-specific asset.
        supplied = [name for name, path in artifacts.items() if path and name != "data_partition"]
        if supplied:
            raise ValueError(f"{cls.method_name} does not use training assets: {supplied}")
        return None

    def forward_for_scoring(self, input_ids, attention_mask):
        """Preserve each method's evaluation statistics alongside its logits."""
        return self(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)

    def logits_for_scoring(self, input_ids, attention_mask):
        """Logits-only interface; methods may omit unused loss/diagnostic work."""
        outputs, _, _ = self.forward_for_scoring(input_ids, attention_mask)
        return outputs.logits

    def score_with_history(self, input_ids, attention_mask, *, start, last_only,
                           state, forward):
        """Optional no-cache scoring policy; forward also collects shared metrics."""
        raise NotImplementedError(f"{self.method_name} has no request-history scorer")

    def capture_scoring_state(self):
        """Opaque state to carry into the next scoring call, or None."""
        return None

    def calibration_metadata(self):
        """Optional model-owned calibration provenance for shared reports."""
        return None

    def on_optimizer_step(self):
        """Optional method-owned state update after an accumulation window."""

    def training_log(self, step, metrics):
        m = metrics
        return (f"step={step} method={METHOD_LABELS[self.method]} "
                f"loss={m['train/loss']:.6f} lm={m['train/lm_loss']:.6f} "
                f"aux={m['routing/aux_loss']:.6f} "
                f"Eblocks={m['routing/expected_block_ratio']:.4f} "
                f"UniqueBlocks={m['routing/unique_block_ratio']:.4f}")

    def decoder_usage(self):
        return self.valid, [(j, self.visited[i]) for i, j in enumerate(self.original_layer_ids)]


    def __init__(self, base, cfg, model_layer_path=None):
        super().__init__()
        cfg.validate()
        if cfg.method != self.method_name:
            raise ValueError(f"{type(self).__name__} requires method={self.method_name}, got {cfg.method}")
        self.base_model, self.depth_config = base, cfg
        self.model_layer_path = model_layer_path
        self.method = self.method_name
        self.controller = SimpleNamespace(records=[])
        self.activation_checkpointing = False
        self.extra = nn.ModuleDict()
        self.reference_layers = int(getattr(base.config, "num_hidden_layers", 1))
        self.reference_parameters = sum(p.numel() for p in base.parameters())
        layers = getattr(getattr(base, "model", None), "layers", [])
        self.reference_layer_parameter_counts = [sum(p.numel() for p in layer.parameters()) for layer in layers]
        if getattr(cfg, "disable_cache", True):
            base.config.use_cache = False

    def _init_backbone(self):
        self.backbone = make_backbone_adapter(self)

    def _init_recurrent(self):
        self._init_backbone()
        o, base = self.depth_config, self.base_model
        boundary_fraction = getattr(o, "mor_boundary_fraction", None)
        if boundary_fraction is not None:
            boundaries = boundary_fraction * self.reference_layers
            if abs(boundaries - round(boundaries)) > 1e-8:
                raise ValueError("MoR boundary fraction is not representable with whole layers")
            boundaries = round(boundaries)
            o.prelude_layers = boundaries // 2
            o.coda_layers = boundaries - o.prelude_layers
        if o.prelude_layers + o.coda_layers >= self.reference_layers:
            raise ValueError("Recurrent architecture needs at least one core layer")
        available = self.reference_layers - o.prelude_layers - o.coda_layers
        count = o.core_layers or available
        block_fraction = getattr(o, "mor_retained_block_fraction", None)
        if block_fraction is not None:
            retained = block_fraction * self.reference_layers
            if abs(retained - round(retained)) > 1e-8:
                raise ValueError("MoR logical active-block target is not representable with whole layers on this backbone")
            count = round(retained) - o.prelude_layers - o.coda_layers
            if count < 1:
                raise ValueError("MoR logical active-block target must retain the boundaries and at least one core layer")
        if o.retained_decoder_fraction is not None:
            weights = self.reference_layer_parameter_counts
            boundary = sum(weights[:o.prelude_layers]) + (sum(weights[-o.coda_layers:]) if o.coda_layers else 0)
            target = o.retained_decoder_fraction * sum(weights)
            # This is an equality target, not a one-sided cap. On hybrid
            # backbones, always rounding down can miss an otherwise close fit.
            # Ties prefer the smaller core; preserve at least one core block.
            count = min(range(1, available + 1), key=lambda n: (
                abs(boundary + sum(weights[o.prelude_layers:o.prelude_layers+n]) - target), n))
        if count > available:
            raise ValueError("core_layers exceeds available middle layers")
        ids = list(range(o.prelude_layers + count))
        if o.coda_layers:
            ids += list(range(self.reference_layers - o.coda_layers, self.reference_layers))
        original = list(base.model.layers)
        base.model.layers = nn.ModuleList([original[i] for i in ids])
        self.original_layer_ids = ids
        self.n_layers = len(base.model.layers)
        self.core = list(range(o.prelude_layers, self.n_layers - o.coda_layers))

    def _router(self, out_dim):
        hidden = self.depth_config.router_hidden_size or max(16, self.width // 4)
        return nn.Sequential(nn.Linear(self.width, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def _place_extra(self):
        reference = next(self.base_model.parameters())
        self.extra.to(device=reference.device, dtype=reference.dtype)

    def _validate_inputs(self, input_ids, attention_mask, labels, kwargs):
        if input_ids is None:
            raise ValueError("input_ids required")
        if kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
            raise ValueError("Reference comparison mode does not support persistent KV caches")
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if valid.shape != input_ids.shape or not valid.any(-1).all():
            raise ValueError("Expected a 2D mask with at least one valid token per sequence")
        if labels is not None:
            labels = labels.masked_fill(~valid, -100)
        return valid, labels

    def router_parameters(self):
        return self.extra.parameters()


    def recursive_residual_parameters(self):
        return iter(())


    def recursive_residual_scale_metrics(self):
        return {}


    def backbone_parameters(self):
        return self.base_model.parameters()


    def _reset(self, valid):
        self.valid = valid
        self.logical = torch.zeros(self.n_layers, *valid.shape, device=valid.device)
        self.expected = torch.zeros_like(self.logical)
        self.visited = torch.zeros_like(self.logical)
        self.components = {}
        self.loss_components = {}
        self.aux = next(self.parameters()).reshape(-1)[0] * 0


    def _record(self, layers, active, expected=None):
        active = active.float() * self.valid
        e = active if expected is None else expected.float() * self.valid
        # Store detached accounting only; regularizers have their own graphs.
        for i in layers:
            self.logical[i] += active.detach()
            self.expected[i] += e.detach()
            self.visited[i] = torch.maximum(self.visited[i], active.detach())


    def _add_loss(self, name, loss):
        self.aux = self.aux + loss
        self.components["routing/" + name] = loss.detach()
        self.loss_components[name] = loss


    def _block(self, i, x, valid, pos, key_weight=None, modulation=None):
        return self.backbone.block(i, x, valid, pos, key_weight, modulation)



    def _final_norm(self, h):
        return self.backbone.final_norm(h)

    def _planner_value_width(self):
        return self.backbone.planner_value_width()

    def _planner_values(self, h):
        return self.backbone.planner_values(h)


    def _compact(self, i, x, active, pos, gate=None, modulation=None):
        """True gather/scatter: only selected Q/K/V/MLP rows, original RoPE coordinates."""
        rows = []
        for b in range(x.shape[0]):
            idx = active[b].nonzero(as_tuple=True)[0]
            if not idx.numel():
                rows.append(x[b])
                continue
            sub = x[b:b+1, idx]
            mod = None if modulation is None else tuple(z[b:b+1, idx] for z in modulation)
            out = self._block(i, sub, torch.ones_like(idx[None], dtype=torch.bool), pos[b:b+1, idx], modulation=mod)
            if gate is not None:
                out = sub + gate[b:b+1, idx, None].to(out.dtype) * (out - sub)
            rows.append(x[b].index_copy(0, idx, out[0]))
        return torch.stack(rows)


    def _stack(self, h, layers, pos, valid, key_weight=None):
        for i in layers:
            h = self._block(i, h, valid, pos, key_weight)
        return h


    def _head(self, h):
        return self.base_model.lm_head(self._final_norm(h))


    def _boundaries(self, h, pos, pre=True):
        ids = range(self.depth_config.prelude_layers) if pre else range(self.n_layers - self.depth_config.coda_layers, self.n_layers)
        for i in ids:
            h = self._block(i, h, self.valid, pos)
            self._record([i], self.valid)
        return h


    def _forward_logits(self, h, pos, labels):
        raise NotImplementedError("Instantiate a concrete model CausalLM class")

    def _task_loss(self, logits, labels):
        """Apply the current target alignment to primary and auxiliary LM heads."""
        if getattr(self, "_labels_are_next_token", False):
            return causal_ce(logits, next_token_labels=labels)
        return causal_ce(logits, labels)

    def position_ids(self, valid):
        return (valid.long().cumsum(-1)-1).clamp_min(0)

    def forward(self, input_ids=None, attention_mask=None, labels=None, next_token_labels=None, **kwargs):
        if labels is not None and next_token_labels is not None:
            raise ValueError("Supply labels or next_token_labels, not both")
        aligned = next_token_labels is not None
        self._labels_are_next_token = aligned
        labels = next_token_labels if aligned else labels
        valid, labels = self._validate_inputs(input_ids, attention_mask, labels, kwargs)
        self._reset(valid)
        pos = self.position_ids(valid)
        h = self.base_model.model.embed_tokens(input_ids)
        logits = self._forward_logits(h, pos, labels)
        loss = self._task_loss(logits, labels)
        denom = valid.sum().clamp_min(1) * self.reference_layers
        compute, param = self.expected.sum()/denom, self.visited.sum()/denom
        metrics = {"routing/logical_block_ratio":self.logical.sum()/denom,
                   "routing/expected_block_ratio":compute,"routing/unique_block_ratio":param,
                   **self.components}
        stats = RoutingStats(self.aux, compute, param, metrics, self.loss_components)
        out = SimpleNamespace(logits=logits, loss=loss)
        use_aux = self.training or (self.include_eval_auxiliary_loss and labels is not None)
        stats.objective_components = self.loss_components if use_aux else {}
        return CausalLMResult(out, stats, loss + (self.aux if use_aux else 0))
