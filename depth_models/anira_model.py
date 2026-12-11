"""ANIRA generic early/online routing on the common retained backbone.

Reference: merlresearch/ANIRA at 38cc6a3, src/adaptive_compute. This is
not the separate pretrained natural_language latent/adapter architecture.
See README_experiments.md for common training, padding and cache conventions.
"""
import math
from itertools import chain
import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN
from .anira_config import ANIRAConfig
from .model_common import DepthCausalLM, tail_sum


class ANIRARouter(nn.Module):
    """Normalized, backbone-width router with the generic source initialization."""
    def __init__(self, base_config, outputs, *, center, initialization="scratch"):
        super().__init__()
        width = int(base_config.hidden_size)
        intermediate = int(base_config.intermediate_size)
        if initialization not in {"scratch", "warm_start"}:
            raise ValueError("Router initialization must be scratch or warm_start")
        std = 0.02 if initialization == "warm_start" else float(base_config.initializer_range)
        if intermediate < 1 or not math.isfinite(std) or std < 0:
            raise ValueError("ANIRA requires positive intermediate_size and finite nonnegative initializer_range")
        self.pre_norm = nn.LayerNorm(width, elementwise_affine=True)
        self.up_proj = nn.Linear(width, intermediate, bias=getattr(base_config, "mlp_bias", False))
        self.down_proj = nn.Linear(intermediate, outputs, bias=True)
        self.act_fn = ACT2FN[getattr(base_config, "hidden_act", "silu")]
        self.center = center
        for layer in (self.up_proj, self.down_proj):
            nn.init.normal_(layer.weight, mean=0.0, std=std)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        if initialization == "warm_start":
            with torch.no_grad():
                self.down_proj.bias.fill_(-5.0 if center else -10.0)
                if center:
                    self.down_proj.bias[-1] = 5.0

    def forward(self, h):
        logits = self.down_proj(self.act_fn(self.up_proj(self.pre_norm(h))))
        return logits - logits.mean(-1, keepdim=True) if self.center else logits


class ANIRAInputNorm(nn.Module):
    """RMS scaling with FP32 statistics and native-dtype output, as upstream."""
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, h):
        full = h.float()
        inverse_rms = torch.rsqrt(full.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * (full * inverse_rms).to(h.dtype)


def select_anira_depth(logits, mode, threshold):
    """Source inference statistics, returning zero-based depth indices."""
    probabilities = logits.softmax(-1)
    if mode == "argmax":
        return logits.argmax(-1)
    if mode == "mean":
        indices = torch.arange(logits.shape[-1], device=logits.device, dtype=probabilities.dtype)
        return (probabilities * indices).sum(-1).round().long().clamp(0, logits.shape[-1] - 1)
    cutoff = 0.5 if mode == "median" else threshold
    return (probabilities.cumsum(-1) >= cutoff).to(torch.uint8).argmax(-1)


class ANIRAForCausalLM(DepthCausalLM):
    """Generic ANIRA-E/O with dense frozen-state passthrough and forward depth KL."""
    method_name = "anira"
    include_eval_auxiliary_loss = True

    def __init__(self, base, cfg: ANIRAConfig, model_layer_path=None):
        super().__init__(base, cfg, model_layer_path)
        self._init_recurrent()
        early = cfg.anira_variant == "early"
        initialization = cfg.anira_router_init
        if initialization == "auto":
            initialization = "warm_start" if cfg.initialization == "pretrained" else "scratch"
        self.extra["router"] = ANIRARouter(base.config, cfg.max_executions if early else 1,
                                          center=early, initialization=initialization)
        eps = getattr(base.config, "rms_norm_eps", getattr(base.config, "norm_eps", 1e-6))
        self.extra["input_norm"] = ANIRAInputNorm(self.width, eps)
        self._place_extra()
        reference = next(base.parameters())
        control_dtype = torch.float32 if cfg.anira_routing_precision == "float32" else reference.dtype
        self.register_buffer("tau", torch.tensor(cfg.temperature, device=reference.device, dtype=control_dtype))
        if cfg.anira_prior_compute_target is not None:
            # Choose a fixed KL prior with the requested logical mean compute.
            # It is not a depth quota, feedback controller or inference rule.
            boundaries = cfg.prelude_layers + cfg.coda_layers
            mean_depth = (cfg.anira_prior_compute_target * self.reference_layers - boundaries) / len(self.core)
            if not 1 < mean_depth < 2:
                raise ValueError("ANIRA prior compute target must lie strictly between its one-pass and two-pass logical costs")
            self.depth_prior_values = [2 - mean_depth, mean_depth - 1]
        elif cfg.anira_depth_prior is None:
            weights = [cfg.prior_base ** (-i) for i in range(cfg.max_executions)]
            total = math.fsum(weights)
            self.depth_prior_values = [value / total for value in weights]
        else:
            self.depth_prior_values = list(cfg.anira_depth_prior)

    def _apply(self, fn, recurse=True):
        tau = self._buffers.get("tau")
        result = super()._apply(fn, recurse=recurse)
        if tau is not None and self.depth_config.anira_routing_precision == "float32":
            # Device/dtype moves must not quantize the checkpointed temperature.
            self.tau = tau.to(device=self.tau.device, dtype=torch.float32)
        return result

    def router_parameters(self):
        return self.extra["router"].parameters()

    def backbone_parameters(self):
        # Input normalization belongs to the recurrent block, not the router.
        return chain(self.base_model.parameters(), self.extra["input_norm"].parameters())

    def position_ids(self, valid):
        if self.depth_config.anira_position_mode == "absolute":
            return torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
        return super().position_ids(valid)

    def _control(self, value):
        return value.float() if self.depth_config.anira_routing_precision == "float32" else value

    def _iteration_layers(self, step):
        return self.core if self.depth_config.anira_weight_sharing else [self.core[step]]

    def _blend(self, h, new, gate):
        # Keep control arithmetic in its chosen precision. Casting the result,
        # rather than the STE gate, preserves FP32 gradients under autocast and
        # permits native BF16 backbone weights without mixed-dtype layer inputs.
        gate = gate * self.valid[..., None]
        return (gate * new + (1 - gate) * h).to(h.dtype)

    def _depth_kl(self, compute_logits, labels):
        log_probability = F.log_softmax(self._control(compute_logits), dim=-1)
        probability = log_probability.exp()
        prior = torch.as_tensor(self.depth_prior_values, device=probability.device, dtype=probability.dtype)
        per_token = (probability * (log_probability - prior.log())).sum(-1)
        policy = self.depth_config.anira_kl_mask
        if policy == "all":
            return per_token.mean()
        if policy == "next_token" and getattr(self, "_labels_are_next_token", False):
            mask = self.valid & labels.ne(-100)
        elif policy == "next_token":
            mask = torch.zeros_like(self.valid)
            mask[:, :-1] = self.valid[:, :-1] & self.valid[:, 1:]
            if labels is not None:
                mask[:, :-1] &= labels[:, 1:].ne(-100)
        else:
            mask = self.valid if policy == "valid" or labels is None else self.valid & labels.ne(-100)
        return per_token[mask].mean() if mask.any() else per_token.sum() * 0

    def _forward_logits(self, h, pos, labels):
        cfg = self.depth_config
        h = self._boundaries(h, pos)
        origin = h
        depth = cfg.max_executions
        if cfg.anira_variant == "early":
            logits = self._control(self.extra["router"](h))
            if self.training:
                selected = F.gumbel_softmax(logits, tau=self._control(self.tau), hard=True, dim=-1)
            else:
                chosen = select_anira_depth(logits, cfg.anira_inference_mode, cfg.anira_cumulative_threshold)
                selected = F.one_hot(chosen, depth).to(logits.dtype)
            exited = selected.cumsum(-1)
            survival = tail_sum(logits.softmax(-1))
            h = self.extra["input_norm"](h)
            for j in range(depth):
                # With persistent caching disabled, upstream executes every loop.
                layers = self._iteration_layers(j)
                new = self._stack(h, layers, pos, self.valid)
                gate = torch.ones_like(new[..., :1]) if j == 0 else 1 - exited[..., j-1:j]
                active = gate.detach().squeeze(-1).gt(0.5) & self.valid
                h = self._blend(h, new, gate)
                self._record(layers, active, survival[..., j])
            compute_logits = F.log_softmax(logits, dim=-1)
        else:
            h = self.extra["input_norm"](h)
            remain = torch.ones_like(self._control(h[..., :1]))
            threshold = torch.rand_like(remain) if self.training else torch.full_like(remain, 0.5)
            exited = torch.zeros_like(remain)
            exit_probabilities = []
            for j in range(depth):
                layers = self._iteration_layers(j)
                new = self._stack(h, layers, pos, self.valid)
                hard = 1 - exited
                gate = hard.detach() - remain.detach() + remain if self.training else hard
                active = hard.detach().squeeze(-1).gt(0.5) & self.valid
                h = self._blend(h, new, gate)
                self._record(layers, active, remain.squeeze(-1))
                if j < depth - 1:
                    halt = self._control(self.extra["router"](h)).sigmoid()
                    exit_probabilities.append(remain * halt)
                    remain = remain * (1 - halt)
                    exited = torch.maximum(exited, (threshold > remain).to(exited.dtype))
                else:
                    exit_probabilities.append(remain)
            # Match smoothing before log-softmax, including final forced exit.
            compute_logits = F.log_softmax(torch.cat(exit_probabilities, dim=-1).add(1e-10).log(), dim=-1)
        self._add_loss("depth_kl", cfg.compute_regularizer * self._depth_kl(compute_logits, labels))
        return self._head(self._boundaries(origin + h, pos, pre=False))
