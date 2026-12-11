"""MoR token-choice port; shared-core and backbone adaptations are documented.

Reference: raymin0223/mixture_of_recursions at 82c97f2, token_choice_router.py
and util.py. Router equations/defaults follow that source. Padding, batch-row
indexing, checkpointed warmup and distributed bias updates use this runtime.
"""
import math
import torch
from torch import nn
from .mor_config import MoRConfig
from .model_common import DepthCausalLM


class MoRRouter(nn.Module):
    """Upstream bias-free linear or H -> 2H -> R GELU router."""
    def __init__(self, width, depth, router_type, initializer_range):
        super().__init__()
        if not math.isfinite(initializer_range) or initializer_range < 0:
            raise ValueError("MoR requires a finite, nonnegative backbone initializer_range")
        if router_type == "linear":
            self.router = nn.Linear(width, depth, bias=False)
        else:
            # mlp and wide_mlp have identical widths in the pinned source.
            self.router = nn.Sequential(nn.Linear(width, 2 * width, bias=False),
                                        nn.GELU(), nn.Linear(2 * width, depth, bias=False))
        for layer in self.router.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=initializer_range)

    def forward(self, x):
        return self.router(x)


class MoRForCausalLM(DepthCausalLM):
    """Top-1 token-choice recursion with terminal gating and router objectives."""
    method_name = "mor"

    def __init__(self, base, cfg: MoRConfig, model_layer_path=None):
        super().__init__(base, cfg, model_layer_path)
        self._init_recurrent()
        if cfg.mor_router_function != "random":
            self.extra["router"] = MoRRouter(self.width, cfg.max_executions,
                cfg.mor_router_type, float(base.config.initializer_range))
        self._place_extra()
        reference = next(base.parameters())
        device = reference.device
        self.register_buffer("routing_microsteps", torch.zeros((), dtype=torch.long, device=device))
        if cfg.mor_balancing == "loss_free":
            # Match native router precision on construction and checkpoint load.
            # BF16 bias accumulation intentionally has upstream's rounding.
            self.register_buffer("router_bias", torch.zeros(cfg.max_executions,
                                 device=device, dtype=reference.dtype))
            # Module dtype casts must never round discrete token counts.
            self.register_buffer("routing_counts", torch.zeros(cfg.max_executions,
                                 device=device, dtype=torch.long))
        self.gradient_accumulation_steps = 1

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        counts = state_dict.get(prefix + "routing_counts")
        if counts is not None and counts.dtype != torch.long:
            error_msgs.append(prefix + "routing_counts must be torch.int64; "
                              "floating-point counts may already be rounded. "
                              "Start a fresh loss-free run.")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def configure_training(self, *, gradient_accumulation_steps):
        if type(gradient_accumulation_steps) is not int or gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        self.gradient_accumulation_steps = gradient_accumulation_steps

    def set_accumulation_progress(self, *, completed_updates):
        self._scheduled_completed_updates = completed_updates

    @torch.no_grad()
    def on_optimizer_step(self):
        """One loss-free update per accumulation window, synchronized across ranks."""
        if self.depth_config.mor_balancing != "loss_free":
            return
        counts = self.routing_counts.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        total = counts.sum()
        if total > 0:
            # Exact-integer sign(mean(counts) - counts), without a float mean.
            # Pool valid tokens globally; upstream averages rank-local ratios.
            direction = torch.sign(total - counts.numel() * counts)
            update = direction.to(torch.float32) * self.depth_config.mor_bias_update_rate
            self.router_bias.add_(update)
        self.routing_counts.zero_()

    def _forward_logits(self, h, pos, labels):
        cfg = self.depth_config
        h = self._boundaries(h, pos)
        origin = h
        depth = cfg.max_executions
        random_router = cfg.mor_router_function == "random"
        if self.training:
            self.routing_microsteps.add_(1)
        if random_router:
            logits = torch.rand(*h.shape[:2], depth, device=h.device, dtype=h.dtype)
            probabilities = logits * cfg.mor_gate_scale
        else:
            # Keep the router and its softmax/sigmoid in the backbone dtype.
            # Upcasting BF16 here changes ties and thus discrete recursion depth.
            logits = self.extra["router"](h / cfg.temperature)
            probabilities = (logits.sigmoid() if cfg.mor_router_function == "sigmoid"
                             else logits.softmax(-1)) * cfg.mor_gate_scale
        scores = probabilities
        if cfg.mor_balancing == "loss_free":
            scores = probabilities + self.router_bias
        warmup = (self.training and cfg.mor_warmup_steps > 0
                  and self.routing_microsteps.item()
                  < cfg.mor_warmup_steps * self.gradient_accumulation_steps)
        if hasattr(self, "_scheduled_completed_updates"):
            # A varying window has no fixed microstep-to-update multiplier.
            # The trainer restores this clock before the first resumed forward.
            warmup = self.training and self._scheduled_completed_updates < cfg.mor_warmup_steps
        if warmup:
            chosen = torch.full(h.shape[:2], depth - 1, dtype=torch.long, device=h.device)
            if cfg.mor_balancing == "loss_free":
                self.router_bias.zero_()
        else:
            chosen = torch.topk(scores, 1, dim=-1, sorted=False).indices.squeeze(-1)
        weight = probabilities.gather(-1, chosen.unsqueeze(-1))
        for j in range(depth):
            active = (chosen >= j) & self.valid
            for i in self.core:
                h = self._compact(i, h, active, pos)
            # Top-1 is deterministic given scores; gate scale is not a depth PMF.
            self._record(self.core, active)
        terminal = weight * h if cfg.mor_gating == "weighted" else h
        h = origin + terminal.masked_fill(~self.valid.unsqueeze(-1), 0)
        if self.training and not random_router:
            counts = torch.bincount(chosen[self.valid], minlength=depth)
            if cfg.mor_balancing == "loss":
                n = self.valid.sum()
                mean_probability = probabilities[self.valid].sum(0) / n
                frequency = counts / n
                # Preserve the reference expression/reduction order. The common
                # trainer divides this microbatch mean by the actual window once.
                balance = sum(mean_probability * (depth * frequency))
                self._add_loss("load_balance", cfg.mor_balance_weight * balance)
            else:
                self.routing_counts.add_(counts)
            if cfg.mor_z_loss_weight:
                z_loss = logits[self.valid].logsumexp(-1).square().mean()
                self._add_loss("router_z_loss", cfg.mor_z_loss_weight * z_loss)
        return self._head(self._boundaries(h, pos, pre=False))
