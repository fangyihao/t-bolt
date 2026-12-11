"""T-LoopFormer routing on the common backbone; reference commit 9d7c689.

The dynamic source supplies routing/modulation; its separate static launcher
supplies the discrete shortcut objective. Hard routing is the default; optional
active-path STE is an ablation. See README_experiments.md for remaining limits.
"""
import math
import random
from itertools import chain
import torch
from torch import nn
from torch.nn import functional as F
from .tloopformer_config import TLoopFormerConfig
from .model_common import DepthCausalLM
from .model_outputs import causal_ce


class TimeEmbedding(nn.Module):
    """Source sinusoidal features, regenerated in FP32 even with BF16 weights."""
    def __init__(self, width, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.net = nn.Sequential(nn.Linear(frequency_embedding_size, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        half = self.frequency_embedding_size // 2
        # Match source CPU frequency construction before transferring to device.
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        phase = t.float().unsqueeze(-1) * frequencies
        features = torch.cat((phase.cos(), phase.sin()), dim=-1)
        if self.frequency_embedding_size % 2:
            features = torch.cat((features, torch.zeros_like(features[..., :1])), dim=-1)
        return self.net(features.to(self.net[0].weight.dtype))


def sample_short_trajectory(depth):
    """Upstream's discrete 1/depth grid and Python RNG sampling order."""
    if depth < 2:
        raise ValueError("A shortcut requires depth >= 2")
    allowed = [i / depth for i in range(1, depth + 1)]
    length = random.randint(1, depth - 1)
    remaining, remaining_steps = 1.0, length
    schedule = []
    for _ in range(length - 1):
        cap = remaining - (remaining_steps - 1) * allowed[0]
        step = random.choice([s for s in allowed if s <= cap + 1e-12])
        schedule.append(step)
        remaining -= step
        remaining_steps -= 1
    return schedule + [remaining]


class TLoopFormerForCausalLM(DepthCausalLM):
    """Dynamic rerouting, shared time modulation and hidden-state consistency."""
    method_name = "tloopformer"
    include_eval_auxiliary_loss = True

    def __init__(self, base, cfg: TLoopFormerConfig, model_layer_path=None):
        super().__init__(base, cfg, model_layer_path)
        self._init_recurrent()
        if cfg.tloop_routing != "none":
            outputs = cfg.max_executions if cfg.tloop_routing == "token_choice" else 1
            if cfg.tloop_router_type == "linear":
                self.extra["router"] = nn.Linear(self.width, outputs, bias=cfg.tloop_routing == "token_choice")
            else:
                if self.width < 4:
                    raise ValueError("T-LoopFormer MLP router requires hidden_size >= 4")
                self.extra["router"] = nn.Sequential(nn.Linear(self.width, self.width // 4),
                                                     nn.ReLU(), nn.Linear(self.width // 4, outputs))
        self.extra["time"] = TimeEmbedding(self.width)
        self.extra["delta"] = TimeEmbedding(self.width)
        self.extra["modulations"] = nn.ModuleDict({str(i): nn.Sequential(nn.SiLU(), nn.Linear(self.width, 4 * self.width))
                                                    for i in self.core})
        # Retain the source random draws, including for the optional source
        # initialization. Continual pretraining overrides only the new heads below.
        for module in self.extra.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if self.modulation_initialization == "pretrained_identity":
            # The adapter uses (gate_attn, gate_mlp, scale_attn, scale_mlp).
            # Unit gates and zero scales recover each retained native block;
            # source scratch initialization instead nearly suppresses its residuals.
            for modulation in self.extra["modulations"].values():
                projection = modulation[-1]
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
                with torch.no_grad():
                    projection.bias[:2 * self.width].fill_(1.)
        self._place_extra()

    @property
    def modulation_initialization(self):
        mode = self.depth_config.tloop_modulation_init
        if mode == "auto":
            return ("pretrained_identity" if self.depth_config.initialization == "pretrained"
                    else "source")
        return mode

    @property
    def requires_prefix_scoring(self):
        return self.depth_config.tloop_routing == "expert_choice"

    def router_parameters(self):
        return self.extra["router"].parameters() if "router" in self.extra else iter(())

    def backbone_parameters(self):
        return chain(self.base_model.parameters(), self.extra["time"].parameters(),
                     self.extra["delta"].parameters(), self.extra["modulations"].parameters())

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if "steps" in kwargs:
            raise ValueError("T-LoopFormer uses configured max_executions and sampled training shortcuts; "
                             "the upstream steps keyword is not supported by this comparison interface")
        return super().forward(input_ids, attention_mask, labels, **kwargs)

    def _control_dtype(self, tensor):
        if self.depth_config.tloop_control_precision == "float32" and tensor.dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        return tensor.dtype

    def _route(self, h, active, step, auxiliary=None):
        cfg = self.depth_config
        auxiliary = h.sum() * 0 if auxiliary is None else auxiliary
        if cfg.tloop_routing == "none":
            return active.clone(), active.to(h.dtype), auxiliary
        masks, scores = [], []
        # Route only still-active tokens, independently for each sequence, as
        # in the source's gathered roster. Padding never enters the population.
        for b in range(h.shape[0]):
            indices = active[b].nonzero(as_tuple=True)[0]
            mask = torch.zeros_like(active[b])
            score = h.new_zeros(active.shape[1], dtype=self._control_dtype(h))
            if indices.numel():
                logits = self.extra["router"](h[b:b+1, indices])
                if cfg.tloop_routing == "token_choice":
                    # CUDA AMP promotes source softmax to FP32. Make that
                    # control precision explicit even with native BF16 weights.
                    # Native mode retains the source tensor/autocast policy.
                    probabilities = (logits.softmax(-1, dtype=self._control_dtype(logits))
                                     if cfg.tloop_control_precision == "float32" else logits.softmax(-1))
                    soft = probabilities[..., step+1:].sum(-1).squeeze(0)
                    selected = soft > 0.5
                else:
                    soft = logits.sigmoid().squeeze(0).squeeze(-1)
                    # Upstream kthvalue(k=0) fails for short active rosters.
                    # Clamp only that undefined case so one-token prefixes work.
                    k = max(1, int(cfg.tloop_router_beta * indices.numel()))
                    threshold = torch.kthvalue(soft, k).values
                    selected = soft >= threshold
                    hard = selected.float()
                    consistency = hard.diff().abs().mean() if indices.numel() > 1 else hard.sum() * 0
                    rate = hard.mean()
                    auxiliary = auxiliary + cfg.tloop_router_aux_weight * (
                        consistency + F.relu(0.1-rate) + F.relu(rate-0.9))
                mask = mask.index_copy(0, indices, selected)
                score = score.index_copy(0, indices, soft.to(score.dtype))
            masks.append(mask)
            scores.append(score)
        return torch.stack(masks), torch.stack(scores), auxiliary

    def _tloop_trajectory(self, origin, pos, schedule):
        cfg = self.depth_config
        h = origin
        active = self.valid.clone()
        # Preserve FP32 clock/increments before sinusoidal features, not merely
        # during feature construction. FP64 diagnostic models remain FP64.
        time = origin.new_zeros(origin.shape[0], dtype=self._control_dtype(origin))
        auxiliary = origin.sum() * 0
        for step, increment in enumerate(schedule):
            delta = torch.ones_like(time) * increment
            condition = self.extra["time"](time) + self.extra["delta"](delta)
            time = time + increment
            # Carry the running sum into the next row/loop to match upstream's
            # sequential sum(aux_losses), without regrouping terms by loop.
            selected, soft, auxiliary = self._route(h, active, step, auxiliary)
            new = h
            for i in self.core:
                # The source evaluates modulation only for a row with kept
                # tokens. Preserve that GEMM shape and executed-work population.
                rows = [self.extra["modulations"][str(i)](condition[b:b+1])
                        if selected[b].any() else condition.new_zeros((1, 4 * h.shape[-1]))
                        for b in range(h.shape[0])]
                vectors = torch.cat(rows, dim=0).chunk(4, dim=-1)
                modulation = tuple(v[:, None, :].expand_as(h) for v in vectors)
                new = self._compact(i, new, selected, pos, modulation=modulation)
            if self.training and cfg.tloop_routing != "none" and cfg.tloop_router_gradient == "straight_through":
                # Exact hard forward; surrogate gradient through executed core
                # deltas only. Rejected tokens require no extra decoder work.
                correction = (soft - soft.detach())[..., None] * (new - h).detach()
                h = new + correction.to(h.dtype)
            else:
                h = new
            self._record(self.core, selected, soft)
            active = selected
        return h, auxiliary

    def _trajectory_output(self, origin, pos, schedule):
        hidden, auxiliary = self._tloop_trajectory(origin, pos, schedule)
        hidden = self._final_norm(self._boundaries(hidden, pos, pre=False))
        return hidden, self.base_model.lm_head(hidden), auxiliary

    def _forward_logits(self, h, pos, labels):
        cfg = self.depth_config
        origin = self._boundaries(h, pos)
        depth = cfg.max_executions
        shortcut = sample_short_trajectory(depth) if self.training and depth > 1 else None
        full, logits, route_aux = self._trajectory_output(origin, pos, [1/depth] * depth)
        if cfg.tloop_routing == "expert_choice":
            self._add_loss("router_aux", route_aux)
        if shortcut is not None:
            primary = (self.logical.clone(), self.expected.clone(), self.visited.clone())
            short, short_logits, short_aux = self._trajectory_output(origin, pos, shortcut)
            self.logical, self.expected, self.visited = primary
            self._add_loss("shortcut_ce", cfg.shortcut_weight * self._task_loss(short_logits, labels))
            if cfg.tloop_routing == "expert_choice":
                self._add_loss("shortcut_router_aux", cfg.shortcut_weight * short_aux)
            alignment = F.mse_loss(short[self.valid].float(), full.detach()[self.valid].float())
            self._add_loss("shortcut_alignment", cfg.alignment_weight * alignment)
        return logits
