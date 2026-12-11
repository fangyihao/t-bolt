"""X-MoD routing aligned to the attached source archive (SHA256 cfc2c9cf...).

The backbone, padding protocol and optimizer recipe are shared with the other
comparisons. Evaluation keeps a causal threshold instead of the source's
batch-global maximum fallback. See README_experiments.md for exact scope.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .xmod_config import XMoDConfig
from .model_common import DepthCausalLM


class XMoDRouterNorm(nn.Module):
    """Source RMS normalization with FP32 statistics/gamma and native output."""
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width, dtype=torch.float32))

    def _apply(self, fn, recurse=True):
        def preserve_master(tensor):
            converted = fn(tensor)
            if converted.is_floating_point() and converted.dtype != torch.float32:
                # Preserve values, not merely the dtype after a lossy BF16 cast.
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted
        return nn.Module._apply(self, preserve_master, recurse=recurse)

    def forward(self, h):
        full = h.float()
        normalized = full * torch.rsqrt((full * full).mean(-1, keepdim=True) + 1e-6)
        return (self.gamma * normalized).to(h.dtype)


class XMoDBackboneNorm(nn.Module):
    """FP32 RMS arithmetic/gamma with the loaded backbone's parameterization.

    Keep `weight` checkpoint keys, epsilon and Qwen's zero-centered weight.
    Reusing the Parameter also preserves tying and optimizer ownership.
    """
    _apply = XMoDRouterNorm._apply

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.weight.data = self.weight.data.float()
        self.eps = getattr(original, "variance_epsilon", getattr(original, "eps", 1e-6))
        self.zero_centered = type(original).__name__ == "Qwen3_5RMSNorm"

    def forward(self, x):
        full = x.float()
        normalized = full * torch.rsqrt((full * full).mean(-1, keepdim=True) + self.eps)
        gamma = 1.0 + self.weight if self.zero_centered else self.weight
        return (gamma * normalized).to(x.dtype)


def _source_backbone_norms(module):
    for name, child in list(module.named_children()):
        if type(child).__name__ in {"LlamaRMSNorm", "Lfm2RMSNorm", "Qwen3_5RMSNorm"}:
            setattr(module, name, XMoDBackboneNorm(child))
        else:
            _source_backbone_norms(child)


class XMoDForCausalLM(DepthCausalLM):
    """Dense anchors, normalized scalar gates and within-span token balancing."""
    method_name = "xmod"

    def __init__(self, base, cfg: XMoDConfig, model_layer_path=None):
        super().__init__(base, cfg, model_layer_path)
        self.fp32_rotary = cfg.xmod_precision == "source"
        if self.fp32_rotary:
            _source_backbone_norms(base)
        self._init_backbone()
        if cfg.xmod_layer_types is None:
            self.sparse_ids = [i for i in range(self.n_layers) if i < self.n_layers - 1
                               and i >= cfg.dense_prefix
                               and (i-cfg.dense_prefix) % (cfg.sparse_span+1) < cfg.sparse_span]
        else:
            if len(cfg.xmod_layer_types) != self.n_layers:
                raise ValueError("xmod_layer_types must contain one entry per loaded backbone layer")
            self.sparse_ids = [i for i, kind in enumerate(cfg.xmod_layer_types) if kind == "sparse"]
        if not self.sparse_ids:
            raise ValueError("Configuration contains no sparse layers; reduce dense_prefix or set xmod_layer_types")
        self.training_capacity = cfg.capacity
        if cfg.xmod_training_active_fraction is not None:
            # Resolve a static native top-k capacity from the actual layout.
            # This does not change threshold-based inference or fit a router.
            sparse = len(self.sparse_ids)
            dense = self.n_layers - sparse
            self.training_capacity = (cfg.xmod_training_active_fraction * self.n_layers - dense) / sparse
            if not 0 < self.training_capacity <= 1:
                raise ValueError("X-MoD training active fraction must exceed the dense-layer floor and be <=1; change the layout")
        self.extra["routers"] = nn.ModuleDict({str(i): nn.Linear(self.width, 1, bias=True) for i in self.sparse_ids})
        self.extra["router_norms"] = nn.ModuleDict({str(i): XMoDRouterNorm(self.width) for i in self.sparse_ids})
        self.extra["scales"] = nn.ParameterDict({str(i): nn.Parameter(torch.ones(1)) for i in self.sparse_ids})
        for router in self.extra["routers"].values():
            nn.init.normal_(router.weight, mean=0.0, std=cfg.xmod_router_init_std)
            # Full upstream Decoder initialization overwrites the standalone
            # SparseLayer's +2 constructor bias with zero.
            nn.init.zeros_(router.bias)
        self._place_extra()

    def router_parameters(self):
        # Upstream gate matrices go to Muon, with biases/norms/scales in AdamW.
        # The common optimizer performs that dimensional split on this group.
        return iter(())

    def backbone_parameters(self):
        return self.parameters()

    def _route(self, logits, balance):
        # No zero-counter subtraction on the first sparse layer: source scores
        # stay native there, then FP32 counters promote subsequent logits.
        adjusted = logits if balance is None else logits - self.depth_config.balance_strength * balance
        return adjusted, adjusted.sigmoid()

    def _training_mask(self, scores):
        active = torch.zeros_like(self.valid)
        if self.valid.all():
            k = math.floor(scores.shape[1] * self.training_capacity)
            indices = torch.topk(scores, k, dim=1, sorted=False).indices
            return active.scatter_(1, indices, True)
        for row in range(scores.shape[0]):
            indices = self.valid[row].nonzero(as_tuple=True)[0]
            k = math.floor(indices.numel() * self.training_capacity)
            chosen = torch.topk(scores[row, indices], k, sorted=False).indices
            active[row, indices[chosen]] = True
        return active

    def _sparse_residuals(self, i, selected):
        # Upstream regenerates RoPE over the compacted sequence, not the
        # original token positions. The loaded backbone's RoPE convention stays.
        pos = torch.arange(selected.shape[1], device=selected.device).expand(selected.shape[0], -1)
        valid = torch.ones_like(pos, dtype=torch.bool)
        return self.backbone.block(i, selected, valid, pos, return_residuals=True)

    def _sparse_block(self, i, h, active, scores):
        residual = torch.zeros_like(h)
        counts = active.sum(-1)
        scale = self.extra["scales"][str(i)]
        if self.training and (counts == counts[0]).all():
            # Match source batched training for packed/equal-capacity rows.
            k = int(counts[0])
            if k:
                selected = h[active].reshape(h.shape[0], k, h.shape[-1])
                attn, mlp = self._sparse_residuals(i, selected)
                delta = (attn + mlp) * scores[active].reshape(h.shape[0], k, 1) * scale
                residual[active] = delta.reshape(-1, h.shape[-1]).to(h.dtype)
        else:
            # Source evaluation is per row. Variable padded training lengths
            # use the same path so padding never consumes token capacity.
            for row in range(h.shape[0]):
                indices = active[row].nonzero(as_tuple=True)[0]
                if indices.numel():
                    selected = h[row:row+1, indices]
                    attn, mlp = self._sparse_residuals(i, selected)
                    delta = (attn + mlp) * scores[row:row+1, indices, None] * scale
                    residual[row, indices] = delta[0].to(h.dtype)
        return h + residual

    def _forward_logits(self, h, pos, labels):
        self.components["routing/xmod_training_capacity"] = h.new_tensor(self.training_capacity, dtype=torch.float32)
        balance = None
        losses = []
        agreements = []
        for i in range(self.n_layers):
            if i not in self.sparse_ids:
                h = self._block(i, h, self.valid, pos)
                self._record([i], self.valid)
                balance = None
                continue
            key = str(i)
            logits = self.extra["routers"][key](self.extra["router_norms"][key](h)).squeeze(-1)
            adjusted, scores = self._route(logits, balance)
            active = self._training_mask(scores) if self.training else ((scores >= 0.5) & self.valid)
            if self.training:
                losses.append(F.binary_cross_entropy_with_logits(
                    adjusted[self.valid], active[self.valid].to(adjusted.dtype), reduction="sum") / self.valid.sum())
                # Record once per forward, outside checkpointed attention/MLP.
                # These detached diagnostics never feed the routing decision.
                agreement = ((scores.detach() >= 0.5) == active)[self.valid].float().mean()
                agreements.append(agreement)
                self.components[f"routing/layer_{i}/router_accuracy"] = agreement
            h = self._sparse_block(i, h, active, scores)
            self._record([i], active, scores)
            current = active.detach().float()
            balance = current if balance is None else balance + current
        if losses:
            # Upstream injects 40*lambda/GA per layer. The shared trainer divides
            # total loss once per accumulation window; do not divide by GA here
            # or average over sparse layers. Explicit loss supports CPU and AMP.
            self._add_loss("routing_bce", 40 * self.depth_config.routing_aux_weight * sum(losses))
            self.components["routing/router_accuracy"] = torch.stack(agreements).mean()
        return self._head(h)
