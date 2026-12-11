"""Backbone execution adapters for controlled-backbone literature ports.

Adapters are plain Python objects, not nn.Modules. Parameters remain registered
only under base_model/extra, preserving checkpoint keys and optimizer ordering.
Native hybrid state/cache and compaction limitations are documented in README.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F


def _initialize_backbone(owner):
    self = owner
    base, c = self.base_model, self.base_model.config
    self.backbone_type = getattr(c, "model_type", None)
    if self.backbone_type not in {"llama", "lfm2", "qwen3_5_text"} or not hasattr(base, "model"):
        raise ValueError(f"{self.method} port supports Llama, LFM2 and Qwen3.5 text backbones; "
                         f"got {self.backbone_type}. Load Qwen3.5 via AutoModelForCausalLM, not its vision model.")
    if self.model_layer_path not in (None, "model.layers"):
        raise ValueError("These baseline ports require model.layers")
    if getattr(c, "pretraining_tp", 1) != 1:
        raise ValueError("Reference baseline attention requires pretraining_tp=1")
    if c._attn_implementation not in {"eager", "sdpa"}:
        raise ValueError("Backbone adapters require --attn-implementation sdpa or eager for explicit causal masks")
    self.width = int(c.hidden_size)
    self.heads, self.kv_heads = int(c.num_attention_heads), int(c.num_key_value_heads)
    self.head_dim = int(getattr(c, "head_dim", None) or self.width // self.heads)
    self.original_layer_ids = list(range(self.reference_layers))
    self.n_layers = len(base.model.layers)

class BackboneAdapter:
    input_norm_attr = "input_layernorm"
    output_norm_attr = "post_attention_layernorm"
    mlp_attr = "mlp"
    final_norm_attr = "norm"

    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        # __dict__ avoids recursion during deepcopy before owner is installed.
        owner = self.__dict__.get("owner")
        if owner is None:
            raise AttributeError(name)
        return getattr(owner, name)

    def block(self, i, x, valid, pos, key_weight=None, modulation=None, *, return_residuals=False):
        layer = self.base_model.model.layers[i]
        def body(x):
            return self.execute_block(layer, x, valid, pos, key_weight, modulation, return_residuals)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(body, x, use_reentrant=False)
        return body(x)

    def final_norm(self, h):
        return getattr(self.base_model.model, self.final_norm_attr)(h)

    def fp32_rotary_pair(self, q, k, cos, sin):
        """Source multiply/add precision, retaining native trig values/layout.

        Source BF16 conversion rounds cached sin/cos too; promote the returned
        native values, apply the rotation in FP32, then cast Q/K back once.
        Partial rotary dimensions are retained for Qwen3.5.
        """
        cos, sin = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
        width = cos.shape[-1]
        def apply(x):
            part = x[..., :width].float()
            lo, hi = part.chunk(2, dim=-1)
            rotated = part * cos + torch.cat((-hi, lo), dim=-1) * sin
            return torch.cat((rotated.to(x.dtype), x[..., width:]), dim=-1)
        return apply(q), apply(k)

    def planner_value_width(self):
        return self.base_model.model.layers[0].self_attn.v_proj.out_features

    def planner_values(self, h):
        first = self.base_model.model.layers[0]
        return first.self_attn.v_proj(getattr(first, self.input_norm_attr)(h))


class LlamaBackboneAdapter(BackboneAdapter):
    def execute_block(self, layer, x, valid, pos, key_weight, modulation, return_residuals=False):
        b, t, _ = x.shape
        residual = x
        y = layer.input_layernorm(x)
        if modulation is not None:
            ga, gm, sa, sm = modulation
            y = y * (1 + sa)
        att = layer.self_attn
        q = att.q_proj(y).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = att.k_proj(y).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = att.v_proj(y).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.base_model.model.rotary_emb(y, pos)
        def rotate(a):
            lo, hi = a.chunk(2, dim=-1)
            return torch.cat((-hi, lo), dim=-1)
        if getattr(self, "fp32_rotary", False):
            q, k = self.fp32_rotary_pair(q, k, cos, sin)
        else:
            q = q * cos.unsqueeze(1) + rotate(q) * sin.unsqueeze(1)
            k = k * cos.unsqueeze(1) + rotate(k) * sin.unsqueeze(1)
        repeat = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        # Expanded latent positions are causal in interleaved order, even
        # though their RoPE token positions are deliberately repeated.
        order = torch.arange(t, device=x.device)
        allowed = (order[:, None] >= order[None, :])[None, None] & valid[:, None, None, :]
        # A safe self edge prevents all-masked softmax rows at left padding.
        # Valid queries still cannot read padding; invalid attention is discarded.
        allowed = allowed | ((~valid)[:, None, :, None]
                             & torch.eye(t, dtype=torch.bool, device=x.device)[None, None])
        bias = torch.zeros((b, 1, t, t), device=x.device, dtype=x.dtype)
        bias = bias.masked_fill(~allowed, float("-inf"))
        if key_weight is not None:
            bias = bias + key_weight.float().clamp_min(1e-30).log().to(x.dtype)[:, None, None, :]
        meter = getattr(self, "_comparison_meter", None)
        if meter is not None:
            meter.attention(b, t, t, self.heads, self.head_dim)
        dropout = float(getattr(att, "attention_dropout", 0.0)) if self.training else 0.0
        if self.base_model.config._attn_implementation == "eager":
            scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5 + bias
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = F.dropout(weights, p=dropout, training=self.training) @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                                dropout_p=dropout, scale=self.head_dim ** -0.5)
        out = att.o_proj(out.transpose(1, 2).contiguous().view(b, t, self.heads * self.head_dim))
        out = out.masked_fill(~valid.unsqueeze(-1), 0)
        attn_residual = out if modulation is None else ga * out
        x = residual + attn_residual
        y = layer.post_attention_layernorm(x)
        if modulation is not None:
            y = y * (1 + sm)
        out = layer.mlp(y)
        mlp_residual = out if modulation is None else gm * out
        # X-MoD gates the original branches. Recovering them as block(x)-x
        # loses small updates through residual-addition rounding, notably BF16.
        return (attn_residual, mlp_residual) if return_residuals else x + mlp_residual


class _HybridBackboneAdapter(BackboneAdapter):
    def attention_with_fp32_rotary(self, att, y, position_embeddings, bias):
        """Keep each hybrid's Q/K norms, output gate and projection semantics."""
        b, t, _ = y.shape
        shape = (b, t, -1, self.head_dim)
        if self.backbone_type == "lfm2":
            q = att.q_layernorm(att.q_proj(y).view(shape)).transpose(1, 2)
            k = att.k_layernorm(att.k_proj(y).view(shape)).transpose(1, 2)
            gate = None
        else:
            q, gate = att.q_proj(y).view(b, t, -1, 2 * self.head_dim).chunk(2, dim=-1)
            gate = gate.reshape(b, t, -1)
            q = att.q_norm(q.reshape(shape)).transpose(1, 2)
            k = att.k_norm(att.k_proj(y).view(shape)).transpose(1, 2)
        v = att.v_proj(y).view(shape).transpose(1, 2)
        q, k = self.fp32_rotary_pair(q, k, *position_embeddings)
        repeat = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        dropout = float(getattr(att, "attention_dropout", 0.0)) if self.training else 0.0
        if self.base_model.config._attn_implementation == "eager":
            scores = (q @ k.transpose(-2, -1)) * att.scaling + bias
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = F.dropout(weights, p=dropout, training=self.training) @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                                dropout_p=dropout, scale=att.scaling)
        meter = getattr(self, "_comparison_meter", None)
        if meter is not None:
            meter.attention(b, t, t, q.shape[1], self.head_dim)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        if gate is not None:
            out = out * gate.sigmoid()
        return att.out_proj(out) if self.backbone_type == "lfm2" else att.o_proj(out)

    def execute_block(self, layer, x, valid, pos, key_weight, modulation, return_residuals=False):
        """Native LFM2/Qwen3.5 mixers with method-specific residual modulation.

        Ponder survival key weights apply to softmax attention only. Native
        convolution/DeltaNet memory remains unweighted; this hybrid extension
        is explicitly distinguished from the all-attention paper method.
        """
        norm1 = getattr(layer, self.input_norm_attr)
        norm2 = getattr(layer, self.output_norm_attr)
        mlp = getattr(layer, self.mlp_attr)
        residual = x
        y = norm1(x)
        if modulation is not None:
            ga, gm, sa, sm = modulation
            y = y * (1 + sa)
        if hasattr(layer, "self_attn"):
            t = x.shape[1]
            order = torch.arange(t, device=x.device)
            allowed = (order[:, None] >= order[None, :])[None, None] & valid[:, None, None, :]
            # Eager softmax over an all-masked left-padding query yields NaNs.
            # Give only invalid queries a self edge, then discard their output.
            # Valid queries still cannot attend to padding.
            allowed = allowed | ((~valid)[:, None, :, None]
                                 & torch.eye(t, dtype=torch.bool, device=x.device)[None, None])
            bias = x.new_zeros((x.shape[0], 1, t, t)).masked_fill(~allowed, float("-inf"))
            if key_weight is not None:
                bias = bias + key_weight.float().clamp_min(1e-30).log().to(x.dtype)[:, None, None, :]
            position_embeddings = self.base_model.model.rotary_emb(y, pos)
            if getattr(self, "fp32_rotary", False):
                out = self.attention_with_fp32_rotary(layer.self_attn, y, position_embeddings, bias)
            else:
                out, _ = layer.self_attn(hidden_states=y, position_embeddings=position_embeddings,
                                        attention_mask=bias, past_key_values=None)
            out = out.masked_fill(~valid.unsqueeze(-1), 0)
        else:
            out = self.recurrent_mixer(layer, y, valid)
        attn_residual = out if modulation is None else ga * out
        x = residual + attn_residual
        y = norm2(x)
        if modulation is not None:
            y = y * (1 + sm)
        out = mlp(y)
        mlp_residual = out if modulation is None else gm * out
        return (attn_residual, mlp_residual) if return_residuals else x + mlp_residual


class LFM2BackboneAdapter(_HybridBackboneAdapter):
    input_norm_attr = "operator_norm"
    output_norm_attr = "ffn_norm"
    mlp_attr = "feed_forward"
    final_norm_attr = "embedding_norm"

    def recurrent_mixer(self, layer, y, valid):
        return layer.conv(hidden_states=y, attention_mask=valid, past_key_values=None)

    def planner_value_width(self):
        first = self.base_model.model.layers[0]
        return super().planner_value_width() if hasattr(first, "self_attn") else self.width

    def planner_values(self, h):
        first = self.base_model.model.layers[0]
        if hasattr(first, "self_attn"):
            return super().planner_values(h)
        return first.conv.in_proj(first.operator_norm(h)).chunk(3, dim=-1)[2]


class Qwen35BackboneAdapter(_HybridBackboneAdapter):
    def recurrent_mixer(self, layer, y, valid):
        return layer.linear_attn(hidden_states=y, attention_mask=valid, cache_params=None)

    def planner_value_width(self):
        first = self.base_model.model.layers[0]
        return super().planner_value_width() if hasattr(first, "self_attn") else first.linear_attn.value_dim

    def planner_values(self, h):
        first = self.base_model.model.layers[0]
        if hasattr(first, "self_attn"):
            return super().planner_values(h)
        return first.linear_attn.in_proj_qkv(first.input_layernorm(h))[..., -first.linear_attn.value_dim:]


BACKBONE_ADAPTERS = {"llama": LlamaBackboneAdapter, "lfm2": LFM2BackboneAdapter,
                     "qwen3_5_text": Qwen35BackboneAdapter}


def make_backbone_adapter(owner):
    _initialize_backbone(owner)
    return BACKBONE_ADAPTERS[owner.backbone_type](owner)
