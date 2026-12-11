"""BUDDY mechanisms on a shared backbone; exact paper limits are in the README.

Token-wise MLP precedes mean pooling over prompt-only features by default.
Causal routing is an explicit per-token ablation. Attention zero-fills skipped
K/V history but restores hypothetical own-K/V for skipped STE candidates.
Eval batches active requests/queries; persistent evaluation caches require an
all-attention backbone.
Hybrid mixers retain native history, an explicit controlled-backbone adaptation.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .buddy_config import BUDDYConfig
from .model_common import DepthCausalLM


@dataclass
class BUDDYCache:
    """Caller-owned inference state, separate for each independent request batch."""

    owner: int
    valid: torch.Tensor
    layers: dict = field(default_factory=dict)
    score_sum: torch.Tensor | None = None
    predictor_sum: torch.Tensor | None = None


def normalize_buddy_prior(values, kind, normalization="rank_zscore"):
    """Appendix B rank pipeline then Eq.2 population z-score; average tied ranks.

    The paper does not uniquely specify ties or the composition of its two
    normalizations. Constant profiles contribute zero rather than arbitrary ranks.
    """
    if normalization not in {"rank_zscore", "rank_cdf"}:
        raise ValueError("normalization must be rank_zscore or rank_cdf")
    x = torch.as_tensor(values, dtype=torch.float64, device="cpu")
    if x.ndim != 1 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Expected a finite nonempty layer importance vector")
    if kind not in {"taylor", "ppl", "cosine"}:
        raise ValueError("Prior kind must be taylor, ppl or cosine")
    x = x.clamp_min(0)
    if bool((x == x[0]).all()):
        return torch.zeros_like(x).tolist()
    if kind != "cosine":
        x = x.log1p()
    q = torch.quantile(x, x.new_tensor([0.25, 0.5, 0.75]))
    z = (x - q[1]) / (q[2] - q[0] + 1e-8)
    ranks = (z[:, None] > z[None, :]).sum(-1).double()
    ranks += ((z[:, None] == z[None, :]).sum(-1) - 1).double() / 2
    u = (1 + ranks) / (x.numel() + 1)
    return (u if normalization == "rank_cdf" else (u-u.mean())/(u.std(unbiased=False)+1e-8)).tolist()


class BUDDYForCausalLM(DepthCausalLM):
    method_name = "buddy"

    @classmethod
    def prepare_training_config(cls, config, *, model_name, seed, artifacts):
        """Embed prior/parent provenance and return optional router-stage weights."""
        if (config.buddy_routing == "request" or config.buddy_train_stage == "predictor") and config.conditioning_tokens < 1:
            raise ValueError("BUDDY request/GRPO training needs --conditioning-tokens; use the same value for all compared methods")
        prior_file = artifacts.get("buddy_prior_file")
        parent_file = artifacts.get("buddy_router_checkpoint")
        if prior_file:
            if config.buddy_prior:
                raise ValueError("Supply buddy_prior in method options OR --buddy-prior-file")
            prior_bytes = Path(prior_file).read_bytes()
            prior = json.loads(prior_bytes)
            if (prior.get("format") != "buddy-prior-v2"
                    or prior.get("base_model") != model_name
                    or prior.get("initialization") != config.initialization
                    or prior.get("initialization_recipe") != config.initialization_recipe
                    or prior.get("initialization_std") != config.initialization_std
                    or prior.get("feature_layer") != config.buddy_feature_layer
                    or (config.initialization == "random" and prior.get("seed") != seed)):
                raise ValueError("BUDDY prior does not match this backbone/initialization/seed")
            if prior.get("data_partition") != artifacts.get("data_partition"):
                raise ValueError("BUDDY prior uses a different document partition; recalibrate with the training fraction/seed")
            config.buddy_prior = tuple(prior["normalized_scores"])
            config.buddy_prior_metadata = json.dumps(
                {**prior, "artifact_sha256": hashlib.sha256(prior_bytes).hexdigest()},
                sort_keys=True,
            )
            config.validate()
        if parent_file:
            if config.buddy_train_stage != "predictor":
                raise ValueError("--buddy-router-checkpoint requires BUDDY predictor training")
            from .config_registry import read_model_config

            parent = torch.load(parent_file, map_location="cpu", weights_only=False, mmap=True)
            source_cfg = read_model_config(parent)
            if source_cfg.method != "buddy" or source_cfg.buddy_train_stage != "router" or "model" not in parent:
                raise ValueError("Expected an exported BUDDY router-stage checkpoint")
            mutable = {
                "buddy_train_stage", "buddy_predict_budget", "buddy_grpo_samples",
                "buddy_grpo_performance_weight", "buddy_grpo_cost_weight",
                "buddy_grpo_entropy_weight", "buddy_stage_metadata", "comparison_category",
                "comparison_compute_target", "comparison_active_parameter_target",
            }
            source_options, target_options = asdict(source_cfg), asdict(config)
            if (any(source_options[k] != target_options[k] for k in source_options if k not in mutable)
                    or parent.get("extra", {}).get("base_model") != model_name):
                raise ValueError("Predictor training must preserve its parent backbone/router configuration")
            digest = hashlib.sha256()
            with open(parent_file, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            config.buddy_stage_metadata = json.dumps({
                "parent_checkpoint_sha256": digest.hexdigest(),
                "parent_step": parent["step"],
                "parent_training_totals": parent.get("extra", {}).get("comparison_totals", {}),
            }, sort_keys=True)
            return parent["model"]
        if config.buddy_train_stage == "predictor":
            raise ValueError("Predictor training requires --buddy-router-checkpoint (also retain it for resume)")
        return None

    @staticmethod
    def prior_calibration_config(*, initialization, initialization_recipe, initialization_std, feature_layer):
        """Dense calibration configuration independent of CLI/data-loading code."""
        return BUDDYConfig(
            initialization=initialization, initialization_std=initialization_std,
            initialization_recipe=initialization_recipe,
            buddy_feature_layer=feature_layer, buddy_budget=1.,
            buddy_training_budgets=(1.,), buddy_predictor_budgets=(1.,),
        )

    def calibrate_prior_artifact(self, batches, kind="taylor", *, scope="all",
                                 normalization="rank_zscore", taylor_aggregation="mean_absolute",
                                 include_norms=True, base_model, seed, source_sha256=None,
                                 datasets=None, max_length, dtype, attn_implementation, work=None):
        """Calibrate and serialize prior provenance; callers own data and work meters."""
        digest = hashlib.sha256()

        def measured_batches():
            for batch in batches:
                digest.update(json.dumps(batch["input_ids"].cpu().tolist(), separators=(",", ":")).encode())
                digest.update(json.dumps(batch["next_token_labels"].cpu().tolist(), separators=(",", ":")).encode())
                yield batch

        result = self.estimate_prior(
            measured_batches(), kind, scope=scope, normalization=normalization,
            taylor_aggregation=taylor_aggregation, include_norms=include_norms,
        )
        cfg = self.depth_config
        result.update(
            format="buddy-prior-v2", base_model=base_model, num_layers=self.n_layers,
            feature_layer=cfg.buddy_feature_layer, initialization=cfg.initialization,
            initialization_std=cfg.initialization_std, seed=seed,
            initialization_recipe=cfg.initialization_recipe,
            calibration_sha256=source_sha256, datasets=datasets,
            input_ids_sha256=digest.hexdigest(), max_length=max_length, dtype=dtype,
            attn_implementation=attn_implementation, work={} if work is None else work,
            extra_calibration=True,
        )
        return result

    def calibration_metadata(self):
        metadata = self.depth_config.buddy_prior_metadata
        return json.loads(metadata) if metadata else None

    @property
    def uses_request_history(self):
        return self.depth_config.buddy_routing == "request"

    def forward_for_scoring(self, input_ids, attention_mask):
        return self(input_ids=input_ids, attention_mask=attention_mask)

    def capture_scoring_state(self):
        return self.last_route.detach().clone() if self.uses_request_history else None

    def score_with_history(self, input_ids, attention_mask, *, start, last_only,
                           state, forward):
        """Replay the prompt and preserve old routes while rerouting each new token.

        The supplied forward callable returns logits and can collect work metrics.
        State is caller-owned and never installed permanently on the model.
        """
        rows = []
        for b in range(input_ids.shape[0]):
            if not attention_mask[b].bool().all():
                raise ValueError("Request scoring expects unpadded examples")
            indices = [input_ids.shape[1] - 1] if last_only else range(start, input_ids.shape[1])
            logits = []
            try:
                if state is not None and (input_ids.shape[0] != 1 or not last_only or state.shape[1] != input_ids.shape[1] - 1):
                    raise ValueError("Route history requires one request extended by one token")
                self._route_history = state
                for j in indices:
                    logits.append(forward(input_ids[b:b+1, :j+1], attention_mask[b:b+1, :j+1])[:, -1:])
                    self._route_history = self.capture_scoring_state()
            finally:
                self._route_history = None
            rows.append(torch.cat(logits, 1))
        return torch.cat(rows, 0)

    @property
    def requires_prefix_scoring(self):
        return self.depth_config.buddy_routing == "request"

    def __init__(self, base, cfg: BUDDYConfig, model_layer_path=None):
        super().__init__(base, cfg, model_layer_path)
        self._init_backbone()
        if self.n_layers < 3:
            raise ValueError("BUDDY requires at least three decoder layers")
        self.feature_layer = cfg.buddy_feature_layer
        if self.feature_layer >= self.n_layers - 2:
            raise ValueError("Feature layer must leave a routable middle block")
        self.mandatory_layers = self.feature_layer + 2
        self.routable_layers = self.n_layers - self.mandatory_layers
        self.fp32_rotary = cfg.buddy_rotary_precision == "fp32"
        for b in (
            cfg.buddy_budget,
            *cfg.buddy_training_budgets,
            *cfg.buddy_predictor_budgets,
        ):
            self._middle_count(b)
        if cfg.buddy_prior and len(cfg.buddy_prior) != self.routable_layers:
            raise ValueError("buddy_prior must have one entry per middle layer")
        self.predictor_budgets = cfg.buddy_predictor_budgets or tuple(
            (k + self.mandatory_layers) / self.n_layers for k in range(1, self.routable_layers + 1)
        )
        predictor_counts = [self._middle_count(b) for b in self.predictor_budgets]
        if min(predictor_counts) < 1 or len(set(predictor_counts)) != len(
            predictor_counts
        ):
            raise ValueError(
                "Predictor actions require distinct positive middle-layer counts"
            )
        width, features = cfg.router_hidden_size or 32, self._feature_width()
        self.extra["router"] = nn.Sequential(
            nn.Linear(features, width), nn.SiLU(), nn.Linear(width, self.routable_layers)
        )
        self.extra["predictor"] = nn.Sequential(
            nn.Linear(features, width),
            nn.SiLU(),
            nn.Linear(width, len(self.predictor_budgets)),
        )
        # Disclosed reproducible choice; the paper does not specify initialization.
        for module in self.extra.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(
                    module.weight,
                    std=float(getattr(base.config, "initializer_range", 0.02)),
                )
                nn.init.zeros_(module.bias)
        self._place_extra()
        self.register_buffer("predictor_updates", torch.zeros((), dtype=torch.long))
        predictor_stage = cfg.buddy_train_stage == "predictor"
        self.base_model.requires_grad_(not predictor_stage)
        self.extra["router"].requires_grad_(not predictor_stage)
        self.extra["predictor"].requires_grad_(predictor_stage)
        self._cache = self._prior_skip = self._calibration_states = None
        self._prompt_mask = self._route_history = None
        if predictor_stage:
            self.base_model.eval()
            self.extra["router"].eval()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.depth_config.buddy_train_stage == "predictor":
            self.base_model.eval()
            self.extra["router"].eval()
        return self

    def _middle_count(self, budget):
        k = round(float(budget) * self.n_layers) - self.mandatory_layers
        return max(self.depth_config.buddy_min_middle_layers,
                   min(self.routable_layers, k))

    def _feature_width(self):
        layer = self.base_model.model.layers[self.feature_layer]
        if hasattr(layer, "self_attn"):
            att = layer.self_attn
            return (att.v_proj if self.depth_config.buddy_feature_source == "value"
                    else att.k_proj).out_features
        if self.depth_config.buddy_feature_source != "value":
            raise ValueError("Key/K+V ablations require an attention feature layer")
        return (layer.conv.in_proj.out_features // 3 if self.backbone_type == "lfm2"
                else layer.linear_attn.value_dim)

    def _features(self, key, value):
        source = self.depth_config.buddy_feature_source
        if source == "value":
            return value
        if source == "key":
            return key
        if key.shape[-1] != value.shape[-1]:
            raise ValueError("K+V features require equal key/value widths")
        return key + value

    def position_ids(self, valid):
        offset = (
            self._cache.valid.long().sum(-1, keepdim=True)
            if self._cache is not None
            else 0
        )
        return (valid.long().cumsum(-1) + offset - 1).clamp_min(0)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        next_token_labels=None,
        prompt_mask=None,
        past_key_values=None,
        use_cache=False,
        **kwargs,
    ):
        if past_key_values is not None and not use_cache:
            raise ValueError("BUDDY past_key_values requires use_cache=True")
        cache = None
        if use_cache:
            if self.training or torch.is_grad_enabled():
                raise ValueError("BUDDY caches require eval() and torch.no_grad()")
            if any(
                not hasattr(layer, "self_attn")
                for layer in self.base_model.model.layers
            ):
                raise ValueError(
                    "Persistent BUDDY caches require an all-attention backbone; hybrid mixers use the shared no-cache comparison"
                )
            if input_ids is None:
                raise ValueError("input_ids required")
            if past_key_values is None:
                cache = BUDDYCache(
                    id(self),
                    torch.empty(
                        (input_ids.shape[0], 0),
                        device=input_ids.device,
                        dtype=torch.bool,
                    ),
                )
            else:
                cache = past_key_values
                if (
                    not isinstance(cache, BUDDYCache)
                    or cache.owner != id(self)
                    or cache.valid.shape[0] != input_ids.shape[0]
                    or cache.valid.device != input_ids.device
                ):
                    raise ValueError(
                        "BUDDY cache belongs to another model, batch or device"
                    )
                cache = BUDDYCache(
                    cache.owner,
                    cache.valid,
                    dict(cache.layers),
                    cache.score_sum,
                    cache.predictor_sum,
                )
            if labels is not None or next_token_labels is not None:
                raise ValueError(
                    "Cached decoding returns logits only; use no-cache scoring for labeled loss"
                )
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        supervised = next_token_labels if next_token_labels is not None else labels
        needs_prompt = supervised is not None and (self.depth_config.buddy_routing == "request" or self.depth_config.buddy_train_stage == "predictor")
        if prompt_mask is None and needs_prompt and not getattr(self, "_calibrating", False):
            n = self.depth_config.conditioning_tokens
            if n < 1 or (valid.sum(-1) < n).any():
                raise ValueError("Labeled request/GRPO calls need prompt_mask or valid conditioning_tokens")
            prompt_mask = valid & (valid.long().cumsum(-1) <= n)
        if prompt_mask is not None:
            prompt_mask = prompt_mask.bool()
            if prompt_mask.shape != valid.shape or (prompt_mask & ~valid).any() or not prompt_mask.any(-1).all():
                raise ValueError("prompt_mask must select a nonempty valid prefix per request")
            expected = valid & (valid.long().cumsum(-1) <= prompt_mask.sum(-1, keepdim=True))
            if not torch.equal(prompt_mask, expected):
                raise ValueError("prompt_mask must be a contiguous valid prefix")
            if supervised is not None:
                forbidden = prompt_mask.clone()
                if next_token_labels is not None:
                    last = torch.arange(valid.shape[1], device=valid.device)[None].masked_fill(~prompt_mask, -1).max(-1).values
                    forbidden.scatter_(1, last[:,None], False)
                if ((supervised != -100) & forbidden).any():
                    raise ValueError("Prompt-internal targets must be masked equally for every comparison method")
        self._prompt_mask = prompt_mask
        self._cache = cache
        try:
            result = super().forward(
                input_ids, attention_mask, labels, next_token_labels, **kwargs
            )
            if cache is not None:
                cache.valid = torch.cat((cache.valid, self.valid), 1)
                result.output.past_key_values = cache
            return result
        finally:
            self._cache = None
            self._prompt_mask = None

    def _attention_layer(self, i, h, active, pos, dense_candidates):
        """Batch active requests; separate hypothetical STE K/V from real history."""
        layer = self.base_model.model.layers[i]
        att = layer.self_attn
        previous = self._cache.layers.get(i) if self._cache is not None else None
        old_t = self._cache.valid.shape[1] if self._cache is not None else 0
        all_valid = torch.cat((self._cache.valid, self.valid), 1) if self._cache is not None else self.valid
        selected = self.valid if dense_candidates else active
        rows = selected.any(-1).nonzero(as_tuple=True)[0]
        dtype = torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled(h.device.type) else h.dtype
        keys = h.new_zeros((h.shape[0], self.kv_heads, h.shape[1], self.head_dim), dtype=dtype)
        vals = torch.zeros_like(keys)
        features = h.new_zeros((*h.shape[:2], self._feature_width()), dtype=dtype) if i == self.feature_layer else h.new_empty((h.shape[0], 0))
        output = h
        if rows.numel():
            lengths = selected[rows].sum(-1)
            qlength = int(lengths.max())
            indices = torch.stack([F.pad(selected[b].nonzero(as_tuple=True)[0], (0, qlength-int(n))) for b,n in zip(rows,lengths)])
            present = torch.arange(qlength, device=h.device)[None] < lengths[:,None]
            x = h[rows[:,None], indices]
            y = getattr(layer, self.backbone.input_norm_attr)(x)
            shape = (rows.numel(), qlength, -1, self.head_dim)
            gate = None
            if self.backbone_type == "qwen3_5_text":
                q,gate = att.q_proj(y).view(rows.numel(), qlength, -1, 2*self.head_dim).chunk(2,-1)
                q = att.q_norm(q.reshape(shape)).transpose(1,2)
                gate = gate.reshape(rows.numel(), qlength, -1)
                k = att.k_norm(att.k_proj(y).view(shape)).transpose(1,2)
            else:
                q,k = att.q_proj(y).view(shape), att.k_proj(y).view(shape)
                if self.backbone_type == "lfm2":
                    q,k = att.q_layernorm(q),att.k_layernorm(k)
                q,k = q.transpose(1,2),k.transpose(1,2)
            raw_v = att.v_proj(y)
            v = raw_v.view(shape).transpose(1,2)
            cos,sin = self.base_model.model.rotary_emb(y, pos[rows[:,None],indices])
            if self.fp32_rotary:
                q,k = self.backbone.fp32_rotary_pair(q,k,cos,sin)
            else:
                def rotate(tensor):
                    width=cos.shape[-1]; part=tensor[...,:width];lo,hi=part.chunk(2,-1)
                    return torch.cat((part*cos[:,None]+torch.cat((-hi,lo),-1)*sin[:,None],tensor[...,width:]),-1)
                q,k=rotate(q),rotate(k)
            keep = active[rows[:,None],indices] & present
            # Request-mode hypothetical execution uses the complete real block.
            # These candidates never enter the hard forward or a persistent cache.
            if dense_candidates and self.depth_config.buddy_routing == "request":
                keep = keep | ((~active[rows].any(-1))[:,None] & present)
            # Autocast may promote rotary keys to FP32 while values remain BF16.
            # Allocate scatter destinations from the actual projected dtypes.
            keys, vals = keys.to(k.dtype), vals.to(v.dtype)
            scatter = indices[:,None,:,None].expand(-1,self.kv_heads,-1,self.head_dim)
            sub_k = keys[rows].scatter_add(2,scatter,k*keep[:,None,:,None])
            sub_v = vals[rows].scatter_add(2,scatter,v*keep[:,None,:,None])
            keys,vals=keys.index_copy(0,rows,sub_k),vals.index_copy(0,rows,sub_v)
            full_k=torch.cat((previous[0][rows],sub_k),2) if previous is not None else sub_k
            full_v=torch.cat((previous[1][rows],sub_v),2) if previous is not None else sub_v
            repeat=q.shape[1]//full_k.shape[1]
            full_k,full_v=full_k.repeat_interleave(repeat,1),full_v.repeat_interleave(repeat,1)
            allowed=(torch.arange(old_t+h.shape[1],device=h.device)[None,None,:] <= old_t+indices[:,:,None]) & all_valid[rows,None,:]
            # Padded queries receive a safe edge, and their output is discarded.
            allowed = allowed | ((~present)[:,:,None] & (torch.arange(old_t+h.shape[1],device=h.device)[None,None,:] == old_t+indices[:,:,None]))
            bias=h.new_zeros((rows.numel(),1,qlength,old_t+h.shape[1])).masked_fill(~allowed[:,None],float('-inf'))
            dropout=float(getattr(att,'attention_dropout',0.)) if dense_candidates else 0.
            scale=float(getattr(att,'scaling',self.head_dim**-.5))
            hypothetical = present & ~active[rows[:,None],indices] if dense_candidates and self.depth_config.buddy_routing == 'causal' else torch.zeros_like(present)
            if self.base_model.config._attn_implementation == 'eager' or hypothetical.any():
                scores=(q@full_k.transpose(-2,-1))*scale+bias
                diagonal=(old_t+indices)[:,None,:,None].expand(-1,q.shape[1],-1,1)
                if hypothetical.any():
                    own_k=k.repeat_interleave(repeat,1)
                    scores=scores.scatter_add(-1,diagonal,((q*own_k).sum(-1)*scale*hypothetical[:,None])[:,:,:,None])
                weights=F.softmax(scores,-1,dtype=torch.float32).to(q.dtype)
                weights=F.dropout(weights,p=dropout,training=dense_candidates)
                z=weights@full_v
                if hypothetical.any():
                    z=z+weights.gather(-1,diagonal)*v.repeat_interleave(repeat,1)*hypothetical[:,None,:,None]
            else:
                z=F.scaled_dot_product_attention(q,full_k,full_v,attn_mask=bias,dropout_p=dropout,scale=scale)
            meter=getattr(self,'_comparison_meter',None)
            if meter is not None:
                # Own-diagonal corrections perform one additional QK/AV pair
                # for every padded query in the eager candidate calculation.
                keys_count = old_t + h.shape[1] + int(bool(hypothetical.any()))
                meter.attention(rows.numel(),qlength,keys_count,q.shape[1],self.head_dim)
            z=z.transpose(1,2).reshape(rows.numel(),qlength,-1)
            if gate is not None: z=z*gate.sigmoid()
            x=x+(att.out_proj(z) if self.backbone_type=='lfm2' else att.o_proj(z))
            x=x+getattr(layer,self.backbone.mlp_attr)(getattr(layer,self.backbone.output_norm_attr)(x))
            delta=(x-h[rows[:,None],indices])*present[:,:,None]
            sub=h[rows].scatter_add(1,indices[:,:,None].expand(-1,-1,h.shape[-1]),delta)
            # Scatter actual values to avoid BF16 subtract/add identity rounding.
            for row,n in enumerate(lengths):
                sub[row,indices[row,:n]]=x[row,:n]
            output=h.index_copy(0,rows,sub)
            if i==self.feature_layer:
                # Key features use the actual post-RoPE cached key representation.
                feat=self._features(k.transpose(1,2).reshape(rows.numel(),qlength,-1),raw_v)
                features = features.to(feat.dtype)
                sf=features[rows].scatter_add(1,indices[:,:,None].expand(-1,-1,feat.shape[-1]),feat*present[:,:,None])
                features=features.index_copy(0,rows,sf)
        if self._cache is not None:
            if previous is not None:
                keys,vals=torch.cat((previous[0],keys),2),torch.cat((previous[1],vals),2)
            self._cache.layers[i]=(keys,vals)
        return output,features

    def _layer(self, i, h, active, pos, dense_candidates):
        layer = self.base_model.model.layers[i]
        if hasattr(layer, "self_attn"):
            if (
                self.activation_checkpointing
                and dense_candidates
                and torch.is_grad_enabled()
            ):
                from torch.utils.checkpoint import checkpoint

                return checkpoint(
                    lambda x: self._attention_layer(i, x, active, pos, True),
                    h,
                    use_reentrant=False,
                )
            return self._attention_layer(i, h, active, pos, dense_candidates)
        # Native hybrid memory has no paper counterpart. Gather active requests,
        # retaining their complete within-request history for the native mixer.
        rows = (
            torch.arange(h.shape[0], device=h.device)
            if dense_candidates
            else active.any(-1).nonzero(as_tuple=True)[0]
        )
        if not rows.numel():
            return h, h.new_empty((h.shape[0], 0))

        def body(x):
            captured, handle = [], None
            if i == self.feature_layer:
                projection = (
                    layer.conv.in_proj
                    if self.backbone_type == "lfm2"
                    else layer.linear_attn.in_proj_qkv
                )

                def capture(module, args, output):
                    captured.append(
                        output.chunk(3, -1)[2]
                        if self.backbone_type == "lfm2"
                        else output[..., -layer.linear_attn.value_dim :]
                    )

                handle = projection.register_forward_hook(capture)
            try:
                new = self.backbone.execute_block(
                    layer, x[rows], self.valid[rows], pos[rows], None, None, False
                )
            finally:
                if handle is not None:
                    handle.remove()
            values = captured[0] if i == self.feature_layer else x.new_empty((x.shape[0], 0))
            return x.index_copy(0, rows, new), values

        if (
            self.activation_checkpointing
            and dense_candidates
            and torch.is_grad_enabled()
        ):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(body, h, use_reentrant=False)
        return body(h)

    def _pool(self, token_scores, cache_field):
        if self.depth_config.buddy_routing == "request" and self._prompt_mask is not None:
            summary = (token_scores.float() * self._prompt_mask[...,None]).sum(1) / self._prompt_mask.sum(1,keepdim=True)
            return summary[:,None].expand_as(token_scores)
        counts = self.valid.long().cumsum(1)[..., None]
        sums = (token_scores.float() * self.valid[..., None]).cumsum(1)
        if self._cache is not None:
            old = getattr(self._cache, cache_field)
            if old is not None:
                sums = sums + old[:, None]
            counts = counts + self._cache.valid.long().sum(-1)[:, None, None]
            setattr(self._cache, cache_field, sums[:, -1].detach())
        pooled = sums / counts.clamp_min(1)
        if self.depth_config.buddy_routing == "request":
            last = (
                torch.arange(self.valid.shape[1], device=self.valid.device)[None]
                .masked_fill(~self.valid, -1)
                .max(-1)
                .values
            )
            pooled = pooled[torch.arange(pooled.shape[0], device=pooled.device), last][
                :, None
            ].expand_as(pooled)
        return pooled

    def _budgets(self, scores, values, override):
        cfg = self.depth_config
        if override is not None:
            b = torch.as_tensor(override, device=scores.device, dtype=torch.float32)
            return (
                b.expand(scores.shape[:2])
                if b.ndim == 0
                else b[:, None].expand(scores.shape[:2])
            )
        if self.training and cfg.buddy_train_stage == "router":
            bank = scores.new_tensor(cfg.buddy_training_budgets)
            return bank[
                torch.randint(len(bank), (scores.shape[0],), device=scores.device)
            ][:, None].expand(scores.shape[:2])
        if cfg.buddy_predict_budget:
            if not self.predictor_updates.item():
                raise ValueError(
                    "Budget prediction requires a trained predictor checkpoint"
                )
            logits = self._pool(self.extra["predictor"](values), "predictor_sum")
            return scores.new_tensor(self.predictor_budgets)[logits.argmax(-1)]
        return scores.new_full(scores.shape[:2], cfg.buddy_budget)

    def _run(self, h, pos, override=None, dense_candidates=None):
        dense_candidates = (
            self.training if dense_candidates is None else dense_candidates
        )
        for i in range(self.feature_layer + 1):
            h, values = self._layer(i, h, self.valid, pos, dense_candidates)
            self._record([i], self.valid)
        scores = self._pool(self.extra["router"](values), "score_sum")
        if self.depth_config.buddy_prior:
            scores = (
                scores
                + scores.new_tensor(self.depth_config.buddy_prior)
                * self.depth_config.buddy_prior_weight
            )
        budgets = self._budgets(scores, values, override)
        k = (torch.round(budgets * self.n_layers).long() - self.mandatory_layers).clamp(
            self.depth_config.buddy_min_middle_layers, self.routable_layers
        )
        order = scores.argsort(dim=-1, descending=True, stable=True)
        hard = torch.zeros_like(scores).scatter(
            -1,
            order,
            (torch.arange(self.routable_layers, device=h.device) < k[..., None]).to(
                scores.dtype
            ),
        )
        if self._route_history is not None:
            length = self._route_history.shape[1]
            hard = torch.cat((self._route_history.to(hard), hard[:,length:]), 1)
        self.last_route = hard.detach().clone()
        soft = (scores / self.depth_config.temperature).softmax(-1)
        gates = hard + (soft - soft.detach()) if dense_candidates else hard
        for i in range(self.feature_layer + 1, self.n_layers - 1):
            j = i - self.feature_layer - 1
            active = hard[..., j].bool() & self.valid
            new, _ = self._layer(i, h, active, pos, dense_candidates)
            if self._calibration_states is not None:
                self._calibration_states.append((h.detach(), new.detach()))
            if dense_candidates:
                # Preserve the exact hard forward, including BF16 residuals.
                # Only the zero-valued surrogate term differentiates routing.
                surrogate = (gates[..., j : j + 1] - hard[..., j : j + 1]).to(
                    h.dtype
                ) * self.valid[..., None]
                h = torch.where(active[..., None], new, h) + surrogate * (new - h)
            else:
                h = torch.where(active[..., None], new, h)
            self._record([i], active)
        h, _ = self._layer(self.n_layers - 1, h, self.valid, pos, dense_candidates)
        self._record([self.n_layers - 1], self.valid)
        self.components["routing/buddy_budget"] = (
            budgets * self.valid
        ).sum() / self.valid.sum()
        return self._head(h)

    def _forward_logits(self, h, pos, labels):
        if getattr(self, "_calibrating", False):
            return self._calibration_logits(h, pos)
        if self.training and self.depth_config.buddy_train_stage == "predictor":
            return self._grpo(h, pos, labels)
        return self._run(h, pos)

    def _grpo(self, h, pos, labels):
        if labels is None:
            raise ValueError("BUDDY predictor training requires targets")
        cfg = self.depth_config
        with torch.no_grad():
            feature_h = h
            for i in range(self.feature_layer + 1):
                feature_h, values = self._layer(i, feature_h, self.valid, pos, False)
        logits = self.extra["predictor"](values.detach()).float()
        if self._prompt_mask is None:
            raise ValueError("GRPO requires an explicit prompt-only conditioning prefix")
        logits = (logits * self._prompt_mask[..., None]).sum(1) / self._prompt_mask.sum(1, keepdim=True)
        distribution = torch.distributions.Categorical(logits=logits)
        actions = distribution.sample((cfg.buddy_grpo_samples,))
        rewards, outputs, logical = [], [], []
        for a in actions:
            budget = logits.new_tensor(self.predictor_budgets)[a]
            with torch.no_grad():
                self.logical.zero_()
                self.expected.zero_()
                self.visited.zero_()
                out = self._run(h.detach(), pos, budget, False)
                target, prediction = (
                    (labels, out)
                    if self._labels_are_next_token
                    else (labels[:, 1:], out[:, :-1])
                )
                ce = F.cross_entropy(
                    prediction.float().transpose(1, 2),
                    target,
                    ignore_index=-100,
                    reduction="none",
                )
                ce = ce.sum(-1) / (target != -100).sum(-1).clamp_min(1)
                executed = (torch.round(budget * self.n_layers) - self.mandatory_layers).clamp(
                    cfg.buddy_min_middle_layers, self.routable_layers
                ) + self.mandatory_layers
                rewards.append(
                    -cfg.buddy_grpo_performance_weight * ce
                    - cfg.buddy_grpo_cost_weight * executed / self.n_layers
                )
                outputs.append(out)
                logical.append(self.logical.clone())
        reward = torch.stack(rewards)
        advantage = (reward - reward.mean(0)) / (reward.std(0, unbiased=False) + 1e-8)
        loss = (
            -(advantage.detach() * distribution.log_prob(actions)).mean()
            - cfg.buddy_grpo_entropy_weight * distribution.entropy().mean()
        )
        self.logical = torch.stack(logical).mean(0)
        self.expected = self.logical.clone()
        self.visited = self.logical.clone()
        self._add_loss("buddy_grpo", loss)
        self.components["routing/buddy_reward"] = reward.mean()
        self.components["routing/buddy_budget"] = logits.new_tensor(
            self.predictor_budgets
        )[actions].mean()
        self.components["routing/buddy_predictor_entropy"] = (
            distribution.entropy().mean().detach()
        )
        return outputs[0]

    def on_optimizer_step(self):
        if self.depth_config.buddy_train_stage == "predictor":
            self.predictor_updates.add_(1)

    def _calibration_logits(self, h, pos):
        for i in range(self.n_layers):
            before = h
            if i != self._prior_skip:
                h, _ = self._layer(i, h, self.valid, pos, False)
                self._record([i], self.valid)
            if self._calibration_states is not None:
                self._calibration_states.append((before.detach(), h.detach()))
        return self._head(h)

    def estimate_prior(self, batches, kind="taylor", *, scope="all", normalization="rank_zscore",
                       taylor_aggregation="mean_absolute", include_norms=True):
        """Corpus PPL; explicit Taylor aggregation/scope; no implicit calibration data."""
        if kind not in {"taylor", "ppl", "cosine"} or scope not in {"all", "middle"}:
            raise ValueError("Invalid prior kind or scope")
        if taylor_aggregation not in {"mean_absolute", "absolute_mean"}:
            raise ValueError("Invalid Taylor aggregation")
        if any(p.grad is not None for p in self.parameters()):
            raise ValueError("Calibrate with no existing gradients")
        training = [(module, module.training) for module in self.modules()]
        requires = [p.requires_grad for p in self.parameters()]
        selected = list(range(self.n_layers)) if scope == "all" else list(range(self.feature_layer+1,self.n_layers-1))
        norm_parameters = {
            id(p)
            for layer in self.base_model.model.layers
            for module in layer.modules()
            if "norm" in type(module).__name__.lower()
            for p in module.parameters(recurse=False)
        }
        totals = torch.zeros(len(selected), dtype=torch.float64)
        full_nll = 0.; tokens = targets = forwards = count = examples = 0
        accumulated = {}
        self._calibrating = True
        self.eval()
        try:
            if kind == 'taylor': self.base_model.requires_grad_(True)
            for batch in batches:
                valid = batch.get('attention_mask',torch.ones_like(batch['input_ids'])).bool()
                label = batch.get('next_token_labels')
                if label is None:
                    label = batch.get('labels',batch['input_ids'])[:,1:]
                    if 'labels' not in batch: batch={**batch,'labels':batch['input_ids']}
                n = int((label != -100).sum())
                if not n: raise ValueError('Calibration batch needs supervised targets')
                tokens += int(valid.sum()); targets += n; count += 1; examples += valid.shape[0]
                if kind == 'taylor':
                    with torch.enable_grad(): self(**batch).task_loss.backward()
                    forwards += 1
                    for j,i in enumerate(selected):
                        for name,p in self.base_model.model.layers[i].named_parameters():
                            if p.grad is None or (not include_norms and id(p) in norm_parameters): continue
                            if taylor_aggregation == 'mean_absolute':
                                totals[j] += float((p.detach().float()*p.grad.float()).abs().sum())*n
                            else:
                                key=(j,name)
                                grad=p.grad.detach().float().cpu()*n
                                if key in accumulated: accumulated[key].add_(grad)
                                else: accumulated[key]=grad
                    self.zero_grad(set_to_none=True)
                elif kind == 'cosine':
                    self._calibration_states=[]
                    with torch.no_grad(): self(**batch)
                    forwards+=1
                    for j,i in enumerate(selected):
                        before,after=self._calibration_states[i]
                        totals[j]+=float(((1-F.cosine_similarity(before.float(),after.float(),dim=-1))*valid).sum())
                    self._calibration_states=None
                else:
                    with torch.no_grad():
                        full_nll += float(self(**batch).task_loss.detach().float().cpu())*n
                        forwards+=1
                        for j,i in enumerate(selected):
                            self._prior_skip=i
                            totals[j]+=float(self(**batch).task_loss.detach().float().cpu())*n
                            forwards+=1
                        self._prior_skip=None
            if not count or not torch.isfinite(totals).all():
                raise ValueError('Prior calibration requires nonempty finite-loss batches')
            if kind == 'ppl':
                raw_tensor=(torch.exp(totals/targets)-torch.exp(torch.tensor(full_nll/targets,dtype=torch.float64))).clamp_min(0)
            elif kind == 'cosine': raw_tensor=totals/tokens
            elif taylor_aggregation == 'mean_absolute': raw_tensor=totals/targets
            else:
                raw_tensor=torch.zeros_like(totals)
                for j,i in enumerate(selected):
                    for name,p in self.base_model.model.layers[i].named_parameters():
                        if (j,name) in accumulated:
                            raw_tensor[j]+=(p.detach().float().cpu()*accumulated[(j,name)]/targets).abs().sum().double()
            raw=raw_tensor.tolist()
            normalized=normalize_buddy_prior(raw,kind,normalization)
            routed=list(range(self.feature_layer+1,self.n_layers-1))
            return {'kind':kind,'scope':scope,'layer_ids':selected,'raw_scores':raw,
                    'normalized_profile':normalized,
                    'normalized_scores':[normalized[selected.index(i)] for i in routed],
                    'routed_layer_ids':routed,'examples':examples,'batches':count,
                    'input_tokens':tokens,'supervised_tokens':targets,'model_forwards':forwards,
                    'backward_passes':count if kind=='taylor' else 0,
                    'normalization':normalization,'taylor_aggregation':taylor_aggregation,
                    'include_norms':include_norms,'ppl_aggregation':'corpus-token-weighted-nll-before-exp'}
        finally:
            self._calibrating=False
            self._prior_skip=self._calibration_states=None
            self.zero_grad(set_to_none=True)
            for p,flag in zip(self.parameters(),requires): p.requires_grad_(flag)
            for module,flag in training: module.training=flag
