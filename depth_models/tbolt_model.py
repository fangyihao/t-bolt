"""T-BOLT model, routing and differentiable resource projection.

T-BOLT expands to Token-aware, Budget-constrained, Optimal-transport-inspired
Looped Transformer. The method identifier is `tbolt`.
"""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
import torch
from torch import nn
from torch.nn import functional as F
from .tbolt_config import TBoltConfig
from .model_outputs import CausalLMResult, causal_ce
from .model_common import DepthCausalLM, _hf_from_pretrained

ACTION_SKIP = 0
ACTION_ONCE = 1


@dataclass
class TBoltRoutingRecord:
    layer_idx: int
    raw_probs: torch.Tensor            # [B,T,K+1]
    probs: torch.Tensor                # projected [B,T,K+1]
    hard_actions: torch.Tensor         # [B,T] in {0,...,K}
    block_influence: torch.Tensor      # [B,T]
    valid_mask: torch.Tensor           # [B,T]
    projection_spread_p: torch.Tensor  # scalar chi_P for this layer
    projection_spread_c: torch.Tensor  # scalar chi_C for this layer
    dense_passes: int
    hidden_cosine_drift: torch.Tensor  # [K+1], relative to h^(1)
    hidden_relative_drift: torch.Tensor  # [K+1], ||h^j-h^1||/||h^1||
    hidden_update_ratio: torch.Tensor  # [K+1], ||h^j-h^{j-1}||/||h^{j-1}||
    hidden_norm_ratio: torch.Tensor    # [K+1], ||h^j||/||h^1||
    diagnostic_depth_mask: torch.Tensor  # [K+1], bool
    predicted_gain: Optional[torch.Tensor] = None  # [B,T,K], detached gains for actions 0,2,...,K


@dataclass
class TBoltStats:
    aux_loss: torch.Tensor
    teacher_routing_loss: torch.Tensor
    survival_consistency_loss: torch.Tensor
    compute_budget_loss: torch.Tensor
    parameter_budget_loss: torch.Tensor
    entropy_loss: torch.Tensor
    # Signed, budget-normalized raw-router mismatches.
    compute_budget_relative_mismatch: torch.Tensor
    parameter_budget_relative_mismatch: torch.Tensor

    expected_compute_ratio: torch.Tensor
    expected_parameter_ratio: torch.Tensor
    raw_expected_compute_ratio: torch.Tensor
    raw_expected_parameter_ratio: torch.Tensor
    hard_token_compute_ratio: torch.Tensor
    hard_token_parameter_ratio: torch.Tensor
    realized_dense_pass_ratio: torch.Tensor
    projection_spread_p_mean: torch.Tensor
    projection_spread_c_mean: torch.Tensor
    projection_spread_p: torch.Tensor  # [L]
    projection_spread_c: torch.Tensor  # [L]
    dense_passes_per_layer: torch.Tensor  # [L]

    block_influence: torch.Tensor      # [L,B,T]
    token_importance: torch.Tensor     # [L,B,T]
    raw_action_probs: torch.Tensor     # [L,B,T,K+1]
    action_probs: torch.Tensor         # [L,B,T,K+1]
    hard_actions: torch.Tensor         # [L,B,T]
    valid_mask: torch.Tensor            # [L,B,T], bool
    hidden_cosine_drift: torch.Tensor   # [L,K+1]
    hidden_relative_drift: torch.Tensor # [L,K+1]
    hidden_update_ratio: torch.Tensor   # [L,K+1]
    hidden_norm_ratio: torch.Tensor     # [L,K+1]
    diagnostic_depth_mask: torch.Tensor # [L,K+1], bool
    teacher_costs: Optional[torch.Tensor] = None  # [L,B,T,K+1], normalized and detached

    @property
    def native_auxiliary_losses(self):
        """Unweighted T-BOLT components before objective scaling."""
        return {name: getattr(self, name) for name in ("teacher_routing_loss", "survival_consistency_loss",
                "compute_budget_loss", "parameter_budget_loss", "entropy_loss")}

    def detached_metrics(self) -> Dict[str, float]:
        """Return comprehensive scalar routing diagnostics for logging.

        All token/action statistics are mask-aware: padding positions are
        excluded. Both raw (pre-projection) and projected router probabilities
        are reported globally and per layer for every action 0..K.
        """
        out: Dict[str, float] = {
            "tbolt_aux_loss": float(self.aux_loss.detach().float().cpu()),
            "tbolt_teacher_routing_loss": float(self.teacher_routing_loss.detach().float().cpu()),
            "tbolt_survival_consistency_loss": float(self.survival_consistency_loss.detach().float().cpu()),
            "tbolt_compute_budget_loss": float(self.compute_budget_loss.detach().float().cpu()),
            "tbolt_parameter_budget_loss": float(self.parameter_budget_loss.detach().float().cpu()),
            "tbolt_entropy_loss": float(self.entropy_loss.detach().float().cpu()),
            "tbolt_compute_budget_relative_mismatch": float(self.compute_budget_relative_mismatch.detach().float().cpu()),
            "tbolt_parameter_budget_relative_mismatch": float(self.parameter_budget_relative_mismatch.detach().float().cpu()),
            "tbolt_expected_compute_ratio": float(self.expected_compute_ratio.detach().float().cpu()),
            "tbolt_expected_parameter_ratio": float(self.expected_parameter_ratio.detach().float().cpu()),
            "tbolt_raw_expected_compute_ratio": float(self.raw_expected_compute_ratio.detach().float().cpu()),
            "tbolt_raw_expected_parameter_ratio": float(self.raw_expected_parameter_ratio.detach().float().cpu()),
            "tbolt_hard_token_compute_ratio": float(self.hard_token_compute_ratio.detach().float().cpu()),
            "tbolt_hard_token_parameter_ratio": float(self.hard_token_parameter_ratio.detach().float().cpu()),
            "tbolt_realized_dense_pass_ratio": float(self.realized_dense_pass_ratio.detach().float().cpu()),
            "tbolt_projection_spread_p_mean": float(self.projection_spread_p_mean.detach().float().cpu()),
            "tbolt_projection_spread_c_mean": float(self.projection_spread_c_mean.detach().float().cpu()),
        }

        out.update({"routing/aux_loss": out["tbolt_aux_loss"],
                    "routing/expected_block_ratio": out["tbolt_expected_compute_ratio"],
                    "routing/logical_block_ratio": out["tbolt_hard_token_compute_ratio"],
                    "routing/unique_block_ratio": out["tbolt_hard_token_parameter_ratio"]})

        raw_probs = self.raw_action_probs.detach().float()
        probs = self.action_probs.detach().float()
        hard = self.hard_actions.detach()
        valid = self.valid_mask.detach().bool()
        valid_f = valid.float()
        denom = valid_f.sum().clamp_min(1.0)
        K = probs.shape[-1] - 1
        L = probs.shape[0]

        # Survival-space diagnostics.  S_j=P(A>=j) is the natural geometry of
        # arbitrary recursion: S_1 controls parameter activation and sum_j S_j
        # controls compute.  These metrics show how much projection correction
        # remains at each recursion depth.
        raw_survival = torch.flip(
            torch.cumsum(torch.flip(raw_probs[..., 1:], dims=[-1]), dim=-1),
            dims=[-1],
        )
        projected_survival = torch.flip(
            torch.cumsum(torch.flip(probs[..., 1:], dims=[-1]), dim=-1),
            dims=[-1],
        )
        for j in range(K):
            raw_sj = raw_survival[..., j]
            proj_sj = projected_survival[..., j]
            mse_sj = (raw_sj - proj_sj).square()
            depth = j + 1
            out[f"survival/raw_mean_j{depth}"] = float(
                ((raw_sj * valid_f).sum() / denom).cpu()
            )
            out[f"survival/projected_mean_j{depth}"] = float(
                ((proj_sj * valid_f).sum() / denom).cpu()
            )
            out[f"survival/mse_j{depth}"] = float(
                ((mse_sj * valid_f).sum() / denom).cpu()
            )

        # Global raw/projected probability and hard-action fraction for every
        # action. These are the main router-probability diagnostics requested
        # in training.log.
        for k in range(K + 1):
            out[f"tbolt_raw_p_action_{k}"] = float(
                ((raw_probs[..., k] * valid_f).sum() / denom).cpu()
            )
            out[f"tbolt_p_action_{k}"] = float(
                ((probs[..., k] * valid_f).sum() / denom).cpu()
            )
            out[f"tbolt_frac_action_{k}"] = float(
                ((((hard == k) & valid).float()).sum() / denom).cpu()
            )

        # Per-layer raw/projected distributions and hard fractions. Logging
        # these scalars makes it possible to inspect routing specialization by
        # depth without dumping enormous token-level tensors to disk.
        for l in range(L):
            layer_valid = valid[l]
            layer_valid_f = layer_valid.float()
            layer_denom = layer_valid_f.sum().clamp_min(1.0)
            for label, distribution in (("raw", raw_probs[l]), ("projected", probs[l])):
                out[f"tbolt_layer_{l}_{label}_parameter_ratio"] = float(
                    (((1.0 - distribution[..., 0]) * layer_valid_f).sum() / layer_denom).cpu())
                depths = torch.arange(K + 1, device=distribution.device)
                out[f"tbolt_layer_{l}_{label}_compute_ratio"] = float(
                    (((distribution * depths).sum(-1) * layer_valid_f).sum() / layer_denom).cpu())
            out[f"tbolt_layer_{l}_hard_parameter_ratio"] = float(
                (((hard[l] > 0) * layer_valid_f).sum() / layer_denom).cpu())
            out[f"tbolt_layer_{l}_hard_compute_ratio"] = float(
                ((hard[l] * layer_valid_f).sum() / layer_denom).cpu())
            for k in range(K + 1):
                out[f"tbolt_layer_{l}_raw_p_action_{k}"] = float(
                    ((raw_probs[l, ..., k] * layer_valid_f).sum() / layer_denom).cpu()
                )
                out[f"tbolt_layer_{l}_p_action_{k}"] = float(
                    ((probs[l, ..., k] * layer_valid_f).sum() / layer_denom).cpu()
                )
                out[f"tbolt_layer_{l}_frac_action_{k}"] = float(
                    ((((hard[l] == k) & layer_valid).float()).sum() / layer_denom).cpu()
                )

        # Closed-form projection diagnostics.  chi_P controls how much raw
        # activation variation is retained; chi_C controls how much raw
        # conditional-depth variation is retained.
        proj_spread_p = self.projection_spread_p.detach().float()
        proj_spread_c = self.projection_spread_c.detach().float()
        dense_passes = self.dense_passes_per_layer.detach().float()
        out["tbolt_projection_spread_p_min"] = float(proj_spread_p.min().cpu())
        out["tbolt_projection_spread_p_max"] = float(proj_spread_p.max().cpu())
        out["tbolt_projection_spread_c_min"] = float(proj_spread_c.min().cpu())
        out["tbolt_projection_spread_c_max"] = float(proj_spread_c.max().cpu())
        for l in range(L):
            out[f"tbolt_layer_{l}_projection_spread_p"] = float(proj_spread_p[l].cpu())
            out[f"tbolt_layer_{l}_projection_spread_c"] = float(proj_spread_c[l].cpu())
            out[f"tbolt_layer_{l}_dense_passes"] = float(dense_passes[l].cpu())

        # How strongly projection modifies the raw router.
        l1 = (raw_probs - probs).abs().sum(dim=-1)
        out["tbolt_projection_l1_mean"] = float(((l1 * valid_f).sum() / denom).cpu())
        raw_entropy = -(raw_probs * torch.log(raw_probs.clamp_min(1e-12))).sum(-1)
        projected_entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)
        out["tbolt_raw_router_entropy"] = float(((raw_entropy * valid_f).sum() / denom).cpu())
        out["tbolt_projected_router_entropy"] = float(((projected_entropy * valid_f).sum() / denom).cpu())
        raw_conf = raw_probs.max(dim=-1).values
        projected_conf = probs.max(dim=-1).values
        out["tbolt_raw_router_max_prob_mean"] = float(((raw_conf * valid_f).sum() / denom).cpu())
        out["tbolt_projected_router_max_prob_mean"] = float(((projected_conf * valid_f).sum() / denom).cpu())

        # Teacher / projection distribution summaries.
        bi = self.block_influence.detach().float()
        importance = self.token_importance.detach().float()
        valid_values_bi = bi[valid]
        valid_values_importance = importance[valid]
        if valid_values_bi.numel() > 0:
            out["tbolt_token_bi_mean"] = float(valid_values_bi.mean().cpu())
            out["tbolt_token_bi_min"] = float(valid_values_bi.min().cpu())
            out["tbolt_token_bi_max"] = float(valid_values_bi.max().cpu())
            out["tbolt_token_bi_std"] = float(valid_values_bi.std(unbiased=False).cpu())
            out["tbolt_token_importance_mean"] = float(valid_values_importance.mean().cpu())
            out["tbolt_token_importance_min"] = float(valid_values_importance.min().cpu())
            out["tbolt_token_importance_max"] = float(valid_values_importance.max().cpu())
            out["tbolt_token_importance_std"] = float(valid_values_importance.std(unbiased=False).cpu())

        # Hidden-state drift diagnostics.  These directly test whether repeated
        # application of a pretrained block moves representations away from the
        # one-pass representation expected by the next pretrained layer.
        diag_mask = self.diagnostic_depth_mask.detach().bool()
        cos_drift = self.hidden_cosine_drift.detach().float()
        rel_drift = self.hidden_relative_drift.detach().float()
        update_ratio = self.hidden_update_ratio.detach().float()
        norm_ratio = self.hidden_norm_ratio.detach().float()
        D = cos_drift.shape[-1]
        for j in range(1, D):
            depth_valid = diag_mask[:, j]
            if bool(depth_valid.any()):
                out[f"drift/cosine_from_once_j{j}"] = float(cos_drift[depth_valid, j].mean().cpu())
                out[f"drift/relative_from_once_j{j}"] = float(rel_drift[depth_valid, j].mean().cpu())
                out[f"drift/update_ratio_j{j}"] = float(update_ratio[depth_valid, j].mean().cpu())
                out[f"drift/norm_ratio_to_once_j{j}"] = float(norm_ratio[depth_valid, j].mean().cpu())
            for l in range(L):
                if bool(diag_mask[l, j]):
                    out[f"drift/layer_{l}_cosine_from_once_j{j}"] = float(cos_drift[l, j].cpu())
                    out[f"drift/layer_{l}_relative_from_once_j{j}"] = float(rel_drift[l, j].cpu())
                    out[f"drift/layer_{l}_update_ratio_j{j}"] = float(update_ratio[l, j].cpu())
                    out[f"drift/layer_{l}_norm_ratio_to_once_j{j}"] = float(norm_ratio[l, j].cpu())

        out.update(getattr(self, "comparison_metrics", {}))
        return out


# -----------------------------------------------------------------------------
# Router and differentiable closed-form arbitrary-K projection
# -----------------------------------------------------------------------------

class TBoltRouter(nn.Module):
    def __init__(self, hidden_size: int, cfg: TBoltConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.router_hidden_size > 0:
            self.net = nn.Sequential(
                nn.Linear(hidden_size, cfg.router_hidden_size),
                nn.SiLU(),
                nn.Linear(cfg.router_hidden_size, cfg.num_actions),
            )
            final = self.net[-1]
        else:
            self.net = nn.Linear(hidden_size, cfg.num_actions)
            final = self.net

        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        with torch.no_grad():
            final.bias[ACTION_ONCE] = cfg.effective_router_init_once_bias()

    @staticmethod
    def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(self.rms_norm(hidden_states))


from .teacher_costs import TeacherCost


class TBoltController:
    def __init__(self, num_layers: int, cfg: TBoltConfig, teacher_cost=None):
        cfg.validate()
        self.num_layers = int(num_layers)
        self.teacher_cost = teacher_cost if teacher_cost is not None else TeacherCost(cfg)
        self.cfg = cfg
        self.records: List[TBoltRoutingRecord] = []
        self.valid_mask: Optional[torch.Tensor] = None
        self.training = False
        self.remaining_compute_budget: Optional[torch.Tensor] = None
        self.remaining_parameter_budget: Optional[torch.Tensor] = None
        self.soft_remaining_compute: Optional[torch.Tensor] = None
        self.soft_remaining_parameter: Optional[torch.Tensor] = None
        self.next_projection_layer = 0

        self.action_compute_cpu = torch.arange(
            cfg.num_actions, dtype=torch.float32
        )
        self.action_parameter_cpu = torch.cat([
            torch.zeros(1), torch.ones(cfg.max_executions)
        ]).float()

    def begin_forward(self, attention_mask: Optional[torch.Tensor], training: bool,
                      batch_size: Optional[int] = None,
                      seq_len: Optional[int] = None,
                      device: Optional[torch.device] = None) -> None:
        self.records = []
        self.training = bool(training)
        if attention_mask is None:
            if batch_size is None or seq_len is None or device is None:
                raise ValueError("Need attention_mask or batch_size/seq_len/device")
            self.valid_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        else:
            if attention_mask.ndim != 2:
                raise ValueError("T-BOLT expects the original 2-D attention_mask")
            self.valid_mask = attention_mask.bool()
        self.remaining_compute_budget = None
        self.remaining_parameter_budget = None
        self.soft_remaining_compute = None
        self.soft_remaining_parameter = None
        self.next_projection_layer = 0

    def current_temperature(self) -> float:
        return float(self.cfg.temperature)

    def probe_gate(self, layer_idx, gate):
        """Training-only counterfactual: replay all other decisions unchanged."""
        intervention = getattr(self, "probe_intervention", None)
        if intervention is None:
            return gate
        replay = getattr(self, "probe_replay", None)
        if replay is not None:
            gate = replay[layer_idx].clone()
        else:
            gate = gate.detach().clone()
        layer, token, action = intervention
        if layer_idx == layer:
            gate[0,token] = 0.
            gate[0,token,action] = 1.
        capture = getattr(self, "probe_capture", None)
        if capture is not None:
            capture[layer_idx] = gate.detach().clone()
        return gate

    @staticmethod
    def _force_padding_to_skip(x: torch.Tensor, valid_mask: torch.Tensor,
                               is_probs: bool) -> torch.Tensor:
        if valid_mask.all():
            return x
        out = x.clone()
        invalid = ~valid_mask
        if is_probs:
            out[invalid] = 0
            out[..., ACTION_SKIP][invalid] = 1
        else:
            out[invalid] = 0
            out[..., ACTION_SKIP][invalid] = 1
        return out

    @staticmethod
    def _survival_from_probs(probs: torch.Tensor) -> torch.Tensor:
        """Return S_j=P(A>=j), j=1..K, shape [...,K]."""
        positive = probs[..., 1:]
        return torch.flip(
            torch.cumsum(torch.flip(positive, dims=[-1]), dim=-1),
            dims=[-1],
        )

    @staticmethod
    def _probs_from_survival(survival: torch.Tensor) -> torch.Tensor:
        """Inverse transform from S_1..S_K to p_0..p_K."""
        p0 = 1.0 - survival[..., :1]
        if survival.shape[-1] == 1:
            return torch.cat([p0, survival], dim=-1)
        middle = survival[..., :-1] - survival[..., 1:]
        plast = survival[..., -1:]
        return torch.cat([p0, middle, plast], dim=-1)

    def project_layer_probabilities(self, layer_idx, raw_probs, valid_mask):
        """Allocate a feasible share of model-wide targets, then project tokens.

        Remaining amounts are measured in layer equivalents (one unit is all
        valid tokens at one layer), and stay in the autograd graph. No future
        layer logits, pilot forward, learned allocator or detached ledger is
        needed. The construction is sequential and therefore order-dependent.
        """
        if self.cfg.budget_scope == "layer":
            return self.project_probabilities(raw_probs, valid_mask)
        if layer_idx != self.next_projection_layer:
            raise RuntimeError("Global projection requires layers in order and begin_forward() before each forward")
        self.next_projection_layer += 1
        valid = valid_mask.float()
        count = valid.sum().clamp_min(1.0)
        work = raw_probs.float()
        if self.soft_remaining_parameter is None:
            self.soft_remaining_parameter = work.new_tensor(self.num_layers * self.cfg.parameter_budget_ratio)
            self.soft_remaining_compute = work.new_tensor(self.num_layers * self.cfg.compute_budget_ratio)
        K = self.cfg.max_executions
        # Remove accumulated FP32 roundoff at the feasible boundaries.
        p_left = self.soft_remaining_parameter.clamp(0.0, float(self.num_layers - layer_idx))
        c_left = torch.maximum(p_left, torch.minimum(self.soft_remaining_compute, K * p_left))
        future = float(self.num_layers - layer_idx - 1)
        raw_p = ((1.0 - work[..., 0]) * valid).sum() / count
        raw_c = ((work * self.action_compute_cpu.to(work.device)).sum(-1) * valid).sum() / count
        p_min = (p_left - future).clamp_min(0.0)
        p_max = p_left.clamp_max(1.0)
        target_p = torch.maximum(p_min, torch.minimum(raw_p, p_max))
        future_p = (p_left - target_p).clamp_min(0.0)
        c_min = torch.maximum(target_p, c_left - K * future_p)
        c_max = torch.minimum(K * target_p, c_left - future_p)
        target_c = torch.maximum(c_min, torch.minimum(raw_c, c_max))
        self.soft_remaining_parameter = p_left - target_p
        self.soft_remaining_compute = c_left - target_c
        return self.project_probabilities(raw_probs, valid_mask, target_p, target_c)

    def project_probabilities(
        self, raw_probs: torch.Tensor, valid_mask: torch.Tensor,
        target_parameter=None, target_compute=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project raw routing probabilities by closed-form budget construction.

        The projection has three differentiable stages.  First, it calibrates
        the active mass with a centered affine spread.  Second, it calibrates
        activation-weighted conditional depth means with another centered
        spread.  Third, it mixes each raw conditional distribution with an
        endpoint-supported anchor so its requested mean is exact.  No scalar
        root solver or detached optimization loop is used.
        """
        if raw_probs.ndim != 3 or raw_probs.shape[-1] != self.cfg.num_actions:
            raise ValueError(
                f"raw_probs must have shape [B,T,{self.cfg.num_actions}]"
            )
        raw_probs = self._force_padding_to_skip(raw_probs, valid_mask, True)

        # Projection statistics are computed in FP32 even when the router and
        # backbone use BF16/FP16.  This keeps the algebraic equalities accurate
        # while leaving the returned projected distribution differentiable.
        work_probs = raw_probs.float()
        valid_f = valid_mask.to(work_probs.dtype)
        count = valid_f.sum().clamp_min(1.0)
        K = int(self.cfg.max_executions)
        eps = max(float(self.cfg.eps), 1e-12)
        safety = float(self.cfg.projection_safety_margin)
        # Tensor targets preserve gradients through cross-layer allocation.
        rho_p = (work_probs.new_tensor(self.cfg.parameter_budget_ratio)
                 if target_parameter is None else target_parameter)
        rho_c = (work_probs.new_tensor(self.cfg.compute_budget_ratio)
                 if target_compute is None else target_compute)
        inf = torch.full_like(work_probs[..., 0], float("inf"))

        # ------------------------------------------------------------------
        # Stage 1: calibrate active-parameter mass.
        # ------------------------------------------------------------------
        positive = work_probs[..., 1:]
        raw_activation = positive.sum(-1)
        mean_activation = (raw_activation * valid_f).sum() / count
        activation_deviation = raw_activation - mean_activation
        positive_deviation = (activation_deviation > 0) & valid_mask
        negative_deviation = (activation_deviation < 0) & valid_mask

        upper_activation = torch.where(
            positive_deviation,
            (1.0 - rho_p) / activation_deviation.clamp_min(eps),
            inf,
        )
        lower_activation = torch.where(
            negative_deviation,
            rho_p / (-activation_deviation).clamp_min(eps),
            inf,
        )
        spread_p_max = torch.minimum(
            work_probs.new_tensor(1.0),
            torch.minimum(upper_activation.min(), lower_activation.min()),
        )
        spread_p = ((1.0 - safety) * spread_p_max).clamp(0.0, 1.0)

        projected_activation = rho_p + spread_p * activation_deviation
        projected_activation = torch.where(
            valid_mask, projected_activation, torch.zeros_like(projected_activation)
        ).clamp(0.0, 1.0)
        projected_activation = torch.where(rho_p <= 0, torch.zeros_like(projected_activation),
                                           torch.where(rho_p >= 1, valid_f, projected_activation))

        # The all-skip boundary and the K=1 case have no conditional-depth
        # repair.  The all-skip branch must still return the full K+1 action
        # vector, including zero probability for every positive depth.
        if K == 1:
            projected = torch.cat([
                (1.0 - projected_activation).unsqueeze(-1),
                projected_activation.unsqueeze(-1),
            ], dim=-1)
            projected = self._force_padding_to_skip(projected, valid_mask, True)
            return projected, spread_p, work_probs.new_zeros(())

        # ------------------------------------------------------------------
        # Stage 2: calibrate activation-weighted conditional means.
        # ------------------------------------------------------------------
        safe_activation = raw_activation.clamp_min(eps)
        conditional_raw = positive / safe_activation.unsqueeze(-1)
        conditional_raw = conditional_raw + (
            1.0 - raw_activation / safe_activation
        ).unsqueeze(-1) / float(K)
        conditional_raw = conditional_raw / conditional_raw.sum(
            -1, keepdim=True
        ).clamp_min(eps)

        depths = torch.arange(
            1, K + 1, device=work_probs.device, dtype=work_probs.dtype
        )
        raw_conditional_mean = (conditional_raw * depths).sum(-1)
        active_count = (projected_activation * valid_f).sum().clamp_min(eps)
        weighted_raw_mean = (
            projected_activation * raw_conditional_mean * valid_f
        ).sum() / active_count
        target_conditional_mean = (rho_c / rho_p.clamp_min(eps)).clamp(1.0, float(K))
        conditional_deviation = raw_conditional_mean - weighted_raw_mean
        positive_conditional_deviation = (
            (conditional_deviation > 0) & valid_mask
        )
        negative_conditional_deviation = (
            (conditional_deviation < 0) & valid_mask
        )

        upper_conditional = torch.where(
            positive_conditional_deviation,
            (float(K) - target_conditional_mean)
            / conditional_deviation.clamp_min(eps),
            inf,
        )
        lower_conditional = torch.where(
            negative_conditional_deviation,
            (target_conditional_mean - 1.0)
            / (-conditional_deviation).clamp_min(eps),
            inf,
        )
        spread_c_max = torch.minimum(
            work_probs.new_tensor(1.0),
            torch.minimum(upper_conditional.min(), lower_conditional.min()),
        )
        spread_c = ((1.0 - safety) * spread_c_max).clamp(0.0, 1.0)
        target_slot_mean = (
            target_conditional_mean + spread_c * conditional_deviation
        ).clamp(1.0, float(K))

        # ------------------------------------------------------------------
        # Stage 3: repair each conditional categorical distribution.
        # ------------------------------------------------------------------
        lower_repair = torch.where(
            (raw_conditional_mean > 1.0) & valid_mask,
            (target_slot_mean - 1.0)
            / (raw_conditional_mean - 1.0).clamp_min(eps),
            inf,
        )
        upper_repair = torch.where(
            (raw_conditional_mean < float(K)) & valid_mask,
            (float(K) - target_slot_mean)
            / (float(K) - raw_conditional_mean).clamp_min(eps),
            inf,
        )
        keep_raw_max = torch.minimum(
            torch.ones_like(raw_conditional_mean),
            torch.minimum(lower_repair, upper_repair),
        )
        keep_raw = ((1.0 - safety) * keep_raw_max).clamp(0.0, 1.0)
        keep_raw = torch.where(valid_mask, keep_raw, torch.zeros_like(keep_raw))
        anchor_mean = (
            target_slot_mean - keep_raw * raw_conditional_mean
        ) / (1.0 - keep_raw).clamp_min(eps)
        anchor_mean = anchor_mean.clamp(1.0, float(K))

        endpoint_anchor = torch.zeros_like(conditional_raw)
        endpoint_anchor[..., 0] = (float(K) - anchor_mean) / float(K - 1)
        endpoint_anchor[..., -1] = (anchor_mean - 1.0) / float(K - 1)
        repaired_conditional = (
            keep_raw.unsqueeze(-1) * conditional_raw
            + (1.0 - keep_raw).unsqueeze(-1) * endpoint_anchor
        )
        repaired_conditional = repaired_conditional / repaired_conditional.sum(
            -1, keepdim=True
        ).clamp_min(eps)

        projected = torch.cat([
            (1.0 - projected_activation).unsqueeze(-1),
            projected_activation.unsqueeze(-1) * repaired_conditional,
        ], dim=-1)
        projected = self._force_padding_to_skip(projected, valid_mask, True)
        return projected, spread_p, spread_c

    def training_gate(
        self, raw_logits: torch.Tensor, valid_mask: torch.Tensor, layer_idx: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tau = self.current_temperature()
        if self.cfg.force_action is not None:
            idx = torch.full(valid_mask.shape, int(self.cfg.force_action), dtype=torch.long, device=raw_logits.device)
            idx = torch.where(valid_mask, idx, torch.zeros_like(idx))
            hard = F.one_hot(idx, num_classes=self.cfg.num_actions).to(raw_logits.dtype)
            zero = raw_logits.new_tensor(0.0)
            return hard, hard, hard, idx, zero, zero
        raw_probs = torch.softmax(raw_logits / tau, dim=-1)
        raw_probs = self._force_padding_to_skip(raw_probs, valid_mask, True)
        probs, spread_p, spread_c = self.project_layer_probabilities(layer_idx, raw_probs, valid_mask)

        if self.cfg.use_gumbel:
            u = torch.rand_like(probs).clamp_(self.cfg.eps, 1.0 - self.cfg.eps)
            g = -torch.log(-torch.log(u))
            idx = (torch.log(probs.clamp_min(self.cfg.eps)) + g).argmax(-1)
        else:
            idx = probs.argmax(-1)
        hard = F.one_hot(idx, num_classes=self.cfg.num_actions).to(probs.dtype)
        # Hyperoptimization uses a genuinely differentiable soft-mixture surrogate.
        gate = probs if getattr(self, "hypergradient_soft_routing", False) else hard - probs.detach() + probs
        gate = self._force_padding_to_skip(gate, valid_mask, False)
        actions = gate.detach().argmax(-1)
        return raw_probs, probs, gate, actions, spread_p, spread_c

    def _ensure_remaining_budget(self, valid_mask: torch.Tensor) -> None:
        if self.remaining_compute_budget is not None:
            return
        if self.cfg.budget_scope == "global":
            # Integer targets must be jointly feasible, not independently rounded.
            # Python scalar arithmetic avoids unsupported FP64 NPU kernels and
            # FP32 rounding before floor. Transfer counts once per forward.
            slots = (valid_mask.sum(1) * self.num_layers).cpu().tolist()
            p = [math.floor(self.cfg.parameter_budget_ratio * n + 1e-9) for n in slots]
            c = [min(math.floor(self.cfg.compute_budget_ratio * n + 1e-9),
                     self.cfg.max_executions * active) for n, active in zip(slots, p)]
            self.remaining_parameter_budget = torch.tensor(p, device=valid_mask.device, dtype=torch.long)
            self.remaining_compute_budget = torch.tensor(c, device=valid_mask.device, dtype=torch.long)
        else:
            slots = valid_mask.sum(1).float() * float(self.num_layers)
            self.remaining_compute_budget = self.cfg.compute_budget_ratio * slots
            self.remaining_parameter_budget = self.cfg.parameter_budget_ratio * slots

    def _hard_actions_with_counts(self, logits, compute_count, parameter_count):
        """Greedy scores with exact, jointly feasible integer resource counts.

        Sort once on device and transfer once; there are no per-token device
        synchronizations. This is a feasible heuristic, not an optimal knapsack
        solver. Negative-gain actions may be necessary to attain the targets.
        """
        n, width = logits.shape
        K = width - 1
        if not (0 <= parameter_count <= n and parameter_count <= compute_count <= K * parameter_count):
            raise ValueError("Infeasible integer routing counts")
        actions = [0] * n
        if parameter_count == 0:
            return torch.tensor(actions, device=logits.device, dtype=torch.long)
        gain = logits[:, 1:].max(-1).values - logits[:, 0]
        order = torch.argsort(gain, descending=True)[:parameter_count]
        rows = torch.cat((order[:, None], logits[order]), dim=1).cpu().tolist()
        remaining = compute_count
        for j, row in enumerate(rows):
            future = parameter_count - j - 1
            lower = max(1, remaining - K * future)
            upper = min(K, remaining - future)
            action = max(range(lower, upper + 1), key=lambda k: row[k + 1])
            actions[int(row[0])] = action
            remaining -= action
        return torch.tensor(actions, device=logits.device, dtype=torch.long)

    def _hard_actions_under_caps(
        self, logits: torch.Tensor, compute_cap: int, parameter_cap: int
    ) -> torch.Tensor:
        """Greedy multiple-choice projection for arbitrary actions 0..K."""
        n = logits.shape[0]
        actions = torch.zeros(n, dtype=torch.long, device=logits.device)
        if n == 0 or compute_cap <= 0 or parameter_cap <= 0:
            return actions

        compute_cap = min(max(int(compute_cap), 0), self.cfg.max_executions * n)
        parameter_cap = min(max(int(parameter_cap), 0), n)

        best_non_skip = logits[:, 1:].max(-1).values
        gain = best_non_skip - logits[:, 0]
        order = torch.argsort(gain, descending=True)
        # Action k costs k compute units and one active-parameter unit (k>0).
        # While rem_p>0 the feasible actions are exactly 0..min(rem_c,K).
        # Precompute their first-argmax choices on the original device, preserving
        # its gain ordering and tie behavior. Transfer once instead of launching
        # tiny kernels and synchronizing several times for every visited token.
        choices = torch.stack([
            logits[:, :cap + 1].argmax(-1)
            for cap in range(1, self.cfg.max_executions + 1)
        ], dim=1)
        ranked = torch.cat((order[:, None], choices[order]), dim=1).cpu().tolist()
        selected = [ACTION_SKIP] * n
        rem_c, rem_p = compute_cap, parameter_cap
        for row in ranked:
            i = row[0]
            a = row[min(rem_c, self.cfg.max_executions)]
            selected[i] = a
            rem_c -= a
            rem_p -= int(a != ACTION_SKIP)
            if rem_c <= 0 or rem_p <= 0:
                break
        return torch.tensor(selected, dtype=torch.long, device=logits.device)

    @torch.no_grad()
    def eval_actions(
        self, layer_idx: int, raw_logits: torch.Tensor, valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cfg.force_action is not None:
            actions = torch.full(valid_mask.shape, int(self.cfg.force_action), dtype=torch.long, device=raw_logits.device)
            actions = torch.where(valid_mask, actions, torch.zeros_like(actions))
            probs = F.one_hot(actions, num_classes=self.cfg.num_actions).to(raw_logits.dtype)
            zero = raw_logits.new_tensor(0.0)
            return probs, probs, actions, zero, zero
        raw_probs = torch.softmax(raw_logits / self.current_temperature(), dim=-1)
        raw_probs = self._force_padding_to_skip(raw_probs, valid_mask, True)
        probs, spread_p, spread_c = self.project_layer_probabilities(layer_idx, raw_probs, valid_mask)

        bsz, seq_len = valid_mask.shape
        actions = torch.zeros((bsz, seq_len), dtype=torch.long, device=raw_logits.device)
        self._ensure_remaining_budget(valid_mask)
        assert self.remaining_compute_budget is not None
        assert self.remaining_parameter_budget is not None
        remaining_layers = max(1, self.num_layers - int(layer_idx))

        for b in range(bsz):
            idx = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            local = torch.log(probs[b, idx].clamp_min(self.cfg.eps))
            if self.cfg.enforce_hard_budget:
                if self.cfg.budget_scope == "global":
                    # Round the preferred layer usage, preserving a feasible
                    # completion in the later layers. The final layer exhausts
                    # the jointly rounded global targets exactly.
                    n = idx.numel()
                    future = n * (remaining_layers - 1)
                    p_left = int(self.remaining_parameter_budget[b])
                    c_left = int(self.remaining_compute_budget[b])
                    preferred_p = float((1.0 - probs[b, idx, 0]).sum())
                    preferred_c = float((probs[b, idx] * self.action_compute_cpu.to(probs.device)).sum())
                    pcount = min(min(n, p_left), max(max(0, p_left - future), math.floor(preferred_p + 0.5)))
                    future_p = p_left - pcount
                    cmin = max(pcount, c_left - self.cfg.max_executions * future_p)
                    cmax = min(self.cfg.max_executions * pcount, c_left - future_p)
                    ccount = min(cmax, max(cmin, math.floor(preferred_c + 0.5)))
                    chosen = self._hard_actions_with_counts(local, ccount, pcount)
                else:
                    ccap = int(math.floor(float(self.remaining_compute_budget[b]) / remaining_layers + 1e-9))
                    pcap = int(math.floor(float(self.remaining_parameter_budget[b]) / remaining_layers + 1e-9))
                    chosen = self._hard_actions_under_caps(local, ccap, pcap)
            else:
                chosen = local.argmax(-1)
            actions[b, idx] = chosen
            spent_c = int(chosen.sum())
            spent_p = int(chosen.gt(0).sum())
            self.remaining_compute_budget[b] = torch.clamp(self.remaining_compute_budget[b] - spent_c, min=0.0)
            self.remaining_parameter_budget[b] = torch.clamp(self.remaining_parameter_budget[b] - spent_p, min=0.0)

        return raw_probs, probs, actions, spread_p, spread_c

    def record(self, *, layer_idx: int, raw_probs: torch.Tensor, probs: torch.Tensor,
               hard_actions: torch.Tensor, block_influence: torch.Tensor,
               valid_mask: torch.Tensor, projection_spread_p: torch.Tensor,
               projection_spread_c: torch.Tensor, dense_passes: int,
               hidden_cosine_drift: torch.Tensor,
               hidden_relative_drift: torch.Tensor,
               hidden_update_ratio: torch.Tensor,
               hidden_norm_ratio: torch.Tensor,
               diagnostic_depth_mask: torch.Tensor, predicted_gain=None) -> None:
        self.records.append(TBoltRoutingRecord(
            layer_idx=int(layer_idx), raw_probs=raw_probs, probs=probs,
            hard_actions=hard_actions, block_influence=block_influence,
            valid_mask=valid_mask, projection_spread_p=projection_spread_p,
            projection_spread_c=projection_spread_c, dense_passes=int(dense_passes),
            hidden_cosine_drift=hidden_cosine_drift.detach(),
            hidden_relative_drift=hidden_relative_drift.detach(),
            hidden_update_ratio=hidden_update_ratio.detach(),
            hidden_norm_ratio=hidden_norm_ratio.detach(),
            diagnostic_depth_mask=diagnostic_depth_mask.detach(), predicted_gain=predicted_gain,
        ))

    def finalize(self) -> TBoltStats:
        if not self.records:
            raise RuntimeError("No routing records were collected")
        recs = sorted(self.records, key=lambda r: r.layer_idx)
        raw_probs = torch.stack([r.raw_probs for r in recs], 0)
        probs = torch.stack([r.probs for r in recs], 0)
        actions = torch.stack([r.hard_actions for r in recs], 0)
        bi = torch.stack([r.block_influence for r in recs], 0)
        valid = torch.stack([r.valid_mask for r in recs], 0)
        spread_p = torch.stack([r.projection_spread_p for r in recs], 0)
        spread_c = torch.stack([r.projection_spread_c for r in recs], 0)
        hidden_cosine_drift = torch.stack([r.hidden_cosine_drift for r in recs], 0)
        hidden_relative_drift = torch.stack([r.hidden_relative_drift for r in recs], 0)
        hidden_update_ratio = torch.stack([r.hidden_update_ratio for r in recs], 0)
        hidden_norm_ratio = torch.stack([r.hidden_norm_ratio for r in recs], 0)
        diagnostic_depth_mask = torch.stack([r.diagnostic_depth_mask for r in recs], 0)
        valid_f = valid.to(probs.dtype)
        denom = valid_f.sum().clamp_min(1.0)

        # Construct and normalize teacher costs in FP32, including under AMP.
        teacher_valid = valid.float()
        teacher_denom = teacher_valid.sum().clamp_min(1.0)
        # Cosine roundoff can make 1-cos slightly negative. The affine cost
        # bounds require nonnegative influence, hence 0 <= importance <= 1.
        teacher_bi = bi.float().clamp_min(0.0)
        mean_bi = (teacher_bi * teacher_valid).sum() / teacher_denom
        importance = teacher_bi / (teacher_bi + mean_bi.detach() + self.cfg.eps)
        teacher_importance = importance.detach() if self.cfg.detach_teacher else importance

        K = self.cfg.max_executions
        predicted_gain = (torch.stack([r.predicted_gain for r in recs], 0)
                          if self.teacher_cost.gain_predictor is not None else None)
        normalized_costs = self.teacher_cost(teacher_importance, predicted_gain)
        teacher_routing_loss = ((probs.float() * normalized_costs).sum(-1)
                        .masked_fill(~valid.bool(), 0.0).sum() / teacher_denom)

        c = self.action_compute_cpu.to(probs.device, probs.dtype)
        q = self.action_parameter_cpu.to(probs.device, probs.dtype)
        exp_c = (probs * c).sum(-1)
        exp_p = (probs * q).sum(-1)
        raw_c = (raw_probs * c).sum(-1)
        raw_p = (raw_probs * q).sum(-1)
        expected_compute_ratio = (exp_c * valid_f).sum() / denom
        expected_parameter_ratio = (exp_p * valid_f).sum() / denom
        raw_expected_compute_ratio = (raw_c * valid_f).sum() / denom
        raw_expected_parameter_ratio = (raw_p * valid_f).sum() / denom
        hard_compute_ratio = (c[actions] * valid_f).sum() / denom
        hard_parameter_ratio = (q[actions] * valid_f).sum() / denom

        # ------------------------------------------------------------------
        # Survival-space projection consistency (main router/projection fix).
        # ------------------------------------------------------------------
        # The projection is naturally expressed in cumulative survival masses
        # S_j=P(A>=j).  Train the RAW router to reproduce the feasible projected
        # survival profile rather than continually relying on the projection.
        # The projected profile is a stop-gradient teacher; otherwise gradients
        # through both sides can cancel the intended consistency signal.
        raw_survival = self._survival_from_probs(raw_probs)
        projected_survival_target = self._survival_from_probs(probs).detach()
        survival_sq_error = (raw_survival - projected_survival_target).square()
        survival_consistency_loss = (
            survival_sq_error * valid_f.unsqueeze(-1)
        ).sum() / (denom * float(max(K, 1)))

        # The target ratios are equalities.  Penalize signed under-use and
        # over-use of the RAW router, normalized by the requested budgets; the
        # projected probabilities already satisfy both equalities by
        # construction.
        compute_budget_relative_mismatch = (
            raw_expected_compute_ratio - self.cfg.compute_budget_ratio
        ) / max(self.cfg.compute_budget_ratio, self.cfg.eps)
        parameter_budget_relative_mismatch = (
            raw_expected_parameter_ratio - self.cfg.parameter_budget_ratio
        ) / max(self.cfg.parameter_budget_ratio, self.cfg.eps)

        compute_budget_loss = compute_budget_relative_mismatch.square()
        parameter_budget_loss = parameter_budget_relative_mismatch.square()

        entropy = -(probs * torch.log(probs.clamp_min(self.cfg.eps))).sum(-1)
        entropy_loss = (entropy * valid_f).sum() / denom
        aux_loss = (
            self.cfg.teacher_routing_weight * teacher_routing_loss
            + self.cfg.survival_consistency_weight * survival_consistency_loss
            + self.cfg.compute_budget_weight * compute_budget_loss
            + self.cfg.parameter_budget_weight * parameter_budget_loss
            + self.cfg.entropy_weight * entropy_loss
        )
        realized_dense_pass_ratio = probs.new_tensor(
            sum(r.dense_passes for r in recs) / max(len(recs), 1)
        )

        return TBoltStats(
            aux_loss=aux_loss,
            teacher_routing_loss=teacher_routing_loss,
            survival_consistency_loss=survival_consistency_loss,
            compute_budget_loss=compute_budget_loss,
            parameter_budget_loss=parameter_budget_loss,
            entropy_loss=entropy_loss,
            compute_budget_relative_mismatch=compute_budget_relative_mismatch,
            parameter_budget_relative_mismatch=parameter_budget_relative_mismatch,
            expected_compute_ratio=expected_compute_ratio,
            expected_parameter_ratio=expected_parameter_ratio,
            raw_expected_compute_ratio=raw_expected_compute_ratio,
            raw_expected_parameter_ratio=raw_expected_parameter_ratio,
            hard_token_compute_ratio=hard_compute_ratio,
            hard_token_parameter_ratio=hard_parameter_ratio,
            realized_dense_pass_ratio=realized_dense_pass_ratio,
            projection_spread_p_mean=spread_p.mean(),
            projection_spread_c_mean=spread_c.mean(),
            projection_spread_p=spread_p,
            projection_spread_c=spread_c,
            dense_passes_per_layer=probs.new_tensor(
                [float(r.dense_passes) for r in recs]
            ),
            block_influence=bi,
            token_importance=importance,
            raw_action_probs=raw_probs,
            action_probs=probs,
            hard_actions=actions,
            valid_mask=valid,
            hidden_cosine_drift=hidden_cosine_drift,
            hidden_relative_drift=hidden_relative_drift,
            hidden_update_ratio=hidden_update_ratio,
            hidden_norm_ratio=hidden_norm_ratio,
            diagnostic_depth_mask=diagnostic_depth_mask, teacher_costs=normalized_costs.detach(),
        )


# -----------------------------------------------------------------------------
# Wrapped decoder layer and causal LM
# -----------------------------------------------------------------------------

def _hidden_from_layer_output(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"Unsupported decoder-layer output type: {type(output)!r}")


def _replace_layer_hidden(template: Any, hidden: torch.Tensor) -> Any:
    if torch.is_tensor(template):
        return hidden
    if isinstance(template, tuple):
        return (hidden,) + tuple(template[1:])
    if isinstance(template, list):
        return [hidden] + list(template[1:])
    # Most HF decoder layers return Tensor/tuple. Fallback to hidden tensor.
    return hidden


def _mix_recursive_candidates(candidates: Sequence[torch.Tensor], gate: torch.Tensor) -> torch.Tensor:
    """Weighted sum without materializing two [B,T,K+1,D] tensors."""
    dtype = candidates[0].dtype
    accum_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    weights = gate.to(dtype=dtype)
    mixed = candidates[0] * weights[..., 0].unsqueeze(-1)
    mixed = mixed.to(accum_dtype)
    for depth, candidate in enumerate(candidates[1:], 1):
        mixed = mixed + (candidate * weights[..., depth].unsqueeze(-1)).to(accum_dtype)
    return mixed.to(dtype)


class TBoltDecoderLayer(nn.Module):
    def __init__(self, base_layer: nn.Module, layer_idx: int, hidden_size: int,
                 controller: TBoltController, cfg: TBoltConfig):
        super().__init__()
        self.base_layer = base_layer
        self.layer_idx = int(layer_idx)
        self.controller = controller
        self.cfg = cfg

        # TBoltRouter is created after the pretrained backbone has already been
        # loaded with ``torch_dtype`` (e.g. bfloat16).  Newly constructed
        # nn.Linear modules default to float32, which would otherwise cause
        #     RuntimeError: mat1 and mat2 must have the same dtype
        # when BF16 hidden states enter an FP32 router.  Initialize first, then
        # explicitly align the router with this decoder layer's floating-point
        # parameter dtype/device.  Subsequent ``model.to(device)`` calls move
        # both backbone and router together.
        self.router = TBoltRouter(hidden_size, cfg)
        reference_param = next(
            (p for p in base_layer.parameters() if p.is_floating_point()),
            None,
        )
        if reference_param is not None:
            self.router.to(
                device=reference_param.device,
                dtype=reference_param.dtype,
            )

        # ReZero-style learnable gates for EXTRA recursive passes only.
        # alpha_{l,j}=0 at initialization makes every j>=2 update an identity
        # refinement around h^(1), while the first block execution remains the
        # exact pretrained computation.  One scalar is learned independently
        # for each physical layer and extra recursion depth.
        if (
            cfg.recursive_residual_scaling == "learnable_rezero"
            and cfg.max_executions >= 2
        ):
            gate_device = (
                reference_param.device if reference_param is not None else torch.device("cpu")
            )
            self.recursive_residual_gates = nn.Parameter(
                torch.full(
                    (cfg.max_executions - 1,),
                    float(cfg.recursive_residual_learnable_init),
                    dtype=torch.float32,
                    device=gate_device,
                )
            )
        else:
            self.register_parameter("recursive_residual_gates", None)

    def _call_base(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        # Cache must remain disabled for recursion at the same token positions.
        if "use_cache" in kwargs:
            kwargs = dict(kwargs)
            # use_cache is a top-level model option and is not accepted by
            # every Hugging Face decoder-layer implementation. The enclosing
            # model is already called with use_cache=False, so remove it before
            # invoking a layer directly.
            kwargs.pop("use_cache", None)
        if self.training and torch.is_grad_enabled() and getattr(self, "activation_checkpointing", False):
            # Recompute only the underlying decoder. Replaying our outer forward
            # would repeat controller.record() and corrupt routing statistics.
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.base_layer, hidden_states, *args,
                              use_reentrant=False, preserve_rng_state=True, **kwargs)
        return self.base_layer(hidden_states, *args, **kwargs)

    def _apply_recursive_step(
        self, current: torch.Tensor, raw_next: torch.Tensor, depth: int
    ) -> torch.Tensor:
        """Keep pass 1 exact; damp only extra recursive passes j>=2."""
        if depth <= 1:
            return raw_next

        if self.cfg.recursive_residual_scaling == "learnable_rezero":
            if self.recursive_residual_gates is None:
                raise RuntimeError("learnable_rezero selected but recursive gates are missing")
            gate_idx = int(depth) - 2
            if not (0 <= gate_idx < self.recursive_residual_gates.numel()):
                raise IndexError(f"invalid recursive depth {depth}")
            # Compute the update in FP32. Native training keeps FP32 gates;
            # DeepSpeed native mixed precision uses model-dtype gates and
            # FP32 optimizer master weights.
            alpha_lj = self.recursive_residual_gates[gate_idx]
            delta = raw_next - current
            scaled_delta = (alpha_lj * delta.float()).to(dtype=current.dtype)
            return current + scaled_delta

        eps_j = self.cfg.recursive_residual_scale(depth)
        return current + eps_j * (raw_next - current)

    def _hidden_drift_diagnostics(
        self, candidates: Sequence[torch.Tensor], valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return per-depth scalar drift diagnostics without retaining graphs."""
        K = self.cfg.max_executions
        device = candidates[0].device
        dtype = torch.float32
        cos_drift = torch.zeros(K + 1, device=device, dtype=dtype)
        rel_drift = torch.zeros(K + 1, device=device, dtype=dtype)
        update_ratio = torch.zeros(K + 1, device=device, dtype=dtype)
        norm_ratio = torch.zeros(K + 1, device=device, dtype=dtype)
        depth_mask = torch.zeros(K + 1, device=device, dtype=torch.bool)
        if len(candidates) <= 1:
            return cos_drift, rel_drift, update_ratio, norm_ratio, depth_mask

        valid = valid_mask.bool()
        valid_f = valid.float()
        denom = valid_f.sum().clamp_min(1.0)
        once = candidates[1].detach().float()
        once_norm = once.norm(dim=-1).clamp_min(self.cfg.eps)

        for j in range(1, min(len(candidates), K + 1)):
            cur = candidates[j].detach().float()
            prev = candidates[j - 1].detach().float()
            cos = 1.0 - F.cosine_similarity(cur, once, dim=-1, eps=self.cfg.eps)
            rel = (cur - once).norm(dim=-1) / once_norm
            upd = (cur - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(self.cfg.eps)
            nr = cur.norm(dim=-1) / once_norm
            cos_drift[j] = (cos * valid_f).sum() / denom
            rel_drift[j] = (rel * valid_f).sum() / denom
            update_ratio[j] = (upd * valid_f).sum() / denom
            norm_ratio[j] = (nr * valid_f).sum() / denom
            depth_mask[j] = True
        return cos_drift, rel_drift, update_ratio, norm_ratio, depth_mask

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if self.controller.valid_mask is None:
            raise RuntimeError("controller.begin_forward() was not called")
        valid_mask = self.controller.valid_mask

        # Normally this is already guaranteed by __init__.  The check below
        # also handles unusual cases where an external caller changes backbone
        # dtype after wrapping the model without converting the router.
        router_param = next(self.router.parameters(), None)
        if (
            not getattr(self, "deepspeed_managed", False)
            and router_param is not None
            and (
                router_param.dtype != hidden_states.dtype
                or router_param.device != hidden_states.device
            )
        ):
            self.router.to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        raw_logits = self.router(hidden_states)
        collect_statistics = self.training or getattr(self.controller, "collect_statistics", True)
        predicted_gain = None
        predictor = self.controller.teacher_cost.gain_predictor
        if collect_statistics and predictor is not None:
            with torch.no_grad():
                features = predictor.features(hidden_states, self.layer_idx, self.controller.num_layers)
                predicted_gain = predictor(features).detach()
                capture = getattr(self.controller, "probe_features", None)
                if capture is not None:
                    capture[self.layer_idx] = features

        if self.training:
            raw_probs, probs, gate, actions, spread_p, spread_c = self.controller.training_gate(
                raw_logits, valid_mask, self.layer_idx
            )
            gate = self.controller.probe_gate(self.layer_idx, gate)
            actions = gate.detach().argmax(-1)
            candidates = [hidden_states]
            current = hidden_states
            template = None
            for depth in range(1, self.cfg.max_executions + 1):
                out = self._call_base(current, *args, **kwargs)
                if template is None:
                    template = out
                raw_next = _hidden_from_layer_output(out)
                current = self._apply_recursive_step(current, raw_next, depth)
                candidates.append(current)

            once = candidates[1]
            bi = 1.0 - F.cosine_similarity(
                hidden_states.float(), once.float(), dim=-1, eps=self.cfg.eps
            )
            if self.cfg.detach_teacher:
                bi = bi.detach()

            mixed = _mix_recursive_candidates(candidates, gate)
            drift = self._hidden_drift_diagnostics(candidates, valid_mask)
            self.controller.record(
                layer_idx=self.layer_idx, raw_probs=raw_probs, probs=probs,
                hard_actions=actions, block_influence=bi, valid_mask=valid_mask,
                projection_spread_p=spread_p, projection_spread_c=spread_c,
                dense_passes=self.cfg.max_executions,
                hidden_cosine_drift=drift[0], hidden_relative_drift=drift[1],
                hidden_update_ratio=drift[2], hidden_norm_ratio=drift[3],
                diagnostic_depth_mask=drift[4], predicted_gain=predicted_gain,
            )
            assert template is not None
            return _replace_layer_hidden(template, mixed)

        raw_probs, probs, actions, spread_p, spread_c = self.controller.eval_actions(
            self.layer_idx, raw_logits, valid_mask
        )
        max_selected = int(actions.max().item()) if actions.numel() else 0
        mixed = hidden_states.clone()
        current = hidden_states
        template = None
        bi = torch.zeros_like(valid_mask, dtype=hidden_states.dtype) if collect_statistics else None
        candidates = [hidden_states] if collect_statistics else None

        for k in range(1, max_selected + 1):
            out = self._call_base(current, *args, **kwargs)
            if template is None:
                template = out
            raw_next = _hidden_from_layer_output(out)
            current = self._apply_recursive_step(current, raw_next, k)
            if collect_statistics:
                candidates.append(current)
            if collect_statistics and k == 1:
                bi = 1.0 - F.cosine_similarity(
                    hidden_states.float(), current.float(), dim=-1, eps=self.cfg.eps
                )
            choose = (actions == k).unsqueeze(-1)
            mixed = torch.where(choose, current, mixed)

        if collect_statistics:
            drift = self._hidden_drift_diagnostics(candidates, valid_mask)
            self.controller.record(
                layer_idx=self.layer_idx, raw_probs=raw_probs, probs=probs,
                hard_actions=actions, block_influence=bi.detach(), valid_mask=valid_mask,
                projection_spread_p=spread_p, projection_spread_c=spread_c,
                dense_passes=max_selected,
                hidden_cosine_drift=drift[0], hidden_relative_drift=drift[1],
                hidden_update_ratio=drift[2], hidden_norm_ratio=drift[3],
                diagnostic_depth_mask=drift[4], predicted_gain=predicted_gain,
            )
        if template is None:
            # With no base-layer output template (all tokens skipped),
            # fall back to the tensor contract used by the current backbones.
            return mixed
        return _replace_layer_hidden(template, mixed)


class TBoltForCausalLM(DepthCausalLM):
    """T-BOLT: Token-aware, Budget-constrained, Optimal-transport-inspired Looped Transformer.

    The backbone is selected by model_name; layer discovery and wrapping are
    shared across supported architectures. Execution must still be validated for the selected backbone and Transformers version.
    """

    method_name = "tbolt"
    requires_prefix_scoring = True
    supports_zero3 = True

    @property
    def auxiliary_loss_scale(self):
        return self.depth_config.aux_weight

    def set_activation_checkpointing(self, enabled):
        super().set_activation_checkpointing(enabled)
        for module in self.modules():
            if isinstance(module, TBoltDecoderLayer):
                module.activation_checkpointing = enabled

    def decoder_usage(self):
        records = self.controller.records
        if not records:
            return None
        return records[0].valid_mask, [(r.layer_idx, r.hard_actions.gt(0) * r.valid_mask) for r in records]

    def __init__(
        self,
        base_model: nn.Module,
        cfg: TBoltConfig,
        model_layer_path: Optional[str] = None,
    ):
        super().__init__(base_model, cfg, model_layer_path)
        layers = self._resolve_layers(base_model, model_layer_path)
        self.reference_layer_parameter_counts = [sum(p.numel() for p in layer.parameters()) for layer in layers]
        hidden_size = self._resolve_hidden_size(base_model)
        self.teacher_cost = TeacherCost(cfg)
        self.controller = TBoltController(len(layers), cfg, self.teacher_cost)
        for i, layer in enumerate(list(layers)):
            layers[i] = TBoltDecoderLayer(
                layer, i, hidden_size, self.controller, cfg
            )
        if cfg.disable_cache and hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False

    @staticmethod
    def _resolve_layers(
        model: nn.Module,
        model_layer_path: Optional[str] = None,
    ) -> nn.ModuleList:
        def resolve(path: str) -> Any:
            obj: Any = model
            for name in path.strip(".").split("."):
                if not name:
                    continue
                if not hasattr(obj, name):
                    raise AttributeError(
                        f"Model layer path '{path}' failed at component '{name}'"
                    )
                obj = getattr(obj, name)
            return obj

        if model_layer_path:
            layers = resolve(model_layer_path)
            if not isinstance(layers, nn.ModuleList):
                raise TypeError(
                    f"Model layer path '{model_layer_path}' resolved to "
                    f"{type(layers).__name__}, expected torch.nn.ModuleList"
                )
            return layers

        candidates = [
            ("model", "layers"),
            ("model", "model", "layers"),
            ("model", "decoder", "layers"),
            ("decoder", "layers"),
            ("transformer", "h"),
            ("transformer", "layers"),
            ("backbone", "layers"),
        ]
        for path in candidates:
            obj: Any = model
            ok = True
            for name in path:
                if not hasattr(obj, name):
                    ok = False
                    break
                obj = getattr(obj, name)
            if ok and isinstance(obj, nn.ModuleList):
                return obj
        tried = ", ".join(".".join(path) for path in candidates)
        raise AttributeError(
            "Could not locate a decoder-layer ModuleList automatically. "
            f"Tried: {tried}. Pass --model-layer-path with the dotted path "
            "to the backbone's decoder layers."
        )

    @staticmethod
    def _resolve_hidden_size(model: nn.Module) -> int:
        config = getattr(model, "config", None)
        for name in ("hidden_size", "d_model", "n_embd", "embedding_size"):
            value = getattr(config, name, None)
            if value is not None:
                return int(value)
        raise AttributeError(
            "Could not infer the model hidden size from config. Expected one "
            "of hidden_size, d_model, n_embd, or embedding_size."
        )


    def router_parameters(self) -> Iterable[nn.Parameter]:
        for m in self.modules():
            if isinstance(m, TBoltRouter):
                yield from m.parameters()

    def recursive_residual_parameters(self) -> Iterable[nn.Parameter]:
        """Yield ReZero-style recursive residual gates, when enabled."""
        for m in self.modules():
            if isinstance(m, TBoltDecoderLayer):
                gates = getattr(m, "recursive_residual_gates", None)
                if gates is not None:
                    yield gates

    def recursive_residual_scale_metrics(self) -> Dict[str, float]:
        """Return per-layer/depth and aggregate learned ReZero gate values."""
        # Logging runs on every rank. ZeRO-3 parameters outside forward must
        # be explicitly gathered, even when only rank 0 writes the metrics.
        with ExitStack() as stack:
            gates = list(self.recursive_residual_parameters())
            if any(hasattr(p, "ds_id") for p in gates):
                from deepspeed.zero import GatheredParameters
                stack.enter_context(GatheredParameters(gates, modifier_rank=None))
            return self._recursive_residual_scale_metrics()

    def _recursive_residual_scale_metrics(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        by_depth: Dict[int, List[float]] = {}
        layer_sums: List[float] = []
        for m in self.modules():
            if not isinstance(m, TBoltDecoderLayer):
                continue
            gates = getattr(m, "recursive_residual_gates", None)
            if gates is None:
                continue
            vals = gates.detach().float().cpu()
            layer_sum = 0.0
            for idx, value in enumerate(vals.tolist()):
                depth = idx + 2
                v = float(value)
                out[f"recursion/layer_{m.layer_idx}_learned_scale_j{depth}"] = v
                by_depth.setdefault(depth, []).append(v)
                layer_sum += v
            out[f"recursion/layer_{m.layer_idx}_learned_scale_sum_extra"] = layer_sum
            layer_sums.append(layer_sum)

        for depth, values in sorted(by_depth.items()):
            x = torch.tensor(values, dtype=torch.float32)
            out[f"recursion/learned_scale_j{depth}_mean"] = float(x.mean())
            out[f"recursion/learned_scale_j{depth}_std"] = float(x.std(unbiased=False))
            out[f"recursion/learned_scale_j{depth}_min"] = float(x.min())
            out[f"recursion/learned_scale_j{depth}_max"] = float(x.max())
        if layer_sums:
            x = torch.tensor(layer_sums, dtype=torch.float32)
            out["recursion/learned_scale_sum_extra_mean"] = float(x.mean())
            out["recursion/learned_scale_sum_extra_std"] = float(x.std(unbiased=False))
        return out

    def teacher_parameters(self):
        return self.teacher_cost.parameters()

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        excluded_ids = {id(p) for p in self.router_parameters()}
        excluded_ids.update(id(p) for p in self.recursive_residual_parameters())
        excluded_ids.update(id(p) for p in self.teacher_parameters())
        for p in self.parameters():
            if id(p) not in excluded_ids:
                yield p

    def training_log(self, step, metrics):
        m = metrics
        msg = (
            f"step={step} loss={m['train/loss']:.6f} "
            f"lm={m['train/lm_loss']:.6f} aux={m['tbolt_aux_loss']:.6f} "
            f"tgr={m['tbolt_teacher_routing_loss']:.6f} "
            f"surv={m['tbolt_survival_consistency_loss']:.6f} "
            f"C_loss={m['tbolt_compute_budget_loss']:.6f} "
            f"P_loss={m['tbolt_parameter_budget_loss']:.6f} "
            f"H_loss={m['tbolt_entropy_loss']:.6f} "
            f"Ecompute={m['tbolt_expected_compute_ratio']:.4f} "
            f"Eparam={m['tbolt_expected_parameter_ratio']:.4f} "
            f"RawC={m['tbolt_raw_expected_compute_ratio']:.4f} "
            f"RawP={m['tbolt_raw_expected_parameter_ratio']:.4f} "
            f"chiP={m['tbolt_projection_spread_p_mean']:.4f} "
            f"chiC={m['tbolt_projection_spread_c_mean']:.4f}"
        )
        return msg

    def training_metrics(self, stats):
        """T-BOLT-only training diagnostics; called collectively on all ranks."""
        cfg, model = self.depth_config, self
        teacher_offset, teacher_upper, teacher_scale = self.teacher_cost.normalization
        m = {
            "aux/teacher_routing_affine_offset": teacher_offset,
            "aux/teacher_routing_raw_cost_upper": teacher_upper,
            "aux/teacher_routing_affine_scale": teacher_scale,
            "aux/teacher_routing_raw_gradient_multiplier": 1.0 / teacher_scale,
            "train/num_actions": int(cfg.num_actions),
            "train/compute_budget_ratio": float(cfg.compute_budget_ratio),
            "train/parameter_budget_ratio": float(cfg.parameter_budget_ratio),
            "train/router_init_once_probability": float(cfg.router_init_once_probability),
            "train/router_init_once_bias_effective": float(cfg.effective_router_init_once_bias()),
            "train/repeat_importance_reward": float(cfg.repeat_importance_reward),
            "train/repeat_penalty": 0.0,
            "train/survival_consistency_weight": float(cfg.survival_consistency_weight),
            "train/marginal_utility_decay_exponent": float(cfg.marginal_utility_decay_exponent),
            "train/recursive_residual_scale_budget": float(cfg.recursive_residual_scale_budget),
            "train/recursive_residual_scale_exponent": float(cfg.recursive_residual_scale_exponent),
            "train/projection_safety_margin": float(cfg.projection_safety_margin),
        }
        m.update(self.teacher_cost.metrics())
        coefficients = {k: float(v.detach().cpu()) for k,v in self.teacher_cost.values().items()}
        for old, key in (("repeat_importance_reward", "gamma"), ("repeat_penalty", "kappa"),
                         ("marginal_utility_decay_exponent", "eta")):
            if key in coefficients and self.teacher_cost.kan is None:
                m[f"train/{old}"] = coefficients[key]
        # Equation-independent cost diagnostics avoid labeling another equation as power decay.
        if self.teacher_cost.gain_predictor is None:
            with torch.no_grad():
                normalized = self.teacher_cost(torch.tensor([0., 1.], device=next(self.parameters()).device))
            for j in range(cfg.num_actions):
                m[f"teacher/cost_s0_k{j}"] = float(normalized[0,j])
                m[f"teacher/cost_s1_k{j}"] = float(normalized[1,j])
        if stats.teacher_costs is not None:
            valid_costs = stats.teacher_costs[stats.valid_mask.bool()]
            if valid_costs.numel():
                for j in range(cfg.num_actions):
                    m[f"teacher/cost_mean_k{j}"] = float(valid_costs[:,j].mean())
                    if j >= 2:
                        m[f"teacher/marginal_cost_mean_k{j}"] = float((valid_costs[:,j]-valid_costs[:,j-1]).mean())
        for j in range(2, cfg.max_executions + 1):
            if cfg.teacher_cost in {"power", "exponential", "quadratic"}:
                decay_j = self.teacher_cost.equation.decay(j, coefficients["eta"])
                m[f"dmu/marginal_decay_j{j}"] = decay_j
                m[f"dmu/cumulative_utility_coeff_k{j}"] = sum(
                    self.teacher_cost.equation.decay(k, coefficients["eta"]) for k in range(2,j+1))
                marginal_penalty = (self.teacher_cost.equation.penalty(j)-self.teacher_cost.equation.penalty(j-1))
                m[f"dmu/marginal_cost_at_s1_j{j}"] = coefficients["kappa"]*marginal_penalty-coefficients["gamma"]*decay_j
            if cfg.recursive_residual_scaling != "learnable_rezero":
                m[f"recursion/residual_scale_j{j}"] = cfg.recursive_residual_scale(j)
        if cfg.max_executions >= 2:
            if cfg.recursive_residual_scaling == "learnable_rezero":
                m.update(model.recursive_residual_scale_metrics())
                m["recursion/learnable_init"] = float(
                    cfg.recursive_residual_learnable_init
                )
            else:
                m["recursion/residual_scale_sum_extra"] = float(
                    sum(
                        cfg.recursive_residual_scale(j)
                        for j in range(2, cfg.max_executions + 1)
                    )
                )


        # Every auxiliary loss contribution, both unweighted and weighted.
        m.update({
            "aux/teacher_routing_loss": float(stats.teacher_routing_loss.detach().float().cpu()),
            "aux/teacher_routing_weight": float(cfg.teacher_routing_weight),
            "aux/teacher_routing_weighted": float(
                (cfg.teacher_routing_weight * stats.teacher_routing_loss).detach().float().cpu()
            ),
            "aux/survival_consistency_loss": float(
                stats.survival_consistency_loss.detach().float().cpu()
            ),
            "aux/survival_consistency_weight": float(cfg.survival_consistency_weight),
            "aux/survival_consistency_weighted": float(
                (cfg.survival_consistency_weight * stats.survival_consistency_loss).detach().float().cpu()
            ),
            "aux/compute_budget_relative_mismatch": float(
                stats.compute_budget_relative_mismatch.detach().float().cpu()
            ),
            "aux/parameter_budget_relative_mismatch": float(
                stats.parameter_budget_relative_mismatch.detach().float().cpu()
            ),
            "aux/compute_budget_loss": float(stats.compute_budget_loss.detach().float().cpu()),
            "aux/compute_budget_weight": float(cfg.compute_budget_weight),
            "aux/compute_budget_weighted": float(
                (cfg.compute_budget_weight * stats.compute_budget_loss).detach().float().cpu()
            ),
            "aux/parameter_budget_loss": float(stats.parameter_budget_loss.detach().float().cpu()),
            "aux/parameter_budget_weight": float(cfg.parameter_budget_weight),
            "aux/parameter_budget_weighted": float(
                (cfg.parameter_budget_weight * stats.parameter_budget_loss).detach().float().cpu()
            ),
            "aux/entropy_loss": float(stats.entropy_loss.detach().float().cpu()),
            "aux/entropy_weight": float(cfg.entropy_weight),
            "aux/entropy_weighted": float(
                (cfg.entropy_weight * stats.entropy_loss).detach().float().cpu()
            ),
            "aux/aux_weight": float(cfg.aux_weight),
            "train/projected_compute_target_error": float(
                stats.expected_compute_ratio.detach().float().cpu()
            ) - float(cfg.compute_budget_ratio),
            "train/projected_parameter_target_error": float(
                stats.expected_parameter_ratio.detach().float().cpu()
            ) - float(cfg.parameter_budget_ratio),
        })

        return m

    @torch.no_grad()
    def logits_for_scoring(self, input_ids, attention_mask):
        """Execute the same evaluation routes without unused training diagnostics.

        Downstream likelihood/generation consume only logits. Their losses are
        computed by the scorer; teacher costs, drift summaries and full-prefix
        training loss cannot affect these evaluation routing decisions.
        """
        if self.training:
            raise RuntimeError("Logits-only scoring requires model.eval()")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        previous = getattr(self.controller, "collect_statistics", True)
        try:
            self.controller.collect_statistics = False
            self.controller.begin_forward(attention_mask, False)
            return self.base_model(input_ids=input_ids, attention_mask=attention_mask,
                                   use_cache=False).logits
        finally:
            self.controller.collect_statistics = previous

    def forward(self, **kwargs: Any) -> Tuple[Any, TBoltStats, torch.Tensor]:
        next_token_labels = kwargs.pop("next_token_labels", None)
        labels = kwargs.pop("labels", None)
        if labels is not None and next_token_labels is not None:
            raise ValueError("Supply labels or next_token_labels, not both")
        input_ids = kwargs.get("input_ids")
        if input_ids is None:
            raise ValueError("input_ids are required")
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
            kwargs["attention_mask"] = attention_mask
        kwargs["use_cache"] = False
        self.controller.begin_forward(attention_mask, self.training)
        outputs = self.base_model(**kwargs)
        stats = self.controller.finalize()
        if labels is None and next_token_labels is None:
            raise RuntimeError("labels or next_token_labels must be supplied so the LM loss is available")
        # HF mean CE is NaN for a single-token prefix / no scoreable labels.
        # Prefix-only evaluation must preserve the exact input sequence.
        if next_token_labels is not None:
            lm_loss = causal_ce(outputs.logits, next_token_labels=next_token_labels.masked_fill(~attention_mask.bool(), -100))
        else:
            lm_loss = causal_ce(outputs.logits, labels.masked_fill(~attention_mask.bool(), -100))
        outputs.loss = lm_loss
        total_loss = lm_loss
        if self.training or self.depth_config.add_aux_loss_in_eval:
            total_loss = lm_loss + self.depth_config.aux_weight * stats.aux_loss
        weights = {"teacher_routing_loss": self.depth_config.teacher_routing_weight,
                   "survival_consistency_loss": self.depth_config.survival_consistency_weight,
                   "compute_budget_loss": self.depth_config.compute_budget_weight,
                   "parameter_budget_loss": self.depth_config.parameter_budget_weight,
                   "entropy_loss": self.depth_config.entropy_weight}
        stats.objective_components = ({name: self.depth_config.aux_weight * weight * getattr(stats, name)
                                      for name, weight in weights.items()}
                                     if self.training or self.depth_config.add_aux_loss_in_eval else {})
        return CausalLMResult(outputs, stats, total_loss)


