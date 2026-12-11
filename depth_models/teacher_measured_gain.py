"""Causal-feature gain predictor and detached, full-suffix counterfactual probes.

Probe interventions deliberately need not satisfy the global budget: only one
token-layer action changes, with every other mixture replayed from the reference.
The optimizer is constructed by depth_cli.py; no predictor gradient enters TGR.
"""
from contextlib import contextmanager
import copy
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from .teacher_hyperopt import _targets


class GainPredictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.feature_dim = cfg.teacher_gain_feature_dim
        # Keep the same architecture in both action-scope ablations. Action 1
        # is an exact reference, never a learned output or a sampled target.
        self.output_actions = (0, *range(2, cfg.max_executions+1))
        self.net = nn.Sequential(nn.Linear(self.feature_dim+2, cfg.teacher_gain_hidden_size, device="cpu", dtype=torch.float32),
                                 nn.SiLU(), nn.Linear(cfg.teacher_gain_hidden_size, len(self.output_actions),
                                                     device="cpu", dtype=torch.float32))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.requires_grad_(False)

    @torch.no_grad()
    def features(self, hidden, layer_idx, num_layers):
        h = hidden.detach().float()
        rms = h.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        pooled = F.adaptive_avg_pool1d((h/rms).reshape(-1, 1, h.shape[-1]), self.feature_dim)
        pooled = pooled.reshape(*h.shape[:-1], self.feature_dim)
        layer = torch.full_like(rms, layer_idx/max(1, num_layers-1))
        return torch.cat((pooled, torch.log1p(rms), layer), -1)

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.net(features.float())


@contextmanager
def probe_context(model):
    """Deterministic differentiable-mixture policy, evaluated without autograd."""
    cfg, ctl = model.depth_config, model.controller
    modes = [(m, m.training) for m in model.modules()]
    checkpointing = getattr(model, "activation_checkpointing", False)
    gumbel = cfg.use_gumbel
    attrs = {k: getattr(ctl, k, None) for k in ("hypergradient_soft_routing", "probe_intervention",
                                             "probe_replay", "probe_capture", "probe_features")}
    try:
        model.eval()
        model.training = True
        for module in model.modules():
            if hasattr(module, "base_layer"):
                module.training = True
        cfg.use_gumbel = False
        ctl.hypergradient_soft_routing = True
        model.set_activation_checkpointing(False)
        with torch.no_grad():
            yield ctl
    finally:
        for module, mode in modes:
            module.training = mode
        cfg.use_gumbel = gumbel
        for k, v in attrs.items():
            if v is None:
                if hasattr(ctl, k):
                    delattr(ctl, k)
            else:
                setattr(ctl, k, v)
        ctl.records.clear()
        model.set_activation_checkpointing(checkpointing)


class MeasuredGainRuntime:
    def __init__(self, model, optimizer):
        self.model, self.optimizer = model, optimizer
        self.train_updates = self.updates = 0
        cfg = model.depth_config
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.generator = torch.Generator().manual_seed(cfg.teacher_gain_seed+rank)
        # Action sampling must not change paired prefix/layer sampling across
        # all-action and repeat-only controls.
        self.action_generator = torch.Generator().manual_seed(cfg.teacher_gain_seed+rank+1000003)
        self.action_draws = 0
        self.repeat_pending = []
        self.action_counts = [0]*(cfg.max_executions+1)
        self.actions = model.teacher_cost.equation.actions
        self.totals = {k: 0. for k in ("forward_matmul_flops", "input_tokens", "forward_calls", "probe_pairs",
                                      "skip_pairs", "repeat_pairs")}
        self.last_metrics = {}
        self.signature = {"format": 2, "policy": "prefix_soft_replay_single_slot", "objective": "smooth_l1_raw_ce_gain",
                          "actions": self.actions, "output_actions": list(model.teacher_cost.gain_predictor.output_actions),
                          "sampling": "alternate_skip_repeat_shuffled_repeat_cycles",
                          **{k: getattr(cfg, k) for k in cfg.__dataclass_fields__
                             if k.startswith("teacher_gain_") and k != "teacher_gain_lr"}}

    def sample_action(self):
        """Balance skip/repeat groups; cover every repeat depth per shuffled cycle.

        Alternation persists across update boundaries, including one-pair events.
        The repeat-only control spends the same pair budget on repeat depths.
        """
        skip = self.actions == "all" and self.action_draws % 2 == 0
        self.action_draws += 1
        if skip:
            return 0
        if not self.repeat_pending:
            self.repeat_pending = (torch.randperm(self.model.depth_config.max_executions-1,
                                                  generator=self.action_generator)+2).tolist()
        return self.repeat_pending.pop()

    def due(self):
        cfg = self.model.depth_config
        return self.train_updates >= cfg.teacher_gain_warmup and (self.train_updates-cfg.teacher_gain_warmup) % cfg.teacher_gain_interval == 0

    def update(self, batch):
        cfg, model = self.model.depth_config, self.model
        predictor = model.teacher_cost.gain_predictor
        targets = _targets(batch).clone()
        targets[~batch["attention_mask"].bool()] = -100
        if cfg.teacher_gain_sequence_length:
            targets[:, cfg.teacher_gain_sequence_length:] = -100
        choices = (targets != -100).nonzero().cpu()
        valid = torch.tensor(int(len(choices)>0), device=batch["input_ids"].device)
        if dist.is_initialized():
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise ValueError("Measured-gain probe has no supervised target on a rank; increase probe length beyond conditioning tokens")
        features, depth_indices, gains, actions = [], [], [], []
        local_work = dict.fromkeys(self.totals, 0.)
        with probe_context(model) as ctl:
            for _ in range(cfg.teacher_gain_probes):
                b, t = choices[torch.randint(len(choices), (), generator=self.generator)].tolist()
                layer = int(torch.randint(ctl.num_layers, (), generator=self.generator))
                action = self.sample_action()
                labels = targets.new_full((1,t+1), -100)
                labels[0,-1] = targets[b,t]
                prefix = {"input_ids": batch["input_ids"][b:b+1,:t+1],
                          "attention_mask": batch["attention_mask"][b:b+1,:t+1], "next_token_labels": labels}
                ctl.probe_intervention = (layer, t, 1)
                ctl.probe_replay, ctl.probe_capture, ctl.probe_features = None, {}, {}
                reference = model(**prefix)
                reference_features = ctl.probe_features[layer][0,t].clone()
                reference_gates = ctl.probe_capture
                ctl.probe_intervention = (layer, t, action)
                ctl.probe_replay, ctl.probe_capture = reference_gates, None
                alternative = model(**prefix)
                features.append(reference_features)
                depth_indices.append(0 if action == 0 else action-1)
                actions.append(action)
                gains.append((reference.task_loss-alternative.task_loss).detach())
                for result in (reference, alternative):
                    local_work["forward_matmul_flops"] += float(getattr(result.stats, "comparison_metrics", {}).get("work/forward_matmul_flops", 0.))
                local_work["forward_calls"] += 2
                local_work["input_tokens"] += 2*int(prefix["attention_mask"].sum())
                local_work["probe_pairs"] += 1
                local_work["skip_pairs" if action == 0 else "repeat_pairs"] += 1
        x, target = torch.stack(features), torch.stack(gains).float()
        indices = torch.tensor(depth_indices, device=x.device)
        params = list(predictor.parameters())
        self.optimizer.zero_grad(set_to_none=True)
        try:
            predictor.requires_grad_(True)
            with torch.enable_grad():
                prediction = predictor(x).gather(1, indices[:,None]).squeeze(1)
                loss = F.smooth_l1_loss(prediction, target)
                gradients = torch.autograd.grad(loss, params)
            finite = torch.tensor(int(torch.isfinite(loss) and torch.isfinite(target).all()
                                     and all(torch.isfinite(g).all() for g in gradients)), device=x.device)
            if dist.is_initialized():
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("Nonfinite measured-gain target or gradient; predictor update was not applied")
            for p, g in zip(params, gradients):
                g = g.detach()
                if dist.is_initialized():
                    dist.all_reduce(g)
                    g.div_(dist.get_world_size())
                p.grad = g
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.teacher_gain_max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
        finally:
            predictor.requires_grad_(False)
            self.optimizer.zero_grad(set_to_none=True)
        # Predictor regression forward is outside the model meter; count its two linear maps.
        local_work["forward_matmul_flops"] += 2*len(features)*sum(m.weight.numel() for m in predictor.modules() if isinstance(m, nn.Linear))
        self.updates += 1
        for key, value in local_work.items():
            self.totals[key] += value
        for action in actions:
            self.action_counts[action] += 1
        self.last_metrics = {"teacher/gain_fit_loss": float(loss.detach()),
                             "teacher/gain_target_mean": float(target.mean()),
                             "teacher/gain_negative_fraction": float((target<0).float().mean()),
                             "teacher/gain_prediction_mean": float(prediction.detach().mean()),
                             "teacher/gain_grad_norm": float(norm)}
        sampled = torch.tensor(actions, device=target.device)
        for category, mask in (("skip", sampled == 0), ("repeat", sampled >= 2)):
            if mask.any():
                self.last_metrics[f"teacher/gain_{category}_target_mean"] = float(target[mask].mean())
                self.last_metrics[f"teacher/gain_{category}_fit_loss"] = float(F.smooth_l1_loss(prediction.detach()[mask], target[mask]))
        return self.metrics()

    def metrics(self):
        return {**self.last_metrics, "teacher/gain_updates": self.updates,
                "lr/teacher_gain_adamw": self.optimizer.param_groups[0]["lr"],
                **{f"teacher/gain_action_{k}_pairs": n for k,n in enumerate(self.action_counts)},
                **{f"teacher/gain_total_{k}": v for k,v in self.totals.items()}}

    def state_dict(self):
        local = {"generator": self.generator.get_state(), "action_generator": self.action_generator.get_state(),
                 "action_draws": self.action_draws, "repeat_pending": self.repeat_pending,
                 "action_counts": self.action_counts, "totals": self.totals, "last_metrics": self.last_metrics}
        ranks = [local]
        if dist.is_initialized():
            ranks = [None]*dist.get_world_size()
            dist.all_gather_object(ranks, local)
        return copy.deepcopy({"signature": self.signature, "train_updates": self.train_updates,
                              "updates": self.updates, "optimizer": self.optimizer.state_dict(), "ranks": ranks})

    def load_state_dict(self, state, *, reset_optimizer=False):
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        if not state or state.get("signature") != self.signature or len(state.get("ranks", [])) != world:
            raise ValueError("Measured-gain resume requires saved probe state, matching controls and world size")
        if not reset_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        local = state["ranks"][rank]
        self.generator.set_state(local["generator"])
        self.action_generator.set_state(local["action_generator"])
        self.action_draws, self.repeat_pending = int(local["action_draws"]), list(local["repeat_pending"])
        self.action_counts = list(local["action_counts"])
        self.totals, self.last_metrics = dict(local["totals"]), dict(local["last_metrics"])
        self.train_updates, self.updates = int(state["train_updates"]), int(state["updates"])
