"""One-step router-SGD hypergradients; outer objective is tuning LM CE only.

The virtual SGD map deliberately approximates the real optimizer. Parameters,
optimizer moments, module modes and training RNG are never committed by a trial.
Only the teacher optimizer is stepped. The CLI owns data/RNG checkpointing.
"""
from contextlib import contextmanager
import copy
import torch
import torch.distributed as dist
from torch.func import functional_call


@contextmanager
def hypergradient_context(model):
    teacher = model.teacher_cost
    cfg = model.depth_config
    router_ids = {id(p) for p in model.router_parameters()}
    teacher_ids = {id(p) for p in teacher.parameters()}
    requires = [(p, p.requires_grad) for p in model.parameters()]
    modes = [(m, m.training) for m in model.modules()]
    checkpointing = getattr(model, "activation_checkpointing", False)
    gumbel, active = cfg.use_gumbel, teacher.meta_active
    soft = getattr(model.controller, "hypergradient_soft_routing", False)
    try:
        # Training-mode decoder wrappers use differentiable projected mixtures.
        # HF blocks run in eval mode to disable all dropout implementations.
        model.eval()
        model.training = True
        for module in model.modules():
            if hasattr(module, "base_layer"):
                module.training = True
        for p, flag in requires:
            p.requires_grad_(flag and (id(p) in router_ids or id(p) in teacher_ids))
        cfg.use_gumbel = False
        teacher.meta_active = True
        model.controller.hypergradient_soft_routing = True
        model.set_activation_checkpointing(False)
        yield
    finally:
        for p, flag in requires:
            p.requires_grad_(flag)
        for module, training in modes:
            module.training = training
        cfg.use_gumbel = gumbel
        teacher.meta_active = active
        model.controller.hypergradient_soft_routing = soft
        model.set_activation_checkpointing(checkpointing)
        model.controller.records.clear()


def _targets(batch):
    if "next_token_labels" in batch:
        return batch["next_token_labels"]
    labels = batch["labels"]
    return torch.cat((labels[:, 1:], labels.new_full((labels.shape[0], 1), -100)), 1)


def virtual_objective(model, train_batch, tune_batch, *, create_graph=True):
    """Return differentiable CE after virtual update and forward-only accounting.

    Caller must enter hypergradient_context. Starting parameters are treated as
    independent of prior teacher updates (one-step truncation).
    """
    cfg = model.depth_config
    router_ids = {id(p) for p in model.router_parameters()}
    routers = {name: p for name,p in model.named_parameters() if id(p) in router_ids and p.requires_grad}
    if not routers:
        raise ValueError("Bilevel teacher requires trainable router parameters")
    inner = model(**train_batch)
    gradients = torch.autograd.grad(inner.total_loss, tuple(routers.values()),
                                    create_graph=create_graph, allow_unused=False)
    virtual = {name: p-cfg.teacher_meta_inner_lr*g for (name,p),g in zip(routers.items(),gradients)}
    work = float(getattr(inner.routing_statistics, "comparison_metrics", {}).get("work/forward_matmul_flops", 0))
    tokens = int(train_batch["attention_mask"].sum())
    targets = _targets(tune_batch).clone()
    mask = tune_batch["attention_mask"].bool()
    targets[~mask] = -100
    for b in range(targets.shape[0]):
        indices = (targets[b] != -100).nonzero(as_tuple=True)[0]
        if cfg.teacher_meta_targets and len(indices) > cfg.teacher_meta_targets:
            targets[b, indices[:-cfg.teacher_meta_targets]] = -100
    count = int((targets != -100).sum())
    if count == 0:
        raise ValueError("Teacher tuning batch has no supervised target")
    if cfg.teacher_meta_scoring == "parallel":
        batch = {"input_ids": tune_batch["input_ids"], "attention_mask": mask,
                 "next_token_labels": targets}
        out = functional_call(model, virtual, (), batch)
        objective = out.task_loss
        work += float(getattr(out.routing_statistics, "comparison_metrics", {}).get("work/forward_matmul_flops", 0))
        tokens += int(mask.sum())
        calls = 2
    else:
        losses = []
        # Isolate each example and prefix: projection may otherwise see future
        # tokens or other batch members. Keep soft routing for derivatives.
        for b,t in (targets != -100).nonzero().tolist():
            labels = targets.new_full((1,t+1), -100)
            labels[0,-1] = targets[b,t]
            batch = {"input_ids": tune_batch["input_ids"][b:b+1,:t+1],
                     "attention_mask": mask[b:b+1,:t+1], "next_token_labels": labels}
            out = functional_call(model, virtual, (), batch)
            losses.append(out.task_loss)
            work += float(getattr(out.routing_statistics, "comparison_metrics", {}).get("work/forward_matmul_flops", 0))
            tokens += int(batch["attention_mask"].sum())
        objective = torch.stack(losses).mean()
        calls = 1 + count
    return objective, {"forward_matmul_flops": work, "input_tokens": tokens,
                       "tuning_targets": count, "forward_calls": calls}


class TeacherHyperOptimizer:
    def __init__(self, model, optimizer, dataset, batch_size, sequence_length):
        self.model, self.optimizer, self.dataset = model, optimizer, dataset
        self.batch_size, self.sequence_length = batch_size, sequence_length
        self.train_updates = self.updates = 0
        self.totals = {k: 0. for k in ("forward_matmul_flops", "input_tokens", "tuning_targets", "forward_calls")}
        self.last_metrics = {}
        self.signature = {"version": 1, "batch_size": batch_size, "sequence_length": sequence_length,
                          "virtual_optimizer": "router_sgd", "outer_objective": "lm_ce"}

    def due(self):
        cfg = self.model.depth_config
        return self.train_updates >= cfg.teacher_meta_warmup and self.train_updates % cfg.teacher_meta_interval == 0

    def update(self, train_batch, tune_batch):
        model, cfg = self.model, self.model.depth_config
        train_batch = {k:v[:self.batch_size,:self.sequence_length] for k,v in train_batch.items()}
        self.optimizer.zero_grad(set_to_none=True)
        with hypergradient_context(model):
            objective, work = virtual_objective(model, train_batch, tune_batch)
            named = model.teacher_cost.named_hyperparameters()
            params = [p for _,p in named]
            if not params:
                raise ValueError("Bilevel teacher has no registered hyperparameters")
            penalty, penalty_metrics = model.teacher_cost.regularization()
            meta_objective = objective + penalty
            gradients = torch.autograd.grad(meta_objective, params, allow_unused=True)
            # A declared but unidentifiable parameter (e.g. linear kappa) may
            # legitimately have zero gradient. It is never trained on TGR here.
            gradients = [torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,gradients)]
            finite = torch.tensor(int(torch.isfinite(meta_objective) and all(torch.isfinite(g).all() for g in gradients)),
                                  device=objective.device, dtype=torch.int32)
            if dist.is_initialized():
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("Nonfinite teacher hypergradient; no teacher update was applied")
            for p,g in zip(params,gradients):
                if dist.is_initialized():
                    dist.all_reduce(g)
                    g.div_(dist.get_world_size())
                p.grad = g
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.teacher_meta_max_grad_norm, error_if_nonfinite=True)
            self.last_metrics = {"teacher/meta_lm_loss": float(objective.detach()),
                                 "teacher/meta_objective": float(meta_objective.detach()),
                                 "teacher/meta_grad_norm": float(norm)}
            self.last_metrics.update({key: float(value.detach()) for key,value in penalty_metrics.items()})
            for (name,_), gradient in zip(named,gradients):
                key = f"teacher/hypergrad_{name}"
                self.last_metrics[key if gradient.numel() == 1 else key+"_norm"] = float(
                    gradient if gradient.numel() == 1 else gradient.norm())
            if model.teacher_cost.kan is not None:
                # One additional KAN evaluation for the outer regularizers.
                work["forward_matmul_flops"] += model.teacher_cost.forward_matmul_flops(
                    model.teacher_cost.kan.anchor_importance.numel())
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1
        for key,value in work.items():
            self.totals[key] += value
        return self.metrics()

    def metrics(self):
        return {**self.last_metrics, "teacher/meta_updates": self.updates,
                **{f"teacher/meta_total_{k}": v for k,v in self.totals.items()}}

    def state_dict(self):
        local = {"dataset": self.dataset.state_dict(), "totals": self.totals,
                 "last_metrics": self.last_metrics}
        ranks = [local]
        if dist.is_initialized():
            ranks = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, local)
        return {"signature": self.signature, "train_updates": self.train_updates,
                "updates": self.updates, "ranks": copy.deepcopy(ranks)}

    def load_state_dict(self, state):
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        if not state or state.get("signature") != self.signature or len(state.get("ranks",[])) != world:
            raise ValueError("Teacher resume requires the same tuning batch/length and world size")
        local = state["ranks"][rank]
        self.dataset.load_state_dict(local["dataset"])
        self.train_updates, self.updates = int(state["train_updates"]), int(state["updates"])
        self.totals, self.last_metrics = dict(local["totals"]), dict(local["last_metrics"])
