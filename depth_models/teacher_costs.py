"""Bounded teacher parameters and one fixed affine cost map."""
import math
import hashlib
import inspect
from pathlib import Path
import torch
from torch import nn
from .teacher_equations import resolve_teacher


class TeacherCost(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.equation, self.initial, self.bounds, selected, self.normalization = resolve_teacher(cfg)
        self.raw = nn.ParameterDict()
        for name in sorted(selected - {"kan"} if cfg.teacher_cost == "kan" else selected):
            lo, hi = self.bounds[name]
            value = self.initial[name]
            self.raw[name] = nn.Parameter(torch.tensor(math.log((value-lo)/(hi-value)), dtype=torch.float32))
        self.meta_active = False
        self.kan = None
        if cfg.teacher_cost == "kan":
            from .teacher_kan import KANCost
            self.kan = KANCost(cfg, self.equation, self.initial, self.normalization[2])
        self.gain_predictor = None
        if cfg.teacher_cost == "measured_gain":
            from .teacher_measured_gain import GainPredictor
            # Keep paired backbone/router initialization and later training RNG
            # identical across teacher families. Predictor construction is CPU.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg.teacher_gain_seed)
                self.gain_predictor = GainPredictor(cfg)

    def _apply(self, fn, recurse=True):
        # Keep controls in FP32 even when model.to(bfloat16/float16) is requested.
        old = {k: p.detach().clone() for k, p in self.named_parameters()}
        buffers = {k: b.detach().clone() for k,b in self.named_buffers() if b.is_floating_point()}
        super()._apply(fn, recurse)
        for k, p in self.named_parameters():
            p.data = old[k].to(device=p.device, dtype=torch.float32)
            if p.grad is not None:
                p.grad.data = p.grad.data.float()
        for k,b in self.named_buffers():
            if k in buffers:
                b.data = buffers[k].to(device=b.device, dtype=torch.float32)
        return self

    def named_hyperparameters(self):
        if self.kan is not None:
            return [("kan."+name, p) for name,p in self.kan.named_parameters()
                    if self.cfg.teacher_update == "bilevel" and p.requires_grad]
        return list(self.raw.items())

    def hyperparameter_lr(self, name):
        key = "kan" if name.startswith("kan.") else name
        return self.cfg.teacher_parameter_lrs.get(key, self.cfg.teacher_lr)

    def regularization(self):
        if self.kan is not None:
            return self.kan.regularization()
        return 0., {}

    def forward_matmul_flops(self, importance_count):
        return self.kan.forward_matmul_flops(importance_count) if self.kan is not None else 0

    def values(self, device=None):
        out = {}
        for name, initial in self.initial.items():
            if name in self.raw:
                lo, hi = self.bounds[name]
                value = lo + (hi-lo) * self.raw[name].sigmoid()
                if not self.meta_active and self.cfg.teacher_update != "joint":
                    value = value.detach()
                out[name] = value.to(device=device) if device is not None else value
            else:
                out[name] = torch.tensor(initial, device=device, dtype=torch.float32)
        return out

    def forward(self, importance, predicted_gain=None):
        if self.kan is not None:
            costs = self.kan.costs(importance, learn=self.meta_active and self.cfg.teacher_update == "bilevel")
        elif getattr(self.equation, "requires_context", False):
            if predicted_gain is None or predicted_gain.shape != (*importance.shape, self.cfg.max_executions):
                raise ValueError("Measured teacher requires gains for actions 0,2,...,K at every token-layer")
            costs = self.equation.contextual_costs(importance.float(), self.values(importance.device),
                                                 self.cfg.max_executions, predicted_gain.detach().float())
        else:
            costs = self.equation.costs(importance.float(), self.values(importance.device), self.cfg.max_executions)
        expected = (*importance.shape, self.cfg.num_actions)
        if not torch.is_tensor(costs) or costs.shape != expected or costs.device != importance.device:
            raise ValueError(f"Teacher costs must be a tensor on the importance device with shape {expected}")
        costs = costs.float()
        offset, upper, scale = self.normalization
        if ":" in self.cfg.teacher_cost:
            tolerance = 1e-5 * scale
            if not torch.isfinite(costs).all() or (costs < -offset-tolerance).any() or (costs > upper+tolerance).any():
                raise ValueError("Teacher plugin violated its declared fixed bounds or returned nonfinite costs")
        return (costs + offset) / scale

    def metrics(self):
        if self.kan is not None:
            return {**self.kan.metrics(),
                    **{f"teacher/kan_initial_{name}": value for name,value in self.initial.items()}}
        return {f"teacher/{name}": float(value.detach().cpu()) for name,value in self.values().items()}

    def provenance(self):
        path = inspect.getsourcefile(type(self.equation))
        result = {"equation": self.cfg.teacher_cost,
                "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None,
                "normalization": list(self.normalization)}
        if self.kan is not None:
            result.update(kan_source_sha256=hashlib.sha256(Path(inspect.getsourcefile(type(self.kan))).read_bytes()).hexdigest(),
                          kan_options=self.equation.options, kan_initial=self.initial,
                          kan_max_executions=self.cfg.max_executions)
        if self.gain_predictor is not None:
            result.update(gain_source_sha256=hashlib.sha256(Path(inspect.getsourcefile(type(self.gain_predictor))).read_bytes()).hexdigest(),
                          gain_actions=self.equation.actions, gain_output_actions=list(self.gain_predictor.output_actions))
        return result
