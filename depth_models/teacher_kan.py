"""Bounded full-action spline KAN, fitted deterministically to an analytical prior.

Two KAN layers (2 -> width -> 1), with trainable SiLU and cubic B-spline
edges. The fixed input grid and all fitted/reference tensors are checkpointed.
Initialization is constrained spline fitting, not random-weight training and
not a reproduction of the initialization-paper benchmark experiments.
"""
import torch
from torch import nn
from torch.nn import functional as F


def spline_basis(x, knots, degree=3):
    """Open clamped B-splines, including the closed right endpoint.

Spline arguments are clipped to the fixed grid. Denominators for repeated
knots are replaced before division, avoiding NaNs in higher derivatives.
"""
    x = x.clamp(knots[0], knots[-1]).unsqueeze(-1)
    basis = ((x >= knots[:-1]) & (x < knots[1:])).to(x.dtype)
    basis = basis + ((x == knots[-1]) & (knots[:-1] < knots[-1])
                     & (knots[1:] == knots[-1])).to(x.dtype)
    for order in range(1, degree + 1):
        count = len(knots) - order - 1
        left = knots[order:order+count] - knots[:count]
        right = knots[order+1:order+1+count] - knots[1:1+count]
        a = (x - knots[:count]) / torch.where(left > 0, left, torch.ones_like(left))
        b = (knots[order+1:order+1+count] - x) / torch.where(right > 0, right, torch.ones_like(right))
        basis = a * (left > 0) * basis[..., :count] + b * (right > 0) * basis[..., 1:count+1]
    return basis


class SplineKANLayer(nn.Module):
    def __init__(self, inputs, outputs, intervals):
        super().__init__()
        grid = torch.linspace(-1., 1., intervals + 1)
        self.register_buffer("knots", torch.cat((grid[:1].repeat(3), grid, grid[-1:].repeat(3))))
        self.residual = nn.Parameter(torch.zeros(outputs, inputs, dtype=torch.float32))
        self.spline = nn.Parameter(torch.zeros(outputs, inputs, intervals + 3, dtype=torch.float32))

    def forward(self, x, learn=False):
        residual = self.residual if learn else self.residual.detach()
        spline = self.spline if learn else self.spline.detach()
        basis = spline_basis(x, self.knots)
        return F.linear(F.silu(x), residual) + F.linear(basis.flatten(-2), spline.flatten(1))


class KANCost(nn.Module):
    def __init__(self, cfg, equation, initial, scale):
        super().__init__()
        self.K = cfg.max_executions
        self.options = equation.options
        self.scale = float(scale)
        self.lower, self.upper = map(float, self.options["cost_bounds"])
        intervals = self.options["grid_intervals"] or max(8, self.K)
        self.layers = nn.ModuleList((SplineKANLayer(2, self.options["width"], intervals),
                                     SplineKANLayer(self.options["width"], 1, intervals)))
        self.register_buffer("action_depths", torch.arange(self.K+1, dtype=torch.float32))
        self.register_buffer("anchor_importance", torch.linspace(0., 1., self.options["anchor_points"]))
        # No RNG calls: fitting preserves backbone/router initialization.
        self._fit(equation.source, initial)
        with torch.no_grad():
            self.register_buffer("anchor_cost", self(self.anchor_importance).clone())
        self.requires_grad_(cfg.teacher_update == "bilevel")

    @staticmethod
    def _interpolate(a, target):
        eye = torch.eye(a.shape[1], dtype=torch.float64)
        d = eye[2:] - 2*eye[1:-1] + eye[:-2]
        q = d.T @ d + 1e-6*eye
        qa = torch.linalg.solve(q, a.T)
        return qa @ torch.linalg.solve(a @ qa, target)

    @torch.no_grad()
    def _fit(self, source, initial):
        """Exact separable prior on every action, including skip and once.

        Source costs have C(s,k)=b_k+s*a_k. First-layer coordinates are
        h0=(s+a_k/A)/2, h1=(s-a_k/A)/2, h2=b_k/B, all inside [-1,1].
        Second-layer splines give A*(h0^2-h1^2)+B*h2. This is an initial
        parameter assignment, not a fixed architectural factorization.
        Every edge remains available for full-action bilevel learning.
        """
        first, last = self.layers
        p = {name: torch.tensor(value, dtype=torch.float32) for name,value in initial.items()}
        endpoints = source.costs(torch.tensor([0., 1.]), p, self.K).double()
        b = endpoints[0]; a = endpoints[1]-b
        if not torch.isfinite(endpoints).all() or (endpoints < self.lower).any() or (endpoints > self.upper).any():
            raise ValueError("KAN analytical initialization lies outside cost_bounds")
        A = max(float(a.abs().max()), 1.); B = max(float(b.abs().max()), 1.)
        knots = first.knots.double()
        greville = torch.stack([knots[j+1:j+4].mean() for j in range(first.spline.shape[-1])])
        u = 2*self.action_depths.double()/self.K-1
        matrix = spline_basis(u, knots)
        slopes = self._interpolate(matrix, a/A)
        offsets = self._interpolate(matrix, b/B)
        first.spline[0, 0].copy_(((greville+1)/4).float())
        first.spline[1, 0].copy_(((greville+1)/4).float())
        first.spline[0, 1].copy_((slopes/2).float())
        first.spline[1, 1].copy_((-slopes/2).float())
        first.spline[2, 1].copy_(offsets.float())
        for j in range(3, first.spline.shape[0]):
            first.spline[j, 0].copy_(greville.float())
        # Polynomial reproduction coefficients: x and x^2 in a cubic basis.
        knots = last.knots.double()
        linear = torch.stack([knots[j+1:j+4].mean() for j in range(last.spline.shape[-1])])
        square = torch.stack([(knots[j+1]*knots[j+2]+knots[j+1]*knots[j+3]+knots[j+2]*knots[j+3])/3
                              for j in range(last.spline.shape[-1])])
        last.spline[0, 0].copy_((A*square).float())
        last.spline[0, 1].copy_((-A*square).float())
        last.spline[0, 2].copy_((B*linear).float())
        importance = torch.linspace(0., 1., max(129, self.options["anchor_points"]))
        reference = source.costs(importance, p, self.K)
        fitted = self(importance)
        error = (fitted-reference).abs().max()/self.scale
        difference_error = (torch.diff(fitted, dim=-1)-torch.diff(reference, dim=-1)).abs().max()/self.scale
        if not torch.isfinite(error) or error > self.options["fit_tolerance"] or difference_error > 2*self.options["fit_tolerance"]:
            raise ValueError(f"KAN prior fit failed: normalized cost error={float(error):.3g}, "
                             f"action-difference error={float(difference_error):.3g}")
        self.register_buffer("initial_fit_error", error.float())
        self.register_buffer("initial_difference_error", difference_error.float())

    def forward(self, importance, learn=False, clip=True):
        # FP32 spline arithmetic under AMP; no per-token host synchronizations.
        with torch.autocast(device_type=importance.device.type, enabled=False):
            s = importance.float()
            if not s.numel():
                return s.new_empty((*s.shape, self.K+1))
            pieces = []
            for part in s.reshape(-1).split(self.options["chunk_size"]):
                depths = self.action_depths.expand(part.numel(), self.K+1)
                x = torch.stack((2*part[:, None].expand_as(depths)-1, 2*depths/self.K-1), -1)
                for layer in self.layers:
                    x = layer(x, learn=learn)
                pieces.append(x.squeeze(-1))
            out = torch.cat(pieces).reshape(*s.shape, self.K+1)
            return out.clamp(self.lower, self.upper) if clip else out

    def costs(self, importance, learn=False):
        return self(importance, learn=learn)

    def regularization(self):
        cost = self(self.anchor_importance, learn=True)
        anchor = ((cost-self.anchor_cost)/self.scale).square().mean()
        # Soft repeat preferences relative to the learned once cost. Skip/once
        # are not fixed, and the skip->once transition has no shape constraint.
        # K=1 has only skip/once; there are no repeat increments to constrain.
        # Keep a differentiable zero instead of taking the mean of an empty set.
        shape = cost.sum()*0.
        if self.K >= 2:
            increments = torch.diff(cost[:, 1:], dim=-1)/self.scale
            shape = F.relu(increments).square().mean()
        if self.K > 2:
            shape = shape + F.relu(increments[:, :-1]-increments[:, 1:]).square().mean()
        total = self.options["anchor_weight"]*anchor + self.options["shape_weight"]*shape
        return total, {"teacher/kan_anchor_loss": anchor, "teacher/kan_shape_loss": shape}

    @torch.no_grad()
    def metrics(self):
        raw = self(self.anchor_importance, clip=False)
        drift = (raw.clamp(self.lower, self.upper)-self.anchor_cost)/self.scale
        return {"teacher/kan_fit_max_error": float(self.initial_fit_error),
                "teacher/kan_fit_action_difference_error": float(self.initial_difference_error),
                "teacher/kan_cost_drift_rms": float(drift.square().mean().sqrt()),
                "teacher/kan_cost_drift_max": float(drift.abs().max()),
                "teacher/kan_skip_drift_rms": float(drift[:, 0].square().mean().sqrt()),
                "teacher/kan_once_drift_rms": float(drift[:, 1].square().mean().sqrt()),
                "teacher/kan_clipped_fraction": float(((raw < self.lower)|(raw > self.upper)).float().mean()),
                "teacher/kan_parameter_count": sum(p.numel() for p in self.parameters())}

    def forward_matmul_flops(self, importance_count):
        # Matrix products only; excludes basis/elementwise work and derivatives.
        return 2*importance_count*(self.K+1)*sum(
            layer.residual.numel()+layer.spline.numel() for layer in self.layers)
