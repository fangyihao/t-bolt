"""Teacher equation registry. Imports torch only when evaluating tensor costs.

A trusted plugin ``package.module:EquationClass`` implements parameter_specs,
raw_bounds and costs with the same contract as PowerTeacher. No eval/string math.
Bounds must cover ALL declared parameter intervals and importance in [0,1].
"""
import importlib
import math


class PowerTeacher:
    def parameter_specs(self, options):
        if options:
            raise ValueError("Built-in teacher equations do not accept teacher_options")
        return {"kappa": (2., 0., 4.), "gamma": (20., 0., 40.), "eta": (1., 0., 3.)}

    def decay(self, j, eta):
        return j ** (-eta)

    def penalty(self, k):
        return k - 1

    def raw_bounds(self, K, ranges):
        lower = -ranges["gamma"][1] * math.fsum(
            self.decay(j, ranges["eta"][0]) for j in range(2, K + 1))
        upper = max(1., self.penalty(K) * ranges["kappa"][1])
        return lower, upper

    def costs(self, importance, parameters, K):
        import torch
        s = importance.float()
        if K == 1:
            return torch.stack((s, torch.zeros_like(s)), -1)
        depths = torch.arange(2, K + 1, device=s.device, dtype=torch.float32)
        utility = torch.cumsum(self.decay(depths, parameters["eta"]), 0)
        recursive = (self.penalty(depths) * parameters["kappa"]
                     - parameters["gamma"] * s.unsqueeze(-1) * utility)
        return torch.cat((s.unsqueeze(-1), torch.zeros_like(s).unsqueeze(-1), recursive), -1)


class ExponentialTeacher(PowerTeacher):
    def decay(self, j, eta):
        # exp[-eta*(j-1)], including the first additional execution j=2.
        if isinstance(j, (int, float)):
            return math.exp(-eta * (j - 1))
        return (-eta * (j - 1)).exp()


class QuadraticTeacher(PowerTeacher):
    def penalty(self, k):
        # Unlike a linear penalty, this is not fixed by E[k] and P(k>0).
        return (k - 1) ** 2


class BoundedUtilityTeacher(PowerTeacher):
    """Scaling-law-inspired cumulative utility, without a repeat penalty."""
    def raw_bounds(self, K, ranges):
        return -ranges["gamma"][1], 1.

    def parameter_specs(self, options):
        if options:
            raise ValueError("Built-in teacher equations do not accept teacher_options")
        return {"gamma": (20., 0., 40.)}

    def costs(self, importance, parameters, K):
        import torch
        s = importance.float()
        if K == 1:
            return torch.stack((s, torch.zeros_like(s)), -1)
        n = torch.arange(1, K, device=s.device, dtype=torch.float32)
        repeats = -parameters["gamma"]*s.unsqueeze(-1)*self.utility(n, parameters)
        return torch.cat((s.unsqueeze(-1), torch.zeros_like(s).unsqueeze(-1), repeats), -1)


class SaturatingTeacher(BoundedUtilityTeacher):
    def parameter_specs(self, options):
        return {**super().parameter_specs(options), "eta": (1., 0., 3.)}

    def utility(self, n, p):
        import torch
        return -torch.expm1(-p["eta"]*n)


class CapacityTeacher(BoundedUtilityTeacher):
    def parameter_specs(self, options):
        return {**super().parameter_specs(options), "capacity": (1., .05, 8.),
                "alpha": (1., .05, 2.), "tau": (1., .05, 8.)}

    def utility(self, n, p):
        import torch
        v = -torch.expm1(-n/p["tau"])
        numerator = -torch.expm1(-p["alpha"]*torch.log1p(p["capacity"]*v))
        denominator = -torch.expm1(-p["alpha"]*torch.log1p(p["capacity"]))
        return numerator / denominator


class ShiftedPowerTeacher(BoundedUtilityTeacher):
    def parameter_specs(self, options):
        return {**super().parameter_specs(options), "beta": (1., .05, 4.), "tau": (1., .05, 8.)}

    def utility(self, n, p):
        import torch
        return -torch.expm1(-p["beta"]*torch.log1p(n/p["tau"]))


class MixtureTeacher(BoundedUtilityTeacher):
    def parameter_specs(self, options):
        # Positive gap removes the fast/slow label symmetry.
        return {**super().parameter_specs(options), "weight": (.8, 0., 1.),
                "tau_fast": (1., .05, 8.), "tau_gap": (3., .05, 16.)}

    def utility(self, n, p):
        import torch
        fast = -torch.expm1(-n/p["tau_fast"])
        slow = -torch.expm1(-n/(p["tau_fast"]+p["tau_gap"]))
        return p["weight"]*fast + (1-p["weight"])*slow


class MeasuredGainTeacher(BoundedUtilityTeacher):
    requires_context = True

    def parameter_specs(self, options):
        if set(options) - {"actions"} or options.get("actions", "all") not in {"all", "repeat"}:
            raise ValueError("Measured-gain teacher_options accepts only actions='all' or 'repeat'")
        self.actions = options.get("actions", "all")
        return {**super().parameter_specs({}), "temperature": (1., .01, 10.)}

    def raw_bounds(self, K, ranges):
        # The 1 also covers the repeat-only control's fixed skip cost and
        # gives a valid affine width when fixed gamma is zero.
        return -ranges["gamma"][1], max(1., ranges["gamma"][1])

    def costs(self, importance, parameters, K):
        raise ValueError("measured_gain requires causal features; use contextual_costs")

    def contextual_costs(self, importance, parameters, K, predicted_gain):
        import torch
        s = importance.float()
        utility = torch.tanh(predicted_gain / parameters["temperature"])
        nonreference = -parameters["gamma"]*utility  # output order: 0,2,...,K
        skip = nonreference[..., :1] if self.actions == "all" else s.unsqueeze(-1)
        return torch.cat((skip, torch.zeros_like(s).unsqueeze(-1), nonreference[..., 1:]), -1)


class KANTeacher(PowerTeacher):
    """Full-action cost KAN; analytical coefficients are initialization only."""
    def parameter_specs(self, options):
        defaults = {"source": "saturating", "width": 4, "grid_intervals": 0,
                    "cost_bounds": [-280., 196.], "anchor_points": 17,
                    "anchor_weight": 1., "shape_weight": .1, "fit_tolerance": 1e-6,
                    "chunk_size": 4096}
        if set(options) - defaults.keys():
            raise ValueError("Unknown KAN teacher option: " + ", ".join(sorted(set(options)-defaults.keys())))
        self.options = {**defaults, **options}
        sources = {"power": PowerTeacher, "saturating": SaturatingTeacher,
                   "mixture": MixtureTeacher, "shifted_power": ShiftedPowerTeacher,
                   "capacity": CapacityTeacher, "exponential": ExponentialTeacher}
        if self.options["source"] not in sources:
            raise ValueError("KAN source must be power, saturating, mixture, shifted_power, capacity or exponential")
        for name, minimum in (("width", 3), ("grid_intervals", 0), ("anchor_points", 3), ("chunk_size", 1)):
            if type(self.options[name]) is not int or self.options[name] < minimum:
                raise ValueError(f"Invalid KAN {name}")
        for name in ("anchor_weight", "shape_weight", "fit_tolerance"):
            value = self.options[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid KAN {name}")
            if name == "fit_tolerance" and value == 0:
                raise ValueError(f"KAN {name} must be positive")
        envelope = self.options["cost_bounds"]
        if (not isinstance(envelope, list) or len(envelope) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in envelope)
                or not envelope[0] < 0 < 1 < envelope[1]
                or envelope[1]-envelope[0] > 3.4028234663852886e38):
            raise ValueError("KAN cost_bounds must be finite [lower, upper] with lower<0 and upper>1, and FP32 width")
        self.source = sources[self.options["source"]]()
        return self.source.parameter_specs({})

    def raw_bounds(self, K, ranges):
        return tuple(self.options["cost_bounds"])

    def costs(self, importance, parameters, K):
        raise RuntimeError("KAN costs require the registered KANCost module")


BUILTIN_TEACHERS = {"saturating": SaturatingTeacher, "capacity": CapacityTeacher,
                   "shifted_power": ShiftedPowerTeacher, "mixture": MixtureTeacher,
                   "measured_gain": MeasuredGainTeacher,
                   "power": PowerTeacher, "exponential": ExponentialTeacher,
                   "quadratic": QuadraticTeacher, "kan": KANTeacher}


def get_teacher_equation(name):
    if name in BUILTIN_TEACHERS:
        return BUILTIN_TEACHERS[name]()
    if not isinstance(name, str) or name.count(":") != 1:
        raise ValueError("teacher_cost must name a built-in equation (including kan) or module:EquationClass")
    module, attr = name.split(":")
    equation = getattr(importlib.import_module(module), attr)()
    if not all(callable(getattr(equation, key, None))
               for key in ("parameter_specs", "raw_bounds", "costs")):
        raise ValueError("Teacher plugin must implement parameter_specs, raw_bounds and costs")
    return equation


def resolve_teacher(cfg):
    equation = get_teacher_equation(cfg.teacher_cost)
    specs = equation.parameter_specs(cfg.teacher_options)
    if not isinstance(specs, dict):
        raise ValueError("Teacher equation parameter_specs must return a dictionary")
    initial = {k: v[0] for k, v in specs.items()}
    coefficient_defaults = {"kappa": cfg.repeat_penalty, "gamma": cfg.repeat_importance_reward,
                            "eta": cfg.marginal_utility_decay_exponent}
    initial.update({k: v for k, v in coefficient_defaults.items() if k in initial})
    if set(cfg.teacher_initial) - specs.keys() or set(cfg.teacher_bounds) - specs.keys():
        raise ValueError("Unknown teacher initial value/bound")
    initial.update(cfg.teacher_initial)
    bounds = {k: list(v[1:]) for k, v in specs.items()}
    bounds.update(cfg.teacher_bounds)
    learnable = [x.strip() for x in cfg.teacher_learnable.split(",") if x.strip()]
    is_kan = isinstance(equation, KANTeacher)
    allowed = {"kan"} if is_kan else specs.keys()
    if is_kan:
        if cfg.max_executions < 1 or cfg.teacher_update == "joint" or not cfg.detach_teacher:
            raise ValueError("KAN teacher requires K>=1, detached importance and fixed or bilevel updates")
        grid = equation.options["grid_intervals"] or max(8, cfg.max_executions)
        if grid < cfg.max_executions:
            raise ValueError("KAN grid_intervals must be zero (automatic) or at least K for full-action interpolation")
        if cfg.teacher_normalization == "initial":
            raise ValueError("KAN requires a fixed bounds envelope, including when frozen")
        if cfg.teacher_update == "bilevel" and learnable != ["kan"]:
            raise ValueError("KAN bilevel updates require teacher_learnable='kan'; source coefficients stay fixed")
    if cfg.teacher_update != "fixed" and (len(set(learnable)) != len(learnable) or set(learnable) - allowed):
        raise ValueError("Unknown or duplicate teacher_learnable parameter")
    if cfg.teacher_update != "fixed" and not learnable:
        raise ValueError("Learnable teacher requires teacher_learnable parameters")
    selected = set(learnable) if cfg.teacher_update != "fixed" else set()
    normalization = cfg.teacher_normalization
    if normalization == "auto":
        normalization = "bounds" if selected or is_kan else "initial"
    if selected and normalization != "bounds":
        raise ValueError("Learnable teachers require fixed normalization over bounds")
    for name, value in initial.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Teacher parameter names must be identifiers")
        interval = bounds[name]
        if len(interval) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                        and math.isfinite(v) for v in [value, *interval]):
            raise ValueError("Teacher initial values and two-element bounds must be finite")
        lo, hi = interval
        if not 0 <= lo < hi or value < 0:
            raise ValueError("Teacher parameters must be nonnegative with ordered bounds")
        if normalization == "bounds" and not lo <= value <= hi:
            raise ValueError(f"Teacher initial {name} must lie within its bounds")
        if name in selected and not lo < value < hi:
            raise ValueError(f"Learnable {name} initial value must lie strictly inside bounds")
    ranges = bounds if normalization == "bounds" else {k: (v, v) for k, v in initial.items()}
    if isinstance(equation.source if is_kan else equation, BoundedUtilityTeacher):
        for name in ("tau", "alpha", "capacity", "beta", "tau_fast", "tau_gap", "temperature"):
            if name in initial and (initial[name] <= 0 or ranges[name][0] <= 0):
                raise ValueError(f"{name} and its normalization envelope must be strictly positive")
        if "weight" in initial:
            lo, hi = ranges["weight"]
            if not 0 <= initial["weight"] <= 1 or not 0 <= lo <= hi <= 1:
                raise ValueError("Mixture weight and bounds must lie in [0,1]")
    if is_kan:
        initial_ranges = {name: (value, value) for name,value in initial.items()}
        prior_lower, prior_upper = equation.source.raw_bounds(cfg.max_executions, initial_ranges)
        lower, upper = equation.options["cost_bounds"]
        if prior_lower < lower or prior_upper > upper:
            raise ValueError("KAN cost_bounds must cover the initial analytical source envelope")
    lower, upper = map(float, equation.raw_bounds(cfg.max_executions, ranges))
    if cfg.teacher_affine_bounds:
        interval = cfg.teacher_affine_bounds
        if not isinstance(interval, list) or len(interval) != 2 or not all(
                isinstance(x, (int, float)) and not isinstance(x,bool) and math.isfinite(x) for x in interval):
            raise ValueError("teacher_affine_bounds must be [finite lower, finite upper]")
        if interval[0] > lower or interval[1] < upper:
            raise ValueError("Explicit teacher affine bounds must cover the certified equation envelope")
        lower, upper = map(float, interval)
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= 0 <= upper
            and 1 <= upper-lower <= 3.4028234663852886e38):
        raise ValueError("Teacher affine scale must be >=1, finite and representable in FP32")
    return equation, initial, bounds, selected, (-lower, upper, upper-lower)
