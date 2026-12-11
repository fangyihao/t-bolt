"""T-BOLT routing configuration, independent of the model registry."""
from dataclasses import dataclass, field
from typing import Optional
import math
from .model_config import ModelConfig

@dataclass
class TBoltRoutingConfig:
    # Arbitrary recursion depth. Action k means exactly k executions.
    max_executions: int = 8

    # Resource budgets per valid token-layer slot.
    compute_budget_ratio: float = 0.75
    parameter_budget_ratio: float = 0.50
    # Global targets allow resource allocation to differ between physical layers.
    budget_scope: str = "global"  # global | layer (uniform per-layer control)

    # Router.
    router_hidden_size: int = 0  # 0 => linear router
    # By default, preserve the same initial execute-once probability for every
    # K.  This default probability is exactly what bias=4 produced at K=2.
    router_init_once_probability: float = 0.9646631559719039
    temperature: float = 1.0
    use_gumbel: bool = True
    # Optional deterministic comparison baseline. None keeps learned routing;
    # integer k forces every valid token-layer slot to execute exactly k times.
    force_action: Optional[int] = None

    # Teacher-guided routing loss with analytical or learned action costs.
    teacher_routing_weight: float = 9.843426883308716
    repeat_importance_reward: float = 20.0  # gamma
    repeat_penalty: float = 2.0             # kappa for power/exponential/quadratic
    marginal_utility_decay_exponent: float = 1.0  # eta in j^{-eta}
    detach_teacher: bool = True

    # Teacher equations and optional hyperparameter optimization.
    teacher_cost: str = "kan"  # default KAN initialization source is saturating
    teacher_update: str = "bilevel"  # fixed | bilevel | joint (diagnostic ablation)
    teacher_learnable: str = "kan"
    teacher_normalization: str = "bounds"  # auto | initial | bounds
    teacher_initial: dict = field(default_factory=dict)
    teacher_bounds: dict = field(default_factory=dict)
    teacher_options: dict = field(default_factory=dict)
    teacher_affine_bounds: list = field(default_factory=lambda: [-280.0, 196.0])
    teacher_lr: float = 1e-6
    teacher_parameter_lrs: dict = field(default_factory=dict)
    teacher_meta_interval: int = 100  # in real optimizer updates
    teacher_meta_warmup: int = 100
    teacher_meta_inner_lr: float = 1e-4  # virtual router SGD; independent of real optimizer
    teacher_meta_max_grad_norm: float = 1.0
    teacher_meta_scoring: str = "causal-prefix"  # parallel is a diagnostic surrogate
    teacher_meta_targets: int = 4  # last N valid targets per sequence; 0 = all

    # Measured-gain predictor: supervised only by detached counterfactual CE.
    teacher_gain_lr: float = 1e-3
    teacher_gain_interval: int = 10  # real optimizer updates, including update zero
    teacher_gain_warmup: int = 0
    teacher_gain_probes: int = 4     # sampled (prefix, layer, alternative action) pairs
    teacher_gain_sequence_length: int = 0  # 0 uses the full training sequence
    teacher_gain_feature_dim: int = 32
    teacher_gain_hidden_size: int = 32
    teacher_gain_max_grad_norm: float = 1.0
    teacher_gain_seed: int = 1234

    # Stabilize only EXTRA recursive passes.  The first execution remains the
    # exact pretrained block output.  For j>=2:
    #   h_j = h_{j-1} + eps_j * (F(h_{j-1}) - h_{j-1}).
    # normalized_power uses eps_j proportional to j^{-zeta}, normalized so
    # sum_{j=2}^K eps_j = recursive_residual_scale_budget.
    # learnable_rezero instead uses one learnable scalar alpha_{l,j} for every
    # layer l and extra recursion depth j>=2, initialized near zero as in ReZero.
    recursive_residual_scaling: str = "learnable_rezero"
    recursive_residual_scale_budget: float = 1.0  # lambda_R for static modes
    recursive_residual_scale_exponent: float = 1.0  # zeta for normalized_power
    recursive_residual_learnable_init: float = 0.0  # ReZero alpha init

    # Auxiliary losses.
    aux_weight: float = 1.0
    # Main router/projection-consistency term.  The raw router is trained toward
    # the feasible projected policy in cumulative survival space.
    survival_consistency_weight: float = 1.0
    compute_budget_weight: float = 10.0
    parameter_budget_weight: float = 10.0
    entropy_weight: float = 0.01

    # Safety margin epsilon_chi used by the closed-form spread and repair
    # factors.  It keeps the construction away from simplex boundaries while
    # preserving the exact global resource equalities.
    projection_safety_margin: float = 1e-4

    # Hard evaluation.
    enforce_hard_budget: bool = True
    add_aux_loss_in_eval: bool = False

    eps: float = 1e-8
    disable_cache: bool = True

    def validate(self) -> None:
        if self.max_executions < 1:
            raise ValueError("max_executions must be >= 1")
        # Fixed affine teacher-cost bounds require these assumptions.
        for name in ("repeat_importance_reward", "repeat_penalty",
                     "marginal_utility_decay_exponent"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and >= 0")
        if (isinstance(self.eps, bool) or not isinstance(self.eps, (int, float))
                or not math.isfinite(self.eps) or self.eps <= 0):
            raise ValueError("eps must be finite and > 0")
        if self.teacher_update not in {"fixed", "bilevel", "joint"}:
            raise ValueError("teacher_update must be fixed, bilevel or joint")
        for name in ("teacher_gain_lr", "teacher_gain_max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("teacher_gain_interval", "teacher_gain_probes", "teacher_gain_feature_dim", "teacher_gain_hidden_size",
                     "teacher_gain_warmup", "teacher_gain_sequence_length", "teacher_gain_seed"):
            value = getattr(self, name)
            minimum = 0 if name in {"teacher_gain_warmup", "teacher_gain_sequence_length", "teacher_gain_seed"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {name}")
        if self.teacher_cost == "measured_gain":
            if self.max_executions < 2 or self.force_action is not None or not self.detach_teacher:
                raise ValueError("Measured-gain teacher requires K>=2, learned routing and detached teacher features")
            if self.teacher_update == "joint":
                raise ValueError("Measured-gain controls support fixed or bilevel; predictor fits detached gains, never TGR")
        if self.teacher_normalization not in {"auto", "initial", "bounds"}:
            raise ValueError("teacher_normalization must be auto, initial or bounds")
        for name in ("teacher_initial", "teacher_bounds", "teacher_options", "teacher_parameter_lrs"):
            if not isinstance(getattr(self, name), dict):
                raise ValueError(f"{name} must be a JSON object")
        if not isinstance(self.teacher_learnable, str):
            raise ValueError("teacher_learnable must be comma-separated names")
        if self.teacher_meta_scoring not in {"causal-prefix", "parallel"}:
            raise ValueError("teacher_meta_scoring must be causal-prefix or parallel")
        if type(self.teacher_meta_targets) is not int or self.teacher_meta_targets < 0:
            raise ValueError("teacher_meta_targets must be a nonnegative integer")
        for name in ("teacher_meta_interval", "teacher_meta_warmup"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name.endswith("interval") else 0):
                raise ValueError(f"Invalid {name}")
        for name in ("teacher_lr", "teacher_meta_inner_lr", "teacher_meta_max_grad_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and >0")
        from .teacher_equations import resolve_teacher
        _, initial, _, selected, _ = resolve_teacher(self)
        lr_names = {"kan"} if self.teacher_cost == "kan" else initial.keys()
        if set(self.teacher_parameter_lrs) - lr_names:
            raise ValueError("Unknown teacher_parameter_lrs name")
        if any(not isinstance(v, (int,float)) or isinstance(v,bool) or not math.isfinite(v) or v<=0
               for v in self.teacher_parameter_lrs.values()):
            raise ValueError("Teacher learning rates must be finite and >0")
        if selected and (self.force_action is not None or
                         (self.max_executions < 2 and self.teacher_cost != "kan")):
            raise ValueError("Learnable teacher requires learned routing and K>=2, except full-action KAN supports K=1")
        if self.teacher_update == "bilevel" and (not self.detach_teacher or self.teacher_routing_weight <= 0 or self.aux_weight <= 0):
            raise ValueError("Bilevel teacher requires detached importance and positive TGR/aux weights")
        if self.budget_scope not in {"global", "layer"}:
            raise ValueError("budget_scope must be global or layer")
        if not (0.0 <= self.compute_budget_ratio <= float(self.max_executions)):
            raise ValueError(
                "compute_budget_ratio must lie in [0, max_executions]"
            )
        if not (0.0 <= self.parameter_budget_ratio <= 1.0):
            raise ValueError("parameter_budget_ratio must lie in [0, 1]")
        tol = max(1e-6, 10.0 * float(self.eps))
        if self.compute_budget_ratio + tol < self.parameter_budget_ratio:
            raise ValueError(
                "Exact resource targets require compute_budget_ratio >= "
                "parameter_budget_ratio"
            )
        if self.compute_budget_ratio - tol > (
            float(self.max_executions) * self.parameter_budget_ratio
        ):
            raise ValueError(
                "Exact resource targets require compute_budget_ratio <= "
                "max_executions * parameter_budget_ratio"
            )
        if self.max_executions == 1 and abs(
            self.compute_budget_ratio - self.parameter_budget_ratio
        ) > tol:
            raise ValueError(
                "For max_executions=1, exact targets require compute_budget_ratio "
                "to equal parameter_budget_ratio"
            )
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.router_hidden_size < 0:
            raise ValueError("router_hidden_size must be >= 0")
        if self.force_action is not None and not (0 <= int(self.force_action) <= self.max_executions):
            raise ValueError("force_action must lie in [0, max_executions]")
        if not (0.0 < self.router_init_once_probability < 1.0):
            raise ValueError("router_init_once_probability must lie in (0, 1)")
        if self.survival_consistency_weight < 0.0:
            raise ValueError("survival_consistency_weight must be >= 0")
        if self.recursive_residual_scaling not in {
            "none", "uniform", "normalized_power", "learnable_rezero"
        }:
            raise ValueError(
                "recursive_residual_scaling must be one of: "
                "none, uniform, normalized_power, learnable_rezero"
            )
        if self.recursive_residual_scale_budget < 0.0:
            raise ValueError("recursive_residual_scale_budget must be >= 0")
        if self.recursive_residual_scale_exponent < 0.0:
            raise ValueError("recursive_residual_scale_exponent must be >= 0")
        if not (0.0 < self.projection_safety_margin < 1.0):
            raise ValueError(
                "projection_safety_margin must lie strictly between 0 and 1"
            )

    @property
    def num_actions(self) -> int:
        return self.max_executions + 1

    def teacher_cost_normalization(self):
        """Fixed constants covering initial values or the declared parameter box."""
        from .teacher_equations import resolve_teacher
        return resolve_teacher(self)[-1]

    def effective_router_init_once_bias(self) -> float:
        """Bias that preserves the target initial execute-once probability.

        There are K competing non-once actions (0 and 2..K), all initialized
        at logit zero.  Therefore p_once = exp(b)/(exp(b)+K), giving
        b = log(K*p/(1-p)).
        """
        p = float(self.router_init_once_probability)
        return math.log(float(self.max_executions) * p / (1.0 - p))

    def recursive_residual_scale(self, depth: int) -> float:
        """Return eps_j for the j-th execution.  depth=1 is always exact."""
        j = int(depth)
        if j <= 1:
            return 1.0
        K = int(self.max_executions)
        if self.recursive_residual_scaling == "none":
            return 1.0
        if self.recursive_residual_scaling == "learnable_rezero":
            # Actual scales are layer-specific nn.Parameter values.  Returning
            # the initialization here is useful for configuration summaries.
            return float(self.recursive_residual_learnable_init)
        if K <= 1:
            return 0.0
        budget = float(self.recursive_residual_scale_budget)
        if self.recursive_residual_scaling == "uniform":
            return budget / float(K - 1)
        zeta = float(self.recursive_residual_scale_exponent)
        denom = sum(float(r) ** (-zeta) for r in range(2, K + 1))
        if denom <= 0.0:
            return 0.0
        return budget * (float(j) ** (-zeta)) / denom

@dataclass
class TBoltConfig(TBoltRoutingConfig, ModelConfig):
    """Only T-BOLT controls; other methods own separate configuration classes."""
    method: str = "tbolt"

    def validate(self):
        ModelConfig.validate(self)
        TBoltRoutingConfig.validate(self)

