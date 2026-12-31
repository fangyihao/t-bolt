# T-BOLT

**Token-aware, Budget-constrained, Optimal-transport-inspired Looped Transformer**

Research code for budget-constrained dynamic-depth language models, teacher-guided
routing, and comparisons with recursive and conditional-computation baselines.

This is the canonical source repository for T-BOLT code updates.

See [the experiment and evaluation guide](#experiment-and-evaluation-guide) for installation,
training, checkpoint continuation, dataset caching, validation, and experiment commands.

- [Command-line entry point](depth_cli.py)
- [Experiment launcher](run_all_experiments.sh)
- [Experiment matrix](comparison_matrix.json)
- [Training plans](training_plans)
- [Regression tests](tests)
- [Upstream sources and attribution](upstream_sources.json)

Install the appropriate device-specific PyTorch build before the remaining
[requirements](requirements.txt), as described in [Environment](#1-environment).

## Contents

- [Experiment defaults and optimizer settings](#experiment-and-evaluation-guide)
- [Environment setup](#1-environment)
- [Suite selection and quick start](#suite-selection-and-quick-start)
- [Continual pretraining and model selection](#3-continual-pretraining-and-model-selection)
- [Full experiment matrix](#6-full-experiment-matrix)
- [Checkpoint continuation](#9-resume-behavior)
- [Validation NLL and perplexity](#10-validation-nll-and-perplexity)
- [Downstream evaluation](#11-downstream-evaluation)
- [Dataset caching](#cache-training-and-evaluation-datasets-independently)
- [Multi-GPU training](#multi-gpu-data-parallel-training)
- [Huawei Ascend NPU](#huawei-ascend-npu)
- [Baseline implementations, repositories and fairness](#19-baseline-implementations-repositories-and-fairness)
- [Validation record](#20-validation-record)

## Experiment and evaluation guide

**Updated 23 December 2026.** The unified suite contains 93 configurations per seed: 20 grouped comparisons and 73 T-BOLT ablations/sweeps. The launcher and Python CLI default to AdamC with ScheduleFree+, using a local implementation of the paper's Algorithm 1 and explicit default LR ceilings for continual pretraining. Optimizer ownership remains configurable, including experimental AdamW/Muon ScheduleFree+ adaptations.

Periodic validation uses every native training rank. Final checkpoint evaluation
uses `NUM_DEVICES` by default, with an independent `EVAL_NUM_DEVICES` override.
Complete scoring batches are preserved across workers; see distributed validation
and checkpoint evaluation below.

Current checks cover all 93 generated train/evaluate command pairs, baseline
architecture/prior/capacity resolution, finite model gradients, exact checkpoint
continuation and resource reports. The preceding KAN checks cover fits,
hypergradients, K=1 continuation, zero-rate priors and no-TGR controls.
Earlier default-selection checks cover AdamC ScheduleFree+,
teacher/baseline filters, resume/skip handling, explicit constant/linear/WSD and
component overrides, and ZeRO-stage guards. No full-scale training run was
performed for this default change.

**T-BOLT now shares budgets across layers by default** (`TBOLT_BUDGET_SCOPE=global`).
Use a fresh output root to test this change. `TBOLT_BUDGET_SCOPE=layer` retains
uniform per-layer targets for comparison; see Exact resource-target semantics.

Sections 6.E–6.H share primary budgets of compute=1.50 and active-parameter=0.75,
with targeted checks at compute=1.00 or 2.25. Their run tables show explicit
budgets; use a fresh output root for these changed-budget experiments.

**Default T-BOLT teacher:** a saturating-initialized KAN with bilevel updates,
matching `teacher_kan_saturating_bilevel`. Its separate AdamW learning rate is
`1e-6`, with zero weight decay and a constant schedule. The first hyperupdate
is eligible after 100 completed model optimizer updates; subsequent updates
occur every **100 optimizer updates**. The virtual router SGD rate is `1e-4`.
The default uses fixed affine bounds `[-280,196]` and TGR weight
`9.843426883308716`. KAN initialization covers skip, once and recursive actions.

The launcher still defaults to the full suite (`EXPERIMENT_SUITE=all`,
`EXPERIMENT_FILTER='*'`). All general T-BOLT comparisons and sections B–C and E–G
use the saturating-initialized KAN and the common affine envelope/TGR weight.
At K=1 it learns skip/once costs, with no repeat-shape regularizer. Section E
varies the saturating prior's initialization rate eta; the KAN then learns the
costs, so these are not fixed power-law decay comparisons. No-TGR controls keep
the fitted KAN frozen for diagnostics and disable teacher learning. The two
no-repeat-penalty runs are removed because this teacher has no kappa term.
Section H retains its explicit teacher-equation comparisons. Its saturating
bilevel KAN uses interval 100; other KAN priors retain interval 10. These
intervals count optimizer updates, not microsteps. For isolated prior
comparisons, match the cadence as well as the training budget.

Use a fresh `OUTPUT_ROOT` when testing the new default. Existing completed runs
remain skipped by `SKIP_EXISTING=1`; exact resume requires the checkpoint's
original teacher/configuration and equation provenance. The K=1 support changes
the teacher source fingerprint; checkpoints saved before that source change
must be continued using their original bundle. Optimizer reset does not bypass
provenance checks or convert an analytical teacher to a KAN.
The bilevel path uses disjoint tuning documents (automatic 1% holdout unless
an explicit tuning source is supplied), eager attention, and FP32/BF16. The
launcher checks pending runs that inherit the default as well as explicit
teacher ablations. The named default run can be selected with:

```bash
EXPERIMENT_SUITE=tbolt \
EXPERIMENT_FILTER='teacher_kan_saturating_bilevel_c150_p075' \
OUTPUT_ROOT=kan_saturating_bilevel_runs \
bash run_all_experiments.sh
```

### Optimizer and schedule selection

All custom optimizer, parameter-group and learning-rate schedule implementations
are in `depth_cli.py`: `AdamC`, `AdamCScheduleFreePlusPaper`,
`ComposedScheduleFreePlus`, `ScheduleFreePlus`, `LRSchedule`,
`ComponentLRSchedules`, `TeacherLRSchedule` and `HybridOptimizer`.
The separate optimizer/schedule Python modules have been
removed; import these classes from `depth_cli` when using them programmatically.
Component overrides are optional; existing global schedule arguments retain
their behavior when no component map is supplied.

New runs default to `OPTIMIZER=adamc`, `LR_SCHEDULE=schedulefree_plus`, and
`ZERO_STAGE=0` (single device or DDP). Backbone, router, and ReZero groups inherit
this choice unless explicitly overridden. Separate learnable-teacher optimizers
retain AdamW and their constant schedule unless a supported teacher schedule is
selected. ScheduleFree+ defaults to Adam betas `[0.9,0.95]`, zero weight decay,
and the existing per-component learning-rate ceilings.

For exact continuation of a checkpoint trained with Muon/AdamW and constant
rates, explicitly set `OPTIMIZER=muon_adamw LR_SCHEDULE=constant`. To switch an
unfinished run to the new defaults, use `RESET_OPTIMIZER_ON_RESUME=1`; this resets
optimizer/schedule state as described under checkpoint continuation. Use a fresh
`OUTPUT_ROOT` when comparing recipes. `SKIP_EXISTING=1` still skips completed
runs; changing defaults does not retrain them automatically.

| Optimizer | Hidden backbone matrices | Other backbone parameters | Router / ReZero gates |
| --- | --- | --- | --- |
| `adamw` | AdamW | AdamW | AdamW |
| `adamc` | AdamC | AdamC | AdamC |
| `muon_adamw` | Muon | AdamW | AdamW |
| `muon_adamc` | Muon | AdamC | AdamC |
| `muon` | Alias for `muon_adamw` | AdamW fallback | AdamW fallback |
| `auto` | Muon if installed, otherwise AdamW | AdamW | AdamW |

Muon is restricted to eligible two-dimensional hidden weight matrices. Embeddings,
output heads, normalization parameters, biases, scalar gates and other shapes
use an adaptive optimizer. Shared/tied parameters have one owner. Explicit Muon
selections fail if the installed PyTorch build lacks `torch.optim.Muon`;
only `auto` can select AdamW instead. Muon uses PyTorch's public implementation
with Nesterov momentum and `adjust_lr_fn="match_rms_adamw"`.

Use `--optimizer-groups` (launcher `OPTIMIZER_GROUPS`) to override any of
`backbone_matrix`, `backbone_other`, `router`, `recursive_residual` with
`adamw` or `adamc`; `muon` is allowed only for `backbone_matrix`. For example:

```bash
# AdamC backbone with AdamW router and residual gates
--optimizer adamc --optimizer-groups '{"router":"adamw","recursive_residual":"adamw"}'

# Muon hidden matrices, AdamC fallback, AdamW router (all three algorithms)
--optimizer muon_adamc --optimizer-groups '{"router":"adamw"}'
```

Teacher cost coefficients keep their separate AdamW optimizer and their configured
per-parameter learning rates. ReZero and teacher groups always have zero decay.
The bilevel teacher's virtual router step remains SGD; it does not differentiate
through the real optimizer or ScheduleFree+ state.

| Setting | CLI | Launcher | Default |
| --- | --- | --- | --- |
| Optimizer preset | `--optimizer` | `OPTIMIZER` | `adamc` |
| Role overrides | `--optimizer-groups` | `OPTIMIZER_GROUPS` | `{}` |
| Training schedule | `--lr-schedule` | `LR_SCHEDULE` | `schedulefree_plus` |
| Linear/WSD options | `--lr-schedule-options` | `LR_SCHEDULE_OPTIONS` | `{}` |
| ScheduleFree+ options | `--schedulefree-options` | `SCHEDULEFREE_OPTIONS` | `{}` |
| Component schedules | `--lr-schedule-groups` | `LR_SCHEDULE_GROUPS` | `{}` (inherit global model schedule) |
| Adaptive moment coefficients | `--adam-betas` | `ADAM_BETAS` | `[0.9,0.95]` for ScheduleFree+; `[0.9,0.999]` otherwise |
| Adaptive epsilon | `--adam-eps` | `ADAM_EPS` | `1e-8` |
| Weight decay | `--weight-decay` | `WEIGHT_DECAY` | `0` for ScheduleFree+; `0.1` otherwise |
| AdamC-only decay override | `--adamc-weight-decay` | `ADAMC_WEIGHT_DECAY` | Inherit weight decay |

All presets and role compositions support `constant`, `linear`, `wsd`, and
`schedulefree_plus` within the backend restrictions below. ScheduleFree+ remains
a **schedule argument**, although implementing it requires parameter averaging
and optimizer integration in addition to choosing a learning rate.

```bash
# AdamC ScheduleFree+ with default effective-rate ceilings
OPTIMIZER=adamc LR_SCHEDULE=schedulefree_plus ZERO_STAGE=0 \
  OUTPUT_ROOT=./experiments_adamc_sfplus bash run_all_experiments.sh

# Experimental Muon/AdamC ScheduleFree+ composition
OPTIMIZER=muon_adamc LR_SCHEDULE=schedulefree_plus ZERO_STAGE=0 \
  OUTPUT_ROOT=./experiments_muon_adamc_sfplus bash run_all_experiments.sh

# Experimental AdamW ScheduleFree+ composition
OPTIMIZER=adamw LR_SCHEDULE=schedulefree_plus ZERO_STAGE=0 \
  OUTPUT_ROOT=./experiments_adamw_sfplus bash run_all_experiments.sh

# Muon/AdamW + WSD
OPTIMIZER=muon_adamw LR_SCHEDULE=wsd \
  LR_SCHEDULE_OPTIONS='{"warmup_steps":100,"decay_steps":200,"min_lr_ratio":0.1}' \
  OUTPUT_ROOT=./experiments_muon_wsd bash run_all_experiments.sh

# AdamC + linear decay
OPTIMIZER=adamc LR_SCHEDULE=linear \
  LR_SCHEDULE_OPTIONS='{"warmup_steps":100,"min_lr_ratio":0.1}' \
  OUTPUT_ROOT=./experiments_adamc_linear bash run_all_experiments.sh
```

Add `DRY_RUN=1` to inspect commands. Use separate output roots for comparisons;
existing `final.pt` files otherwise trigger the completed-run skip. Every selected
optimizer, group override and schedule reaches all selected suite configurations.

### Different schedules for different components

Use `--lr-schedule-groups` (launcher: `LR_SCHEDULE_GROUPS`) to assign a schedule
and its options to each component. Unspecified model components inherit
`--lr-schedule`; an empty map selects the global policy.
Optimizer selection remains independent through
`--optimizer` and `--optimizer-groups`.

| Component key | Parameters and precedence |
| --- | --- |
| `backbone` | Both backbone roles; convenient shared default |
| `backbone_matrix` | Eligible hidden matrices; overrides `backbone` for this role |
| `backbone_other` | Embeddings, heads and other backbone tensors; overrides `backbone` for this role |
| `router` | Router parameters |
| `recursive_residual` | Learnable recursive residual/ReZero gates |
| `teacher` | Learnable teacher-cost parameters; retains constant AdamW unless explicitly assigned |

A value can be a schedule name or an object with `schedule` and `options`.
Model components accept `constant`, `linear`, `wsd`, and `schedulefree_plus`.
Absent/frozen components are ignored, allowing one map across experiment suites.
Teacher controls accept constant/linear/WSD. ScheduleFree+ is rejected for
teachers because their bilevel objective and parameter-view semantics differ
from the model update.

For WSD on the backbone, linear decay on the router, and constant gate rates:

```bash
OPTIMIZER=adamc LR_SCHEDULE=constant \
  LR_SCHEDULE_GROUPS='{"backbone":{"schedule":"wsd","options":{"warmup_steps":100,"decay_steps":200}},"router":{"schedule":"linear","options":{"warmup_steps":50}},"recursive_residual":"constant"}' \
  OUTPUT_ROOT=./experiments_component_schedules bash run_all_experiments.sh
```

For ScheduleFree+ on the backbone with a different router schedule:

```bash
OPTIMIZER=adamc LR_SCHEDULE=schedulefree_plus \
  SCHEDULEFREE_OPTIONS='{"warmup_steps":100,"c_warmup":200}' \
  LR_SCHEDULE_GROUPS='{"router":{"schedule":"linear","options":{"warmup_steps":50}},"recursive_residual":"constant"}' \
  OUTPUT_ROOT=./experiments_mixed_sfplus bash run_all_experiments.sh
```

The equivalent CLI option is, for example,
`--lr-schedule-groups '{"backbone":"wsd","router":"linear","recursive_residual":"constant"}'`.
All selected suites and filters receive the map. Existing skip/resume decisions
still use the run's output directory: use a new `OUTPUT_ROOT` for a new experiment,
or explicitly reset the optimizer when changing schedules on an interrupted run.

Each component's `options` uses its selected schedule's schema. If its kind
matches the global schedule, its options extend the corresponding global options;
otherwise it starts from the new kind's defaults. ScheduleFree+ components extend
`SCHEDULEFREE_OPTIONS`. Explicit component options take precedence. Without a
`TRAINING_PLAN`, Linear/WSD horizons follow the configured microstep limit and
accumulation schedule (`ceil(MAX_STEPS / GRAD_ACCUM)` for fixed accumulation).
Plans with unresolved epoch stages require explicit `options.total_steps` for
each Linear/WSD component; ScheduleFree+ and constant schedules do not need a
known horizon. All durations count optimizer updates, not microbatches. The
examples are illustrative; choose warmup and decay lengths that fit the run.

When component overrides are active, unspecified Adam betas and weight decay
resolve **per component**: ScheduleFree+ uses `(0.9, 0.95)` and decay 0, while
ordinary schedules use `(0.9, 0.999)` and decay 0.1. Explicit `ADAM_BETAS`,
`WEIGHT_DECAY`, and `ADAMC_WEIGHT_DECAY` retain their overrides. Gates and teacher
parameters retain zero decay. Learning-rate ratios continue to use the existing
backbone/router/gate settings; teacher parameter-specific rates remain separate.

Teacher linear/WSD schedules require an explicit `options.total_steps` in
**teacher optimizer updates**, for example:

```bash
LR_SCHEDULE_GROUPS='{"teacher":{"schedule":"linear","options":{"total_steps":100,"warmup_steps":5,"min_lr_ratio":0.1}}}'
```

That clock advances only when teacher gradients are present: on joint teacher
updates or actual bilevel hyperupdates. It does not advance during ordinary
model updates with no teacher gradients, and it preserves the hand-set ratios
between teacher parameter rates. This separate horizon avoids guessing the
bilevel update count from the model's accumulation, interval and warmup settings.

Components with identical ScheduleFree+ options share one policy and its
Polyak statistic; components with different options use separate policies.
Each such policy uses the accumulated total model objective but only its owned
parameters' gradient norm and inner-product correction. Applying this rule to
a subset of model parameters is a **blockwise experimental extension** of the
paper's full-model algorithm. It does not reproduce the paper's full-model
training recipe. A ScheduleFree+ component with all gradients absent skips its
update and clock; a zero denominator with present gradients still fails explicitly.

Mixed checkpoints export averaged `x` only for ScheduleFree+ components and
current parameters for other components; resume restores the saved training `y`
only where needed. The checkpoint records component ownership, policy kinds,
options, counters, averaging buffers and teacher schedule state. Normal resume
restores saved options/horizons. Changing active assignments, backbone splitting,
or ScheduleFree+ policy grouping requires `--reset-optimizer-on-resume` (launcher:
`RESET_OPTIMIZER_ON_RESUME=1`). A reset restarts the schedule counters; automatic
model linear/WSD horizons use the remaining optimizer updates, while explicit
horizons, including teacher horizons, retain their requested values. Previous
global-only paper-based checkpoints still resume exactly with no component map.

Logs include `schedule/<component>/completed_updates` and
`schedulefree/<component>/<metric>` alongside each optimizer group's LR.
Component overrides support native stages 0/1, including ScheduleFree+ mixed
with constant/linear/WSD components. Stage 1 requires at least two workers.
DeepSpeed stages 2/3 reject these policies. Offline two-worker checks cover
ScheduleFree+ ownership, global statistics, parameter views and continuation;
live Gloo, CUDA/NCCL and Ascend/HCCL execution still require target testing.

### Two AdamC coefficient conventions

For constant/linear/WSD, `AdamC` in `depth_cli.py` implements Algorithm 1 of
[Why Gradients Rapidly Increase Near the End of Training](https://arxiv.org/abs/2506.02285).
The adaptive gradient update is Adam's. Corrected groups use decay
`lr_t**2 / peak_lr * weight_decay`; other groups use `lr_t * weight_decay`.
The fixed `peak_lr` is the group's initial configured learning rate and is
checkpointed. The normalized-layer approximation is explicit: linear weight
matrices excluding embeddings and output heads receive the correction; biases,
norm parameters, non-linear matrix parameters and other tensors retain ordinary
decay. This architecture-independent heuristic is not proof of exact scale
invariance for each supported backbone. A constant peak LR makes AdamC equal
to AdamW with matched settings. The constructor records corrected/uncorrected
groups so checkpoints and logs make this classification inspectable.

For ScheduleFree+, AdamC uses Algorithm 1's rule `z -= alpha_t**2 * decay * y`
on **every decayed AdamC group**, without division by a fixed peak LR. This is
the paper's schedule-free decay convention. An ordinary AdamW/AdamC decay coefficient
cannot be copied across these conventions as an equivalent setting. Use
`--adamc-weight-decay` when tuning AdamC separately inside a mixed composition.
No nonzero decay coefficient is silently inferred for ScheduleFree+.

### Paper-based AdamC ScheduleFree+ and experimental compositions

`AdamCScheduleFreePlusPaper` in `depth_cli.py` is a local implementation of
**Algorithm 1, page 18** of [ScheduleFree+: Scaling Learning-Rate-Free &
Schedule-Free Learning to Large Language Models](https://arxiv.org/pdf/2605.19095v1).
No vendored optimizer block, runtime source hash, pinned ScheduleFree+ repository,
or additional optimizer package is required. All optimizer and schedule code
remains in `depth_cli.py`.

The implementation follows the algorithm's ordered equations. With one-based
optimizer update index `t`, it computes the annealed outer coefficient,
the correction `I = beta_t * <g, z - x>`, the raw gradient-L1 EMA `e`,
its bias-corrected value `e_hat`, and `eta = max(0, F + I) / e_hat`.
The paper's effective group rate is `alpha_raw = gamma_t * eta`. The CLI's
default guarded policy uses `alpha = min(alpha_raw, max_lr_ratio * base_group_lr)`;
set `max_lr_ratio=null` for the uncapped paper rate. This ceiling is an explicit
engineering extension, not an equation from the paper. AdamC applies
`z -= alpha**2 * weight_decay * y`, updates bias-corrected Adam moments,
then forms the weighted evaluation iterate `x` and next training iterate `y`.

| Paper component | Implementation |
| --- | --- |
| Polyak EMA | Store raw `e`; divide by `1 - polyak_beta**t` only when computing the denominator |
| Momentum annealing | Log-linear interpolation of `1 - beta`, using `min(t / T_anneal, 1)` |
| LR warmup | `gamma_t = mapped_group_multiplier * min(t / warmup_steps, 1)`; zero disables it |
| Averaging warmup | `c_t = 1` through `t <= c_warmup`; no weights accumulate during this interval |
| Weighted averaging | `w_t = t**r * max_alpha**weight_lr_power`, followed by `c_t = w_t / sum(w)` |
| Decay and return point | Quadratic decay uses the stored training point `y`; evaluation/checkpoint export uses `x` |

Where the paper's prose differs from its pseudocode, **Algorithm 1 takes
precedence**: only the denominator receives an EMA (the numerator uses the
current `F + I`), and decay is evaluated at `y`, although Section 6.1's standalone
AdamC equation writes decay at `z`. These choices are explicit in the code.

The CLI maps each group's configured LR to
`options.lr * configured_group_lr / configured_backbone_lr`. The default
backbone multiplier is 1; router and residual-gate ratios remain user-controlled.
One unweighted global gradient-L1 statistic serves all model groups, while
each group maintains its effective-rate maximum and averaging weights.
With the ceiling disabled, equal-rate AdamC groups recover the single-vector algorithm; unequal group
rates are the bundle's explicit extension. Teacher controls remain separate.

`ComposedScheduleFreePlus` uses the same scalar policy with these extensions:

| Group algorithm | Decay applied to z at training point y | Gradient direction |
| --- | --- | --- |
| AdamC | `alpha**2 * decay * y` | Bias-corrected Adam moments |
| AdamW | `alpha * decay * y` | Bias-corrected Adam moments |
| Muon | `alpha * decay * y` | Installed public PyTorch Muon, including shape/RMS scaling |

AdamW/Muon compositions remain experimental. The paper's fully decoupled AdamC
decay rationale and L1 step-size approximation do not establish equivalent
behavior for linear-decay or orthogonalized updates. Muon has only its own
momentum buffer, with no hidden Adam moments.

| ScheduleFree+ JSON option | Default | Meaning |
| --- | --- | --- |
| `lr` | `1.0` | Global adaptive multiplier; not an absolute learning rate |
| `max_lr_ratio` | `1.0` | Cap each effective rate at this multiple of its configured base LR; `null` disables the ceiling |
| `warmup_steps` | `0` | Linear multiplier warmup, in optimizer updates |
| `c_warmup` | `0` | Initial updates with x tracking z |
| `sf_beta1` | `0.9` | Outer interpolation coefficient |
| `sf_beta1_max` | `0.965` | Annealing endpoint |
| `sf_beta1_anneal_steps` | `0` | Zero disables outer-momentum annealing |
| `polyak_beta` | `0.9` | Raw gradient-norm EMA coefficient; changed from the earlier default of zero |
| `r` | `0.0` | Polynomial averaging exponent; 1 is available for long runs |
| `weight_lr_power` | `2.0` | Running maximum effective-rate exponent |

Betas, epsilon and decay use their dedicated CLI arguments. `decay_mode` is
rejected; `--optimizer` chooses decay. No nonzero weight decay or run-dependent
warmup duration is silently inferred. An example enabling both warmups is:

```bash
OPTIMIZER=adamc LR_SCHEDULE=schedulefree_plus ZERO_STAGE=0 \
  SCHEDULEFREE_OPTIONS='{"warmup_steps":100,"c_warmup":200,"polyak_beta":0.9}' \
  OUTPUT_ROOT=./experiments_adamc_sfplus_warmup bash run_all_experiments.sh
```

Choose durations in **optimizer updates**, accounting for gradient accumulation.
The example is illustrative, not a tuned T-BOLT recipe or a reproduction of the
paper's benchmark results. For long runs, `r=1` and a chosen
`sf_beta1_anneal_steps` enable the paper's weighted/annealed variant.

The policy uses the actual total backward objective averaged over microbatches
(including a partial final window) and replicated DDP ranks. DDP gradients are
not reduced again. ScheduleFree+ gradients are checked but **not externally
clipped**: Algorithm 1 uses the same raw gradient for the denominator, correction
and moments. Ordinary-schedule components and joint teacher parameters retain
norm clipping, measured over only those parameters. Bilevel teachers keep their
separate hypergradient clipping. Auxiliary-loss weights, offsets and normalization
still affect the Polyak step; these are training-recipe choices outside the algorithm.
Native FP32/BF16/FP64 iterate and moment buffers are retained, while
L1/inner-product reductions use FP32 (FP64 for FP64 parameters). Parameters with
`grad is None` are skipped, with shared update clocks; this is an explicit
conditional-parameter convention beyond the paper's full-vector pseudocode.
Nonfinite inputs, all-absent gradients, sparse/sharded gradients and a zero
Polyak denominator fail before update state changes. No epsilon denominator
floor is added. The explicit `max_lr_ratio` ceiling is enabled by default and
recorded in configuration, logs and checkpoints. The low-level
`AdamCScheduleFreePlusPaper` class remains uncapped unless a group supplies
`max_lr`; CLI policies supply it according to `max_lr_ratio`.

### Numerical stability and source walkthrough

An all-model ScheduleFree+ run can diverge when ordinary learning rates are
mistaken for absolute rates. For example, backbone/router/gate values of
`1e-5`, `1e-4`, and `5e-4` formerly supplied multipliers of `1`, `10`, and `50`
to an unbounded adaptive rate. Moreover, clipping gradients before computing
the Polyak denominator shrinks that denominator while leaving the objective
unchanged. At the first update, clipping by a factor `s` increases the computed
Polyak rate by `1/s` (the initial inner-product correction is zero).

The current CLI defaults address these two interactions:

- Keep ScheduleFree+ gradients unclipped for consistent objective/gradient statistics.
- Limit each group's effective rate to its configured base LR by default.
- Measure gradient norms with scaled reductions, avoiding squared-sum overflow
  when finite BF16/FP32 gradients are large.
- Reject genuinely non-finite gradients before any optimizer update, reporting
  offending parameter names. Do not set `error_if_nonfinite=False` or replace
  non-finite gradients with zero to hide a divergent run.
- Log each actual ScheduleFree+ update, its effective rates, `lr_uncapped/<group>`,
  `lr_cap_active/<group>`, cap-hit counts and gradient norm to the local log/W&B.

Every readable ScheduleFree+ `[INFO]` update line includes `effective_lr[...]`
for the applied rates, `uncapped_lr[...]` for the adaptive proposals before any
ceiling, and `capped_groups=hits/total` for the number of ScheduleFree+ parameter
groups whose proposals were clipped. Both rate lists use the same group names
and six significant digits. Uncapped rates are printed even with
`max_lr_ratio=1.0`; no extra logging flag or optimizer reset is required.
When the ceiling is disabled or does not bind, the applied and proposed rates
are equal. Structured `[METRICS]` records and W&B retain the full-precision
`lr/<group>`, `lr_uncapped/<group>`, and `lr_cap_active/<group>` values. Mixed
component schedules report only their ScheduleFree+ groups in these lists.

The ceiling changes the optimization recipe. If it binds persistently, the run
uses bounded rates rather than fully learning-rate-free behavior; compare that
recipe separately from an uncapped paper reproduction. Neither a ceiling nor
finite-gradient checks guarantee convergence on every model or dataset.

For the 16,384-microstep run with accumulation 128, there are only **128 optimizer
updates**. Here is an explicit all-model guarded configuration with eight-update
learning-rate and averaging warmups:

```bash
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
OPTIMIZER=adamc LR_SCHEDULE=schedulefree_plus LR_SCHEDULE_GROUPS='{}' \
SCHEDULEFREE_OPTIONS='{"max_lr_ratio":1.0,"warmup_steps":8,"c_warmup":8}' \
BACKBONE_LR=1e-5 ROUTER_LR=1e-4 REZERO_LR=5e-4 \
MAX_STEPS=16384 GRAD_ACCUM=128 BATCH_SIZE=8 \
OUTPUT_ROOT=./sfplus_guarded bash run_all_experiments.sh
```

This is a conservative starting configuration, not a tuned performance result.
Warmup durations count optimizer updates. The adaptive multiplier ramps up;
the fixed safety ceiling may still bind during warmup. “All model components”
means backbone, router and learnable residual gates; teacher-cost parameters
still use their separately scheduled AdamW optimizer.

Every implementation below is in `depth_cli.py`:

| Function/class | Responsibility |
| --- | --- |
| `_schedulefree_coefficients` | Raw L1 EMA, bias correction, Polyak scalar, warmup, optional ceiling and averaging coefficient |
| `AdamCScheduleFreePlusPaper.step_func` | Gradient/inner-product reductions, scalar plans, AdamC decay, x/y/z updates |
| `AdamCScheduleFreePlusPaper._update_direction` | Bias-corrected first/second Adam moments and the z update |
| `ComposedScheduleFreePlus` | Experimental AdamW/Muon directions and decay conventions |
| `ScheduleFreePlus.__init__` | Map role LR ratios and absolute safety ceilings into optimizer groups |
| `prepare_schedulefree_gradients` | Finite checks and clipping only outside ScheduleFree+ ownership |
| `_train_worker` | Match accumulation/rank-averaged objective and gradients; call the policy once per update |
| `HybridOptimizer.checkpoint_parameters` | Export averaged x and restore training y; preserve optimizer state for resume |

The main scalar/update order is:

```python
e = beta_p * e + (1 - beta_p) * grad_l1 * sqrt(pi / 2)
e_hat = e / (1 - beta_p**t)
eta = max(0, objective + beta_sf * inner_product_g_z_minus_x) / e_hat
alpha_raw = group_multiplier * warmup_factor * eta
alpha = min(alpha_raw, max_lr) if max_lr is not None else alpha_raw
# Averaging weights use the applied alpha, including any ceiling.
z -= alpha**2 * weight_decay * y
z -= alpha * corrected_first_moment / (sqrt(corrected_second_moment) + eps)
x = (1 - c) * x + c * z
y = beta_sf * x + (1 - beta_sf) * z
```

### Linear/WSD and checkpoint continuation

All schedule lengths count optimizer updates. `total_steps` defaults to
`ceil(MAX_STEPS/GRAD_ACCUM)` (or the baseline-specific step allowance).
`warmup_steps` defaults to 0, `min_lr_ratio` to 0. WSD `decay_steps` defaults
to 10% of the horizon rounded up, capped at the post-warmup length.
Warmup update i uses `i/warmup_steps` times peak LR. Linear starts its decay
after warmup; WSD holds peak until `total_steps-decay_steps`. Both reach the
floor on the final planned update and hold it afterward. A one-update run uses
peak LR. For example, 16,384 microbatches with accumulation 128 give only 128
optimizer updates; choose horizons that fit the actual run.

Normal resume restores saved optimizer settings, learning rates, moments,
schedule horizon, data/RNG and teacher state. Increasing MAX_STEPS does not
stretch the saved linear/WSD schedule. ScheduleFree+ checkpoints export averaged
x for evaluation and retain x/y/z, moments, per-group counters and mode in the
optimizer state. Resume restores y; a failed save restores the training view.
ScheduleFree+ defaults to `state_precision="float32"`: BF16 models use FP32
master x/y/z iterates and optimizer moments, and only the model-facing x/y
weights are rounded to BF16. FP32 and FP64 models retain their own precision.
This prevents small updates and weighted averages from disappearing through
BF16 rounding. It increases BF16 optimizer-state memory: the five Adam state
arrays (x/y/z and two moments) use approximately 20 bytes per updated parameter,
excluding model weights, gradients and temporary tensors.
`SCHEDULEFREE_OPTIONS='{"state_precision":"parameter"}'` selects
parameter-dtype arithmetic for explicit numerical comparisons.

Exact resume requires explicit saved precision, dtype and optimizer settings.
To change from parameter-dtype state to FP32 masters, reset the optimizer.
Checkpoint loading preserves FP32 tensors directly, rather than first casting
them to BF16. Missing precision is rejected; it is never inferred.

Switch optimizer, ownership or schedule with:

```bash
--resume-from-checkpoint /path/to/checkpoint-2000.pt \
--reset-optimizer-on-resume --optimizer adamc --lr-schedule schedulefree_plus
```

The launcher equivalent includes `RESET_OPTIMIZER_ON_RESUME=1`. Reset preserves
model weights, data/RNG and global microstep, while starting fresh optimizer
moments and schedule counters. From a ScheduleFree+ checkpoint it starts from
exported x. Current ScheduleFree+ policy state is schema 6
(`gradient_policy=unclipped_schedulefree_v1`) with algorithm identifier
`schedulefree_plus_paper_algorithm1_v1`. Ordinary resume requires the complete
current policy and optimizer metadata. Reset skips optimizer/schedule loading;
it still requires a complete current model configuration and training state.
Ordinary AdamW/Muon checkpoints with unchanged parameter grouping retain the
existing native resume path. Changed grouping requires a reset.

### Runtime scope and provenance

Constant/linear/WSD with AdamW, AdamC and Muon compositions use native stages
0/1. ScheduleFree+ also supports native stages 0/1: stage 0 uses replicated
state, while stage 1 shards its master iterates and moments across DDP workers.
DeepSpeed stages 2/3 remain restricted to constant AdamW without group overrides.
Unsupported combinations fail explicitly. CPU tests do not validate CUDA,
Ascend NPU, large-model convergence or throughput. Two-worker offline collective
tests verify sharded arithmetic and control flow, not a live communication backend.

Adam groups store five master tensors (x/y/z plus two moments); Muon groups
store four (x/y/z plus momentum). This excludes model parameters, gradients and
temporaries. The default stores BF16/FP32-model state in FP32 and FP64-model state
in FP64; explicit parameter-precision mode halves these buffers for BF16 at the
cost of losing sufficiently small updates. The implementation and compositions favor clarity
and reproducibility over fused performance. No new optimizer package is needed.

For a global-only policy, logs record `lr/<group>`, `schedule/completed_updates`, and
`schedulefree/{k,polyak_lr,polyak_numerator,function_value,ip_term,grad_l1_ema,grad_l1_ema_corr,ckp1,sf_beta_current,gamma,warmup_factor}`.
The run configuration records `paper_adamc` versus `paper_experimental_composition`,
the algorithm identifier and the paper URL. The logged `ckp1` is the first group's value;
averaging remains per group. Training losses use y; checkpoint validation uses x.
Sources and modification notices are recorded in `upstream_sources.json`;
the Apache-2.0 text is retained in `LICENSE_schedulefree` for earlier adaptations.

### Incomplete tokenizer-cache fallback

The cache-first loader previously retried only `OSError`. With Transformers
5.20.2, a cached `tokenizer_config.json` without the serialized tokenizer can
instead raise `ValueError: Couldn't instantiate the backend tokenizer from one
of:`. This bypassed the Hub retry during training and evaluation. The shared
loader now also recognizes this specific error and permits one normal Hub
load to retrieve missing files. Unrelated `ValueError`s still propagate;
explicit local paths, `local_files_only=True` and Hub offline mode remain local.
If the normal Hub load fails, its exception is propagated without another retry.

LFM2.5-350M-Base publishes a `tokenizer.json`, so the generic sentencepiece/tiktoken
conversion advice does not by itself establish a missing dependency. To warm
the tokenizer cache in an existing environment with the earlier tokenizer loader before rerunning the same
training command, run this in a Python/Colab cell:

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "LiquidAI/LFM2.5-350M-Base", local_files_only=False,
)
print(type(tokenizer).__name__, len(tokenizer))
```

An unauthenticated-Hub warning is separate from this uncaught exception;
a valid `HF_TOKEN` can increase Hub rate limits. Dependency pins, experiment
settings, optimizer state, training math and checkpoint formats are unchanged.

Validation: reproduced the missing-serialization failure with a tiny real
Transformers 5.20.2 tokenizer and a partial local Hub cache; verified recovery
with a simulated download, subsequent cache hits and offline/error guards.
This does not substitute for a full LFM training run on the user's device.

### Teacher checkpoint provenance

Native and DeepSpeed checkpoints record equation identity, source SHA-256
and fixed affine normalization in the top-level `teacher_equation` field.
Native resume, evaluation and DeepSpeed resume require this explicit record
for every T-BOLT teacher, including built-ins and KANs. Missing, malformed or conflicting provenance is rejected;
the loader does not reconstruct it from source hashes or default settings.
Imported plugin dependencies must also remain pinned. Complete saved model
configuration is required in addition to equation provenance.

### Blank Hugging Face token handling

An unset/empty `HF_TOKEN` in the launcher used to become an explicit empty
`token` argument in Python. Hugging Face could turn this into `Authorization:
Bearer ` and fail with `httpx.LocalProtocolError: Illegal header value b'Bearer '`.
The launcher now unsets empty/whitespace-only tokens. All four authenticated CLI
commands normalize token input, as do the shared dataset/shard and
model/tokenizer loading boundaries: surrounding whitespace is stripped and a
blank value becomes `None`. Nonempty tokens remain usable; `None` preserves
Hugging Face's normal environment/cached-login lookup. Programmatic `token=False`
and `token=True` retain their Hub semantics. No token value is printed.

For public resources, leave `HF_TOKEN` unset. For private/gated resources, use a
valid token with the required access or an existing `hf auth login` session.
`--hf-token ""` means unspecified, not forced anonymous access. In the old
launcher, merely unsetting `HF_TOKEN` is insufficient because the script exports
it again as an empty string: use the normalized token loader or apply the same normalization.
No dependency upgrade, dataset-cache deletion or optimizer reset is needed for
this header fix. Teacher holdouts, loss equations and experiment definitions are
unchanged. The manuscript appendix reorganization is retained separately.

### Automatic document holdout from the continual-pretraining corpus

Bilevel teacher learning no longer requires `TEACHER_TUNE_DATASETS`. When it is
unset, the loader derives complementary training and tuning views of `DATASETS`.
The default reserves approximately **1% of documents**, configurable through
`TEACHER_TUNE_FRACTION` / `--teacher-tune-fraction`. The fraction is a hash
threshold, not an exact document-count or token-count quota.

Membership uses the first 64 bits of SHA-256 over a versioned prefix, the
partition seed and the complete UTF-8 text. `TEACHER_TUNE_SEED` /
`--teacher-tune-seed` defaults to **1234**, independently of model/training seeds.
The rule is independent of row order, source aliases, epoch, rank, cache mode,
sequence length and the mixture RNG. Exact duplicate text therefore stays on
one side even across sources; whitespace changes and near-duplicates are not
canonicalized. Invalid/blank text is skipped as before. Documents are filtered
before tokenization and packing, so the two views never share their text.

| Invocation | Default training view | Teacher tuning view |
| --- | --- | --- |
| Shared launcher, no explicit tuning dataset | 99% training complement for **all** methods, controls and BUDDY prior calibration | 1% holdout, read only by bilevel runs |
| Direct CLI, bilevel, no explicit tuning dataset | 99% training complement | 1% holdout |
| Direct CLI, fixed/joint teacher or another method | Full source; supply `--teacher-tune-fraction 0.01` for a matched control | No tuning loader |
| Explicit `TEACHER_TUNE_DATASETS` / `--teacher-tune-datasets` | Full supplied training source; automatic fraction defaults to 0 | Explicit disjoint source |

A nonzero automatic fraction and an explicit tuning source are mutually
exclusive. Fraction 0 disables automatic reservation, but a bilevel run then
needs an explicit tuning source. The shared launcher's fraction and seed remain
the same under suite/name filters and across `SEEDS`, keeping comparisons on the
same training documents. **The launcher reserves a holdout from the training-data subset** for every selected experiment.

Checkpoint dataset signatures include the partition algorithm/version, fraction,
seed, threshold and side. Both streams still save per-rank raw-row cursors,
packing buffers and mixture RNG state. Resume requires the same partition and
source settings, including when resetting/switching optimizers. Preserve custom
fraction/seed flags on resume. Old unpartitioned runs retain their state format:
use `TEACHER_TUNE_FRACTION=0` with the launcher (or
`--teacher-tune-fraction 0` directly) and the original explicit tuning source for
an older bilevel run. A checkpoint cannot be converted to a different training
subset while claiming exact continuation.

No separate holdout files or full-corpus tokenization are needed. Both views may
scan raw documents, and excluded rows count toward the replay cursor but are
not tokenized. This adds hashing and I/O work; a small fraction can require many
raw rows per tuning sample. If a source/rank's selected view cannot produce one
packed sequence, the loader fails with a partition-specific error; it never
falls back to the other side. Increase the data/fraction, reduce tuning length
or rank count, or supply a separate tuning source. Existing cache-mode and
world-size restrictions on exact resume remain.

BUDDY's generated prior records the same training partition. Loading a prior
with mismatched or missing partition metadata is rejected when a holdout is
active; regenerate it with matching fraction/seed. Explicit calibration JSONL
remains outside automatic partitioning and rejects a positive holdout fraction.
Final validation and downstream evaluation datasets are unaffected. The tuning
holdout is model-selection data, not untouched evaluation data.

### One experiment matrix for all ablations and sweeps

`comparison_matrix.json` now contains every experiment. Teacher-cost ablations
are section H of the same matrix and README, following sections B–C and E–G. The separate
teacher manifest has been removed. `EXPERIMENT_SUITE=all` includes all 93 runs;
`tbolt` includes all 73 ablations/sweeps; `baselines` remains the 20 comparisons.
Use `EXPERIMENT_FILTER='teacher_*'` for just the 35 teacher runs. Every E–H run name includes its compute and active-parameter budget suffix. Scaling-law equations and KAN architecture have changed; use a fresh `OUTPUT_ROOT` for these comparisons. Retained run names are unchanged, so existing `final.pt` files would otherwise be skipped. Equation provenance rejects incompatible checkpoint continuation. Removed runs are no longer selected; existing result files are left in place.

Before starting pending bilevel training, the launcher checks that automatic
partitioning is enabled or an explicit disjoint tuning source is supplied.
Fixed-only and evaluation-only selections need no tuning loader. Preflight also
checks fraction/seed, learned-teacher backend, attention mode, tuning batch size
and tuning sequence length.
The launcher's default `TEACHER_META_SEQUENCE_LENGTH` is
`min(SEQUENCE_LENGTH, max(32, CONDITIONING_TOKENS + 4))`: 260 for the default
1024-token sequence and 256-token conditioning prefix. This keeps supervised
tuning targets after conditioning. An explicit setting must exceed
`CONDITIONING_TOKENS`, be at least 2 and not exceed `SEQUENCE_LENGTH`. Direct
`depth_cli.py train` retains its existing default of 32. The training algorithms, coefficient defaults and optimizer-switch semantics
are unchanged; saved configurations use the current names described below.

### Teacher-Guided Routing Loss (TGR)

The shared teacher objective is **Teacher-Guided Routing Loss**, written
`L_TGR = mean_valid(sum_k(projected_probs * normalized_teacher_costs))`.
It applies to every analytical teacher, measured-gain predictor and KAN cost.
“Teacher” means the analytical or learned action-cost function; a separate
teacher language model is not required. The original one-step block-importance
signal remains attributed to ShortGPT, but the shared loss has the broader name.

| Interface | Name |
| --- | --- |
| CLI weight | `--teacher-routing-weight` |
| Launcher environment | `TEACHER_ROUTING_WEIGHT` |
| Configuration field | `teacher_routing_weight` |
| Statistics / auxiliary component | `teacher_routing_loss` |
| Console | `tgr` |
| Unweighted metrics | `tbolt_teacher_routing_loss`, `aux/teacher_routing_loss` |
| Weighted metric | `aux/teacher_routing_weighted` (before `aux_weight`) |
| Weight metric | `aux/teacher_routing_weight` |

The default KAN and most section H rows use weight `9.843426883308716`;
explicit analytical-reference controls retain weight 1. The TGR name applies
to all teacher families. A no-TGR control disables only this weighted contribution;
other auxiliary losses remain active, and the unweighted `tgr` diagnostic may
still be nonzero. The manifest retains 93 configurations and 35 teacher cases.
The five zero-weight run identifiers are now
`ablation_no_tgr_c150_p075`, `ablation_no_tgr_c100_p075`,
`teacher_no_tgr_c150_p075`, `teacher_kan_saturating_no_tgr_c100_p075`, and
`teacher_kan_saturating_no_tgr_c225_p075`.

The renamed interfaces are the only supported names; no compatibility aliases
or automatic conversion of saved configurations/logs are provided. Use a fresh
`OUTPUT_ROOT` for experiments with this bundle. Checkpoints and evaluation inputs
must contain the current configuration fields and matching equation provenance;
optimizer reset does not bypass this requirement. Existing output directories
are not renamed automatically. Normal `SKIP_EXISTING=1` and `AUTO_RESUME=1`
behavior applies to runs produced with the current names and configuration.

### Selectable teacher equations and LM-based hyperparameter learning

The default is a **saturating-initialized KAN with slow bilevel learning**.
Analytical teachers and frozen KANs remain explicitly selectable. The default
KAN uses the common affine envelope and compensated TGR weight described above.
Native checkpoint optimizer switching remains available within a matching model
and teacher configuration.

`--teacher-cost` selects `power`, `exponential`, `quadratic`, `kan`, the bounded and measured-gain built-ins described below, or a trusted
`module:EquationClass` plugin. The analytical equations retain `C_0=s` and `C_1=0`. The measured-gain teacher learns skip and repeat benefits with `C_1=0`; the KAN can learn both skip and once costs:

| Equation | Raw cumulative cost for k >= 2 |
| --- | --- |
| `power` | `(k-1)*kappa - gamma*s*sum(j**(-eta), j=2..k)` |
| `exponential` | `(k-1)*kappa - gamma*s*sum(exp(-eta*(j-1)), j=2..k)` |
| `quadratic` | `(k-1)**2*kappa - gamma*s*sum(j**(-eta), j=2..k)` |
| `saturating` | `-gamma*s*(1-exp(-eta*(k-1)))` |

All standard saturating experiments use `--teacher-cost saturating`, including
fixed, bilevel and fast-meta controls. Saturating KAN initialization uses this
same built-in equation. The standard bilevel interval remains 100 real updates;
the fast-meta interval remains ten. Consolidation changes the two former plugin
selectors only; run names, coefficients, budgets, normalization and TGR weight
are preserved.

The optional `depth_models.teacher_plugin_example:SaturatingTeacher` class is
retained as a custom-equation example. It inherits the built-in cost calculation
and parameter definitions, overriding only `raw_bounds()` to demonstrate a tighter
finite-depth envelope. It is not selected by any standard experiment. The built-in
uses `[-gamma_max,1]`; the example uses
`[-gamma_max*(1-exp(-eta_max*(K-1))),1]`. Automatic fixed-teacher normalization
substitutes initial coefficients for these maxima. The common explicit
`[-280,196]` ablation bounds make normalized costs identical. The built-in route
avoids the plugin-only runtime finite/bounds checks.

Use a fresh `OUTPUT_ROOT` when starting the consolidated fixed/bilevel controls:
unchanged run names mean older `final.pt` files would otherwise be skipped.
Plugin checkpoints retain a different equation identifier/source hash and are
not automatically migrated, including during optimizer-reset resume. Continue
an existing run with its matching bundle and configuration, or start a new
built-in run. New built-in checkpoints use the usual exact-resume workflow.

To select the original fixed analytical power recipe in a direct invocation:

```bash
--teacher-cost power --teacher-update fixed --teacher-learnable gamma,eta \
--teacher-normalization auto --teacher-affine-bounds '[]' --teacher-routing-weight 1
```

The three update modes are:

- `--teacher-update fixed`: scalar coefficients are fixed. Analytic teachers need no extra optimizer; `measured_gain` still fits its separate predictor on training-prefix probes.
- `--teacher-update bilevel`: bounded teacher coefficients are updated using a separate tuning **LM CE** after a temporary router SGD step. They receive no ordinary teacher-guided routing loss gradient.
- `--teacher-update joint`: the same bounded coefficients receive the ordinary training-loss gradient. This is a collapse/degeneracy ablation, not the recommended learning objective.

The default `--teacher-learnable kan` selects the KAN tensors. For analytical
learned teachers, explicitly select `gamma,eta`, `kappa,gamma,eta`, a supported
subset, or names declared by a plugin. Linear kappa adds
`kappa*(compute_budget-parameter_budget)` to the expected raw cost under exact
projection; its router hypergradient is therefore zero in exact arithmetic.
The quadratic equation gives kappa a nonconstant allocation preference.

Initial values still use `--repeat-penalty 2`, `--repeat-importance-reward 20`
and `--marginal-utility-decay-exponent 1`. `--teacher-initial` accepts a JSON
object that overrides these values, e.g. `'{"gamma":10,"eta":0.5}'`.
For equations declaring these parameters, default bounds are kappa `[0,4]`, gamma `[0,40]`, eta `[0,3]`; override them with
`--teacher-bounds`. Each learned value is `lo+(hi-lo)*sigmoid(raw)` with inverse-
sigmoid initialization, so a learned initial value must be strictly interior.
Fixed coefficients may take either endpoint. Controls remain FP32 when the
backbone uses BF16. These bounds/LRs are engineering starting settings, not
validated convergence-optimal hyperparameters.

`--teacher-lr` defaults to `1e-6` for the KAN teacher; analytical learned ablations
explicitly use `0.001`. Override individual
rates with `--teacher-kappa-lr`, `--teacher-gamma-lr`, `--teacher-eta-lr`, or the
generic JSON `--teacher-parameter-lrs`. Each scalar has an AdamW parameter group,
zero weight decay, and its own checkpointed moments. The backbone/router/ReZero
optimizers retain their existing settings. Learning rates act on unconstrained
raw variables, so their effective coefficient steps depend on the sigmoid.

**Fixed normalization.** `--teacher-normalization auto` uses initial-value bounds
for a fixed teacher and the full parameter-box bounds for a learned teacher.
Use `bounds` explicitly for a matched fixed control. `initial` is rejected for
learned teachers. The equation supplies fixed raw bounds `[L,U]`; all costs use
`(C-L)/(U-L)` throughout training. `--teacher-affine-bounds '[L,U]'` can widen the
certified interval to match different equations. It cannot narrow it. No
batch-dependent extrema, learned normalization or normalized-cost clipping is
used. Loss bounds allow floating-point roundoff. Choosing wider bounds reduces
gradients unless the TGR weight is adjusted explicitly.

**Hyperupdate.** The real optimizer update count determines the schedule:
`--teacher-meta-warmup 100`, `--teacher-meta-interval 100`. At the start of an
eligible accumulation window, the algorithm:

1. Uses the first `--teacher-meta-batch-size` training examples, truncated to
   `--teacher-meta-sequence-length` (defaults 1 and 32).
2. Holds backbone/ReZero weights fixed and computes a differentiable temporary
   router SGD step with `--teacher-meta-inner-lr 0.0001`, using the full training
   objective. The starting router weights are treated as constants with respect
   to past teacher updates: this is one-step truncated hyperoptimization.
3. Evaluates tuning LM CE at the temporary weights and differentiates through
   that step to update only the teacher. Hypergradients are clipped with
   `--teacher-meta-max-grad-norm 1` before AdamW.
4. Restores the real weights, module modes, activation-checkpoint setting and
   ordinary training RNG, then performs the normal accumulation window using
   the new coefficients. No virtual optimizer state is committed.

Both temporary forwards use **soft projected mixtures**, not the normal hard-
forward straight-through gate. Gumbel sampling and dropout are disabled and
activation checkpointing is temporarily disabled for these higher-order
calculations. The virtual SGD update is explicitly a surrogate for the actual
AdamW/Muon update; it does not differentiate through their momentum or moments.
The normal training path still uses its original routing and optimizer.

`--teacher-meta-scoring causal-prefix` isolates each example and causal prefix,
preventing future/batch allocation leakage in the outer LM objective. It averages
the last `--teacher-meta-targets 4` valid targets per sequence; use 0 for all.
`parallel` evaluates the same selected targets together with full-sequence
allocation and is a potentially noncausal diagnostic ablation. Neither outer
mode certifies improvement under hard evaluation routing. Use the existing
causal hard-routing evaluation protocol for the final assessment.

**Data and resume.** With no `--teacher-tune-datasets`, bilevel mode automatically
uses the reserved document holdout of `--datasets`. For example:

```bash
python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base \
  --datasets 'local::-::1::train::text::/data/train' \
  --teacher-update bilevel --teacher-cost power \
  --teacher-tune-fraction 0.01 --teacher-tune-seed 1234 \
  --teacher-learnable gamma,eta --teacher-gamma-lr 0.001 --teacher-eta-lr 0.001 \
  --compute-budget-ratio 1.8 --parameter-budget-ratio 0.8 --max-executions 8 \
  --teacher-meta-batch-size 1 --teacher-meta-sequence-length 32 \
  --attn-implementation eager --output-dir ./teacher_bilevel
```

To use a separate tuning source instead, omit the positive fraction and pass
`--teacher-tune-datasets` with the same syntax as `--datasets`. Explicit-source
mode retains the overlap checks: resolved local Parquet filenames cannot overlap,
and identical remote repo/config/base-split identifiers (including slice aliases)
are rejected. That check cannot detect duplicate text across different explicit
files or remote aliases. Automatic mode uses complementary content hashes and
therefore permits both views of the same source without weakening explicit-source
checks.

Training and tuning have separate packing buffers/cursors and random-mixture
states, saved per rank. The schedule, hyperupdate count, latest diagnostics and
work totals also resume. Changing sources, partition settings, batch size,
sequence length or world size is rejected for exact resume.
Ordinary resume restores teacher and normal optimizer state. With
`--reset-optimizer-on-resume`, **all** optimizer moments are reset and current
optimizer rates are used, while learned teacher values, data positions, schedule
and work totals are preserved. Checkpoints must contain all current model
configuration fields; defaults are not substituted for missing fields. Switching
an existing analytical/fixed checkpoint to a learned KAN changes its model and
teacher configuration and requires a new run. Optimizer reset alone does not
perform that conversion.

**Backends and accounting.** Learned modes support the native ZeRO-0/1 paths;
DeepSpeed-2/3 and FP16 are rejected for them. Fixed analytic teachers retain existing
backends; measured-gain predictors require native ZeRO-0/1 and FP32/BF16 even
with fixed scalar coefficients. Bilevel mode requires eager attention, and the selected backbone must
support higher-order derivatives. Each distributed rank uses its own disjoint
training/tuning shard; the teacher hypergradients are explicitly averaged before
identical replicated teacher optimizer steps. Hardware coverage is stated in
section 20; implementation support does not imply accelerator validation.

`teacher/<name>` logs current coefficients. `teacher/hypergrad_<name>` logs the
applied raw-variable hypergradient, `teacher/meta_lm_loss` the pre-teacher-update
tuning objective, and `teacher/meta_updates` the update count. The latter
hypermetrics refer to the latest hyperupdate, not necessarily the current step.
`teacher/meta_total_*` counts local extra forward calls, input-token visits and
scored tuning targets. Existing `cumulative/forward_matmul_flops` and checkpoint
comparison totals **include** all hyperupdate forward calls; the separate
`cumulative/teacher_meta_forward_matmul_flops` is a subset, not an extra amount to
add again. Training token counts remain ordinary training tokens. These counters
still omit backward, hypergradient operations, recomputation, convolution and
other non-matmul work: report wall time and peak memory as well as the counters.

**Custom equations.** Implement a trusted Python class with this contract:

```python
class MyTeacher:
    def parameter_specs(self, options):
        # name: (default_initial_value, lower_bound, upper_bound)
        return {"strength": (1.0, 0.0, 2.0)}

    def raw_bounds(self, K, ranges):
        # Pure Python certified bounds for ALL s in [0,1] and declared ranges.
        return 0.0, max(1.0, ranges["strength"][1])

    def costs(self, importance, parameters, K):
        import torch
        # Tensor shape [..., K+1], same device; keep all parameter gradients.
        costs = importance.unsqueeze(-1) * parameters["strength"]
        return costs.expand(*importance.shape, K + 1)
```

Select `--teacher-cost my_module:MyTeacher`, place the module on `PYTHONPATH`,
and select `--teacher-learnable strength` for learned modes. This constant-across-
actions example is deliberately neutral; the bundled saturating plugin provides
a useful depth-dependent example. `teacher_options` supplies JSON configuration
to `parameter_specs`; the instance can retain those static options for its other
methods. A fixed equation may declare no parameters. The cost function must be
pure/deterministic, preserve gradients, avoid `.item()`/`float()` on learned
values, and satisfy its global bounds. Custom equations are checked for output
shape, device, finite values and bound violations. Plugin source hashes are
recorded and checked on checkpoint loading; keep imported dependencies pinned
as well. No expression string is evaluated. The declared bounds remain the
plugin author's mathematical responsibility.

**Teacher ablations (35 runs in the unified suite).** Section H of
`comparison_matrix.json` uses K=8. All 29 primary variants use compute=1.50, parameter=0.75. Six additional runs compare frozen, no-TGR and bilevel saturating KAN teachers at compute=1.00 and 2.25, keeping parameter=0.75. All 35 retained runs share
`[L,U]=[-280,196]`, scale 476 and TGR weight `9.843426883308716`
(no-TGR controls use zero). The common fixed-power control preserves the
historical raw-cost gradient multiplier. The separate original-normalization
power reference run is removed; its constants remain only as the mathematical
reference for the normalization-weight derivation in the paper appendix.

```bash
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
TEACHER_TUNE_FRACTION=0.01 TEACHER_TUNE_SEED=1234 \
TEACHER_META_BATCH_SIZE=1 \
ATTN_IMPLEMENTATION=eager SEEDS='1234 2345 3456' \
OUTPUT_ROOT=./teacher_ablation_runs bash run_all_experiments.sh
```

Set the runner's `DATASETS` to the continual-pretraining corpus as usual. Use
`EXPERIMENT_FILTER=teacher_power_*` to select a subset. Use at least enough real
optimizer updates to exceed the 100-update warmup; a short smoke run otherwise
checks construction but does not learn teacher coefficients. All definitions are
step-matched at the shared `MAX_STEPS`, not automatically wall-time/compute-
matched. Report tuning data use and all extra work; conduct additional wall-time
or compute-matched runs before claiming an efficiency advantage. Compare causal
validation NLL/perplexity, downstream accuracy, learned coefficients, projected
budget errors, auxiliary gradients, hypergradient norms, wall time and memory.
The manifest defines experiments, not measured results.

The complete teacher run table is generated with the other ablations in section H below.

### Analytically initialized KAN teachers

Each source has three matched comparisons: its fixed analytical equation, a fitted/frozen KAN, and the identical fitted KAN with slow bilevel updates. The eight primary-budget KAN runs reuse four analytical controls:

| Source | Existing analytical control | New frozen KAN | New bilevel KAN |
| --- | --- | --- | --- |
| Saturating | `teacher_saturating_fixed_c150_p075` | `teacher_kan_saturating_frozen_c150_p075` | `teacher_kan_saturating_bilevel_c150_p075` |
| Mixture | `teacher_mixture_fixed_c150_p075` | `teacher_kan_mixture_frozen_c150_p075` | `teacher_kan_mixture_bilevel_c150_p075` |
| Shifted power | `teacher_shifted_power_fixed_c150_p075` | `teacher_kan_shifted_power_frozen_c150_p075` | `teacher_kan_shifted_power_bilevel_c150_p075` |
| Power | `teacher_power_fixed_c150_p075` | `teacher_kan_power_frozen_c150_p075` | `teacher_kan_power_bilevel_c150_p075` |

All members use K=8, compute=1.50, active parameters=0.75, fixed affine bounds `[-280,196]`, and TGR weight `9.843426883308716`. Saturating, mixture and shifted-power references have no kappa term. The power reference retains its existing coefficients; those define its fitted starting function only. The KAN itself has no explicit kappa penalty, fixed skip cost, fixed once cost, or factor forcing cost to vanish at importance zero.

The two additional budgets each add frozen, no-TGR and bilevel saturating KAN
runs. `teacher_kan_*` now selects 14 runs (including two no-TGR controls), and
`teacher_kan_saturating_*` selects eight. To run only the eight primary KAN cases
in a fresh output directory:

```bash
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_kan_*_c150_p075' \
OUTPUT_ROOT=teacher_full_action_runs ATTN_IMPLEMENTATION=eager \
SKIP_EXISTING=1 AUTO_RESUME=1 SEEDS=1234 bash run_all_experiments.sh
```

Use `EXPERIMENT_FILTER='teacher_*'` for all 35 teacher cases, including the analytical controls.

**Full-action equation:** for every `k=0,...,K`, the network receives `(2*s-1, 2*k/K-1)` and produces the raw cost:

```text
C_a(s,k) = clip(KAN_a(2*s-1, 2*k/K-1), L_KAN, U_KAN)
C_hat(s,k) = (C_a(s,k)-L)/(U-L)
```

`[L_KAN,U_KAN]=[-280,196]` is a fixed raw-cost envelope, contained in the fixed affine interval `[L,U]`. The learned skip and once costs can depart from their initial values `s` and zero. Every action can have positive or negative raw cost. The clamp ensures bounded normalized costs and nonnegative TGR; it is part of the neural cost model, while the action-cost normalization stays affine. Outside the clamp the cost gradient is zero. Log `teacher/kan_clipped_fraction` to detect saturation, and assess actual training before increasing the envelope. No action softmax or moving normalization is used.

At K=1, the fitted initialization is `C(s,0)=s`, `C(s,1)=0`; both costs
remain learnable during bilevel updates. There are no repeat increments, so
the shape penalty is a differentiable zero, while the anchor penalty remains
active. The same bounds, TGR weight, LR and update cadence apply.

The two cubic-spline KAN layers have widths `2 -> 4 -> 1`, eight grid intervals and **144 parameters**. Each edge has a SiLU residual coefficient plus eleven spline coefficients. Open clamped knots stay fixed on `[-1,1]`; spline arguments are clipped, whereas SiLU uses its original argument. All weights/buffers and arithmetic stay FP32 under BF16/AMP. Evaluation is chunked over 4,096 token-layer positions, covering all K+1 actions per position.

**Deterministic fit:** every supported prior is affine in importance: `C_ref(s,k)=b_k+s*a_k`. Evaluate the source at s=0 and s=1 to recover `b_k` and `a_k`, including k=0 and k=1. With `A=max(1,max(abs(a_k)))` and `B=max(1,max(abs(b_k)))`, initialize first-layer coordinates as `h0=(s+a_k/A)/2`, `h1=(s-a_k/A)/2` and `h2=b_k/B`. Cubic splines in the output layer reproduce `A*(h0^2-h1^2)+B*h2=C_ref(s,k)`. Depth splines interpolate all integer actions using deterministic FP64 CPU constrained smoothing with coefficient second-difference regularization and ridge 1e-6. Initial residual coefficients are zero. This is an initialization assignment only; every edge is then free to change. No random draws, model data or iterative fitting are required, and source coefficients are never used in the subsequent forward equation.

Construction checks normalized maximum cost error <=1e-6 and adjacent-action-difference error <=2e-6 on at least 129 importance values and every supported action. The frozen and learned models start with identical tensors. This function-based fit uses spline KANs as studied in [Initialization Schemes for Kolmogorov–Arnold Networks](https://arxiv.org/abs/2509.03417); it does not reproduce that paper's random initialization experiments. The initial fit is to the discrete configured actions, not an extrapolation guarantee at a new K.

**Slow bilevel adaptation:** teacher AdamW uses LR 1e-6, zero weight decay, gradient norm cap one, interval 100 for saturating initialization (ten for the other named KAN prior
ablations), and warmup 100 real optimizer updates. Ordinary TGR detaches all KAN weights. Hyperupdates differentiate held-out LM loss through the temporary router SGD step (LR 1e-4). The outer objective also includes full-action anchor loss (weight 1) and a repeat-shape loss (weight 0.1). The anchor is mean squared normalized deviation from the saved initial cost over 17 importance values and every action. For `d_k=(C_k-C_{k-1})/(U-L)`, k>=2, the shape loss averages `relu(d_k)^2` plus `relu(d_{k-1}-d_k)^2` for k>=3. It softly prefers improving repeat costs with diminishing improvements; it does not constrain the skip-to-once transition or fix either cost. These penalties enter only the outer objective. Set their weights to zero to disable them.

Only relative action costs drive routing; adding a common cost to all actions at a slot does not change its routing gradient. Uniform linear compute/activation offsets are also constant under exact budgets. Learning all action costs is therefore not a uniquely identifiable calibration of absolute loss. The anchor discourages unnecessary drift; do not interpret learned absolute costs as measured LM losses. ScheduleFree+ can still respond to scalar objective offsets.

Bilevel KANs use the existing document-disjoint holdout, causal-prefix tuning, eager attention, FP32/BF16 and native ZeRO 0/1 path. The virtual optimizer remains router SGD even when the actual model uses Muon/AdamC/ScheduleFree+. Frozen KANs have no trainable teacher parameters, teacher optimizer or tuning loader. Direct joint minimization of TGR is rejected.

Direct CLI training uses `--teacher-cost kan --teacher-update bilevel
--teacher-learnable kan --teacher-lr 1e-6 --teacher-normalization bounds
--teacher-meta-interval 100 --teacher-meta-warmup 100` by default. The implicit
initialization source is saturating; `--teacher-options` accepts:

| Option | Default | Meaning |
| --- | --- | --- |
| `source` | `saturating` | Initialization: saturating, mixture, shifted_power, power, capacity or exponential |
| `width` | `4` | Hidden width, at least 3 for exact prior reproduction |
| `grid_intervals` | `0` | Zero selects max(8,K); explicit values must be at least K |
| `cost_bounds` | `[-280,196]` | Fixed output clamp; must cover the analytical initial envelope, with lower<0 and upper>1 |
| `anchor_points` | `17` | Fixed equally spaced importance values, including zero and one |
| `anchor_weight` / `shape_weight` | `1.0` / `0.1` | Outer regularization only |
| `fit_tolerance` | `1e-6` | Normalized maximum initialization error; difference tolerance is twice this |
| `chunk_size` | `4096` | Maximum positions per full-action KAN evaluation chunk |

`--teacher-initial` supplies coefficients of the chosen source only; kappa is invalid for the scaling-law sources. `--teacher-parameter-lrs '{"kan":1e-6}'` optionally overrides the KAN LR. Frozen mode uses `--teacher-update fixed`. Automatic normalization uses the fixed neural envelope even when frozen; any explicit affine interval must cover `cost_bounds`.

Checkpoints save every weight, knot, initial full-action anchor cost, fit diagnostic, source coefficient, optimizer state and per-rank tuning/data/RNG state. Every T-BOLT teacher now validates equation provenance on load. Full-action KAN checkpoints strictly require their own architecture and reference buffers; no old-checkpoint conversion is attempted. Optimizer-reset resume preserves fitted/learned costs and anchors while resetting optimizer state.

Logs include fit errors, full-cost drift, separate skip/once drift, clipped fraction, anchor/shape losses and tensor hypergradient norms. Matrix-product accounting includes all K+1 actions and outer regularizer evaluations; fitting, diagnostics, spline/elementwise arithmetic, backward and hypergradient work are excluded. Logits-only scoring skips the teacher. Report wall time/memory and paired-seed held-out LM performance; short CPU checks do not establish convergence.

### Bounded recurrence utilities and measured LM gains

The scaling-law costs contain no explicit repeat penalty. The amplitude-matched exponential controls set kappa=0 so their fixed costs still agree with saturation. The removed kappa-zero duplicates are no longer selected.

The additional built-ins are `saturating`, `capacity`, `shifted_power`, `mixture`
and `measured_gain`. Their analytical forms are explicit alternatives to the
default KAN, whose initialization uses the saturating equation. Named analytical
controls retain their declared equations. For the four scaling-law-inspired bounded curves, write `n=k-1`
and `C_k=-gamma*s*U(n)` for `k>=2`; skip remains `C_0=s` and once remains
`C_1=0`. Their utility functions start at zero, increase with diminishing returns,
and approach one. The scaling-law connections motivate hypotheses; the bundle
makes no claim of improved performance.

| Identifier | Cumulative utility U(n) | Shape controls and default values | Suggested bilevel subset |
| --- | --- | --- | --- |
| `saturating` | `1-exp(-eta*n)` | eta=1 | gamma,eta |
| `capacity` | `[1-(1+a*(1-exp(-n/tau)))**(-alpha)]/[1-(1+a)**(-alpha)]` | capacity a=1, alpha=1, tau=1 | gamma,tau |
| `shifted_power` | `1-(1+n/tau)**(-beta)` | beta=1, tau=1 | gamma,tau |
| `mixture` | `w*(1-exp(-n/tau_fast))+(1-w)*(1-exp(-n/(tau_fast+tau_gap)))` | weight w=0.8, tau_fast=1, tau_gap=3 | gamma,weight |

`capacity` translates a bounded effective-capacity increase into a normalized
loss reduction, inspired by [Scaling Laws for Looped Mixture of Experts](https://arxiv.org/abs/2609.40316).
`shifted_power` models a bounded reduction toward a loss floor, motivated by
[Iso-Depth Scaling Laws](https://arxiv.org/abs/2604.21106). It is distinct from
summing power-law marginal rewards in the existing `power` equation.
`mixture` extends the exponential saturation observed by
[Parcae](https://arxiv.org/abs/2604.12946) with two decay timescales. These
whole-model findings do not establish a token-layer teacher equation or optimal
coefficients. In particular, `alpha=1` is an engineering initialization, not an
exponent fitted by those papers. Positive shape controls have positive bounds;
`weight` lies in [0,1]. `tau_gap>0` enforces ordered fast/slow timescales.

The common certified envelope for these bounded curves is
`[-gamma_max,1]`. Kappa is absent from their parameter specifications, initial values, bounds and learned subsets; the global `--repeat-penalty` has no effect on these equations. Measured gains also omit kappa and allow signed benefits. Their certified envelope is
`[-gamma_max,max(1,gamma_max)]`, covering both action scopes and zero amplitude. With the matrix's coefficient
boxes and K=8, both fit inside the unchanged common [-280,196] affine envelope.
Bounds remain fixed throughout learning. All coefficient controls support
`--teacher-initial`, `--teacher-bounds`, and `--teacher-parameter-lrs` JSON maps.
Choose the appropriate `--teacher-learnable` names for the selected equation.

**Amplitude controls.** The old exponential sum obeys
`sum(exp(-eta*m),m=1..n)=(1-exp(-eta*n))/expm1(eta)` for eta>0.
Consequently `gamma_exp=20*expm1(1)=34.3656365691809`, with exponential kappa=0, reproduces the penalty-free
saturating teacher at eta=1, including normalized costs and TGR router gradients
up to floating-point roundoff. The fixed matched row is an equivalence control.
The matched bilevel row is only initially equivalent: its parameter box and
amplitude/decay coupling differ. At eta=0 the old exponential sum is n, whereas
the saturating utility is zero; do not apply the equivalence at that boundary.

New fixed/bilevel curve pairs match the saturating teacher's initial first-repeat
reward `gamma*U(1)=20*(1-exp(-1))`. Their gamma initializations are
16.321205588285576 (`capacity`), 25.284822353142307 (`shifted_power`) and
22.988865067004667 (`mixture`). Matching one marginal does not equate all depths
or all gradient norms. This initialization is explicit in the matrix, not an
adaptive rescaling inside the loss. New bilevel rows use meta interval 10 after
100 real optimizer updates; compare with `teacher_saturating_fastmeta_c150_p075`.
The original rows retain their original intervals and initializations.

**Measured-gain teacher over all actions.** For a sampled token-layer slot and
alternative action k in `{0,2,...,K}`, measure `Delta_k=CE(once)-CE(k)` using the
true final LM head and the full remaining network. Action zero skips the block;
action k>=2 executes it k times. A positive gain means that action improves the
scored prediction; a negative gain means it harms it. Execute-once is the exact
reference: `Delta_1=0`, so it needs no output head or separate probe.

Only the causal prefix ending at the scored input token is supplied; its next-token
target is used for CE, never as a predictor feature. Probes use dropout-free soft
routing. The selected slot is forced to action one in the reference and action k
in the alternative. Every other token-layer mixture is replayed from the reference.
These single-slot interventions need not meet the global resource budgets: they
estimate local benefits with other decisions fixed, not a globally rerouted policy
or the exact hard-routing marginal. For a skip intervention, the selected candidate
is the block's input hidden state; the subsequent network still runs normally.

`GainPredictor` uses detached pre-action hidden features: 32 pooled coordinates of
the RMS-normalized representation, log(1+RMS), and normalized layer index. A 32-unit
SiLU MLP has K outputs ordered `[0,2,...,K]`. No labels or future tokens are appended.
The final layer starts at zero. Before any predictor fit, all raw all-action costs
are zero and the normalized TGR is the constant `280/476`, with no routing gradient.
The default first probe fit runs before the first training accumulation window;
LM and other routing losses train normally. A positive probe warmup postpones that
learning signal. No artificial targets or amplitude matching are applied.

The default cost is `C_k=-gamma*tanh(predicted_gain_k/temperature)` for every action,
with `predicted_gain_1=0` inserted exactly. Thus `C_1=0` in raw units; after the
common affine map its value is `280/476`, not zero. There is no kappa term or
additional importance multiplier. The global `--repeat-penalty` has no effect on
this teacher; explicit kappa initial values, bounds or learned subsets are rejected.
Predicted beneficial skipping receives a negative raw cost, and harmful skipping a
positive one, exactly as for repeats. Costs are bounded in `[-gamma,gamma]` and the
unchanged `[-280,196]` normalization keeps TGR nonnegative throughout learning.

Select all actions (the default) with `--teacher-options '{"actions":"all"}'`.
The controlled alternative `--teacher-options '{"actions":"repeat"}'` retains
`C_0=s`, `C_1=0` and the same penalty-free repeat costs. It uses the same K-output
predictor architecture but ignores and does not supervise its skip output.

Predictor fitting minimizes Smooth-L1 regression to **detached raw CE differences**,
with transition scale 1 nat. Temperature controls the bounded cost transform, not
target generation or regression. Both retained rows initialize it to 1; smaller
values remain available for custom sensitivity experiments.
The predictor receives no TGR or bilevel hypergradient. Fixed mode fixes gamma and
temperature while fitting the predictor; bilevel mode additionally learns those two
scalars on disjoint tuning documents. Joint-TGR coefficient training is rejected.

All-action probes alternate skip and repeat, starting with skip and retaining the
alternation across update boundaries. Repeat depths are drawn without replacement
from successive shuffled cycles of `{2,...,K}`. Thus each two consecutive pairs
cover both groups, and each K-1 repeat probes cover all repeat actions within a
cycle. With K=8 and four pairs per event, two probe skip and two probe repeats;
a complete repeat cycle spans multiple events. A one-pair setting still alternates
groups across events. The optional repeat-only mode uses the same pair budget entirely
on repeats. Separate action and prefix/layer RNGs preserve paired prefix/layer
samples across these scopes. The regression averages the actual sampled pairs;
it does not importance-weight them to a uniform distribution over all actions.

| CLI control | Default | Meaning |
| --- | ---: | --- |
| `--teacher-gain-lr` | 0.001 | Separate predictor AdamW LR, zero weight decay, constant schedule |
| `--teacher-gain-interval` | 10 | Probe updates every this many completed model optimizer updates |
| `--teacher-gain-warmup` | 0 | First eligible completed-update count; subsequent intervals are relative to it |
| `--teacher-gain-probes` | 4 | Sampled prefix/layer/action pairs per predictor update; balanced skip/repeat groups in all-action mode |
| `--teacher-gain-sequence-length` | 0 | Prefix sampling cap; zero uses the training sequence length |
| `--teacher-gain-feature-dim` | 32 | Pooled hidden feature dimensions, before the two scalar features |
| `--teacher-gain-hidden-size` | 32 | Predictor hidden width |
| `--teacher-gain-max-grad-norm` | 1 | Predictor gradient norm clip |
| `--teacher-gain-seed` | 1234 | Dedicated probe RNG seed, offset by rank |

The probe length cap must exceed the conditioning prefix. Probes sample valid,
supervised positions from the current training batch, never the held-out tuning
partition. They run only at accumulation-window starts, before any eligible
bilevel update; the normal training RNG is restored afterward. Predictor
parameters and features remain FP32 with BF16 backbones. Native single-device
and DDP/ZeRO-1 use manual averaging of predictor gradients; DeepSpeed ZeRO-2/3
and FP16 measured-gain training are rejected. Model LR schedules, including
ScheduleFree+ and per-component schedules, remain independent of the constant
predictor LR. `teacher` schedule overrides continue to refer only to scalar
cost coefficients.

Checkpoints include predictor weights, its separate optimizer moments, completed
update counts, per-rank prefix/layer and action RNGs, pending repeat-depth cycle,
alternation position, action-coverage counts, and work/diagnostic totals. Ordinary resume
restores all of them. `--reset-optimizer-on-resume` resets predictor moments and
allows its LR to change while retaining weights, clocks and all probe sampling state, alongside
the existing model/scalar-teacher reset behavior. Inference never launches probes
or fits the predictor; checkpoint loading reconstructs it for cost diagnostics.
Its forward cost is included when those diagnostics run.

Log `teacher/gain_fit_loss`, `teacher/gain_target_mean`,
`teacher/gain_negative_fraction`, `teacher/gain_prediction_mean`,
`teacher/gain_grad_norm`, `teacher/gain_updates` and `lr/teacher_gain_adamw`.
Skip/repeat target means and fitting losses use `teacher/gain_<skip|repeat>_*`;
`teacher/gain_action_<k>_pairs` reports cumulative per-action coverage (action one stays zero).
`teacher/gain_total_*` records per-rank probe pairs, model forward calls, token
visits, and forward matrix work. `cumulative/teacher_gain_forward_matmul_flops`
is aggregated across ranks and already included in
`cumulative/forward_matmul_flops`; do not add it twice. Predictor regression
forward matmuls are also counted. Backward, recomputation, optimizer and
non-matmul costs are excluded from this partial estimate, so compare wall time
and peak memory too. Every teacher also logs mean normalized action costs and
marginal action costs; measured costs are reported on actual batch features,
not hypothetical importance-only inputs.

Run the full updated teacher matrix using the existing launcher:

```bash
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
SKIP_EXISTING=1 AUTO_RESUME=1 SEEDS='1234 2345 3456' \
ATTN_IMPLEMENTATION=eager OUTPUT_ROOT=./teacher_ablation_runs \
bash run_all_experiments.sh
```

Use `EXPERIMENT_FILTER='teacher_measured_gain_*'` for the two retained all-action
runs: fixed coefficients with a learned predictor, and bilevel coefficients with
a learned predictor. Their settings are unchanged. Temperature, probe-interval,
probe-count and repeat-only sweeps are omitted from the matrix; the CLI options
remain available for custom experiments.
Use `EXPERIMENT_FILTER='teacher_capacity_*'`, `teacher_shifted_power_*`, and `teacher_mixture_*` for
individual families. The full table in section 6.H includes every run and uses
the existing naming and skip/resume machinery. Additional settings can be placed
in the selected matrix row's `options` or supplied as direct CLI teacher flags.
Keep data order, seeds, resource budgets and gradient-accumulation schedule
matched. Rank candidates by repeated held-out causal NLL/perplexity, not the last
logged training microbatch. Bilevel tuning data is model-selection data and must
remain distinct from final evaluation data.

`MAX_STEPS` counts microbatches, not optimizer updates (when no `TRAINING_PLAN` is selected). With 100-update warmup and
interval 100, 128 **optimizer** updates permit one hyperupdate; interval 10 permits
three. Increasing accumulation can reduce that count further. The trainer logs
the planned remaining hyperupdates and warns below 20. Use enough training for
dozens of meta-updates before judging learned coefficients. These configurations
are matched in training microbatches, not total probe/meta compute.


### Fixed affine teacher-cost normalization

T-BOLT now applies one fixed affine map to the complete cumulative-cost vector,
including skip and execute-once, before the teacher-guided routing expectation.
For the fixed power teacher, the constants are:

```text
A_K    = sum(j**(-eta) for j in range(2, K + 1))
offset = gamma * A_K
upper  = max(1, (K - 1) * kappa)
scale  = upper + offset
normalized_costs = (costs + offset) / scale
tgr = mean_valid(sum_k(projected_probs * normalized_costs))
```

The constants depend only on the teacher hyperparameters. There is no
batch-dependent minimum/maximum, softmax, or clipping of normalized costs.
For importance in [0,1] and nonnegative gamma/kappa/eta, every action cost
lies in `[-offset, upper]`, so the unweighted `tgr` is in [0,1] up to roundoff.
These are bounded penalties; they do not have to sum to one. Their minimum
need not be zero. K=1 gives offset=0, upper=scale=1 and recovers the original
skip/once costs. Equal action costs give a constant loss with no routing
preference, independent of action probabilities.

For any nonempty valid set, `tgr = (raw_expected_cost + offset) / scale`.
All cost differences and model/router gradients are therefore scaled by the
same `1 / scale`, including the teacher cost path when detachment is disabled.
This preserves the teacher-only constrained allocation objective's minimizers
for a fixed teacher. It avoids softmax saturation and action-dependent
rescaling. The formula refers to the raw-cost objective with the same guarded
importance construction, rather than the earlier softmax objective.

The original fixed-power reference uses `teacher_routing_weight=1.0`.
For that reference at K=8, gamma=20, kappa=2, eta=1, offset is
34.3571428571, upper is 14, and scale is 48.3571428571. The default KAN
instead uses offset=280, upper=196, scale=476 and the explicitly configured
TGR weight 9.843426883308716. There is **no automatic gradient compensation**
when users change an equation, envelope or weight.
Thus the teacher-guided routing gradient is about 0.02068 times its raw-cost counterpart at
weight 1. To match a raw-cost weight w, set `--teacher-routing-weight` to `scale * w`;
for w=1 with the fixed-power reference, this is 48.3571428571. This is an optional weight
choice, not a claim of better LM convergence. The transform alone cannot
resolve conflicts with LM gradients, and changing its relative weight changes
the joint objective.

Teacher costs, normalization and masked reduction use FP32. Nonnegative
influence is enforced before its mean and importance are computed, guarding
against negative cosine roundoff. Configuration validation requires finite
nonnegative gamma/kappa/eta, positive finite eps, and an FP32-representable
scale. Default teacher detachment is retained. Padding is excluded and an
empty valid-token set returns zero.

The log field `tgr` and metric keys `tbolt_teacher_routing_loss`, `aux/teacher_routing_loss`
report the unweighted normalized loss. The run config records
`teacher_cost_transform=fixed_affine_fp32` and a
`teacher_cost_normalization` object containing `offset`,
`raw_cost_upper`, `scale`, and `raw_gradient_multiplier`.
Corresponding training metrics are `aux/teacher_routing_affine_offset`,
`aux/teacher_routing_raw_cost_upper`, `aux/teacher_routing_affine_scale`, and
`aux/teacher_routing_raw_gradient_multiplier`. Interpret loss values using their
normalization and constants; do not directly compare logs across different objective definitions.

Native training supports `--reset-optimizer-on-resume`, with shell control
`RESET_OPTIMIZER_ON_RESUME=1`. It keeps the saved model, step, data/RNG and
work counters but resets **all** optimizer components using the current CLI
algorithm, learning rates, decay and other optimizer settings. Default resume
still restores saved optimizer state and hyperparameters. See section 9 for
examples and backend limits. Optimizer metadata validates algorithm and
parameter identity before any optimizer state is loaded. Saved optimizer
signatures and per-group parameter names are required. Model schema is 8;
all fields must be present. Earlier raw-cost/softmax configurations are not
converted to the fixed-affine objective. Current experiment definitions are
listed in section 6.

**T-BOLT** means **Token-aware, Budget-constrained, Optimal-transport-inspired Looped Transformer**. It allocates dynamic depth to token–layer positions through skipping and repeated execution of shared layers. This is the consolidated guide for T-BOLT and its seven comparison baselines. The experiment/checkpoint method ID is `tbolt`. It incorporates the original experiment README, the baseline implementation/repository notes, and the validation record.

**Default shell suite: 93 configurations per seed — 20 grouped comparison runs followed by 73 T-BOLT ablations and sweeps, including 35 teacher-cost runs.** The baselines are Dense, MoR, ANIRA, PonderLM-3, BUDDY, T-LoopFormer and X-MoD. E–H run names include the explicit budgets listed in section 6. Research ports use `port_*` names; the shared native Dense run is `baseline_dense_reference`. They are controlled-backbone research ports, not verified reproductions of the papers' reported results.

This is the bundle’s single README and experiment guide.

The **primary paper configuration is now `K=8` (`--max-executions 8`)**. The same code also supports `K=1`, `K=2`, `K=4`, resource-budget sweeps, saturating-prior rate sweeps, objective and entropy ablations, and downstream evaluation.

## Files

- `training_plan.py`: validates data curricula and completion receipts.
- `training_plans/*.json`: pilot and full-scale two-stage Nemotron templates.

| File | Purpose |
| --- | --- |
| `depth_cli.py` | Shared training, data, optimizer implementations/grouping, learning-rate schedules, checkpoint loading, causal evaluation, resource accounting and comparison reporting; T-BOLT (`tbolt`) remains the default |
| `depth_models/*_model.py`, `depth_models/*_config.py` | One model/config pair per method, listed below |
| `depth_models/model_common.py`, `depth_models/model_config.py` | Neutral runtime and configuration fields shared by all eight methods |
| `depth_models/model_registry.py`, `depth_models/config_registry.py` | Model construction and strict current-format configuration loading |
| `depth_models/backbone_adapters.py` | Llama, LFM2 and Qwen3.5 block execution |
| `depth_models/model_outputs.py` | CausalLM result interface and masked next-token loss |
| `depth_models/__init__.py` | Python package declaration; no import-time model construction |
| `run_all_experiments.sh` | Sole experiment launcher, preserving skip/resume/cache behavior and per-method step limits |
| `comparison_matrix.json` | Unified manifest for 93 experiments, including all 73 T-BOLT ablations/sweeps and three comparison categories |
| `depth_models/teacher_equations.py`, `depth_models/teacher_costs.py` | Equation/plugin interface, bounded coefficients and fixed affine normalization |
| `depth_models/teacher_kan.py` | Bounded spline KAN, deterministic analytical fitting, frozen references and outer regularization |
| `depth_models/teacher_hyperopt.py` | One-step router hypergradients, causal tuning objective and tuning-state checkpointing |
| `depth_models/teacher_plugin_example.py` | Optional custom-bounds plugin example; inherits the canonical saturating equation; unused by the standard suite |
| `experiment_config.py` | Manifest validation, literal argv generation and README table generation; does not launch training |
| `upstream_sources.json`, `fetch_upstream.py` | Inspected repository commits, provenance and optional pinned retrieval |
| `requirements.txt` | Shared trainer/port dependencies; install device-appropriate PyTorch first |
| `README.md` | This consolidated guide |
| `bundle_checksums.json` | SHA-256 integrity hashes for the bundle files |

Each method has the same module layout and its own configuration class:

| Method | Model file / class | Config file / class |
| --- | --- | --- |
| T-BOLT | `depth_models/tbolt_model.py` / `TBoltForCausalLM` | `depth_models/tbolt_config.py` / `TBoltConfig` |
| Dense | `depth_models/dense_model.py` / `DenseForCausalLM` | `depth_models/dense_config.py` / `DenseConfig` |
| MoR | `depth_models/mor_model.py` / `MoRForCausalLM` | `depth_models/mor_config.py` / `MoRConfig` |
| ANIRA | `depth_models/anira_model.py` / `ANIRAForCausalLM` | `depth_models/anira_config.py` / `ANIRAConfig` |
| PonderLM-3 | `depth_models/ponderlm3_model.py` / `PonderLM3ForCausalLM` | `depth_models/ponderlm3_config.py` / `PonderLM3Config` |
| BUDDY | `depth_models/buddy_model.py` / `BUDDYForCausalLM` | `depth_models/buddy_config.py` / `BUDDYConfig` |
| T-LoopFormer | `depth_models/tloopformer_model.py` / `TLoopFormerForCausalLM` | `depth_models/tloopformer_config.py` / `TLoopFormerConfig` |
| X-MoD | `depth_models/xmod_model.py` / `XMoDForCausalLM` | `depth_models/xmod_config.py` / `XMoDConfig` |

Both the Python CLI and every shell suite default to
`LiquidAI/LFM2.5-350M-Base`. Use `--model` in Python or `MODEL` in the shell to
select `HuggingFaceTB/SmolLM2-360M`, `Qwen/Qwen3.5-0.8B`, or a local checkpoint.
The dynamic ports support Llama, LFM2 and Qwen3.5 text backbones; T-BOLT and Dense
retain their broader AutoModelForCausalLM loading scope. Qwen3.5 loads its text
causal LM through AutoModelForCausalLM, without a vision tower.
Training defaults to FineWeb-Edu-Dedup:
`HuggingFaceTB/smollm-corpus::fineweb-edu-dedup::1.0::train::text`.
Override the data with `--datasets` or `DATASETS`.

The public wrapper class is **`TBoltForCausalLM`**, with **`TBoltConfig`** and
**`TBoltDecoderLayer`**. The implementation keeps its architecture-independent
layer discovery; support still requires validation for each selected backbone.

```python
from depth_models.tbolt_config import TBoltConfig
from depth_models.tbolt_model import TBoltForCausalLM

cfg = TBoltConfig(max_executions=8, compute_budget_ratio=0.75,
                 parameter_budget_ratio=0.50)
model = TBoltForCausalLM.from_pretrained("LiquidAI/LFM2.5-350M-Base", cfg)
```

### Package layout and current interfaces

All model-owned code lives in the **`depth_models/` Python package**. Each method
retains its own model/config pair. All eight concrete models directly inherit
`DepthCausalLM` and share the same runtime interface; literature configurations
remain independent of T-BOLT's routing settings. Keep the package directory
beside `depth_cli.py` when copying or unpacking the bundle.

```python
from depth_models.mor_config import MoRConfig
from depth_models.mor_model import MoRForCausalLM
from depth_models.model_registry import load_pretrained_model

cfg = MoRConfig(max_executions=4)  # linear router, balance=0.1, z-loss=1e-5
model = load_pretrained_model("LiquidAI/LFM2.5-350M-Base", cfg)
assert isinstance(model, MoRForCausalLM)
```

`depth_models.model_registry` constructs all eight models through `build_model`
or `load_pretrained_model`. Each concrete class also supports
`.from_pretrained(name, config, ...)`. Models return
`CausalLMResult(output, stats, total_loss)`, with named logits, task loss,
weighted auxiliary losses and routing statistics. All use `routing/*` metrics;
T-BOLT additionally reports its `tbolt_*` projection and routing diagnostics.

**`depth_cli.py` is the single training, evaluation and reporting entry point**,
with `train`, `evaluate`, `summarize`, `cache-datasets`, `buddy-prior` and `self-test` commands.
Causal scoring (`score_logits`), executed-work accounting (`ForwardMeter`),
resource profiling (`profile_resources`) and report generation
(`summarize_results`) are separate functions in that file.

The model-ownership refactor moves BUDDY-specific preparation and scoring out of the CLI:

| Responsibility | Owner |
| --- | --- |
| Prior-file validation, embedding prior provenance, predictor-stage parent validation/loading | `BUDDYForCausalLM.prepare_training_config` in `buddy_model.py` |
| Dense calibration settings, input hashes and prior-artifact metadata | `prior_calibration_config` and `calibrate_prior_artifact` in `buddy_model.py` |
| Prompt prefill, route replay, incremental history capture and BUDDY scoring forwards | `score_with_history`, `capture_scoring_state` and `forward_for_scoring` in `buddy_model.py` |
| Calibration metadata interpretation | `BUDDYForCausalLM.calibration_metadata` |
| Neutral training/scoring hooks used by all eight peer models | `DepthCausalLM` in `model_common.py` |
| Argument parsing, tokenizer/dataset/file I/O, shared work metering, training/evaluation loops and report writing | `depth_cli.py` |

The CLI passes optional training assets through the same hook for every method;
models that do not use supplied assets reject them. For incremental scoring,
`score_logits(..., scoring_state=...)` accepts opaque model-owned state; the CLI
never reads BUDDY's private route buffers or decodes its prior metadata. The
`buddy-prior` command remains a thin model/data orchestration entry point, while
its importance computation and BUDDY artifact format belong to the model module.
There is no new model superclass, runner, package or reverse import into the CLI.

The current model schema is **8**. Loading requires every field for the selected
method; no default-field migrations or old-schema conversions are performed.
Regenerate evaluation/resource reports with the same implementation before
comparing them.

The **PonderLM-3 precision and evaluation update** unifies FP32 fusion, fixes predecessor BF16
embedding scaling, adds deterministic hard-pruned Jacobi evaluation, and exposes
warm-up and penalty conventions with per-depth diagnostics. Sequential cached
evaluation remains the comparison default. An optional **shared** `ponderlm2`
scratch recipe is available to every method on a Llama backbone; the default
pretrained protocol remains available; current T-BOLT ablations are listed in section 6.

Model schema is now **8**. Start fresh runs and regenerate resource profiles
and BUDDY prior artifacts: every saved config must include the shared
`initialization_recipe`. Earlier checkpoints belong to their original bundle;
there are no compatibility conversions. Model-owned evaluation overrides are
validated and saved in the evaluation result. The shell forwards the same
initialization recipe to every training run and its prior calibration.

The CLI attaches work counters when loading models for training or checkpoint
evaluation. `depth_models` imports neither the CLI nor reporting code: direct
model construction and `.from_pretrained(...)` return uninstrumented models.
For programmatic scoring with work metrics, call `attach_meter(model)` from
`depth_cli` once before scoring or profiling; repeated calls do not add hooks.
Report generation runs only when explicitly requested:

```bash
python depth_cli.py summarize ./paper_experiments_all/LFM2.5-350M-Base
```

**This bundle uses current interfaces only.** Configuration/checkpoint readers
require `model_config` with model schema **8**; experiment manifests require
schema **4**. There are no schema migrations, old import shims, previous metric
names, or retired command/option aliases. Use `train`, `--method tbolt`,
`--method-options`, `--num-devices`, `--backbone-lr`, `--router-lr`, and
`--eval-batch-size`. Set `NUM_DEVICES` and `EXPERIMENT_MATRIX` in the shell;
`EVAL_NUM_DEVICES` optionally overrides the final-evaluation worker count.
Router initialization uses `--router-init-once-probability`; the effective logit
bias is derived from that probability and the selected maximum depth.
Checkpoint resume always restores the exact saved data/RNG state and rejects
missing state or changed data/rank settings. Earlier-format checkpoints and
results must be used with their originating bundle. T-BOLT checkpoints and
evaluation results using the retired method identifier also require their originating bundle
because the stored method identifier changed. MoR now has a different router
architecture and checkpointed routing state; checkpoints from its earlier router architecture require
their originating bundle. Optional loss-free MoR checkpoints must contain
int64 routing counts; floating counts are rejected because precision may already
have been lost. Start those runs afresh with integer-count routing state. The default loss-balanced MoR
state is unchanged from the initial token-choice implementation. Use a fresh `OUTPUT_ROOT` for revised comparisons
and regenerate resource profiles; there are no aliases or automatic conversions.
ANIRA's current defaults change router initialization, routing precision and optimizer
ownership of the input norm. Start fresh ANIRA runs with these defaults. Saved configurations
must include every current field; incomplete records are rejected, not filled
with new defaults. Use earlier checkpoints with their originating bundle.

All 93 experiments are in `comparison_matrix.json`; the default launcher
selects 20 grouped comparison cases and 73 T-BOLT ablations/sweeps. `MAX_STEPS`
controls T-BOLT, and `BASELINE_MAX_STEPS` controls the seven literature methods.
No extra training runner is introduced.

After editing the manifest, regenerate and verify the marked README tables:

```bash
python experiment_config.py readme
python experiment_config.py check-readme
```

The BUDDY supervision update fixes BUDDY's skipped-layer STE candidates, makes request routing
the default, and conditions both the decision module and GRPO predictor only on
an explicit prompt. To keep supervision equal, **every shell experiment** now
uses `CONDITIONING_TOKENS` (default one quarter of the sequence length; 256 at
length 1024). Prompt-internal targets are masked for every method, including
T-BOLT. This common training/evaluation protocol applies to all current
T-BOLT ablations listed in section 6.
Start fresh schema-8 runs and recalibrate the three resource categories.

When a new prior is needed, the runner calibrates on a prefix of the shared
**training** stream at most once per seed per invocation and records that
additional work. Skip/resume runs reuse the original prior. It never
calibrates on the default validation/test split. `BUDDY_PRIOR_MODE=none` is the
explicit no-prior ablation. Prior and optional GRPO-stage costs must be included
separately when comparing total training resources. Feature-source/start-layer
ablations and explicit prior conventions are documented in the BUDDY section.

The precision and target-alignment update resolves the remaining X-MoD precision and supervision differences
within the controlled-backbone comparison. X-MoD defaults to source-style FP32
RMS normalization/gamma and RoPE multiply/add arithmetic; each loaded backbone
keeps its own epsilon, rotary layout/base, Q/K norms, output gates and hybrid
mixers. Router-agreement metrics are recorded outside checkpointed blocks.

**Every method receives L inputs and L separate next-token target slots.** The
packer reads one look-ahead token but never forwards it through the model; the
next sample starts with that retained token. With a conditioning prefix of p
inputs, the first p−1 target slots are masked: L−p+1 predictions remain supervised
(769 at the shell defaults L=1024, p=256). The last prompt position predicts the
first response token. No response token enters BUDDY's prompt summary. This same
mask applies to all methods and their auxiliary LM heads. The alternative
`TARGET_PROTOCOL=shifted-labels` uses HF labels with the first p label positions
masked, leaving L−p supervised predictions. Direct CLI calls default to
`--conditioning-tokens 0`; request-mode BUDDY and GRPO training require a positive
value. Supply the same value to every directly launched comparison.

Validation NLL is CE-only and uses the saved conditioning length for every method,
then scores the remaining targets. Its token limit counts supervised predictions;
short final chunks use the available context. Benchmark tasks use their own
provided prompt/continuation boundary. Old all-position NLL values must not be
mixed with these conditional NLL results.

Pretrained initialization remains the default for the entire suite. To compare
scratch models using the source's Linear/Embedding initialization distribution,
set `INITIALIZATION=random INITIALIZATION_STD=0.006 INITIALIZATION_RECIPE=hf` for **all** selected methods.
The setting is stored in the model configuration and rejected with pretrained
initialization. Resource reports refuse to pair different initialization recipes/stds or
target protocols or conditioning lengths and separately compare supervised-token totals.

Start fresh runs in a new output directory: model schema is now **8**, packed-data
state version is **2**, and there are no conversions of older checkpoints. The
common default training objective uses the same conditioning-prefix target mask.
Current experiment definitions are listed in section 6. Existing runs must
not be mixed with these new runs. The three X-MoD category candidates explicitly
retain span 4 and capacities 0.25/0.625/1.0 and require fresh calibration. The
standalone X-MoD default is now span 2 / capacity 0.5 (A1K2 local pattern), as in
the supplied source configuration; the finite shared backbone is not expanded.

The X-MoD source-alignment update aligned routing with the attached `X-MoD code.zip`:
learned router RMSNorm, biased scalar projection with the full Decoder's zero
bias/0.006 weight initialization, native first-layer scores, FP32 span counters,
balance strength 1, source top-k ties, compacted rotary positions and direct
attention/MLP residual gating. The auxiliary coefficient is now
`40 * routing_aux_weight * sum(per-layer BCE)`, normalized once by the common
trainer's accumulation window. Gate matrices join the common Muon-eligible
group; all X-MoD parameters use `LEARNING_RATE`.

The three X-MoD comparison rows select dense prefix 4 and explicit span 4, retaining
their capacities 0.25/0.625/1.0. Start fresh X-MoD runs and recalibrate all three
resource categories. An optional `xmod_layer_types` list specifies an exact
layout on the loaded backbone; it does not copy or expand backbone layers.
Strict causal threshold evaluation and empty-selection safety remain deliberate
adaptations. The X-MoD source-alignment update did not change other methods.
See the X-MoD source-equivalence section below and section 6 for the current matrix.

The T-LoopFormer defaults use source hard routing, with no prelude or
coda decoder layers. The entire retained stack is recurrent. The clock, step
increments and token-choice softmax use FP32 controls with low-precision weights;
FP64 diagnostic models retain FP64 controls. Optional STE and native control
precision remain explicit ablations. Expert auxiliary terms now accumulate in
source row/loop order, and unsupported `steps=` calls raise an error.

All three T-LoopFormer rows retain D=3 and their retained-layer fractions, with
explicit hard/FP32/full-stack settings and `tloop_modulation_init=auto`.
Pretrained runs initialize each retained block with unit residual gates and
zero modulation scales. Random-initialized runs retain source scratch
modulation. Their actual compute and active-parameter
usage must be reprofiled and recalibrated. Current experiment definitions are
listed in section 6. Causal prefix evaluation and the
one-token expert threshold guard remain in place for a valid common comparison.

Use a fresh output directory to apply the pretrained initialization correction.
Saved T-LoopFormer configurations must explicitly include
`tloop_modulation_init`, `tloop_control_precision` and every other method field.
The loader does not insert source-initialization defaults. The shell reads the
manifest automatically.

### T-LoopFormer with AdamC and ScheduleFree+

The reported LM loss around 70--78 has an initialization cause in addition to
the low-precision optimizer issue. The source scratch initializer produces
near-zero attention/MLP residual gates. Applying these gates to pretrained
blocks suppresses the computations that the pretrained vocabulary head expects,
even when routing reports approximately one executed core pass. The shortcut
CE contributes approximately another 10% of that LM loss by default; this
does not make the auxiliary loss the source of the large initial error.

`tloop_modulation_init=auto` selects `pretrained_identity` for pretrained
backbones and `source` for random initialization. The pretrained mode initializes
the modulation output as `(gate_attn, gate_mlp, scale_attn, scale_mlp)=(1,1,0,0)`,
with zero final modulation weights. The gates/scales remain learnable; time and
step-size conditioning become active as the modulation weights learn.
It preserves each selected block's native computation, not every possible
retained-stack/routing policy. Layer removal, extra passes, or skipped tokens can
still change the pretrained model's output. This is an explicitly documented
continual-pretraining adaptation, not the upstream scratch initializer.

For BF16 ScheduleFree+, FP32 master iterates/moments are now the default for
AdamC and the AdamW/Muon compositions. The paper's scalar step rule, quadratic
AdamC decay, hard routing, gradient policy and configured LR ceilings are
unchanged. A regression with 1,000 updates of size `1e-5` leaves a BF16-only
parameter at `1.0`; FP32 masters accumulate the updates, reaching
`z=0.9899864` before rounding the model-facing iterate.

On a fixed 96-token English diagnostic using the actual pretrained
`LiquidAI/LFM2.5-350M-Base` in CPU BF16, seed 1234, D=3, full retained stack:

| Forward configuration | Initial LM cross-entropy |
| --- | ---: |
| Native pretrained model | 2.717954 |
| T-LoopFormer with source scratch modulation | 75.709030 |
| T-LoopFormer with pretrained-identity modulation | 2.717954 |

This diagnoses the initial-loss failure; it is not a long-run convergence or
benchmark result. The default hard router still has no differentiable mask
gradient, as in the inspected source. Optional STE remains an explicitly labeled
ablation. Retained-layer experiments still require resource calibration.

Start the corrected comparison runs without reusing the failed run directory:

```bash
EXPERIMENT_SUITE=baselines BASELINE_METHODS=tloopformer \
  OPTIMIZER=adamc LR_SCHEDULE=schedulefree_plus \
  SCHEDULEFREE_OPTIONS='{"state_precision":"float32"}' \
  OUTPUT_ROOT=./tloop_adamc_fp32_master \
  AUTO_RESUME=0 SKIP_EXISTING=0 \
  bash run_all_experiments.sh
```

After the new runs exist, the usual `AUTO_RESUME=1 SKIP_EXISTING=1` works.
Resetting only the optimizer on a current-format checkpoint enables FP32 masters
but retains its learned modulation weights; it does not reinitialize the model.
Exact continuation requires matching method options and explicit saved precision. Logs count microbatches:
for example, 10,240 microbatches with accumulation 128 are only 80 updates.

Offline CPU regressions cover selected native-block preservation on tiny
Llama/LFM2 models, BF16 update accumulation, AdamC/AdamW/Muon state/view
continuation, all-component scheduling with an unused hard router, and
malformed-state rejection. A tiny BF16 hybrid LFM2 trained
on a fixed synthetic batch reduces LM loss from 3.5042 to 1.6390 over 100
AdamC/ScheduleFree+ updates; this is a regression check, not a benchmark.
Verification fixtures remain outside the source bundle.

## Suite selection and quick start

| `EXPERIMENT_SUITE` | Configurations per seed | Default model | Default output root |
| --- | ---: | --- | --- |
| `all` (default) | 93 | `LiquidAI/LFM2.5-350M-Base` | `paper_experiments_all/LFM2.5-350M-Base` |
| `tbolt` | 73 T-BOLT ablations/sweeps | `LiquidAI/LFM2.5-350M-Base` | `paper_experiments_k8/LFM2.5-350M-Base` |
| `baselines` | 20 comparison runs, including 3 T-BOLT | `LiquidAI/LFM2.5-350M-Base` | `paper_experiments_baselines/LFM2.5-350M-Base` |

`MODEL` and `OUTPUT_ROOT` override these defaults. Default output roots include
the model ID/path's last component, so switching models creates a different run
directory. If you set `OUTPUT_ROOT` explicitly, use a separate directory for each
model and training allowance. Live preflight checks the selected architecture
before training. All selected methods use the same model, tokenizer, data,
optimizer and evaluation; their step limits can be overridden as described below.

```bash
# Review all 93 training/evaluation command pairs without launching models.
DRY_RUN=1 SEEDS=1234 MAX_STEPS=10 WANDB_MODE=disabled bash run_all_experiments.sh

# The default reserves 1% of DATASETS; tune fraction/seed are optional overrides.
export TEACHER_TUNE_FRACTION=0.01
export TEACHER_TUNE_SEED=1234
export ATTN_IMPLEMENTATION=eager

# Full suite on the default LFM2.5-350M-Base.
bash run_all_experiments.sh

# Switch every selected experiment to another backbone.
MODEL=HuggingFaceTB/SmolLM2-360M bash run_all_experiments.sh
MODEL=Qwen/Qwen3.5-0.8B bash run_all_experiments.sh

# A different training allowance for Dense and the six literature ports.
MAX_STEPS=10000 BASELINE_MAX_STEPS=20000 bash run_all_experiments.sh

# All 73 T-BOLT ablations/sweeps, including teacher costs.
EXPERIMENT_SUITE=tbolt bash run_all_experiments.sh

# Only the grouped comparisons: 17 literature runs plus 3 T-BOLT runs.
EXPERIMENT_SUITE=baselines bash run_all_experiments.sh

# Select named methods; spaces or commas are accepted.
EXPERIMENT_SUITE=baselines BASELINE_METHODS="dense mor anira" \
  bash run_all_experiments.sh

# A Bash glob selects run names before the _seedN suffix.
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' bash run_all_experiments.sh
EXPERIMENT_FILTER='budget_*' bash run_all_experiments.sh
EXPERIMENT_SUITE=baselines MAX_STEPS=10 SEQUENCE_LENGTH=64 \
  GRAD_ACCUM=1 SKIP_DOWNSTREAM=1 VALIDATION_MAX_TOKENS=32 \
  VALIDATION_SEQUENCE_LENGTH=16 WANDB_MODE=disabled \
  OUTPUT_ROOT=./baseline_smoke bash run_all_experiments.sh
```

With no `TRAINING_PLAN`, `MAX_STEPS` controls every T-BOLT run, including the three category candidates.
`BASELINE_MAX_STEPS` controls the 17 literature runs, including the shared native
Dense reference, and defaults to `MAX_STEPS`
when unset. Both count microbatches per rank, not optimizer updates. With
different limits the experiment is **not token-matched**; report each model's
actual training tokens and work. When extending a completed run, use
`SKIP_EXISTING=0` and explicitly resume from its checkpoint, or choose a new
`OUTPUT_ROOT`; merely increasing a step limit does not resume a saved `final.pt`.

Baseline controls come from `comparison_matrix.json`; set `EXPERIMENT_MATRIX` to
an edited copy for other depths/budgets or multiple variants. Dynamic method rows
become `port_<name>_seed<seed>`; grouped T-BOLT rows become
`compare_<name>_seed<seed>`; native Dense rows become
`baseline_<name>_seed<seed>`. Names must be unique; no shell evaluation of JSON
is used. `BASELINE_METHODS` filters these rows. `EXPERIMENT_FILTER` applies to both
retained ablations and literature baselines. A selection matching no runs is an error. Use `EXPERIMENT_FILTER='port_*'` for
only the dynamic literature candidates. `EXPERIMENT_SUITE=baselines` selects all
20 grouped comparisons. `BASELINE_METHODS` includes `tbolt` by default; set it to
`dense mor anira ponderlm3 buddy tloopformer xmod` to omit the grouped T-BOLT runs.
`COMPARISON_CATEGORIES=c075_p050,c100_p075` selects categories while retaining
the selected shared Dense reference. The separate B–C and E–G T-BOLT ablations are not
filtered by `COMPARISON_CATEGORIES`.

Run names determine output and automatic resume/skip paths. Category controls
and recurrent core sizes differ from the earlier single-baseline defaults. Use
a fresh `OUTPUT_ROOT` for calibrated runs; do not relabel old checkpoints as calibrated runs.
Use earlier checkpoints with their originating bundle.

`INITIALIZATION=pretrained` is the default; `random` initializes the same backbone
configuration from scratch. `SCORING_MODE=parallel` is the default for validation
and downstream evaluation in both the runner and CLI. Select
`SCORING_MODE=causal-prefix` or `--scoring-mode causal-prefix` explicitly for
isolated-prefix scoring. `SKIP_DOWNSTREAM=1` runs validation only; `TASKS=''` also disables
downstream tasks. Cache-only mode remains independent of model/suite compatibility.

The shell defaults to `OPTIMIZER=adamc`, `LR_SCHEDULE=schedulefree_plus`,
`BACKBONE_LR=1e-5`, and `ROUTER_LR=1e-4`. Override them identically for all
methods, for example `OPTIMIZER=adamw LR_SCHEDULE=constant`. Choose the schedule independently
with `LR_SCHEDULE=constant|linear|wsd|schedulefree_plus`; see the optimizer and schedule selection section
above for settings and backend limits. T-BOLT teacher, projection and ReZero options
are passed only to T-BOLT runs. Added baselines receive their own method options.
`HARD_BUDGET_MODE` applies only to T-BOLT; it does not impose T-BOLT's constraint on other
methods. The default equal-step protocol is matched training tokens, **not matched FLOPs**; overriding `BASELINE_MAX_STEPS` can change that.

`ZERO_STAGE=3` is supported only for the original T-BOLT path. A suite selecting an
added baseline rejects it before training; use `ZERO_STAGE=0/1/2` or an T-BOLT-only
selection. Accelerator/distributed execution of the ports remains unvalidated.

## Multi-GPU data-parallel training

Use any positive number of available local CUDA GPUs. Each process keeps a full
model and optimizer replica; DDP averages gradients across processes. Choose GPU
IDs with `CUDA_VISIBLE_DEVICES`, and the count with `NUM_DEVICES` or `--num-devices`.
Defaults remain one GPU (or CPU if CUDA is unavailable).

```bash
# Four GPUs, running the complete experiment matrix.
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_DEVICES=4 bash run_all_experiments.sh

# Two selected GPUs, one training experiment.
CUDA_VISIBLE_DEVICES=1,3 python depth_cli.py train \
  --model HuggingFaceTB/SmolLM2-360M --num-devices 2 \
  --batch-size 1 --gradient-accumulation-steps 8 \
  --output-dir ./smollm2_ddp

# External torchrun also works; omit --num-devices (or match the local count).
torchrun --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
  depth_cli.py train --model HuggingFaceTB/SmolLM2-360M \
  --output-dir ./smollm2_torchrun
```

`--num-devices N` launches local workers through `python -m torch.distributed.run`.
NCCL handles GPU collectives. Do not pass a fixed `--device cuda:0` with DDP:
workers select their visible device using `LOCAL_RANK`. Evaluation in the shell
pipeline remains a single process after all training workers exit.

The source also accepts externally configured multi-node `torchrun` environments
(`RANK`, `WORLD_SIZE`, `LOCAL_RANK`). Launch on every node with the appropriate
rendezvous settings and a shared checkpoint/output path; the shell's `NUM_DEVICES`
convenience option launches only a single node. `--device cpu` under external
torchrun selects Gloo for debugging. `--num-devices` itself requires CUDA when >1.

### Batch size, data, and logging

- `--batch-size` / `BATCH_SIZE` is **per GPU per microbatch**.
- Effective sequences per full optimizer update =
  `batch_size × world_size × gradient_accumulation_steps`.
  For 4 GPUs, batch size 1, and accumulation 8, this is 32 sequences.
- `MAX_STEPS` continues to count microbatches **per rank**, not optimizer updates.
  Increasing GPU count with other settings fixed increases total training tokens.
- Uncapped token-budget streams, whether remote or cached, are partitioned across
  ranks **before tokenization and packing**, using `datasets.distributed.split_dataset_by_node`. If source
  shards do not divide evenly, Datasets falls back to example selection; data
  reading may then scale less efficiently. Each assigned source repeats on its
  own rank after exhaustion. An assignment with too few tokens for one packed
  sequence raises an error rather than spinning forever.
- Epoch stages and capped sources instead pack the same ordered stream on each
  rank, then assign disjoint sequences/global-batch slices. This keeps epoch ends
  and selected-token caps consistent without an upfront count; it duplicates
  CPU tokenization across ranks as described in the training-plan section.
- Routing randomness differs by rank after model parameters are synchronized.
  Resource projection stays local to each rank's batch. Logged loss/routing
  metrics are averaged across equal-size rank batches; this is not a global
  cross-GPU projection and need not match projecting one concatenated batch.
- Only global rank 0 writes `training.log`, a W&B run, and checkpoints.
  Throughput is the sum of rank rates; CUDA memory and runtime diagnostics report
  the maximum across ranks. Gradients synchronize on every backward, including
  accumulation microbatches, for simple and predictable handling of dynamic routing.
- Checkpoints save the unwrapped model's state dictionary and every rank's data/RNG
  state. Exact data continuation requires the same world size and data settings;
  evaluation can still use one device. Training resume requires the saved device
  count and data settings (see section 9).
- A final incomplete accumulation window is now normalized by its actual size and
  applied before `final.pt`. Periodic checkpoints are written only after optimizer
  updates; an interval that falls inside an accumulation window is deferred to
  its next update boundary. The 10,000-step / 8-microbatch defaults align exactly.

Use `DISTRIBUTED_TIMEOUT_SECONDS=3600` in the launcher, or
`--distributed-timeout-seconds 3600` in Python, if checkpoint or data preparation
waits exceed the default 1,800-second collective timeout. Each GPU must fit the
full model, optimizer, and activation memory; this feature does not shard them.

### Validation

```bash
# Real-model integration smoke test on two GPUs, in a separate output directory.
CUDA_VISIBLE_DEVICES=0,1 python depth_cli.py train \
  --model HuggingFaceTB/SmolLM2-360M --num-devices 2 \
  --max-steps 10 --sequence-length 128 --batch-size 1 \
  --gradient-accumulation-steps 2 --optimizer adamw \
  --wandb-mode disabled --output-dir ./ddp_smoke_test
```

This is a target-hardware smoke command, not an executed distributed validation
result. See the validation record for the checks completed on this bundle.

## 1. Environment

The unified shell runner requires Bash 4.4+ and Python; dry-run matrix parsing uses only the Python standard library.

For the shared trainer and all three supported comparison backbones, install
your device-compatible PyTorch build first, then:

```bash
pip install -r requirements.txt
pip install wandb "lm_eval[hf]"  # optional integrations; resolve compatible versions
```

The original attached trainer did not contain a dependency lock or the versions from
your external training machine. This file now uses one verified environment for
the main trainer and comparison code: Transformers 5.20.2, Hugging Face Hub
1.33.0, Datasets 4.4.2 and PyArrow 26.0.0. `torch>=2.6` accepts an already
installed compatible device build; validation used torch 2.14.1+cpu. The older
4.57.6 comparison-only pin has been removed. Keep the appropriate
PyTorch/torch_npu/CANN combination on Ascend; this CPU validation does not certify
an accelerator stack. W&B, lm-eval and DeepSpeed remain optional integrations.

If required:

```bash
export HF_TOKEN=YOUR_TOKEN
wandb login
```

To disable W&B:

```bash
WANDB_MODE=disabled bash run_all_experiments.sh
```

## 2. Verify the source first

```bash
python depth_cli.py self-test
```

Expected output:

```text
ARBITRARY_RECURSION_EXACT_RESOURCE_CALIBRATION_SELF_TEST_OK
LEARNABLE_REZERO_CONFIG_SELF_TEST_OK
SURVIVAL_CONSISTENCY_AND_NORMALIZED_TARGET_SELF_TEST_OK
```

The self-test checks that the projected soft routing distribution satisfies
both requested expected-resource equalities, rather than only checking that
the two ratios remain below their budgets.

## 3. Continual pretraining and model selection

The `train` command performs continual pretraining from an existing pretrained
checkpoint by default. `--initialization random` instead initializes the same
backbone architecture from its configuration. The shell exposes this as
`INITIALIZATION=random`. `INITIALIZATION_RECIPE=hf` is the default; the shared
Llama-only `ponderlm2` scratch recipe is described in the PonderLM-3 section. An optional `--initialization-std 0.006` /
`INITIALIZATION_STD=0.006` applies the same scratch Normal(0, std) distribution
to all Linear/Embedding weights, with zero Linear biases, including a nonzero
embedding padding row as in the X-MoD source. Tied parameters are initialized
once. Draws are made in FP32 before casting. Architecture-specific non-Linear
parameters retain their native initialization; matching a distribution does not
imply identical upstream RNG draws or architecture.

```bash
INITIALIZATION=random INITIALIZATION_STD=0.006 TARGET_PROTOCOL=next-token \
  OUTPUT_ROOT=./paper_experiments_scratch bash run_all_experiments.sh
```

`--target-protocol next-token` (default) supplies `next_token_labels` to the shared
model API, one target per input position. `--target-protocol shifted-labels`
supplies ordinary `labels` and shifts inside the loss, supervising L-1 positions.
Passing both label arguments raises an error. Padding and -100 targets are
excluded. The target protocol is part of exact data-resume identity.

For example, select another compatible model by passing its Hugging Face model
ID or a local checkpoint path:

```bash
python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base \
  --max-executions 8 \
  --output-dir ./paper_experiments_k8/train/lfm25_k8_seed1234

python depth_cli.py train \
  --model HuggingFaceTB/SmolLM2-360M \
  --max-executions 8 \
  --output-dir ./paper_experiments_k8/train/smollm2_k8_seed1234
```

Use `--model-layer-path` when the decoder layers are not discoverable through
the common Hugging Face paths (for example, `model.layers` or
`transformer.h`). Use `--trust-remote-code` only for model repositories that
require custom model/tokenizer code. The shell pipeline exposes the same
controls as `MODEL_LAYER_PATH` and `TRUST_REMOTE_CODE=1`; it invokes `train`.

### Optional two-stage continual-pretraining plan

`TRAINING_PLAN` selects a JSON data curriculum. It overrides `DATASETS`,
`MAX_STEPS`, and `BASELINE_MAX_STEPS` for **every selected run**, including all
baseline methods and teacher-cost filters. With no plan, the existing single
stream and step limits apply. Experiment names and resource budgets are unchanged.
Both supplied Nemotron plans select **synthetic Code-v2 text only** for the
code category. They exclude `Nemotron-Code-Metadata`, whose metadata-only rows
cannot supply the required `content` text. This is an explicit adaptation of
the original raw-plus-synthetic code mixture.

| Setting | With a training plan |
|---|---|
| Training data | Each stage's `datasets` replaces `DATASETS` |
| Training duration | Each stage uses exactly one of `epochs` or `max_tokens`; epoch ends are detected online, while token-budget horizons are known in advance. Both override step limits |
| Optimizer, LR, schedules | Inherit the CLI/environment; default AdamC + ScheduleFree+ continues across stages |
| Component schedules | Inherit `LR_SCHEDULE_GROUPS`, including independently scheduled backbone/router/gates |
| Accumulation schedule | Continues on the global optimizer-update clock; a short window is flushed at a stage boundary |
| Automatic teacher-tuning data | Uses the same document partition rule on the current stage's sources; its cursor changes with the stage |
| Explicit teacher-tuning data | Remains the explicitly selected stream across stages |
| Validation sources/caps | `VALIDATION_DATASETS`, `TRAIN_VALIDATION_MAX_TOKENS`, and `VALIDATION_MAX_TOKENS` remain independent of the plan |

The launcher's logged `--max-steps 1` is a placeholder when `TRAINING_PLAN` is
set. The plan replaces it; it does not limit the run to one training step. All
stages undergo small source-schema checks before training. There is **no upfront
token-counting pass or full-corpus tokenization**.

For the pilot (four passes over a selected 160M-token HQ corpus, followed by
360M input tokens from the annealing mixture):

```bash
TRAINING_PLAN=training_plans/nemotron_two_stage.json \
EXPERIMENT_SUITE=tbolt \
EXPERIMENT_FILTER='teacher_kan_saturating_frozen_c150_p075' \
SEEDS=1234 OUTPUT_ROOT=./teacher_two_stage \
SKIP_EXISTING=1 AUTO_RESUME=1 \
bash run_all_experiments.sh
```

Run the same curriculum for the baseline comparisons by changing only
`EXPERIMENT_SUITE=baselines` and removing `EXPERIMENT_FILTER`. Set `DRY_RUN=1`
to inspect commands without loading models or datasets. The dry run checks the
plan schema and forwards the plan path; epoch lengths are discovered as the
training stream reaches each epoch's end. Authenticate with your existing Hugging Face
credentials or `HF_TOKEN`; credentials are never written into the plan.

Direct CLI usage is equivalent:

```bash
python depth_cli.py train \
  --training-plan training_plans/nemotron_two_stage.json \
  --model LiquidAI/LFM2.5-350M-Base \
  --optimizer adamc --lr-schedule schedulefree_plus \
  --output-dir ./two_stage_single
```

To overlap shard transfers with tokenization/training without bulk-caching the
selected corpus, set `DATASET_PREFETCH_SHARDS=4 DATASET_DOWNLOAD_WORKERS=4`
and leave `CACHE_TRAIN_DATASETS=0`. The direct training flags are
`--dataset-prefetch-shards 4 --dataset-download-workers 4`. See
[bounded shard prefetching](#bounded-shard-prefetching-during-training) for
queue limits, cache storage, and resume behavior. Both epoch and token-budget
stages tokenize documents on demand; no token-cache preparation is required.

`training_plans/nemotron_two_stage_full.json` removes the Stage-1 subset cap,
uses four epochs of the selected complete HQ corpus, and requests
1,263,000,000,000 Stage-2 input tokens. This is an intentionally large template;
the selected model's tokenizer determines its actual corpus size. The pilot
is about 1B input tokens **before** accounting for the teacher holdout and
packing tails. Neither example changes optimization settings. In particular,
“annealing” here changes data quality/composition; it does not select WSD,
restart warmup, reset ScheduleFree+ averaging, or reduce the learning rate.

The seven Stage-2 weights are normalized by their sum, 1263:

| Source | Selection | Field | Weight / 1263 |
|---|---|---|---:|
| `nvidia/Nemotron-Pretraining-SFT-v1` | Pool `Nemotron-SFT-*` Parquet shards | `text` | 351 |
| `nvidia/Nemotron-Pretraining-Specialized-v1` | Pool `Nemotron-Pretraining-*` Parquet shards | `text` | 277 |
| `nvidia/Nemotron-Pretraining-Code-v2` | Five synthetic-code subsets only; retain 60% of documents by stable hash | `content` | 262 |
| `nvidia/Nemotron-CC-v2` | `High-Quality-Synthetic`; retain 16% of documents by stable hash | `text` | 197 |
| `nvidia/Nemotron-CC-Math-v1` | `4plus` | `text` | 126 |
| `nvidia/Nemotron-CC-v2.1` | `High-Quality` | `text` | 25 |
| `nvidia/Nemotron-CC-v2.1` | `High-Quality-Synthetic` | `text` | 25 |

The source weights are probabilities of selecting equal-length packed input
sequences, so they give **expected token shares**, not exact per-source quotas.
The 60% and 16% filters select documents deterministically, not exactly those
fractions of tokens. Sources cycle on exhaustion. Pooled configurations receive
one category weight, and their shard order is deterministically shuffled; this
does not guarantee a particular subconfiguration mix in a short run.

These plans adapt the supplied [Loopie data recipe](https://arxiv.org/html/2607.16051v3)
to continual pretraining. They do not claim identical tokenization, selected
examples, corpus volumes, or optimization. The [code release](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v2)
describes raw-code metadata as well as synthetic content. The templates explicitly
pool these five Parquet patterns under the single code weight:

```text
Synthetic-Code/synthetic-code-review/*.parquet
Synthetic-Code/synthetic-question-answering/*.parquet
Synthetic-Code/synthetic-student-teacher/*.parquet
Synthetic-Code/synthetic-rewriting/*.parquet
Synthetic-Code/synthetic-transpilation/*.parquet
```

The code category keeps its weight of `262/1263` (about 20.74%) and its 60%
document filter, but applies both to **synthetic text only**. This does not
reconstruct the original code pool or imply that the selected synthetic pool
contains 262B tokens. The full-scale template changes the training horizon,
not this source selection. Other source settings and optimization inheritance
are unchanged.

Every selected shard must expose actual `content` text. Before training the
first stage, startup checks the first row of each source and each pooled shard
pattern for the required text column, including all five synthetic-code
categories separately. A failure reports the stage, source, selected pattern
and available first-row columns. Later rows still undergo normal content
checks. The loader does not substitute metadata for code or silently discard
missing-content categories. To construct a different raw-plus-synthetic
protocol, materialize that intended mixture into local Parquet, remove the
code source's `data_files`, and set `parquet_dir` to the resulting folder.

Changing this selection changes the training-plan hash. Existing checkpoints
from a different plan cannot be resumed as the same experiment; use a new
output root for that case. A run that stopped in this source preflight has not
performed training updates. Completed download shards remain reusable; no
cache deletion is needed.

The [math release](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1)
provides `4plus` and a separate `4plus_MIND` subset. The examples use `4plus`
only; the weight 126 sets exposure and is not a claim that this split contains
126B unique tokens. Add MIND explicitly only if that is the intended protocol.
SFT and specialized configurations follow their
[dataset](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-SFT-v1)
[cards](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1).

#### Plan schema, sampling, and accounting

A minimal two-stage plan is:

```json
{
  "schema_version": 1,
  "stages": [
    {
      "name": "hq_multi_epoch",
      "epochs": 4,
      "datasets": [{
        "repo": "nvidia/Nemotron-CC-v2",
        "config": "High-Quality",
        "max_unique_tokens": 160000000
      }]
    },
    {
      "name": "hq_anneal",
      "max_tokens": 360000000,
      "datasets": [{
        "repo": "nvidia/Nemotron-Pretraining-SFT-v1",
        "data_files": ["Nemotron-SFT-*/*.parquet"],
        "weight": 1
      }]
    }
  ]
}
```

The bundled plans contain all seven Stage-2 sources; the minimal example above
illustrates the interface with one source. Stage names must be unique lowercase
identifiers. Source defaults are `split="train"`, `text_field="text"`,
`weight=1`, `sample_fraction=1`, and `sample_seed=1234`. Optional `revision`
pins a Hub commit. Otherwise the first run resolves and records a commit and
resume uses that saved commit. Pin revisions explicitly when launching a new
experiment matrix at different times. Optional `parquet_dir` is resolved relative
to the plan file and replaces the Hub source. `data_files` pools repository-relative
Parquet globs under one weight; it cannot be combined with `parquet_dir`.

`max_unique_tokens` caps tokenization of the selected source **before** the
train/tuning document partition, including EOS separators. It takes a deterministic
prefix after the document sampling filter and may truncate its final document;
it is not a global random token sample or a deduplication pass. If the corpus
is smaller, its actual token count is used. Omitting the cap for an epoch stage
means reading the entire selected corpus once per epoch, incrementally during training.

Epoch stages require one source, which may pool multiple configurations with
`data_files`. **New runs tokenize on the fly and create no `train.bin`, `tune.bin`,
or `tbolt_plan_tokens` cache.** Small shard manifests are retained. The same
ordered, sampled corpus is revisited for each epoch; tokenization is repeated
on each pass. The pilot still selects a deterministic 160M-token prefix before
the holdout and repeats it four times. The full plan streams four complete
passes without first counting or storing all tokens.

Documents are packed in manifest order, preserving the next-token lookahead
across sequence boundaries. This replaces the former global permutation of
pretokenized blocks; new streaming runs do not reproduce that old shuffled
training trajectory. An epoch drops its incomplete final sequence/global
microbatch. Packing restarts at the beginning of the selected corpus for the
next epoch. An epoch with no complete global microbatch fails clearly rather
than silently advancing to another stage.

For exact distributed epoch boundaries, every rank reads/tokenizes the same
ordered stream and keeps its assigned slice of each complete global microbatch.
This guarantees equal batch counts and disjoint packed blocks across ranks,
including when Parquet shards have unequal row/token counts. It duplicates CPU
tokenization and reading across ranks; shared Hub caches avoid transferring
already cached shards again. This is a correctness-first streaming path, not
an accelerator-parallel tokenizer. Uncapped token-budget mixture stages retain
their existing source/rank sharding. Capped mixture/tuning sources apply the cap
globally before the document partition, then assign packed sequences to ranks.

The epoch reader holds at most one upcoming local microbatch plus the current
document's packing buffer to recognize the final batch before backward. This
lookahead is checkpointed with the raw-row cursor; it is never silently dropped
on resume. No full corpus is held in RAM. Raw Parquet shards still accumulate in
the Hub cache: bounded download prefetch does not implement cache eviction.

Let `Q = WORLD_SIZE * BATCH_SIZE * SEQUENCE_LENGTH`. A `max_tokens=T` stage runs
`ceil(T/Q)` microsteps and consumes `Q*ceil(T/Q)` input tokens; the overshoot is
less than one global microbatch. Epoch-stage microstep totals and later absolute
stage offsets are initially `null`/unknown and are filled when the stage ends.
`stage/epoch` is one-based in training logs; the saved source cursor records
completed epochs. Epoch completion logs include the observed microbatch count.

ScheduleFree+ and constant schedules work without a known final horizon.
**Linear/WSD schedules in plans containing an unresolved epoch stage require an
explicit `total_steps` measured in optimizer updates**, including any component
using those schedules. For example:

```bash
LR_SCHEDULE=linear LR_SCHEDULE_OPTIONS='{"total_steps":10000}' \
TRAINING_PLAN=training_plans/nemotron_two_stage.json bash run_all_experiments.sh
```

This is a user-selected schedule horizon, not a claim that the plan has 10,000
updates, and it does not terminate the stage. A shorter explicit horizon reaches
the configured minimum LR and stays there; a longer one may not finish decaying
before training ends. Plans containing only token-budget stages can still infer
their update horizons. An unknown total is never replaced with a guessed corpus
size, and the loader never performs a counting pass to infer it. At a streaming
stage end, a partial accumulation window is flushed with its actual length;
already accumulated gradients and the ScheduleFree+ objective are rescaled
before the last backward/update.

#### Stage transitions, continuation, and optional optimization overrides

At each stage end, training completes its current accumulation window, logs
stage completion, saves a numbered checkpoint even if `SAVE_EVERY=0`, and
performs validation if periodic validation is enabled. The next microstep opens
the next stage's data; optimizer moments, ScheduleFree+ iterates/averages,
component schedules, accumulation, teacher/predictor state, and global counters
continue. Automatic bilevel holdout streams switch to the new stage; explicit
external tuning streams retain their cursor. The same content-based partition
rule is used across all stages, so repeated identical documents stay on the
same side. Held-out evaluation data still require independent disjointness.

Checkpoints contain the normalized plan hash, pinned/resolved source specs,
source identities, stage index and local position, completed epochs, raw-row and
packing cursors, the pending epoch-lookahead batch, data/mixing RNG state,
optimizer/scheduler state, and global clocks. Resume requires the same
plan and data/batch/partition settings. A boundary checkpoint represents the
stage just completed; advancing to the next stage happens exactly once after
resume. `AUTO_RESUME=1` uses the latest numbered checkpoint. `SKIP_EXISTING=1`
checks a completion receipt bound to the plan hash and the final checkpoint's
file size/mtime, so an incomplete or different plan is not considered complete.
Keep `final.pt.plan.json` beside `final.pt` for this check. Standalone evaluation
records plan provenance, and comparison summaries group different plans
separately. Use a new `OUTPUT_ROOT` when changing a plan: an old checkpoint is
rejected rather than silently resumed with different data. Existing results
without matching plan metadata are not reused for a plan run.

Optimization changes are optional and must be explicit. To restart the model
optimizer/schedule at the start of a stage, add, for example:

```json
"optimization": {
  "reset_optimizer": true,
  "optimizer": "adamw",
  "learning_rate": 0.00001,
  "lr_schedule": "wsd",
  "lr_schedule_options": {"total_steps": 10000, "warmup_steps": 0, "min_lr_ratio": 0.1}
}
```

This exports the current ScheduleFree+ averaged parameters (ordinary components
keep their current weights), then constructs fresh optimizer/scheduler state.
Here `total_steps` is an illustrative user-selected optimizer-update horizon.
A fresh Linear/WSD schedule may infer the remaining plan only when that horizon
is known; use an explicit value when any relevant epoch length is unresolved.
Previously configured optimizer hyperparameters are inherited unless overridden;
specify `adam_betas`/`weight_decay` when you want different values. Changing the
global schedule clears its incompatible global options; component overrides
remain in effect unless explicitly replaced. Global microstep and accumulation
clocks do not restart. Learnable-teacher optimizer state is rebuilt with the
optimizer; measured-gain predictor state has its own runtime and continues.
Supported keys also include `router_learning_rate`, `recursive_residual_lr`,
`adamc_weight_decay`, `adam_eps`, `optimizer_groups`, `lr_schedule_groups`,
`schedulefree_options`, `muon_momentum`, and `muon_ns_steps`. Nonempty optimization
overrides require `reset_optimizer=true`; implicit state-changing overrides
are rejected. The two supplied plans omit this object entirely.

Logs retain the usual loss/resource metrics and add `stage/index`, `stage/name`,
`stage/microstep`, `stage/input_tokens`, `stage/epoch`, `stage/epoch_microbatch`,
and `stage/complete`. Stage definitions show requested allowances and unknown
epoch horizons initially; checkpoints store the observed boundaries; `stage_start=...` records whether
an optimizer reset occurred. Training plans support native ZeRO stages 0/1;
ScheduleFree+ supports both of these stages. BUDDY calibration uses the first
stage's selected training corpus, and its cached prior filename includes the
plan hash. `CACHE_ONLY=1` covers all plan sources but creates no T-BOLT token cache.
Existing checkpoints with prepared token sources keep their original reader and
require their original token files; new streaming checkpoints require no token
files. Use a new output directory for a new streaming experiment rather than
trying to reinterpret an old prepared-block cursor as a raw-row cursor.

The offline tests run with `python -m unittest discover -s tests -v`. Streaming
tests verify zero tokenizer calls during plan resolution, no token-cache files,
exact continuation at every batch boundary, capped train/tuning partitions,
and equal epoch boundaries/disjoint blocks for simulated ranks. CPU training
tests compare complete model, optimizer, data and RNG states after mid-epoch
and stage-boundary resume, including growing accumulation, ScheduleFree+,
explicit Linear horizons and stage optimizer resets. Mocked Hub/Parquet tests
cover bounded prefetch, changed prefetch settings on resume and Xet-to-HTTP retry.
These use small corpora; production GPU/NPU training and the full Nemotron
curriculum have not been run as part of this change.

## 4. Primary model: adaptive K=8

The Python source now defaults to:

```text
max_executions = 8
```

An optional standalone default-model training command is (this run is not included in the full shell matrix):

```bash
python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base \
  --max-executions 8 \
  --compute-budget-ratio 0.75 \
  --parameter-budget-ratio 0.50 \
  --repeat-importance-reward 20.0 \
  --repeat-penalty 2.0 \
  --marginal-utility-decay-exponent 1.0 \
  --compute-budget-weight 10.0 \
  --parameter-budget-weight 10.0 \
  --optimizer adamc --lr-schedule schedulefree_plus \
  --recursive-residual-scaling learnable_rezero \
  --recursive-residual-learnable-init 0.0 \
  --sequence-length 1024 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 10000 \
  --backbone-lr 1e-5 \
  --router-lr 1e-4 \
  --recursive-residual-lr 5e-4 \
  --output-dir ./paper_experiments_k8/train/main_k8_seed1234 \
  --wandb-mode online
```

These are also the Python training-command defaults: `K=8`, repeat-importance
reward `20.0`, repeat penalty `2.0`, compute/parameter budget-loss weights
`10.0`, optimizer `adamc`, schedule `schedulefree_plus`, sequence length `1024`, batch size `1`, gradient
accumulation `8`, `10000` training steps, backbone/router learning rates
`1e-5`/`1e-4`, marginal-utility exponent `1.0`, learnable ReZero residuals,
ReZero initialization `0.0`, and recursive-residual learning rate `5e-4`.

The primary action space is therefore:

```text
{0, 1, 2, 3, 4, 5, 6, 7, 8}
```

where `0=skip` and action `k>0` applies the same physical Transformer block exactly `k` times.

### Increasing gradient accumulation

Fixed accumulation remains the default. To start with smaller effective batches
and gradually increase them, enable a linear accumulation schedule. The existing
`--gradient-accumulation-steps` is its cap; physical batch size stays fixed.

```bash
# Append to a depth_cli.py train command:
--gradient-accumulation-schedule linear \
--gradient-accumulation-start 8 \
--gradient-accumulation-steps 128 \
--gradient-accumulation-warmup-updates 128
```

Let `u` be the number of completed optimizer updates, `G_start` the initial
accumulation, `G_cap` its cap, and `U` the positive ramp duration. The next update
uses

```text
G(u) = G_start + floor((G_cap - G_start) * min(u, U) / U).
effective batch size = batch size per rank * world size * G(u).
```

The first update uses `G_start`; after `U` completed updates the next update uses
`G_cap`, which is maintained thereafter. Counts change only between accumulation
windows. In the example, updates 1, 65 and 129 use 8, 68 and 128 microbatches.
With batch size 8 on one device, effective batches grow from 64 to 1024 sequences.
The ramp requires enough training microsteps to complete those updates; it does
not automatically reach the cap at `--max-steps`.

| CLI argument | Launcher variable | Default |
| --- | --- | --- |
| `--gradient-accumulation-schedule` | `GRAD_ACCUM_SCHEDULE` | `constant` (`linear` enables growth) |
| `--gradient-accumulation-start` | `GRAD_ACCUM_START` | `1` |
| `--gradient-accumulation-steps` | `GRAD_ACCUM` | `8` (fixed count or cap) |
| `--gradient-accumulation-warmup-updates` | `GRAD_ACCUM_WARMUP_UPDATES` | `1000` |

```bash
GRAD_ACCUM_SCHEDULE=linear GRAD_ACCUM_START=8 GRAD_ACCUM=128 \
GRAD_ACCUM_WARMUP_UPDATES=128 MAX_STEPS=16384 \
OUTPUT_ROOT=./paper_experiments_accumulation \
EXPERIMENT_SUITE=baselines bash run_all_experiments.sh
```

The launcher forwards these settings to every selected method, suite and filter,
including teacher-cost experiments. Use a separate output root for a new policy:
`SKIP_EXISTING=1` still skips existing completed runs, and `AUTO_RESUME=1` restores
the saved ramp instead of starting it again. An incompatible resume is rejected.

`--max-steps`, `--save-every` and `--log-every` remain **microstep** counts.
The text log's `step` and `checkpoint-<step>.pt` use that same clock; the
separate `optimizer_updates` field counts completed accumulation windows.
Logs also show the actual `accumulation` window size and `update_boundary`
(`1` after an optimizer update, `0` while gradients are still accumulating).
Linear/WSD LR horizons inferred from `--max-steps` now count the actual scheduled
optimizer updates, including a final partial window. Explicit LR horizons still
mean optimizer updates. ScheduleFree+ receives the mean objective and gradients
over the actual window. Increasing accumulation does not automatically scale the
learning rate or change any LR policy's equations. Each final short window is
divided by its actual size. It advances the accumulation clock once.

Checkpoints retain the accumulation configuration and completed update/microstep
counts alongside per-rank data/RNG state. Exact resume requires the same policy,
start, cap and duration. `--reset-optimizer-on-resume` can change the optimizer or
LR policy while preserving the accumulation clock; newly inferred LR horizons
count the remaining scheduled windows. Both constant and ramped accumulation
require the saved schedule configuration and exact update/microstep counters.
Missing accumulation state is rejected; update counts are never inferred.

Logs expose `train/gradient_accumulation_steps` (actual window size),
`train/gradient_accumulation_target` (scheduled size before final truncation),
`train/gradient_accumulation_cap`, `train/effective_batch_size`, and
`train/optimizer_updates`. Existing LM-loss logs remain last-microbatch values.
The update clock counts completed windows even when a mixed-precision engine
skips a weight update after overflow. MoR's warm-up uses this update clock for
scheduled accumulation; fixed-accumulation runs retain their existing behavior.
Teacher hyperparameter updates remain at the start of their eligible windows.

Native single-device/DDP and ZeRO-1 use the shared window controller. DeepSpeed
ZeRO-2/3 use explicit accumulation boundaries and `set_train_batch_size` to update
the effective batch, with `scale_wrt_gas=False` to avoid double division. Existing
method, optimizer, precision and LR-policy restrictions still apply. GPU/NPU and
DeepSpeed convergence require validation on the target hardware.

### Exact resource-target semantics

`--compute-budget-ratio` and `--parameter-budget-ratio` are equality targets
for the projected soft routing distribution:

```text
expected compute ratio = compute budget ratio
expected active-parameter ratio = parameter budget ratio
```

For `K=max_executions`, the target pair must satisfy:

```text
0 <= parameter_budget_ratio <= 1
parameter_budget_ratio <= compute_budget_ratio
compute_budget_ratio <= K * parameter_budget_ratio
```

The default `--budget-scope global` (`TBOLT_BUDGET_SCOPE=global` in the
launcher) shares both targets across physical layers. Layer means may differ:
for example, a layer can activate every token while another skips every token.
The token-wise router, teacher equations and weights, survival loss, entropy
loss, ReZero gates and experiment matrix are unchanged. This option adds no
shared layer gate, coherence penalty, pruning curriculum or learnable allocator.

The allocation is sequential and uses one model forward. Before a layer, let
`P,C` be the remaining expected active and compute budgets in layer equivalents,
and let `f` be the number of later layers. The current layer's raw mean active
mass is clamped to `[max(0,P-f), min(1,P)]`, giving `p`. Its raw mean execution
count is then clamped to `[max(p,C-K*(P-p)), min(K*p,C-(P-p))]`, giving `c`.
The existing token projector receives the local targets `(c,p)`, and the
remaining budgets become `(C-c,P-p)`. These bounds preserve a feasible
completion, and the final layer closes the global equalities. Remaining soft
budgets stay in autograd: teacher and LM gradients can redistribute resources
between layers. No future-layer logits or extra model pass are needed.
Allocation remains local to each distributed worker's minibatch.

This is an order-dependent feasible allocation, not a joint all-layer optimal
transport solve. Earlier layers may consume more and constrain later layers.
It permits whole-layer skipping but does not encourage agreement explicitly.
Use `--budget-scope layer` / `TBOLT_BUDGET_SCOPE=layer` for the uniform per-layer
control. Scope is serialized in the checkpoint and changing it is rejected on
resume. Older T-BOLT checkpoints without this field require a fresh run.

Use separate fresh output roots because `SKIP_EXISTING=1` checks existing run
artifacts and does not reinterpret them under a changed setting:

```bash
# Change only budget allocation; all teacher cases keep their existing settings.
TBOLT_BUDGET_SCOPE=global OUTPUT_ROOT=./teacher_global_budget \
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
SKIP_EXISTING=1 AUTO_RESUME=1 bash run_all_experiments.sh

# Optional matched control in a separate directory.
TBOLT_BUDGET_SCOPE=layer OUTPUT_ROOT=./teacher_layer_budget \
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
SKIP_EXISTING=1 AUTO_RESUME=1 bash run_all_experiments.sh
```

For baseline comparisons, use `EXPERIMENT_SUITE=baselines` with a fresh root;
only T-BOLT uses the scope option. The other methods retain their algorithms.

The source uses a solver-free, closed-form budget-by-construction projection.
It first calibrates the probability of executing at least once with a centered
affine spread around the raw activation mass, then calibrates the
activation-weighted conditional depth means with a second centered spread.
Finally, it mixes each conditional router distribution with an
endpoint-supported anchor so that its requested mean is attained. The
projection remains in the autograd graph and uses no bisection, Newton
iteration, detached root solve, or independently trained dual variable. The
`--projection-safety-margin` option controls the small
`epsilon_chi` margin used to keep spread and repair factors away from simplex
boundaries while preserving the exact global expected-resource equalities.

The equality guarantee applies to the expected projected distribution. Sampled
Gumbel/argmax actions can fluctuate around those values; hard-budget evaluation
uses a separate integer allocation. In global scope, each sequence first gets
jointly feasible totals `P*=floor(rho_P*L*N)` and
`C*=min(floor(rho_C*L*N), K*P*)` (with a tiny numerical floor tolerance).
At each layer, projected expected counts are rounded to the nearest integer
and clamped so later layers can complete both totals. A greedy token assignment
attains those counts exactly; it is not a score-optimal solver. It may select
non-argmax actions to satisfy the budgets. The layer control retains its
previous equal-share cap heuristic, which can underspend. Forced actions and
`--no-hard-budget` bypass these hard guarantees. Exact hard totals are logical
slot counts, not measured FLOPs or resident parameters.

Training logs expose `mor_expected_compute_ratio`,
`mor_expected_parameter_ratio`, `train/projected_compute_target_error`, and
`train/projected_parameter_target_error` for direct verification. Per-layer
`tbolt_layer_<l>_<raw|projected|hard>_<compute|parameter>_ratio` metrics
show how the allocation moves across layers.
The hard ratios can fluctuate during Gumbel training; exact integer completion
applies to global-scope evaluation with hard budgets enabled.

## 5. Run every paper experiment

The recommended entry point automatically partitions the continual-pretraining corpus:

```bash
TEACHER_TUNE_FRACTION=0.01 TEACHER_TUNE_SEED=1234 \
ATTN_IMPLEMENTATION=eager bash run_all_experiments.sh
```

For three seeds:

```bash
TEACHER_TUNE_FRACTION=0.01 TEACHER_TUNE_SEED=1234 \
ATTN_IMPLEMENTATION=eager \
SEEDS="1234 2345 3456" \
MAX_STEPS=10000 \
WANDB_MODE=online \
bash run_all_experiments.sh
```

With `EXPERIMENT_SUITE=all`, the script launches **93 training configurations per
seed** (20 grouped comparisons + 73 T-BOLT ablations/sweeps), followed by evaluation of every completed
`final.pt`. The counts are 73 for `tbolt` and 20 for `baselines`, before method/glob
filtering or adding custom matrix variants.

## 6. Full experiment matrix

### Budgets for sections 6.E–6.H

All primary E–H runs use **K=8, compute=1.50 and active-parameter=0.75**.
These are logical expected resource ratios: an action of depth `a` costs `a`
block executions and activates the block if `a>0`. Thus `C/P` is the expected
number of executions conditional on activation. The primary setting allows
25% average skip probability and two executions per active token–layer slot.
It permits 50% more logical block executions than Dense; it does not establish
a compute saving. These settings are experiment designs, not measured optima.

| Sections | Primary (C, P) | Additional (C, P) | Scope |
| --- | --- | --- | --- |
| E — Saturating prior | (1.50, 0.75) | (2.25, 0.75) | Four initialization rates; deeper-recursion stress check |
| F — Objectives | (1.50, 0.75) | (1.00, 0.75) | Full bilevel KAN model plus no-TGR and no-survival controls |
| G — Entropy | (1.50, 0.75) | (1.00, 0.75) | All four weights; Dense logical compute check |
| H — Teacher cost | (1.50, 0.75) | (1.00, 0.75), (2.25, 0.75) | Only fixed-power, bilevel-power and no-TGR controls at additional budgets |

The extra settings keep active-parameter budget fixed to isolate the compute
allowance. Their conditional execution means are 4/3 and 3 respectively;
inspect the actual action-depth distributions rather than assuming deep
actions are used. Section B retains the broader active-parameter sweep.
Report projected and hard-action resource ratios, measured compute, wall time
and peak memory; the logical active-parameter ratio is not resident memory.
Report teacher-tuning work separately. Hold data partitions, training tokens,
optimizer and schedule fixed within each matched comparison. The original
fixed-teacher reference in H differs in normalization; use `teacher_power_fixed_c150_p075`
as the matched control for learned-teacher comparisons.

Each E–H row explicitly pins both budgets in the manifest, overriding the
launcher's `COMPUTE_BUDGET` and `PARAMETER_BUDGET` fallbacks. Those fallbacks and
the A–C definitions are retained. Edit `comparison_matrix.json` to change a
row's budgets, keeping its top-level values and `overrides` consistent, then
run `python experiment_config.py readme` to regenerate the tables.

All E–H run names follow `<variant>_cNNN_pNNN`, where `NNN` is the
budget ratio multiplied by 100. Primary runs end in `_c150_p075`; additional
checks end in `_c100_p075` or `_c225_p075`. For example,
`dmu_eta1_c150_p075` and `dmu_eta1_c225_p075` identify the
primary and stress settings. The common-envelope power control is
`teacher_power_fixed_c150_p075`. The separate original-normalization reference
run has been removed. Every Run cell in E–H is an actual manifest identifier
usable with `EXPERIMENT_FILTER`.

The launcher appends `_seed<seed>` to these names for training directories and
evaluation files. For example, seed 1234 produces
`dmu_eta1_c150_p075_seed1234`. Primary run names have changed, so old
unsuffixed output directories are not automatically discovered or migrated.
Use a fresh output root; explicit resume remains available with a compatible
checkpoint and the same saved settings.

For example, review all 35 teacher runs or only the three stress checks:

```bash
DRY_RUN=1 EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
OUTPUT_ROOT=./teacher_budget_checks bash run_all_experiments.sh

DRY_RUN=1 EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*_c225_p075' \
OUTPUT_ROOT=./teacher_budget_checks bash run_all_experiments.sh
```

### A. Literature baselines

Three **target** categories compare literature methods with T-BOLT. These are initial
calibration candidates, not established equal-cost results. All ratios use the
same full Dense backbone as reference, with the definitions below.

<!-- manifest:categories:start -->
| Category | Compute target / Dense | Logical active decoder-parameter target | Candidates |
| --- | ---: | ---: | --- |
| `c075_p050` | 0.75 | 0.50 | T-BOLT, MoR, ANIRA, BUDDY, T-LoopFormer, X-MoD |
| `c100_p075` | 1.00 | 0.75 | T-BOLT, MoR, ANIRA, BUDDY, T-LoopFormer, X-MoD |
| `c150_p100` | 1.50 | 1.00 | T-BOLT, MoR, ANIRA, PonderLM-3, BUDDY, T-LoopFormer, X-MoD |
<!-- manifest:categories:end -->

Calibration terminology is **compute target** throughout: the CLI uses
`--comparison-compute-target`, saved model configs use
`comparison_compute_target`, and category matrices/report columns use
`compute_target`. Earlier checkpoint, result and matrix target keys are translated
when read. Measured FLOP counters retain their descriptive names; this terminology
change does not alter resource calculations or target values.

`baseline_dense_reference` runs once per seed and supplies the shared cost
reference. It is not relabeled as a 50%/75% active-parameter model. The current
PonderLM-3 port visits the full decoder for each token, so the two lower-active-
parameter categories explicitly mark it unavailable. Further pruning would be
an additional method adaptation and is not silently introduced here.

Each category includes `compare_tbolt_<category>` and `port_<method>_<category>`,
including the MoR runs `port_mor_<category>`.
There are 6 + 6 + 7 candidates plus one Dense reference: **20 runs**.
Sections B–C and E–G contain **38 T-BOLT ablation/sweep configurations**.
Section H contains **35 teacher-cost ablations/sweeps**, giving **73** in total.

| Method | Low / middle / high controls | What is matched and what remains to measure |
| --- | --- | --- |
| T-BOLT | K=8; projected `(C,P)` = `(0.75,0.50)`, `(1.00,0.75)`, `(1.50,1.00)` | Expected logical block moments; hard evaluation, weighted parameters and measured work can differ. |
| MoR, token choice | Depths 1/2; retained-block fraction 0.50/0.75/1.00; total boundary fraction 0/0.25/0 | Uniform-depth nominal compute matches all three targets. Original balancing loss, top-1 assignments and z-loss are unchanged; actual depth frequencies remain learned. |
| ANIRA | Depths 1/2; nearest retained-parameter fraction 0.50/0.75/1.00; fixed KL-prior compute target 0.75/1.00/1.50; regularizer 0.10/0.03/0.01 | The prior mean is chosen after resolving the actual core. Neither soft routing nor argmax evaluation must attain that mean. |
| T-LoopFormer | D=3 token-choice bins (0–2 executions); nearest retained-parameter fraction 0.50/0.75/1.00; no boundaries | Retained architecture fits the active-parameter target closely; learned skip/repeat fractions still require profiling. |
| BUDDY | Request routing; evaluation layer budget 0.50/0.75/1.00; original multi-budget training | Active-budget control: single-pass logical compute equals unique-block usage and cannot match C>P. |
| X-MoD | Training active-block fraction 0.50/0.75/1.00; capacity derived from actual dense/sparse layout | Active-budget control. Training top-k rounding and evaluation threshold drift are measured; no native recursion exists. |
| PonderLM-3 | High category only; one extra step, 2–3 sampled Jacobi refinements, penalty 0.10 | Unique decoder usage is 1; compute 1.50 remains a calibration target, not an enforced halting rate. |

These are controlled-backbone ports. The architecture and fixed prior/capacity
settings below improve the starting comparison; they do not establish exact
trained-model resource matching or reproduce each paper's published benchmark.
Use a **fresh OUTPUT_ROOT** for these changed baseline recipes. Existing completed
runs are still skipped, and earlier baseline checkpoints must use their original
bundle. T-BOLT's teacher and projection equations are unchanged by this audit.

#### Retained layers and parameter granularity

For ANIRA and T-LoopFormer, `retained_decoder_fraction` now selects the feasible
middle-prefix length with the **smallest absolute parameter-count error** from
the requested target, including mandatory prelude/coda parameters. Ties select
the smaller core. It retains at least one core block and cannot combine with
explicit `core_layers`. The target is an equality reference, not an upper cap;
nearest retention can exceed it slightly.

For the [16-layer LFM2.5-350M-Base configuration](https://huggingface.co/LiquidAI/LFM2.5-350M-Base/blob/main/config.json),
this fixes the previous systematic undershoot:

| Active target | Previous retained blocks | Nearest retained blocks | Retained decoder-parameter ratio |
| ---: | ---: | ---: | ---: |
| 0.50 | 7 | 8 | 0.503659 |
| 0.75 | 11 | 12 | 0.751830 |
| 1.00 | 16 | 16 | 1.000000 |

These counts come from the architecture's tensors, not a trained model profile.
They apply to the configured ANIRA boundaries (one prelude/one coda) and
T-LoopFormer (no boundaries). T-LoopFormer may subsequently skip the entire core
for some tokens, so retained parameters are an upper limit on its policy's
per-token unique usage. Different backbones resolve their own nearest prefix.

#### MoR token-choice comparison

MoR keeps the original linear/softmax token-choice router, weighted terminal
gating, uniform load-balancing loss 0.1, z-loss 1e-5, zero depth warmup, and two
possible core traversals. No nonuniform depth-frequency target, proportional
bias controller or post-training threshold calibration is introduced.

Write `L` for original decoder depth, `B` for prelude plus coda blocks, `M` for
retained core blocks, and `q_hat` for the observed fraction choosing two passes:

```text
Unique = (B + M) / L
Executed = (B + M * (1 + q_hat)) / L
uniform-depth nominal Executed = 1.5 * P - 0.5 * B/L
```

The manifest sets `mor_boundary_fraction = 3*P - 2*C`: 0, 0.25 and 0 in the
three categories. This chooses an architecture where **uniform** depth usage
would match compute. It does not change the original uniform balancing target.
At construction the total boundary count is split into `floor(B/2)` prelude
and the remaining coda blocks, overriding their individual counts. Both the
boundary and retained-block fractions must represent whole layers, with at
least one core block; otherwise startup rejects the configuration.

| Run | Target C | Target Unique | Prelude / core / coda at L=16 | Nominal C at q_hat=0.5 |
| --- | ---: | ---: | --- | ---: |
| `port_mor_c075_p050` | 0.75 | 0.50 | 0 / 8 / 0 | 0.75 |
| `port_mor_c100_p075` | 1.00 | 0.75 | 2 / 8 / 2 | 1.00 |
| `port_mor_c150_p100` | 1.50 | 1.00 | 0 / 16 / 0 | 1.50 |

For the middle case, one-pass and two-pass tokens execute 12 and 20 blocks;
an exact 50/50 split averages 16, with 12 unique blocks per token. The fractions
also resolve on other compatible backbone depths. Balancing only encourages
uniform usage; actual `q_hat` and compute must still be measured. Hybrid block
parameter sizes mean the logical retained-block ratio can differ from the
parameter-weighted ratio. Category metadata itself is not read by the MoR
routing algorithm; the manifest explicitly supplies these architecture options.

#### ANIRA's fixed depth prior

`anira_prior_compute_target` selects a static native KL-prior distribution
after resolving its retained architecture. For two shared depths, define
`d_bar=(C_prior*L-B)/M` and set the prior to `[2-d_bar, d_bar-1]`. This requires
`1<d_bar<2`; otherwise startup rejects it. It is mutually exclusive with
`anira_depth_prior`. When omitted, the original `prior_base` behavior remains.
The resolved prior is fixed throughout training; it neither overwrites router
initialization nor enforces a two-pass quota. Training retains ANIRA's original
KL objective and evaluation retains its chosen inference rule.

For LFM2's 8/12/16 retained blocks and two boundaries, the three priors are
`[1/3,2/3]`, `[0.6,0.4]` and `[3/7,4/7]`. Their expected logical compute equals
0.75/1.00/1.50 **if the depth distribution follows the prior**. In particular,
argmax of a distribution is not a sample from it; matching soft prior means
does not guarantee matching hard evaluation compute. Dense masked passes can
also cost more than logical visits. Report both quantities.

#### Single-pass controls and T-LoopFormer feasibility

BUDDY and X-MoD have `Executed=Unique` in logical block accounting. All three
categories require C>P, so their complete logical target pair is unattainable
without adding a different model mechanism. They remain labeled
`active_budget_control`; they are not presented as dual-budget matches.

For X-MoD let `D` and `S` be the actual numbers of dense and sparse layers.
The new `xmod_training_active_fraction=P` resolves native training capacity as
`alpha=(P*L-D)/S`, overriding `capacity`. On the 16-layer default layout,
D=7 and S=9, giving alpha=1/9, 5/9 and 1. The prior capacities 0.25 and 0.625
instead implied logical ratios 0.578125 and 0.7890625 before token rounding.
Targets at or below the mandatory dense floor, or above one, are rejected.
The original per-row `floor(alpha*N)` top-k remains, where N is valid token
count; rounding can undershoot P. Evaluation still uses its learned threshold,
so its achieved ratio need not equal the training target. The resolved value
is reported as `routing/xmod_training_capacity`. With the new option omitted,
`capacity` retains its original meaning. No threshold fitting is performed.

For boundary-free T-LoopFormer with retained-block fraction F, let u1 be the
fraction reaching its first core execution and u2 the fraction reaching its
second. Then `Unique=F*u1`, `Executed=F*(u1+u2)`, and `0<=u2<=u1<=1`.
At F=P and u1=1, the required u2 values are 1/2, 1/3 and 1/2. These are feasible
points, not configured quotas. The source token-choice rule remains unchanged;
its native options must be calibrated and the achieved point reported. A
three-bin router does not imply an average of 1.5 executions.

PonderLM-3 remains excluded from the two reduced-active categories because it
visits the full decoder. Its high-category halting settings permit varying
extra computation but do not guarantee a measured compute ratio of 1.50.

```bash
EXPERIMENT_SUITE=baselines RESOURCE_PROFILE_FILE=/data/resource_verification.jsonl \
OUTPUT_ROOT=./baseline_budget_audit SKIP_EXISTING=1 AUTO_RESUME=1 \
bash run_all_experiments.sh
python depth_cli.py summarize ./baseline_budget_audit
```

The summary now audits logical executed/unique usage for **every** category
method and reports `comparison_role` and `logical_pair_feasible` separately
from measured-matrix-work matching. The feasibility field checks the necessary
single-pass equality for BUDDY/X-MoD; it is null for methods without that check,
and does not certify parameter-weighted or measured-work matching.
The optional `--require-mor-logical-matched`
gate checks attained MoR usage without changing its router. `--require-matched`
continues to check measured estimates for all supplied category results; no
active-budget-control exemption silently turns a mismatch into a match.

#### Resource definitions and verification

- **Compute:** actual executed Linear and QK/AV matrix-operation estimates on
  identical batch-one prompts, divided by the Dense estimate. Convolution,
  DeltaNet recurrence, backward, recomputation, normalization and elementwise
  work are excluded. This is especially incomplete for LFM2.5/Qwen3.5 and must
  not be called total hardware FLOPs. All router/head matrix operations are counted.
- **Active parameters:** parameter-weighted primary-policy decoder visits,
  averaged over input tokens. A decoder's weights count once per token even if
  repeated. Embeddings, output head, routers and auxiliary trajectories are
  excluded from this fraction. Total model parameters are reported separately.
  This logical quantity is not resident memory or actual weight traffic.
- **Workload:** one last-logit prediction for each full prefix, no persistent KV
  cache, batch size one for every method. This avoids comparing T-BOLT's many-prefix
  validation scorer with a Dense single-chunk scorer. It is an inference-work
  comparison; equal training tokens do not imply equal training FLOPs.

The T-BOLT implementation evaluates dense recursion candidates during training and
uses dense layer calls up to the largest selected depth during evaluation.
Therefore matching its projected logical targets does **not** guarantee matching
executed compute or physical active-parameter work. Some categories may be
unattainable with current implementations; do not assign an unmatched result to
a matched-cost table. Total-FLOP/physical-memory matching requires additional
profiling and, for efficient T-BOLT execution, implementation work.

Create a disjoint calibration JSONL file, one text string, `{"text":"..."}` or
`{"input_ids":[...]}` per line. Use the same tokenizer and prompts for all methods;
do not tune on the final benchmark set. The report records file and token hashes.

```bash
# Review one category (6 candidates plus the shared Dense reference).
EXPERIMENT_SUITE=baselines COMPARISON_CATEGORIES=c075_p050 DRY_RUN=1 \
  bash run_all_experiments.sh

# Train/evaluate the three groups and profile their achieved resource usage.
EXPERIMENT_SUITE=baselines MAX_STEPS=10000 BASELINE_MAX_STEPS=10000 \
  RESOURCE_PROFILE_FILE=/data/calibration.jsonl RESOURCE_PROFILE_MAX_LENGTH=256 \
  RESOURCE_PROFILE_SAMPLES=32 OUTPUT_ROOT=./resource_groups_calibrated \
  bash run_all_experiments.sh

python depth_cli.py summarize ./resource_groups_calibrated
# Optional gate: nonzero exit if expected candidates are missing or unmatched.
python depth_cli.py summarize ./resource_groups_calibrated --require-matched
```

Without `RESOURCE_PROFILE_FILE`, runs remain explicitly **unprofiled**. With it,
`depth_cli.py summarize` normalizes against a compatible Dense profile and checks
both targets within **5% relative tolerance** (editable per category or via
`--relative-tolerance`). Statuses distinguish `matched_estimates`,
`within_caps_not_matched`, `unmatched_estimates`, and missing/incompatible profiles.
Being below both upper limits does not mean equality matching. No status certifies
total FLOPs. The report also checks training-token equality against Dense.

Calibration workflow: train pilot candidates with the same token allowance,
profile on disjoint prompts, adjust the native controls and T-BOLT logical targets,
then rerun with fresh names/output paths. Select only candidates that satisfy both
resource targets; report deviations or unavailable methods otherwise. Recheck
costs on final checkpoints because routing changes during training. BUDDY/X-MoD
may underuse the high-compute allowance, and increasing training steps is not a
substitute for matching inference compute.

<!-- manifest:ablations:start -->
### B. K=8 compute/active-parameter budget sweep

Runs are ordered by ascending compute target, then ascending active-parameter target. All use K=8 and learnable ReZero stabilization. These are expected logical resource targets, not measured training-FLOP budgets.

These runs use the default saturating-initialized KAN with bilevel AdamW updates at LR=1e-6, every 100 real optimizer updates after a 100-update warmup, common affine bounds [-280,196], and TGR weight 9.843426883308716.

| Run | K | Overrides to shared settings |
| --- | ---: | --- |
| `budget_c050_p050` | 8 | `compute_budget_ratio=0.5`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c075_p050` | 8 | `compute_budget_ratio=0.75`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c075_p075` | 8 | `compute_budget_ratio=0.75`; `parameter_budget_ratio=0.75`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c100_p050` | 8 | `compute_budget_ratio=1.0`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c100_p075` | 8 | `compute_budget_ratio=1.0`; `parameter_budget_ratio=0.75`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c100_p100` | 8 | `compute_budget_ratio=1.0`; `parameter_budget_ratio=1.0`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c125_p050` | 8 | `compute_budget_ratio=1.25`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c125_p075` | 8 | `compute_budget_ratio=1.25`; `parameter_budget_ratio=0.75`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c125_p100` | 8 | `compute_budget_ratio=1.25`; `parameter_budget_ratio=1.0`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c150_p075` | 8 | `compute_budget_ratio=1.5`; `parameter_budget_ratio=0.75`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c150_p100` | 8 | `compute_budget_ratio=1.5`; `parameter_budget_ratio=1.0`; `recursive_residual_scaling=learnable_rezero` |
| `budget_c175_p100` | 8 | `compute_budget_ratio=1.75`; `parameter_budget_ratio=1.0`; `recursive_residual_scaling=learnable_rezero` |

### C. Recursion-depth scaling

All depth settings use the saturating-initialized bilevel KAN with the shared learning rate, cadence, normalization and TGR weight. The execute-once initialization probability is K-invariant. At K=1 the KAN fits and learns skip/once costs; its repeat-shape regularizer is exactly zero because no repeat actions exist. The K=1 budget is (0.75,0.75), while K=2/4/8 use (0.75,0.50), so this is not an active-parameter-matched comparison to K=1.

| Run | K | Overrides to shared settings |
| --- | ---: | --- |
| `depth_k1` | 1 | `compute_budget_ratio=0.75`; `parameter_budget_ratio=0.75`; `recursive_residual_scaling=learnable_rezero` |
| `depth_k2` | 2 | `compute_budget_ratio=0.75`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |
| `depth_k4` | 4 | `compute_budget_ratio=0.75`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |
| `depth_k8` | 8 | `compute_budget_ratio=0.75`; `parameter_budget_ratio=0.5`; `recursive_residual_scaling=learnable_rezero` |

### E. Saturating-prior rate sweep at K=8

Vary eta in the saturating KAN initialization C(s,k)=-20*s*(1-exp(-eta*(k-1))) for k>=2; skip starts at s and once at zero. Eta=0 initializes zero repeat reward, and larger eta reaches saturation faster. The fitted KAN then learns all action costs with the common bilevel recipe; eta is an initialization coefficient, not a subsequently learned scalar or a power-law decay exponent. Four primary runs use compute=1.50 and active-parameter=0.75; four stress runs use compute=2.25 and active-parameter=0.75. Existing dmu_eta run names identify these initialization-rate values. All use K=8.

| Run | K | Compute | Active parameters | Other overrides to shared settings |
| --- | ---: | ---: | ---: | --- |
| `dmu_eta0_c150_p075` | 8 | 1.50 | 0.75 | `marginal_utility_decay_exponent=0.0` |
| `dmu_eta05_c150_p075` | 8 | 1.50 | 0.75 | `marginal_utility_decay_exponent=0.5` |
| `dmu_eta1_c150_p075` | 8 | 1.50 | 0.75 | `marginal_utility_decay_exponent=1.0` |
| `dmu_eta2_c150_p075` | 8 | 1.50 | 0.75 | `marginal_utility_decay_exponent=2.0` |
| `dmu_eta0_c225_p075` | 8 | 2.25 | 0.75 | `marginal_utility_decay_exponent=0.0` |
| `dmu_eta05_c225_p075` | 8 | 2.25 | 0.75 | `marginal_utility_decay_exponent=0.5` |
| `dmu_eta1_c225_p075` | 8 | 2.25 | 0.75 | `marginal_utility_decay_exponent=1.0` |
| `dmu_eta2_c225_p075` | 8 | 2.25 | 0.75 | `marginal_utility_decay_exponent=2.0` |

### F. Objective ablations

Disable one objective component at a time against the full saturating-initialized bilevel KAN model at the same budget. The full model, no-TGR control and no-survival-consistency ablation run at compute=1.50 and active-parameter=0.75, then at compute=1.00 and active-parameter=0.75. All use K=8. No-TGR sets weight zero and keeps the same fitted KAN frozen solely for unweighted diagnostics; it has no teacher optimizer or tuning loader, while retaining the same training-data partition. The two no-repeat-penalty rows are removed because the saturating KAN contains no explicit kappa term and those rows would duplicate the full model. The second budget matches Dense logical block-execution compute, not measured FLOPs or wall time.

| Run | K | Compute | Active parameters | Other overrides to shared settings |
| --- | ---: | ---: | ---: | --- |
| `ablation_full_c150_p075` | 8 | 1.50 | 0.75 | Shared defaults |
| `ablation_no_tgr_c150_p075` | 8 | 1.50 | 0.75 | `teacher_routing_weight=0.0`; `teacher_update=fixed` |
| `ablation_no_survival_consistency_c150_p075` | 8 | 1.50 | 0.75 | `survival_consistency_weight=0` |
| `ablation_full_c100_p075` | 8 | 1.00 | 0.75 | Shared defaults |
| `ablation_no_tgr_c100_p075` | 8 | 1.00 | 0.75 | `teacher_routing_weight=0.0`; `teacher_update=fixed` |
| `ablation_no_survival_consistency_c100_p075` | 8 | 1.00 | 0.75 | `survival_consistency_weight=0` |

### G. Entropy sweep at K=8

Vary the entropy loss weight while preserving the remaining shared settings. Four primary runs use compute=1.50 and active-parameter=0.75; four matched checks use compute=1.00 and active-parameter=0.75. All use K=8.

These runs use the default saturating-initialized KAN with bilevel AdamW updates at LR=1e-6, every 100 real optimizer updates after a 100-update warmup, common affine bounds [-280,196], and TGR weight 9.843426883308716.

| Run | K | Compute | Active parameters | Other overrides to shared settings |
| --- | ---: | ---: | ---: | --- |
| `entropy_w0_c150_p075` | 8 | 1.50 | 0.75 | `entropy_weight=0.0` |
| `entropy_w0001_c150_p075` | 8 | 1.50 | 0.75 | `entropy_weight=0.001` |
| `entropy_w001_c150_p075` | 8 | 1.50 | 0.75 | `entropy_weight=0.01` |
| `entropy_w005_c150_p075` | 8 | 1.50 | 0.75 | `entropy_weight=0.05` |
| `entropy_w0_c100_p075` | 8 | 1.00 | 0.75 | `entropy_weight=0.0` |
| `entropy_w0001_c100_p075` | 8 | 1.00 | 0.75 | `entropy_weight=0.001` |
| `entropy_w001_c100_p075` | 8 | 1.00 | 0.75 | `entropy_weight=0.01` |
| `entropy_w005_c100_p075` | 8 | 1.00 | 0.75 | `entropy_weight=0.05` |

### H. Teacher-cost equations, learning and hyperparameter sweeps at K=8

The 29 primary runs use compute=1.50 and active-parameter=0.75. Six additional-budget runs compare frozen, no-TGR and slow-bilevel saturating KAN teachers at compute=1.00 and 2.25, keeping active-parameter=0.75. Their names are `teacher_kan_saturating_<frozen|no_tgr|bilevel>_<c100|c225>_p075`. All 35 teacher runs use K=8, fixed affine bounds [-280,196] (scale 476) and TGR weight 9.843426883308716; no-TGR controls use weight zero. Each additional-budget triplet shares the same fitted saturating prior, architecture, initialization, normalization and other loss settings. Frozen and no-TGR rows have no teacher optimizer or tuning loader; no-TGR differs from frozen only in TGR weight. Bilevel rows use teacher LR=1e-6, warmup=100 real optimizer updates and subsequent interval=100, matching the default saturating KAN. The six new run names prevent old power/no-TGR output files from being reused as these KAN cases. The three primary nonzero-weight power controls remain: common-envelope fixed, bilevel gamma/eta and the joint-loss diagnostic. Other equation families, including bounded shifted-power, are unchanged. Measured-gain ablations are reduced to the fixed-coefficient and bilevel-coefficient all-action pair. Settings in the table are relative to `teacher_power_fixed_c150_p075`. Bilevel controls use disjoint tuning documents. Include probe and meta work in comparisons; use held-out loss and paired seeds. Bounded analytical curves retain first-repeat amplitude matching to the saturating teacher; measured-gain predictors start at zero and are not amplitude-matched.

Saturating, capacity, shifted-power and mixture costs contain no kappa parameter or linear repeat penalty. This also applies to the supplied saturating plugin. The three former kappa-zero duplicates are removed; retain the standard fixed/bilevel run names. The exponential matched controls explicitly use kappa=0 to preserve the fixed exponential/saturating identity. Other power, exponential and quadratic equations retain their penalties. Measured-gain costs also omit kappa. At exact projected budgets a uniform linear repeat penalty contributes only kappa*(compute-active)/476 to TGR. Removing kappa=2 at (1.50,0.75) lowers the weighted objective by about 0.03101920236 at identical states, without changing its ideal constrained gradient. ScheduleFree+ can react to this scalar offset. Keep common bounds/TGR weight and compare LM/held-out losses.

The teacher_saturating prefix selects three runs: fixed, bilevel and fast-meta bilevel. All three select the built-in teacher_cost=saturating, which is also the source used by the saturating KAN fits. The standard bilevel interval remains 100 updates and the fast-meta interval remains ten; names, other hyperparameters, common affine bounds and TGR weight are preserved. The plugin is retained only as an optional custom-equation example and is not selected by any manifest row. It inherits the built-in costs/parameters and overrides only its tighter finite-depth bounds. Existing plugin checkpoints keep a different equation identity and are not automatically converted. Use a fresh OUTPUT_ROOT for these changed equations; existing final.pt files would otherwise be skipped by SKIP_EXISTING. Checkpoint equation provenance is enforced for every T-BOLT teacher, so incompatible saved teachers cannot silently resume under a changed equation.

At the primary budget, KAN comparison triplets reuse the existing analytical fixed controls (`teacher_saturating_fixed_c150_p075`, `teacher_mixture_fixed_c150_p075`, `teacher_shifted_power_fixed_c150_p075`, `teacher_power_fixed_c150_p075`) and include `teacher_kan_<source>_frozen_c150_p075` and `teacher_kan_<source>_bilevel_c150_p075` for each source. These eight primary KAN runs compare four analytical priors with identical fitted/frozen and fitted/learned initial states. The six additional-budget saturating KAN rows bring `EXPERIMENT_FILTER='teacher_kan_*'` to 14 runs, including two zero-TGR controls; `teacher_kan_saturating_*` selects eight. Use `teacher_kan_*_c150_p075` for the original eight primary KAN cases. Source coefficients are fixed and used only to fit the complete initial action-cost function, including skip and once. Scaling-law sources have no kappa; the power source retains its analytical reference coefficients in the fitted initial function, but the KAN has no explicit penalty term. All KAN action costs can subsequently adapt. Mixture and shifted-power fits retain amplitude matching. Bilevel KANs use LR=1e-6 and warmup=100 real optimizer updates. Every saturating bilevel KAN uses interval=100; power, mixture and shifted-power KAN ablations retain interval=10. Report this cadence difference when comparing priors; use equal intervals for an isolated prior comparison. Frozen/no-TGR KANs have no teacher optimizer or tuning loader. Full fitting, regularization, checkpoint and validation details appear in the KAN teacher subsection above.

The measured-gain subset retains exactly `teacher_measured_gain_fixed_c150_p075` and `teacher_measured_gain_bilevel_c150_p075`. Both use teacher_options={"actions":"all"}, initial temperature=1, four probe pairs per event and the existing predictor-fit interval of ten real optimizer updates. The fixed row still learns its predictor from detached training-prefix probes; the bilevel row additionally tunes gamma and temperature on disjoint tuning data. Both omit kappa and retain their existing coefficients, budgets, normalization, TGR weight, probe settings and schedules. Temperature-0.1, interval-100, eight-probe and both repeat-only rows are removed from the default matrix. Those CLI capabilities remain available for custom experiments. All-action probes alternate skip and repeat; repeat depths cycle through shuffled permutations, with state saved across events/checkpoints. Compare held-out LM loss and report probe/meta work and wall time. The reduced matrix is an experimental scope change, not a claim of statistically established superiority.

The default teacher is `teacher_kan_saturating_bilevel`: the named `teacher_kan_saturating_bilevel_c150_p075` run uses its full K=8, compute=1.50, active-parameter=0.75 recipe. Other rows explicitly declare their equation/update settings and do not inherit a different teacher when CLI defaults change.

| Run | Compute | Active parameters | Equation | Update | Learned coefficients | Other settings |
| --- | ---: | ---: | --- | --- | --- | --- |
| `teacher_power_fixed_c150_p075` | 1.50 | 0.75 | power | fixed | none | Common teacher settings |
| `teacher_kan_power_frozen_c150_p075` | 1.50 | 0.75 | KAN (power) | frozen | none | teacher_meta_interval=10; teacher_lr=1e-06; teacher_options={'source': 'power', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_power_bilevel_c150_p075` | 1.50 | 0.75 | KAN (power) | bilevel | KAN weights | teacher_meta_interval=10; teacher_lr=1e-06; teacher_options={'source': 'power', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_no_tgr_c150_p075` | 1.50 | 0.75 | power | fixed | none | teacher_routing_weight=0.0 |
| `teacher_power_bilevel_c150_p075` | 1.50 | 0.75 | power | bilevel | gamma,eta | Common teacher settings |
| `teacher_power_joint_c150_p075` | 1.50 | 0.75 | power | joint | gamma,eta | Common teacher settings |
| `teacher_exponential_fixed_c150_p075` | 1.50 | 0.75 | exponential | fixed | none | Common teacher settings |
| `teacher_exponential_bilevel_c150_p075` | 1.50 | 0.75 | exponential | bilevel | gamma,eta | Common teacher settings |
| `teacher_quadratic_fixed_c150_p075` | 1.50 | 0.75 | quadratic | fixed | none | Common teacher settings |
| `teacher_quadratic_bilevel_c150_p075` | 1.50 | 0.75 | quadratic | bilevel | kappa,gamma,eta | Common teacher settings |
| `teacher_saturating_fixed_c150_p075` | 1.50 | 0.75 | saturating | fixed | none | Common teacher settings |
| `teacher_kan_saturating_frozen_c150_p075` | 1.50 | 0.75 | KAN (saturating) | frozen | none | teacher_meta_interval=10; teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_saturating_bilevel_c150_p075` | 1.50 | 0.75 | KAN (saturating) | bilevel | KAN weights | teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_saturating_bilevel_c150_p075` | 1.50 | 0.75 | saturating | bilevel | gamma,eta | Common teacher settings |
| `teacher_kan_saturating_frozen_c100_p075` | 1.00 | 0.75 | KAN (saturating) | frozen | none | teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_saturating_no_tgr_c100_p075` | 1.00 | 0.75 | KAN (saturating) | frozen | none | teacher_routing_weight=0.0; teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_saturating_bilevel_c100_p075` | 1.00 | 0.75 | KAN (saturating) | bilevel | KAN weights | teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_saturating_frozen_c225_p075` | 2.25 | 0.75 | KAN (saturating) | frozen | none | teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_saturating_no_tgr_c225_p075` | 2.25 | 0.75 | KAN (saturating) | frozen | none | teacher_routing_weight=0.0; teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_saturating_bilevel_c225_p075` | 2.25 | 0.75 | KAN (saturating) | bilevel | KAN weights | teacher_lr=1e-06; teacher_options={'source': 'saturating', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_exponential_matched_fixed_c150_p075` | 1.50 | 0.75 | exponential | fixed | none | teacher_initial={'gamma': 34.3656365691809, 'kappa': 0.0} |
| `teacher_exponential_matched_bilevel_c150_p075` | 1.50 | 0.75 | exponential | bilevel | gamma,eta | teacher_meta_interval=10; teacher_initial={'gamma': 34.3656365691809, 'kappa': 0.0} |
| `teacher_saturating_fastmeta_c150_p075` | 1.50 | 0.75 | saturating | bilevel | gamma,eta | teacher_meta_interval=10 |
| `teacher_capacity_fixed_c150_p075` | 1.50 | 0.75 | capacity | fixed | none | teacher_initial={'gamma': 16.321205588285576, 'capacity': 1.0, 'alpha': 1.0, 'tau': 1.0} |
| `teacher_shifted_power_fixed_c150_p075` | 1.50 | 0.75 | shifted_power | fixed | none | teacher_initial={'gamma': 25.284822353142307, 'beta': 1.0, 'tau': 1.0} |
| `teacher_kan_shifted_power_frozen_c150_p075` | 1.50 | 0.75 | KAN (shifted_power) | frozen | none | teacher_meta_interval=10; teacher_lr=1e-06; teacher_initial={'gamma': 25.284822353142307, 'beta': 1.0, 'tau': 1.0}; teacher_options={'source': 'shifted_power', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_shifted_power_bilevel_c150_p075` | 1.50 | 0.75 | KAN (shifted_power) | bilevel | KAN weights | teacher_meta_interval=10; teacher_lr=1e-06; teacher_initial={'gamma': 25.284822353142307, 'beta': 1.0, 'tau': 1.0}; teacher_options={'source': 'shifted_power', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_capacity_bilevel_c150_p075` | 1.50 | 0.75 | capacity | bilevel | gamma,tau | teacher_meta_interval=10; teacher_initial={'gamma': 16.321205588285576, 'capacity': 1.0, 'alpha': 1.0, 'tau': 1.0} |
| `teacher_shifted_power_bilevel_c150_p075` | 1.50 | 0.75 | shifted_power | bilevel | gamma,tau | teacher_meta_interval=10; teacher_initial={'gamma': 25.284822353142307, 'beta': 1.0, 'tau': 1.0} |
| `teacher_mixture_fixed_c150_p075` | 1.50 | 0.75 | mixture | fixed | none | teacher_initial={'gamma': 22.988865067004667, 'weight': 0.8, 'tau_fast': 1.0, 'tau_gap': 3.0} |
| `teacher_kan_mixture_frozen_c150_p075` | 1.50 | 0.75 | KAN (mixture) | frozen | none | teacher_meta_interval=10; teacher_lr=1e-06; teacher_initial={'gamma': 22.988865067004667, 'weight': 0.8, 'tau_fast': 1.0, 'tau_gap': 3.0}; teacher_options={'source': 'mixture', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_kan_mixture_bilevel_c150_p075` | 1.50 | 0.75 | KAN (mixture) | bilevel | KAN weights | teacher_meta_interval=10; teacher_lr=1e-06; teacher_initial={'gamma': 22.988865067004667, 'weight': 0.8, 'tau_fast': 1.0, 'tau_gap': 3.0}; teacher_options={'source': 'mixture', 'width': 4, 'grid_intervals': 8, 'anchor_points': 17, 'anchor_weight': 1.0, 'shape_weight': 0.1, 'fit_tolerance': 1e-06, 'cost_bounds': [-280.0, 196.0]} |
| `teacher_mixture_bilevel_c150_p075` | 1.50 | 0.75 | mixture | bilevel | gamma,weight | teacher_meta_interval=10; teacher_initial={'gamma': 22.988865067004667, 'weight': 0.8, 'tau_fast': 1.0, 'tau_gap': 3.0} |
| `teacher_measured_gain_fixed_c150_p075` | 1.50 | 0.75 | measured_gain | fixed + probe fit | predictor only | teacher_initial={'temperature': 1.0}; teacher_options={'actions': 'all'} |
| `teacher_measured_gain_bilevel_c150_p075` | 1.50 | 0.75 | measured_gain | bilevel + probe fit | gamma,temperature; predictor | teacher_meta_interval=10; teacher_initial={'temperature': 1.0}; teacher_options={'actions': 'all'} |
<!-- manifest:ablations:end -->

## 7. Dry-run the entire matrix

Before launching expensive jobs:

```bash
DRY_RUN=1 \
RUN_EVAL=0 \
SEEDS=1234 \
MAX_STEPS=10 \
WANDB_MODE=disabled \
bash run_all_experiments.sh
```

This prints every command without executing training.

## 8. Training-only or evaluation-only

Training only:

```bash
RUN_TRAIN=1 RUN_EVAL=0 bash run_all_experiments.sh
```

Evaluation only, using existing `final.pt` checkpoints:

```bash
RUN_TRAIN=0 RUN_EVAL=1 bash run_all_experiments.sh
```

The combined suite defaults to `paper_experiments_all`; the original `tbolt` suite
retains `paper_experiments_k8`, and `baselines` uses `paper_experiments_baselines`.
Set `OUTPUT_ROOT` explicitly to reuse the appropriate existing runs. Use a fresh
root after changing model, data, native baseline controls or training settings;
file existence alone does not establish that an old run matches a new experiment.

## 9. Resume behavior

All optimizer and schedule implementations remain in `depth_cli.py`.
Ordinary AdamW/AdamC/Muon and linear/WSD state formats and signatures are
unchanged. Moving source files alone does not require a reset; the subsequent
switch to paper-based ScheduleFree+ **does** require
`--reset-optimizer-on-resume` for checkpoints from any earlier ScheduleFree+
implementation. This uses exported x and preserves data/RNG and teacher state.
Current guarded/uncapped ScheduleFree+ checkpoints support normal continuation with
the same algorithm, ownership and dtype. Component-schedule checkpoints also
require the same active assignments and policy grouping. Global-only checkpoints
retain their existing format when the component map is empty. The compatibility
rules below apply.

By default:

```text
SKIP_EXISTING=1
AUTO_RESUME=1
```

For every selected run and seed, a nonempty `final.pt` skips training when
`SKIP_EXISTING=1`. If `final.pt` is missing or empty and `AUTO_RESUME=1`,
the launcher finds the numerically latest nonempty `checkpoint-<step>.pt`
and passes it to
`--resume-from-checkpoint`. The Python trainer restores the model, optimizer,
global step, and each rank's data/RNG state, then continues until the selected `MAX_STEPS` or `BASELINE_MAX_STEPS` limit.
Resume always restores the saved data/RNG state. If no intermediate checkpoint exists,
the run starts with the selected `INITIALIZATION` (pretrained by default).

Checkpoint selection uses decimal step numbers, including zero-padded names,
and ignores temporary saves, directories, nonnumeric names and empty files.
The trainer still validates checkpoint contents and compatibility; an invalid
nonempty checkpoint fails explicitly rather than silently restarting training.

| Existing state | `SKIP_EXISTING` | `AUTO_RESUME` | Training action |
| --- | --- | --- | --- |
| Nonempty `final.pt` | 1 | Either | Skip training; evaluate only if needed |
| Nonempty `final.pt` | 0 | Either | Start a fresh run |
| No nonempty final; nonempty step checkpoint | Either | 1 | Resume the highest numbered checkpoint |
| No nonempty final; nonempty step checkpoint | Either | 0 | Start a fresh run |
| No nonempty final or step checkpoint | Either | Either | Start a fresh run |

These decisions are identical for `all`, `tbolt` and `baselines`, and for exact
or glob `EXPERIMENT_FILTER` selections. Filtering is applied before checking
pending work. Completed subsets need no teacher tuning loader, model-download
preflight or model self-test. Backend training restrictions apply to pending
training jobs. Empty selections fail before any model work.

Use the same existing output root, model and seeds when resuming or switching
suite/filter selections. The suite-specific default roots are different;
switching suites alone does not search another suite's directory. For example,
replace `./paper_runs` with the root containing your existing runs:

```bash
OUTPUT_ROOT=./paper_runs SKIP_EXISTING=1 AUTO_RESUME=1 \
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' \
bash run_all_experiments.sh

OUTPUT_ROOT=./paper_runs SKIP_EXISTING=1 AUTO_RESUME=1 \
EXPERIMENT_SUITE=baselines EXPERIMENT_FILTER='*' \
bash run_all_experiments.sh
```

`EXPERIMENT_FILTER` matches the manifest name before `_seed<seed>` is added;
quote glob patterns. The launcher logs the exact training directory it checks.
Budget-qualified run names from section 6 determine checkpoint paths; old
unsuffixed directories are not implicitly renamed or searched.

BUDDY reuses an existing per-seed Taylor prior when skipping/resuming instead
of recalibrating and changing its checkpoint provenance. A resumed BUDDY run
requires its original prior: restore the generated prior under `TRAIN_ROOT`
or supply the original artifact with `BUDDY_PRIOR_FILE` if it is missing.
The model validates the prior and saved configuration during loading.

To switch, for example, from Muon/AdamW to AdamW at a saved native checkpoint,
retain the original model/method/data arguments and add:

```bash
--resume-from-checkpoint /path/to/checkpoint-2000.pt \
--reset-optimizer-on-resume --optimizer adamw \
--backbone-lr 1e-5 --router-lr 1e-4 --recursive-residual-lr 5e-4
```

The same option permits switching back to `--optimizer muon_adamw` on a
PyTorch build that supplies Muon, or restarting the same optimizer with fresh
moments and new hyperparameters. Router, backbone and ReZero optimizer states
are all reset. Keep `--max-steps` above the saved step; the data stream and step
counter continue, but this is intentionally a new optimization trajectory.
Without the reset flag, saved learning rates and other optimizer settings win;
an incompatible optimizer selection is rejected with an actionable error.

For an interrupted shell run in its existing output root:

```bash
OPTIMIZER=adamw RESET_OPTIMIZER_ON_RESUME=1 AUTO_RESUME=1 \
  bash run_all_experiments.sh
```

The shell adds the reset flag only when it actually resumes a checkpoint;
fresh runs use the selected optimizer normally. Keep this environment override
enabled only when a fresh optimizer is intended: every later resume with it
enabled resets moments again. Completed runs still follow `SKIP_EXISTING`.

Optimizer reset/switching supports native stages 0/1, including native DDP.
It does not enable cross-backend checkpoint conversion. DeepSpeed stages 2/3
remain AdamW-only and reject the reset flag before model/data loading; their
ordinary resume behavior is unchanged. All existing model, data, batch-size,
accumulation, rank-layout and device-type compatibility requirements still apply.

The launcher schedules periodic checkpoints at absolute multiples of 10,000
microsteps by default (`SAVE_EVERY=10000`). Override this with, for example,
`SAVE_EVERY=2000 bash run_all_experiments.sh`. Each save waits for the first
completed gradient-accumulation boundary at or after its scheduled microstep.
The filename and the checkpoint's `step` always record the **actual completed
microstep**, not the requested milestone or the optimizer-update count.

For example, with `SAVE_EVERY=4096`, a window ending at 4097 produces
`checkpoint-4097.pt` with `step=4097`, `scheduled_microstep=4096`, and
`delay_microsteps=1`. Its loss/routing metrics are logged at `step=4097` as well,
even when that step is outside `LOG_EVERY`. The next milestone remains 8192;
the one-step delay does not shift it to 8193. The same rule applies after resume
from an off-grid checkpoint. If one long window crosses several milestones, one
save at its end covers them. `SAVE_EVERY=0` disables periodic saves; `final.pt`
is still written at `MAX_STEPS`.

Periodic save messages and `extra.checkpoint_clock` identify the scheduled and
actual microsteps, delay, and completed optimizer updates. Accumulation windows
and optimizer/LR clocks are not shortened or advanced just to hit a save
milestone. `AUTO_RESUME` still selects the numerically latest checkpoint. An
existing checkpoint with `step=4097` resumes at microstep 4098; do not rename it
or change its stored step to 4096.

Checkpoint loading supports the current format only. Model configuration fields,
optimizer signatures and parameter names, ScheduleFree+ precision/options,
accumulation counters, and teacher provenance must be explicit when applicable.
`--reset-optimizer-on-resume` intentionally skips optimizer/schedule state; it
does not repair an incomplete model configuration, missing teacher provenance or
missing training counters. Files already containing the complete current format
remain usable, regardless of when they were created.

Each new periodic checkpoint and `final.pt` records the following for **every rank**:

- Each source's epoch and raw-row cursor within that rank's shard, including
  skipped empty/invalid rows.
- Each source's unconsumed token packing buffer, including remaining complete
  sequences from a long document, and its epoch progress flag.
- The independent dataset-mixing RNG state and emitted sequence count.
- Python, NumPy (when installed), PyTorch CPU, and the rank's CUDA/Ascend NPU
  RNG state, as applicable.

State is captured after a completed optimizer update, when all consumed
microbatches have been applied and there are no pending gradients. On resume,
each rank restores its own cursor and buffers before creating the DataLoader
iterator. Mixing continues with the next source choice, and the next batch has
the same token sequences as an uninterrupted stream. A crash after the selected
checkpoint replays work since that checkpoint, as expected. Incomplete token
tails at source epoch boundaries are still discarded, matching previous behavior.

This works for local Parquet, cache-first Hugging Face streams, and prepared
Arrow datasets, with native training/ZeRO-1 and DeepSpeed ZeRO-2/3. Cache flags
retain their existing behavior. The current cursor implementation reopens each
source and reads/discards already consumed **raw rows** in the current epoch;
it does not tokenize or train on those rows again. Seeking a long streaming
source may therefore take time and read cached files. Packing buffers are
drained before any new row is tokenized.

Exact continuation requires unchanged dataset specs/order/weights, tokenizer,
sequence length, seed, cache mode, per-rank batch size, accumulation setting,
world size/rank assignment and device type. Configuration mismatches are rejected.
Source fingerprints, loader type/shard count and ordered shard metadata are also
checked when each source reopens. Local file size/mtime changes are rejected;
these metadata checks are not full content hashes. Keep data files and remote
revisions unchanged, preserve the cache manifests, and use the same software
versions. Arbitrary custom/randomized tokenizers or nondeterministic data sources
are outside this guarantee. Training uses `num_workers=0` with no DataLoader
batch prefetch; optional shard-download threads never advance the row cursor.
Additional DataLoader workers and concurrent iterators for the same packed
dataset are rejected. The model RNG
is restored after startup, but numerical bitwise equivalence still depends on
backend kernels, software, and unchanged training settings. Extending a run that
already flushed a final partial accumulation window can change subsequent
optimizer grouping compared with a run that had the longer limit from the start.

Checkpoints must contain the current model configuration and complete per-rank
data/RNG state. Missing state or mismatched settings raise an error.

For checkpoints created by this version, continue using the ordinary resume flag
or the shell's existing `AUTO_RESUME=1`; no extra flag is needed. All ranks
participate in state collection. Native `.pt` files are published atomically.
DeepSpeed includes the rank states in both the resume marker and engine client
state; its model/optimizer shard directory is still required. Data-state size
scales with the number of ranks and retained packing buffers, not total rows read.

To disable automatic checkpoint resumption:

```bash
AUTO_RESUME=0 bash run_all_experiments.sh
```

To force fresh initialization for all selected runs, including interrupted runs:

```bash
SKIP_EXISTING=0 AUTO_RESUME=0 bash run_all_experiments.sh
```

When `SKIP_EXISTING=0`, a completed `final.pt` is intentionally rerun with the
selected initialization rather than resumed. To extend an interrupted run, keep
`SKIP_EXISTING=1`, ensure the applicable step limit is larger than the saved checkpoint step,
and rerun the launcher. `SKIP_EXISTING=0 AUTO_RESUME=1` still resumes an
interrupted run that has no nonempty final checkpoint. Increasing `MAX_STEPS`
does not override a completed run's skip; continuing a completed checkpoint
requires an explicit CLI resume from that `final.pt`.

### Automatic restart after the reported Python shutdown abort

The launcher automatically restarts itself when a **training** process exits
with status 134 (or torchrun status 1 when `NUM_DEVICES>1`) and its captured output contains both
`Fatal Python error: PyGILState_Release:` and
`Python runtime state: finalizing`. Recovery additionally requires the current
process to have logged saving this experiment's `final.pt`, and that checkpoint
must exist and be nonempty. Output remains visible while training runs.

The restarted launcher uses `SKIP_EXISTING=1`, including when the original
invocation used `SKIP_EXISTING=0`. It skips saved checkpoints and current matching
result JSON files, performs any pending evaluation, and continues the experiment
matrix with the original environment settings. Each completed checkpoint allows
forward progress if the shutdown abort occurs again in a later experiment.

This is recovery from the reported interpreter abort; it does not repair the
underlying native-library shutdown problem or detect a process that hangs.
Other failures (including status 134 without the matching shutdown messages or
without the saved checkpoint) retain their exit status and stop the launcher.
Python exceptions during training and evaluation are not automatically retried.
The Python implementation retains its dataset cleanup and caching behavior.

To disable this recovery:

```bash
AUTO_RESTART_ON_PYGIL_ABORT=0 bash run_all_experiments.sh
```

### Existing evaluation results

Before skipping an existing result, the runner checks its saved model schema,
method, `scoring_mode`, resolved checkpoint path and file modification times.
The result must not predate the checkpoint, and requested validation/downstream
sections must be present. The saved named source selection must match the requested
`VALIDATION_DATASETS` (order is immaterial). Each enabled validation source must match its saved
dataset specification, requested sequence length, and scored-token cap; both
NLL and PPL must be present. A result missing the additional FineWeb section
is evaluated again. Requested resource profiles must also match the
profile input hash, length and sample count. Missing, malformed, stale or
mismatched results are evaluated again. Training performed in the current
invocation always forces evaluation of the newly saved checkpoint.

This is a filesystem freshness check, not a content hash of model weights.
Other setting changes (such as different task lists, downstream limits,
or training configuration) still require a fresh output root or
`SKIP_EXISTING=0`. Preserve checkpoint/result timestamps when copying runs;
otherwise evaluation may be repeated. Dry runs now use the same skip/resume
decisions as live runs and print only pending training/evaluation commands.

## 10. Validation NLL and perplexity

### Dataset selection and shared token caps

Use **one** `VALIDATION_DATASETS` setting for all validation sources. It is a
quoted, semicolon-separated list of named entries:

```text
name=repository::configuration::split::text_field[::parquet_dir]
```

The default selects WikiText-2 and the FineWeb source used by NanoGPT Speedrun:

```bash
VALIDATION_DATASETS='wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text;fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text'
```

Names must start with a lowercase letter and contain only lowercase letters,
digits, or underscores. Names and source specifications must be unique;
`datasets` is reserved.
Every dataset name uses `validation/<name>/nll` and
`validation/<name>/perplexity`. The defaults are `validation/wikitext/nll`,
`validation/wikitext/perplexity`, `validation/fineweb/nll`, and
`validation/fineweb/perplexity`. All sources follow the same naming rule;
no source has a special unnamed metric. Names stay attached to their sources
when the list is reordered. More named sources can be added with semicolons. Use `-`
for the default dataset configuration. The optional final field selects a
local Parquet directory. This validation format has no training mixture weight.

| Runner setting | Direct Python CLI | Meaning |
|---|---|---|
| `VALIDATION_DATASETS` | `--validation-datasets` | Same named source list for training checks, final evaluation, and cache preparation |
| `TRAIN_VALIDATION_MAX_TOKENS=4096` | `train --validation-max-tokens 4096` | Maximum scored tokens **per dataset**, per training check |
| `VALIDATION_MAX_TOKENS=100000` | `evaluate --validation-max-tokens 100000` | Maximum scored tokens **per dataset** in final evaluation |

The cap is applied independently to every selected source; it is not divided
between them. Two sources with cap 4096 score up to 8192 targets in total per
check, with NLL/PPL reported separately. A source can score fewer tokens if it
is exhausted. The training and final-evaluation caps remain independent.

To select only FineWeb, use:

```bash
VALIDATION_DATASETS='fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text' \
bash run_all_experiments.sh
```

To skip all validation sources in final evaluation or cache preparation, set
`VALIDATION_DATASETS=''` (direct CLI: `--validation-datasets ''`). During
training, disable periodic checks with `VALIDATION_EVERY=0`; enabling them with
an empty list is an error. The same defaults apply to the direct `train`,
`evaluate`, and `cache-datasets` commands.

### Optional validation during training

Set `VALIDATION_EVERY` to log held-out NLL and perplexity during training. It is
**disabled by default** (`0`). For example, to check one teacher run every 512
training microsteps, using at most 4096 scored tokens **from each dataset** each time:

```bash
EXPERIMENT_SUITE=tbolt \
EXPERIMENT_FILTER='teacher_kan_saturating_frozen_c150_p075' \
VALIDATION_EVERY=512 TRAIN_VALIDATION_MAX_TOKENS=4096 \
bash run_all_experiments.sh
```

This uses `VALIDATION_DATASETS`, `VALIDATION_SEQUENCE_LENGTH`, `SCORING_MODE`
(default `parallel`), and `EVAL_PROGRESS_INTERVAL` from the shared runner.
`TRAIN_VALIDATION_MAX_TOKENS=4096` is independent of the final checkpoint's
`VALIDATION_MAX_TOKENS=100000`. `RUN_EVAL=0` disables the separate post-training
evaluation command; enabled training-time checks still run. `CACHE_EVAL_DATASETS=1`
also enables the training CLI's `--cache-validation-datasets` switch.

The default `fineweb` entry reads
[`HuggingFaceFW/fineweb`](https://huggingface.co/datasets/HuggingFaceFW/fineweb),
configuration **`sample-10BT`**, split **`train`**, field **`text`**.
This is the source selected by
[NanoGPT Speedrun's FineWeb preparation script](https://github.com/KellerJordan/modded-nanogpt/blob/master/data/fineweb.py)
for its default 10B sample. Speedrun tokenizes with GPT-2, prepends an
end-of-text token to each document, and assigns the first 100-million-token
shard to validation. The Hub source itself has a `train` split; there is no
separate validation split selected by this setting.

The bundle scores a deterministic prefix of the raw text stream using the
current model's tokenizer. It appends EOS between nonempty documents, packs
chunks, applies the conditioning mask, and averages over scored targets up to
the requested per-dataset cap. It does not load Speedrun's pretokenized
validation shard or reproduce its exact token selection, document-boundary
convention, or evaluation budget. These scores therefore use the same data
source, but are not directly comparable to Speedrun's reported validation loss.
The dataset selection is separate from the automatically partitioned
teacher-tuning stream. If training or teacher tuning uses overlapping FineWeb
data, exclude these validation documents there before claiming held-out
performance; selecting this source alone does not enforce disjointness or
establish that the base model has never seen these documents.

All selected sources use the same validation cadence, per-dataset token cap,
sequence length, scoring mode, and parameter view. Training does not download
validation sources while `VALIDATION_EVERY=0`. Existing evaluation files using
a different source or metric name fail the launcher's validation-identity check
and are reevaluated under `SKIP_EXISTING=1`; completed training is still skipped.

For a direct `depth_cli.py train` invocation, add:

```bash
--validation-every 512 \
--validation-datasets 'wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text;fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text' \
--validation-sequence-length 1024 \
--validation-max-tokens 4096 \
--validation-scoring-mode parallel
```

The check runs at the first **completed optimizer/accumulation boundary** at or
after each absolute microstep multiple, plus the final update. For example,
interval 512 with accumulation 3 runs first at microstep 513; the next target
remains 1024. Crossed milestones are coalesced into one check, and a resumed
run starts with the next absolute milestone after the saved step. A final check
at a regular milestone runs only once. Changing the interval on resume does not
reset the optimizer. `SKIP_EXISTING=1` still skips completed training runs; use
a new output root to collect an entirely new validation curve.

Results appear in stdout and each run's `training.log`. With the default names,
a validation event contains both `validation_wikitext_nll=...`,
`validation_wikitext_ppl=...`, `validation_wikitext_tokens=...` and
`validation_fineweb_nll=...`, `validation_fineweb_ppl=...`,
`validation_fineweb_tokens=...`, all on the same `step=...` line.
For any selected name, the text fields follow `validation_<name>_<metric>`.

The following `[METRICS]` record and W&B (when enabled) use the same dataset
names in every key:

| Dataset name | NLL | PPL |
|---|---|---|
| `wikitext` | `validation/wikitext/nll` | `validation/wikitext/perplexity` |
| `fineweb` | `validation/fineweb/nll` | `validation/fineweb/perplexity` |
| `<name>` | `validation/<name>/nll` | `validation/<name>/perplexity` |

Each namespace also records `tokens`, `examples_seen`, `dataset_spec`,
`sequence_length`, `requested_max_tokens`, `elapsed_sec`, `optimizer_updates`,
`scheduled_microstep`, `delay_microsteps`, `parameter_view`, `scoring_mode`, and
`evaluation_parallelism` (worker count, work-unit counts and dispatch/RNG protocols),
with `train/step` as the x-axis. NLL is token-weighted next-token cross entropy
in nats, excludes routing/teacher auxiliary losses, and observes the checkpoint's
conditioning-prefix mask; PPL is `exp(NLL)`. Dataset scores are kept separate.
Each source gets an independent fixed RNG context so adding another source
does not change existing scores or subsequent training draws. A failure to load
or score any source aborts the check with an error; no substitute corpus is used.

Validation restarts a separate held-out stream at each check, without consuming
training or teacher-tuning batches. It restores training RNG and module modes
even on failure. ScheduleFree+ components use their averaged **x** parameters
(the checkpoint view), then restore their training **y** parameters; other
components retain their current parameters. No gradients or optimizer/schedule
updates occur. Use a genuinely held-out dataset, separate from both ordinary
training and teacher hyperparameter tuning. The default `parallel` score is the
same diagnostic as the standalone evaluator; T-BOLT and expert-choice
T-LoopFormer can use future-dependent allocation. Choose `causal-prefix` for
causal scoring, at higher runtime cost.

Periodic validation supports native **ZeRO stages 0/1**, including DDP, and uses
all training ranks. Each rank scores distinct complete chunks with its unwrapped
model replica; DDP forward hooks and gradient synchronization are bypassed.
Rank zero packs one canonical stream per dataset, preserves its global token
limit and aggregates results in chunk order. Errors are propagated to all ranks
before returning to training. DeepSpeed stages 2/3 reject this option before
model loading; use exported-checkpoint evaluation for those stages. Validation adds wall time, reported separately,
and is excluded from cumulative training-token/forward-work counters. Training
throughput between log records and total runtime include that wall time. A long
causal-prefix check must fit within the distributed timeout.

### Distributed validation and checkpoint evaluation

Periodic validation automatically uses all ranks in the native training group.
Final checkpoint evaluation uses `EVAL_NUM_DEVICES`, which defaults to
`NUM_DEVICES`. The direct `evaluate` CLI accepts `--num-devices` (default 1).
Each worker loads a full model replica; evaluation adds no optimizer state and
does not shard model parameters. Use a homogeneous GPU or NPU group, with enough
memory for the full model and one scoring batch on every device.

For four selected GPUs, including periodic validation during training:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 DEVICE=cuda NUM_DEVICES=4 \
VALIDATION_EVERY=512 EVAL_BATCH_SIZE=4 \
bash run_all_experiments.sh
```

For four Ascend NPUs and evaluation of existing final checkpoints only:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 DEVICE=npu NUM_DEVICES=4 \
RUN_TRAIN=0 RUN_EVAL=1 EVAL_BATCH_SIZE=4 \
EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_kan_saturating_bilevel_c150_p075' \
OUTPUT_ROOT=./teacher_global_budget \
bash run_all_experiments.sh
```

Use the same output root that contains the existing `train/<run>_seed<seed>/final.pt`.
For example, `NUM_DEVICES=4 EVAL_NUM_DEVICES=2` trains on four devices and runs
final evaluation on two; periodic validation still uses all four training ranks.
`EVAL_NUM_DEVICES=1` selects one device for final evaluation.

Direct checkpoint evaluation on four GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python depth_cli.py evaluate \
  --checkpoint ./teacher_global_budget/train/teacher_kan_saturating_bilevel_c150_p075_seed1234/final.pt \
  --device cuda --num-devices 4 --dtype bfloat16 \
  --scoring-mode parallel --eval-batch-size 4 \
  --validation-max-tokens 100000 \
  --output-file ./teacher_global_budget/eval/teacher_kan_saturating_bilevel_c150_p075_seed1234.json
```

For Ascend, use `ASCEND_RT_VISIBLE_DEVICES` and `--device npu`. Multi-device
launches require a device kind without an index: local rank selects the visible
logical device. CUDA uses NCCL; Ascend uses HCCL. External `torchrun` is supported
(including multiple nodes); checkpoint/model files and dependencies must be
accessible to each worker. If supplied, `--num-devices` greater than one must
match the local process count. CPU/Gloo is also supported for small checks.

**Batch and scoring semantics.** Rank zero runs the original request planner and
packs validation text. Workers receive whole units, never fragments of a batch:

| Work | Unit assigned to one worker |
| --- | --- |
| Validation NLL/PPL | One original packed token chunk, with its original conditioning boundary |
| Downstream likelihood | One original equal-length/boundary batch; a complete individual request for oversized or history-dependent paths |
| Rolling likelihood | One complete document request, preserving its internal windows |
| Generation | One complete request, preserving its route history and stop conditions |
| Resource profile | One original batch-one prompt |

`EVAL_BATCH_SIZE` is the maximum size of each existing downstream batch, not a
global batch to split across devices. Keeping it fixed while changing worker
count preserves batch membership, order within each batch, and projection
semantics. Increasing it can change T-BOLT routing because projection pools
batch statistics. `SCORING_MODE` retains its existing meaning; parallelizing
work does not convert parallel scoring into causal-prefix scoring.

Each dataset's validation token cap is **global**, not multiplied by the number
of devices. The coordinator sums token NLL contributions and divides by the
exact total scored-token count, then computes `exp(NLL)`. It does not average
per-device perplexities. Chunk contributions and downstream responses are
reassembled in the original order; only rank zero runs Harness aggregation and
writes the final JSON, using an atomic replacement. No logits or model tensors
are gathered for scoring.

Evaluation uses deterministic seeds derived from the supplied seed, operation
and original work-unit index. Both one-worker and multi-worker paths use this
same rule, making stochastic inference-router draws independent of worker
assignment. This is a new RNG protocol for random inference variants; their
scores need not match older sequential RNG streams. Deterministic paths retain
the same inputs and grouping. Different devices/kernels may still differ by
floating-point roundoff. Periodic checks restore each rank's Python, NumPy,
CPU/accelerator RNG, module modes, controller state and ScheduleFree+ x/y view.

Results record `evaluation_parallelism` with protocol `whole-batch-v1`, worker
count and, for each evaluation phase, work units executed by each worker.
Coordinator progress reports aggregate completed tokens/requests and forwards;
long-running units may also emit rank-labelled forward reports. Idle workers
participate in collectives without duplicating examples or adding padding.
Checkpoint loading, setup, scoring, data preparation and final-write errors
are propagated where the process group remains usable. A worker crash or a
broken collective relies on torchrun failure handling and the distributed
timeout (`DISTRIBUTED_TIMEOUT_SECONDS` / `--distributed-timeout-seconds`).
Increase it for unusually long checkpoint loads, task preparation or scoring units.

`SKIP_EXISTING=1` reuses a result only when the new evaluation protocol and the
requested downstream batch size match, in addition to the existing checkpoint,
scoring and validation-source checks. Old evaluation JSON is recomputed;
completed training is preserved. Changing only worker count can reuse a current
matching result because the scoring protocol is invariant. Use
`SKIP_EXISTING=0 RUN_TRAIN=0` to explicitly rerun evaluation for timing.
The bounded dispatcher sends at most one complete unit to each worker per wave;
short final waves and uneven request lengths can leave devices temporarily idle.
Tokenization, Harness request preparation and aggregation remain on rank zero,
so hardware speedup is workload-dependent.

### Separate checkpoint evaluation

With `RUN_EVAL=1`, the runner evaluates each selected run's final checkpoint on
all sources in `VALIDATION_DATASETS`. For example:

```bash
VALIDATION_DATASETS='wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text;fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text' \
VALIDATION_SEQUENCE_LENGTH=1024 \
VALIDATION_MAX_TOKENS=100000 \
bash run_all_experiments.sh
```

For a selected checkpoint:

```bash
python depth_cli.py evaluate \
  --checkpoint ./paper_experiments_k8/LFM2.5-350M-Base/train/budget_c075_p050_seed1234/final.pt \
  --model LiquidAI/LFM2.5-350M-Base \
  --validation-datasets 'wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text;fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text' \
  --validation-max-tokens 100000 \
  --skip-downstream \
  --output-file ./budget_c075_p050_validation.json
```

Each dataset independently receives the 100000-token cap. JSON results record
the normalized named selection in `validation_datasets`; every source uses a
`validation_<name>` result section, such as `validation_wikitext` or
`validation_fineweb`. Each section includes its source, requested cap,
actual scored-token count, NLL and PPL. `summarize` exports `<name>_nll`,
`<name>_perplexity`, `<name>_validation_tokens`, and `<name>_validation_spec`
for every selected name, with routing columns prefixed by `eval_<name>_`.
Seed summaries use `<name>_n`, `<name>_nll_mean`, and `<name>_nll_sample_std`;
there is no dataset-independent NLL/PPL column. These summaries keep
different source selections or caps separate. Reordering the same
named selection does not trigger reevaluation; adding/removing a source,
changing its specification, changing the shared cap, or missing result fields
does. Cache preparation handles the whole named list through
`CACHE_EVAL_DATASETS=1` or `cache-datasets --cache-eval-datasets`.

## 11. Downstream evaluation

The same checkpoint adapter evaluates:

```text
LAMBADA
HellaSwag
PIQA
WinoGrande
ARC-Easy
ARC-Challenge
MMLU
```

Default Harness task string:

```text
lambada_openai,hellaswag,piqa,winogrande,arc_easy,arc_challenge,mmlu
```

Example:

```bash
python depth_cli.py evaluate \
  --checkpoint ./paper_experiments_k8/LFM2.5-350M-Base/train/budget_c075_p050_seed1234/final.pt \
  --model LiquidAI/LFM2.5-350M-Base \
  --tasks "lambada_openai,hellaswag,piqa,winogrande,arc_easy,arc_challenge,mmlu" \
  --num-fewshot 0 \
  --output-file ./budget_c075_p050_downstream.json
```

### Evaluation progress, batching and cached datasets

Evaluation emits flushed stage messages and work reports in terminals and
redirected logs. Reports cover resource profiling, validation, downstream
likelihood, rolling likelihood and generation. They show completed requests
(or tokens/prompts), elapsed time, throughput, an approximate ETA, forward-call
count and the most recent prefix length. Long requests also report after
individual forwards; a single blocked forward or dataset load cannot emit work
updates until it returns. Harness context-building bars describe request
preparation, not completed model inference. Final JSON is written after scoring
and aggregation finish.

Set `EVAL_PROGRESS_INTERVAL=30` in the runner or pass
`--eval-progress-interval 30` directly to control the interval in seconds.
The default is 30; zero disables work reports while keeping stage messages.
ETA estimates can vary substantially with question and continuation length.

`EVAL_BATCH_SIZE` remains the maximum likelihood batch size. For strict
causal-prefix models such as T-BOLT, batches group requests by both input length
and continuation boundary. Only continuation positions are scored, including
when the batch size exceeds one. Each selected prefix is still evaluated
independently; a larger batch does not provide ordinary dense-model batching
speedups on this path. Single-forward models retain length-only batching, and
request-history models retain their model-owned scoring path.

Downstream evaluation uses cache-first task loading, including MMLU groups.
When all required datasets are cached, task construction runs without Hub
checks. A cache miss permits online task loading unless explicit offline mode
is set. Only task loading is retried; an evaluation that has begun is never
automatically replayed. `CACHE_EVAL_DATASETS=1` prepares validation data before
evaluation; downstream tasks are constructed once by the evaluation task
manager. `CACHE_ONLY=1 CACHE_EVAL_DATASETS=1` still prepares all selected datasets
without evaluating a model.

On a machine with cached model/tokenizer files and all required task splits,
set these **before starting Python** to avoid DNS retries entirely:

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
```

Missing cache entries then fail explicitly. Use the same cache directories as
the earlier download; offline mode cannot supply missing files. For evaluation
only, keep the existing `OUTPUT_ROOT`, model and experiment selection and set
`RUN_TRAIN=0 RUN_EVAL=1`. Use `SKIP_EXISTING=0` only when intentionally replacing
an already completed result. An interrupted downstream evaluation restarts its
scoring; training's `AUTO_RESUME` does not resume partially scored requests.

The default is `SCORING_MODE=parallel` in the runner and
`--scoring-mode parallel` in the evaluation CLI. T-BOLT scores each validation
chunk or supported answer batch in one forward, matching the older evaluation
structure. Routing can depend on later tokens in the supplied sequence, so
parallel likelihood results must be distinguished from causal-prefix results.
Use `SCORING_MODE=causal-prefix` or `--scoring-mode causal-prefix` when each
prediction must use routing based only on its available prefix. Evaluation JSON
records the selected mode, and the runner does not reuse results from another
mode. Optional resource profiling retains its separate batch-one,
causal-prefix/last-logit measurement protocol. Teacher hyperparameter tuning
retains its independently configured scoring policy.

The checkpoint hard-budget policy is preserved. Compute/active-parameter targets
describe routing budgets, not a guarantee of proportional wall time. T-BOLT
uses dense layer calls up to the largest selected recursion depth; causal-prefix
scoring additionally recomputes prefixes. Actual autoregressive generation still
uses one prefix forward per generated token in either scoring mode.

Downstream scoring automatically uses a logits-only path. For T-BOLT this
omits teacher-cost/auxiliary-loss evaluation, hidden-drift diagnostics,
per-forward metric export and the redundant full-prefix training LM loss.
Validation and resource profiling retain their full statistics. The hard-budget
allocator precomputes feasible-action choices and transfers them in one batch,
then applies the same greedy token ordering and budget updates; this avoids
per-token accelerator synchronizations without changing the allocation policy.
Training, scoring mode and request grouping are unchanged.

The downstream progress counter counts answer-scoring requests, not dataset
questions: a multiple-choice question can produce several requests. For example,
40,130 requests at 16.6 requests/s take about 40 minutes. With batch size four,
approximately four completed requests per forward confirm that parallel batching
is working. `last_prefix_tokens` is the most recent forward's input length, not
an average. Increasing `EVAL_BATCH_SIZE` may improve utilization, but T-BOLT's
parallel projection pools statistics across the batch; use a fixed batch size
when comparing results because changing the grouping can change scores.

## 12. Evaluation smoke test

For a fast adapter check:

```bash
RUN_TRAIN=0 \
RUN_EVAL=1 \
EVAL_LIMIT=20 \
VALIDATION_MAX_TOKENS=2048 \
bash run_all_experiments.sh
```

Or directly:

```bash
python depth_cli.py evaluate \
  --checkpoint ./paper_experiments_k8/LFM2.5-350M-Base/train/budget_c075_p050_seed1234/final.pt \
  --model LiquidAI/LFM2.5-350M-Base \
  --limit 20 \
  --validation-datasets "wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text" \
  --validation-max-tokens 2048 \
  --output-file ./evaluation_smoke.json
```

## 13. Hard-budget evaluation

For T-BOLT cases, the shell script keeps the hard-budget setting stored in each checkpoint. Other methods retain their native routing policy:

```text
HARD_BUDGET_MODE=checkpoint
```

Force hard-budget inference:

```bash
HARD_BUDGET_MODE=enforce bash run_all_experiments.sh
```

Disable it:

```bash
HARD_BUDGET_MODE=disable bash run_all_experiments.sh
```

## 14. Main environment overrides

The shell workflow uses the same defaults for its shared training arguments:

```text
OPTIMIZER=adamc
LR_SCHEDULE=schedulefree_plus
LR_SCHEDULE_OPTIONS={}
SCHEDULEFREE_OPTIONS={}
ADAM_BETAS=[0.9,0.95]
ADAM_EPS=1e-8
WEIGHT_DECAY=0
RESET_OPTIMIZER_ON_RESUME=0
SEQUENCE_LENGTH=1024
BATCH_SIZE=1
GRAD_ACCUM=8
MAX_STEPS=10000
BASELINE_MAX_STEPS=${MAX_STEPS}
SAVE_EVERY=10000
BACKBONE_LR=1e-5
ROUTER_LR=1e-4
REZERO_LR=5e-4
REPEAT_IMPORTANCE_REWARD=20.0
REPEAT_PENALTY=2.0
DMU_ETA=1.0
RECURSIVE_RESIDUAL_SCALING=learnable_rezero
RECURSIVE_RESIDUAL_LEARNABLE_INIT=0.0
COMPUTE_BUDGET_WEIGHT=10.0
PARAMETER_BUDGET_WEIGHT=10.0
```

Per-experiment arguments appearing later in the matrix still override these
shared defaults when a comparison intentionally changes them.

```text
EXPERIMENT_SUITE   # all|tbolt|baselines; default all
BASELINE_METHODS   # tbolt,dense,mor,anira,ponderlm3,buddy,tloopformer,xmod; default all
COMPARISON_CATEGORIES  # all (default), or comma/space-separated category IDs
TEACHER_TUNE_DATASETS  # optional explicit disjoint source; unset uses automatic holdout
TEACHER_TUNE_FRACTION  # default 0.01, or 0 with an explicit tuning source
TEACHER_TUNE_SEED      # default 1234, independent of model/training SEEDS
RESOURCE_PROFILE_FILE  # optional disjoint calibration JSONL; unset means unprofiled
RESOURCE_PROFILE_MAX_LENGTH  # 256
RESOURCE_PROFILE_SAMPLES     # 32
EXPERIMENT_MATRIX  # comparison_matrix.json; all configurations
EXPERIMENT_FILTER  # Bash glob; default *
INITIALIZATION    # pretrained|random, applied to every selected method
INITIALIZATION_STD  # optional scratch Linear/Embedding std; e.g. 0.006
TARGET_PROTOCOL   # next-token (L target slots, default)|shifted-labels (L-1 slots)
CONDITIONING_TOKENS  # Common prompt length; default SEQUENCE_LENGTH/4, minimum 1
MOR_TEMPERATURE   # MoR router input temperature, default 1.0
BUDDY_PRIOR_MODE  # taylor (default, same training stream)|none (explicit ablation)
BUDDY_PRIOR_FILE  # Optional buddy-prior-v2 JSON overriding automatic calibration
BUDDY_PRIOR_SAMPLES  # 32 calibration sequences per seed
BUDDY_PRIOR_MAX_LENGTH  # 256 calibration input tokens per sequence
SCORING_MODE      # parallel (default)|causal-prefix
SKIP_DOWNSTREAM   # 0|1
MODEL
MODEL_LAYER_PATH
TRUST_REMOTE_CODE
DATASETS
CACHE_TRAIN_DATASETS
CACHE_EVAL_DATASETS
CACHE_ONLY
DATASET_CACHE_DIR
VALIDATION_DATASETS          # semicolon-separated name=repo::config::split::text_field sources
TASKS
SEEDS
SEQUENCE_LENGTH
BATCH_SIZE
NUM_DEVICES                 # training workers; also default final-evaluation count
EVAL_NUM_DEVICES            # final evaluation only; defaults to NUM_DEVICES
DISTRIBUTED_TIMEOUT_SECONDS # training and evaluation collective timeout, default 1800
EVAL_BATCH_SIZE             # maximum members of one preserved downstream batch
GRAD_ACCUM
MAX_STEPS           # T-BOLT runs; default 10000
BASELINE_MAX_STEPS  # literature baselines; defaults to MAX_STEPS
SAVE_EVERY
LOG_EVERY
VALIDATION_EVERY              # 0 (disabled); periodic training checks in microsteps
TRAIN_VALIDATION_MAX_TOKENS   # 4096 PER dataset per training check; independent of final evaluation
OPTIMIZER
LR_SCHEDULE          # constant|linear|wsd|schedulefree_plus
LR_SCHEDULE_OPTIONS  # JSON for linear/WSD; lengths count optimizer updates
SCHEDULEFREE_OPTIONS # JSON; used only with LR_SCHEDULE=schedulefree_plus
ADAM_BETAS           # JSON beta pair for ordinary native AdamW groups
ADAM_EPS
RESET_OPTIMIZER_ON_RESUME
BACKBONE_LR
ROUTER_LR
REZERO_LR
RECURSIVE_RESIDUAL_SCALING
RECURSIVE_RESIDUAL_LEARNABLE_INIT
WEIGHT_DECAY
MAX_GRAD_NORM
DTYPE
DEVICE
ATTN_IMPLEMENTATION
COMPUTE_BUDGET
PARAMETER_BUDGET
TEMPERATURE
TEACHER_ROUTING_WEIGHT
REPEAT_IMPORTANCE_REWARD
REPEAT_PENALTY
DMU_ETA
AUX_WEIGHT
SURVIVAL_WEIGHT
COMPUTE_BUDGET_WEIGHT
PARAMETER_BUDGET_WEIGHT
ENTROPY_WEIGHT
PROJECTION_SAFETY_MARGIN
VALIDATION_SEQUENCE_LENGTH
VALIDATION_MAX_TOKENS
NUM_FEWSHOT
EVAL_LIMIT
EVAL_MAX_LENGTH
MAX_GEN_TOKS
HARD_BUDGET_MODE
WANDB_PROJECT
WANDB_ENTITY
WANDB_MODE
HF_TOKEN
RUN_TRAIN
RUN_EVAL
DRY_RUN
SKIP_EXISTING
AUTO_RESUME
OUTPUT_ROOT
TRAIN_ROOT
EVAL_ROOT
PYTHON
TRAIN_PY
```

## 15. Output layout

For the combined suite, the default root is `paper_experiments_all/LFM2.5-350M-Base`:

| Path relative to output root | Contents |
| --- | --- |
| `train/<run>_seed<seed>/training.log` | Training diagnostics |
| `train/<run>_seed<seed>/checkpoint-<step>.pt` | Periodic checkpoint, or DeepSpeed resume marker |
| `train/<run>_seed<seed>/final.pt` | Completed portable model checkpoint |
| `eval/<run>_seed<seed>.json` | Validation and optional downstream results |

The budget/depth/stability/DMU/entropy/ablation case names are preserved. Grouped
runs use `compare_tbolt_<category>` and `port_<method>_<category>`, plus the shared
`baseline_dense_reference`. The seed suffix is appended to each name.

```bash
python depth_cli.py summarize ./paper_experiments_all/LFM2.5-350M-Base
```

This writes `comparison_results.csv` and `comparison_results.json`, with training
tokens, parameter counts, forward operation estimates, quality and seed summaries.
It also accepts nested `*/evaluation.json` results. It does not create a
FLOP-matched ranking from token-matched runs.

## 16. Recommended primary comparison table

For the primary comparison, use `baseline_dense_reference`, the grouped T-BOLT/literature candidates and the 12
`budget_*` T-BOLT settings from the full matrix. Keep the depth, saturating-prior rate,
objective and entropy sweeps as separate ablation tables.

Report for each model:

```text
validation NLL
validation perplexity
LAMBADA
HellaSwag
PIQA
WinoGrande
ARC-Easy
ARC-Challenge
MMLU
average downstream accuracy
T-BOLT only: projected expected compute ratio (should equal the target)
T-BOLT only: projected expected active-parameter ratio (should equal the target)
realized hard-action logical compute ratio
realized hard-action active-parameter ratio
```

Use identical datasets, training-token allowances, seeds, tokenizer, evaluation
adapter and few-shot counts. Apply each method's own routing controls; the
hard-budget switch applies only to T-BOLT. Also report total parameters and executed forward
operation estimates. Section 19 explains the resource-matching limitations.

## 17. Important compute interpretation

The T-BOLT training implementation evaluates all recursive candidates required for straight-through routing. Therefore the reported projected expected compute ratio is an **exact logical routed-compute target**, not a claim of proportional training-time FLOP reduction. The realized hard-action ratio may differ slightly because sampling and integer allocation are discrete.

At evaluation time, discrete routed execution is used, but stock dense kernels still do not imply perfectly proportional wall-clock savings without token packing or sparse execution support.

## 18. Recommended execution order

For development:

```text
1. python depth_cli.py self-test
2. DRY_RUN=1 bash run_all_experiments.sh
3. run the literature baselines and T-BOLT budget sweep for one seed
4. run evaluation smoke tests
5. run the full one-seed matrix
6. repeat primary and major comparisons with multiple seeds
7. run the full downstream evaluation
```

For final paper results:

```bash
SEEDS="1234 2345 3456" \
MAX_STEPS=10000 \
WANDB_MODE=online \
bash run_all_experiments.sh
```


## Dataset-stream shutdown after short runs

If training logs `saved final checkpoint` and `completed`, followed by a Parquet
request error and `PyGILState_Release` while Python is `finalizing`, training
finished before the process crashed. This is consistent with a streaming-reader
shutdown race; the log alone does not identify the exact dependency version at fault.

The updated source explicitly closes partially consumed training and validation
iterators, closes training streams after the final checkpoint and during cleanup, and finishes the
logger in a `finally` block. For Parquet builders exposing `fragment_scan_options`,
it disables Arrow background pre-buffering. Other dataset formats retain their
normal configuration. Older Datasets versions without that option still receive
explicit iterator cleanup. These changes require verification in the affected
Python/Datasets/PyArrow environment; they do not suppress process failures.

Keep the saved checkpoint and rerun after replacing the source:

```bash
SEEDS=1234 MAX_STEPS=10 WANDB_MODE=disabled SKIP_EXISTING=1 \
  bash run_all_experiments.sh
```

If nonempty `final.pt` exists, training is skipped and evaluation runs only if
needed; otherwise the launcher resumes from the latest nonempty step checkpoint.
`MAX_STEPS=10` limits training only: validation and downstream evaluation
retain their full settings. For a smaller end-to-end check:

```bash
SEEDS=1234 MAX_STEPS=10 WANDB_MODE=disabled SKIP_EXISTING=1 \
  VALIDATION_MAX_TOKENS=2048 EVAL_LIMIT=20 \
  bash run_all_experiments.sh
```

Limited benchmark outputs are smoke-test results, not paper results. Use a new
output root for the full experiment so `SKIP_EXISTING` does not reuse smoke-test
checkpoints or evaluation JSON files.


### WikiText repository ID

Use `Salesforce/wikitext::wikitext-2-raw-v1::validation::text` for validation.
An unqualified `wikitext` ID can fail with `HfUriError` when the Hub client
constructs an `hf://datasets/...` URI. Use the complete repository ID; the
loader passes it through without rewriting it.
The shell default and README examples use the qualified ID directly.

To apply this correction without replacing files:

```bash
SEEDS=1234 MAX_STEPS=10 WANDB_MODE=disabled SKIP_EXISTING=1 \
  VALIDATION_DATASETS="wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text" \
  bash run_all_experiments.sh
```

This keeps the existing checkpoint and retries its evaluation before continuing
with the remaining experiments.


## Downstream evaluation batch size

Set `EVAL_BATCH_SIZE` for the shell workflow (default: `1`):

```bash
SEEDS=1234 MAX_STEPS=10 WANDB_MODE=disabled EVAL_BATCH_SIZE=4 \
  bash run_all_experiments.sh
```

For the Python `evaluate` command, use `--eval-batch-size 4`. It is passed to `lm_eval.simple_evaluate(batch_size=...)`
and to the custom T-BOLT adapter, and recorded as `eval_batch_size` in the
output JSON. Only positive integers are supported; `auto` is not implemented.

The adapter batches equal-length likelihood inputs up to this maximum and
restores results to request order. Actual batches can be smaller when lengths
vary. No padding is introduced. Complete batches are dispatched across evaluation
workers without regrouping their members. Oversized continuations, rolling
likelihood and generation remain sequential within each request; different
requests run on different workers. Validation distributes its existing batch-one
chunks. Training `BATCH_SIZE` is independent of `EVAL_BATCH_SIZE`.
Larger evaluation batches require more device memory; reduce the value if needed.
Existing evaluation JSON files are reused under `SKIP_EXISTING=1` when the checkpoint freshness, required result sections and method/scoring checks in section 9 pass. T-BOLT prefix scoring and default BUDDY request scoring isolate examples even when the Harness accepts a larger batch. BUDDY prefills each prompt once, then replays historical routes while rerouting each new decode token. Its optional causal-routing ablation needs one causal forward.


## Cache training and evaluation datasets independently

Both caching switches default to `0`. Enable either one independently, or both:

```bash
CACHE_TRAIN_DATASETS=1 CACHE_EVAL_DATASETS=1 DATASET_DOWNLOAD_WORKERS=8 \
DATASET_CACHE_DIR="$HOME/.cache/token-mor-datasets" \
bash run_all_experiments.sh
```

- `CACHE_TRAIN_DATASETS=1` downloads every selected source in `DATASETS` before
  loading model weights. Training tokenizes rows on demand from locally cached
  Parquet shards or existing memory-mapped Arrow datasets. New Parquet caches
  create neither a duplicate Arrow copy nor token files. Source weights,
  packing, ordering, and configured splits are retained. With a training plan,
  startup bulk-caches the active stage; later stages bulk-cache each source when
  opened. A cache-only command with a plan visits all stages upfront.
- `CACHE_EVAL_DATASETS=1` prepares validation and all selected `TASKS` before
  loading the checkpoint, including MMLU subtasks and few-shot data loaded by
  the Harness task definitions. Validation tokenizes cached rows on demand.
- `DATASET_DOWNLOAD_WORKERS` / `--dataset-download-workers` sets the maximum
  concurrent **Parquet shard downloads per snapshot or prefetch iterator**,
  default **8**. Set it to
  **1** for serial downloads. It must be a positive integer. The launcher forwards
  it to training, final evaluation, cache-only commands and BUDDY prior preparation;
  training also passes it to periodic validation and teacher-tuning loaders.
- `DATASET_PREFETCH_SHARDS` / `--dataset-prefetch-shards` is shared by **train,
  evaluate, buddy-prior, and cache-datasets**, including periodic validation,
  teacher tuning and all training-plan stages. For streaming, **N > 0** allows
  the current shard plus at most N future shards; default **0** is sequential.
  Bulk caching bounds each `snapshot_download` selection to **N+1 files** when
  N is positive, or **DATASET_DOWNLOAD_WORKERS files** at zero. Its active
  transfers are bounded by the smaller of the worker count and window size.
- `DATASET_CACHE_DIR` selects a shared Hugging Face Datasets cache directory.
  Omit it to use `HF_DATASETS_CACHE` or the usual Hugging Face default. Hub-managed
  source blobs can still use the separate Hugging Face Hub cache.

The same on-demand tokenization policy applies across data-consuming modes:

| Mode | Tokenization | Parquet transfers |
|---|---|---|
| Training with/without a plan, teacher tuning, BUDDY calibration | As documents are consumed; no upfront token count/cache | Bounded prefetch, or explicit bulk caching first |
| Periodic validation and final validation NLL/PPL | As the coordinator packs scoring chunks; existing distributed grouping is preserved | Same prefetch setting, or explicit bulk caching first |
| Bulk/cache-only | None; no tokenizer/model is loaded and no rows are scanned for logging | All selected shards, in bounded native snapshot windows |
| Local Parquet or existing Arrow data | As rows are consumed | No remote downloads |

Schema checks still read only their required first row without prefetch. Small
`plan_shards`/`cache_first_manifests` files record shard identities/order, not
tokenized corpora. Existing prepared Arrow caches and older prepared-token
checkpoints remain readable. Non-Parquet bulk builders and LM Evaluation Harness
task construction keep their own format-specific preparation; these shard
controls do not override third-party task downloaders. Downstream model requests
are tokenized during scoring, with their existing batch grouping retained.
- `CACHE_ONLY=1` downloads/prepares the selected datasets and exits without
  loading model weights, requiring a checkpoint, or running training/evaluation.
  Set at least one of the two caching switches with this option.

Cache just training data:

```bash
CACHE_ONLY=1 CACHE_TRAIN_DATASETS=1 bash run_all_experiments.sh
```

Cache just evaluation data:

```bash
CACHE_ONLY=1 CACHE_EVAL_DATASETS=1 bash run_all_experiments.sh
```

Equivalent Python commands:

```bash
python depth_cli.py cache-datasets --cache-train-datasets
python depth_cli.py cache-datasets --cache-eval-datasets
python depth_cli.py cache-datasets \
  --cache-train-datasets --cache-eval-datasets \
  --dataset-cache-dir "$HOME/.cache/token-mor-datasets"
```

Cache all training sources from both stages of the Nemotron plan, without
loading model weights or starting training:

```bash
python depth_cli.py cache-datasets \
  --training-plan training_plans/nemotron_two_stage.json \
  --cache-train-datasets --dataset-download-workers 32
```

The equivalent launcher command is:

```bash
TRAINING_PLAN=training_plans/nemotron_two_stage.json \
DATASET_DOWNLOAD_WORKERS=32 \
CACHE_ONLY=1 CACHE_TRAIN_DATASETS=1 bash run_all_experiments.sh
```

Bulk Parquet caching uses **`huggingface_hub.snapshot_download`**, with
`max_workers=min(DATASET_DOWNLOAD_WORKERS, window_size)`.
This applies to `CACHE_ONLY=1` with a caching switch, `--cache-train-datasets`,
`--cache-eval-datasets`, and periodic validation with `--cache-validation-datasets`.
Both explicit training-plan `data_files` and configuration/split Parquet manifests
use this path. Repository/revision groups are handled sequentially; the native
snapshot downloader transfers a bounded selection within each group concurrently.
Only after that window completes is the next window submitted. There is no
outer download thread pool multiplying the worker limit.

The loader first selects the exact files for the plan/configuration/split, then
passes their filenames as literal `allow_patterns` (escaping glob characters).
It does **not** download every Parquet file in the repository. In particular, a
synthetic-Code-v2-only plan still excludes metadata-only categories. The call is
structurally equivalent to the following, with the existing one-time Xet-to-HTTP
fallback wrapped around `snapshot_download`:

```python
from glob import escape
from huggingface_hub import resolve_revision, snapshot_download

revision = resolve_revision(repo_id, repo_type="dataset", revision=requested_revision, token=token)
window_size = prefetch_shards + 1 if prefetch_shards else download_workers
for start in range(0, len(selected_filenames), window_size):
    window = selected_filenames[start:start + window_size]
    snapshot_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[escape(filename) for filename in window],
        max_workers=min(download_workers, window_size),
        token=token,
    )
```

The implementation also skips fully cached windows and wraps each call in the
Xet-to-HTTP retry. A failed window stops the operation before later windows start.
The revision is resolved once per uncached group, so a branch update cannot
change the commit between windows or during an HTTP retry. No `local_dir` is set: source files stay
in the normal Hub blob/snapshot cache selected by `HF_HUB_CACHE` or `HF_HOME`.
`DATASET_CACHE_DIR` continues to control Datasets preparation/manifests, not the
Hub blob location. Fully cached selections bypass network requests, including
when they were originally cached by individual `hf_hub_download` calls. Offline
mode fails if any selected shard is missing; it never starts a download.

Returned paths retain the original manifest order, including duplicate entries,
regardless of transfer completion order. Splits, sampling, packing, tokenization,
document holdouts and checkpoint data cursors are unchanged; changing only the
worker count does not invalidate a data checkpoint or an existing prepared corpus.

Native Hugging Face progress bars are left intact. With the pinned Hub dependency,
these include file-fetch progress and aggregate download/reconstruction byte
progress with **B/s** rates when reported by the transfer backend. Transfer bytes
and reconstructed bytes are different measures, especially with Xet deduplication;
they need not have equal totals or speeds. Byte rates may be unavailable before
any bytes move or on cache hits. `HF_HUB_DISABLE_PROGRESS_BARS=1` hides the native
bars. When redirecting output through `tee`, the Hub may hide byte bars because
stderr is not a terminal. To request native bars in that case, set
`TQDM_POSITION=-1` before Python starts (and leave `HF_HUB_DISABLE_PROGRESS_BARS`
unset or false), for example:

```bash
TQDM_POSITION=-1 python depth_cli.py cache-datasets \
  --training-plan training_plans/nemotron_two_stage.json \
  --cache-train-datasets --dataset-download-workers 32 \
  2>&1 | tee download.log
```

Upgrading/downgrading the Hub package can change progress rendering.

The bundle prints a flushed newline message when a repository/revision group starts
and when it finishes or fails. **It does not print periodic download-status messages.**
Live file/byte progress remains available through Hugging Face's native bars.
For example:

```text
[cache] snapshot started: source=nvidia/Nemotron-CC-v2 revision=main selected=843 max_workers=32 window_shards=32 elapsed=0.0s
[cache] snapshot finished: source=nvidia/Nemotron-CC-v2 revision=main selected=843 max_workers=32 window_shards=32 elapsed=900.0s
```

`selected` is the number of unique requested shards; `max_workers` is a configured
limit, not a measurement of active network transfers. `window_shards` bounds each
native snapshot selection. Hugging Face owns completion/byte counters, which
restart for each window. Smaller windows can add metadata overhead; use a larger
window for high-throughput bulk caching. A complete cache hit instead prints
`[cache] Reusing ... cached Parquet shards`. Logs remain usable with
`2>&1 | tee download.log`; native terminal bars can render differently in a log file.

Only missing shards are downloaded. Running
several training processes can create one native snapshot pool per process, while final evaluation
prepares validation data on rank 0. The setting is independent of `NUM_DEVICES`,
`EVAL_NUM_DEVICES` and DataLoader workers. Local Parquet/prepared Arrow data need
no network download. Non-Parquet fallback builders and Harness-managed downstream
tasks keep their own download behavior; this option does not configure their
internal workers or model/tokenizer downloads.

**Without bulk caching, streaming downloads one required shard at a time by
default.** Opt into a bounded lookahead with `DATASET_PREFETCH_SHARDS` as described
below. A once-per-source/settings `[cache] Lazy streaming:` notice reports the
mode. Training-plan preflight prints `[plan] Schema check:` before inspecting one
row per selected category; these probes always disable prefetch and bulk caching.
Setting the worker count alone enables neither prefetch nor bulk caching.

Existing prepared datasets report their known row count. New raw Parquet caches remain
iterable after their shards are cached, so their completion messages report the
number of cached shards and state that the row count is unavailable. Logging
does not scan these datasets to count rows. Existing cached files are reused.

If Xet file reconstruction returns a CAS 401 during bulk caching, the native
snapshot window is retried **once over HTTP** with the same credentials, resolved
commit, exact filename selection and worker count. The first native pool finishes
before retrying. Successfully cached shards are reused; unfinished shards are
retried. The process switches to HTTP under a lock and logs that transition once;
the lock never surrounds network transfers. Subsequent groups use HTTP. If the
HTTP attempt also fails, its error propagates and completed shards remain cached
for a later run. Lazy streaming retains its single-file HTTP fallback. Ordinary
authentication errors, TLS certificate failures and unrelated errors do not trigger
the Xet-specific retry or disable certificate verification.

### Bounded shard prefetching during training

Use a small lookahead to overlap remote Parquet transfers with reading,
tokenization, and training while keeping full-corpus bulk caching disabled:

```bash
TRAINING_PLAN=training_plans/nemotron_two_stage.json \
CACHE_TRAIN_DATASETS=0 DATASET_PREFETCH_SHARDS=4 DATASET_DOWNLOAD_WORKERS=4 \
EXPERIMENT_SUITE=baselines EXPERIMENT_FILTER='compare_tbolt_c075_p050' \
SEEDS=1234 SKIP_EXISTING=1 AUTO_RESUME=1 \
bash run_all_experiments.sh
```

The equivalent direct training options are:

```bash
python depth_cli.py train \
  --training-plan training_plans/nemotron_two_stage.json \
  --dataset-prefetch-shards 4 --dataset-download-workers 4 \
  --output-dir ./two_stage_prefetch
```

- `DATASET_PREFETCH_SHARDS=N` is a nonnegative integer: **0** keeps the sequential
  path; **N > 0** permits the current shard plus at most **N future shards** per
  active source iterator. This includes queued, downloading, and already-complete
  future shards. The window advances only after the current shard is consumed;
  fast downloads cannot run ahead through the entire corpus.
- Each iterator uses at most `min(DATASET_DOWNLOAD_WORKERS, N+1)` download
  threads. Mixture sources open on first use. Each process/rank and each active
  training or teacher-tuning source has its own bounded queue; this is not a
  job-wide worker limit. Shared Hub caches reuse completed files and Hub file
  locks coordinate concurrent requests for the same shard. Cache-only source
  checks wait for active transfers before temporarily enabling offline mode,
  so opening another source cannot interrupt an in-flight download.
- Workers call the existing cache-first `hf_hub_download` path. They do not
  tokenize documents or read rows. Rows always arrive in the original manifest
  order, irrespective of download completion order. Download failures propagate
  when the corresponding shard is needed. Each Xet reconstruction 401 retries
  once over HTTP, using the same credentials and pinned revision; the process
then keeps HTTP enabled. Other errors retain their existing behavior.
- Closing a source, reaching a token cap, or changing stages cancels queued
  work and waits for transfers already running to finish safely. No further
  shards are scheduled. A stop can therefore wait for up to the bounded window
  of in-flight transfers. Completed speculative shards remain reusable in the
  Hub cache. The window bounds lookahead, **not cumulative cache disk usage**;
  previously consumed shards are not deleted.
- Schema probes remain sequential and fetch only their required shard.
  Prefetch applies during both epoch and token-budget training, teacher tuning,
  periodic/final validation and BUDDY calibration. Tokenization
  occurs on demand: the pilot stops each pass at its selected-token cap, while
  the full plan detects the end of each pass by exhausting the source. Neither
  performs an upfront token-counting pass or builds a token cache.
- Local Parquet, existing Arrow datasets, and older prepared token files require
  no remote prefetch. Bulk-cache flags still request the complete selection,
  using bounded `snapshot_download` windows before data consumption. Leave the
  corresponding caching flag **0** to avoid downloading the entire selection.
  Setting download workers alone does not enable streaming prefetch.

For example, startup reports once per source/settings:

```text
[cache] Lazy streaming: source=nvidia/Nemotron-CC-v2 config=High-Quality split=train; bounded shard prefetch: ahead=4 workers=4 per source iterator. Parallel bulk caching is not active for this read.
```

Existing per-file Hugging Face/Xet progress bars remain available, including
byte rates when the backend reports them. No periodic download heartbeat is
added. Raw shards use `HF_HUB_CACHE` or the Hub cache under `HF_HOME`;
`DATASET_CACHE_DIR` controls dataset preparation and manifests. Only older
prepared-plan checkpoints still depend on token files there.

Checkpoint positions count **consumed rows/tokens**, never downloaded shards.
Prefetch futures are neither serialized nor treated as consumed data. Resume
rebuilds the bounded queue, reuses cached files, replays the saved raw-row cursor,
and drains saved packing buffers. Streaming epoch checkpoints also restore
their pending local lookahead batch and epoch position. Older prepared-plan
checkpoints retain direct block seeks.
Both the lookahead and download-worker count can change on resume without
changing data identity. Keep the original plan, cache mode, datasets, source
order, partition, tokenizer, and rank/batch settings as required by exact resume.

Offline regression coverage is in `tests/test_shard_prefetch.py`: bounded
lookahead, out-of-order completion, cancellation/cleanup, concurrent Xet-to-HTTP
retry, cache-probe coordination, token caps, launcher forwarding, and exact
resume with changed prefetch settings. The checkpoint fixtures exercise real
Parquet/Hub-cache paths and CPU model/optimizer updates with mocked network
transport; they do not download the production corpora or require an accelerator.

`cache-datasets` accepts `--training-plan`, `--datasets`, `--validation-datasets`,
`--tasks`, `--hf-token`, `--dataset-download-workers`, and `--dataset-prefetch-shards`.
A training plan selects sources from **every stage**
and overrides `--datasets`. Use an empty `--tasks ""` to cache validation only, or an empty
`--validation-datasets ""` to cache downstream tasks only. Direct `train` and
`evaluate` commands accept `--cache-train-datasets` and `--cache-eval-datasets`,
respectively; both accept `--dataset-cache-dir`. With `evaluate --skip-downstream`,
only validation is prepared.

Caching covers the complete selected configurations/splits or matching Parquet
shard sets, regardless of `MAX_STEPS`, `VALIDATION_MAX_TOKENS`, `EVAL_LIMIT`,
training-plan `max_tokens`, `max_unique_tokens`, or `sample_fraction`. Those
training-plan limits apply later when consuming training data;
they do not reduce the cache download. Caching does not download unrelated configurations or unselected
benchmarks. Full FineWeb-Edu-Dedup caching can require substantial disk space
and download time. New Parquet caching stores raw shards without creating Arrow
or token copies. Old prepared datasets are retained and can still occupy disk;
they are not deleted automatically. Non-Parquet/Harness preparation can still
create format-specific caches. Existing prepared datasets are reused, although metadata
checks may still access the network. This option caches datasets, not model
weights, tokenizer assets, tokenized prompts, or model responses, and does not
by itself guarantee fully offline execution.

Without these switches, training and validation retain their streaming behavior;
Harness downstream tasks retain their normal built-in disk caching. Keep the
training/validation cache switch enabled on subsequent runs to read prepared
local data instead of returning to streaming. Normal `SKIP_EXISTING` behavior
still applies; use `CACHE_ONLY=1` to prepare datasets even if all results already
exist. Authentication or dataset access errors stop the command and are not
silently skipped.


### Exact checkpoint data continuation after caching

Parallel downloads do not determine training order. The loader retains the
ordered source manifest and restores the **next packed sample**, not an estimated
row computed from `step * batch_size`. Checkpoints taken at completed optimizer
updates contain separate per-rank training and teacher-tuning cursors, source-mixing
RNG states, packing buffers, accumulation counters, and model/device RNG state.
Resuming a checkpoint saved after microstep `s` starts the next microstep at `s + 1`.
An explicit optimizer reset/switch still restores these data cursors.

On resume, `training.log` includes a summary and one line per source, for example
(illustrative single-rank checkpoint after one batch of two packed samples):

```text
data_resume stream=train rank=0 samples_emitted=2 sources=1
data_resume stream=train rank=0 source=0 repo=example/corpus epoch=0 raw_rows_consumed=5 buffered_tokens=10
```

- `samples_emitted` counts packed sequences already delivered on this rank; it is
  not a document count. Each source has its own zero-based `epoch` and cursor.
- `raw_rows_consumed` counts raw rows already read in the current epoch of that
  rank's ordered source stream, including empty/invalid rows and rows excluded
  by sampling or the training/tuning partition. Resume replays past those rows
  without tokenizing/training on them again.
- `buffered_tokens` are already-tokenized tokens still waiting to be consumed.
  The loader drains these before reading a new row, including when a long
  document spans several samples. Under next-token supervision, it also retains
  the look-ahead token needed to continue the next chunk correctly. Thus the
  next training sample can start inside the last consumed row.
- Older prepared training-plan token files report `blocks_consumed` instead of
  `raw_rows_consumed`; resume seeks to the next deterministic block, including
  epoch-dependent shuffling. The summary also identifies the saved plan stage.
- Bilevel runs additionally print `stream=teacher_tune` with the tuning stream's
  independent position. Normal multi-device logging displays rank 0; checkpoint
  state still stores and restores each rank's own cursor.

The log inspection does not open or advance a dataset iterator. Source identity
is checked when that source is opened. For raw Parquet streams, locating the
saved position currently replays preceding rows in the epoch; this can take time
on a large source, but does not retokenize or retrain those rows. Streaming epoch
readers then consume their checkpointed lookahead batch. Older prepared token
corpora use block seeks instead.

`DATASET_DOWNLOAD_WORKERS` and `DATASET_PREFETCH_SHARDS` can change on resume
(including enabling/disabling prefetch).
Existing files downloaded individually remain reusable by the native snapshot
path. Keep the original datasets and manifest order, tokenizer, source weights,
sequence length, sampling/partition settings, cache mode, per-rank batch size,
world size, accumulation policy and training plan. Keep the saved source files
and any token files required by older prepared-plan checkpoints in place. Incompatible signatures or changed local
source identities raise an error rather than silently resetting the cursor.

Offline regression tests compare resumed tokens against an independent numbered-row
oracle and uninterrupted runs across long documents, shard/epoch boundaries,
weighted mixtures, document partitions, both target protocols, simulated rank
partitions, and prepared blocks. A CPU training test exercises the real checkpoint
save/load routines with AdamC/ScheduleFree+, dropout and increasing gradient
accumulation: resumed batches, losses, model weights, optimizer state and counters
match exactly. It also checks optimizer switching without moving the data cursor.
No new GPU/NPU bitwise-equivalence claim is made by these CPU tests.


## Huawei Ascend NPU

Select Ascend explicitly with `--device npu` for training or evaluation.
Install mutually compatible PyTorch, `torch_npu`, CANN, driver and firmware
versions and activate your CANN environment before launching. CUDA/CPU users
have no new dependency: `torch_npu` is imported only when NPU is requested.

One NPU (physical device 6, mapped to visible index 0):

```bash
ASCEND_RT_VISIBLE_DEVICES=6 python depth_cli.py train \
  --device npu --num-devices 1 --model LiquidAI/LFM2.5-350M-Base \
  --output-dir ./lfm_npu
```

Two NPUs with data parallelism:

```bash
ASCEND_RT_VISIBLE_DEVICES=6,7 python depth_cli.py train \
  --device npu --num-devices 2 --model LiquidAI/LFM2.5-350M-Base \
  --output-dir ./lfm_npu_ddp

ASCEND_RT_VISIBLE_DEVICES=6,7 DEVICE=npu NUM_DEVICES=2 \
  EXPERIMENT_SUITE=tbolt MODEL=LiquidAI/LFM2.5-350M-Base bash run_all_experiments.sh
```

External `torchrun --standalone --nproc-per-node=2 depth_cli.py
train --device npu --output-dir ./lfm_npu_ddp` also works as a
launch path. Each worker selects its visible `LOCAL_RANK` device and uses HCCL;
CUDA continues to use NCCL and CPU distributed runs use Gloo. Single-device
runs also accept `--device npu:0`. Do not specify a device index for DDP.
Use `--num-devices` for Python and `NUM_DEVICES` for the shell.
Batch size is per device; only rank 0 saves checkpoints and writes logs.
Evaluation stays single-process and receives the same `DEVICE` setting.

NPU attention defaults to `eager`; CUDA FlashAttention selections are rejected.
An explicitly requested `sdpa` implementation depends on your model and NPU
software versions. NPU memory statistics use `npu/` metric names, and distributed
metric reduction uses FP32 to avoid FP64/HCCL incompatibilities on older devices.
The model and optimizer are replicated on each NPU, so each device needs enough
memory for a full replica. Budget projection remains local to each worker.

The original NPU validation notes cover syntax and mocked device/launcher control
flow, not real Ascend execution. No new Ascend hardware validation is claimed. Model-specific operations (including hybrid recurrent kernels)
and BF16 support must be checked on your installed hardware/software stack.
Start with `--max-steps 2 --gradient-accumulation-steps 1 --log-every 1` and a
short sequence before starting a long run.


## Local downloaded Parquet files per training dataset

Each semicolon-separated entry in `--datasets` now accepts an optional sixth field:

```text
repo::config::weight::split::text_field::parquet_dir
```

Omit `parquet_dir` (or use `-`) to keep Hugging Face loading. When it is supplied,
the source reads local files using the packaged Parquet reader; `repo` and
`config` remain descriptive labels and do not cause a Hub dataset lookup.
Weights, text-field selection, token packing, and per-rank data sharding keep
their existing behavior. Existing five-field specifications remain valid.

Example using your downloaded FineWeb-Edu files:

```bash
python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base \
  --datasets "HuggingFaceTB/smollm-corpus::fineweb-edu-dedup::1.0::train::text::/data/fineweb-edu-dedup/train" \
  --output-dir ./lfm_local_data
```

Different local folders and mixture weights in one run:

```bash
python depth_cli.py train \
  --datasets "fineweb-local::-::0.8::train::text::/data/fineweb/train;other-local::-::0.2::train::content::/data/other/train" \
  --output-dir ./mixed_local_data
```

Mix local and Hub sources by omitting the sixth field on the Hub entry:

```bash
DATASETS="fineweb-local::-::0.8::train::text::/data/fineweb/train;HuggingFaceTB/smollm-corpus::cosmopedia-v2::0.2::train::text" \
  bash run_all_experiments.sh
```

The launcher already forwards `DATASETS` unchanged, including in cache-only
mode; no new shell option is required. The same syntax works with CUDA, NPU,
and CPU. Keep the whole specification quoted, especially when paths have spaces.
Paths cannot contain the specification delimiters `::` or `;`. Relative paths
are resolved from the launch working directory; `~` is expanded.

All `.parquet` files are discovered **recursively** and sorted deterministically.
The specified folder must contain only the intended dataset/configuration/split:
`split=train` labels those files and does not filter filenames or subfolders.
Do not point it at a root containing both training and validation/test files.
Missing or empty folders raise an error; there is no fallback to remote data.
Every distributed worker must see the same files at the same path and in the
same order; keep the folder unchanged during a run.

Without `--cache-train-datasets`, files stream directly from local disk. With
that option (or `cache-datasets --cache-train-datasets`), Datasets prepares an
Arrow cache from the local Parquet files, which can require additional disk space.
Two entries with the same labels but different folders are cached separately.
This avoids downloading those dataset files; model/tokenizer loading and any
Hub-sourced entries still follow their normal network/cache behavior.


## Hugging Face cache-first loading (default)

No extra flag is required. Model weights and tokenizers now attempt
`local_files_only=True` first, during training and checkpoint evaluation.
A missing-file `OSError` or the specific missing-backend tokenizer `ValueError`
permits one normal Hub retry; unrelated runtime/model errors are not retried.
Existing explicit model directories and explicitly offline loads stay local.

Training datasets and validation NLL datasets use this order:

1. An explicit sixth-field local Parquet folder, when supplied.
2. A prepared Hugging Face Datasets/Arrow cache, probed offline.
3. For Hub Parquet sources, raw shards in the Hugging Face Hub cache;
   download a missing shard only when iteration reaches
   it. Files are read locally after download, and subsequent runs reuse them.

This Parquet path downloads one whole missing shard before yielding its rows;
it does not download the entire corpus up front. Downloaded shards consume disk
space. `--cache-train-datasets` still requests all shards and an Arrow cache.
Non-Parquet sources use prepared datasets: cached raw downloads are tried offline
first, followed by normal download/preparation if needed, rather than remote
streaming. This can prepare the whole split before training starts.

The complete resolved Parquet shard list is stored in
`<datasets-cache>/cache_first_manifests/` so subsequent runs avoid Hub metadata
lookups for that split. A partial snapshot is never assumed to be the complete
dataset. Cached data and manifests are preferred over checking for newer remote
revisions; remove the relevant manifest if you deliberately want to rediscover
remote shards (prepared dataset caches are still preferred).

Standard cache locations are respected: `HF_HOME`, `HF_HUB_CACHE`,
`HF_DATASETS_CACHE`, and the existing `--dataset-cache-dir` option for Datasets
caches. Set environment variables before starting Python, for example:

```bash
HF_HOME=/data/huggingface python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base \
  --datasets "HuggingFaceTB/smollm-corpus::fineweb-edu-dedup::1.0::train::text" \
  --output-dir ./lfm_cached
```

Explicit `HF_HUB_OFFLINE=1` / `HF_DATASETS_OFFLINE=1` settings are respected;
missing data raises an error instead of forcing network access. All workers need
access to the same cache/data; Hub download locking handles shared downloads.

The downstream `cache-datasets --cache-eval-datasets` task-construction path
also tries offline first. Actual `lm_eval` evaluation retains the harness's
native dataset caching behavior; third-party task code can perform its own
network requests and is not globally patched.

The original README reported syntax and mocked cache-hit/miss, offline,
manifest and fallback checks, without end-to-end Hub I/O. Current tests include
real local-Parquet training/evaluation, while network-dependent datasets and
external Harness tasks remain outside the executed checks in section 20.


## Reducing data-parallel training memory

DDP replicates the entire model, gradients and optimizer on each device. It does
not divide those allocations by device count, and its communication buckets
add overhead. `BATCH_SIZE` remains per device. Increasing the number of GPUs at
fixed per-device batch increases the global batch; it does not reduce activation
memory per GPU. The dense straight-through training path also evaluates every
recursion depth, even if hard routing would skip executions at inference.

Native **ZeRO stage 1** supports AdamW, AdamC, and Muon compositions with
`constant`, `linear`, `wsd`, or `schedulefree_plus`. Ordinary components use
PyTorch's `ZeroRedundancyOptimizer`; ScheduleFree+ uses the owner-sharded
implementation in `depth_cli.py` so its global adaptive-rate statistics and
averaged parameter views remain consistent across workers.
**DeepSpeed stages 2/3** add gradient/parameter sharding and optional CPU offload
with AdamW (see below). The MoR forward and trainer also avoid redundant allocations.

| Setting/change | What it saves | Limits/tradeoff |
| --- | --- | --- |
| `--zero-stage 1` / `ZERO_STAGE=1` | Partitions optimizer state across data-parallel ranks | Parameters/gradients remain replicated; extra parameter broadcasts |
| `--activation-checkpointing` / `ACTIVATION_CHECKPOINTING=1` | Saves internal base-decoder activations through recomputation | More backward compute; recursion inputs/outputs and routing activations still needed |
| DDP gradient bucket views (enabled) | Avoids separate gradient storage after warm-up | Buckets and communication workspaces still exist |
| `--ddp-bucket-cap-mb` / `DDP_BUCKET_CAP_MB` (default 25) | Controls individual communication bucket size | Smaller caps can hurt speed and are not a cap on total bucket memory |
| Sequential weighted sum (enabled) | Avoids explicit `[B,T,K+1,D]` candidate stack and product tensors | Same weighted sum, subject to floating-point summation differences |
| Release training logits/records (enabled) | Stops retaining previous-step outputs into the next forward | Does not remove logits needed for the current LM loss |

To retain the default AdamC + ScheduleFree+ and enable training validation on
two GPUs, add these settings to your existing launch command (retain its plan,
filter, output directory and other training settings):

```bash
NUM_DEVICES=2 ZERO_STAGE=1 \
  ZERO_OFFLOAD_OPTIMIZER=none ZERO_OFFLOAD_PARAMETERS=none \
  OPTIMIZER=adamc LR_SCHEDULE=schedulefree_plus \
  VALIDATION_EVERY=512 TRAIN_VALIDATION_MAX_TOKENS=4096 \
  bash run_all_experiments.sh
```

For direct training use `--num-devices 2 --zero-stage 1 --optimizer adamc
--lr-schedule schedulefree_plus --validation-every 512`. Native stage 1 has no
CPU offload. Stage 2/3 ScheduleFree+ remains unsupported.

**ScheduleFree+ state and communication.** Each parameter has one deterministic
owner, using largest-first balancing by element count. Its owner stores `x`, `y`,
`z` and Adam moments (or Muon momentum). Matrices stay whole for Muon. Parameters
and DDP-averaged gradients remain replicated. Each owner contributes only its
parameters to the L1 gradient norm and the gradient/iterate inner product; these
contributions are **summed**, without dividing by the number of workers. The
trainer already averages the accumulated objective across workers. Thus stage 1
uses the same ScheduleFree+ equations, LR caps, component ratios and precision
policy as stage 0, up to floating-point reduction order.

Updated training weights `y` are broadcast after every optimizer update. Every
rank participates in the switch to averaged `x` for validation/checkpoints and
in restoring `y` afterwards. All ranks evaluate disjoint complete chunks; only
rank zero writes logs and files.
`ZERO_BUCKET_SIZE` limits the packed parameter-broadcast buffer in elements;
a larger individual tensor is broadcast directly. It is not a total memory cap.
Unused parameters and workers with empty optimizer shards are supported. Separate
teacher optimizers remain on their existing replicated update path.

Consolidated checkpoints contain all optimizer states on CPU. Resume loads only
the current worker's owned tensors onto its device. Stage 0/1 use the same
optimizer checkpoint layout, so switching between them does not itself require
resetting ScheduleFree+. Existing data-stream/world-size/configuration checks
still apply. Full host-memory consolidation/loading and parameter broadcasts are
additional costs; no accelerator speedup or memory saving is claimed here.

The bundled offline test uses two processes with file-backed test collectives.
It checks AdamC/AdamW/Muon, caps, mixed component schedules, BF16 FP32 masters,
unused parameters, empty shards, averaged validation, failed validation/saves,
and checkpoint continuation against an unsharded reference. It explicitly
emulates gradient averaging and uses ordinary replicated optimizers for the
non-ScheduleFree+ components; it is not a live DDP/ZeRO backend test. Run the
included real Gloo/DDP test on a host permitting sockets before a long run:

```bash
OMP_NUM_THREADS=1 SF_RUN_GLOO=1 \
  python -m unittest discover -s tests -p 'test_schedulefree_zero1.py' -v
```

The live test exercises PyTorch DDP and ordinary ZeRO-1 components too. This
workspace could not initialize Gloo (`Operation not permitted`); CUDA/NCCL and
Ascend/HCCL have not been executed.

Two-GPU stage-1 run with an explicit Muon/AdamW and constant-rate selection:

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_DEVICES=2 ZERO_STAGE=1 \
  OPTIMIZER=muon_adamw LR_SCHEDULE=constant \
  ACTIVATION_CHECKPOINTING=1 BATCH_SIZE=1 \
  bash run_all_experiments.sh
```

Direct invocation:

```bash
CUDA_VISIBLE_DEVICES=0,1 python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base \
  --num-devices 2 --zero-stage 1 --activation-checkpointing \
  --optimizer muon_adamw --lr-schedule constant \
  --batch-size 1 --gradient-accumulation-steps 8 \
  --output-dir ./lfm_zero1
```

`--zero-stage 0` remains the default. Stage 1 requires multiple workers.
Ordinary-schedule components require a PyTorch installation providing
`torch.distributed.optim.ZeroRedundancyOptimizer`; ScheduleFree+ does not wrap
that optimizer. Both preserve backbone/router/ReZero learning rates and zero
weight decay for ReZero gates. Explicit Muon selections require `torch.optim.Muon`. State is assigned at whole
parameter granularity, so large embeddings/matrices can make memory savings
uneven across ranks. CUDA and CPU/Gloo use native distributed APIs; Ascend/HCCL
memory options need validation against your installed torch_npu version.

For balanced state partitioning, optimizer-state memory can approach `O/N` per
rank instead of `O`, but total memory is closer to `P + G + O/N + A + C`, where
P is parameters, G gradients, A activations and C communication/runtime memory.
This is an estimate, not a measured saving. Muon typically has less optimizer
state than AdamW; ScheduleFree+ adds three master iterates to either family.
Reducing per-device batch/sequence length and checkpointing activations can be
more useful when recursive activations dominate. Increase gradient accumulation
if you need to preserve the effective batch after reducing per-device batch.

Checkpoint recomputation surrounds only each **base decoder invocation**, using
non-reentrant PyTorch checkpointing and RNG preservation. It never replays the
outer MoR routing/controller calls, avoiding duplicated routing records. Model
implementations must not mutate hidden recurrent/cache state during these calls;
`use_cache=False` remains enforced. Check numerical behavior for custom backbones.

For native stages 0/1, every rank consolidates optimizer state before saves; rank 0 writes
the usual model+optimizer `.pt` file. Evaluation and the existing shell restart,
skip and resume paths retain the same file format. Checkpoint consolidation and
loading need enough host memory for the full optimizer state and may create a
transient memory peak. Ordinary resume with stage 0 or 1 requires the same
optimizer algorithms and parameter groups. To change algorithms, use
`--reset-optimizer-on-resume` / `RESET_OPTIMIZER_ON_RESUME=1` as described in
section 9; all optimizer states then start fresh using current settings.

### DeepSpeed stages 2/3 and CPU offload

The stage-3 instructions in this section apply to **T-BOLT only**. Added comparison
ports reject ZeRO-3. Stage-2 comparison-port execution still needs target-GPU
validation; the current CPU checks do not establish DeepSpeed correctness.

Install a current DeepSpeed build compatible with your CUDA/PyTorch environment:

```bash
pip install deepspeed ninja
ds_report
```

CPU optimizer offload uses **DeepSpeedCPUAdam in AdamW mode**. Its C++ extension
must build/load successfully; the CUDA toolkit, host compiler and PyTorch need
to be compatible. This source calls the DeepSpeed engine directly, without HF
Trainer or Accelerate. It requires the public `set_gradient_accumulation_boundary`
and ZeRO leaf-module APIs. Missing DeepSpeed does not affect native stages 0/1.

Start with stage 2 and optimizer offload:

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_DEVICES=2 DEVICE=cuda \
  ZERO_STAGE=2 OPTIMIZER=adamw LR_SCHEDULE=constant ZERO_OFFLOAD_OPTIMIZER=cpu \
  ACTIVATION_CHECKPOINTING=1 RUN_EVAL=0 \
  OUTPUT_ROOT=./paper_zero2_cpu bash run_all_experiments.sh
```

For parameter sharding and both kinds of CPU offload:

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_DEVICES=2 DEVICE=cuda \
  EXPERIMENT_SUITE=tbolt ZERO_STAGE=3 OPTIMIZER=adamw LR_SCHEDULE=constant \
  ZERO_OFFLOAD_OPTIMIZER=cpu ZERO_OFFLOAD_PARAMETERS=cpu \
  ACTIVATION_CHECKPOINTING=1 RUN_EVAL=0 \
  OUTPUT_ROOT=./paper_zero3_cpu bash run_all_experiments.sh
```

Direct invocation (any positive GPU count, including 1):

```bash
python depth_cli.py train \
  --model LiquidAI/LFM2.5-350M-Base --device cuda --num-devices 2 \
  --zero-stage 3 --optimizer adamw --lr-schedule constant \
  --zero-offload-optimizer cpu --zero-offload-parameters cpu \
  --activation-checkpointing --dtype bfloat16 \
  --batch-size 1 --gradient-accumulation-steps 8 \
  --output-dir ./lfm_zero3_cpu
```

| CLI option | Shell variable | Default / effect |
| --- | --- | --- |
| `--zero-stage 2` | `ZERO_STAGE=2` | DeepSpeed shards gradients and optimizer state; weights remain replicated |
| `--zero-stage 3` | `ZERO_STAGE=3` | DeepSpeed also shards weights; gathers a recursive layer when needed |
| `--zero-offload-optimizer cpu` | `ZERO_OFFLOAD_OPTIMIZER=cpu` | Default `none`; stage 2/3 moves optimizer state and computation to CPU |
| `--zero-offload-parameters cpu` | `ZERO_OFFLOAD_PARAMETERS=cpu` | Default `none`; stage 3 only, stores weight shards on CPU |
| `--zero-pin-memory` | `ZERO_PIN_MEMORY=1` | Default off; faster transfers may cost extra locked host memory |
| `--zero-bucket-size 5000000` | `ZERO_BUCKET_SIZE=5000000` | Elements, not bytes; controls communication buffers; not a total VRAM cap |

Stages 2/3 **require `--optimizer adamw --lr-schedule constant` /
`OPTIMIZER=adamw LR_SCHEDULE=constant`**. The default AdamC and ScheduleFree+
selection is not silently replaced. Backbone, router and ReZero learning rates
remain separate, and ReZero weight decay remains zero. Without optimizer
offload, the engine uses PyTorch AdamW with `foreach=False`; CPU offload uses
DeepSpeedCPUAdam. DeepSpeed owns backward scaling, clipping, accumulation,
overflow handling and optimizer updates; it is never wrapped in DDP.
`DDP_BUCKET_CAP_MB` applies only to native training.

BF16/FP16/FP32 follow `--dtype`. DeepSpeed native mixed precision converts
**all model parameters, including ReZero gates**, to the selected model dtype;
Adam master weights/state stay FP32. Recursive update arithmetic and budget
projection still use FP32. Native training's FP32 gate storage is unchanged.
Use FP32 if full precision gate storage is required. FP16 uses DeepSpeed's
dynamic loss scaling and can skip updates on overflow; BF16 requires capable GPUs.

Each recursive decoder wrapper is a ZeRO-3 leaf module: its weights are gathered
together while its repeated base-layer calls and checkpoint recomputation run.
This avoids inserting conflicting sharding hooks between recursive invocations.
Gate metrics explicitly gather only the gate tensors on all ranks. No training
code calls `.to()` on partitioned router parameters. Leaf granularity means a
whole decoder layer still needs to fit on a GPU, along with activations and
communication buffers. Tied embeddings or large heads may set a larger minimum.
Prefetch, parameter persistence and communication overlap are disabled by default
to favor memory savings. CPU offload trades GPU memory for RAM and transfer time.

**Loading and saving limits:** pretrained weights and MoR wrappers are initially
loaded on CPU on each rank. Stage 3 partitions this CPU model with `zero.Init`
**before** engine device placement, avoiding a whole-model GPU initialization.
Full-model **host RAM per rank** is still needed at startup; this implementation
does not implement shard-by-shard Hugging Face loading. Final FP32 reconstruction
also needs substantial additional host RAM on rank 0 and disk space for both
weights and optimizer shards. Training activation memory is not sharded by ZeRO;
smaller per-device batches/sequences and activation checkpointing still matter.

**Checkpoints and resume:** all ranks write `deepspeed_checkpoints/<tag>/`.
Periodic `checkpoint-<step>.pt` files are small resume markers, published only
after the collective save finishes; they are not evaluation weights. Resume with
`--resume-from-checkpoint checkpoint-<step>.pt`, or let shell `AUTO_RESUME=1`
select the newest marker. Keep the marker and its sibling
`deepspeed_checkpoints/` together, on storage shared by all ranks/nodes.
Resume requires matching GPU world size, stage, offload, precision, batch,
optimizer groups/rates, base model configuration. Native and DeepSpeed
optimizer checkpoint formats are not interchangeable; use a new output root
when changing backend or settings. New checkpoints restore every rank's source
cursors, packing buffers and mixing/model RNG state, under the exact-continuation
requirements in section 9. Model, optimizer, data and rank settings must match.

After the last update, rank 0 reconstructs a portable **`final.pt`** from the
saved FP32 optimizer shards on CPU. It contains the usual model metadata and
works with the existing evaluation command without DeepSpeed. Training resume
from `final.pt` additionally needs the DeepSpeed shard directory and loads the
full CPU export; prefer the lightweight periodic marker. A final-step resume
marker is written before export so a failed export can be retried without
repeating completed updates. `final.pt` appears only after a successful atomic
write, preserving shell skip and post-finalization-abort recovery behavior.

`MAX_STEPS` still counts microbatches. Full and final partial accumulation windows
are normalized once; boundaries are explicit even after resume. A single-GPU
DeepSpeed run also launches torchrun to initialize the process group. With one
GPU, sharding alone gives no division across devices, but CPU offload can help.

The new engine path is CUDA-only. Existing Ascend NPU training remains available
with native stages 0/1; DeepSpeed + Ascend is rejected explicitly. Evaluation
uses replicated models across selected devices, not parameter sharding. Each
replica must fit on one device, so a model that fits only through stage-3
sharding may require `RUN_EVAL=0` and a separate evaluation environment. Dataset
local-cache-first loading, local Parquet overrides, `CACHE_TRAIN_DATASETS`,
`CACHE_EVAL_DATASETS` and `CACHE_ONLY` retain their existing behavior. Cache-only
mode does not require DeepSpeed or a DeepSpeed-compatible optimizer setting.

### DeepSpeed, pipeline and tensor parallelism

| Approach | Status in this source |
| --- | --- |
| ZeRO stage 1 | Native optimizer-state sharding, including ScheduleFree+ master iterates/moments; no DeepSpeed required; live-backend testing remains outstanding |
| DeepSpeed ZeRO stage 2/3 and CPU offload | Integrated for CUDA + AdamW; stage 2 shards gradients/state, stage 3 also shards weights |
| Pipeline parallel training | Not enabled; requires stage adapters for each backbone, per-microbatch routing/controller state, auxiliary-loss transport and tied-weight handling |
| Tensor parallel training | Not enabled; requires partition rules matching wrapped decoder paths, TP/DP process groups, identical inputs/router randomness within TP groups, and loss/checkpoint handling |

DeepSpeed AutoTP has model-specific presets/plans, but those cannot be assumed
to remain correct after inserting `TBoltDecoderLayer` and the router.
The present rank-based data sharding and seeding are for **data parallelism**;
using them unchanged for tensor parallelism would feed different samples and
routing decisions to ranks computing one logical model. Pipeline execution also
cannot share one mutable controller across simultaneously active microbatches.
TP/PP switches are not exposed. DeepSpeed stages 2/3 use a separate training
engine; stages 0/1 retain the native PyTorch implementation.

References:
- https://docs.pytorch.org/tutorials/recipes/zero_redundancy_optimizer.html
- https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
- https://www.deepspeed.ai/tutorials/zero/
- https://www.deepspeed.ai/tutorials/autotp-training/
- https://deepspeed.readthedocs.io/en/latest/pipeline.html

## 19. Baseline implementations, repositories and fairness

This extends the attached `token_dynamic_depth(20261021-153423).py` with Dense, MoR, ANIRA, PonderLM-3, BUDDY, T-LoopFormer and X-MoD comparison paths. `--method tbolt` selects T-BOLT and preserves the user's routing algorithm. **These are controlled-backbone research ports, not reproductions of the papers' reported benchmark results.** Dynamic baseline ports support Hugging Face Llama (including SmolLM2), LFM2 and Qwen3.5 text blocks. The hybrid adaptations are described below; Dense and T-BOLT retain their broader model-loading scope.

Unzip the entire bundle. Keep all Python modules from the bundle beside the main script; their responsibilities are listed in the Files table.

### What is implemented and which repositories were available

Initial repository source audit: 21 October 2026 (America/Toronto); attached X-MoD source/paper alignment: 23 October 2026; BUDDY paper alignment: 27 October 2026. “Not verified” describes this inspection, not proof that no repository exists. Exact commits and inspected-file hashes are in `upstream_sources.json`.

| Method / CLI name | Public implementation inspected | Comparison implementation and limits |
|---|---|---|
| T-BOLT / `tbolt` | Attached source | Existing projection, teacher-guided routing loss, arbitrary-depth routing and ReZero. Shared evaluation and accounting added. |
| Dense / `dense` | Hugging Face Transformers | Native model, each layer once, no router or T-BOLT auxiliary losses. This is the dense baseline, rather than T-BOLT forced to action 1. |
| [MoR](https://arxiv.org/abs/2507.10524) / `mor` | [Official repository](https://github.com/raymin0223/mixture_of_recursions) | Token-choice router, shared recurrent core, nested active subsets, terminal gating, load balancing and router z-loss. Expert-choice routing, cache strategies and fused serving kernels are omitted. |
| [ANIRA](https://arxiv.org/abs/2602.08864) / `anira` | [Official repository](https://github.com/merlresearch/ANIRA) | Generic upstream early/online routing and depth KL aligned and component-tested on the selected shared backbone. The separate pretrained natural-language latent/adapter architecture is outside this port. |
| [PonderLM-3](https://arxiv.org/abs/2603.02023) / `ponderlm3` | [PonderLM-2 predecessor](https://github.com/LUMIA-Group/PonderLM-2); no official v3 repository verified | Progressive initialization, sampled Jacobi refinement, linear step router, survival-weighted attention/memory, fusion, minimum-ponder penalty and hard halting. Per-forward caches and optional scale-corrected Q/K/V augmentation; no author-v3 parity claim. |
| [BUDDY](https://arxiv.org/abs/2606.09514) / `buddy` | Paper v1 inspected; no official public Git source verified | Prompt-only request planner, corrected STE candidates, multi-budget training, Taylor prior, optional GRPO, batched active requests and historical cache/replay. Shared packed-LM/full-backbone training and hybrid memory remain adaptations; not author-code or benchmark parity. |
| [T-LoopFormer](https://arxiv.org/abs/2609.15160) / `tloopformer` | [Official repository](https://github.com/YuMingQian1234/T-LoopFormer) | Dynamic source routing and time/modulation conventions, combined with the separate launcher's discrete shortcut CE and hidden-state consistency objective. Hard routing and a fully recurrent retained stack are the defaults; shared backbone/training/cache conventions remain. STE is optional. |
| [X-MoD](https://arxiv.org/abs/2609.34212) / `xmod` | [Announced anonymous release](https://anonymous.4open.science/r/X-MoD) | Normalized scalar gates, source top-k/precision/balancing, direct residual gates and summed auxiliary objective aligned. Common finite backbone, padding/training protocol and strict causal evaluation remain adaptations; no capacity-expansion/scaling-law reproduction. |

The official MoR, ANIRA, PonderLM-2 and T-LoopFormer repositories were cloned and relevant code inspected. The common trainer does **not** directly import those incompatible training stacks. Ports and explicit deviations allow shared data and evaluation. `fetch_upstream.py` retrieves the inspected commits for separate native experiments; it never installs dependencies or executes upstream code. It also verifies file hashes.

ANIRA's upstream license is AGPL-3.0-or-later; its source is not vendored here. MoR/PonderLM-2 use Apache-2.0 and T-LoopFormer uses MIT. See the manifest and each repository before redistributing upstream files. No new license is assigned to the user's existing code.

### Concrete CausalLM classes and source-equivalence audit

Each literature method owns one `*_model.py` and one `*_config.py`, as listed
in the Files section. T-BOLT follows the identical layout and common base-class
interface. `MODEL_CLASSES` selects any of the eight peer classes during training
and checkpoint reconstruction; `CONFIG_CLASSES` selects the matching config.

These are research wrappers, not Hugging Face `PreTrainedModel`/`generate`
subclasses. Use the shared evaluator for generation. Checkpoint metadata records
both `causal_lm_class` and `config_class`.

```python
from transformers import LlamaConfig, LlamaForCausalLM
from depth_models.mor_config import MoRConfig
from depth_models.mor_model import MoRForCausalLM
from depth_models.model_registry import MODEL_CLASSES

base = LlamaForCausalLM(LlamaConfig(
    vocab_size=128, hidden_size=64, intermediate_size=128,
    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2))
cfg = MoRConfig(max_executions=4)  # linear router, balance=0.1, z-loss=1e-5
model = MoRForCausalLM(base, cfg)
assert type(model) is MODEL_CLASSES["mor"]
```

Here, **equivalent** would require the same architecture, parameter mapping,
routing decisions, residual updates, losses and execution semantics under matched
configuration and weights. Sharing a method name or a routing formula does not
meet that standard. The Git comparisons below are pinned-source inspections;
no upstream dynamic model has passed full-model numerical parity in this bundle.

| Baseline / CLI | Concrete class | Source compared | Equivalence verdict |
| --- | --- | --- | --- |
| Dense / `dense` | `DenseForCausalLM` | [Transformers Llama, v5.20.2](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/llama/modeling_llama.py) | Native forward delegation; logits and ordinary next-token CE parity checked on tiny Llama. Wrapper API, masking/empty-target behavior and disabled cache differ. |
| MoR / `mor` | `MoRForCausalLM` | [token_choice_router.py, 82c97f2](https://github.com/raymin0223/mixture_of_recursions/blob/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6/model/mor_model/token_choice_router.py) | **Token-choice core aligned and differential-tested**; retained shared-core topology, common training/scoring and hybrid adapters prevent full-model equivalence. |
| ANIRA / `anira` | `ANIRAForCausalLM` | [modeling_adaptive_compute.py, 38cc6a3](https://github.com/merlresearch/ANIRA/blob/38cc6a3a05e945c86495ce6f62e63bf14248670c/src/adaptive_compute/modeling_adaptive_compute.py) | **Generic early/online core aligned and differential-tested**; retained topology, common training/padding and backbone precision prevent full-model equivalence. Not the separate pretrained natural-language architecture. |
| PonderLM-3 / `ponderlm3` | `PonderLM3ForCausalLM` | [PonderLM-2 modeling_llama.py, fa784be](https://github.com/LUMIA-Group/PonderLM-2/blob/fa784bece621b989fb008c59b0fd8d282fa9c73c/src/llamafactory/model/modeling/modeling_llama.py) | **Not equivalent** to PonderLM-2; the adaptive v3 additions change the model. No v3 Git source verified. |
| BUDDY / `buddy` | `BUDDYForCausalLM` | Paper v1, Sections 4–5 and Appendices B–C | **Paper mechanisms aligned, not 100% equivalence**; implementation choices and controlled-comparison deviations are detailed below. |
| T-LoopFormer / `tloopformer` | `TLoopFormerForCausalLM` | [t_loopformer.py, 9d7c689](https://github.com/YuMingQian1234/T-LoopFormer/blob/9d7c689fbc02efeee97c811abc704c0c42e39493/models/t_loopformer.py) and [train.py](https://github.com/YuMingQian1234/T-LoopFormer/blob/9d7c689fbc02efeee97c811abc704c0c42e39493/train.py) | **Source core aligned and differential-tested**; hard routing and AMP-style control precision are the defaults; combined training recipe and common backbone/runtime remain explicit adaptations. |
| X-MoD / `xmod` | `XMoDForCausalLM` | Attached archive `cfc2c9cf…`: `models/Layer/LayerSparsity.py`, `models/base.py`, `models/decoder.py`, attention/RoPE/MLP and trainer | **Attached-source core aligned and differential-tested**; shared backbone/training and causal evaluation prevent full-model equivalence. No public Git commit asserted. |

**MoR.** The pinned token-choice source and its published
[linear/softmax configuration](https://github.com/raymin0223/mixture_of_recursions/blob/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6/conf/pretrain/250720_pretrain_smollm-360m_rec3_middle_cycle_random_lr3e-3_mor_token_softmax_bal_loss_coeff_0.1_linear_zloss_1e-5.yaml)
are the reference. The default router is a bias-free `Linear(H, R)` with
`Normal(0, backbone.config.initializer_range)` weights. Optional `mlp` and
`wide_mlp` both use bias-free `H -> 2H -> R` with GELU, matching the identical
architectures in pinned [util.py](https://github.com/raymin0223/mixture_of_recursions/blob/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6/model/mor_model/util.py).
The generic `router_hidden_size` must stay 0 for MoR.

Router inputs are divided by `temperature`. In native mode, router logits and
softmax/sigmoid stay in the backbone dtype, without an FP32 softmax cast. Native selection uses `torch.topk(..., k=1, sorted=False)`,
including its backend-dependent tie behavior. Nearly uniform BF16 probabilities
can tie; matching this operation does not guarantee identical ties across
hardware or PyTorch releases.

`mor_gate_scale` is upstream `alpha`: it scales probabilities **before** both
selection and load balancing, and the selected value weights only the terminal
state. With weighted gating the core output is `input + selected_weight *
terminal_hidden`; unweighted gating adds the terminal hidden state directly.
Nested active subsets retain original token positions. MoR's reported expected
block ratio now uses its actual top-1 executions, rather than treating gate
magnitudes as a categorical depth distribution. Resource profiling observes
executed work and unique active decoder weights without changing routing.

| MoR method option | Default | Meaning |
| --- | --- | --- |
| `mor_router_type` | `linear` | `linear`, `mlp`, or `wide_mlp` |
| `mor_router_function` | `softmax` | `softmax`, `sigmoid`, or `random` |
| `mor_balancing` | `loss` | Auxiliary loss or `loss_free` selection bias |
| `mor_gating` | `weighted` | `weighted` or `unweighted` terminal residual |
| `mor_gate_scale` | `1.0` | Explicit alpha; set `0.1` for upstream's fallback sigmoid/random scale |
| `mor_balance_weight` | `0.1` | Multiplier of `R * sum(mean_probability * selection_frequency)` |
| `mor_z_loss_weight` | `1e-5` | Multiplier of `mean(logsumexp(router_logits)^2)`; 0 disables it |
| `mor_warmup_steps` | `0` | Optimizer-step warmup threshold, converted using gradient accumulation |
| `mor_bias_update_rate` | `0.001` | Signed update magnitude for optional native loss-free balancing |
| `mor_retained_block_fraction` | `None` | Exact logical retained-block fraction; cannot combine with parameter-count retention or explicit core size |
| `mor_boundary_fraction` | `None` | Optional total prelude/coda fraction; resolves whole-layer counts and overrides individual boundary counts |

These options go in `--method-options` or a manifest row's `options` object.
`--temperature` is a shared CLI field; `MOR_TEMPERATURE=1.0` exposes it separately
in the shell. The three comparison rows use linear/softmax weighted gating,
zero warmup, balancing loss 0.1 and z-loss 1e-5, as described in section 6.A.
The direct CLI and comparison rows both default to native loss balancing.

Warmup forces maximum depth while `training_microstep < mor_warmup_steps *
gradient_accumulation_steps`, preserving the upstream strict inequality after
incrementing the microstep counter. Evaluation does not advance it. The counter,
loss-free bias and pending counts are saved in the model state. Loss-free bias
changes selection only; terminal weights use the original probabilities.

**Native loss-free state precision.** `router_bias` is initialized explicitly in the
backbone dtype, matching the router. Native BF16 training, module BF16 casts
(including DeepSpeed initialization) and BF16 checkpoint evaluation therefore
use BF16 bias and score addition. Repeated signed `0.001` updates can stop at
`+/-0.5` through BF16 rounding, as in the upstream BF16 recipe; this is not a
clipping rule. `routing_counts` and `routing_microsteps` are int64 buffers and
remain exact under floating-point module casts. Bias updates determine the sign
using integer `sum(counts) - R * counts`, form the increment in FP32 as upstream
does, and accumulate it into the native-dtype bias. Evaluate/resume with the
training dtype to preserve routing precision; deliberately changing dtype can
change ties. Checkpoint loading rejects floating routing counts instead of
silently converting potentially rounded state. No target-aware bias or
post-training threshold fitting is applied.

**Distributed balancing.** Updates occur once per actual optimizer window and
pool valid-token counts across all ranks. Upstream instead averages per-microbatch
ratios locally and manually updates each rank's non-trainable bias parameter;
the inspected ZeRO-2/default-DDP training path does not synchronize those updates.
The port intentionally keeps a single globally balanced policy for the shared
comparison protocol. At one rank with equal valid-token counts per microbatch,
the update signs agree mathematically (floating reduction rounding can still
differ). At multiple ranks or with unequal valid counts, the policies need not
agree. For example, microbatch counts `[1, 0]` and `[1, 2]` give upstream update
signs `[-1, +1]`, but pooled counts give `[0, 0]`.

Direct training
loops using optional warmup/loss-free balancing must call
`model.configure_training(gradient_accumulation_steps=G)` and
`model.on_optimizer_step()` at optimizer boundaries. The CLI does both. Random
routing has no learned router or router losses and cannot use loss-free bias.

**Loss normalization.** Router losses average valid input tokens in each
microbatch. The common trainer divides the combined CE and auxiliary loss once
by the actual accumulation-window size, including a partial final window.
For single-rank, fully labeled, equal-length unpadded batches this gives the same
auxiliary scaling as upstream's `num_items_in_batch / (B*T)` divisor. Applying
that divisor again here would incorrectly divide twice. However, the pinned
Transformers 4.52.4 Trainer counts **unshifted** non-ignored labels over the
accumulation window, with `average_tokens_across_devices=False` by default.
For length `L`, mean next-token CE `C` and weighted router objective `A`, its
accumulated objective is `(L-1)/L * C + A`; this bundle uses `C + A`. Upstream's
auxiliary-to-LM relative weight is therefore larger by `L/(L-1)`: approximately
1.000489 at L=2048 and 1.000978 at the default L=1024. Padding, ignored labels
and unequal microbatches require their actual denominators rather than this
simple factor. This factor comparison assumes the same supervised positions. With the aligned-target protocol, the
default common protocol instead provides separate targets for L inputs with the
same conditioning-prefix mask for every method;
upstream's L-1-position CE and the port's L-position CE are different populations.
The common target protocol and distributed averaging apply to T-BOLT too; no MoR-only loss rescaling is added. Router
auxiliary objectives are absent during evaluation.

**Published settings versus code fallbacks.** The bundle explicitly selects the
published linear/softmax recipe: alpha 1.0, balance coefficient 0.1, enabled z-loss
coefficient 1e-5 and loss-free update rate 0.001. These are not claims about every
missing-field fallback upstream: sigmoid/random alpha falls back to 0.1, the
balance coefficient to 0.01, and enabled z-loss to 0.001. A missing/disabled
z-loss flag can instead mean no z-loss. Optional router changes do not silently
change this bundle's explicit coefficients.

**Initialization and retained scope.** The published run uses SmolLM-360M,
`use_pretrained_weights: false`, and random initialization. This bundle keeps
`INITIALIZATION=pretrained` for **every** comparison method. MoR's retained
prefix selects the lower available layers, but is not the upstream training
recipe or full sharing map. For a fair scratch comparison, set
`INITIALIZATION=random` for the whole suite, including T-BOLT and Dense. The
retained shared-core topology is unchanged as requested; the default backbone
remains LFM2.5-350M-Base. The common optimizer, data, no-persistent-cache scoring
and hybrid backbone adaptations also remain. Expert-choice routing, other
sharing maps and KV-sharing/cache/serving variants are outside this token-choice
comparison.

**Padding, positions and attention.** The port excludes padding from routing,
probability/frequency statistics, z-loss and attention; upstream includes all
`B*T` positions in its routing objectives. This distinction applies to **right
padding as well as left padding**. The port uses per-row valid-token positions
and gathers each row's corresponding RoPE embeddings. Upstream compaction gathers
RoPE from `emb[0]` at the selected original indices; its new compact `arange`
position IDs do not replace those supplied embeddings. Ordinary unpadded/right-
padded valid positions agree, whereas left padding, internal gaps or custom
per-row positions can differ. A constant position offset alone preserves standard
RoPE relative attention in exact arithmetic; it does not imply a changed output.

The port preserves causal attention and correct original-row indexing. The
upstream 2D float-mask path can become noncausal or fail under pinned SDPA, and
fails with eager's 4D indexing. A supplied proper 4D causal mask does work for
batch size 1 under SDPA/eager; the inspected compaction branch fails for batch
size 2. Thus causal agreement is not exclusive to FlashAttention-2. Per-row
SDPA and padded-batch FA2 have the same mathematical attention only with matched
Q/K/V, selected tokens, positions, masks and dropout behavior; GPU bit parity
has not been established. These mask/indexing bugs are deliberately not copied.
The shared hybrid adapter prevents NaNs at fully masked padding queries in eager
attention without changing valid-token causal access.
Isolated FP32/BF16 core checks use the actual pinned upstream class body with
identical routers and toy causal blocks; they establish the tested routing/loss
behavior, not full-model bit parity, GPU parity, or published benchmark results.

**ANIRA.** The reference is the generic `src/adaptive_compute` implementation
at commit `38cc6a3`. ANIRA-E chooses a token depth before recurrence; ANIRA-O makes
online halting decisions. The separate pretrained natural-language architecture
is outside this port. Source code and initialization are pinned in
`upstream_sources.json`.

**Recurrent architecture.** With `anira_weight_sharing=true`, `core_layers=1`
selects a single shared decoder layer, matching the generic upstream core
structure. `core_layers=0` retains the available middle stack, or the
first-prefix stack closest to `retained_decoder_fraction`; the default comparison
categories retain that stack to control the decoder-parameter budget. This is an
explicit common-backbone adaptation. Retention selects the **first** middle
layers, not an importance-ranked subset.

With `anira_weight_sharing=false`, set `core_layers=max_executions` and omit
`retained_decoder_fraction`. Each iteration executes one distinct retained middle
layer. This supplies the upstream separate-layers topology without cloning or
silently adding parameters. The backbone must have enough middle layers. It is
an optional architecture experiment, not an automatic replacement for any
calibration row. Boundary layers, actual per-layer work and unique active decoder
parameters are included by the common accounting hooks.

**Router and initialization.** Both variants use affine LayerNorm,
`Linear(H, intermediate_size)`, the backbone activation, and a final biased Linear.
The first projection follows the backbone's `mlp_bias`; early logits are centered.
`router_hidden_size` must be 0. Both variants have a learned input RMSNorm with
FP32 statistics; early routing precedes it and online routing follows recurrence.

`anira_router_init=auto` selects `warm_start` for pretrained backbones and
`scratch` for random initialization. Warm start follows the generic trainer's
missing-router initialization: projection std 0.02; early output biases -5 with
+5 at the final depth; online output bias -10. Ignoring the small random logits,
the depth-8 early probability of full depth is about 99.968%, and the online
per-step halting probability is about 0.0000454. These are strong preferences,
not hard constraints. Scratch uses `initializer_range` and zero Linear biases.
Either can be selected explicitly. Loading an HF pretrained backbone still does
not reproduce the upstream non-adaptive recurrent checkpoint itself.

**Precision and passthrough.** The default `anira_routing_precision=float32`
upcasts router outputs before routing/control operations: Gumbel sampling,
softmax, cumulative survival, online thresholds/sigmoid and depth KL use FP32.
The temperature buffer also remains FP32 across model dtype/device moves.
The complete passthrough expression is evaluated before converting its result
to the incoming residual-state dtype; the straight-through gate is not prematurely
cast to the decoder output dtype. Exited valid tokens retain their frozen state
and remain available as attention context. The outer residual is preserved.

`native` selects native working-dtype controls for source-component experiments.
It does not emulate the upstream CUDA AMP runtime. In particular, the generic
upstream trainer normally has FP32 parameters/states plus BF16 autocast; the
shared comparison CLI loads the selected backbone dtype directly. FP32 routing
controls with native BF16 backbone weights are a deliberate common-runtime
adaptation, not full mixed-precision parity. Native BF16 thresholds have reduced
resolution. The alleged nonzero straight-through gate leakage was **not** observed
in the audited BF16 arithmetic; the measured issue was a gate-cast gradient
difference under autocast, now resolved in the tested fixture. CUDA was not tested.

Both variants execute all configured iterations in training and no-cache
evaluation, as the generic source does without depth-aware caching. For shared
stacks each iteration executes every retained core layer; the unshared option
executes its corresponding single layer. Logical active depth can decrease while
executed work stays dense. The common profiler counts executed Linear/attention
work; logical depth alone is not a measured compute saving.

**Depth KL, labels and evaluation.** The port applies forward `KL(p || prior)`
with the source's final log-softmax/exp normalization and online `log(p+1e-10)`
smoothing. `valid` excludes padding and remains the fair-comparison default.
`all` averages over B×T positions, matching the generic source reduction only.
`labeled` selects valid positions whose unshifted labels are not -100; it is a
label-position regularizer, also used by the separate natural-language path.
`next_token` follows the supplied target alignment: with ordinary `labels` it
selects valid adjacent predictor/target pairs using `labels[t+1]` and excludes the
final position; with `next_token_labels` it selects valid input positions with
non-ignored aligned targets, including the final position. `labeled` treats the
supplied target array as position-aligned. Without targets, `labeled` falls back
to valid positions and `next_token` uses valid adjacent pairs. Empty populations
produce differentiable zero.

With labels, ANIRA's `total_loss` now includes weighted KL in **both training and
evaluation**, matching the generic upstream model API; `task_loss` is CE and
`auxiliary_losses["depth_kl"]` is the weighted term. Without labels, evaluation
returns logits and routing diagnostics without a labeled objective. The shared
CLI validation/benchmark scorer uses logits and reports **CE-only NLL/perplexity**
for every method, with weighted KL separately in `routing/depth_kl`. It does not
rank a method's CE+KL against another method's CE. ANIRA's evaluation total loss
and CE-only perplexity are intentionally different measurements.

**Accumulation and optimizer fairness.** The shared trainer averages
`CE + compute_regularizer × KL` once over the actual accumulation window,
including a partial window. In the inspected generic HF 4.51.3 path, unshifted
label counting plus acceptance of loss kwargs produces, for G equal-sized fully
labeled packed microbatches of length L, accumulated gradients corresponding to
`(L-1)/L × mean CE + G × compute_weight × mean KL`. That G-dependent scaling is
not copied into the common trainer. Generic task scripts use G=1; the separate
natural-language launchers can use larger accumulation and have their own loss
path. Do not assume the two trainers' coefficients are numerically interchangeable.

The input RMSNorm now belongs to the backbone parameter group in both native and
DeepSpeed group construction; only the router uses the router learning rate.
The optimizer, learning rates and weight decay remain common experimental
controls for T-BOLT and literature methods. Upstream's special depth-router
weight-decay/bias/norm grouping and its omission of the online gate from that
special finder are not silently imposed on this shared optimizer. Original
optimizer defaults therefore remain a documented training-recipe difference.

**Padding, positions and attention.** The common valid-token protocol remains:
padding is excluded from routing/accounting, recurrent padding states are frozen,
and valid queries cannot attend to pad keys. Boundary MLPs still execute on pad
positions. Both Llama and hybrid attention adapters provide a safe self edge for
invalid queries and then discard their attention output, preventing all-masked
softmax rows. Llama now actually honors `eager` versus `sdpa`; other backends are
rejected rather than silently substituted. Both are causal. GPU kernel bit parity
has not been established.

`anira_position_mode=absolute` supplies 0…T-1, matching generic direct forward;
`valid` retains common padding-aware positions. A constant offset for contiguous
left padding preserves fixed-RoPE relative positions mathematically, but rounding,
dynamic RoPE or internal gaps can change results. Upstream generation can itself
supply padding-aware positions. Neither position option nor `anira_kl_mask=all`
recreates upstream padded-state evolution or the CLRS collator. These are explicit
fair-comparison conventions, not claims of full padded-model equivalence.

| ANIRA method option | Default | Meaning |
| --- | --- | --- |
| `anira_variant` | `early` | ANIRA-E (`early`) or ANIRA-O (`online`) |
| `anira_weight_sharing` | `true` | Shared core; false requires `core_layers=max_executions` and no retained fraction |
| `anira_router_init` | `auto` | `auto`, `scratch`, or `warm_start` |
| `anira_routing_precision` | `float32` | FP32 controls, or `native` for working-dtype component experiments |
| `anira_position_mode` | `valid` | Padding-aware positions, or `absolute` sequence indices |
| `prior_base` | `2.0` | Normalized exponential prior; 1 gives uniform |
| `anira_depth_prior` | `null` | Positive normalized list of length `max_executions`; overrides `prior_base` |
| `compute_regularizer` | `0.01` | Multiplier of forward depth KL |
| `anira_inference_mode` | `argmax` | Early inference: `argmax`, rounded `mean`, `median`, or `cumulative_threshold` |
| `anira_cumulative_threshold` | `0.5` | Threshold in (0,1) for early cumulative-threshold inference |
| `anira_kl_mask` | `valid` | `valid`, `all`, `labeled`, or `next_token` |

Pass options through `--method-options` or a manifest row's `options` object.
For a shared single-layer structural experiment, use `{"core_layers":1}`.
For three separate recurrent layers, use `--max-executions 3` with
`{"anira_weight_sharing":false,"core_layers":3}`. These examples require adequate
backbone depth and no retained fraction; reprofile them before comparing budgets.
The shared `--temperature` affects early Gumbel-softmax only.

The three suite rows remain early, depth 2, prior base 2, regularizer
0.10/0.03/0.01, and retained fractions 0.50/0.75/1.00. They now explicitly select
auto initialization, FP32 controls, shared weights and valid-token KL. They are
**uncalibrated candidates**, not a published recipe. The distinct natural-language
launcher uses depth 8, prior base 1.01, coefficient 0.1 and early temperature 0.1.

**Remaining architecture scope.** The repository's
[natural-language implementation](https://github.com/merlresearch/ANIRA/blob/38cc6a3a05e945c86495ce6f62e63bf14248670c/natural_language/adaptive_retrofitted_llama/modeling_adaptive_retrofitted_llama.py)
uses a separate latent state and a learned adapter over `[state; prelude]` at each
recurrence. Its pretrained recurrent checkpoint, initialization and output path
define a different architecture; these are not components of the generic core.
Hybrid LFM2/Qwen3.5 blocks and retained-stack comparison rows remain adaptations.
Depth-aware KV caches/cached serving are outside the common runtime. Label results
**generic ANIRA-E/O on the common backbone**; do not claim 100% upstream model,
CUDA AMP, natural-language model or published benchmark reproduction.

**PonderLM-3.** The inspected reference is the complete 19-page
[arXiv v2 paper, 10 March 2026](https://arxiv.org/pdf/2603.02023v2), plus the
[pinned PonderLM-2 source](https://github.com/LUMIA-Group/PonderLM-2/tree/fa784bece621b989fb008c59b0fd8d282fa9c73c).
The predecessor supplies stage initialization, interleaving, repeated positions,
Jacobi refinement plus a final pass, and direct hidden feedback. It is not v3
author code. The port does not claim complete author-code or benchmark parity.

| Mechanism | Implemented convention and limits |
| --- | --- |
| Router | Bias-free `Linear(H,K+1)`, normal `initializer_range` initialization; FP32 softmax and tail probabilities, with observed-token survival exactly one. Router initialization remains unspecified by the paper. |
| Slot indexing | Inputs `[e,h0,...,h(K-1)]` receive `[1,w1,...,wK]`, so inserting h(k-1) requires survival of execution k. Figure 7 appears offset; its literal labels omit a slot for wK, although sK still contributes to other tails and fusion. Author clarification is still needed. |
| Router timing | Each parallel pass uses the previous router outputs, then recomputes probabilities from its new step-0 states. Final fusion and CE proxies use the latest probabilities. Finite iterations need not equal the fixed point. |
| Warm-up | K progressive initialization passes. `ponder_warmup_mask=router` applies survival masks; `unmasked` is an explicit predecessor-style diagnostic. Adaptive warm-up masks are not specified by the v3 paper. |
| Jacobi schedule | Training samples 2 or 3 CPU-RNG refinements, then performs a final pass. With `random_jacobi_iterations=false`, use fixed nonnegative `jacobi_iterations`. Evaluation always uses the fixed count. Latents remain differentiable. |
| Embedding scaling | `auto` scales observed embeddings only with the shared `initialization_recipe=ponderlm2`. Pretrained and ordinary HF scratch inputs remain unscaled. Explicit `predecessor`/`none` overrides are available. Predecessor scaling uses the embedding-dtype tensor square root, including BF16 rounding; latent feedback is never rescaled. |
| Fusion precision | FP32 probability-times-hidden products and FP32 cumulative sums are shared by final fusion, every partial CE proxy and sequential inference. Cast the integrated result to hidden dtype before the LM head. Hard pruning truncates without renormalization. |
| Sequential evaluation | `ponder_eval_mode=cached` processes executed expanded positions once with per-forward KV/hybrid caches. `recompute` is a numerical reference. Neither mode persists cache state across independent shared scoring calls. |
| Parallel evaluation | `ponder_eval_mode=jacobi` runs deterministic parallel refinement with zero survival for w below the threshold, exact negative-infinity attention-key exclusion, and truncated fusion. It omits the training penalty. Masks use previous-pass probabilities; final fusion uses updated probabilities. This is an approximation/diagnostic, not confirmed author evaluation code. |
| Hybrid history | Full convolution shifts and DeltaNet decay/write transitions use `(1-w)*old+w*candidate`. Zero survival leaves history unchanged; unit survival recovers the native transition. Fractional state interpolation remains a port-specific hybrid extension. |
| Supervision | Default `ponder_penalty_population=supervised` uses the exact target mask for CE and selection; `valid` is an explicit ablation. Padding and unsupervised conditioning positions are excluded by default, equally with the shared LM objective. |
| Distributed penalty | `global` gathers the current distributed microbatch, token-weights CE and scales local selection derivatives for averaged rank gradients. It does not pool the gradient-accumulation window. `local` is an ablation. |

**Penalty conventions and the high-CE limitation.** The published proxy remains
`rho=sigmoid(-10*(CE-0.5))`, evaluated stably in FP32. The paper does not supply
finite-set rounding or a numerical lambda. Class lambda is 0.01; the matrix
candidate uses 0.10. Let `m=N*max(rho[k]-rho[k-1],0)` be the requested token mass:

| `ponder_penalty_rounding` | Definition |
| --- | --- |
| `floor` (comparison default) | Mean of the lowest floor(m) survival scores; empty selection contributes exactly zero. This preserves the explicit finite-set interpretation without inventing a different CE mapping. |
| `fractional_mean` | Include a fractional boundary element and divide by m. For 0<m<1 this equals the minimum survival score, regardless of how tiny m is. This discontinuity is exposed rather than hidden. |
| `fractional_mass` | Use the same fractional numerator but divide by max(1,m). It agrees with the fractional mean for m>=1 and shrinks continuously to zero for sub-token mass. This is a disclosed modified-objective ablation, not an author-verified fix. |

At CE near 2.7, the default floor penalty can remain identically zero even with
524,288 eligible tokens. A necessary, insufficient condition for selecting one
token is `CE <= 0.5+log(N-1)/10`: about 1.817 for N=524,288, or 1.164 for N=769.
The actual requirement is `N*(rho[k]-rho[k-1])>=1`. Do not claim lambda supplies
effective compute control when selection is empty. Training logs include each
partial CE, rho, requested depth mass, total requested/selected mass, active-depth
count, empty-selection indicator and unweighted penalty. The paper formula alone
cannot resolve this issue without an additional author-specified convention;
the default suite does not silently retune its sigmoid or replace its objective.

**Attention augmentation.** `ponder_attention=augmented` compensates the original
Q channels for the enlarged head dimension, then appends the log-survival bias
channel and zero value channels. Padding to a multiple of eight is included in
the compensation and work meter. This repairs Appendix A's missing scale factor.
Both eager and SDPA paths are supported; floating-point/kernel differences remain.
The default `bias` path uses the direct main-text equation. CUDA/FA2 performance
and bitwise parity have not been established.

**Scratch reproduction versus the shared comparison.** Pretrained initialization
remains the default for all methods. For a separate matched scratch experiment,
select a Llama backbone and set the recipe globally:

```bash
MODEL=HuggingFaceTB/SmolLM2-360M \
INITIALIZATION=random INITIALIZATION_RECIPE=ponderlm2 \
OUTPUT_ROOT=./scratch_ponder_recipe bash run_all_experiments.sh
```

Every method then gets the predecessor's backbone distribution: FP32 sampling
from normal std sqrt(2/(5H)), truncated at +/-3 std; attention output and MLP
down projections additionally divide std by sqrt(2L). The backbone uses
RMSNorm epsilon 0.1 and untied embeddings. Padding embeddings are zeroed.
This recipe rejects hybrid architectures, pretrained initialization and an
`INITIALIZATION_STD` override. The `hf` recipe preserves normal shared behavior,
including the optional common std override. Profiles and BUDDY priors cannot mix
recipes. The scratch recipe is available to all peers; enabling it is not a
claim to reproduce the original corpus, tokenizer, model size or training run.

**Evaluation and reporting.** Sequential cached evaluation is the primary
comparison. To bracket approximation effects on the *same* new checkpoint:

```bash
python depth_cli.py evaluate --checkpoint path/to/final.pt \
  --validation-datasets wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text \
  --skip-downstream --eval-method-options '{"ponder_eval_mode":"jacobi","jacobi_iterations":8}' \
  --output-file ponder_jacobi8.json
```

`--eval-method-options` accepts only model-approved controls, never a changed
ponder depth or weight shape. Effective configuration and overrides are recorded
in the result; cached/recomputed/Jacobi reports must use distinct output paths.
The predecessor's no-cache scoring runs parallel refinement; the v3 paper's
downstream-protocol statement does not establish its exact internal forward path.

`routing/ponder_total_steps` includes step 0;
`routing/ponder_additional_steps` subtracts it. Both are exported to comparison
CSV, alongside `routing/ponder_sequential_execution`. For this full-backbone
port, total steps equal `routing/logical_block_ratio`. In training/Jacobi mode
they describe the inferred routing policy; they are not the number of executed
parallel passes or measured FLOPs. `routing/ponder_parallel_passes` records the
parallel forward count, and the work meter counts physical projection/attention
work even for hard-masked positions. The paper's Figure 5 step caption conflicts
with its 3.55 value under K=3; the report retains explicit units.

The high-category candidate retains K=1, lambda=0.10, `floor`, and cached
evaluation. Current experiment definitions are listed in section 6.
Full-backbone active-parameter fraction is 1. Category names remain
uncalibrated targets; never certify resource matching from the logical step
count alone. Hybrid scalar/scan work remains outside the partial matmul counter;
measure device work and latency separately. Start fresh schema-8 runs.

**BUDDY.** The inspected reference is the 23-page arXiv v1 paper, including
Figure 3, Sections 4–5 and Appendices B–C/D.7; its SHA256 is in
`upstream_sources.json`. No author Git implementation was verified. These are
paper mechanisms on the common backbone, **not 100% author-code equivalence or
reproduction of the paper's benchmark results**.

**Planner and request boundary.** `buddy_routing="request"` is now the default.
The planner applies Linear → SiLU → Linear to each feature token, then mean-pools
scores over the **prompt only**. This follows Figure 3/Appendix C.2; Section 4.2.3
also describes pooling first, so that ordering ambiguity is disclosed. Width is
32 by default (`--router-hidden-size` overrides it). The feature projection is
captured from the actual block, with no duplicate projection or extra hidden-state
branch. GQA heads are flattened without duplication. Scores/softmax use FP32;
Normal(0, backbone initializer_range), zero biases, mean pooling, stable
lower-index ties and the exact softmax STE Jacobian remain specified port choices.

Labeled request calls require a nonempty contiguous `prompt_mask` or a saved
positive `conditioning_tokens`. Prompt-internal labels must be −100. The shared
CLI applies that mask to **every method**. No response token is pooled into the
request planner or the GRPO predictor. One route applies to the prompt and
teacher-forced response during training; inference prefills the prompt under one
route and reroutes at each decode step, preserving routes already executed.
`buddy_routing="causal"` is an explicit per-token prefix-pooling ablation, not the
paper's default request experiment. Request masks must not pool an entire
unmasked labeled sequence. Direct training examples therefore need
`--conditioning-tokens`, with the same value for T-BOLT and all other comparisons.

**STE and execution.** For a fully skipped request during training, its hypothetical
candidate now executes the real attention+MLP block with real K/V. Those values
are used only for the STE derivative; the hard skip output remains unchanged.
In causal mode, an inactive query restores its own real key and value only on
that query's diagonal; earlier skipped cache positions remain zero. This avoids
the previous MLP-only skipped candidate without globally exposing hypothetical
K/V to active tokens. The hard-forward gate remains binary in BF16. Training
still evaluates dense candidates: sampled logical depth is not a training FLOP
saving. The meter records the projections and attention arithmetic actually run.

Evaluation batches active requests together and gathers their active queries.
Variable query counts are padded to the largest count in that active subbatch;
padded projection/attention work is included in the meter. Skipped attention
positions retain zero K/V in their chronological slots, and valid queries can
see those zero entries. That precise zero-slot mask convention is not fixed by
the paper. Padding queries receive a safe edge and their outputs are discarded.

All-attention backbones support an explicit caller-owned `BUDDYCache` in
`eval()`/`torch.no_grad()`: pass `result.output.past_key_values` with `use_cache=True`
and only new tokens on subsequent calls. Request prefill is followed by
single-token rerouting; causal mode also supports equivalent chunked histories.
Caches belong to one model/request batch. The wrapper does not implement HF
`generate`. The **common benchmark CLI is no-cache for every method**. For request
BUDDY it replays prefixes with the already executed routes fixed, giving the same
attention history without granting BUDDY a cache-only throughput advantage. Task
continuations and greedy generation preserve this history; exceeding the context
window starts a new prefill, explicitly resetting history. `parallel` scoring
does not bypass this request-history rule.

Native LFM2 convolution and Qwen3.5 DeltaNet state retain their native within-request
history. Active requests are gathered, but active hybrid requests may execute
more mixer work than their per-token masks imply. Persistent hybrid BUDDY caches
are rejected; no-cache history replay works across supported backbones. This
adaptation still requires hardware/resource calibration and is not an asserted
paper specification for hybrid models.

**Budgets and feature ablations.** The default feature is layer-0 V, with first/last
layers mandatory. The main count is `round(b * L) - 2`, clamped to the available
middle-layer range. `buddy_min_middle_layers=0` follows the main equation; 1 follows
Appendix C.2's minimum. Small budgets can therefore be exceeded by mandatory/minimum
layers; report measured achieved usage. Ties use half-to-even, a disclosed choice
because the paper does not specify them (e.g. 24.5 rounds to 24).

Training samples one budget per example from `[0.5,0.625,0.75,0.875,1.0]`; the saved
Torch RNG governs sampling. A singleton bank is the fixed-budget ablation. The
three category runs train this same policy and evaluate at 0.50/0.75/1.00. Their
weights can coincide when all training settings/seeds coincide, but all three
runs remain in the unified matrix. `buddy_budget` controls fixed evaluation only.

`buddy_feature_source` accepts `value`, `key`, or `key_value` (K+V sum, requiring
equal feature widths). Keys are actual post-RoPE keys. `buddy_feature_layer` is a
zero-based index; 0 is the main setting, and 1/2/3 expose later-start ablations.
All layers through that feature layer become a mandatory prefix, and the last
layer remains mandatory. The router/prior cover only the intervening routable
layers; this is an explicit convention for the paper's underspecified start-layer
ablation, and it changes minimum feasible usage. Key/K+V require an attention
feature layer. A hybrid feature layer supports its native V/value-proxy path.
`buddy_rotary_precision="native"` preserves the common backbone's arithmetic;
`"fp32"` explicitly enables the shared FP32 rotary multiply/add helper, including
BUDDY's custom attention path. It does not imply every upstream rotary intermediate
or backbone operation is FP32.

**Taylor prior by default in the runner.** `BUDDY_PRIOR_MODE=taylor` calibrates on a
prefix of the same `DATASETS` training stream when a new prior is needed, at
most once per seed per invocation. It reuses the artifact for that seed's three
BUDDY categories and on skip/resume invocations. Default size is 32
sequences of at most 256 inputs. The same dataset specification/seed is used;
different packing length or distributed sharding need not yield identical chunks. This preserves the paper's main prior type and
weight (`buddy_prior_weight=0.1`) without using the held-out validation set.
The paper uses WikiText-2 validation for calibration; copying that choice while
also reporting it as untouched validation would not be a fair comparison here.
`BUDDY_PRIOR_MODE=none` explicitly selects the no-prior ablation. Direct model/CLI
construction cannot automatically acquire calibration data; it needs an artifact
to enable a prior. `BUDDY_PRIOR_FILE` overrides automatic calibration.

The Taylor JSON is a **training calibration artifact**, stored directly under
`TRAIN_ROOT` because it is shared across BUDDY budget categories. It contains
layer-importance scores and calibration provenance. With a training plan, its
filename includes the first 12 characters of the plan hash; without a plan, that
hash suffix is omitted. Final-checkpoint evaluation writes a separate JSON under
`EVAL_ROOT`, named after the budget category and seed:

| Artifact (with `OUTPUT_ROOT=./two_stage_runs`) | Purpose |
| --- | --- |
| `train/buddy_taylor_<plan-hash>_seed1234.json` | Shared Taylor training prior |
| `train/port_buddy_c075_p050_seed1234/final.pt` | Trained BUDDY checkpoint for this category |
| `eval/port_buddy_c075_p050_seed1234.json` | Validation and downstream evaluation results for that checkpoint |

The prior is created before BUDDY training starts, so its presence does not imply
that final-checkpoint evaluation has run. The launcher labels this step
`CALIBRATE BUDDY PRIOR`, reports the prior used by each run, and includes the result
path in its `EVAL` message. Evaluation runs after training succeeds when
`RUN_EVAL=1`; an evaluation-only invocation uses `RUN_TRAIN=0 RUN_EVAL=1` with the
existing checkpoint. Keep the prior in its training location for automatic
resume, or supply its original file explicitly with `BUDDY_PRIOR_FILE`.

```bash
python depth_cli.py buddy-prior --model LiquidAI/LFM2.5-350M-Base \
  --calibration-file train_calibration.jsonl --kind taylor \
  --scope all --normalization rank_zscore --taylor-aggregation mean_absolute \
  --samples 32 --max-length 256 --output-file buddy_taylor.json
BUDDY_PRIOR_FILE=./buddy_taylor.json BASELINE_METHODS=buddy \
  EXPERIMENT_SUITE=baselines OUTPUT_ROOT=./buddy_with_prior bash run_all_experiments.sh
# Explicit no-prior ablation:
BUDDY_PRIOR_MODE=none BASELINE_METHODS=buddy EXPERIMENT_SUITE=baselines \
  OUTPUT_ROOT=./buddy_without_prior bash run_all_experiments.sh
```

The prior CLI accepts explicit JSONL text/`text`/`input_ids` records or `--datasets`
using the same packed-stream loader. L+1 source tokens yield L inputs and separate
targets. It records input and target counts, input/source hashes, seed, backbone,
initialization, conventions, forward/backward pass counts and measured forward
matmul work. Calibration uses all available next-token targets, so these extra
targets are reported separately from the common masked training targets. This is
additional calibration work, **not identical total training cost**. Evaluation
JSON and summary CSV expose it; backward counts are not an exact backward-FLOP
estimate. Use a common calibration allowance or include this overhead explicitly.
A `buddy-prior-v2` artifact is embedded in each checkpoint and validated against
backbone/initialization/feature layer (and scratch seed); evaluation needs no
side file. Use the same initialization/std/seed for scratch calibration.

Prior computation conventions are now explicit:

- `ppl`: aggregate token-weighted corpus NLL for full/skip models, exponentiate
  only after aggregation, then clamp the difference at zero. It no longer averages
  per-batch perplexity differences.
- `taylor`: `mean_absolute` averages per-batch sums of `abs(w * grad)` with target
  counts as weights; `absolute_mean` takes the absolute product after accumulating
  the token-weighted mean gradient. CLI batches contain one sequence. Norm weights
  are included unless `--exclude-norms` is set. The paper does not resolve these
  conventions; neither is presented as verified author behavior.
- `cosine`: token-weighted block-input/output cosine dissimilarity.
- `--scope all` ranks all L layers before selecting the routable profile, matching
  Appendix B's index range; `middle` is an explicit alternative. Calibration may
  hypothetically skip mandatory layers only to estimate their importance.
- `rank_zscore` uses average-rank CDF then population z-score; `rank_cdf` exposes
  the Appendix B CDF alone. Constant profiles contribute zero. For fixed ordering,
  monotone log1p and median/IQR scaling do not change ranks; the default profile is
  therefore standardized rank, not magnitude-sensitive importance. The main-text
  z-score/appendix CDF composition and tie handling remain disclosed conventions.

**Optional GRPO stage.** `buddy_train_stage="predictor"` freezes backbone/router
and trains only the separate budget predictor. It pools only the input prompt;
response targets affect rewards, never the predictor's conditioning summary.
Default actions are all positive routable-layer counts, following Section 4.4;
`buddy_predictor_budgets` can restrict them for an explicit ablation. Figure 13's
five plotted intervals do not establish that the action space must have five
categories. Exact predictor width/initialization/pooling follow the recorded port
conventions rather than an unverified author implementation.

Rewards use per-example response CE and achieved layer fraction. Advantages use
within-example population standard deviation; the objective includes categorical
entropy (Appendix C.4). Performance/cost weights 5.0/0.05 and group size 4 match
Appendix D.7. Entropy weight 0.01 is configurable and unspecified by the paper.
Shared CE-plus-aux total includes detached diagnostic CE; only GRPO differentiates.
The current-schema parent router checkpoint is required via
`--buddy-router-checkpoint`. Its checksum/training totals are embedded; backbone,
planner, prior, conditioning, and initialization must agree. This is a new stage,
not a resume of the parent's optimizer/data state. Within a stage, normal
`--resume-from-checkpoint` restores optimizer/data/RNG; retain the parent argument
for predictor-stage resume. Auto-budget evaluation requires a trained predictor
and is excluded from the fixed-target matrix.

```bash
python - <<'PY_BUDDY'
import json, torch
from depth_models.config_registry import read_model_config
from depth_models.model_config import native_options
checkpoint = torch.load('buddy_router/final.pt', map_location='cpu', weights_only=False)
options = native_options(read_model_config(checkpoint))
options.update(buddy_train_stage='predictor', buddy_predict_budget=True)
with open('buddy_grpo_options.json', 'w') as f:
    json.dump(options, f)
PY_BUDDY
python depth_cli.py train --method buddy --max-executions 1 --conditioning-tokens 256 \
  --buddy-router-checkpoint buddy_router/final.pt \
  --method-options buddy_grpo_options.json --router-lr 1e-5 --weight-decay 0 \
  --batch-size 2 --max-steps 10000 --output-dir buddy_predictor
```

Use the parent's model/initialization/router-width/temperature/target-protocol and
conditioning settings; the example assumes a direct router run with max depth 1
and conditioning 256. Report parent, predictor and prior costs separately.

**Fair comparison boundary.** T-BOLT's routing algorithm remains unchanged. All
methods receive the same pretrained/scratch backbone, packed training stream,
conditioning mask and shared full-backbone optimizer protocol. The paper's
Alpaca/LoRA rank-8 recipe is not applied only to BUDDY. No author-code, full-benchmark
or bit-level parity is claimed. Start fresh runs with the corresponding schema and supervision settings and recalibrate all
three categories from actual measured work/active parameters; no category is
certified matched merely by its nominal layer budget.

**T-LoopFormer.** The pinned reference remains commit `9d7c689`.
`models/t_loopformer.py` supplies dynamic routing; `train.py` imports the separate
static `models/loopformer.py` and supplies the long/shortcut consistency objective.
This bundle explicitly combines those components. The unmodified upstream
launcher and its `estimate_loss` do not select dynamic expert-choice routing;
no author-provided end-to-end dynamic-router training recipe is claimed.

**Routing, recurrence and depth.** Each iteration gathers still-active tokens
separately for each sequence and recomputes routing from their current hidden
states. Exited tokens do not reenter. Token-choice uses all D logits and executes
iteration j only when `sum(p[..., j+1:]) > 0.5`. It permits **0 through D-1** core
executions: the first can be skipped and the final token-choice iteration selects
nobody. D=1 therefore executes no decoder core.

Defaults are `prelude_layers=0`, `coda_layers=0`, `core_layers=0`. Every retained
decoder layer belongs to the recurrent stack; embeddings, final normalization
and the vocabulary head remain outside it. With `retained_decoder_fraction=None`,
all original decoder layers are retained. A non-null fraction overrides the
core-layer count and retains the longest feasible leading stack, preserving at
least one layer. The three category rows retain fractions 0.50/0.75/1.00 and D=3,
so the maximum remains two token-choice core executions. Removing the previous
boundary layers changes the executed paths and requires fresh calibration.
Nonzero boundary counts remain optional architectural ablations.

The default biased linear token router matches the source architecture. The
optional MLP follows the source router class: H→H//4→outputs, ReLU, with biases.
The shared `router_hidden_size` must be 0. Expert-choice defaults to a bias-free
scalar linear router, native sigmoid scores, per-sequence active-roster
thresholds, and the source hard-mask consistency/selection-rate auxiliary.
`k=int(beta*N)` is clamped to at least 1 to fix the upstream short-roster failure;
ties retain all scores at or above the threshold. Padding is excluded under the
common input protocol. `tloop_routing=none` executes all valid tokens at each
scheduled iteration.

**Hard routing and the STE ablation.** The default is now
`tloop_router_gradient=hard`, including all three comparison rows. Both upstream
routers have no differentiable path through their masks. Their auxiliary values
can change across batches, but they do not differentiate through routing.
Accordingly, router gradients remain `None` and their parameters stay unchanged
under the common AdamW router optimizer. Backbone representations and routing
decisions can still change during training. The existing shared DDP path already
uses `find_unused_parameters=True`; it also handles conditionally unused core
parameters. Router weights are not separately frozen or removed from accounting.

Optional `straight_through` retains hard forward values and adds
`(score-score.detach()) * core_delta.detach()` after the recurrent stack. This
changes gradients into both the router and earlier hidden states/backbone
parameters. Only executed paths supply the estimator; rejected paths do not
receive extra counterfactual decoder computation. Label this explicitly as an
STE ablation, not the source backward rule.

**Precision, schedules and initialization.** Default
`tloop_control_precision=float32` promotes the trajectory clock and increments,
token-choice softmax/tail probabilities and recorded routing scores to FP32 for
FP16/BF16 backbones. FP64 diagnostic inputs stay FP64. This matches the source
CUDA-AMP clock/softmax precision convention independently of the common trainer's
native backbone dtype. Expert sigmoid logits/scores retain the source native
policy; hard-mask auxiliary arithmetic is FP32. `native` instead retains the
working-dtype clock and source tensor/ambient-autocast softmax policy for
component experiments. This diagnostic setting is not used in the comparison
rows. CPU autocast has different softmax promotion rules from CUDA autocast.

FP32 control precision fixes both accumulated time rounding and threshold flips:
BF16 rounding can turn a continue probability just above 0.5 into exactly 0.5.
The low-precision backbone and master-weight update policy remain common to all
methods; these control fixes do not claim full AMP or accelerator bit parity.
Time/delta embeddings regenerate 256 sinusoidal features using source FP32 CPU
frequency construction followed by device transfer. No castable frequency
buffer is stored.

Time increments are shared across tokens, with no per-token renormalization.
Full trajectories explicitly use D increments of 1/D; shortcuts retain all D
router outputs and use the exact source Python-RNG sampling procedure on the
1/D grid, summing to 1. Checkpoints capture Python RNG for exact continuation.
The upstream dynamic module's omitted-steps fallback hardcodes 1/8; this bundle
uses the static launcher's explicit normalized schedule. The comparison API
rejects an upstream-style `steps=` keyword rather than silently ignoring it.
Schedule control is through configured depth and the training shortcut rule.

In `source` modulation mode all added Linear weights use Normal(0,0.02), with
zero biases: the full upstream GPT initializer overwrites the standalone
block's zero modulation initialization. This remains the default for random
backbones through `auto`. For pretrained backbones, `auto` instead selects
`pretrained_identity`: final modulation weights and scale biases are zero,
and the two residual-gate biases are one. The same source random draws occur
before this explicit override; retained backbone tensors are never modified.
Matching initialization distributions does not imply upstream full-model RNG
equivalence. See the AdamC/ScheduleFree+ diagnostic above.

**Objective, evaluation and optimizer.** Training computes long CE plus
`shortcut_weight × short CE` and
`alignment_weight × MSE(short_normalized_hidden, long_normalized_hidden.detach())`.
The MSE averages valid token/hidden dimensions in FP32 and does not directly
differentiate through the vocabulary head. Expert auxiliary terms are accumulated
sequentially in row/loop order, matching upstream's `sum(aux_losses)` rather than
regrouping per-loop subtotals. The shortcut expert auxiliary receives the same
shortcut multiplier. Executed shortcut work is profiled, while primary-path
policy summaries are kept separate.

Expert-choice full-sequence routing can depend on future tokens in both source
and port; matching leakage does not make its training objective causal. The
shared CLI's default **causal prefix scorer** prevents that dependence during
benchmark evaluation. Direct model calls and the explicitly diagnostic `parallel`
scoring mode retain full-sequence routing. Prefix scoring changes actual work
and is included in profiling. It is not guaranteed to worsen every individual
loss. Optional expert-choice is absent from the three default comparison rows.

Labeled expert evaluation includes its auxiliary in model `total_loss`; benchmark
NLL/perplexity are CE-only. With the aligned-target protocol, the common default supplies T separate
next-token targets for T inputs, matching the source's target population on
packed batches. The optional shared HF-style labels protocol supervises T-1
positions instead. Padding/label masks and loss normalization follow the same
common protocol as T-BOLT. No constant conversion between different target
populations is assumed.

Only routing-network parameters use the router group; time/delta/modulation use
the backbone group in native and DeepSpeed group construction. Common optimizer,
weight decay, rates, accumulation, precision and data remain experimental
controls rather than the upstream scratch AdamW/warmup/cosine recipe. The
hard-router group receives no updates when its gradients are None.

| T-LoopFormer method option | Default | Meaning |
| --- | --- | --- |
| `prelude_layers`, `coda_layers` | `0`, `0` | No decoder layers outside the loop |
| `core_layers` | `0` | All available layers, unless a retained fraction overrides it |
| `retained_decoder_fraction` | `None` | Optional fraction of original decoder parameters retained in the core |
| `tloop_routing` | `token_choice` | `token_choice`, `expert_choice`, or `none` |
| `tloop_router_type` | `linear` | Source linear or H//4 ReLU `mlp` router |
| `tloop_router_gradient` | `hard` | Source hard-gradient rule; optional `straight_through` ablation |
| `tloop_control_precision` | `float32` | FP32 low-precision clock/token-softmax controls; `native` diagnostic; FP64 preserved |
| `tloop_modulation_init` | `auto` | `pretrained_identity` for pretrained backbones; `source` for random backbones; either mode can be explicit |
| `tloop_router_beta` | `0.8` | Expert-choice quantile, in (0,1] |
| `tloop_router_aux_weight` | `0.01` | Expert hard-mask auxiliary coefficient |
| `shortcut_weight` | `0.1` | Shortcut CE and expert auxiliary multiplier |
| `alignment_weight` | `0.1` | Detached-teacher normalized-hidden MSE multiplier |

Pass options through `--method-options` or manifest `options`. Shared temperature
does not alter the source routing rule. Saved configs must explicitly contain
`tloop_control_precision`; earlier incomplete configs are rejected. A historical
complete config missing only `tloop_modulation_init` loads as `source`.

**Remaining fair-comparison scope.** The retained Llama/LFM2/Qwen3.5 blocks,
learned normalization, RoPE/hybrid mixers, pretrained weights and padding policy
differ from the source scratch GPT architecture, absolute positions and
non-affine block RMSNorms. The default recurrence arrangement now has no boundary
decoder layers, but is not the same full architecture. All methods retain the
common no-persistent-cache protocol; source cached serving is outside scope.
The one-token expert guard and avoidance of the upstream native-BF16
router-disabled mask-dtype failure are deliberate robustness corrections.

Label default pretrained results **T-LoopFormer on the common backbone, hard
routing, FP32 controls, pretrained-identity modulation**. Source initialization,
optional STE and native-precision experiments must be labeled
separately. Component tests do not establish 100% full-model, training-recipe,
cached-serving or GPU equivalence. Exact source tests use zero-dropout CPU
fixtures; nonzero dropout can also receive different RNG assignments because
execution order differs. All three resource categories remain uncalibrated
until measured and checked with the updated implementation.

**X-MoD.** This implementation uses the attached source and paper, not an
assumed implementation behind the anonymous website. The code archive SHA256 is
`cfc2c9cf8d5f031ac56ae6ec0b9d3815ed7533f28d2a01ba962048caadcf6b4a`;
the paper SHA256 is
`39e6c63df213e6708cccb8d7e36037404de713eb60a24cd75cfcd6b95d949bd8`.
Individual inspected-file hashes are in `upstream_sources.json`. The archive
contains no Git metadata, so these hashes do not identify a public Git commit.
The paper's routing/residual/balancing formulas (Equations 3, 7, 8 and 42) and
training details in Appendix B.7 were checked against executable source.

| Component | Current behavior and source correspondence |
| --- | --- |
| Router | Learned RMSNorm with epsilon 1e-6, FP32 statistics/gamma and native output, then `Linear(H, 1, bias=True)`. Added weights use `Normal(0, 0.006)`, biases zero, gamma one. `SparseLayer` initially writes bias +2, but the actual full `Decoder.apply(_init_weights)` resets it to zero. Pretrained backbone tensors are preserved. |
| Balance | Unit FP32 selection counts accumulate within a sparse span, subtracting `balance_strength * count` from logits; default strength is 1. Dense anchors reset the state to `None`. |
| Routing precision | First sparse-layer logits/sigmoid keep the native backbone dtype; subsequent logits promote through the FP32 counter, as in the source's native-BF16 training. Router gamma stays FP32 across module dtype/device moves without quantizing its values. Default `xmod_precision="source"` also converts ordinary Llama/LFM2/Qwen3.5 backbone RMSNorms to FP32 gamma/statistics and multiply-before-cast order. Parameter keys/values and Qwen zero-centering are preserved. `"native"` is an explicit precision ablation. |
| Training selection | `floor(valid_length * capacity)` tokens per sequence via `torch.topk(sigmoid(adjusted_logits), sorted=False)`; ties follow the installed PyTorch device/kernel. Gather order remains chronological. Packed equal-capacity rows execute as one batch, as upstream; variable padded lengths use row-wise execution. |
| Residual | Compute attention branch `a`, then MLP branch `f` from `h + a`; scatter `((a + f) * probability * layer_scale).to(h.dtype)` and add to the original state. The learned scale has source shape `[1]` and starts at one. No subtraction of a rounded block output is used. |
| Positions and RoPE | Source precision multiplies/adds the native-dtype sin/cos values and Q/K in FP32, then casts Q/K back once. Sparse blocks use compact indices `0..selected_length-1`, matching source attention. Dense blocks retain the shared padding-aware positions. Each loaded backbone retains its own rotary layout, base and mixer conventions. |
| Auxiliary objective | BCE targets are the hard top-k mask; inputs are the **balance-adjusted logits**, matching source code. Per-layer BCE averages over valid tokens. Total weighted auxiliary loss is `40 * routing_aux_weight * sum(layer_BCE)`, with default `routing_aux_weight=1e-4`. There is no division by the number of sparse layers. |
| Accumulation | Source `AuxLossGrad` injects `40*lambda/GA` per layer, independently of incoming LM gradients. Here the explicit auxiliary objective is divided once alongside CE by the shared trainer's actual accumulation-window size. This is device-independent and gives the corresponding gradients for equal-sized microbatches; the common final partial window stays correctly normalized. |
| Optimizer ownership | Native `auto`/`muon_adamw` sends gate matrices to Muon, with biases, router norms and scales in backbone AdamW; `adamw` sends all parameters to common AdamW. All X-MoD parameters use `--learning-rate` / `LEARNING_RATE`; `ROUTER_LEARNING_RATE` does not apply to this method. DeepSpeed uses the common AdamW group. Shared optimizer implementation, LR schedule, betas and decay remain common protocol choices, not the source's exact recipe. |

The standalone default layout uses four initial dense layers, then up to two sparse layers
between dense anchors, with a final dense layer (capacity 0.5: A1K2 for full spans).
The three matrix candidates explicitly use span 4 for their resource search;
they are not source paper configurations. The model operates on the existing
finite backbone; it is not the paper's expanded architecture. Default construction
requires at least six layers. Smaller diagnostic backbones must explicitly reduce
`dense_prefix` or supply `xmod_layer_types`. For an explicit layout, pass a list
with exactly one `"dense"` or `"sparse"` entry per loaded layer, containing at least
one sparse layer, for example on a six-layer backbone:

```bash
--method xmod --method-options '{"xmod_layer_types":["dense","sparse","sparse","dense","sparse","dense"]}'
```

An explicit list overrides `dense_prefix`/`sparse_span` and the automatic final
anchor. It can express irregular source layouts **when the loaded backbone has
the corresponding layer count**; it does not expand or reinitialize pretrained
layers. Source YAMLs include much deeper architectures, such as 64-layer A1K4
and 298-layer A3K16. Reproducing those models and scaling-law results requires
separate architecture/training runs, rather than labeling this common-backbone
comparison as an exact paper reproduction.

The following differences are retained for a fair comparison:

- **Causal evaluation:** inference uses `sigmoid(adjusted_logits) >= 0.5` on
  valid tokens, including native-dtype probability ties. Upstream uses
  `scores >= min(0.5, scores.max())`, where the maximum includes the entire
  batch. If the maximum is tied, every tied maximum is selected. When every
  score is below 0.5, that fallback can change an earlier
  token's route when a later token or another batch row changes. The fallback
  is deliberately omitted. Training still uses the source's sequence-wide
  top-k policy; evaluation measures its causal threshold policy. Inference
  capacity is measured, not forced to equal training capacity.
- **Padding and empty selections:** padding does not consume capacity or enter
  BCE/counts; selected attention sees only real tokens. Empty selections safely
  pass through. Source code counts every fixed-length position and its eager
  attention can fail at `k=0`. The two population rules agree for packed data.
- **Common model/training/scoring:** shared pretrained initialization (or shared
  random initialization), tokenizer/data, backbone layers, native hybrid mixers,
  cache-free execution and optimizer/schedule remain common. With the aligned-target protocol, every
  method supplies separate next-token target slots at all L input positions.
  The common conditioning mask excludes prompt-internal targets equally for
  every method, so its supervised subset differs from source full-sequence loss. The shared optional
  scratch std 0.006 matches its Linear/Embedding distribution. Source still trains
  its own expanded decoder. Common LM evaluation reports CE;
  training logs expose CE, weighted routing BCE and total separately, whereas
  source logs CE while injecting auxiliary gradients internally.
- **Precision/backend:** source BF16 conversion preserves RMSNorm gamma in FP32
  but casts cached RoPE sin/cos to BF16. Its rotation arithmetic is FP32. The port
  now follows that multiply/add/cast policy with the loaded backbone's trig values
  and layout; HF computes the trig functions in FP32, then returns native values.
  Native rotary frequency/scaling conventions, epsilon, zero-centering and hybrid
  gated norms/mixers are retained. The port uses causal eager/SDPA; source normally
  uses FlashAttention. This is not full-model, CUDA or serving bit parity.
- **Router agreement/checkpointing:** `routing/router_accuracy` averages the
  valid-token threshold-versus-top-k agreement over sparse layers, with
  `routing/layer_<i>/router_accuracy` per layer. These training diagnostics are
  computed once outside checkpointed blocks. Source writes its counter inside
  checkpointed layers and can update it again during backward recomputation.
  The port preserves model gradients without copying that diagnostic side effect.
- **Explicit auxiliary gradients:** the common explicit loss matches source
  scaling for the normal averaging protocol, within floating-point rounding.
  The source custom backward ignores an external multiplier applied to the LM
  loss, whereas a multiplier on the port's total loss scales both objectives.
  Source optimizer implementation/LR schedule also remain separate from the
  shared optimizer; no complete upstream training-trajectory parity is claimed.

Thirty-two CPU differential cases use the actual unchanged attached source
router/attention/MLP bodies with matched parameters, FP32/BF16, train/eval,
one/four sparse layers, batch sizes one/two and accumulation one/four. Outputs,
routes and checked input/parameter gradients match exactly in these fixtures;
evaluation fixtures keep the intentionally different fallback inactive. Separate
checks resolve the BF16 residual-cancellation and probability-tie counterexamples,
top-k tie differences and the former 160x auxiliary-gradient deficit in a
four-layer case. The CPU harness uses an unused FlashAttention import stub and a CPU-device shim
for the source CUDA-only auxiliary backward allocation; it does not execute GPU
kernels. These are component tests, not full-model or paper-result parity.
Start fresh X-MoD runs: new norm/bias/scale/config fields and optimizer grouping
are not checkpoint-compatible with configurations predating the X-MoD routing changes. No migration or alias path is included.
Reprofile/recalibrate all three X-MoD categories with the current precision and target-alignment settings.

**Dense and shared-kernel scope.** Dense calls the loaded Hugging Face model
directly, with cache disabled. The wrapper computes aligned CE for explicit
next-token targets or shifted CE for ordinary labels, masks padded targets, and
returns zero loss when no valid next-token target exists. The parity
check covers ordinary valid targets on the pinned Llama environment, not every
AutoModel architecture or generation API. The dynamic ports' custom Llama kernel
also matched native Llama logits at zero pondering within `atol=1e-6, rtol=1e-5`;
this validates a kernel case, not an entire dynamic method.

### LFM2.5 and Qwen3.5 hybrid adaptations

The original source-equivalence audit above describes the Llama port. The same
concrete CausalLM classes now support the following backbones, with additional
adaptations that are **not author-verified reproductions**:

| Model option | Backbone class used | Port execution |
| --- | --- | --- |
| `LiquidAI/LFM2.5-350M-Base` (default) | `Lfm2ForCausalLM` | Native gated short convolution or QK-normalized attention, followed by the native feed-forward block and final embedding norm. |
| `HuggingFaceTB/SmolLM2-360M` | `LlamaForCausalLM` | Existing explicit Llama SDPA block implementation. |
| `Qwen/Qwen3.5-0.8B` | `Qwen3_5ForCausalLM` text model | Native Gated DeltaNet or gated full attention, native MLP/RMSNorm and text rotary embeddings. |

Hybrid ports call the actual native mixers; they do not reinterpret convolution
or DeltaNet as softmax attention. Each block invocation starts without persistent
cache state. Gather/scatter methods run native mixers over the compact selected
sequence, so convolution distances and DeltaNet history follow that compact
sequence; full attention keeps the selected tokens' original rotary positions.
ANIRA's frozen-state passthrough and BUDDY training execute their dense context
paths as before. T-LoopFormer applies its four modulation vectors around each
native mixer and feed-forward residual. Hybrid adapters require `sdpa` or
`eager`. Ponder owns its optional augmented SDPA path described above.

For **PonderLM-3**, survival probabilities affect both softmax key weights and
complete convolution/DeltaNet history transitions. At zero survival, a latent
cannot shift convolution history or decay/write recurrent memory. This explicit
state-interpolation extension restores the zero-survival pruning limit on hybrid
backbones; it does not make a hybrid backbone identical to the all-attention
paper architecture.

For **BUDDY**, a first convolution layer has no V projection. Its planner uses
the convolution's projected `x` branch as a value proxy. For first-layer
DeltaNet it uses the projected V branch before causal convolution. These
proxies supply the token-wise MLP before prefix/request pooling; the input width
is derived from the selected backbone and the default MLP hidden width is 32. The source audit's reproduction limits
therefore apply in addition to these changes.

Historical adapter checks matched native Dense, zero-step pondering and the
earlier one-loop/unit-gate T-LoopFormer fixture to native logits on all three
architectures. The unit-gate fixture is not the current source-initialized model.
All eight retained methods
passed finite-gradient and causal scoring checks on each architecture. These
checks do not establish performance on the full pretrained checkpoints.

Architecture references: [LFM2 documentation](https://huggingface.co/docs/transformers/model_doc/lfm2),
[LFM2.5 configuration](https://huggingface.co/LiquidAI/LFM2.5-350M-Base/blob/main/config.json),
[Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5).
Installed implementation versions and hashes are recorded in `upstream_sources.json`.

### Fairness protocol

With equal step limits, the default comparison is **matched training tokens**, with quality and work reported separately. A common numerical routing knob is not a common compute budget.

1. Use the same immutable local model/tokenizer snapshot, data shards, packing length, batch size, accumulation, optimizer, learning-rate schedule, learning rates, seed set, precision, device count and checkpointing setting. The shell runner defaults to AdamC with ScheduleFree+ for all cases; explicit shared overrides apply to every selected method. If `BASELINE_MAX_STEPS` differs from `MAX_STEPS`, disclose the different training-token allowances. It resets training RNG after model construction, so added routers do not shift data selection.
2. Evaluate the same held-out tokens/tasks. Select architecture and regularization controls on a separate calibration split; do not tune on final test scores. Report all tried configurations and a common search allowance. The example matrix is a starter, not an optimized set of baselines.
3. Report actual model parameter counts, input tokens, quality, native routing statistics and forward matrix-operation estimates. Recurrent `core_layers > 0` removes middle layers and changes parameter count; disclose it. `core_layers=0` retains every middle layer unless `retained_decoder_fraction` selects a shorter prefix; the retained stack is shared across loops. ANIRA also supports the explicit separate-layer option described above.
4. For a resource-matched claim, sweep native controls, evaluate saved checkpoints, and compare quality at an overlapping measured resource level. Equal token counts, equal maximum depth or equal expected routed depth do not establish equal training FLOPs. Full training/serving cost requires hardware profiling, including backward and cache behavior.
5. Use at least three seeds for substantive experiments. `depth_cli.py summarize` reports sample standard deviation and keeps distinct method configurations separate. Tiny smoke-test losses are correctness diagnostics, not evidence of model quality.

#### Causal evaluation

T-BOLT's sequence/batch-wide projection and optional T-LoopFormer expert-choice routing require strict prefix scoring to avoid future-dependent allocation. T-BOLT examples are also isolated across batch members. Default BUDDY request scoring instead prefills the supplied prompt and replays fixed historical routes while rerouting new tokens; the optional causal mode needs one causal forward. This applies to validation NLL, continuation likelihood, rolling likelihood and greedy generation. Other methods use their causal inference paths. `parallel` remains a potentially noncausal diagnostic for T-BOLT/expert-choice T-LoopFormer; it never disables BUDDY's request-history preservation.

X-MoD uses training top-k but inference thresholding; inference capacity can drift from the training target. Prefix evaluation does not add an artificial hard cap. It can be expensive, particularly for T-BOLT and PonderLM-3. Ponder uses caches within each forward, while independent scorer calls still start fresh. Scoring throughput is not a persistent-cache serving benchmark.

#### What the work metrics mean

`work/forward_matmul_flops` is a **shape-derived forward operation estimate**: Linear multiply-adds plus dense-equivalent QK/AV attention work. It counts the actual compact sequence dimensions and all auxiliary trajectories. It is not hardware-measured FLOPs. It excludes backward, activation recomputation, softmax, normalization, elementwise operations, convolution work and DeltaNet recurrent-state updates. It is therefore an incomplete cost estimate for LFM2/Qwen3.5; use hardware profiling for resource-matched claims. Causal attention masks are counted as their dense matrix equivalents. Use it as a transparent diagnostic, not an iso-FLOP certificate.

`cumulative/input_tokens` and `cumulative/forward_matmul_flops` sum across ranks and resume from checkpoints. Validation `work/*` values are totals over all scorer calls. Policy metrics are averages over calls/chunks, not precise per-target decoding-cost measurements.

`routing/logical_block_ratio` counts selected primary-path executions relative to the original dense depth. `routing/unique_block_ratio` counts distinct visited blocks per token; it is **not** resident memory or the fraction of all model parameters. Embeddings and routers are included in the separately reported parameter count. Every method uses these neutral metric names. T-BOLT additionally retains its detailed routing/projection diagnostics; other methods report only their own auxiliary objectives. 

#### Method controls

Pass native controls via `--method-options '{...}'` or a JSON file. All resolved defaults, actual runtime versions and the requirements hash are saved in run/checkpoint metadata.

| Method | Primary controls | Budget interpretation |
|---|---|---|
| T-BOLT | `--compute-budget-ratio`, `--parameter-budget-ratio`, `--max-executions` | Existing logical token/layer targets; dense candidate execution still costs more. |
| MoR | `--max-executions`, `core_layers`, `retained_decoder_fraction` or `mor_retained_block_fraction`; `mor_boundary_fraction`; balancing options above | Core architecture and native load balancing; no compute-target controller or hard total-compute guarantee. |
| ANIRA | `anira_variant`, recurrence/initialization/precision controls, `anira_depth_prior` or `anira_prior_compute_target`, `compute_regularizer`, inference and KL-mask options above | Soft logical-depth preference; dense no-cache loops determine actual forward work. |
| PonderLM-3 | `ponder_steps`, `random_jacobi_iterations`, `jacobi_iterations`, `ponder_penalty`, `halt_threshold`; mask/cache/penalty options above | `ponder_steps` counts **additional** latent steps; `--max-executions` does not control this port. More Jacobi rounds cost training work. |
| BUDDY | `buddy_budget`, `buddy_training_budgets`, `buddy_routing`, `buddy_feature_source`, `buddy_feature_layer`, `buddy_rotary_precision`, prior/predictor controls above | Request planning by default; fixed evaluation fraction and multi-budget training. Count budgets are not parameter-weighted FLOPs. |
| T-LoopFormer | `--max-executions`, core retention, routing/gradient/control-precision choices, shortcut and alignment weights | D routing bins give at most D-1 token-choice core executions; no hard global budget. |
| X-MoD | `capacity` or `xmod_training_active_fraction`, `dense_prefix`, `sparse_span`, `balance_strength`, `routing_aux_weight`, `xmod_router_init_std`, `xmod_layer_types`, `xmod_precision` | Capacity, dense anchors (or explicit layout), source router initialization and weighted BCE. Paper anchor stride corresponds to `sparse_span * capacity` for full spans; the common backbone is not expanded. |

Router architecture and width differ by method. MoR uses the reference bias-free linear or width-`2*H` GELU architectures described above. ANIRA uses a learned LayerNorm and backbone-`intermediate_size` router as detailed above. PonderLM-3 uses a bias-free linear H-to-(K+1) router; its shared router-hidden-size setting must be 0. T-LoopFormer uses its source linear or H//4 ReLU architecture; its shared router-hidden-size setting must be 0. X-MoD uses learned RMSNorm followed by biased scalar linear routers; its shared router-hidden-size setting must be 0. BUDDY uses a V-input (or explicit K/K+V ablation) two-layer SiLU planner with default hidden width 32, plus a separately frozen/trainable optional budget predictor. These choices are recorded to avoid implying identical router parameter counts.

Additional implementation choices: stable ordering for capacity-based token selection; MoR and X-MoD use upstream `torch.topk` tie behavior; floor token-capacity rounding; no forced minimum selected token; Ponder minimum-penalty subset sizes default to floor rounding with empty subsets contributing zero; fractional boundary weighting is an explicit alternative. The Ponder penalty's CE-dependent fraction can be zero, so its coefficient alone does not guarantee a requested compute level. X-MoD directly gates the sum of the original attention/MLP residual branches, as detailed in its source-equivalence discussion. These choices are exposed or documented rather than represented as author-verified settings.

### Run and collect the comparison

Use the shell entry point described in the quick start. For a fixed local setup:

```bash
MODEL=/models/LFM2.5-350M-Base \
DATASETS='local::-::1::train::text::/data/train' \
VALIDATION_DATASETS='heldout=local::-::validation::text::/data/heldout' \
SEEDS="1234 2345 3456" MAX_STEPS=10000 OUTPUT_ROOT=./paper_experiments_all/LFM2.5-350M-Base \
  bash run_all_experiments.sh
python depth_cli.py summarize ./paper_experiments_all/LFM2.5-350M-Base
python fetch_upstream.py --destination ./upstream_references
```

For one method across categories, select `EXPERIMENT_SUITE=baselines BASELINE_METHODS="dense mor"`,
or pass `--method mor` to an individual Python training command. Native method
controls live in `comparison_matrix.json`. Resume uses the same method/config.

### Validation scope and remaining work

Section 20 records executed checks. CPU float32 checks cover tiny Llama, LFM2 and Qwen3.5 text models; CLI resume coverage is listed below. No full-scale pretraining, paper-quality result, accelerator speedup or multi-node result is claimed. NPU/CUDA, mixed precision, lm-eval external tasks and DeepSpeed require validation on the target environment. ZeRO-3 is explicitly rejected for comparison ports because their conditional shared-module execution needs a dedicated integration. The shared scoring protocol does not reuse Ponder caches between independent calls; BUDDY
retains its separately documented request-history/cache support.

To reproduce original paper numbers, use the pinned upstream stacks where available with their original initialization, architecture, data, budgets, optimizer, evaluation and hardware. PonderLM-2 alone is not PonderLM-3: the additional adaptive router, masks, integration, loss and halting must be implemented and validated. This bundle provides that research port, with convergence tests, but not an authors' validated v3 release.

## 20. Validation record

Run the distributed-evaluation regression checks with:

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_distributed_evaluation.py' -v
```

The default tests use three independent CPU processes and the test-only file
collective transport. Set `EVAL_RUN_GLOO=1` to also run the two-process real Gloo
case on a host that permits local networking. The transport helper is never
used by training or evaluation commands.


Latest validation date: 23 December 2026. Earlier checks describe the implementations
tested at that time; historical migration/legacy-loading tests do not imply that
those conversion paths remain supported. The current checkpoint contract is in
section 9. Training-plan and dataset-cache regression tests are included in
`tests/`; additional verification scripts and fixtures are kept outside the
delivered bundle. Earlier shared checks used Python 3.12.14,
PyTorch 2.14.1+cpu, Transformers 5.20.2, Datasets 4.4.2, Hugging Face Hub 1.33.0
and PyArrow 26.0.0.

| Check | Result and scope |
| --- | --- |
| Recursive-state stabilization ablation removal | Removed the eight group-D runs from the default matrix, leaving 93 configurations: 20 comparisons and 73 T-BOLT ablations/sweeps. All retained manifest records and their order are unchanged. Full-suite dry runs preserve the 93 retained train/evaluate command pairs; separate T-BOLT, baseline and teacher selections yield 73, 20 and 35 pairs, and the removed stability filter selects no runs. Generated README tables, documented counts, shell syntax and bundle checksums pass. No model training or PDF compilation was performed. |
| Checkpoint data continuation after bulk caching | Eleven offline regression tests check next-sample continuation through actual checkpoint serialization, long-row buffers, skipped/partitioned rows, source mixtures, shard/epoch boundaries, per-rank state collection/restoration, prepared blocks, independent teacher-tuning state, prior per-file caches and standard split manifests. The CPU AdamC/ScheduleFree+ training continuation reproduces tokens, dropout losses, model/optimizer state and scheduled accumulation exactly; explicit optimizer switching preserves the data cursor. Resume logs expose row/block cursors without advancing them. |
| Snapshot download progress | Offline checks verify start/completion/failure messages without a periodic monitor, serial and parallel worker forwarding, cache-hit reporting, missing-selected-file detection, and one-time lazy-source notices. Native file/byte progress is not overridden. Existing download, Xet retry and checkpoint-resume checks pass. Live NVIDIA/Xet terminal rendering and throughput were not benchmarked. |
| Native snapshot dataset downloads | Offline tests exercise the installed Hugging Face snapshot downloader, worker concurrency/limits, exact escaped filename filters, manifest order/duplicates, repository/revision grouping, serial mode, cache reuse, offline misses, revision-pinned Xet-to-HTTP retry with completed files retained, bounded failures, and unchanged lazy streaming/packed-data resume. Hub metadata and HTTP responses are simulated. Cache-command, training-plan and launcher argument checks also pass. |
| Distributed evaluation with preserved batches | Three offline worker processes match one-worker results for batch-sensitive and stochastic routers, causal-prefix and parallel scoring, likelihood, rolling likelihood, generation, token-capped validation, resource profiles, and a real tiny hybrid LFM2/T-BOLT model. Tests cover idle workers, partial waves, empty sources, setup/producer/worker failures, training RNG/mode/controller restoration, and one atomic final writer. Actual Harness evaluation of two local grouped tasks matches single-worker results and aggregation with two offline workers. Deterministic inputs, batch membership and scores match the preceding evaluator. Real CPU CLI runs with/without periodic validation produce identical final weights; periodic and final-checkpoint NLL agree, including a partial accumulation window. Existing ScheduleFree+ native ZeRO-1 ownership/view/resume checks pass. All 101 train/evaluate command pairs parse; GPU/NPU argument forwarding, independent final worker counts, local-rank/backend selection mocks, and evaluation protocol/batch-size cache checks pass. Live Gloo initialization was attempted but the environment prohibits its sockets. Offline process tests do not validate Gloo/NCCL/HCCL or hardware speedup; GPU/NPU smoke testing remains required. |
| Saturating KAN budget comparisons and reduced measured-gain subset | The six additional-budget runs now use frozen, no-TGR and bilevel saturating KANs. The matrix contains 101 configurations, including 35 teacher runs and two measured-gain runs. All 101 generated training/evaluation command pairs parse. All 95 other retained configurations are unchanged. CPU checks confirm identical fitted costs within each new triplet, bounded normalized costs, frozen/no-TGR parameter behavior, and the bilevel learning rate and update cadence. Launcher dry runs verify that old power-run outputs cannot skip the renamed runs, that AUTO_RESUME selects each new run's own checkpoint, and that SKIP_EXISTING skips its completed output. README generation, shell syntax, LaTeX environment/label/reference checks and the 35-row paper-table count pass. No training convergence experiment or PDF rebuild was performed for this matrix change. |
| ScheduleFree+ native ZeRO-1 | 22 offline tests pass; one live-Gloo test is explicitly skipped. Seven two-process offline cases match the unsharded reference for AdamC, AdamW, Muon/AdamC and Muon/AdamW, capped/uncapped rates, mixed schedules and BF16 master precision. Checks cover owner-only state, empty/unused shards, global statistics, averaged validation and failure recovery, stage-0/1 checkpoint portability and resumed updates. The KAN two-stage launcher dry run accepts stage 1 with periodic validation. A live Gloo attempt failed during process-group creation with Operation not permitted; no CUDA/NCCL, Ascend/HCCL, full-scale training or measured memory/throughput claim is made. |
| Synthetic Code-v2 training selection | All 20 offline cache/plan tests pass. Both Nemotron templates explicitly select the five synthetic-code categories, retain all source weights and sampling fractions, and exclude raw-code metadata. Each synthetic category is checked separately before first-stage preparation; missing-content errors identify the selection and first-row columns. Pinned-revision preflight passes after adding its missing regular-expression import. Cache tests retain the Xet-401 HTTP fallback, completed-shard reuse, bounded retries and iterable completion checks. Remote NVIDIA content and full-scale training were not exercised. |
| Dataset-cache iterable completion | Five cache regression tests and all ten training-plan tests pass offline. Both supplied Nemotron plans reach all eight sources using real iterable objects and local download fixtures; completion logs do not iterate rows. Cached shard manifests are reused, local Parquet datasets retain known row counts, empty and iterable validation datasets are handled, and download failures still stop the command. These checks do not download the full NVIDIA datasets or verify remote access. |
| KAN methodology and baseline allocation audit | The original-normalization power run is removed: 106 total configurations, 86 T-BOLT ablations/sweeps, and 40 teacher cases. All 106 train/evaluate command pairs parse; README/manifest counts, Python/shell syntax, unique LaTeX labels and references pass. Actual LFM2 architecture parameter counts verify nearest 8/12/16-layer retention; MoR nominal uniform-depth compute, ANIRA fixed-prior means and X-MoD layout-derived capacities match their stated formulas. Compatible 8/24/32-layer fixtures and invalid-target guards pass. All six literature ports pass tiny hybrid-LFM2 CPU forward/backward/evaluation and strict model-state round trips. MoR, ANIRA, T-LoopFormer, X-MoD and Dense each pass CLI training, exact complete model/optimizer/data/RNG continuation, checkpoint evaluation and resource profiling. CSV/JSON summaries identify single-pass controls and audit every supplied category method. KAN execution/training equations are unchanged; the methodology now defines them explicitly, and power-teacher derivations are in the appendix. LaTeX compiles with the pre-existing missing external bibliography warnings. No trained full-scale resource match, convergence result or accelerator validation is claimed. |
| KAN defaults across the general ablations | All 107 train/evaluate command pairs parse; 46 B–G ablations use the saturating KAN, with no-TGR teachers frozen and their learning disabled. Effective settings outside C/E/F are unchanged. The two duplicate no-repeat-penalty runs are absent. K=1/2/4/8/16 fits and finite hypergradients pass; K=1 has zero shape loss and derivatives, while K>=2 retains the same shape equation. Tiny CPU hybrid-LFM2 training covers the first default-cadence K=1 hyperupdate, eta=0 initialization and no-TGR without a teacher optimizer/tuning runtime. K=1 continuation exactly matches uninterrupted model, optimizer, configuration and complete training/data/RNG/meta state; checkpoint evaluation passes. Launcher checks enforce bilevel requirements for inherited K=1 teachers, accept fixed no-TGR controls and reject the removed run filter. Ten training-plan tests, Python/shell syntax and README/manifest agreement pass. LaTeX builds with the existing missing external bibliography warnings. These checks do not establish convergence or accelerator performance. |
| Default saturating bilevel KAN | CLI/model defaults and all 109 generated command pairs validate. Thirty-one general T-BOLT configurations inherit the new teacher; the named saturating KAN changes only its interval from 10 to 100. All other teacher ablations, analytical controls and non-T-BOLT configurations retain their effective settings. K=2/8/16 teachers construct; the default K=8 fit exactly matches the named saturating recipe. A tiny CPU run uses the automatic 1% tuning split, makes its first hyperupdate after 100 completed optimizer updates at AdamW LR=1e-6, and resumes exactly across that hyperupdate, including model/optimizer/teacher/data/RNG state. Checkpoint evaluation, inherited-teacher preflight checks, evaluation-only selection, ten training-plan tests, projection self-tests, Python/shell syntax and README/manifest agreement pass. LaTeX builds with the existing missing-bibliography warnings. These checks do not establish convergence or accelerator performance. |
| Readable ScheduleFree+ uncapped rates | Tiny CPU runs verify applied and uncapped rates in stdout and `training.log` against the full-precision structured metrics for capped, uncapped, and mixed-component schedules. Capped-group counts are 5/5, 0/5, and 3/3 respectively. A paired run produces exactly identical model and optimizer state before/after the logging change. Python/shell syntax and archive integrity pass; LaTeX builds with the existing missing-bibliography warnings. |
| NanoGPT Speedrun FineWeb source | All 109 train/evaluate command pairs and train/evaluate/cache CLI defaults select `HuggingFaceFW/fineweb`, `sample-10BT`, `train`, `text` under the `fineweb` name. Tiny CPU-model checks with local replacement rows verify matching training/final NLL, PPL = exp(NLL), independent per-source token caps, source metadata, parameter preservation, and cache preparation dispatch. The launcher accepts matching evaluation metadata and rejects the old source/name. Ten training-plan regression tests and Python/shell syntax pass. LaTeX builds with Tectonic; the existing external `references.bib` is absent, leaving bibliography warnings. No full FineWeb download, benchmark run, accelerator run, or W&B network delivery was performed. |
| Symmetric validation labels | Tiny CPU training/evaluation verifies dataset-named text logs, structured metrics, JSON sections, CSV columns, seed statistics and routing summaries for WikiText and FineWeb. Both final logged NLLs exactly equal standalone scores; training-state preservation, resume, WikiText-only, custom-only, three-source and empty summaries pass. All 109 launcher entries parse with dataset-named defaults; skip/resume, reorder, changed labels/caps, cache forwarding and preflight checks pass. Python/shell syntax, LaTeX structure and archive hashes pass. Accelerator execution and W&B network delivery were not exercised. |
| Unified validation configuration | CPU integration checks pass for one named source list and one per-dataset cap at each phase: both defaults, WikiText-only, FineWeb-only, custom-only, three-source evaluation, and reordered lists. Both logged NLLs exactly match standalone evaluation; model/optimizer/training state and resumed training remain unchanged. All eight methods, mixed component schedules, growing accumulation, causal-prefix scoring, BF16 restoration, and mocked peer failure propagation pass. All 109 launcher pairs parse; teacher/baseline filters, auto-resume, cache forwarding, skip on reorder, refresh on changed selection/cap, malformed-list rejection, and removed-argument rejection pass. Python/shell/source self-tests and LaTeX structural checks pass. Accelerator and actual distributed execution were not exercised. |
| Periodic training validation | CPU tiny hybrid-LFM2 checks pass for T-BOLT and all seven comparison ports. T-BOLT validation-on/off runs exactly match final model weights, optimizer state, data position and seeded Python/PyTorch RNG; full continuation also matches NumPy RNG. Final logged NLL exactly matches standalone checkpoint evaluation. Tests cover deferred microstep milestones, final partial windows, off-grid resume, growing accumulation, mixed component schedules, causal-prefix scoring, BF16 ScheduleFree+ x/y and RNG/mode restoration on exceptions. All 109 launcher pairs parse with separate training/final token caps; teacher/baseline filters, skip/resume and evaluation-only paths pass. A mocked broadcast check covers rank-zero failure propagation and peer exclusion. Real two-rank execution was blocked before model loading by a Gloo networking operation forbidden in this environment; CUDA/NPU and native distributed execution remain unverified for this feature. Python syntax, shell syntax, and LaTeX structure/references pass; PDF compilation is unavailable because the environment lacks `pdflatex.fmt`. Checks used PyTorch 2.15.0+cpu. |
| Teacher-Guided Routing Loss naming | All 109 experiment definitions preserve their numerical settings; five zero-weight run identifiers use no_tgr. Nine BF16 tiny hybrid-LFM2 microsteps with measured-gain bilevel updates, Muon/AdamC component ScheduleFree+, activation checkpointing and an accumulation schedule exactly match the pre-rename losses, model weights, optimizer state, data/probe/meta state and work totals. Current-name continuation matches all final state, including RNG; ten-token evaluation passes. CLI defaults/overrides, current-only configuration loading, tgr console logging, unweighted/weighted JSON metric semantics and normalization metadata pass. All 109 train/evaluate command pairs parse, and teacher/baseline filtering plus no-TGR fresh/skip/resume selection pass. Numerical model/config/probe/hypergradient ASTs match after identifier normalization. LaTeX numeric literals and stop-gradient operators are unchanged; references/environments and Python/shell syntax pass. CPU checks only; no new convergence experiment or PDF rebuild. |
| All-action measured-gain teachers | Seven CPU unit methods pass, covering K=2/8/16 costs, signed skip/repeat gains, exact zero once reference, nonnegative affine TGR, removed kappa controls, sampled action coverage, single-slot causal replay with final-head CE, detached predictor fitting, finite-difference scalar hypergradients and paired prefix/work accounting. Four tiny hybrid-LFM2 train/resume pairs (fixed all-action, bilevel all-action, bilevel repeat-only, and BF16 all-action with Muon/AdamC component ScheduleFree+ and activation checkpointing) resume exactly, including predictor/scalar optimizers, model/data/RNG state, odd probe alternation, pending depth cycles, work totals and accumulation schedules. Four ten-token evaluations pass. Optimizer reset preserves exported weights and probe state while resetting predictor moments and changing its LR. All 109 train/evaluate command pairs parse; teacher (41), baseline (20), measured-gain (7), skip-existing and latest-checkpoint selection checks pass. README/paper counts agree at 35 primary plus six additional-budget teacher runs. Python/shell syntax, LaTeX structure/references and ZIP checksums pass. These CPU smoke checks do not establish convergence or GPU/NPU/distributed behavior. No PDF rebuild was performed; the available TeX environment lacks pdflatex.fmt. |
| Built-in saturating consolidation | All three standard saturating controls use the built-in equation; only the fixed and standard-bilevel selectors change. The 107 run names/settings and 39 teacher cases are otherwise preserved, including the 100/10-update bilevel schedules. The optional plugin inherits canonical costs/parameters and overrides only its finite-depth bounds. Nine CPU fixed/bilevel/joint comparisons at K=2/8/16 verify identical common-envelope costs and, when learned, coefficient gradients. Checkpoint equation identity remains strict. All 107 train/evaluate command pairs parse; three saturating cases pass fresh, skip-existing and latest-checkpoint selection checks. Generated README, Python/shell syntax, LaTeX structure/references and archive integrity pass. Model training and a PDF rebuild were not rerun for this consolidation. |
| Penalty-free scaling-law and full-action KAN teachers | Seventeen CPU unit/current-format methods pass: four-source fitting at K=2/8/16, skip/once/recursive cost gradients, frozen state, fixed bounds, spline derivatives, finite-difference hypergradients, chunking, FP32 teacher state under BF16, strict provenance and optimizer state. Four frozen tiny hybrid-LFM2 runs preserve their initial costs. FP32 saturating and BF16 mixture KAN bilevel runs resume exactly, including model/optimizer/data/RNG/meta/accumulation/work state; the BF16 case uses Muon/AdamC and component-specific schedules. Three ten-token parallel evaluations pass. Optimizer-reset continuation preserves exported weights, full-action anchors and training state. Penalty-free saturating-plugin and capacity bilevel runs also resume exactly. Existing power-bilevel training remains identical, and power/exponential/quadratic/measured-gain equations match their prior costs exactly. All 107 train/evaluate command pairs parse; teacher/baseline selection and KAN skip/resume checks pass. All 90 T-BOLT configurations, including three grouped comparisons, construct successfully. README/paper totals agree at 39 teacher runs (33 primary plus six additional-budget runs); the three duplicate kappa-zero rows are removed. Python/shell/LaTeX structure and archive integrity pass. CPU checks do not establish full-scale convergence; GPU/NPU/distributed execution was not rerun. No PDF rebuild was attempted because the available TeX environment lacks pdflatex.fmt. |
| Analytically initialized KAN teachers | Fifteen CPU unit/current-format test methods pass, covering four source fits at K=2/8/16, bounded costs, spline endpoints and higher derivatives, chunked cost/gradient parity, FP32 teacher state under BF16, ordinary-loss gradient isolation, finite-difference hypergradients, optimizer ownership and strict checkpoint provenance. Four real tiny hybrid-LFM2 frozen runs leave fitted teachers unchanged. FP32 saturating and BF16 mixture bilevel runs update KAN weights and resume exactly, including model/optimizer/data/RNG/meta/accumulation/work state; the BF16 case uses Muon/AdamC with component-specific schedules. Three ten-token parallel evaluations pass. Optimizer-reset continuation preserves exported weights, anchors and training state. The existing analytical power-bilevel trajectory matches the preceding implementation exactly. All 110 train/evaluate command pairs parse; Bash checks cover 42 teacher cases, 20 baselines and the eight new KAN cases under fresh/skip-existing/automatic-resume selection. Existing 102 configurations are unchanged. README/paper counts, Python/JSON/shell syntax, LaTeX structure/references and archive checksums pass. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. Two-rank Gloo initialization was blocked by environment networking permissions before model execution; GPU/NPU and full-scale convergence remain unverified. The PDF was not rebuilt because the installed TeX environment lacks pdflatex.fmt. |
| Saturating run names | Renamed the fixed and bilevel saturating controls to use the teacher_saturating prefix and labeled their equation saturating in generated tables. All 102 experiment settings and their relative order are preserved, including 34 teacher cases. The teacher_saturating wildcard selects exactly four controls. Three Bash dry runs verify fresh selection, skip-existing and latest-checkpoint selection under the current names; generated commands parse. README generation agrees with the manifest. Teacher implementations and checkpoint provenance are unchanged; no training was rerun. |
| Zero-repeat-penalty teacher ablations | Added exactly three fixed-coefficient controls for saturating, shifted-power and mixture with kappa=0. All 99 existing configurations and their relative order are unchanged. The suite now has 102 runs, including 34 teacher cases (28 primary plus six additional-budget checks). CPU cost checks verify the effective zero coefficient, unchanged remaining coefficients and normalization, bounded nonnegative costs, and the expected action-cost difference. Six Bash dry runs cover full/teacher/baseline selection plus the new three-run filter under fresh, skip-existing and automatic-resume modes; emitted train/evaluate commands parse. Generated README tables and the paper's nine ablation groups agree. Shell syntax and LaTeX structure/references pass. Model/trainer source is unchanged; training and a PDF rebuild were not performed. |
| Reduced power-cost ablations | Removed twelve power-only sweeps while preserving every retained run's settings and order. The suite has 99 runs: 20 comparisons and 79 T-BOLT ablations, including 31 teacher cases (25 primary plus six additional-budget checks). Five Bash dry runs verify full/teacher/baseline selection, teacher skip-existing and teacher automatic resume; all emitted train/evaluate commands parse. Generated README tables match the manifest, and the paper's eight ablation groups sum to the same 31 teacher runs. Model/trainer source is unchanged; no new training results are claimed. |
| Current-format checkpoint loading | Eight CPU test methods cover complete configurations for all eight models; rejection of missing model fields, optimizer metadata/names, ScheduleFree+ options/precision and plugin provenance; explicit accumulation-state requirements; and AdamC/AdamW/Muon ScheduleFree+ round trips in BF16 with both supported state precisions. Tiny T-LoopFormer AdamC/ScheduleFree+ and T-BOLT plugin Muon/AdamC mixed-schedule runs resume from complete checkpoints with exactly matching model, optimizer, data/RNG and accumulation state. Optimizer reset preserves exported weights and counters, then trains successfully; all three resulting checkpoints pass ten-token parallel validation. All 111 experiment commands parse, and invalid/missing checkpoint steps are rejected. These are CPU regressions, not GPU/NPU or live DeepSpeed tests. |
| Checkpoint milestone scheduling | Real CLI runs cover constant/ramped accumulation, deferred and coalesced milestones, disabled periodic saves and off-grid resume. Filenames, payload counters and preceding loss logs agree. Model/optimizer/data/accumulation trajectories are unchanged; resumed RNG state also matches exactly. |

| Restored native MoR baseline | 20 CPU checks pass, including 12 exact comparisons with the pre-controller token-choice port across three retained-core sizes, FP32/BF16 and auxiliary-loss/loss-free balancing: outputs, losses, gradients and post-update state agree. Checks cover the original signed bias rule without centering, measurement-only profiling, independence from comparison-target metadata, removal of calibration APIs/options, rejection of removed controller configs, preservation of unrelated evaluation flags and unchanged non-MoR matrix rows. Four tiny hybrid-LFM2 runs resume exactly with matching model, optimizer, data/RNG and work state, including BF16 loss-free Muon+AdamC ScheduleFree+ with activation checkpointing. All evaluate without calibration. Launcher checks cover 111 full-suite, 43 teacher and 20 baseline cases under fresh/skip/resume, plus profiling commands. These are CPU regression checks, not full-scale convergence or GPU/NPU/live-DDP validation. |
| Bounded and measured-gain teacher variants | 21 CPU checks cover bounded/concave utilities, envelope corners, invalid domains, first-repeat controls and matched-exponential cost/router-gradient equivalence, probe replay, true final-head CE, detached predictor fitting, RNG isolation, FP32 predictor state under BF16, higher-order hypergradients and narrow legacy-config migration. Six tiny hybrid-LFM2 cases cover the three new analytic bilevel curves plus fixed-coefficient measured gains, bilevel measured gains, and BF16 mixed ScheduleFree+/linear/constant with activation checkpointing. All resume exactly with matching model, optimizer, data/RNG, probe/meta state and work totals; the three measured cases also pass causal-prefix evaluation. Predictor optimizer reset and previous analytic-teacher trajectory/continuation pass. Launcher checks cover all 111 rows, 43 teacher rows and 20 baselines under fresh, skip-existing and automatic-resume scenarios. These are CPU smoke/regression checks, not full-scale ablation results or GPU/NPU/live-DDP validation. |
| Gradient accumulation schedule | 17 CPU tests cover integer ramps/caps, exact update horizons, checkpoint validation, gradient equivalence to explicit batches (AdamW and ScheduleFree+), final partial windows, MoR warm-up and a mocked DeepSpeed window API. All eight methods complete tiny scheduled runs. Four training cases resume with identical model/optimizer/data/RNG state, including BF16 AdamC ScheduleFree+, WSD/loss-free MoR and mixed policies with bilevel teacher updates. Optimizer reset preserves the ramp and recalculates the remaining LR horizon. Fixed-default trajectories and an older fixed-accumulation checkpoint are checked against the preceding implementation. Launcher checks cover all 97 cases, 29 teacher-filtered cases and 20 baselines, including skip and automatic resume. Live Gloo initialization was blocked by the environment; GPU/NPU and DeepSpeed execution were not tested. |
| T-LoopFormer pretrained initialization and BF16 state | 22 offline CPU regressions pass: selected native-stack preservation on Llama/LFM2 in FP32/BF16, small-update accumulation, all-component hard-router training/checkpoint continuation, legacy precision/config loading, AdamC/AdamW/Muon master-state views, malformed-state rejection, and 100-update tiny BF16 learning. Twenty-update comparisons retain bit-identical FP32/FP64 trajectories and explicit legacy-BF16 behavior against the preceding kernel. The actual pretrained LFM2.5-350M initial-loss diagnostic is reported above. No long-run GPU/NPU convergence claim is made. |
| Earlier ScheduleFree+ stability: mechanics | 218 CPU tests pass: 87 paper-kernel regressions, 108 component-schedule checks and 23 safety checks. Thirty-two independent NumPy equation cases preserve the uncapped Algorithm 1 trajectory. Tests cover all 64 model-schedule combinations, 24 optimizer ownership combinations, ceilings across FP32/FP64/BF16, clipping-induced rate amplification, unclipped ScheduleFree+ ownership, ordinary/teacher clipping, overflow-resistant norms, named non-finite rejection before mutation, ceiling restoration/corruption and checkpoint migration. Eighteen ordinary global optimizer/schedule combinations retain exact prior behavior; old ScheduleFree+ state is intentionally rejected. |
| Earlier ScheduleFree+ stability: reported failure reproduction | A tiny hybrid LFM2 BF16 fixture uses K=8, budgets 1.5/0.75, batch 8, accumulation 128, zero-initialized ReZero and rates 1e-5/1e-4/5e-4. The previous implementation increases LM loss from 3.46 to 14.43 in four updates, reaches 27862.98 at the eighth window, then reproduces the reported non-finite-gradient clipping exception. The guarded implementation completes 4096 microsteps / 32 updates with finite model and optimizer state and logged LM loss in approximately 3.43–3.48. FP32 also completes the matched four-update fixture. This is a small CPU reproduction of the failure class, not the user's full pretrained GPU model or a convergence result. |
| Earlier ScheduleFree+ stability: CLI and launcher | Five tiny FP32/BF16 mixed-schedule cases pass exact model/optimizer/teacher/data/RNG resume and held-out evaluation, including joint and bilevel teachers and a partial accumulation window. Migration rejects previous ScheduleFree+ state; explicit reset preserves exported weights and training state and supports new updates. Fifteen successful new-policy train/resume invocations and five evaluations pass. Launcher dry runs parse 97 mixed full-suite, 29 teacher-filter, 20 baseline, 1 explicit-option, 97 ordinary-default and 97 all-model guarded command pairs; ordinary default commands are preserved. Python/JSON parsing, shell syntax, README tables and archive hashes pass. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. GPU/NPU/live distributed execution and full-model stability remain unverified. Tests remain outside the bundle. |
| Earlier component schedules: cpu mechanics | 114 new tests plus all 87 paper-based ScheduleFree+ regressions pass (201 total). Coverage includes all 64 backbone/router/gate schedule combinations, exact parity for all 24 global optimizer/schedule combinations without overrides, independent model/teacher clocks, split backbone roles, per-component defaults, distinct ScheduleFree+ policies, absent gradients, mixed iterate export, FP32/BF16 continuation, failed-save restoration, backend/options guards and assignment-change rejection. The paper's AdamC update equations are unchanged. |
| Earlier component schedules: cli continuation | Five tiny LFM2 FP32/BF16 runs cover AdamC, Muon/AdamW and Muon/AdamC, mixed WSD/linear/constant/ScheduleFree+, joint and bilevel teachers, five microsteps, accumulation two and a partial final window. Each resumes with exactly equal model, optimizer and full teacher/data/RNG state and passes held-out evaluation. A real existing global-only checkpoint continues exactly without reset. Assignment changes reject normal resume; explicit reset preserves weights/training state and recomputes automatic model horizons for remaining updates. Thirteen successful training/resume invocations and five evaluations were executed. |
| Earlier component schedules: launcher and limits | Full-suite (97), teacher-filter (29), baseline (20), explicit-default (1) and global-only (97) dry runs parse with the real CLI. All 97 global-only command pairs retain their arguments. Sixty-one real Bash launcher invocations with simulated model execution pass skip/resume, suite/filter/seed selection, checkpoint ordering, evaluation recovery and failure-restart cases while component overrides are active. Python/JSON parsing, generated README tables, shell syntax and archive checksums pass. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. GPU/NPU and live distributed execution were not rerun; blockwise ScheduleFree+ convergence is unverified. Tests remain outside the bundle. |
| Earlier paper-based ScheduleFree+ | 87 CPU tests pass. Thirty-two cases compare 12 updates each against an independent NumPy implementation of Algorithm 1, verifying all iterate/moment buffers and scalar coefficients, including raw versus corrected EMA, one-based annealing, LR/averaging warmups, negative/zero objectives and polynomial weights. Tests also cover nine FP32/FP64/BF16 optimizer-state round trips, all 24 feasible ownership combinations, group scaling, absent gradients, input guards, closure calls, failed-save restoration and old-policy rejection. Six tiny LFM2 train/resume/evaluate comparisons pass with identical model/optimizer/teacher/data/RNG state, including a bilevel-teacher triple composition, five microsteps, accumulation two and a partial final window. Sixteen successful training invocations include legacy migration and optimizer/schedule resets; six evaluations score eight tokens each. A real old reference checkpoint is rejected before normal continuation; explicit reset preserves exported x and training state and can perform new updates. All 194 full-suite train/evaluate commands parse with the new warmup options. Python/JSON parsing, generated README tables, shell syntax and archive checksums pass. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. Live two-rank Gloo initialization failed with Operation not permitted; GPU/NPU, live distributed execution and paper-scale convergence remain unverified. |
| Earlier optimizer and schedule consolidation | All six standalone optimizer/schedule modules are consolidated into depth_cli.py. Structural comparisons preserve every moved implementation except the two validator names; existing CLI functions are unchanged except for stable optimizer checkpoint identifiers. The pinned upstream AdamC ScheduleFree+ block remains byte-identical. 911 dependency-free checks pass, including ten scalar linear/WSD trajectories with continuation, 24 parameter-ownership combinations, old/new checkpoint state-interface fixtures (including wrappers and script/import module names), all 194 matrix command parses and all 24 optimizer/schedule parser selections. The full launcher dry run retains all 97 train/evaluate pairs and their arguments. Python parsing, shell syntax, generated README tables and archive checksums pass. PyTorch was unavailable for that refactor, so numerical optimizer updates, real checkpoint continuation and accelerator training were not rerun at that time. |
| Skip/resume and suite filters | Seventy launcher invocations pass using the real Bash runner and manifest code with simulated model execution. Coverage includes all 97 configurations, all/tbolt/baselines suites, teacher and other glob/exact filters, method/category selections, two seeds, mixed completed/interrupted/new runs, repeated completed runs and suite switching under a shared output root. Checks cover all skip/resume flag combinations, numeric checkpoint ordering, empty/temporary files, stale/malformed/mismatched evaluation results, dry/live decisions, custom roots, optimizer-reset forwarding, BUDDY prior reuse/missing-prior rejection, unused input paths, training failure/restart and post-completion shutdown-abort recovery. Fresh-run arguments for all 97 train/evaluate pairs match the preceding bundle. Matrix/model/optimizer/trainer files are unchanged. Generated README tables, shell syntax and archive checksums pass. This validates launcher orchestration; no new model-training, numerical-resume or accelerator execution is claimed. |
| Run naming consistency | All 61 D–H rows use unique budget-qualified identifiers; 39 primary run names are renamed and all 97 configurations retain the same settings and order. Every Run cell in D–H matches its manifest identifier, including teacher_power_fixed_reference_c150_p075. Five launcher dry runs pass for the full suite (97), reference filter (1), uniform-stability filter (2), teacher filter (29) and stress-budget filter (11). All 194 full-suite train/evaluate commands preserve experiment arguments; training/evaluation paths and W&B run names use the renamed identifiers. Generated README tables, Python/JSON parsing, shell syntax and archive checksums pass. No training was executed for this naming update. |
| Ablation budgets and launcher | The matrix validates all 97 unique configurations: 20 comparisons and 77 T-BOLT runs. All 38 existing D–H definitions change only their budgets; one primary full-method control and 22 matched-budget checks are added. Fourteen launcher scenarios pass, including full/all=97, T-BOLT=77, baselines=20, teacher=29, each D–G group=8, teacher budget subsets=3, multiple seeds, evaluation-only and conflicting global budget fallbacks. All 36 A–C training commands match the preceding bundle. All 194 generated train/evaluate commands parse using the CLI parser extracted from source without importing training dependencies. Python/JSON parsing, shell syntax, generated README tables, preserved model/optimizer source and archive checksums pass. No training, accelerator or convergence experiment was executed for this matrix update. |
| Earlier optimizer/reference checks | 75 CPU optimizer tests plus all 24 plugin-provenance regressions pass (99 tests). Twelve 12-update comparisons match the unmodified AdamC source bit for bit in FP64/FP32/BF16, with nonzero EMA, unequal group rates/epsilon, absent/delayed gradients, averaging warmup, momentum annealing and zero/negative objectives. Tests also cover all 24 feasible role combinations, Muon public-update/momentum ownership, AdamC's closed-form decay, tied/head/embedding ownership, exact resume, failed-save restoration, malformed checkpoints and backend/option guards. |
| Earlier training and compatibility | 29 successful tiny hybrid-LFM2 CPU training/resume invocations and nine held-out evaluations cover Dense/T-BOLT, all adaptive/Muon compositions, a triple composition with bilevel teacher, constant/linear/WSD/ScheduleFree+, FP32/BF16, accumulation 2 and a partial final window. Nine resumed runs match uninterrupted model, optimizer and full teacher/data/RNG state exactly. Ordinary constant AdamW/Muon model and moment trajectories match the earlier generic-wrapper implementation, including continuation of checkpoints from that implementation. Explicit ScheduleFree+ migration and optimizer/schedule switching retain weights and data/RNG; an AdamC-SF+ to Muon/AdamC-WSD switch also performs subsequent updates. |
| Earlier launcher and limits | All 74 train/evaluate pairs remain for 20 optimizer/schedule combinations, plus triple-role overrides and explicit decay/betas. Default constant launcher commands are unchanged. Python/JSON parsing, shell syntax, generated README tables, source hash and archive checksums pass. Runtime: Python 3.12, PyTorch 2.15.0+cpu. Live two-rank Gloo initialization failed with Operation not permitted (socket restrictions), so DDP/ZeRO numerical equivalence is unverified. No CUDA, Ascend NPU, DeepSpeed, large-model convergence or throughput validation is claimed. Test fixtures remain outside the ZIP. |
| Earlier generic-wrapper optimizer/schedule separation | 50 new CPU tests plus all 24 plugin-provenance regressions pass (74 total). They verify actual AdamW/Muon calls and momentum ownership, both decay modes, FP32/BF16 master-state resume, unchanged teacher rates, schedule boundary values, raw EMA and relative group scaling, failed-save restoration, option/backend guards and schedule/dtype mismatch rejection. A special AdamW/quadratic-y configuration matches the pinned AdamC reference over 12 updates in FP32/FP64. |
| Earlier generic-wrapper training and migration | Twenty-one successful tiny hybrid-LFM2 CPU training/resume runs cover AdamW/Muon plus ScheduleFree+, linear decay and WSD, FP32/BF16, a bilevel teacher plugin, accumulation 2 and a partial final window. New resumes match model, optimizer/policy and complete teacher/data/RNG state exactly. Constant AdamW and Muon/AdamW trajectories match the earlier combined-optimizer implementation. Explicit migration from the earlier combined-optimizer implementation and optimizer/schedule resets preserve exported weights and data/RNG. Seven new-checkpoint evaluations and one evaluation of an unchanged export from the earlier combined-optimizer implementation pass; the latter exactly matches its earlier validation result. |
| Earlier generic-wrapper launcher and scope | All 74 train/evaluate pairs preserve selected optimizer and schedule for six AdamW/Muon by linear/WSD/ScheduleFree+ combinations. Default commands remain identical to the earlier combined-optimizer implementation; invalid and unsupported selections fail. Python/JSON parsing, shell syntax, generated README tables and archive checksums pass. CPU mechanics and continuation checks do not establish convergence, throughput, CUDA, Ascend NPU or live DDP/ZeRO behavior. Tests remain outside the delivered ZIP. |
| Earlier combined-optimizer regression | 26 ScheduleFree+ CPU tests and all 24 plugin-provenance regressions pass (50 total). Checks cover 12-step FP32/FP64 comparisons with the pinned reference at polyak_beta=0, raw EMA/bias correction and warmup, shared group statistics, FP32/BF16 master-state preservation, exact continuation, failed-save restoration, dtype mismatch, malformed options/state and unsupported backends. Simulated two-rank gradient/loss means agree with a combined batch; this does not validate a distributed runtime. |
| Earlier combined-optimizer training and evaluation | Seventeen successful tiny hybrid-LFM2 CPU training/resume runs cover Dense and T-BOLT in FP32/BF16, a bilevel SaturatingTeacher plugin, accumulation 2, five microsteps and a final partial window. Normal resumes match model, optimizer and complete teacher/data/RNG state exactly. Both optimizer-switch directions and averaged-x export pass; five causal-prefix evaluations score eight tokens each. Logged Polyak objectives match accumulated losses. Disabled ScheduleFree+ preserves the preceding AdamW and default Muon/AdamW trajectories under matched initial RNG state. Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. |
| Earlier combined-optimizer launcher, packaging and limits | Dry runs preserve all 74 train/evaluate pairs and the preceding default commands; opt-in JSON options reach every selected training run. Unsupported ZeRO stages are rejected. Python parsing, shell syntax, generated README tables and ZIP checksums pass. The bundle contains one README and no tests. A live two-rank Gloo test was blocked by socket permissions. Full-scale convergence, throughput, CUDA, Ascend NPU, live DDP and DeepSpeed were not validated; That earlier implementation rejected ZeRO/DeepSpeed stages 1/2/3; current native stage-1 support is described above. |
| Plugin-provenance plugin checkpoint provenance | 24 regression checks pass for native metadata writing, legacy source-hash recovery, saved-config normalization reconstruction, mismatched/malformed metadata, changed/missing source hashes, built-in compatibility and the DeepSpeed resume guard (mocked, not a live engine run). Nine tiny hybrid LFM2 CPU training/resume runs and eight successful causal-prefix evaluations cover K=8, compute=1.8, parameter=0.8, fixed/bilevel plugins and FP32/BF16. Checkpoints created before the plugin-provenance fix reproduce the reported BF16 evaluation failure, then evaluate with the provenance fix without file changes. Resume from their step-2 checkpoints matches uninterrupted model/optimizer/complete training state exactly; new checkpoint evaluation matches the recovered original. A legacy plugin optimizer switch also completes. Each evaluation scores 32 tokens at validation length 16. Python parsing, generated README tables, shell syntax and archive checksums pass. No full-scale LFM2.5-350M, CUDA/Ascend or live DeepSpeed execution is claimed. |
| Authentication authentication regression | 39 authentication checks and all 26 document-partition regressions pass (65 total). The original empty Bearer header failure is reproduced with the installed Hub header builder and HTTP protocol validator; patched dataset metadata/shard and model/tokenizer cache-miss paths pass using mocked network calls. All four authenticated CLI commands handle unset, blank, whitespace and padded token input; cached-token and explicit bool semantics are retained. Four full-suite launcher dry runs preserve all 74 train/evaluate pairs without exposing tokens. A tiny CPU Llama bilevel training run with an empty environment token and a resume with whitespace credentials match model, optimizer and complete training state exactly, including teacher/data/RNG state. Python parsing, shell syntax, generated README tables and archive checksums pass. No live remote authentication/download or accelerator run was performed. |
| Document-partition partition regression checks | 26 CPU tests pass: complementary/exhaustive document sets after packing, exact duplicates, deterministic 1% defaults, invalid settings, no fallback for an empty partition, streaming/cached Arrow paths, three simulated ranks, both target protocols, mixture streams, partial long-document buffers, exact continuation and rejection of changed fraction/seed/side/algorithm. Old unpartitioned dataset state-v2 signatures are retained. Cached Arrow datasets without a num_shards attribute are now supported. |
| Document-partition training and prior calibration | Ten tiny-Llama training/resume runs and one three-layer BUDDY prior-calibration run pass. FP32/BF16 automatic holdouts resume model/optimizer/data/RNG/teacher/work state exactly; optimizer switches preserve both data positions. Fixed and bilevel controls consume identical training data. An actual explicit-source checkpoint from the unified teacher-ablation suite continues exactly in the automatic-holdout implementation. Cached Arrow and streaming Parquet yield identical model/optimizer state after two steps. BUDDY prior provenance matches the training partition and rejects mismatches. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2, Datasets 4.4.2. |
| Document-partition launcher and packaging | 13 launcher scenarios pass, covering all 74 runs, 54 T-BOLT and 20 comparison runs, the 23 teacher rows over multiple seeds, explicit-source override, unpartitioned legacy filters, evaluation-only operation and invalid fraction/seed combinations. Every training/prior command receives the same fraction/seed. All 74 experiment definitions remain unchanged. Generated README checks, Python parsing, shell syntax, archive checksums and LaTeX compilation pass; changed appendix pages were visually inspected. Tests remain outside the bundle. No new full-scale, accelerator or live distributed training results are claimed; the supplied references.bib remains absent. |
| Unified-suite merged experiment suite | 21 launcher scenarios pass: full/all=74, T-BOLT=54, baselines=20 and teacher filter=23; fixed-only/budget filters, multiple seeds, evaluation-only and completed-run skipping; early rejection of missing tuning data and incompatible backend/attention/batch/length settings; automatic and explicit tuning lengths. With equal explicit runtime settings, all 74 generated train/evaluate argv pairs match the original 51 plus the former 23-run teacher manifest exactly. Original run settings/order, all model files and depth_cli.py are byte-identical to the learnable-teacher implementation. Generated README tables, Python parsing, shell syntax, archive checksums and LaTeX compilation pass; edited appendix pages were visually checked. These are launcher/configuration checks, not newly executed training results. |
| Learnable-teacher teacher regression/integration checks | 50 CPU tests pass. Coverage includes all four equation families at K=1/2/8/32 against independent FP64 references, fixed envelopes, bounded initialization, plugin validation, config migration, per-parameter rates, ordinary/joint/bilevel gradient separation, finite-difference hypergradients, causal-prefix isolation, context restoration on errors, and matched-normalization gradient scaling. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. |
| Learnable-teacher compatibility and hybrid backbone | Loading an actual fixed-teacher checkpoint from the original fixed-affine implementation reproduces its next loss, TGR, gradients and updated weights exactly. Tiny LFM2 FP32/BF16 hyperupdates change teacher values and support finite subsequent ordinary updates. These are small CPU fixtures, not pretrained LFM2.5-350M accelerator validation. |
| Learnable-teacher training/optimizer continuation | Nine tiny-Llama CLI runs pass: FP32 Muon/AdamW to AdamW and BF16 AdamW to Muon/AdamW, each with uninterrupted training, exact same-optimizer resume, and explicit optimizer reset/switch; plus fixed, joint and plugin runs. The bilevel runs use activation checkpointing, Gumbel routing, five microsteps, accumulation 2 and a partial final window. Exact resume preserves model/optimizer/data/RNG/tuning/work state; switches preserve teacher values and tuning position while applying new rates and fresh moments. Logged TGR stays in [0,1]. |
| Learnable-teacher ablations and packaging | The separate manifest generates all 23 teacher train/evaluate pairs. The original 51 definitions and all seven comparison model/config pairs are byte-identical to the original fixed-affine implementation. Python parsing, shell syntax, generated README tables, archive checksums and LaTeX compilation pass. The new appendix was visually inspected. No full-scale ablation outcomes are claimed. |
| Learnable-teacher validation limits | Live two-rank Gloo/ZeRO-1 execution could not initialize its rendezvous because networking was unavailable in this environment. CUDA, Ascend NPU and DeepSpeed were not executed. Learned modes reject FP16 and DeepSpeed-2/3. The source materials still omit references.bib, leaving the two existing bibliography citations unresolved; all LaTeX internal references resolve. Tests and fixtures remain outside the delivered bundle. |
| Fixed-affine affine regression checks | 66 CPU tests pass, including FP32/BF16 importance, K=1/2/8/32, detached and differentiable teachers, independent FP64 loss references, raw-gradient scaling, cost bounds and ranking, padding/empty masks, equal-cost neutrality, zero/extreme teacher coefficients, invalid parameter rejection, and negative-influence roundoff. Checkpoint/optimizer-switch regressions and the default affine constants also pass. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. |
| Fixed-affine training and compatibility | Six tiny-Llama FP32/BF16 CLI runs pass with activation checkpointing, accumulation 2, five microsteps and a final partial window. Same-optimizer resumes are exact within the original fixed-affine implementation; optimizer switches in both directions retain data position and counters. Every logged normalized teacher loss is in [0,1]; run configs identify fixed_affine_fp32 and record the constants. An actual checkpoint from the softmax teacher implementation loads and completes an optimizer update. Separate FP32/BF16 checks with K=8, compute=1.8 and parameter=0.8 satisfy the projected budgets and have finite backward passes. |
| Fixed-affine packaging and limits | Changes are confined to the T-BOLT teacher construction/config validation/diagnostics, CLI normalization metadata, this README and checksums. The launcher, all 51 experiment definitions, optimizer-switch implementation, configuration fields/schema and all seven other model implementations are unchanged from the softmax teacher implementation. Python parsing, generated README checks, archive checksums and LaTeX compilation pass. The supplied materials still lack references.bib; no CUDA, Ascend NPU, DeepSpeed or live distributed validation is claimed for the original fixed-affine implementation. |
| Softmax-teacher softmax regression checks | 37 CPU tests pass: FP32/BF16 importance, K=1/2/8/32, detached and differentiable teacher gradients against an independent FP64 normalization, finite bounded loss under large signed costs, padding/empty masks, uniform-cost neutrality, action-cost ranking, and checkpoint/optimizer-switch regression coverage. |
| Softmax-teacher training and compatibility | Six tiny-Llama FP32/BF16 CLI runs pass with activation checkpointing, accumulation 2, five microsteps and a final partial window. Same-optimizer resumes are exact within the softmax teacher implementation; switches in both directions retain data position and counters. Every logged normalized teacher loss is in [0,1] and run configs identify softmax. An actual checkpoint from the raw-cost teacher implementation also loads and completes an optimizer update under the new objective. Separate FP32/BF16 K=8, compute=1.8, parameter=0.8 checks satisfy the projected budgets and have finite backward passes. |
| Softmax-teacher packaging and limits | The model change is limited to T-BOLT's teacher-cost normalization; depth_cli.py changes only the recorded transform name. The launcher, all 51 experiment definitions, optimizer-switch implementation, configuration schema and other model files are byte-identical to the raw-cost teacher implementation. Python parsing, generated README checks, archive checksums and LaTeX compilation pass. The supplied references.bib is still absent; no CUDA, Ascend NPU or distributed runtime validation is claimed for the softmax teacher implementation. |
| Optimizer-switch teacher loss and checkpoint regression checks | 33 CPU tests pass: action counts 1/2/8/32, FP32/BF16 importance, detached/non-detached teacher gradients, padding/empty masks, large signed costs, AdamW ↔ Muon/AdamW switches, same-optimizer reset, legacy optimizer dictionaries, saved learning rates, metadata/moment-shape guards and incompatible resume rejection before partial loading. |
| Optimizer-switch training continuation | Six tiny-Llama CLI runs cover FP32 and BF16, Gumbel routing, activation checkpointing, five microsteps, accumulation 2 and a final partial window. Same-optimizer resume from step 2 matches uninterrupted model/optimizer state exactly. Switches in both directions preserve data position and counters, use the new learning rate, and start fresh optimizer moments. Runtime: Python 3.12, PyTorch 2.15.0+cpu, Transformers 5.20.2. |
| Optimizer-switch suite and manuscript | Fresh/resumed shell dry runs retain 51 train/evaluate pairs and add the reset flag only to resumed commands. Projection self-test, Python parsing, shell syntax, generated README checks and archive checksums pass. The companion LaTeX compiles without overfull boxes; bibliography citations remain unresolved because the supplied source did not include references.bib. The unused bbm package import was removed. |
| Optimizer-switch validation limits | Live two-rank Gloo/ZeRO-1 testing was blocked by this environment's socket permission restrictions. CUDA, Ascend NPU and DeepSpeed were not executed. Native ZeRO-1 uses the existing sharded optimizer path with the new explicit state-reset option; distributed numerical equivalence is not claimed. Tests remain outside the deliverable bundle. |
| Earlier Ponder numerical fixes | Actual predecessor stage bodies on the same current HF backbone, with forced final-depth routing and predecessor scaling, match logits exactly in FP32 and BF16. Identical supplied latent states give exactly equal partial/full/sequential fusion in both precisions. |
| Earlier Ponder runtime | Twenty-four Llama/LFM2/Qwen3.5 CPU cases cover FP32/BF16, eager/SDPA and bias/augmentation: finite gradients, exact activation-checkpoint gradients, padding, causality and cached/recomputed agreement. Maximum cache difference is 8.94e-8 FP32 and zero BF16 in these fixtures. Memory endpoints and gradients pass. |
| Earlier Jacobi evaluation | Twenty-four additional mixed-survival cases check deterministic iterations, hard-pruned keys, finite all-latents-pruned outputs, truncation, causality and total/additional-step metrics. At 16 refinements the fixed-router fixture matches sequential evaluation within 8.94e-8 FP32 and exactly in BF16. Separate learned-router convergence cases pass at 24 refinements; this does not certify convergence in trained large models. |
| Earlier Penalty conventions | Forced high CE confirms floor zero loss/gradient, fractional_mean's full-minimum effect and fractional_mass's sub-token attenuation. All three global objectives/averaged gradients match concatenated references with simulated two-rank unequal/empty populations. No live distributed runtime is claimed. |
| Earlier Shared initialization | Every initial backbone tensor matches across all eight peer methods under the optional predecessor recipe in FP32 and BF16. Output-projection bounds, epsilon, untied embeddings, padding initialization, invalid combinations and five embedding-scaling choices pass. |
| Earlier Training and reports | Pretrained FP32/BF16 Ponder five-microstep runs resume exactly with accumulation 2 and activation checkpointing. Shared-recipe Dense/T-BOLT/Ponder scratch runs also resume exactly and reload for evaluation. Cached/Jacobi evaluation of the same checkpoint records overrides and exports separate step units; BUDDY prior generation/matching includes the shared recipe. |
| Earlier Other-method preservation | Sixteen the augmented-attention PonderLM implementation/the PonderLM precision update CPU FP32/BF16 cases across the seven other methods (both BUDDY routing modes) match exactly for logits, losses, gradients, routing/work metrics, causal/parallel scoring and Harness likelihood/rolling/generation. BUDDY's only source change is recipe provenance plumbing. |
| Earlier Suite and packaging | Both initialization-recipe dry runs preserve 51 train/evaluate pairs, one BUDDY prior command, common conditioning and separate 9/17 T-BOLT/literature limits. All 31 T-BOLT ablation definitions remain unchanged; only the Ponder row adds its explicit warm-up option. Schema-8 config round trips, rejection of schema 7, Python parsing, shell syntax, generated README checks and the built-in projection self-test pass. Tests stay outside the bundle. |
| Earlier Numerical preservation | 49 cases across tiny Llama, LFM2 and Qwen3.5 models matched the initial shared implementation bit-for-bit for initial parameters, logits, losses, gradients, routing/work metrics and resource profiles. Model algorithms and scoring/accounting functions are unchanged. |
| Earlier Training and exact resume | All eight methods completed two-step CLI training, checkpoint resume and local evaluation; resumed tensors equal uninterrupted training bit-for-bit. |
| Independent model package | Model imports work before or after CLI imports and from another working directory. Model construction does not import `depth_cli`; direct loading is uninstrumented. Attaching the CLI meter twice does not duplicate hooks. |
| Current interfaces | Model/checkpoint schema is 8; experiment-matrix schema remains 4; packed-data state is version 2. The T-BOLT method and suite identifiers are `tbolt`; grouped run names use `compare_tbolt_*`. All eight configurations round-trip through serialization. Retired identifiers are rejected by the CLI, config loader, manifest loader and shell selectors. |
| Earlier Experiment preservation | All 51 training/evaluation pairs retain the same settings and order after the identifier rename. The 102 generated commands match the prior settings; the T-BOLT suite selects 31 runs and its comparison filter selects 3. Dependency pins are unchanged. Generated README tables and shell syntax passed. |
| Earlier Identifier rename | T-BOLT and Dense completed CPU training, exact resume and evaluation with the current method IDs; trained tensors and validation metrics match the architecture-neutral implementation exactly. Python source structure differs only in renamed string values and comments. |
| Earlier Unified CLI reporting | Actual Dense/T-BOLT/MoR shell training, evaluation and profiling completed. Saved checkpoint/evaluation metadata and JSON/CSV reports use the new method IDs and grouped run names. Profiles, work counters and validation metrics match the architecture-neutral implementation. Separate 2/3-step allowances yielded 16/24 training tokens; strict auditing rejected incomplete/unmatched comparisons. |
| Earlier MoR token-choice alignment | 192 isolated cases against the actual pinned upstream class: FP32/BF16 forward outputs and weighted balance/z-loss values match exactly. Linear/MLP/wide-MLP initialization, topk ties, temperature, alpha, sigmoid/unweighted/loss-free variants checked. Backward max absolute differences were 2.39e-7 in FP32 and 0.0078125 in BF16; gradients passed tolerance checks, not a bit-parity claim. |
| Earlier MoR training state | All eight methods passed two-step CLI training, exact resume and validation. Additional five-microstep MoR runs with BF16, random routing, and warmup/loss-free balancing resumed bit-for-bit; accumulation included a final partial window. |
| Earlier MoR backbone/padding | Real tiny Llama, LFM2 and Qwen3.5 models passed padded FP32/BF16 forward/backward checks. Dropped batch rows match independent sequence execution. Hybrid eager attention no longer emits NaNs for fully masked padding queries. |
| Earlier Fair initialization and preservation | Dense, T-BOLT and MoR start with exactly matching retained backbone tensors under both pretrained and seeded-random initialization. Across 43 non-MoR cases, initial state, valid logits, losses, gradients, metrics and profiles match the method-identifier update bit-for-bit. All 51 runs remain ordered; only the three MoR option sets changed. |
| Earlier MoR loss-free state | Native bias dtype and int64 counts checked through five module dtype casts. Counts 257/513/1025 stay exact; update direction is correct at 2^24 +/- 1. One thousand updates match upstream's FP32-increment/native-bias arithmetic, including BF16 saturation at +/-0.5. Empty windows are no-ops. |
| Earlier MoR checkpoint and CLI checks | FP32/BF16 state round trips preserve scores and top-1 choices over 200,000 synthetic tokens and preserve pending-window updates. Floating-count checkpoints are rejected. Five-microstep CLI runs for FP32/BF16 loss-free warmup and default BF16 loss balancing resume bit-for-bit with a partial final accumulation window; standalone loading and held-out evaluation pass. |
| Earlier MoR source and padding checks | Reran all 192 pinned-core cases with native bias dtype: forward/router objectives match exactly, gradients pass the same tolerances as the initial token-choice MoR implementation. Real tiny Llama/LFM2/Qwen3.5 FP32/BF16 checks pass. Additional BF16 loss-free left/right-padding and future-token perturbation checks pass. Integer all-reduce behavior was checked with a mocked collective, not live multi-rank training. |
| Earlier Preservation and packaging | Default loss-balanced BF16 MoR training state matches the initial token-choice MoR implementation bit-for-bit. Other model, CLI, shell, config and dependency files are byte-for-byte unchanged. All 51 train/evaluate pairs remain in the full dry run, including separate T-BOLT/baseline step limits. README tables, Python compilation and shell syntax pass. |
| Earlier ANIRA generic core alignment | 144 isolated cases use actual unchanged upstream class bodies: early FP32/BF16 and online FP32, depths 1/2/4, training/evaluation, two temperatures, two activation functions and both input-projection bias settings. Forward outputs, weighted KL and checked input/router/core/norm gradients are exactly equal on these CPU fixtures. Sixteen router initialization/output cases also match exactly. This is component parity, not full-model or GPU parity. |
| Earlier ANIRA routing and objectives | All four early inference statistics match upstream in FP32/BF16. Missing early RMSNorm and BF16 halting-boundary counterexamples are resolved. Both paths execute all configured loops. Online FP32 state with BF16 CPU autocast matches upstream forward/KL in training/evaluation. The three KL-mask modes and empty labeled population are checked. |
| Earlier ANIRA models and resume | Both variants on tiny Llama/LFM2/Qwen3.5 pass FP32/BF16 padded forward/backward, causal perturbation and checkpoint round-trip checks. Four five-microstep CLI runs (early/online, FP32/BF16) resume bit-for-bit with accumulation 2 and a final partial window, then pass standalone loading and held-out evaluation. Old ANIRA parameter layouts are rejected. |
| Earlier ANIRA options and experiment preservation | Configs serialize including custom priors/modes. Manifest validation uses each row's depth and T-BOLT budget/override context; matching prior lengths are accepted and mismatches rejected. All 51 training/evaluation pairs retain their settings and order. Other model algorithms, CLI, shell, matrix and dependency files remain byte-for-byte unchanged. |
| Earlier ANIRA controls | The 144 pinned-core cases pass again with explicit native/scratch controls. Four warm-start cases exactly match the actual upstream initializer. Four separate-layer early/online train/eval cases exactly match upstream outputs, weighted KL and checked gradients. The early CPU autocast gate-gradient counterexample is resolved. |
| Earlier ANIRA runtime | 16 tiny Llama cases cover both variants, both precisions, eager/SDPA and shared/separate recurrence with finite padded forward/backward, causality, FP32 control temperature, labeled eval CE+KL and optimizer ownership. Twelve tiny Llama/LFM2/Qwen3.5 cases cover new defaults. Shifted/empty KL masks and strict saved-config loading pass. |
| Earlier ANIRA training | Four early/online FP32/BF16 CLI runs resume exactly with five microsteps, accumulation 2 and a partial final window; standalone checkpoint loading and CE-only validation pass. CPU checks do not establish CUDA AMP or DeepSpeed execution parity. |
| Earlier Attention and preservation | The matched single-core Llama eager fixture produces exactly equal logits to the actual upstream decoder bodies in FP32 and BF16. Forty non-ANIRA SDPA cases across Llama/LFM2/Qwen3.5 match the initial ANIRA implementation bit-for-bit for initial state, valid logits, losses, gradients, metrics and resource profiles. These are controlled CPU checks, not universal backend parity. |
| Earlier Experiment/package preservation | All 51 ordered train/evaluate pairs remain, with separate 2/3-step dry-run allowances. Only the three ANIRA option objects changed. The shell, CLI, requirements and T-BOLT model/config are byte-for-byte unchanged. Generated README tables, Python compilation, shell syntax and archive checksums pass. |
| Earlier T-LoopFormer source components | 80 matched-block cases against the unchanged pinned dynamic module cover token/expert routing and the FP32 router-disabled path, train/eval, full/short schedules, depths 2/4 and batches 1/2. CPU FP32/BF16 logits, native source objectives and checked core/modulation/time gradients match exactly in hard mode. Zero-dropout fixtures isolate the routing/core boundary; the source's failing native-BF16 router-disabled path is excluded. |
| Earlier T-LoopFormer regressions | All nine original depth/rerouting/shortcut counterexamples now match source behavior. Thirty-two linear/MLP routing cases match selected masks, scores and auxiliary values. All 250 discrete schedule draws and subsequent Python RNG states match upstream; six time-embedding cases match in FP32/BF16. The initial T-LoopFormer implementation's then-default STE preserves hard forward outputs and supplies a nonzero router gradient; it deliberately differs from the source backward pass. |
| Earlier T-LoopFormer runtime | Eighteen tiny Llama/LFM2/Qwen3.5 FP32/BF16 cases cover all three routing modes with padded finite forward/backward, activation checkpointing and causal-prefix scoring. One-token expert prefixes work. Hidden alignment equals detached-teacher normalized-hidden MSE and has no direct vocabulary-head gradient. Six mode/architecture cases preserve base tensors and assign parameters exactly once to the intended native/DeepSpeed groups; this is not a DeepSpeed runtime test. |
| Earlier T-LoopFormer training and preservation | Four CLI runs (token FP32/BF16, expert FP32, router-disabled BF16) resume bit-for-bit with five microsteps, accumulation 2 and a final partial window, then pass standalone loading and evaluation. All 51 ordered train/evaluate pairs remain; only the three T-LoopFormer rows change to D=3 and explicit routing options. The other 48 rows and all other model/CLI/shell/dependency files are unchanged. Separate 2/3-step allowances, generated README tables, Python compilation, shell syntax and archive checksums pass. |
| Earlier T-LoopFormer hard-routing controls | Four token/expert linear/MLP cases run three AdamW updates: router gradients stay None and weights remain exact, while backbone gradients are nonzero. Full-stack and retained-prefix recurrence, unsupported-steps rejection, complete saved configs and existing DDP unused-parameter configuration pass. DDP configuration inspection is not a live distributed execution test. |
| Earlier T-LoopFormer precision and reduction | Thirty real-model clock cases cover FP32/BF16/FP64, native/promoted controls and depths 3/6/8/12/512. Promoted clocks follow FP32 arithmetic, including the D=512 saturation counterexample. The BF16 softmax boundary case now continues at probability 0.5009765625; native mode remains at 0.5. The previous 32-term expert auxiliary reduction discrepancy is exactly zero after preserving sequential addition order. |
| Earlier T-LoopFormer source and runtime checks | All 80 matched-block source cases pass again with exact outputs, objectives and checked gradients. Native control mode is used for literal native-BF16 source comparisons; those checks do not establish default CUDA-AMP parity. All 250 schedule/RNG and six time-embedding cases pass. Eighteen tiny Llama/LFM2/Qwen3.5 cases with new defaults pass finite padded forward/backward, activation checkpointing and causal-prefix checks; one-token expert evaluation is retained. |
| Earlier T-LoopFormer continuation and suite | Five CLI runs (hard token FP32/BF16, hard expert FP32, router-disabled BF16, STE BF16) resume with bit-identical model, optimizer, data/RNG state and configuration after five microsteps, accumulation 2 and a partial final window, then pass checkpoint loading and evaluation. All 51 ordered train/evaluate pairs remain, with separate 2/3-step allowances; only three T-LoopFormer option objects change. Other models, shared CLI, shell and dependencies are byte-identical. Generated README tables, Python compilation, shell syntax and archive checksums pass. |
| Earlier Shared target protocol | All eight methods pass aligned-target CE/finite-backward checks on three tiny backbones in FP32/BF16 (48 cases). The packer supplies L inputs/L targets, preserves look-ahead boundaries and exact resume, and rejects a changed protocol. Auxiliary LM heads and ANIRA next-token KL masks follow the same alignment. |
| Earlier X-MoD precision and diagnostics | Learned FP32 norm values survive BF16/device conversion; source norm forward/backward and rotation application match bit-for-bit in controlled fixtures. Eight hybrid attention cases match native attention with only the rotation arithmetic replaced. Executed matmul counts agree. Checkpointed/non-checkpointed logits, gradients and agreement metrics match; metrics do not change during backward. |
| Earlier X-MoD source/core and runtime | 108 matched-source-block training cases retain exact outputs, with small FP32 gradient-rounding differences (maximum 7.45e-9); source files are unchanged. Twelve real-backbone CPU FP32/BF16 eager/SDPA cases pass padded training, checkpointing, empty selections and causal suffix checks. GPU/FA2/distributed parity is not established. |
| Earlier X-MoD continuation | Four five-microstep CLI runs (FP32/BF16 AdamW, FP32 Muon/AdamW, explicit-layout BF16) pass exact model/optimizer/data/RNG resume from step 2 with accumulation 2 and a partial final window, then held-out evaluation. Each run records 40 input and 40 supervised tokens. |
| Earlier Shared scratch continuation | Dense and T-BOLT BF16 runs using initialization std 0.006 complete five microsteps, exact resume from step 2 with accumulation 2, and validation. Separate targets yield 40 input and 40 supervised tokens; no X-MoD-only scratch recipe is introduced. |
| Earlier PonderLM-3 mechanisms | Twenty-four tiny CPU Llama/LFM2/Qwen3.5 cases cover FP32/BF16, eager/SDPA and bias/augmented attention: finite training gradients, exact activation-checkpoint outputs/gradients, cached/recomputed agreement, padding and causality. Native unit-survival transitions, zero-survival removal and survival gradients pass. Augmented attention outputs/gradients match direct bias within FP32 tolerance. |
| Earlier PonderLM-3 reference checks | Extracted predecessor stage methods on the same current HF backbone match logits/gradients exactly in the fixed-final-stage fixture. Independent native cached Llama reference agrees. Tiny-probability removal differences fall below 6e-8 across all three tested backbones; the four-token/one-extra-step fixture processes 8 decoder positions instead of 36. These are implementation checks, not trained-model claims. |
| Earlier PonderLM-3 training/packaging | Five-microstep FP32/bias and BF16/augmented CLI runs with accumulation 2, activation checkpointing and sampled refinements resume exactly from step 2, including model/optimizer/data/RNG state and comparison totals. Each records 40 input / 35 supervised tokens; held-out validation scores exactly 13 targets and resource profiling succeeds. The dry run retains 51 train/evaluate pairs, independent 9/17 T-BOLT/literature step limits and common conditioning; only the Ponder option object changes. |
| Earlier PonderLM-3 distributed objective | Simulated two-rank collectives verify global penalty values and averaged parameter gradients against concatenated-batch references for floor/fractional rounding, unequal populations and a zero-target rank. Live Gloo initialization was blocked by the environment before collectives ran; multi-device runtime parity remains unverified. |
| Earlier BUDDY ownership refactor | Eighteen old/new CPU FP32/BF16 cases across all eight methods (both BUDDY routing modes) match exactly for training logits/losses/gradients, causal/parallel scores and metrics, Harness likelihood/rolling likelihood and generation. Nine prior/parent preparation cases and both prior data-source paths match the BUDDY supervision update, including byte-identical prior artifacts. A checkpoint from the BUDDY supervision update resumes with exact model/optimizer/data/RNG state; CLI training and request-history tests pass. Schema 7, CLI options and all 51 experiment definitions are unchanged. |
| Earlier BUDDY model corrections | Twenty-four tiny-model CPU cases cover Llama/LFM2/Qwen3.5, FP32/BF16, eager/SDPA and request/causal routing: finite gradients, fixed-route train/eval and native full-depth agreement, exact activation-checkpoint output/gradient checks. Independent full-block request STE and causal own-diagonal candidate checks pass. |
| Earlier BUDDY state and features | Eight cache/replay combinations cover both precisions, backends and routing modes. Active requests are projected in one batch. Nine K/V/K+V and feature-layer cases pass. Forced changing routes also match cached/replayed/incremental scoring; Harness batch sizes preserve scores. FP32-master BF16 autocast passes. Changing response tokens leaves the GRPO policy unchanged; predictor gradients do not update backbone/router. |
| Earlier BUDDY priors | Both Taylor aggregations, cosine and corpus-PPL calibration preserve model state. A synthetic counterexample verifies corpus PPL ordering. Explicit prior conventions and separate calibration data/work are serialized. |
| Earlier Shared CLI and preservation | All eight methods train with identical supervised-token counts. Router-stage model/optimizer/data/RNG exact resume, GRPO-only updates and conditional validation token limits are checked. The shell retains 51 train/eval pairs, separate literature step limits and all 31 unchanged T-BOLT ablation definitions. No tests are packaged. |
| Earlier Preservation | Forty-three other-method cases exactly retain the initial X-MoD implementation's initial values, logits, losses, gradients, metrics and profiles under ordinary labels. The new default training protocol deliberately changes supervision for every method. All 51 experiment definitions/order remain; only three X-MoD option objects gain explicit source precision. |
| Earlier X-MoD source alignment | Thirty-two matched-block CPU source cases cover FP32/BF16, train/eval, 1/4 sparse layers, batch 1/2 and accumulation 1/4. Outputs, routes and checked input/parameter gradients are exact. Separate counterexamples confirm corrected BF16 residual arithmetic, probability thresholds, top-k ties and summed 40-times auxiliary scaling. Source evaluation fallback is inactive in parity fixtures and intentionally absent from the port. |
| Earlier X-MoD runtime and ownership | Twelve tiny Llama/LFM2/Qwen3.5 cases cover FP32/BF16 and eager/SDPA with finite padded forward/backward, activation checkpointing, mixed empty/nonempty selections and compacted position checks. Across 120 suffix perturbations, earlier routing masks do not change. Pretrained tensors stay exact. Native AdamW/Muon updates and disjoint complete native/DeepSpeed parameter groups pass; DeepSpeed group inspection is not a distributed runtime test. Explicit layout, malformed options, FP32 router-gamma preservation and incomplete-config rejection pass. |
| Earlier X-MoD continuation | Four CLI cases (FP32/BF16 AdamW, FP32 Muon/AdamW, explicit-layout BF16) pass five-microstep training with accumulation 2, activation checkpointing and a final partial window. Resume preserves model, optimizer, data/RNG state and config exactly; checkpoint reload and held-out CE evaluation pass. |
| Earlier Preservation and suite | Forty-three non-X-MoD cases match the hard-routing T-LoopFormer implementation bit-for-bit in initial state, valid logits, losses, checked gradients, metrics and profiles after the shared adapter extension. All 51 ordered train/evaluate pairs remain, with verified separate 2/3-step dry-run limits; only the three X-MoD option objects change. T-BOLT, other model implementations, shared CLI, shell and requirements are byte-identical. README generation, Python parsing, shell syntax and archive checksums pass. |
| Data cache | The unchanged data-cache implementation retains the initial shared implementation checks for local-Hub-cache hits, offline misses and online misses using isolated download mocks. |
| Global budgets across layers | 45 synthetic configurations cover global soft equalities, gradients, padding, boundary targets and exact jointly rounded hard counts; layer-specific teacher gradients are nonzero. Additional checks cover short-sequence rounding, state reset/order and parity of 48 layer-control evaluations with the preceding implementation. Sixteen tiny LFM2/LLaMA runs cover FP32/BF16, both scopes and activation checkpointing; higher-order bilevel gradients are finite. Offline CLI training, bitwise model/optimizer resume and evaluation pass for both scopes, and changing scope on resume is rejected. Eighteen launcher dry runs cover all/teacher/baseline selection in both scopes with fresh, skip-existing and automatic-resume states; all emitted training commands parse. The experiment matrix is unchanged. Python/shell and LaTeX structure/reference checks pass; PDF compilation is unavailable because the installed TeX runtime lacks pdflatex.fmt. GPU/NPU/DeepSpeed and convergence have not been tested. |
| Projection | The built-in projection self-test passed. |

Tiny CPU FP32/BF16 fixtures verify implementation behavior, not paper benchmarks,
full-scale training quality or hardware speedups. CUDA/NPU, multi-rank execution,
DeepSpeed and external lm-eval tasks were not validated for this update. A
two-rank CPU check was attempted but the environment blocked Gloo networking
before initialization; distributed loss-free synchronization remains unverified
in a live process group. The three resource categories remain uncalibrated
starting settings. The updated MoR findings above supersede the earlier MoR port
audit; no full upstream dynamic-model reproduction is claimed.
