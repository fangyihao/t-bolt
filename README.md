# T-BOLT

**Token-aware, Budget-constrained, Optimal-transport-inspired Looped Transformer**

Research code for budget-constrained dynamic-depth language models, teacher-guided
routing, and comparisons with recursive and conditional-computation baselines.

This is the canonical source repository for T-BOLT code updates.

See [the experiment and evaluation guide](README_experiments.md) for installation,
training, checkpoint continuation, dataset caching, validation, and experiment commands.

- [Command-line entry point](depth_cli.py)
- [Experiment launcher](run_all_experiments.sh)
- [Experiment matrix](comparison_matrix.json)
- [Training plans](training_plans)
- [Regression tests](tests)
- [Upstream sources and attribution](upstream_sources.json)

Install the appropriate device-specific PyTorch build before the remaining
[requirements](requirements.txt), as described in the experiment guide.
