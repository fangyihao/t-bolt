"""One validated manifest for the shell launcher, reporting and README tables.

This is a configuration utility, not a second training runner. The existing
run_all_experiments.sh remains the sole experiment launcher.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
import re
import sys
from depth_models.config_registry import (METHODS, METHOD_LABELS, ComparisonTargets,
                             validate_method_options)

DEFAULT_MATRIX = Path(__file__).with_name("comparison_matrix.json")
MATRIX_VERSION = 4

DEFAULT_VALIDATION_DATASETS = (
    "wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text;"
    "fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text"
)


def parse_validation_datasets(value: str) -> dict[str, str]:
    """Parse named validation sources without importing the training runtime.

    Names identify metrics, not positions in the list. Every name uses
    validation/<name>/nll, with no distinguished or unnamed source.
    Empty input disables validation sources (allowed for evaluate/cache).
    """
    result = {}
    if not value.strip():
        return result
    for entry in value.split(";"):
        name, separator, spec = entry.strip().partition("=")
        name = name.strip()
        if not separator or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("Validation datasets must be semicolon-separated "
                             "name=repo::config::split::text_field[::parquet_dir] entries; "
                             "names must match [a-z][a-z0-9_]*")
        if name in result:
            raise ValueError(f"Duplicate validation dataset name: {name}")
        if name == "datasets":
            raise ValueError("The validation name 'datasets' is reserved; choose a descriptive source name")
        fields = [field.strip() for field in spec.split("::")]
        if not fields[0] or len(fields) > 5:
            raise ValueError(f"Invalid validation dataset specification for {name}: {spec}")
        fields += [""] * (4 - len(fields))
        fields[1] = fields[1] or "-"
        fields[2] = fields[2] or "validation"
        fields[3] = fields[3] or "text"
        if len(fields) == 5 and not fields[4]:
            fields.pop()
        normalized = "::".join(fields)
        if normalized in result.values():
            raise ValueError(f"Validation dataset specified more than once: {normalized}")
        result[name] = normalized
    return result


def validation_result_key(name: str) -> str:
    return f"validation_{name}"

# Only valued routing arguments exposed by the training CLI belong in overrides.
# Boolean switches and non-CLI internal fields are deliberately excluded.
ROUTING_OVERRIDE_KEYS = {
    "compute_budget_ratio", "parameter_budget_ratio", "budget_scope", "router_hidden_size",
    "router_init_once_probability", "temperature", "force_action",
    "teacher_routing_weight", "repeat_importance_reward", "repeat_penalty",
    "marginal_utility_decay_exponent", "recursive_residual_scaling",
    "recursive_residual_scale_budget", "recursive_residual_scale_exponent",
    "recursive_residual_learnable_init", "aux_weight", "survival_consistency_weight",
    "compute_budget_weight", "parameter_budget_weight", "entropy_weight", "projection_safety_margin",
}


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    run_name: str
    method: str
    suite: str
    group: str
    max_executions: int = 4
    category: str = ""
    options: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    compute_budget_ratio: float = 0.75
    parameter_budget_ratio: float = 0.5
    role: str = "uncalibrated_candidate"

    def arguments(self, categories):
        """Literal argv elements; no shell interpolation or evaluation."""
        args = []
        if self.suite == "baselines":
            args += ["--method", self.method, "--method-options",
                     json.dumps(self.options, sort_keys=True, allow_nan=False)]
            if self.category:
                target = categories[self.category]
                args += ["--comparison-category", self.category,
                         "--comparison-compute-target", str(target["compute_target"]),
                         "--comparison-active-parameter-target", str(target["active_decoder_parameter_ratio_target"])]
            if self.method == "tbolt":
                args += ["--compute-budget-ratio", str(self.compute_budget_ratio),
                         "--parameter-budget-ratio", str(self.parameter_budget_ratio)]
        elif self.options:
            args += ["--method-options", json.dumps(self.options, sort_keys=True, allow_nan=False)]
        for key, value in self.overrides.items():
            args += ["--" + key.replace("_", "-"), str(value)]
        return args


def load_matrix(path=DEFAULT_MATRIX):
    matrix = json.loads(Path(path).read_text())
    version = matrix.get("schema_version")
    if type(version) is not int or version != MATRIX_VERSION:
        raise ValueError(f"Unsupported experiment matrix version: {version}")
    categories = {}
    for c in matrix["categories"]:
        if c["id"] in categories:
            raise ValueError(f"Duplicate category: {c['id']}")
        ComparisonTargets(c["id"], c["compute_target"], c["active_decoder_parameter_ratio_target"]).validate()
        tolerance = c.get("relative_tolerance", .05)
        if isinstance(tolerance, bool) or not math.isfinite(tolerance) or not 0 <= tolerance < 1:
            raise ValueError("Category tolerance must be finite and in [0,1)")
        excluded = [item["method"] for item in c.get("excluded_methods", [])]
        if len(excluded) != len(set(excluded)) or set(excluded) - set(METHODS):
            raise ValueError("Invalid or duplicate excluded methods")
        categories[c["id"]] = c
    specs, names = [], set()
    known = {f.name for f in fields(ExperimentSpec)}
    routing_fields = ROUTING_OVERRIDE_KEYS
    for raw in matrix["runs"]:
        c = dict(raw)
        if c["method"] not in METHODS:
            raise ValueError(f"Unknown method: {c['method']}")
        if set(c) - known:
            raise ValueError(f"Unknown experiment fields: {sorted(set(c) - known)}")
        spec = ExperimentSpec(**c)
        for name in (spec.name, spec.run_name):
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"Invalid experiment name: {name!r}")
        if spec.run_name in names:
            raise ValueError(f"Duplicate run name: {spec.run_name}")
        names.add(spec.run_name)
        if spec.suite not in {"baselines", "tbolt"} or (spec.suite == "tbolt" and spec.method != "tbolt"):
            raise ValueError("Invalid suite/method combination")
        if type(spec.max_executions) is not int or spec.max_executions < 1:
            raise ValueError("max_executions must be a positive integer")
        if spec.category and spec.category not in categories:
            raise ValueError(f"Unknown category: {spec.category}")
        if spec.category and spec.method in {x["method"] for x in categories[spec.category].get("excluded_methods", [])}:
            raise ValueError(f"Excluded method assigned to category: {spec.run_name}")
        if not isinstance(spec.options, dict) or not isinstance(spec.overrides, dict):
            raise ValueError("options and overrides must be JSON objects")
        if set(spec.overrides) - routing_fields or (spec.method != "tbolt" and spec.overrides):
            raise ValueError(f"Invalid routing overrides: {spec.run_name}")
        if any(not isinstance(v, (str, int, float)) or isinstance(v, bool) or (isinstance(v, float) and not math.isfinite(v)) for v in spec.overrides.values()):
            raise ValueError("Experiment overrides must be finite scalar CLI values")
        for value in (spec.compute_budget_ratio, spec.parameter_budget_ratio):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid logical resource budget")
        settings = {"max_executions": spec.max_executions}
        if spec.method == "tbolt":
            settings.update(compute_budget_ratio=spec.compute_budget_ratio,
                            parameter_budget_ratio=spec.parameter_budget_ratio)
        settings.update(spec.overrides)
        # Match CLI precedence and validate depth-dependent options in context.
        settings.update(spec.options)
        validate_method_options(spec.method, spec.options, **settings)
        specs.append(spec)
    matrix["schema_version"] = MATRIX_VERSION
    # Consumers use normalized records; defaults are kept out of documentary overrides.
    matrix["runs"] = [{**raw, "run_name": spec.run_name, "method": spec.method}
                      for raw, spec in zip(matrix["runs"], specs)]
    return matrix, specs


def select_experiments(matrix, specs, suite="all", methods="tbolt dense mor anira ponderlm3 buddy tloopformer xmod", categories="all"):
    if suite not in {"all", "baselines", "tbolt"}:
        raise ValueError("Suite must be all, baselines or tbolt")
    if suite == "tbolt":
        return [s for s in specs if s.suite == "tbolt"]
    selected = set(methods.replace(",", " ").split())
    if not selected or selected - set(METHODS):
        raise ValueError("BASELINE_METHODS must be a nonempty subset of: " + " ".join(METHODS))
    targets = {c["id"]: c for c in matrix["categories"]}
    chosen = set(targets) if categories == "all" else set(categories.replace(",", " ").split())
    if categories != "all" and (not chosen or chosen - set(targets)):
        raise ValueError("Unknown or empty COMPARISON_CATEGORIES selection")
    baseline = [s for s in specs if s.suite == "baselines" and s.method in selected
                and (not s.category or s.category in chosen)]
    if not baseline:
        raise ValueError("No selected comparison runs are feasible in the chosen categories")
    missing = selected - {s.method for s in baseline}
    excluded = {x["method"] for c in chosen for x in targets[c].get("excluded_methods", [])}
    if missing - excluded:
        raise ValueError(f"Selected methods missing from matrix: {sorted(missing - excluded)}")
    return baseline + ([s for s in specs if s.suite == "tbolt"] if suite == "all" else [])


def category_table(matrix, specs):
    lines = ["| Category | Compute target / Dense | Logical active decoder-parameter target | Candidates |",
             "| --- | ---: | ---: | --- |"]
    for c in matrix["categories"]:
        labels = ", ".join(METHOD_LABELS[s.method] for s in specs if s.category == c["id"])
        lines.append(f"| `{c['id']}` | {c['compute_target']:.2f} | {c['active_decoder_parameter_ratio_target']:.2f} | {labels} |")
    return "\n".join(lines)


def teacher_ablation_table(specs):
    rows = ["| Run | Compute | Active parameters | Equation | Update | Learned coefficients | Other settings |",
            "| --- | ---: | ---: | --- | --- | --- | --- |"]
    shared = next((s.options for s in specs if s.run_name == "teacher_power_fixed_c150_p075"), {})
    for spec in specs:
        opts = spec.options
        mode = opts.get("teacher_update", "fixed")
        learned = opts.get("teacher_learnable", "gamma,eta") if mode != "fixed" else "none"
        if opts.get("teacher_cost") == "measured_gain":
            mode += " + probe fit"
            learned = (learned + "; predictor" if learned != "none" else "predictor only")
        other = {k:v for k,v in opts.items() if k not in {"teacher_cost", "teacher_update", "teacher_learnable"}
                 and v != shared.get(k)}
        details = "; ".join(f"{k}={v}" for k,v in other.items())
        display_name = f"`{spec.run_name}`"
        equation = opts.get("teacher_cost", "power")
        if equation == "depth_models.teacher_plugin_example:SaturatingTeacher":
            equation = "saturating"
        elif equation == "kan":
            equation = "KAN (" + opts.get("teacher_options", {}).get("source", "saturating") + ")"
            mode = "frozen" if mode == "fixed" else mode
            learned = "KAN weights" if mode == "bilevel" else "none"
        compute = spec.overrides.get("compute_budget_ratio", spec.compute_budget_ratio)
        parameter = spec.overrides.get("parameter_budget_ratio", spec.parameter_budget_ratio)
        rows.append(f"| {display_name} | {compute:.2f} | {parameter:.2f} | {equation} | {mode} | {learned} | {details or 'Common teacher settings'} |")
    return "\n".join(rows)


def ablation_tables(matrix, specs):
    sections = []
    for group in matrix["groups"]:
        members = [s for s in specs if s.group == group["id"]]
        description = group["description"]
        lines = [f"### {group['id']}. {group['title']}", "", description, ""]
        if group["id"] == "H":
            lines.append(teacher_ablation_table(members))
        elif group["id"] in {"D", "E", "F", "G"}:
            lines += ["| Run | K | Compute | Active parameters | Other overrides to shared settings |",
                      "| --- | ---: | ---: | ---: | --- |"]
            for s in members:
                compute = s.overrides.get("compute_budget_ratio", s.compute_budget_ratio)
                parameter = s.overrides.get("parameter_budget_ratio", s.parameter_budget_ratio)
                overrides = "; ".join(f"`{key}={value}`" for key, value in {**s.overrides, **s.options}.items()
                                      if key not in {"compute_budget_ratio", "parameter_budget_ratio"})
                lines.append(f"| `{s.run_name}` | {s.max_executions} | {compute:.2f} | {parameter:.2f} | {overrides or 'Shared defaults'} |")
        else:
            lines += ["| Run | K | Overrides to shared settings |", "| --- | ---: | --- |"]
            for s in members:
                overrides = "; ".join(f"`{key}={value}`" for key, value in s.overrides.items())
                lines.append(f"| `{s.run_name}` | {s.max_executions} | {overrides or 'Shared defaults'} |")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def update_readme(path, matrix, specs, check=False):
    original = Path(path).read_text()
    updated = original
    for name, body in (("categories", category_table(matrix, specs)), ("ablations", ablation_tables(matrix, specs))):
        pattern = rf"(<!-- manifest:{name}:start -->\n).*?(\n<!-- manifest:{name}:end -->)"
        updated, count = re.subn(pattern, lambda m: m[1] + body + m[2], updated, flags=re.S)
        if count != 1:
            raise ValueError(f"Expected one generated {name} section in README")
    if check:
        if updated != original:
            raise ValueError("README tables differ from the experiment manifest")
    else:
        Path(path).write_text(updated)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("emit", "readme", "check-readme"))
    p.add_argument("--matrix", default=str(DEFAULT_MATRIX))
    p.add_argument("--suite", default="all", choices=("all", "baselines", "tbolt"))
    p.add_argument("--methods", default=" ".join(METHODS))
    p.add_argument("--categories", default="all")
    p.add_argument("--readme", default=str(Path(__file__).with_name("README_experiments.md")))
    args = p.parse_args()
    try:
        matrix, specs = load_matrix(args.matrix)
        if args.command != "emit":
            update_readme(args.readme, matrix, specs, check=args.command == "check-readme")
            return
        targets = {c["id"]: c for c in matrix["categories"]}
        records = []
        for spec in select_experiments(matrix, specs, args.suite, args.methods, args.categories):
            argv = spec.arguments(targets)
            records += [spec.run_name, spec.method, str(spec.max_executions), str(len(argv)), *argv]
        if any("\0" in value for value in records):
            raise ValueError("NUL is not allowed in experiment arguments")
        sys.stdout.write("".join(value + "\0" for value in records))
    except (ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
