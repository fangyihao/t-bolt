"""Validated data curricula. This module deliberately does not import torch.

Optimizer implementations and learning-rate schedules remain in depth_cli.py.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import re


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def load_training_plan(path):
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) - {'schema_version', 'stages', 'description'}:
        raise ValueError('Training plan requires schema_version and stages; unknown top-level fields')
    if type(raw.get('schema_version')) is not int or raw['schema_version'] != 1:
        raise ValueError('Training plan schema_version must be 1')
    if not isinstance(raw.get('stages'), list) or not raw['stages']:
        raise ValueError('Training plan stages must be a nonempty list')
    stages, names = [], set()
    for item in raw['stages']:
        if not isinstance(item, dict) or set(item) - {'name', 'datasets', 'max_tokens', 'epochs', 'optimization'}:
            raise ValueError('Unknown training stage fields')
        stage = copy.deepcopy(item)
        name = stage.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name) or name in names:
            raise ValueError('Stage names must be unique lowercase identifiers')
        names.add(name)
        if ('max_tokens' in stage) == ('epochs' in stage):
            raise ValueError(f'{name}: specify exactly one of max_tokens or epochs')
        key = 'max_tokens' if 'max_tokens' in stage else 'epochs'
        positive_int(stage[key], f'{name}.{key}')
        sources = stage.get('datasets')
        if not isinstance(sources, list) or not sources:
            raise ValueError(f'{name}: datasets must be a nonempty list of source objects')
        if 'epochs' in stage and len(sources) != 1:
            raise ValueError(f'{name}: epochs requires one corpus; use max_tokens for weighted mixtures')
        for source in sources:
            allowed = {'repo', 'config', 'split', 'text_field', 'weight', 'parquet_dir',
                       'revision', 'sample_fraction', 'sample_seed', 'max_unique_tokens', 'data_files'}
            if not isinstance(source, dict) or set(source) - allowed:
                raise ValueError(f'{name}: unknown dataset source fields')
            if not isinstance(source.get('repo'), str) or not source['repo'].strip():
                raise ValueError(f'{name}: every source needs repo')
            for k, default in [('config', None), ('split', 'train'), ('text_field', 'text'),
                               ('weight', 1.0), ('parquet_dir', None), ('revision', None),
                               ('data_files', None), ('sample_fraction', 1.0), ('sample_seed', 1234), ('max_unique_tokens', None)]:
                source.setdefault(k, default)
            for k in ('config', 'revision', 'parquet_dir'):
                if source[k] is not None and (not isinstance(source[k], str) or not source[k].strip()):
                    raise ValueError(f'{name}: {k} must be a nonempty string or null')
            for k in ('split', 'text_field'):
                if not isinstance(source[k], str) or not source[k].strip():
                    raise ValueError(f'{name}: invalid {k}')
            for k in ('weight', 'sample_fraction'):
                v = source[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                    raise ValueError(f'{name}: {k} must be finite and positive')
            if source['sample_fraction'] > 1:
                raise ValueError('sample_fraction must be <= 1')
            if type(source['sample_seed']) is not int or source['sample_seed'] < 0:
                raise ValueError('sample_seed must be a nonnegative integer')
            if source['max_unique_tokens'] is not None:
                positive_int(source['max_unique_tokens'], 'max_unique_tokens')
            if source['data_files'] is not None:
                if (not isinstance(source['data_files'], list) or not source['data_files']
                        or any(not isinstance(x, str) or not x or Path(x).is_absolute() or '..' in Path(x).parts
                               for x in source['data_files'])):
                    raise ValueError('data_files must be nonempty repository-relative Parquet globs')
                if source['parquet_dir']:
                    raise ValueError('Use either data_files or parquet_dir')
            if source['parquet_dir']:
                source['parquet_dir'] = str((path.parent / source['parquet_dir']).resolve())
        opt = stage.get('optimization', {})
        allowed_opt = {'reset_optimizer', 'optimizer', 'learning_rate', 'router_learning_rate',
                       'recursive_residual_lr', 'weight_decay', 'adamc_weight_decay', 'adam_betas',
                       'adam_eps', 'optimizer_groups', 'lr_schedule', 'lr_schedule_options',
                       'lr_schedule_groups', 'schedulefree_options', 'muon_momentum', 'muon_ns_steps'}
        if not isinstance(opt, dict) or set(opt) - allowed_opt:
            raise ValueError(f'{name}: unknown optimization override')
        if opt and opt.get('reset_optimizer') is not True:
            raise ValueError(f'{name}: optimization overrides require explicit reset_optimizer=true')
        if opt:
            if 'optimizer' in opt and opt['optimizer'] not in ('auto','adamw','adamc','muon','muon_adamw','muon_adamc'):
                raise ValueError(f'{name}: invalid optimizer')
            if 'lr_schedule' in opt and opt['lr_schedule'] not in ('constant','linear','wsd','schedulefree_plus'):
                raise ValueError(f'{name}: invalid lr_schedule')
            for k in ('learning_rate','router_learning_rate','recursive_residual_lr','weight_decay','adamc_weight_decay','adam_eps','muon_momentum'):
                if k in opt:
                    v = opt[k]
                    nullable = k in ('recursive_residual_lr','weight_decay','adamc_weight_decay')
                    if v is None and nullable:
                        continue
                    if isinstance(v, bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v < 0:
                        raise ValueError(f'{name}: {k} must be finite and nonnegative')
                    if k in ('learning_rate','router_learning_rate','recursive_residual_lr','adam_eps') and v == 0:
                        raise ValueError(f'{name}: {k} must be positive')
                    if k == 'muon_momentum' and v >= 1:
                        raise ValueError(f'{name}: muon_momentum must be <1')
            if 'muon_ns_steps' in opt:
                positive_int(opt['muon_ns_steps'], 'muon_ns_steps')
            if 'adam_betas' in opt and opt['adam_betas'] is not None:
                v = opt['adam_betas']
                if (not isinstance(v,list) or len(v)!=2 or any(isinstance(x,bool) or not isinstance(x,(float,int)) or not 0<=x<1 for x in v)):
                    raise ValueError(f'{name}: adam_betas must contain two values in [0,1)')
            for k in ('optimizer_groups','lr_schedule_groups','lr_schedule_options','schedulefree_options'):
                if k in opt and not isinstance(opt[k],dict):
                    raise ValueError(f'{name}: {k} must be an object')
            stage['optimization'] = opt
        else:
            stage.pop('optimization', None)
        stages.append(stage)
    result = {'schema_version': 1, 'stages': stages}
    return {**result, 'sha256': fingerprint(result)}


def plan_steps(plan, tokens_per_microstep):
    """Return token-budget horizons; streaming epoch lengths are discovered online."""
    positive_int(tokens_per_microstep, 'tokens_per_microstep')
    return [(s['max_tokens'] + tokens_per_microstep - 1) // tokens_per_microstep
            if 'max_tokens' in s else None for s in plan['stages']]


def plan_matches_receipt(checkpoint, plan_hash):
    """Cheap runner check; receipts are published only after checkpoint success."""
    p = Path(checkpoint)
    try:
        stamp = json.loads(Path(str(p) + '.plan.json').read_text())
        st = p.stat()
        return (stamp['sha256'] == plan_hash and stamp['complete'] is True
                and stamp['size'] == st.st_size and stamp['mtime_ns'] == st.st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError):
        return False
