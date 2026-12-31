#!/usr/bin/env python3
"""
T-BOLT: Token-aware, Budget-constrained, Optimal-transport-inspired Looped Transformer.
Shared training, data, checkpoint loading, evaluation and comparison reporting
for Hugging Face causal language models.

Use "summarize OUTPUT_ROOT" to aggregate saved evaluation results. Work counters
estimate forward matrix operations from executed tensor shapes; they exclude
backward/recomputation, convolution, DeltaNet and elementwise work.

The "train" command performs
continual pretraining from an existing pretrained checkpoint. LFM2.5-350M-Base
is the default; "--model" also accepts SmolLM2-360M, Qwen3.5-0.8B, a
local checkpoint, or another AutoModelForCausalLM-compatible model.

Comparison extension: --method selects tbolt (default), dense, mor, anira,
ponderlm3, buddy, tloopformer or xmod. Dynamic baseline ports support Llama, LFM2
and Qwen3.5 text backbones. See README.md for provenance, native controls and limitations.
The routing description below applies specifically to --method tbolt.

Generalized routing actions
---------------------------
For a configurable integer K = max_executions, every valid token-layer slot
chooses an action

    a in {0, 1, ..., K},

where a=0 means skip and a=k>=1 means execute the SAME Transformer block
exactly k times. Thus

    compute cost     c_k = k,
    parameter cost   q_0 = 0, q_k = 1 (k>=1),

because repeated executions reuse the same block parameters.

Solver-free closed-form budget-by-construction projection
---------------------------------------------------------
Let p_k be the raw router distribution and define survival masses

    S_j = P(A >= j) = sum_{k=j}^K p_k,   j=1,...,K.

Then

    active-parameter mass = S_1,
    expected compute      = sum_{j=1}^K S_j.

The implementation first calibrates the probability of executing at least once
with a centered affine spread around the raw activation mass. It then
calibrates the activation-weighted conditional depth means with a second
centered spread and repairs each conditional categorical distribution with an
endpoint-supported anchor. The projected categorical distribution is recovered
directly from the calibrated activation mass and repaired conditional
distribution. Every operation remains in the autograd graph; there is no
bracketed bisection, damped Newton iteration, implicit root solve, or
independently trained dual variable.

The exact expected equalities require the feasible target geometry

    0 <= rho_P <= 1,       rho_P <= rho_C <= K*rho_P.

The implementation rejects invalid target pairs rather than silently reducing
one of the requested resources.

Notes
-----
* The first block execution is exactly the pretrained computation. Extra
  recursive passes can use normalized residual updates to prevent hidden-state
  drift as K grows.
* The raw router is explicitly trained toward the feasible projected policy in
  survival space using L_surv, reducing persistent projection/router mismatch.
* Raw compute/parameter target mismatches are normalized by their budgets before
  squaring, so both under-use and over-use are penalized consistently across
  budget settings.
* Training evaluates all K dense recursive candidates for straight-through
  gradients; this trains the routing policy but does not save training FLOPs.
* Hard evaluation executes only up to the largest selected recursion count in
  the batch/layer. Stock dense HF kernels do not give proportional per-token
  savings without token packing/sparse kernels.
* Cache is disabled because recursively re-executing a stateful block at the
  same position must not append/mutate KV/recurrent state multiple times.
"""

from __future__ import annotations

import argparse
import dataclasses
import copy
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, asdict
import json
import hashlib
import inspect
import importlib.metadata
import itertools
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
from datetime import timedelta
import time
import threading
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from depth_models.tbolt_config import TBoltConfig
from depth_models.config_registry import (METHODS, METHOD_LABELS,
                             read_model_config, load_model_config, make_model_config, CONFIG_CLASSES, native_options)
from depth_models.tbolt_model import TBoltDecoderLayer, TBoltController
from depth_models.model_common import DepthCausalLM, _hf_from_pretrained, normalize_hf_token
from depth_models.model_registry import load_pretrained_model, MODEL_CLASSES
from training_plan import load_training_plan, fingerprint as plan_fingerprint
from experiment_config import (load_matrix, DEFAULT_VALIDATION_DATASETS,
                               parse_validation_datasets, validation_result_key)
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset

ACTION_SKIP = 0
ACTION_ONCE = 1

DEFAULT_DATASETS_SPEC = (
    "HuggingFaceTB/smollm-corpus::fineweb-edu-dedup::1.0::train::text"
)
DEFAULT_DATASET_DOWNLOAD_WORKERS = 8
_XET_HTTP_FALLBACK_LOCK = threading.Lock()
_STREAMING_SOURCE_NOTICES = set()


class _HubCacheGate:
    """Allow concurrent transfers, but exclude temporary process-wide offline probes."""
    def __init__(self):
        self.condition = threading.Condition(threading.RLock())
        self.transfers = 0
        self.waiting_probes = 0
        self.probe_owner = None

    @contextmanager
    def transfer(self):
        with self.condition:
            # A cache lookup inside the owning probe must observe offline mode,
            # rather than deadlock waiting for its own context to end.
            self.condition.wait_for(lambda: not self.waiting_probes or
                                    self.probe_owner == threading.get_ident())
            self.transfers += 1
        try:
            yield
        finally:
            with self.condition:
                self.transfers -= 1
                self.condition.notify_all()

    @contextmanager
    def probe(self):
        with self.condition:
            nested = self.probe_owner == threading.get_ident()
            self.waiting_probes += 1
            try:
                if not nested:
                    self.condition.wait_for(lambda: self.transfers == 0)
                previous_owner, self.probe_owner = self.probe_owner, threading.get_ident()
                try:
                    # Keep the reentrant lock through flag restoration. Nested
                    # cache probes are supported; new transfers wait outside.
                    yield
                finally:
                    self.probe_owner = previous_owner
            finally:
                self.waiting_probes -= 1
                self.condition.notify_all()


_HUB_CACHE_GATE = _HubCacheGate()


# -----------------------------------------------------------------------------
# Multi-dataset packed streaming
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetSourceSpec:
    repo: str
    config: Optional[str] = None
    weight: float = 1.0
    split: str = "train"
    text_field: str = "text"
    parquet_dir: Optional[str] = None
    revision: Optional[str] = None
    data_files: Optional[List[str]] = None
    sample_fraction: float = 1.0
    sample_seed: int = 1234
    max_unique_tokens: Optional[int] = None
    token_file: Optional[str] = None
    token_count: int = 0
    block_limit: int = 0
    shuffle_blocks: bool = False


@dataclass(frozen=True)
class DocumentPartition:
    """Content-based holdout; membership is independent of loader/rank/RNG."""
    fraction: float
    seed: int = 1234
    side: str = "train"

    def __post_init__(self):
        if (isinstance(self.fraction, bool) or not isinstance(self.fraction, (int, float))
                or not math.isfinite(self.fraction) or not 0 < self.fraction < 1):
            raise ValueError("Document holdout fraction must be finite and strictly between 0 and 1")
        if type(self.seed) is not int or self.seed < 0 or self.side not in {"train", "tune"}:
            raise ValueError("Document partition requires a nonnegative integer seed and train/tune side")

    def signature(self):
        return {"algorithm": "sha256_utf8_v1", "fraction": self.fraction,
                "seed": self.seed, "side": self.side,
                "threshold": int(self.fraction * (1 << 64))}

    def accepts(self, text: str) -> bool:
        # No Python hash(), row number, source alias, epoch or process rank.
        # Exact duplicate text across files/sources stays on the same side.
        prefix = f"tbolt-document-partition-v1:{self.seed}:".encode("ascii")
        bucket = int.from_bytes(hashlib.sha256(prefix + text.encode("utf-8")).digest()[:8], "big")
        tuning = bucket < int(self.fraction * (1 << 64))
        return tuning if self.side == "tune" else not tuning


@contextmanager
def _hf_cache_only():
    """Temporary offline probe, restoring caller settings even after a miss."""
    from huggingface_hub import constants as hub_constants
    from datasets import config as dataset_config
    with _HUB_CACHE_GATE.probe():
        previous = (hub_constants.HF_HUB_OFFLINE, dataset_config.HF_DATASETS_OFFLINE)
        keys = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")
        env = {key: os.environ.get(key) for key in keys}
        try:
            hub_constants.HF_HUB_OFFLINE = True
            dataset_config.HF_DATASETS_OFFLINE = True
            for key in keys:
                os.environ[key] = "1"
            yield
        finally:
            hub_constants.HF_HUB_OFFLINE, dataset_config.HF_DATASETS_OFFLINE = previous
            for key, value in env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _hub_parquet_reference(path: str) -> Optional[Dict[str, str]]:
    """Recognize dataset URLs without making a metadata request."""
    from urllib.parse import urlparse, unquote
    if path.startswith("hf://datasets/"):
        tail = path[len("hf://datasets/"):]
        namespace, repo_revision, filename = tail.split("/", 2)
        repo, separator, revision = repo_revision.partition("@")
        return dict(repo_id=f"{namespace}/{repo}", revision=unquote(revision) if separator else "main", filename=unquote(filename))
    parsed = urlparse(path)
    parts = parsed.path.lstrip("/").split("/")
    if parsed.hostname == "huggingface.co" and len(parts) >= 6 and parts[0] == "datasets" and parts[3] == "resolve":
        return dict(repo_id="/".join(parts[1:3]), revision=unquote(parts[4]), filename=unquote("/".join(parts[5:])))
    return None


def _is_xet_reconstruction_401(error: BaseException) -> bool:
    # Datasets may wrap the Rust client's RuntimeError during preparation.
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        message = str(error).lower()
        if "401 unauthorized" in message and (
            "cas-server.xethub.hf.co/" in message
            or ("cas client error" in message and "file reconstruction" in message)
        ):
            return True
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False


def _download_with_xet_fallback(download, *args, **kwargs):
    """Switch this process to HTTP after a Xet reconstruction 401."""
    from huggingface_hub import constants
    if constants.HF_HUB_DISABLE_XET:
        return download(*args, **kwargs)
    try:
        return download(*args, **kwargs)
    except Exception as error:
        if not _is_xet_reconstruction_401(error):
            raise
        # The Hub reads the environment at import. Set the live flag as well as
        # the environment inherited by any new dataset download workers.
        # Only the transition/log is serialized, never the network transfer.
        # Every in-flight Xet failure still retries once, even if a peer has
        # already switched the process to HTTP while this request was running.
        with _XET_HTTP_FALLBACK_LOCK:
            if not constants.HF_HUB_DISABLE_XET:
                constants.HF_HUB_DISABLE_XET = True
                os.environ["HF_HUB_DISABLE_XET"] = "1"
                print("[cache] Xet reconstruction returned 401 Unauthorized. Retrying over HTTP "
                      "and using HTTP for subsequent downloads in this process.", file=sys.stderr, flush=True)
        return download(*args, **kwargs)


def _cached_hub_file(path: str, token: Optional[str]) -> str:
    with _HUB_CACHE_GATE.transfer():
        return _cached_hub_file_transfer(path, token)


def _cached_hub_file_transfer(path: str, token: Optional[str]) -> str:
    if Path(path).is_file():
        return path
    reference = _hub_parquet_reference(path)
    if reference is None:
        raise ValueError(f"Not a supported Hub dataset file URL: {path}")
    from huggingface_hub import hf_hub_download, constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    options = dict(reference, repo_type="dataset", token=normalize_hf_token(token))
    try:
        return hf_hub_download(**options, local_files_only=True)
    except LocalEntryNotFoundError:
        pass
    if constants.HF_HUB_OFFLINE or os.environ.get("HF_DATASETS_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}:
        raise LocalEntryNotFoundError(f"Dataset shard is not cached and offline mode is enabled: {path}")
    print(f"Downloading missing dataset shard: {reference['repo_id']}/{reference['filename']}", flush=True)
    return _download_with_xet_fallback(hf_hub_download, **options, local_files_only=False)


def nonnegative_prefetch_shards(value: Any) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise argparse.ArgumentTypeError("dataset-prefetch-shards must be a nonnegative integer")
    return int(value)


def _iter_cached_shard_paths(files: Sequence[str], token: Optional[str],
                             prefetch_shards: int = 0,
                             download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS) -> Iterator[str]:
    """Fetch only the current shard plus a bounded lookahead, in manifest order.

    Workers populate the existing Hub cache; only the caller reads rows. Futures
    are not a data cursor and are never checkpointed. Advance the window only
    when the caller finishes a shard, not when a download finishes.
    """
    lookahead = nonnegative_prefetch_shards(prefetch_shards)
    workers = positive_download_workers(download_workers)
    if not lookahead:
        for file in files:
            yield _cached_hub_file(file, token)
        return
    remaining = iter(files)
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=min(workers, lookahead + 1),
                              thread_name_prefix="tbolt-shard-prefetch")
    try:
        while True:
            while len(pending) < lookahead + 1:
                try:
                    file = next(remaining)
                except StopIteration:
                    break
                pending.append(pool.submit(_cached_hub_file, file, token))
            if not pending:
                return
            # Later failures surface only if/when that shard is consumed.
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
        # A Hub transfer already running cannot be cancelled safely. Drain it
        # before leaving a stage/closing the iterator; never launch more work.
        pool.shutdown(wait=True, cancel_futures=True)


def _iter_cached_parquet(files: List[str], token: Optional[str],
                         prefetch_shards: int = 0,
                         download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS) -> Iterator[Dict[str, Any]]:
    import pyarrow.parquet as pq
    paths = _iter_cached_shard_paths(files, token, prefetch_shards, download_workers)
    try:
        for local in paths:
            with pq.ParquetFile(local, pre_buffer=False) as parquet:
                for batch in parquet.iter_batches(batch_size=1024):
                    yield from batch.to_pylist()
    finally:
        paths.close()


def positive_download_workers(value: Any) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)) or int(value) < 1:
        raise argparse.ArgumentTypeError("Dataset download workers must be a positive integer")
    return int(value)


class _SnapshotDownloadStatus:
    """Log operation boundaries; native snapshot_download owns live progress."""
    def __init__(self, repo: str, revision: str, total: int, workers: int, window: int):
        self.repo, self.revision = repo, revision
        self.total, self.workers = total, workers
        self.window = window
        self.started = time.monotonic()
        self.stream = sys.stdout

    def report(self, state):
        print(f"\n[cache] snapshot {state}: source={self.repo} revision={self.revision} "
              f"selected={self.total} max_workers={self.workers} window_shards={self.window} "
              f"elapsed={time.monotonic() - self.started:.1f}s",
              file=self.stream, flush=True)

    def __enter__(self):
        self.report("started")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.report("finished" if exc_type is None else "failed")


def _cache_hub_files(files: Sequence[str], token: Optional[str],
                     download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS,
                     prefetch_shards: int = 0) -> List[str]:
    """Bulk-cache exact selected shards with native Hugging Face snapshots.

    Bounded selections per repository/revision use the Hub's own worker pool
    and progress bars. No outer download pool multiplies max_workers. A positive
    lookahead selects at most N+1 files per call; zero uses a workers-sized
    window because a download-only operation has no reader to run ahead of.
    Existing local/Hub files are reused and results retain manifest order,
    including duplicates. This downloads raw files without reading/tokenizing rows.
    """
    from glob import escape
    from huggingface_hub import (snapshot_download, resolve_revision,
                                 try_to_load_from_cache, constants)
    from huggingface_hub.errors import LocalEntryNotFoundError

    workers = positive_download_workers(download_workers)
    lookahead = nonnegative_prefetch_shards(prefetch_shards)
    window = lookahead + 1 if lookahead else workers
    workers = min(workers, window)
    results = [None] * len(files)
    groups = {}
    for index, path in enumerate(files):
        path = os.fspath(path)
        if Path(path).is_file():
            results[index] = path
            continue
        reference = _hub_parquet_reference(path)
        if reference is None:
            raise ValueError(f"Not a supported Hub dataset file URL: {path}")
        key = (reference["repo_id"], reference["revision"])
        groups.setdefault(key, []).append((index, reference["filename"]))

    offline = (constants.HF_HUB_OFFLINE or any(
        os.environ.get(key, "").upper() in {"1", "TRUE", "YES", "ON"}
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")))
    for (repo, revision), entries in groups.items():
        names = list(dict.fromkeys(name for _, name in entries))
        # A complete existing cache needs neither a repository listing nor a
        # tree manifest created by a previous snapshot_download invocation.
        cached = {name: try_to_load_from_cache(repo_id=repo, filename=name,
                    repo_type="dataset", revision=revision) for name in names}
        if all(isinstance(path, str) and Path(path).is_file() for path in cached.values()):
            print(f"[cache] Reusing {len(names)} cached Parquet shards: {repo}@{revision}", flush=True)
            for index, name in entries:
                results[index] = cached[name]
            continue
        if offline:
            raise LocalEntryNotFoundError(
                f"Selected dataset shards are not fully cached and offline mode is enabled: {repo}@{revision}")

        options = dict(repo_id=repo, repo_type="dataset", revision=revision,
                       max_workers=workers, token=normalize_hf_token(token))
        with _HUB_CACHE_GATE.transfer(), _SnapshotDownloadStatus(repo, revision, len(names), workers, window):
            # Resolve once so a branch update cannot change the commit between
            # the Xet attempt and its HTTP retry. The public Hub helper also
            # records the branch-to-commit ref for subsequent cache-only reads.
            options["revision"] = resolve_revision(repo_id=repo, repo_type="dataset",
                                                   revision=revision, token=options["token"])
            cache_revision = getattr(options['revision'], 'resolved', options['revision'])
            downloaded = {}
            for start in range(0, len(names), window):
                selected = names[start:start + window]
                # Skip complete windows without another repository listing.
                cached_window = {name: try_to_load_from_cache(repo_id=repo, filename=name,
                    repo_type="dataset", revision=cache_revision) for name in selected}
                if all(isinstance(path, str) and Path(path).is_file() for path in cached_window.values()):
                    downloaded.update(cached_window)
                    continue
                # Literal selections, pinned once across all windows/retries.
                # The native pool drains before retrying this window once over
                # HTTP. Completed files stay cached; later windows never start
                # if this window fails. No local_dir or full-corpus future queue.
                folder = Path(_download_with_xet_fallback(snapshot_download,
                    **options, allow_patterns=[escape(name) for name in selected]))
                for name in selected:
                    local = folder / name
                    if not local.is_file():
                        raise FileNotFoundError(f"Snapshot is missing selected dataset shard: {repo}@{revision}/{name}")
                    downloaded[name] = str(local)
            for index, name in entries:
                results[index] = downloaded[name]
    return results


def _log_streaming_source(spec, prefetch_shards=0, download_workers=DEFAULT_DATASET_DOWNLOAD_WORKERS):
    key = (spec.repo, spec.config, spec.split, spec.revision, tuple(spec.data_files or []),
           prefetch_shards, download_workers)
    if key not in _STREAMING_SOURCE_NOTICES:
        _STREAMING_SOURCE_NOTICES.add(key)
        mode = (f"bounded shard prefetch: ahead={prefetch_shards} "
                f"workers={min(download_workers, prefetch_shards + 1)} per source iterator. "
                if prefetch_shards else "one required shard at a time. ")
        print(f"[cache] Lazy streaming: source={spec.repo} config={spec.config} split={spec.split}; "
              + mode + "Parallel bulk caching is not active for this read.", flush=True)


def _harness_cache_first(load):
    """Retry only task loading on a cache miss; never retry model evaluation."""
    from huggingface_hub import constants as hub_constants
    from huggingface_hub.errors import OfflineModeIsEnabled
    from datasets import config as dataset_config
    offline = (hub_constants.HF_HUB_OFFLINE or dataset_config.HF_DATASETS_OFFLINE
               or any(os.environ.get(key, "").upper() in {"1", "TRUE", "YES", "ON"}
                      for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")))
    print("[eval] Loading downstream tasks from cache first", file=sys.stderr, flush=True)
    try:
        with _hf_cache_only():
            result = load()
    except (OSError, ConnectionError, OfflineModeIsEnabled):
        if offline:
            print("[eval] Task cache is incomplete; offline mode forbids a Hub fallback",
                  file=sys.stderr, flush=True)
            raise
        print("[eval] Task cache miss; allowing Hub access for task loading",
              file=sys.stderr, flush=True)
        result = _download_with_xet_fallback(load)
    print("[eval] Downstream tasks loaded; request preparation precedes model scoring",
          file=sys.stderr, flush=True)
    return result


def _cache_first_harness_manager():
    from lm_eval.tasks import TaskManager

    class CacheFirstTaskManager(TaskManager):
        # Current Harness calls load(); earlier releases use load_task_or_group().
        # Keep native task/group structures, few-shot setup and aggregate metrics.
        def load(self, *args, **kwargs):
            loader = super().load
            return _harness_cache_first(lambda: loader(*args, **kwargs))

        def load_task_or_group(self, *args, **kwargs):
            loader = super().load_task_or_group
            return _harness_cache_first(lambda: loader(*args, **kwargs))

    return CacheFirstTaskManager()


def _load_harness_tasks_cache_first(names: Sequence[str]) -> Any:
    from lm_eval.tasks import get_task_dict
    return get_task_dict(list(names), task_manager=_cache_first_harness_manager())




def parse_dataset_specs(spec_string: str) -> List[DatasetSourceSpec]:
    if isinstance(spec_string, list):
        return [DatasetSourceSpec(**source) for source in spec_string]
    specs: List[DatasetSourceSpec] = []
    for raw in spec_string.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        fields = [x.strip() for x in raw.split("::")]
        if len(fields) > 6:
            raise ValueError(f"Expected repo::config::weight::split::text_field[::parquet_dir]: {raw}")
        repo = fields[0]
        config = fields[1] if len(fields) > 1 and fields[1] not in {"", "-"} else None
        weight = float(fields[2]) if len(fields) > 2 and fields[2] else 1.0
        split = fields[3] if len(fields) > 3 and fields[3] else "train"
        text_field = fields[4] if len(fields) > 4 and fields[4] else "text"
        parquet_dir = fields[5] if len(fields) > 5 and fields[5] not in {"", "-"} else None
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Dataset weight must be positive: {raw}")
        specs.append(DatasetSourceSpec(repo, config, weight, split, text_field, parquet_dir))
    if not specs:
        raise ValueError("No datasets were specified")
    return specs


def normalized_dataset_weights(specs: Sequence[DatasetSourceSpec]) -> List[float]:
    total = sum(s.weight for s in specs)
    return [s.weight / total for s in specs]


def local_parquet_files(folder: str) -> List[str]:
    """Return a stable shard list; never fall back to Hub on a local path error."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Local Parquet folder does not exist or is not a directory: {root}")
    files = sorted(str(path) for path in root.rglob("*")
                   if path.is_file() and path.suffix.lower() == ".parquet")
    if not files:
        raise ValueError(f"No .parquet files found recursively in: {root}")
    return files


def _managed_parquet_stream(spec, files, hf_token, cache_all, cache_dir,
                            download_workers, prefetch_shards, reuse_prepared=False):
    from datasets import IterableDataset as HFIterableDataset, load_dataset_builder
    if cache_all:
        files = _cache_hub_files(files, hf_token, download_workers, prefetch_shards)
        if reuse_prepared:
            # Older bulk-cache checkpoints may identify a prepared Arrow copy.
            # Read it if present, but never create one or scan rows to count them.
            builder = load_dataset_builder('parquet', data_files={spec.split: files}, cache_dir=cache_dir)
            try:
                return builder.as_dataset(split=spec.split, in_memory=False)
            except (OSError, ValueError):
                pass
    elif not spec.parquet_dir:
        _log_streaming_source(spec, prefetch_shards, download_workers)
    stream = HFIterableDataset.from_generator(_iter_cached_parquet,
        gen_kwargs={'files': files, 'token': hf_token,
                    'prefetch_shards': 0 if cache_all or spec.parquet_dir else prefetch_shards,
                    'download_workers': download_workers})
    stream._source_files = files
    return stream


def load_managed_stream(spec: DatasetSourceSpec, hf_token: Optional[str],
                        cache_all: bool = False, cache_dir: Optional[str] = None,
                        download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS,
                        prefetch_shards: int = 0) -> Any:
    """Reuse existing prepared data or stream raw rows; tokenization belongs to consumers."""
    hf_token = normalize_hf_token(hf_token)
    download_workers = positive_download_workers(download_workers)
    prefetch_shards = nonnegative_prefetch_shards(prefetch_shards)
    try:
        from datasets import load_dataset_builder
    except ImportError as e:
        raise RuntimeError("Install the shared runtime: pip install -r requirements.txt") from e
    if spec.data_files:
        import fnmatch
        from huggingface_hub import HfApi
        from datasets import config as data_config
        identity = [spec.repo, spec.revision, spec.split, spec.data_files, spec.sample_seed]
        manifest = Path(cache_dir or data_config.HF_DATASETS_CACHE) / 'plan_shards' / (plan_fingerprint(identity) + '.json')
        if manifest.is_file():
            saved = json.loads(manifest.read_text())
            if saved['identity'] != identity:
                raise ValueError('Plan shard manifest identity mismatch')
            files = saved['files']
        else:
            paths = HfApi(token=hf_token).list_repo_files(spec.repo, repo_type='dataset', revision=spec.revision)
            matches = [[p for p in paths if fnmatch.fnmatchcase(p, pattern)] for pattern in spec.data_files]
            if any(not group for group in matches):
                raise ValueError(f'Every data_files pattern must match shards for {spec.repo}')
            paths = sorted({p for group in matches for p in group})
            if any(not p.endswith('.parquet') for p in paths):
                raise ValueError(f'Only Parquet shards are supported in data_files for {spec.repo}')
            # Pool selected configurations under one mixture weight.
            random.Random(spec.sample_seed).shuffle(paths)
            files = [f'hf://datasets/{spec.repo}@{spec.revision or "main"}/{p}' for p in paths]
            manifest.parent.mkdir(parents=True, exist_ok=True)
            tmp = manifest.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(dict(identity=identity, files=files)))
            os.replace(tmp, manifest)
        return _managed_parquet_stream(spec, files, hf_token, cache_all, cache_dir,
                                       download_workers, prefetch_shards)
    if spec.parquet_dir:
        return _managed_parquet_stream(spec, local_parquet_files(spec.parquet_dir),
                    hf_token, cache_all, cache_dir, download_workers, prefetch_shards, reuse_prepared=True)
    else:
        from datasets import DownloadConfig
        from datasets import config as dataset_config
        repo = spec.repo
        # Remember the complete split's resolved shard list, not a filesystem
        # glob over a possibly incomplete Hub snapshot. No cross-split mixing.
        identity = json.dumps([repo, spec.config, spec.split, spec.revision])
        digest = hashlib.sha256(identity.encode()).hexdigest()
        manifest = Path(cache_dir or dataset_config.HF_DATASETS_CACHE) / "cache_first_manifests" / (digest + ".json")
        files = None
        if manifest.is_file():
            try:
                cached = json.loads(manifest.read_text())
                if cached.get("identity") == identity and cached.get("files"):
                    files = cached["files"]
            except (OSError, ValueError):
                pass
        builder = None
        if files is None:
            # A known raw manifest needs no remote builder probe. Otherwise,
            # reuse existing Arrow without load_dataset(), which could build
            # a full new Arrow copy even from already cached raw files.
            try:
                with _hf_cache_only():
                    builder = load_dataset_builder(repo, spec.config, token=hf_token, revision=spec.revision,
                        cache_dir=cache_dir, download_config=DownloadConfig(local_files_only=True))
                    return builder.as_dataset(split=spec.split, in_memory=False)
            except (OSError, ConnectionError, ValueError):
                pass
        if files is None and builder is None:
            builder = _download_with_xet_fallback(
                load_dataset_builder, repo, spec.config, token=hf_token, revision=spec.revision, cache_dir=cache_dir)
        if files is None:
            candidates = list((builder.config.data_files or {}).get(spec.split, []))
            if candidates and all(str(f).split("?", 1)[0].lower().endswith(".parquet")
                                  and (Path(str(f)).is_file() or _hub_parquet_reference(str(f))) for f in candidates):
                files = [str(f) for f in candidates]
                manifest.parent.mkdir(parents=True, exist_ok=True)
                temporary = manifest.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(json.dumps({"identity": identity, "files": files}))
                os.replace(temporary, manifest)
        if files is not None:
            return _managed_parquet_stream(spec, files, hf_token, cache_all, cache_dir,
                                           download_workers, prefetch_shards, reuse_prepared=True)
        else:
            # Other formats can stream on demand, but their own bulk download
            # and preparation protocol is controlled by the dataset builder.
            if not cache_all:
                return builder.as_streaming_dataset(split=spec.split)
            try:
                with _hf_cache_only():
                    builder.download_and_prepare(download_config=DownloadConfig(local_files_only=True))
            except (OSError, ConnectionError, ValueError):
                _download_with_xet_fallback(builder.download_and_prepare)
            return builder.as_dataset(split=spec.split, in_memory=False)


def plan_document_selected(spec, text):
    if spec.sample_fraction == 1.0:
        return True
    payload = f"tbolt-plan-sample-v1:{spec.sample_seed}:".encode() + text.encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') < int(spec.sample_fraction * (1 << 64))


def resolve_plan_runtime(plan, args, tokenizer, partition, world_size):
    result, end = [], 0
    tokens_per_step = world_size * args.batch_size * args.sequence_length
    pinned = []
    for stage in plan['stages']:
        sources = []
        for entry in stage['datasets']:
            spec = DatasetSourceSpec(**entry)
            if not spec.parquet_dir:
                from huggingface_hub import HfApi
                if not (spec.revision and re.fullmatch(r'[a-fA-F0-9]{40}', spec.revision)):
                    sha = HfApi(token=args.hf_token).dataset_info(spec.repo, revision=spec.revision).sha
                    spec = dataclasses.replace(spec, revision=sha)
            sources.append(asdict(spec))
            # Check each pooled category before starting the first stage.
            # This samples schema, not the complete corpus.
            checks = ([dataclasses.replace(spec, data_files=[pattern]) for pattern in spec.data_files]
                      if spec.data_files else [spec])
            for check in checks:
                print(f"[plan] Schema check: stage={stage['name']} source={check.repo} "
                      f"selection={check.data_files or check.config or check.parquet_dir or check.split}; "
                      "reading one schema-check row before training (no token counting).",
                      flush=True)
                rows = iter(load_managed_stream(check, args.hf_token, False, args.dataset_cache_dir))
                try:
                    row = next(rows, None)
                    if row is None or check.text_field not in row:
                        selection = (f"data_files={check.data_files!r}" if check.data_files else
                                     f"parquet_dir={check.parquet_dir!r}" if check.parquet_dir else
                                     f"config={check.config!r}, split={check.split!r}")
                        columns = sorted(row.keys()) if row is not None else []
                        reason = "has no rows" if row is None else f"lacks {check.text_field!r}"
                        raise ValueError(
                            f"Stage {stage['name']}: source {spec.repo} {reason}; "
                            f"{selection}; first-row columns={columns!r}. "
                            "Provide materialized text, not metadata-only shards. "
                            "To use local Parquet, remove data_files and set parquet_dir. "
                            "Selecting synthetic-only shards is a change to the data mixture; "
                            "make that choice explicitly in the training plan.")
                finally:
                    if hasattr(rows, 'close'):
                        rows.close()
        pinned.append({**stage, 'datasets': sources})
    for stage in pinned:
        # Epoch lengths are discovered while training; never count/tokenize the
        # corpus here. Later absolute stage offsets remain unknown until then.
        steps = None if 'epochs' in stage else (stage['max_tokens'] + tokens_per_step - 1) // tokens_per_step
        start = end
        end = start + steps if start is not None and steps is not None else None
        result.append(dict(name=stage['name'], start_step=start, end_step=end,
            microsteps=steps, requested_max_tokens=stage.get('max_tokens'), epochs=stage.get('epochs'),
            steps_per_epoch=None, selected_tokens=None, data_mode='streaming',
            epochs_completed=0, epoch_end_steps=[],
            planned_input_tokens=steps * tokens_per_step if steps is not None else None,
            train_sources=[asdict(DatasetSourceSpec(**x)) for x in stage['datasets']],
            tune_sources=[asdict(DatasetSourceSpec(**x)) for x in stage['datasets']],
            optimization=stage.get('optimization', {})))
    return result


def plan_stage_at(stages, completed_step):
    # Boundary checkpoints retain the just-completed stage. Unknown ends never
    # compare as integers; the active epoch stage owns the current position.
    return next((i for i, s in enumerate(stages)
                 if s['end_step'] is None or completed_step <= s['end_step']), len(stages) - 1)


def plan_remaining_updates(accumulation, stages, completed_step):
    clock = copy.deepcopy(accumulation)
    count = 0
    for stage in stages:
        if stage['end_step'] is None:
            return None
        remaining = stage['end_step'] - max(completed_step, stage['start_step'])
        if remaining > 0:
            updates = clock.remaining_updates(remaining)
            clock.completed_updates += updates
            count += updates
    return count


def optional_horizon(updates):
    return max(1, updates) if updates is not None else None


def finish_streaming_stage(stages, index, step, tokens_per_step):
    stage = stages[index]
    stage['end_step'] = step
    stage['microsteps'] = step - stage['start_step']
    stage['planned_input_tokens'] = stage['microsteps'] * tokens_per_step
    end = step
    for later in stages[index + 1:]:
        later['start_step'] = end
        end = (end + later['microsteps']
               if end is not None and later['microsteps'] is not None else None)
        later['end_step'] = end


def plan_checkpoint_metadata(plan, stages, index, step):
    stage = stages[index]
    return dict(sha256=plan['sha256'], definition=plan, resolved_stages=stages,
                stage_index=index, stage_name=stage['name'],
                stage_microstep=step - stage['start_step'],
                stage_complete=stage['end_step'] is not None and step == stage['end_step'],
                complete=stages[-1]['end_step'] is not None and step == stages[-1]['end_step'])


def plan_apply_optimization(args, overrides):
    if 'lr_schedule' in overrides and overrides['lr_schedule'] != args.lr_schedule:
        args.lr_schedule_options = {}
        args.schedulefree_options = {}
    for key, value in overrides.items():
        if key != 'reset_optimizer':
            setattr(args, key, copy.deepcopy(value))
    # Resolve implicit global Adam defaults at each stage, so later resets
    # inherit the same values after a resume as during uninterrupted training.
    if not args.lr_schedule_groups:
        args.adam_betas, args.weight_decay = resolve_adam_defaults(
            args.adam_betas, args.weight_decay, args.lr_schedule)


def validate_plan_optimization_options(args, plan, stages=None):
    probe = copy.deepcopy(args)
    clock = GradientAccumulationSchedule.from_args(args)
    for index, stage in enumerate(plan['stages']):
        plan_apply_optimization(probe, stage.get('optimization', {}))
        horizon = (optional_horizon(plan_remaining_updates(clock, stages, stages[index]['start_step'] or 0))
                   if stages else 10**18)
        policies = resolve_component_schedules(probe.lr_schedule, probe.lr_schedule_options,
                    probe.schedulefree_options, probe.lr_schedule_groups, horizon)
        if any(p['schedule'] == 'schedulefree_plus' for p in policies.values()):
            if probe.zero_stage not in (0, 1) or parse_dtype(probe.dtype) not in (torch.float32, torch.bfloat16):
                raise ValueError('Any planned ScheduleFree+ component requires native stages 0/1 and FP32/BF16')
        validate_group_options(probe.optimizer_groups)
        validate_adam_options(resolve_adam_defaults(probe.adam_betas, probe.weight_decay, probe.lr_schedule)[0], probe.adam_eps)
        if stages and stages[index]['microsteps'] is not None:
            clock.completed_updates += clock.remaining_updates(stages[index]['microsteps'])


class MixedPackedPretrainingDataset(IterableDataset):
    """Single-worker packed streams with a checkpointable *next sample* cursor."""
    STATE_VERSION = 2

    def __init__(self, specs: Sequence[DatasetSourceSpec], tokenizer: Any,
                 sequence_length: int, seed: int = 1234,
                 hf_token: Optional[str] = None, cache_all: bool = False,
                 cache_dir: Optional[str] = None, rank: int = 0,
                 world_size: int = 1, target_protocol: str = "next-token",
                 partition: Optional[DocumentPartition] = None,
                 download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS,
                 prefetch_shards: int = 0):
        super().__init__()
        self.rank = int(rank)
        self.world_size = int(world_size)
        if not 0 <= self.rank < self.world_size:
            raise ValueError("Require 0 <= rank < world_size")
        if sequence_length < 1 or not specs:
            raise ValueError("Positive sequence length and at least one dataset are required")
        self.specs = list(specs)
        self.weights = normalized_dataset_weights(specs)
        self.tokenizer = tokenizer
        self.sequence_length = int(sequence_length)
        if target_protocol not in {"next-token", "shifted-labels"}:
            raise ValueError("Unknown target protocol")
        self.target_protocol = target_protocol
        if partition is not None and not isinstance(partition, DocumentPartition):
            raise TypeError("partition must be a DocumentPartition or None")
        self.partition = partition
        self.seed = int(seed)
        self.hf_token = normalize_hf_token(hf_token)
        self.cache_all = cache_all
        self.cache_dir = cache_dir
        self.download_workers = positive_download_workers(download_workers)
        # Transfer policy is intentionally absent from the sample signature.
        self.prefetch_shards = nonnegative_prefetch_shards(prefetch_shards)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        tokenizer_content = (backend.to_str() if backend is not None else
                             json.dumps(tokenizer.get_vocab(), sort_keys=True))
        self._signature = {
            "specs": [asdict(spec) for spec in self.specs],
            "weights": self.weights, "sequence_length": self.sequence_length,
            "target_protocol": self.target_protocol,
            "seed": self.seed, "rank": self.rank, "world_size": self.world_size,
            "cache_all": self.cache_all,
            "tokenizer": {"class": type(tokenizer).__name__,
                          "name": getattr(tokenizer, "name_or_path", None),
                          "sha256": hashlib.sha256(tokenizer_content.encode()).hexdigest(),
                          "special_tokens": str(getattr(tokenizer, "special_tokens_map", {})),
                          "eos_token_id": tokenizer.eos_token_id},
        }
        # Omit the key when disabled: old unpartitioned state-v2 checkpoints
        # retain their exact signatures and cursor semantics.
        if partition is not None:
            self._signature["partition"] = partition.signature()
        self._rng = random.Random(self.seed + self.rank)
        self._samples_emitted = 0
        self._source_states = [dict(epoch=0, rows_consumed=0, buffer=[],
                                    produced=False, identity=None) for _ in self.specs]
        self._active_iterator = None
        self._active_sources: List[Iterator[List[int]]] = []

    def state_dict(self) -> Dict[str, Any]:
        # Copy mutable buffers: subsequent batches must not mutate a saved state.
        return copy.deepcopy({"version": self.STATE_VERSION, "signature": self._signature,
                              "mixing_rng": self._rng.getstate(),
                              "samples_emitted": self._samples_emitted,
                              "sources": self._source_states})

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if self._active_iterator is not None:
            raise RuntimeError("Restore dataset state before creating the DataLoader iterator")
        if state.get("version") != self.STATE_VERSION or state.get("signature") != self._signature:
            raise ValueError("Exact data resume requires the same datasets/order/weights, tokenizer, "
                             "sequence length, seed, cache mode, rank/world size and document partition "
                             "(algorithm/fraction/seed/side). Use the saved partition settings; "
                             "old unpartitioned runs require --teacher-tune-fraction 0.")
        sources = state.get("sources", [])
        if len(sources) != len(self.specs) or int(state.get("samples_emitted", -1)) < 0:
            raise ValueError("Invalid packed dataset checkpoint")
        for source in sources:
            if (source.get("epoch", -1) < 0 or source.get("rows_consumed", -1) < 0
                    or not isinstance(source.get("buffer"), list)
                    or not isinstance(source.get("produced"), bool)
                    or (source["rows_consumed"] > 0 and source.get("identity") is None)):
                raise ValueError("Invalid source cursor/packing buffer in checkpoint")
        self._rng.setstate(state["mixing_rng"])
        self._samples_emitted = int(state["samples_emitted"])
        self._source_states = copy.deepcopy(sources)

    def close(self) -> None:
        """Release streams without discarding their checkpointable positions."""
        iterator, self._active_iterator = self._active_iterator, None
        sources, self._active_sources = self._active_sources, []
        with ExitStack() as cleanup:
            for source in sources:
                cleanup.callback(source.close)
            if iterator is not None:
                cleanup.callback(iterator.close)

    def _source_identity(self, ds: Any, spec: DatasetSourceSpec) -> Dict[str, Any]:
        files = (local_parquet_files(spec.parquet_dir) if spec.parquet_dir else
                 getattr(ds, "_source_files", []))
        shards = []
        for file in files:
            path = Path(file)
            if path.is_file():
                stat = path.stat()
                shards.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
            else:
                shards.append(str(file))  # Ordered, revision-resolved Hub manifest URLs.
        return {"type": type(ds).__module__ + "." + type(ds).__qualname__,
                "fingerprint": getattr(ds, "_fingerprint", None),
                "num_shards": getattr(ds, "num_shards", 1),
                "shards_sha256": hashlib.sha256(json.dumps(shards).encode()).hexdigest()}

    def _source_generator(self, index: int) -> Iterator[List[int]]:
        spec = self.specs[index]
        state = self._source_states[index]
        eos = self.tokenizer.eos_token_id
        if spec.token_file:
            yield from self._prepared_source(index)
            return
        if spec.max_unique_tokens is not None:
            yield from self._capped_source(index)
            return
        while True:
            ds = load_managed_stream(spec, self.hf_token, self.cache_all, self.cache_dir,
                                     download_workers=self.download_workers,
                                     prefetch_shards=self.prefetch_shards)
            identity = self._source_identity(ds, spec)
            if state["identity"] is not None and state["identity"] != identity:
                raise ValueError(f"Dataset source changed since checkpoint: {spec.repo}. "
                                 "Exact resume requires unchanged files and loader/shard layout.")
            state["identity"] = identity
            if self.world_size > 1:
                from datasets.distributed import split_dataset_by_node
                ds = split_dataset_by_node(ds, rank=self.rank, world_size=self.world_size)
            rows = iter(ds)
            try:
                # Raw rows, including invalid/empty text, count toward the cursor.
                # This deterministic replay works for both Arrow and streaming
                # Parquet without relying on a particular HF state_dict API.
                for _ in range(state["rows_consumed"]):
                    try:
                        next(rows)
                    except StopIteration as exc:
                        raise ValueError(f"Dataset shortened before saved cursor: {spec.repo}") from exc
                while True:
                    buffer = state["buffer"]
                    # A long row may leave MORE than a sequence in the saved
                    # buffer. Drain it before fetching or tokenizing another row.
                    required = self.sequence_length + (self.target_protocol == "next-token")
                    if len(buffer) >= required:
                        chunk = buffer[:required]
                        # Retain the look-ahead token as the next chunk's first
                        # input. It is a target only in the current chunk.
                        del buffer[:self.sequence_length]
                        state["produced"] = True
                        yield chunk  # State already points at the next chunk.
                        continue
                    try:
                        row = next(rows)
                    except StopIteration:
                        break
                    state["rows_consumed"] += 1
                    text = row.get(spec.text_field)
                    if not isinstance(text, str) or not text.strip():
                        continue
                    if not plan_document_selected(spec, text):
                        continue
                    # Count excluded raw rows for exact replay, but never tokenize
                    # or pack them. Both views use complementary content hashes.
                    if self.partition is not None and not self.partition.accepts(text):
                        continue
                    ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
                    buffer.extend(ids)
                    if eos is not None:
                        buffer.append(eos)
                if not state["produced"]:
                    raise RuntimeError(
                        f"Dataset {spec.repo} rank {self.rank}/{self.world_size} "
                        "has insufficient usable tokens for one packed sequence. "
                        "Reduce sequence length/rank count or supply more data. "
                        f"Document partition: {self.partition.signature() if self.partition else None}. "
                        "For a small holdout, increase its fraction or use an explicit tuning dataset; "
                        "there is no fallback to documents from the other partition."
                    )
                # Preserve the original epoch policy: discard an incomplete tail.
                state.update(epoch=state["epoch"] + 1, rows_consumed=0,
                             buffer=[], produced=False)
            finally:
                close = getattr(rows, "close", None)
                if close is not None:
                    close()

    def _ordered_chunks(self, index):
        """One finite global corpus pass, with a checkpointable raw-row cursor.

        Count selected tokens before the document holdout, including EOS. Only
        this consumer tokenizes; prefetch workers never touch the cursor. All
        ranks read the same order so epoch batches can be assigned without an
        upfront length scan or an uneven-rank end-of-data collective.
        """
        spec, state = self.specs[index], self._source_states[index]
        ds = load_managed_stream(spec, self.hf_token, self.cache_all, self.cache_dir,
                                 download_workers=self.download_workers, prefetch_shards=self.prefetch_shards)
        identity = self._source_identity(ds, spec)
        if state['identity'] is not None and state['identity'] != identity:
            raise ValueError(f'Dataset source changed since checkpoint: {spec.repo}')
        state['identity'] = identity
        rows = iter(ds)
        try:
            for _ in range(state['rows_consumed']):
                if next(rows, None) is None:
                    raise ValueError(f'Dataset shortened before saved cursor: {spec.repo}')
            required = self.sequence_length + int(self.target_protocol == 'next-token')
            while True:
                buffer = state['buffer']
                if len(buffer) >= required:
                    chunk = buffer[:required]
                    del buffer[:self.sequence_length]
                    state['produced'] = True
                    state['chunks_emitted'] = state.get('chunks_emitted', 0) + 1
                    yield chunk
                    continue
                if state.get('exhausted', False):
                    return
                row = next(rows, None)
                if row is None:
                    state['exhausted'] = True
                    continue
                state['rows_consumed'] += 1
                if (spec.data_files or spec.revision) and spec.text_field not in row:
                    raise ValueError(f'Missing content field {spec.text_field!r} in {spec.repo}')
                text = row.get(spec.text_field)
                if not isinstance(text, str) or not text.strip() or not plan_document_selected(spec, text):
                    continue
                accepted = self.partition is None or self.partition.accepts(text)
                # Uncapped sources can avoid tokenizing excluded documents.
                if not accepted and spec.max_unique_tokens is None:
                    continue
                ids = list(self.tokenizer(text, add_special_tokens=False)['input_ids'])
                if self.tokenizer.eos_token_id is not None:
                    ids.append(self.tokenizer.eos_token_id)
                selected = state.get('selected_tokens', 0)
                if spec.max_unique_tokens is not None:
                    ids = ids[:max(0, spec.max_unique_tokens - selected)]
                state['selected_tokens'] = selected + len(ids)
                if accepted:
                    buffer.extend(ids)
                if spec.max_unique_tokens is not None and state['selected_tokens'] >= spec.max_unique_tokens:
                    state['exhausted'] = True
        finally:
            if hasattr(rows, 'close'):
                rows.close()

    def _reset_source_epoch(self, index):
        state = self._source_states[index]
        state.update(epoch=state['epoch'] + 1, rows_consumed=0, buffer=[], produced=False,
                     chunks_emitted=0, selected_tokens=0, exhausted=False)

    def _capped_source(self, index):
        # Token-budget stages and teacher streams can cycle capped corpora
        # without ever materializing train.bin/tune.bin.
        state = self._source_states[index]
        while True:
            chunks = self._ordered_chunks(index)
            try:
                for chunk in chunks:
                    if (state['chunks_emitted'] - 1) % self.world_size == self.rank:
                        yield chunk
            finally:
                chunks.close()
            if state.get('chunks_emitted', 0) < self.world_size:
                raise ValueError('Capped corpus/holdout has no complete sequence per rank')
            self._reset_source_epoch(index)

    def _prepared_source(self, index):
        # No replay/tokenization on resume: one seek for each complete block.
        import numpy as np
        spec, state = self.specs[index], self._source_states[index]
        path = Path(spec.token_file)
        st = path.stat()
        identity = [str(path.resolve()), st.st_size, st.st_mtime_ns]
        if state["identity"] is not None and state["identity"] != identity:
            raise ValueError("Prepared token file changed since checkpoint")
        state["identity"] = identity
        required = self.sequence_length + (self.target_protocol == "next-token")
        blocks = (spec.token_count - (required - self.sequence_length)) // self.sequence_length
        blocks = min(blocks, spec.block_limit) if spec.block_limit else blocks
        local_blocks = blocks // self.world_size
        if local_blocks < 1:
            raise ValueError("Prepared corpus has no complete block per rank")
        usable = local_blocks * self.world_size
        with path.open('rb') as stream:
            while True:
                # An affine permutation is O(1) memory, bijective and seekable.
                rng = random.Random(self.seed + 104729 * state['epoch'] + index)
                a = rng.randrange(1, usable + 1)
                while math.gcd(a, usable) != 1:
                    a = a % usable + 1
                offset = rng.randrange(usable)
                while state['rows_consumed'] < local_blocks:
                    logical = state['rows_consumed'] * self.world_size + self.rank
                    block = (a * logical + offset) % usable if spec.shuffle_blocks else logical
                    stream.seek(block * self.sequence_length * 4)
                    raw = stream.read(required * 4)
                    if len(raw) != required * 4:
                        raise ValueError("Prepared token file truncated")
                    state['rows_consumed'] += 1
                    state['produced'] = True
                    yield np.frombuffer(raw, dtype='<u4').astype('int64').tolist()
                state.update(epoch=state['epoch'] + 1, rows_consumed=0,
                             buffer=[], produced=False)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("Exact packed-data checkpointing requires DataLoader(num_workers=0)")
        if self._active_iterator is not None:
            raise RuntimeError("Only one packed dataset iterator may be active; close it first")
        self._active_iterator = self._iterate()
        return self._active_iterator

    def _iterate(self) -> Iterator[Dict[str, torch.Tensor]]:
        gens = [self._source_generator(i) for i in range(len(self.specs))]
        self._active_sources = gens
        try:
            while True:
                i = self._rng.choices(range(len(gens)), weights=self.weights, k=1)[0]
                ids = next(gens[i])
                tokens = torch.tensor(ids, dtype=torch.long)
                self._samples_emitted += 1
                if self.target_protocol == "next-token":
                    x = tokens[:-1]
                    yield {"input_ids": x, "attention_mask": torch.ones_like(x),
                           "next_token_labels": tokens[1:]}
                else:
                    yield {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "labels": tokens.clone()}
        finally:
            self._active_iterator = None
            self._active_sources = []
            with ExitStack() as cleanup:
                for gen in gens:
                    cleanup.callback(gen.close)



class StreamingEpochDataset(MixedPackedPretrainingDataset):
    """Finite epoch stage yielding complete per-rank microbatches.

    A single local microbatch of lookahead identifies the final batch before
    backward. Its token IDs and the raw cursor are saved together, so checkpoint
    resume never skips those already-read tokens. No token cache/count pass.
    """
    def __init__(self, *args, epochs, batch_size, **kwargs):
        super().__init__(*args, **kwargs)
        if len(self.specs) != 1 or type(epochs) is not int or epochs < 1 or batch_size < 1:
            raise ValueError('Streaming epoch stages need one source, positive epochs and batch size')
        self.epochs, self.epoch_batch_size = epochs, batch_size
        self._signature['streaming_epochs'] = dict(epochs=epochs, batch_size=batch_size, packing='ordered-global-v1')
        self._pending_batch = []
        self._batches_in_epoch = 0

    def state_dict(self):
        result = super().state_dict()
        result['epoch_stream'] = copy.deepcopy(dict(pending_batch=self._pending_batch,
                                                    batches_in_epoch=self._batches_in_epoch))
        return result

    def load_state_dict(self, state):
        saved = state.get('epoch_stream', {})
        pending = saved.get('pending_batch')
        count = saved.get('batches_in_epoch')
        required = self.sequence_length + int(self.target_protocol == 'next-token')
        if (not isinstance(pending, list) or len(pending) not in (0, self.epoch_batch_size)
                or any(not isinstance(row, list) or len(row) != required for row in pending)
                or type(count) is not int or count < 0):
            raise ValueError('Missing/invalid streaming epoch lookahead checkpoint')
        super().load_state_dict(state)
        if not 0 <= self._source_states[0]['epoch'] <= self.epochs:
            raise ValueError('Invalid streaming epoch count')
        self._pending_batch, self._batches_in_epoch = copy.deepcopy(pending), count

    def _iterate(self):
        state = self._source_states[0]
        global_batch = self.epoch_batch_size * self.world_size
        def group(chunks):
            local = []
            for slot in range(global_batch):
                chunk = next(chunks, None)
                if chunk is None:
                    return None  # Drop the same incomplete global batch on all ranks.
                if slot // self.epoch_batch_size == self.rank:
                    local.append(chunk)
            return local
        try:
            while state['epoch'] < self.epochs:
                chunks = self._ordered_chunks(0)
                self._active_sources = [chunks]
                try:
                    current = self._pending_batch or group(chunks)
                    if current is None:
                        raise ValueError('Streaming epoch corpus/holdout has no complete global microbatch')
                    while True:
                        following = group(chunks)
                        last = following is None
                        epoch = state['epoch'] + 1
                        self._batches_in_epoch += 1
                        epoch_batches = self._batches_in_epoch
                        self._pending_batch = following or []
                        if last:
                            self._reset_source_epoch(0)
                            self._batches_in_epoch = 0
                            chunks.close()
                        tokens = torch.tensor(current, dtype=torch.long)
                        self._samples_emitted += self.epoch_batch_size
                        if self.target_protocol == 'next-token':
                            batch = dict(input_ids=tokens[:, :-1], attention_mask=torch.ones_like(tokens[:, :-1]),
                                         next_token_labels=tokens[:, 1:])
                        else:
                            batch = dict(input_ids=tokens, attention_mask=torch.ones_like(tokens), labels=tokens.clone())
                        batch['_plan_epoch'] = epoch
                        batch['_plan_epoch_end'] = last
                        batch['_plan_epoch_batches'] = epoch_batches
                        batch['_plan_stage_end'] = last and epoch == self.epochs
                        yield batch
                        if last:
                            break
                        current = self._pending_batch
                finally:
                    chunks.close()
                    self._active_sources = []
        finally:
            self._active_iterator = None
            self._active_sources = []


def rescale_partial_accumulation(model, objective, requested, actual):
    if not 1 <= actual <= requested:
        raise ValueError('Invalid final accumulation window')
    factor = requested / actual
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(factor)
        if objective is not None:
            objective.mul_(factor)


def make_plan_training_dataset(specs, tokenizer, args, rank, world_size, protocol, partition, stage=None):
    options = dict(sequence_length=args.sequence_length, seed=args.seed, hf_token=args.hf_token,
                   cache_all=args.cache_train_datasets, cache_dir=args.dataset_cache_dir,
                   rank=rank, world_size=world_size, target_protocol=protocol, partition=partition,
                   download_workers=args.dataset_download_workers, prefetch_shards=args.dataset_prefetch_shards)
    if stage and stage.get('data_mode') == 'streaming' and stage.get('epochs'):
        return StreamingEpochDataset(specs, tokenizer, epochs=stage['epochs'], batch_size=args.batch_size, **options)
    return MixedPackedPretrainingDataset(specs, tokenizer, **options)


def training_data_loader(dataset, batch_size, seed):
    return DataLoader(dataset, batch_size=None if isinstance(dataset, StreamingEpochDataset) else batch_size,
                      num_workers=0, generator=torch.Generator().manual_seed(seed))


# -----------------------------------------------------------------------------
# Logging, optimizer, checkpointing
# -----------------------------------------------------------------------------

def apply_conditioning_supervision(batch, conditioning_tokens):
    """Same prompt-internal target mask for every method; preserve all inputs."""
    if not conditioning_tokens:
        return batch
    valid = batch.get("attention_mask", torch.ones_like(batch["input_ids"])).bool()
    if (valid.sum(-1) <= conditioning_tokens).any():
        raise ValueError("Every training row needs a prompt and a continuation")
    rank = valid.long().cumsum(-1)
    key = "next_token_labels" if "next_token_labels" in batch else "labels"
    prefix = (rank < conditioning_tokens) if key == "next_token_labels" else (rank <= conditioning_tokens)
    return {**batch, key: batch[key].masked_fill(prefix | ~valid, -100)}


class TrainingLogger:
    def __init__(self, output_dir: str, log_file: str = "training.log",
                 wandb_project: Optional[str] = None,
                 wandb_entity: Optional[str] = None,
                 wandb_run_name: Optional[str] = None,
                 wandb_mode: str = "online",
                 config: Optional[Dict[str, Any]] = None):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(output_dir) / log_file
        self.fh = self.path.open("a", encoding="utf-8")
        self.run = None
        self.wandb = None
        self.wandb_mode = wandb_mode
        if wandb_mode != "disabled":
            try:
                import wandb
            except ImportError as e:
                raise RuntimeError(
                    "Install wandb (`pip install wandb`) and authenticate "
                    "with `wandb login`, or explicitly use --wandb-mode disabled."
                ) from e

            self.wandb = wandb
            # W&B is online by default. Passing --wandb-mode online is
            # therefore optional; mode is still exposed for deliberate local
            # debugging, but the standard training path streams live.
            self.run = wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                name=wandb_run_name,
                mode=wandb_mode,
                dir=output_dir,
                config=self._json_safe(config or {}),
            )

            # Use train/step as the explicit x-axis for every scalar series.
            # This lets several records (training metrics, checkpoint events,
            # runtime events) share one optimizer/training step cleanly.
            try:
                self.run.define_metric("train/step")
                self.run.define_metric("*", step_metric="train/step")
            except Exception:
                pass

            try:
                self.run.summary["logging/wandb_mode"] = str(wandb_mode)
                self.run.summary["logging/wandb_online"] = bool(wandb_mode == "online")
                self.run.summary["logging/local_training_log"] = str(self.path)
                self.run.summary["logging/all_scalar_metrics_mirrored"] = True
            except Exception:
                pass

            # Keep the exact local training.log in the W&B run as a live file
            # in addition to streaming every metric to W&B.
            try:
                self.run.save(
                    str(self.path),
                    base_path=str(Path(output_dir)),
                    policy="live",
                )
            except Exception:
                pass

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return float(value.detach().float().cpu())
            return value.detach().float().cpu().tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(k): TrainingLogger._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [TrainingLogger._json_safe(v) for v in value]
        return str(value)

    def _write_local_record(self, record_type: str, payload: Dict[str, Any]) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        safe = self._json_safe(payload)
        # JSONL-style records are easy to grep and parse later, while keeping
        # the ordinary human-readable INFO line above them.
        self.fh.write(
            f"{stamp} [{record_type}] "
            + json.dumps(safe, sort_keys=True, ensure_ascii=False)
            + "\n"
        )
        self.fh.flush()

    def log_config(self, config: Dict[str, Any]) -> None:
        """Write the complete run configuration locally and to W&B."""
        safe = self._json_safe(config)
        self._write_local_record("CONFIG", safe)
        if self.run is not None:
            try:
                self.run.config.update(safe, allow_val_change=True)
            except Exception:
                pass

    def log(self, message: str, step: Optional[int] = None,
            metrics: Optional[Dict[str, Any]] = None) -> None:
        """Mirror one event to stdout, training.log, and W&B."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} [INFO] {message}"
        print(line, flush=True)
        self.fh.write(line + "\n")

        payload: Dict[str, Any] = {}
        if metrics:
            payload.update(metrics)
        if step is not None:
            payload["train/step"] = int(step)

        if payload:
            self._write_local_record("METRICS", payload)
        else:
            self.fh.flush()

        if self.run is not None:
            wandb_payload: Dict[str, Any] = dict(payload)
            effective_step = int(step) if step is not None else int(payload.get("train/step", 0))
            wandb_payload["train/step"] = effective_step
            wandb_payload["events/message"] = str(message)
            wandb_payload["events/timestamp"] = stamp
            wandb_payload["events/train_step"] = effective_step

            # Every scalar written to training.log is passed through unchanged
            # to W&B. Event fields are added in addition to, not instead of,
            # the metric dictionary.

            # train/step is logged as an ordinary metric so multiple records
            # can correspond to the same training step without relying on the
            # W&B internal step counter.
            self.run.log(self._json_safe(wandb_payload))

            # Best-effort live synchronization of the exact training.log.
            try:
                self.run.save(
                    str(self.path),
                    base_path=str(self.path.parent),
                    policy="live",
                )
            except Exception:
                pass

    def finish(self) -> None:
        self.fh.flush()
        if self.run is not None:
            try:
                self.run.save(
                    str(self.path),
                    base_path=str(self.path.parent),
                    policy="end",
                )
            except Exception:
                pass
            self.run.finish()
        self.fh.close()


# -----------------------------------------------------------------------------
# Optimizer parameter ownership
# -----------------------------------------------------------------------------
# Disjoint optimizer ownership for backbone matrices and model controls.

OPTIMIZER_CHOICES = ('auto','adamw','adamc','muon','muon_adamw','muon_adamc')
GROUP_ROLES = ('backbone_matrix','backbone_other','router','recursive_residual')


def resolve_adam_defaults(betas, weight_decay, lr_schedule):
    return (tuple(betas) if betas is not None else ((.9,.95) if lr_schedule == 'schedulefree_plus' else (.9,.999)),
            float(weight_decay) if weight_decay is not None else (0. if lr_schedule == 'schedulefree_plus' else .1))


def validate_group_options(options):
    if not isinstance(options,dict) or set(options)-set(GROUP_ROLES):
        raise ValueError('--optimizer-groups must be a JSON object with roles: '+', '.join(GROUP_ROLES))
    for role,algorithm in options.items():
        if algorithm not in ('adamw','adamc','muon'):
            raise ValueError(f'Invalid optimizer for {role}: {algorithm}')
        if algorithm == 'muon' and role != 'backbone_matrix':
            raise ValueError('Muon supports backbone_matrix only; use AdamW/AdamC for other roles')
    return options


def make_parameter_groups(model, name, backbone_lr, router_lr, weight_decay,
        recursive_lr=None, overrides=None, adamc_weight_decay=None,
        muon_momentum=.95, muon_ns_steps=5, split_backbone=False):
    if name not in OPTIMIZER_CHOICES:
        raise ValueError('Unknown optimizer: '+name)
    overrides = validate_group_options({} if overrides is None else overrides)
    use_muon = name in ('muon','muon_adamw','muon_adamc') or (name == 'auto' and hasattr(torch.optim,'Muon'))
    adaptive = 'adamc' if name in ('adamc','muon_adamc') else 'adamw'
    algorithms = dict(backbone_matrix='muon' if use_muon else adaptive,
                      backbone_other=adaptive,router=adaptive,recursive_residual=adaptive)
    algorithms.update(overrides)
    if 'muon' in algorithms.values() and not hasattr(torch.optim,'Muon'):
        raise ValueError('This PyTorch build has no torch.optim.Muon; select adamw/adamc or install a Muon-capable build')
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('--weight-decay must be finite and nonnegative')
    if adamc_weight_decay is not None and (not math.isfinite(adamc_weight_decay) or adamc_weight_decay < 0):
        raise ValueError('--adamc-weight-decay must be finite and nonnegative')
    if not math.isfinite(muon_momentum) or not 0 <= muon_momentum < 1 or type(muon_ns_steps) is not int or muon_ns_steps < 1:
        raise ValueError('Muon momentum must be in [0,1); ns_steps must be a positive integer')
    router = {id(p) for p in model.router_parameters()}
    recursive = {id(p) for p in model.recursive_residual_parameters()}
    teacher = {id(p) for p in model.teacher_parameters()} if hasattr(model,'teacher_parameters') else set()
    if router & recursive or (router | recursive) & teacher:
        raise ValueError('Optimizer parameter roles must be disjoint')
    embeddings, heads, linears = set(),set(),set()
    for module in model.modules():
        if isinstance(module,torch.nn.Embedding):
            embeddings.update(id(p) for p in module.parameters())
        if isinstance(module,torch.nn.Linear):
            linears.add(id(module.weight))
        getter = getattr(module,'get_output_embeddings',None)
        if callable(getter):
            head = getter()
            if head is not None:
                heads.update(id(p) for p in head.parameters())
    buckets = {role:[] for role in GROUP_ROLES}
    for param_name,p in model.named_parameters():
        if not p.requires_grad or id(p) in teacher:
            continue
        lname = param_name.lower()
        eligible = (p.ndim == 2 and id(p) not in embeddings|heads
                    and not any(s in lname for s in ('embed','lm_head','norm')))
        role = ('router' if id(p) in router else 'recursive_residual' if id(p) in recursive
                else 'backbone_matrix' if eligible else 'backbone_other')
        corrected = id(p) in linears and id(p) not in embeddings|heads and 'lm_head' not in lname
        buckets[role].append((param_name,p,corrected))
    # Preserve ordinary AdamW's former backbone grouping and parameter order.
    if not split_backbone and algorithms['backbone_matrix'] == algorithms['backbone_other']:
        wanted = {id(p) for role in ('backbone_matrix','backbone_other') for _,p,_ in buckets[role]}
        by_id = {id(p):(n,p,c) for role in ('backbone_matrix','backbone_other') for n,p,c in buckets[role]}
        buckets['backbone'] = [by_id[id(p)] for _,p in model.named_parameters() if id(p) in wanted]
        algorithms['backbone'] = algorithms['backbone_other']
        order = ('router','recursive_residual','backbone')
    else:
        order = ('router','recursive_residual','backbone_matrix','backbone_other')
    groups=[]
    for role in order:
        algorithm=algorithms[role]
        entries=buckets[role]
        if not entries: continue
        lr = router_lr if role == 'router' else (router_lr if recursive_lr is None else recursive_lr) if role == 'recursive_residual' else backbone_lr
        if not math.isfinite(lr) or lr < 0:
            raise ValueError('Optimizer learning rates must be finite and nonnegative')
        decay = (adamc_weight_decay if algorithm == 'adamc' and adamc_weight_decay is not None else weight_decay)
        if role == 'recursive_residual': decay=0.
        stem = ('recursive_residual_rezero' if role == 'recursive_residual' else
                role if split_backbone else 'backbone' if role.startswith('backbone') else role)
        # AdamC follows the paper's normalized-linear-weight heuristic outside
        # ScheduleFree+. Both subgroups use Algorithm 1 quadratic decay under SF+.
        partitions = [(flag,[e for e in entries if e[2] == flag]) for flag in (True,False)] if algorithm == 'adamc' else [(False,entries)]
        for corrected,part in partitions:
            if not part: continue
            suffix = ('_corrected' if corrected else '_uncorrected') if algorithm == 'adamc' else ''
            group=dict(params=[p for _,p,_ in part],param_names=[n for n,_,_ in part],
                group_name=f'{stem}_{algorithm}{suffix}',role=role,algorithm=algorithm,lr=lr,weight_decay=decay)
            if algorithm == 'adamc':
                group.update(adamc_corrected=corrected,adamc_lr_max=lr)
            if algorithm == 'muon':
                group.update(momentum=muon_momentum,ns_steps=muon_ns_steps,nesterov=True,adjust_lr_fn='match_rms_adamw')
            groups.append(group)
    ids=[id(p) for g in groups for p in g['params']]
    expected={id(p) for p in model.parameters() if p.requires_grad and id(p) not in teacher}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError('Optimizer grouping must cover every trainable non-teacher parameter exactly once')
    return groups


# -----------------------------------------------------------------------------
# Adam with corrected weight decay
# -----------------------------------------------------------------------------
# Adam with corrected weight decay (Defazio, arXiv:2506.02285, Alg. 1).
#
# For groups marked adamc_corrected, decay is lr**2 / adamc_lr_max.
# Other groups retain AdamW decay. The fixed peak LR is checkpointed per group.
# ScheduleFree+ has its own paper-defined coefficient convention and implementation.

class AdamC(torch.optim.AdamW):
    def __init__(self, params, lr=1e-3, **kwargs):
        super().__init__(params, lr=lr, **kwargs)
        for group in self.param_groups:
            group.setdefault("adamc_corrected", True)
            group.setdefault("adamc_lr_max", float(group["lr"]))
            peak = group["adamc_lr_max"]
            if not math.isfinite(peak) or peak <= 0:
                raise ValueError("AdamC requires a positive fixed peak learning rate")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        decays = [group["weight_decay"] for group in self.param_groups]
        try:
            for group, decay in zip(self.param_groups, decays):
                if group["adamc_corrected"]:
                    group["weight_decay"] = decay * float(group["lr"]) / group["adamc_lr_max"]
            super().step()
        finally:
            for group, decay in zip(self.param_groups, decays):
                group["weight_decay"] = decay
        return loss


# -----------------------------------------------------------------------------
# ScheduleFree+ from Algorithm 1 of arXiv:2605.19095
# -----------------------------------------------------------------------------
SCHEDULEFREE_PAPER_URL = "https://arxiv.org/pdf/2605.19095v1"
SCHEDULEFREE_ALGORITHM = "schedulefree_plus_paper_algorithm1_v1"


def _schedulefree_coefficients(group, function_value, grad_l1, inner_product):
    """Algorithm 1, scalar equations; k counts completed optimizer updates.

    The paper's pseudocode takes precedence over its prose: the numerator is
    not smoothed, and decay is evaluated at y. The raw EMA is checkpointed.
    gamma_t is a configured multiplier with optional linear LR warmup.
    """
    t = group['k'] + 1
    duration = group['sf_beta1_anneal_steps']
    progress = min(t / duration, 1.) if duration else 0.
    beta = 1. - math.exp((1. - progress) * math.log1p(-group['sf_beta1'])
                       + progress * math.log1p(-group['sf_beta1_max']))
    correction = beta * inner_product
    ema_beta = group['polyak_beta']
    raw_ema = ema_beta * group['grad_l1_ema'] + (1. - ema_beta) * grad_l1 * math.sqrt(math.pi / 2.)
    corrected_ema = raw_ema / (1. - ema_beta ** t)
    if not math.isfinite(corrected_ema) or corrected_ema <= 0:
        raise FloatingPointError("ScheduleFree+ has an undefined Polyak denominator; no optimizer state was changed")
    numerator = function_value + correction
    eta = max(0., numerator) / corrected_ema
    warmup = min(t / group['warmup_steps'], 1.) if group['warmup_steps'] else 1.
    gamma = group['lr'] * warmup
    uncapped_alpha = gamma * eta
    cap = group.get('max_lr')
    alpha = min(uncapped_alpha, cap) if cap is not None else uncapped_alpha
    peak = max(group['lr_max'], alpha)
    weight_sum = group['weight_sum']
    if t <= group['c_warmup']:
        coefficient = 1.
    else:
        weight = t ** group['r'] * peak ** group['weight_lr_power']
        weight_sum += weight
        if not math.isfinite(weight_sum) or weight_sum <= 0:
            raise FloatingPointError("ScheduleFree+ has invalid averaging weights; no optimizer state was changed")
        coefficient = weight / weight_sum
    result = dict(k=t, grad_l1_ema=raw_ema, grad_l1_ema_corr=corrected_ema,
                  function_value=function_value, polyak_numerator=numerator,
                  ip_term=correction, polyak_lr=eta, scheduled_lr=alpha,
                  uncapped_lr=uncapped_alpha, lr_cap_active=float(alpha < uncapped_alpha),
                  warmup_factor=warmup, gamma=gamma, lr_max=peak,
                  weight_sum=weight_sum, ckp1=coefficient, sf_beta_current=beta)
    if any(not math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite ScheduleFree+ statistics; no optimizer state was changed")
    return result


class AdamCScheduleFreePlusPaper(torch.optim.Optimizer):
    """Local implementation of Algorithm 1 (PDF p.18), not vendored code.

    One-based t, raw Polyak L1 EMA, gamma_t warmup, quadratic decay at y,
    bias-corrected Adam moments, weighted x averaging and annealed y mixing.
    Gradients/objective must already be averaged across accumulation and DDP.
    Missing gradients skip that parameter; group clocks still advance.
    BF16 iterates/moments default to FP32 masters; model weights are rounded
    only at the forward/view boundary. FP64 remains FP64. Parameter precision
    is available explicitly for numerical comparisons.
    """
    def __init__(self, params, lr=1., betas=(.9, .95), sf_beta1=.9,
                 eps=1e-8, weight_decay=0., r=0., polyak_beta=.9,
                 c_warmup=0, sf_beta1_anneal_steps=0, sf_beta1_max=.965,
                 weight_lr_power=2., warmup_steps=0, state_precision="float32",
                 zero_stage=0, zero_bucket_size=5_000_000):
        if state_precision not in ("float32", "parameter"):
            raise ValueError("ScheduleFree+ state_precision must be float32 or parameter")
        options = validate_schedulefree_paper_options(dict(lr=lr, sf_beta1=sf_beta1,
            sf_beta1_max=sf_beta1_max, sf_beta1_anneal_steps=sf_beta1_anneal_steps,
            r=r, polyak_beta=polyak_beta, c_warmup=c_warmup,
            weight_lr_power=weight_lr_power, warmup_steps=warmup_steps))
        validate_adam_options(betas, eps)
        defaults = dict(**options, betas=tuple(betas), eps=eps,
            weight_decay=weight_decay, k=0, train_mode=False, grad_l1_ema=0.,
            weight_sum=0., lr_max=eps, scheduled_lr=0., state_precision=state_precision)
        super().__init__(params, defaults)
        if not self.param_groups:
            raise ValueError("ScheduleFree+ requires parameter groups")
        for group in self.param_groups:
            if group["state_precision"] != state_precision:
                raise ValueError("ScheduleFree+ state_precision must be shared by all groups")
            validate_schedulefree_paper_options({key: group[key] for key in options})
            validate_adam_options(group['betas'], group['eps'])
            group['lr_max'] = group['eps']
            cap = group.get('max_lr')
            if cap is not None and (isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0):
                raise ValueError('ScheduleFree+ max_lr must be positive and finite, or None')
            if not math.isfinite(group['weight_decay']) or group['weight_decay'] < 0:
                raise ValueError("ScheduleFree+ weight decay must be finite and nonnegative")
            for key in options.keys() - {'lr'}:
                if group[key] != options[key]:
                    raise ValueError(f"ScheduleFree+ {key} must be shared by all groups")
            if group.get('algorithm', 'adamc') not in self._allowed_algorithms:
                raise ValueError("Unsupported ScheduleFree+ group algorithm")
            for parameter in group['params']:
                if parameter.dtype not in (torch.float32, torch.float64, torch.bfloat16):
                    raise ValueError("ScheduleFree+ requires FP32/BF16 or FP64 parameters")
        self._init_zero(zero_stage, zero_bucket_size)

    _allowed_algorithms = {'adamc'}

    def _init_zero(self, stage, bucket_size):
        """Whole-parameter ZeRO-1: only the owner holds iterates and moments.

        Public groups and DDP gradients remain replicated. Ownership is runtime
        metadata; consolidated checkpoints have the same layout as stage 0.
        """
        if stage not in (0, 1) or bucket_size < 1:
            raise ValueError('ScheduleFree+ supports native stages 0/1 and positive bucket sizes')
        if stage and (not dist.is_initialized() or dist.get_world_size() < 2):
            raise ValueError('ScheduleFree+ ZeRO-1 requires at least two distributed workers')
        self.zero_stage = stage
        self._zero_rank = dist.get_rank() if stage else 0
        self._zero_world = dist.get_world_size() if stage else 1
        self._zero_bucket_size = bucket_size
        self._consolidated_state = None
        self._all_parameters = [p for g in self.param_groups for p in g['params']]
        if len({id(p) for p in self._all_parameters}) != len(self._all_parameters):
            raise ValueError('ScheduleFree+ parameters must appear exactly once')
        if stage and len({p.device for p in self._all_parameters}) != 1:
            raise ValueError('ScheduleFree+ ZeRO-1 requires one parameter device per worker')
        loads = [0] * self._zero_world
        self._owners = {}
        # Stable largest-first assignment balances state without slicing Muon
        # matrices or changing their update directions.
        for parameter in sorted(self._all_parameters, key=lambda p: -p.numel()):
            owner = min(range(self._zero_world), key=loads.__getitem__)
            self._owners[parameter] = owner
            loads[owner] += parameter.numel()

    def _owned(self, parameter):
        return self._owners[parameter] == self._zero_rank

    @torch.no_grad()
    def _broadcast_parameters(self):
        if not self.zero_stage:
            return
        # Bound packing memory. A tensor larger than the cap is broadcast
        # directly; mixed dtypes and different owners never share a bucket.
        buckets = {}
        def flush(key):
            values = buckets.pop(key, [])
            if not values:
                return
            owner, _ = key
            if len(values) == 1:
                value = values[0]
                buffer = value.detach().contiguous()
                dist.broadcast(buffer, src=owner)
                if not value.is_contiguous():
                    value.copy_(buffer)
            else:
                buffer = torch.cat([p.detach().reshape(-1) for p in values])
                dist.broadcast(buffer, src=owner)
                offset = 0
                for parameter in values:
                    parameter.copy_(buffer[offset:offset + parameter.numel()].view_as(parameter))
                    offset += parameter.numel()
        sizes = {}
        for parameter in self._all_parameters:
            key = (self._owners[parameter], parameter.dtype)
            if sizes.get(key, 0) + parameter.numel() > self._zero_bucket_size:
                flush(key)
                sizes[key] = 0
            buckets.setdefault(key, []).append(parameter)
            sizes[key] = sizes.get(key, 0) + parameter.numel()
            if sizes[key] >= self._zero_bucket_size:
                flush(key)
                sizes[key] = 0
        for key in list(buckets):
            flush(key)

    def consolidate_state_dict(self, to=0):
        """Collective CPU consolidation; only the destination retains all state."""
        if not self.zero_stage:
            return
        if not 0 <= to < self._zero_world:
            raise ValueError('Invalid ScheduleFree+ consolidation rank')
        self._consolidated_state = None
        local = super().state_dict()
        def cpu(value):
            if torch.is_tensor(value):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(cpu(v) for v in value)
            return copy.deepcopy(value)
        merged = {}
        # Broadcast one CPU shard at a time, matching the native ZeRO-1
        # consolidation pattern and working with Gloo/NCCL/HCCL object APIs.
        for owner in range(self._zero_world):
            payload = [cpu(local['state']) if owner == self._zero_rank else None]
            dist.broadcast_object_list(payload, src=owner, device=self._all_parameters[0].device)
            if self._zero_rank == to:
                if merged.keys() & payload[0].keys():
                    raise RuntimeError('Duplicate ScheduleFree+ state ownership')
                merged.update(payload[0])
            del payload
        if self._zero_rank == to:
            self._consolidated_state = dict(state=merged, param_groups=cpu(local['param_groups']))

    def clear_consolidated_state(self):
        self._consolidated_state = None

    def state_dict(self):
        if not self.zero_stage:
            return super().state_dict()
        if self._consolidated_state is None:
            raise RuntimeError('Call consolidate_state_dict on every rank before exporting ScheduleFree+ ZeRO-1')
        return self._consolidated_state

    @staticmethod
    def state_dtype(parameter, precision):
        return (torch.float32 if precision == "float32" and parameter.dtype == torch.bfloat16
                else parameter.dtype)

    def load_state_dict(self, state_dict):
        if self.zero_stage:
            # Filter on CPU BEFORE the base loader moves states to the device.
            owned = {key for old, new in zip(state_dict['param_groups'], self.param_groups)
                     for key, p in zip(old['params'], new['params']) if self._owned(p)}
            state_dict = {**state_dict, 'state': {k: v for k, v in state_dict['state'].items() if k in owned}}
        self.clear_consolidated_state()
        # Optimizer.load_state_dict normally casts floating state to p.dtype.
        # Preserve the original masters before that cast: casting its result
        # back to FP32 would already have lost the sub-BF16 updates.
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("ScheduleFree+ parameter group count differs")
        precisions = {g.get("state_precision") for g in saved_groups}
        if len(precisions) != 1 or not precisions <= {"float32", "parameter"}:
            raise ValueError("Invalid saved ScheduleFree+ state precision")
        preserved = []
        tensor_keys = {"x", "y", "z", "exp_avg", "exp_avg_sq", "momentum_buffer"}
        for saved, current in zip(saved_groups, self.param_groups):
            if len(saved["params"]) != len(current["params"]):
                raise ValueError("ScheduleFree+ parameter count differs")
            for key, parameter in zip(saved["params"], current["params"]):
                dtype = self.state_dtype(parameter, saved["state_precision"])
                buffers = {}
                for name, value in state_dict["state"].get(key, {}).items():
                    if name in tensor_keys:
                        if not torch.is_tensor(value) or value.shape != parameter.shape or value.dtype != dtype:
                            raise ValueError("Invalid saved ScheduleFree+ master tensor")
                        buffers[name] = value
                preserved.append((parameter, buffers))
        super().load_state_dict(state_dict)
        for parameter, buffers in preserved:
            for name, value in buffers.items():
                self.state[parameter][name] = value.detach().to(device=parameter.device).clone()

    @torch.no_grad()
    def train(self):
        self._set_view('y', True)

    @torch.no_grad()
    def eval(self):
        self._set_view('x', False)

    def _set_view(self, view, training):
        self.clear_consolidated_state()
        for group in self.param_groups:
            for parameter in group['params']:
                state = self.state.get(parameter, {})
                if view in state:
                    parameter.copy_(state[view])
            group['train_mode'] = training
        self._broadcast_parameters()

    def _update_direction(self, parameter, gradient, state, group, alpha, t):
        beta1, beta2 = group['betas']
        if 'exp_avg' not in state:
            state['exp_avg'] = torch.zeros_like(state['z'])
            state['exp_avg_sq'] = torch.zeros_like(state['z'])
        state['exp_avg'].mul_(beta1).add_(gradient, alpha=1. - beta1)
        state['exp_avg_sq'].mul_(beta2).addcmul_(gradient, gradient, value=1. - beta2)
        direction = state['exp_avg'] / (1. - beta1 ** t)
        denominator = (state['exp_avg_sq'] / (1. - beta2 ** t)).sqrt().add_(group['eps'])
        state['z'].addcdiv_(direction, denominator, value=-alpha)

    @torch.no_grad()
    def step_func(self, function_value=None):
        if not all(group['train_mode'] for group in self.param_groups):
            raise ValueError("Call optimizer.train() before a ScheduleFree+ update")
        if function_value is None or not math.isfinite(float(function_value)):
            raise FloatingPointError("ScheduleFree+ requires a finite rank-averaged objective")
        first = self.param_groups[0]
        if any(g['k'] != first['k'] or g['grad_l1_ema'] != first['grad_l1_ema'] for g in self.param_groups):
            raise ValueError("ScheduleFree+ group clocks and raw EMA must agree")
        entries, norms, products = [], [], []
        for group in self.param_groups:
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse or hasattr(gradient, 'to_local'):
                    raise ValueError("ScheduleFree+ requires dense DDP-averaged gradients (native stages 0/1)")
                if not self._owned(parameter):
                    continue
                dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
                reduced_gradient = gradient.detach().to(dtype=dtype)
                norms.append(reduced_gradient.abs().sum())
                state = self.state.get(parameter, {})
                if 'z' in state:
                    delta = state['z'].to(dtype=dtype) - state['x'].to(dtype=dtype)
                    products.append((reduced_gradient * delta).sum())
                entries.append((parameter, gradient, group))
        if self.zero_stage:
            dtype = (torch.float64 if any(p.dtype == torch.float64 for p in self._all_parameters)
                     else torch.float32)
            zero = torch.zeros((), device=self._all_parameters[0].device, dtype=dtype)
            statistics = torch.stack((torch.stack(norms).sum() if norms else zero,
                                      torch.stack(products).sum() if products else zero,
                                      zero + len(entries))).to(dtype=dtype)
            # SUM over disjoint parameter owners; do NOT average by world size.
            # The objective and gradients were already averaged by the trainer.
            dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
            grad_l1, inner_product, count = statistics.tolist()
        else:
            count = len(entries)
            grad_l1 = torch.stack(norms).sum().item() if norms else 0.
            inner_product = torch.stack(products).sum().item() if products else 0.
        if not count:
            raise ValueError("ScheduleFree+ has no model gradients")
        if not math.isfinite(grad_l1) or not math.isfinite(inner_product):
            raise FloatingPointError("Nonfinite ScheduleFree+ gradients/statistics; no optimizer state was changed")
        # Compute every scalar plan before mutating any tensor or counter.
        plans = [_schedulefree_coefficients(g, float(function_value), grad_l1, inner_product)
                 for g in self.param_groups]
        self.clear_consolidated_state()
        by_group = {id(g): plan for g, plan in zip(self.param_groups, plans)}
        for parameter, gradient, group in entries:
            plan = by_group[id(group)]
            state = self.state[parameter]
            if 'z' not in state:
                dtype = self.state_dtype(parameter, group["state_precision"])
                state.update({name: parameter.detach().to(dtype=dtype).clone() for name in ('x', 'y', 'z')})
            gradient = gradient.to(dtype=state['z'].dtype)
            alpha = plan['scheduled_lr']
            power = 2 if group.get('algorithm', 'adamc') == 'adamc' else 1
            state['z'].add_(state['y'], alpha=-(alpha ** power) * group['weight_decay'])
            self._update_direction(parameter, gradient, state, group, alpha, plan['k'])
            state['x'].mul_(1. - plan['ckp1']).add_(state['z'], alpha=plan['ckp1'])
            state['y'].copy_(state['x'] * plan['sf_beta_current']
                             + state['z'] * (1. - plan['sf_beta_current']))
            parameter.copy_(state['y'])
        for group, plan in zip(self.param_groups, plans):
            group.update(plan)
        self._broadcast_parameters()
        return function_value

    def step(self, closure=None):
        if closure is None:
            raise ValueError("ScheduleFree+ needs step_func(objective) or a closure returning the objective")
        with torch.enable_grad():
            objective = closure()
        self.step_func(float(objective.detach()) if torch.is_tensor(objective) else objective)
        return objective


# Experimental compositions retain the earlier public-PyTorch Muon adapter.
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Prior adaptations are covered by Apache-2.0; see LICENSE_schedulefree.
class ComposedScheduleFreePlus(AdamCScheduleFreePlusPaper):
    """Paper scheduling with AdamW/Muon direction/decay extensions."""
    _allowed_algorithms = {'adamc', 'adamw', 'muon'}

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._muon_cache = {}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._muon_cache = {}

    def _update_direction(self, parameter, gradient, state, group, alpha, t):
        if group['algorithm'] != 'muon':
            return super()._update_direction(parameter, gradient, state, group, alpha, t)
        z = state['z']
        cached = self._muon_cache.get(parameter)
        if cached is None or cached[0] is not z:
            optimizer = torch.optim.Muon([z], lr=alpha, weight_decay=0.,
                momentum=group['momentum'], nesterov=group['nesterov'],
                ns_steps=group['ns_steps'], adjust_lr_fn=group['adjust_lr_fn'])
            self._muon_cache[parameter] = (z, optimizer)
        else:
            optimizer = cached[1]
        optimizer.param_groups[0]['lr'] = alpha
        if 'momentum_buffer' in state:
            optimizer.state[z]['momentum_buffer'] = state['momentum_buffer']
        z.grad = gradient
        try:
            optimizer.step()
            state['momentum_buffer'] = optimizer.state[z]['momentum_buffer']
        finally:
            z.grad = None


# -----------------------------------------------------------------------------
# ScheduleFree+ selector and checkpointed policy
# -----------------------------------------------------------------------------
# Selector for the local paper implementation. Teacher controls stay separate.
PAPER_SCHEDULEFREE_OPTIONS = dict(lr=1.0, sf_beta1=0.9, sf_beta1_max=0.965,
    sf_beta1_anneal_steps=0, r=0.0, polyak_beta=0.9, c_warmup=0,
    weight_lr_power=2.0, warmup_steps=0)


def validate_schedulefree_paper_options(options=None):
    if options is not None and not isinstance(options, dict):
        raise ValueError("--schedulefree-options must be a JSON object")
    values = dict(PAPER_SCHEDULEFREE_OPTIONS)
    unknown = set(options or {}) - values.keys()
    if unknown:
        raise ValueError("Unknown ScheduleFree+ option: " + ", ".join(sorted(unknown))
            + ". warmup_steps controls learning-rate warmup; c_warmup controls "
              "averaging warmup; --optimizer selects the decay rule.")
    values.update(options or {})
    for key in ("c_warmup", "sf_beta1_anneal_steps", "warmup_steps"):
        if type(values[key]) is not int or values[key] < 0:
            raise ValueError(f"ScheduleFree+ {key} must be a nonnegative integer")
    for key in ("lr", "r", "weight_lr_power", "polyak_beta", "sf_beta1", "sf_beta1_max"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"ScheduleFree+ {key} must be finite and nonnegative")
    if values["lr"] <= 0 or any(not 0 <= values[k] < 1 for k in ("polyak_beta", "sf_beta1", "sf_beta1_max")):
        raise ValueError("ScheduleFree+ lr must be positive; momentum/EMA coefficients must lie in [0,1)")
    return values


# The paper kernel stays uncapped unless a parameter group supplies max_lr.
# CLI policies default to an explicit continual-pretraining safety ceiling.
DEFAULT_OPTIONS = dict(**PAPER_SCHEDULEFREE_OPTIONS, max_lr_ratio=1.0, state_precision="float32")


def validate_schedulefree_options(options=None):
    if options is not None and not isinstance(options, dict):
        raise ValueError('--schedulefree-options must be a JSON object')
    requested = dict(options or {})
    precision = requested.pop('state_precision', 'float32')
    if precision not in ('float32', 'parameter'):
        raise ValueError('ScheduleFree+ state_precision must be float32 or parameter')
    cap = requested.pop('max_lr_ratio', 1.0)
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float))
                            or not math.isfinite(cap) or cap <= 0):
        raise ValueError('ScheduleFree+ max_lr_ratio must be positive and finite, or null for the uncapped paper rule')
    return dict(**validate_schedulefree_paper_options(requested), max_lr_ratio=cap, state_precision=precision)


class ScheduleFreePlus:
    kind = "schedulefree_plus"

    def __init__(self, groups, reference_lr, options=None, betas=(.9,.95), eps=1e-8,
                 zero_stage=0, zero_bucket_size=5_000_000):
        self.options = validate_schedulefree_options(options)
        if not groups:
            raise ValueError("ScheduleFree+ requires at least one trainable model group")
        self.base_lrs = [float(g['lr']) for g in groups]
        if not math.isfinite(reference_lr) or reference_lr <= 0:
            raise ValueError("ScheduleFree+ requires positive --backbone-lr for group LR ratios")
        if any(not math.isfinite(lr) or lr <= 0 for lr in self.base_lrs):
            raise ValueError("ScheduleFree+ group LRs must be positive; freeze parameters to exclude them")
        self.scales = [lr/reference_lr for lr in self.base_lrs]
        self.algorithms = [g['algorithm'] for g in groups]
        self.model_dtypes = [[str(p.dtype) for p in g['params']] for g in groups]
        if any(p.dtype not in (torch.float32,torch.float64,torch.bfloat16) for g in groups for p in g['params']):
            raise ValueError("ScheduleFree+ supports FP32/BF16 (FP64 for numerical checks)")
        self.implementation = 'paper_adamc' if set(self.algorithms) == {'adamc'} else 'paper_experimental_composition'
        factory = AdamCScheduleFreePlusPaper if self.implementation == 'paper_adamc' else ComposedScheduleFreePlus
        # Group rates are relative gamma_t multipliers. The shared denominator
        # remains the unweighted global L1 statistic specified in Algorithm 1.
        ratio = self.options['max_lr_ratio']
        mapped = [{**g, 'lr': self.options['lr']*scale,
                   'max_lr': base*ratio if ratio is not None else None}
                  for g,scale,base in zip(groups,self.scales,self.base_lrs)]
        paper_options = {key: value for key, value in self.options.items() if key != 'max_lr_ratio'}
        self.optimizer = factory(mapped, **paper_options, betas=tuple(betas), eps=eps,
                                 zero_stage=zero_stage, zero_bucket_size=zero_bucket_size)
        self.optimizers = [self.optimizer]
        self.metrics = {}
        self.train()

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @property
    def k(self):
        return self.param_groups[0]['k']

    @property
    def train_mode(self):
        return self.param_groups[0]['train_mode']

    def _dtype(self, p, precision=None):
        return self.optimizer.state_dtype(p, self.options['state_precision'] if precision is None else precision)

    def zero_model_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def train(self):
        self.optimizer.train()

    def eval(self):
        self.optimizer.eval()

    def state_dict(self):
        # x/y/z, moments, per-group counters/EMA/mode are in the optimizer state.
        return dict(version=6, kind=self.kind, implementation=self.implementation,
            gradient_policy="unclipped_schedulefree_v1",
            algorithm=SCHEDULEFREE_ALGORITHM, paper_url=SCHEDULEFREE_PAPER_URL,
            options=copy.deepcopy(self.options), base_lrs=self.base_lrs.copy(),
            scales=self.scales.copy(), algorithms=self.algorithms.copy(),
            model_dtypes=copy.deepcopy(self.model_dtypes), k=self.k,
            train_mode=self.train_mode, metrics=self.metrics.copy())

    def validate_state_dict(self, state):
        if (not isinstance(state,dict) or state.get('version') != 6 or state.get('kind') != self.kind
                or state.get('gradient_policy') != 'unclipped_schedulefree_v1'
                or state.get('implementation') != self.implementation
                or state.get('algorithms') != self.algorithms
                or state.get('algorithm') != SCHEDULEFREE_ALGORITHM):
            raise ValueError("Expected current ScheduleFree+ state; use --reset-optimizer-on-resume to start fresh optimizer/schedule state")
        if not isinstance(state.get('options'), dict) or set(state['options']) != set(DEFAULT_OPTIONS):
            raise ValueError("ScheduleFree+ checkpoint must contain all current policy options, including state_precision")
        validate_schedulefree_options(state['options'])
        if state['model_dtypes'] != self.model_dtypes:
            raise ValueError("Exact ScheduleFree+ resume requires the same model parameter dtypes")
        if type(state['k']) is not int or state['k'] < 0 or type(state['train_mode']) is not bool:
            raise ValueError("Invalid ScheduleFree+ update counter/mode")
        for key in ('base_lrs','scales'):
            if len(state[key]) != len(self.base_lrs) or any(not math.isfinite(v) or v <= 0 for v in state[key]):
                raise ValueError("Invalid ScheduleFree+ group scales")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        for key in ('options','base_lrs','scales','metrics'):
            setattr(self,key,copy.deepcopy(state[key]))

    def step(self, function_value):
        if function_value is None or not math.isfinite(float(function_value)):
            raise FloatingPointError("ScheduleFree+ requires a finite accumulated, rank-averaged objective")
        self.optimizer.step_func(float(function_value))
        group = self.param_groups[0]
        self.metrics = {name: group[name] for name in (
            'k', 'function_value', 'polyak_lr', 'polyak_numerator', 'ip_term',
            'grad_l1_ema', 'grad_l1_ema_corr', 'sf_beta_current', 'ckp1',
            'gamma', 'warmup_factor')}
        self.metrics['lr_cap_hits'] = sum(g['lr_cap_active'] for g in self.param_groups)



# -----------------------------------------------------------------------------
# Update-counted linear and warmup-stable-decay schedules
# -----------------------------------------------------------------------------
# Checkpointed, update-counted linear and warmup-stable-decay schedules.

def validate_lr_schedule_options(kind, options=None, total_steps=1):
    if kind not in ("constant","linear","wsd","schedulefree_plus"):
        raise ValueError("Unknown --lr-schedule")
    if options is not None and not isinstance(options,dict):
        raise ValueError("--lr-schedule-options must be a JSON object")
    if kind in ("constant","schedulefree_plus"):
        if options:
            raise ValueError("--lr-schedule-options applies to linear/wsd; use --schedulefree-options for ScheduleFree+")
        return {}
    if total_steps is None and 'total_steps' not in (options or {}):
        raise ValueError("Streaming epoch plans have an unknown update horizon. Linear/WSD require "
                         "explicit options.total_steps (optimizer updates), including component schedules; "
                         "or use constant/ScheduleFree+. No upfront token-counting pass is performed.")
    defaults = dict(total_steps=total_steps,warmup_steps=0,min_lr_ratio=0.)
    if kind == "wsd": defaults["decay_steps"] = None
    unknown = set(options or {})-defaults.keys()
    if unknown: raise ValueError("Unknown LR schedule option: "+", ".join(sorted(unknown)))
    defaults.update(options or {})
    for key in ("total_steps","warmup_steps"):
        if type(defaults[key]) is not int or defaults[key] < (1 if key == "total_steps" else 0):
            raise ValueError(f"LR schedule {key} must be a valid integer number of optimizer updates")
    total, warmup = defaults["total_steps"],defaults["warmup_steps"]
    if warmup >= total: raise ValueError("LR schedule warmup_steps must be smaller than total_steps")
    value = defaults["min_lr_ratio"]
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("LR schedule min_lr_ratio must lie in [0,1]")
    if kind == "wsd":
        if defaults["decay_steps"] is None:
            defaults["decay_steps"] = min(total-warmup,max(1,math.ceil(total*.1)))
        decay = defaults["decay_steps"]
        if type(decay) is not int or not 1 <= decay <= total-warmup:
            raise ValueError("WSD decay_steps must be in [1,total_steps-warmup_steps]")
    return defaults


class LRSchedule:
    def __init__(self, optimizers, kind, options):
        self.optimizers = list(optimizers)
        self.kind = kind
        self.options = validate_lr_schedule_options(kind,options)
        self.base_lrs = [float(g["lr"]) for g in self.param_groups]
        self.k = 0

    @property
    def param_groups(self):
        return [g for opt in self.optimizers for g in opt.param_groups]

    def factor(self, update):
        # 1-based: warmup ends at peak; final planned update is at floor.
        o = self.options
        total,warmup,minimum = o["total_steps"],o["warmup_steps"],o["min_lr_ratio"]
        if total == 1: return 1. if update == 1 else minimum
        if warmup and update <= warmup: return update/warmup
        start = max(1,warmup) if self.kind == "linear" else total-o["decay_steps"]
        if update <= start: return 1.
        progress = min((update-start)/max(1,total-start),1.)
        return minimum+(1-minimum)*(1-progress)

    def step(self, function_value=None):
        factor = self.factor(self.k+1)
        for g,lr in zip(self.param_groups,self.base_lrs): g["lr"] = lr*factor
        for opt in self.optimizers: opt.step()
        self.k += 1

    def state_dict(self):
        return dict(version=1,kind=self.kind,options=copy.deepcopy(self.options),base_lrs=self.base_lrs.copy(),k=self.k)

    def validate_state_dict(self,state):
        if not isinstance(state,dict) or state.get("version") != 1 or state.get("kind") != self.kind:
            raise ValueError("Checkpoint LR schedule differs; use --reset-optimizer-on-resume to change it")
        validate_lr_schedule_options(self.kind,state["options"])
        if type(state["k"]) is not int or state["k"] < 0 or len(state["base_lrs"]) != len(self.base_lrs):
            raise ValueError("Invalid LR schedule state")
        if any(not math.isfinite(lr) or lr < 0 for lr in state["base_lrs"]):
            raise ValueError("Invalid saved base learning rates")

    def load_state_dict(self,state):
        self.validate_state_dict(state)
        for key in ("options","base_lrs","k"): setattr(self,key,copy.deepcopy(state[key]))


SCHEDULE_COMPONENTS = (*GROUP_ROLES, 'teacher')


def resolve_component_schedules(kind='constant', options=None, sf_options=None,
                                overrides=None, total_steps=1):
    """Resolve aliases and per-component options without importing model code.

    Unspecified model roles inherit the global policy. Teachers retain constant
    AdamW unless explicitly assigned a clock measured in teacher updates.
    """
    if not isinstance(overrides or {}, dict) or (overrides is not None and not isinstance(overrides, dict)):
        raise ValueError('--lr-schedule-groups must be a JSON object')
    overrides = overrides or {}
    if set(overrides) - set(SCHEDULE_COMPONENTS) - {'backbone'}:
        raise ValueError('Unknown schedule component; use backbone, backbone_matrix, backbone_other, router, recursive_residual or teacher')
    global_options = validate_lr_schedule_options(kind, options, total_steps)
    sf_defaults = validate_schedulefree_options(sf_options)
    resolved = {}
    for role in SCHEDULE_COMPONENTS:
        default_kind = 'constant' if role == 'teacher' else kind
        spec = overrides.get(role, overrides.get('backbone') if role.startswith('backbone_') else None)
        if spec is None:
            if role in overrides or (role.startswith('backbone_') and 'backbone' in overrides):
                raise ValueError('Schedule specifications cannot be null')
            selected, local_options = default_kind, {}
        elif isinstance(spec, str):
            selected, local_options = spec, {}
        elif isinstance(spec, dict) and not (set(spec) - {'schedule', 'options'}):
            selected, local_options = spec.get('schedule', default_kind), spec.get('options', {})
            if not isinstance(local_options, dict):
                raise ValueError('Each component schedule options value must be an object')
        else:
            raise ValueError('Component schedules must be a name or {"schedule": name, "options": {...}}')
        if selected not in ('constant', 'linear', 'wsd', 'schedulefree_plus'):
            raise ValueError(f'Unknown schedule for {role}: {selected}')
        if role == 'teacher' and selected == 'schedulefree_plus':
            raise ValueError('Teacher schedules support constant, linear and wsd; ScheduleFree+ requires the model objective and iterate views')
        if selected == 'schedulefree_plus':
            settings = validate_schedulefree_options({**sf_defaults, **local_options})
        else:
            inherited = global_options if selected == kind and role != 'teacher' else {}
            if role == 'teacher' and selected in ('linear', 'wsd') and 'total_steps' not in local_options:
                raise ValueError('Teacher linear/wsd schedules require explicit options.total_steps in teacher optimizer updates')
            settings = validate_lr_schedule_options(selected, {**inherited, **local_options}, total_steps)
        resolved[role] = {'schedule': selected, 'options': settings}
    if sf_options and kind != 'schedulefree_plus' and not any(s['schedule'] == 'schedulefree_plus' for s in resolved.values()):
        raise ValueError('--schedulefree-options requires at least one ScheduleFree+ component')
    return resolved


class ConstantLRSchedule(LRSchedule):
    def factor(self, update):
        return 1.


class TeacherLRSchedule(LRSchedule):
    """A teacher clock advances only when its AdamW actually receives gradients.

    Hooks cover both joint training through HybridOptimizer and the separate
    bilevel hyperoptimizer, without modifying teacher objective calculations.
    """
    def __init__(self, optimizer, kind, options):
        super().__init__([optimizer], kind, options)
        self._pending_update = False
        self._hooks = (optimizer.register_step_pre_hook(self._before_step),
                       optimizer.register_step_post_hook(self._after_step))

    def factor(self, update):
        return 1. if self.kind == 'constant' else super().factor(update)

    def _before_step(self, optimizer, args, kwargs):
        self._pending_update = any(p.grad is not None for g in optimizer.param_groups for p in g['params'])
        if self._pending_update:
            factor = self.factor(self.k + 1)
            for group, rate in zip(self.param_groups, self.base_lrs):
                group['lr'] = rate * factor

    def _after_step(self, optimizer, args, kwargs):
        if self._pending_update:
            self.k += 1
        self._pending_update = False

    def step(self, function_value=None):
        raise RuntimeError('The teacher schedule advances through the teacher optimizer')


class ComponentLRSchedules:
    kind = 'components'

    def __init__(self, policies, roles):
        self.policies = policies
        self.roles = roles
        self.k = 0
        self.optimizers = [o for p in policies.values() if not isinstance(p, TeacherLRSchedule) for o in p.optimizers]

    @property
    def schedulefree_policies(self):
        return [p for p in self.policies.values() if isinstance(p, ScheduleFreePlus)]

    @property
    def options(self):
        return {name: dict(schedule=p.kind, options=copy.deepcopy(p.options), components=self.roles[name])
                for name, p in self.policies.items()}

    @property
    def base_lrs(self):
        return [lr for p in self.policies.values() for lr in p.base_lrs]

    def signature(self):
        return {name: dict(schedule=p.kind, components=self.roles[name],
                           groups=[g.get('group_name') for g in p.param_groups],
                           teacher_clock=isinstance(p, TeacherLRSchedule))
                for name, p in self.policies.items()}

    def step(self, function_value=None):
        for policy in self.policies.values():
            if not isinstance(policy, TeacherLRSchedule):
                if isinstance(policy, ScheduleFreePlus) and not any(
                        p.grad is not None for g in policy.param_groups for p in g['params']):
                    continue
                policy.step(function_value)
        self.k += 1

    def state_dict(self):
        return dict(version=1, kind=self.kind, signature=self.signature(), k=self.k,
                    policies={name: p.state_dict() for name, p in self.policies.items()})

    def validate_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('version') != 1 or state.get('kind') != self.kind
                or state.get('signature') != self.signature()
                or not isinstance(state.get('policies'), dict) or set(state['policies']) != set(self.policies)):
            raise ValueError('Component schedule assignments differ; use --reset-optimizer-on-resume')
        if type(state.get('k')) is not int or state['k'] < 0:
            raise ValueError('Invalid component schedule update counter')
        for name, policy in self.policies.items():
            saved = state['policies'][name]
            policy.validate_state_dict(saved)
            if isinstance(policy, ScheduleFreePlus) and saved['k'] > state['k']:
                raise ValueError('Invalid ScheduleFree+ component update counter')
            if not isinstance(policy, (TeacherLRSchedule, ScheduleFreePlus)) and saved['k'] != state['k']:
                raise ValueError('Inconsistent component schedule update counters')

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        for name, policy in self.policies.items():
            policy.load_state_dict(state['policies'][name])
        self.k = state['k']

    def saved_policy_for_optimizer(self, optimizer, state):
        for name, policy in self.policies.items():
            if optimizer in policy.optimizers:
                return policy, state['policies'][name]
        return None, None

    def reset_horizons(self, resolved):
        for name, policy in self.policies.items():
            if isinstance(policy, LRSchedule) and not isinstance(policy, TeacherLRSchedule):
                role = self.roles[name][0]
                policy.options = copy.deepcopy(resolved['backbone_matrix' if role == 'backbone' else role]['options'])

    def logging_metrics(self):
        metrics = {}
        for name, policy in self.policies.items():
            for role in self.roles[name]:
                metrics[f'schedule/{role}/completed_updates'] = float(policy.k)
                if isinstance(policy, ScheduleFreePlus):
                    metrics.update({f'schedulefree/{role}/{key}': float(value) for key, value in policy.metrics.items()})
        return metrics


def _build_component_optimizer(model, optimizer_name, backbone_lr, router_lr,
        weight_decay, muon_momentum, muon_ns_steps, recursive_residual_lr,
        zero_stage, schedulefree_options, lr_schedule, lr_schedule_options,
        adam_betas, adam_eps, optimizer_groups, adamc_weight_decay,
        lr_schedule_groups, total_steps, zero_bucket_size):
    resolved = resolve_component_schedules(lr_schedule, lr_schedule_options,
                                          schedulefree_options, lr_schedule_groups, total_steps)
    has_sf = any(s['schedule'] == 'schedulefree_plus' for s in resolved.values())
    if has_sf and zero_stage not in (0, 1):
        raise ValueError('Any ScheduleFree+ component requires native ZeRO stages 0/1')
    if zero_stage not in (0, 1):
        raise ValueError('Component schedules support native stages 0/1 only')
    if zero_stage and (not dist.is_initialized() or dist.get_world_size() < 2):
        raise ValueError('Native ZeRO stage 1 requires at least two workers')
    validate_adam_options(resolve_adam_defaults(adam_betas, weight_decay, lr_schedule)[0], adam_eps)
    split = resolved['backbone_matrix'] != resolved['backbone_other']
    groups = make_parameter_groups(model, optimizer_name, backbone_lr, router_lr,
        .1 if weight_decay is None else weight_decay, recursive_lr=recursive_residual_lr,
        overrides=optimizer_groups, adamc_weight_decay=adamc_weight_decay,
        muon_momentum=muon_momentum, muon_ns_steps=muon_ns_steps, split_backbone=split)
    buckets = {}
    for group in groups:
        role = group['role']
        spec = resolved['backbone_matrix' if role == 'backbone' else role]
        kind = spec['schedule']
        betas, decay = resolve_adam_defaults(adam_betas, weight_decay, kind)
        group['betas'] = betas
        if role == 'recursive_residual':
            group['weight_decay'] = 0.
        elif group['algorithm'] == 'adamc' and adamc_weight_decay is not None:
            group['weight_decay'] = adamc_weight_decay
        else:
            group['weight_decay'] = decay
        # Matching SF settings share the paper's Polyak statistic. Different
        # settings define separate blockwise policies; no ordinary parameters
        # enter those norms or averaged iterate buffers.
        key = ('sf', json.dumps(spec['options'], sort_keys=True)) if kind == 'schedulefree_plus' else ('role', role)
        if key not in buckets:
            buckets[key] = dict(spec=spec, groups=[], roles=[])
        bucket = buckets[key]
        bucket['groups'].append(group)
        if role not in bucket['roles']:
            bucket['roles'].append(role)
    policies, roles, opts = {}, {}, []
    for index, bucket in enumerate(buckets.values()):
        spec, owned = bucket['spec'], bucket['groups']
        kind = spec['schedule']
        name = 'policy_' + str(index)
        if kind == 'schedulefree_plus':
            policy = ScheduleFreePlus(owned, backbone_lr, spec['options'], owned[0]['betas'], adam_eps,
                                      zero_stage=zero_stage, zero_bucket_size=zero_bucket_size)
        else:
            ordinary = []
            for group in owned:
                algorithm = group['algorithm']
                factory = {'adamw': torch.optim.AdamW, 'adamc': AdamC}.get(algorithm)
                if algorithm == 'muon':
                    factory = torch.optim.Muon
                    native_options = dict(momentum=muon_momentum, ns_steps=muon_ns_steps, adjust_lr_fn='match_rms_adamw')
                else:
                    native_options = dict(betas=group['betas'], eps=adam_eps)
                native_options.update(lr=group['lr'], weight_decay=group['weight_decay'])
                if zero_stage:
                    from torch.distributed.optim import ZeroRedundancyOptimizer
                    opt = ZeroRedundancyOptimizer([group], optimizer_class=factory, overlap_with_ddp=False, **native_options)
                else:
                    opt = factory([group], **native_options)
                ordinary.append(opt)
            factory = ConstantLRSchedule if kind == 'constant' else LRSchedule
            policy = factory(ordinary, kind, spec['options'])
        policies[name], roles[name] = policy, bucket['roles']
        opts.extend(policy.optimizers)
    teacher_params = list(model.teacher_parameters()) if hasattr(model, 'teacher_parameters') else []
    if teacher_params and model.teacher_cost.named_hyperparameters():
        cfg = model.depth_config
        names = {id(p): n for n, p in model.named_parameters()}
        teacher_groups = [dict(params=[param], lr=model.teacher_cost.hyperparameter_lr(name),
            weight_decay=0., group_name=f'teacher_{name}_adamw', param_names=[names[id(param)]])
            for name, param in model.teacher_cost.named_hyperparameters()]
        optimizer = torch.optim.AdamW(teacher_groups, lr=cfg.teacher_lr, weight_decay=0.)
        model._teacher_optimizer = optimizer
        opts.append(optimizer)
        if 'teacher' in lr_schedule_groups:
            spec = resolved['teacher']
            policies['teacher'] = TeacherLRSchedule(optimizer, spec['schedule'], spec['options'])
            roles['teacher'] = ['teacher']
    return HybridOptimizer(opts, ComponentLRSchedules(policies, roles))


def _optimizer_checkpoint_class(optimizer) -> str:
    """Stable algorithm IDs preserve checkpoint signatures after source moves."""
    cls = type(getattr(optimizer, "optim", optimizer))
    identifiers = {
        AdamC: "adamc.AdamC",
        AdamCScheduleFreePlusPaper: "depth_cli.AdamCScheduleFreePlusPaper",
        ComposedScheduleFreePlus: "depth_cli.ComposedScheduleFreePlus",
    }
    return identifiers.get(cls, cls.__module__ + "." + cls.__qualname__)


class HybridOptimizer:
    def __init__(self, opts: Sequence[torch.optim.Optimizer], lr_schedule=None):
        self.opts = list(opts)
        self.lr_schedule = lr_schedule

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.opts:
            optimizer.zero_grad(set_to_none=set_to_none)

    @property
    def schedulefree_policies(self):
        if isinstance(self.lr_schedule, ScheduleFreePlus):
            return [self.lr_schedule]
        if isinstance(self.lr_schedule, ComponentLRSchedules):
            return self.lr_schedule.schedulefree_policies
        return []

    @property
    def uses_schedulefree(self) -> bool:
        return bool(self.schedulefree_policies)

    @property
    def requires_collective_parameter_view(self) -> bool:
        return any(p.optimizer.zero_stage == 1 for p in self.schedulefree_policies)

    @property
    def parameter_view(self):
        return ('component_schedulefree_x' if isinstance(self.lr_schedule, ComponentLRSchedules)
                else 'schedulefree_averaged_x')

    def train(self) -> None:
        for policy in self.schedulefree_policies:
            policy.train()

    @contextmanager
    def checkpoint_parameters(self):
        views = [(policy, policy.train_mode) for policy in self.schedulefree_policies]
        try:
            for policy, _ in views:
                policy.eval()
            yield
        finally:
            for policy, training in views:
                if training:
                    policy.train()

    def step(self, function_value=None) -> None:
        scheduled = set()
        if self.lr_schedule is not None:
            self.lr_schedule.step(function_value)
            scheduled = {id(o) for o in self.lr_schedule.optimizers}
        for o in self.opts:
            if id(o) not in scheduled:
                o.step()

    def consolidate_state_dict(self, to: int = 0) -> None:
        # All ranks must participate, even though only rank 0 writes the file.
        for optimizer in self.opts:
            consolidate = getattr(optimizer, "consolidate_state_dict", None)
            if consolidate is not None:
                consolidate(to=to)

    def clear_consolidated_state(self) -> None:
        for optimizer in self.opts:
            clear = getattr(optimizer, 'clear_consolidated_state', None)
            if clear is not None:
                clear()

    def state_dict(self) -> Dict[str, Any]:
        state = {str(i): o.state_dict() for i, o in enumerate(self.opts)}
        state["_metadata"] = {"version": 1, "signature": self.signature()}
        if self.lr_schedule is not None:
            state["_lr_schedule"] = self.lr_schedule.state_dict()
        return state

    def signature(self) -> List[Dict[str, Any]]:
        # ZeRO-1 wraps the same algorithms; record their underlying types and
        # full public parameter groups, not rank-local optimizer shards.
        return [{"class": _optimizer_checkpoint_class(o),
                 "groups": [{"name": g.get("group_name"),
                             "param_names": g.get("param_names"),
                             "shapes": [list(p.shape) for p in g["params"]]}
                            for g in o.param_groups]}
                for o in self.opts]

    def validate_state_dict(self, state: Dict[str, Any]) -> None:
        message = ("Checkpoint optimizer, LR schedule or parameter groups differ; "
                   "use --reset-optimizer-on-resume with the desired --optimizer "
                   "and --lr-schedule to start fresh optimizer/schedule state.")
        expected_keys = {str(i) for i in range(len(self.opts))}
        if not isinstance(state, dict) or set(state) - {"_metadata", "_lr_schedule"} != expected_keys:
            raise ValueError(message)
        if (self.lr_schedule is None) != ("_lr_schedule" not in state):
            raise ValueError(message)
        if self.lr_schedule is not None:
            self.lr_schedule.validate_state_dict(state["_lr_schedule"])
        metadata = state.get("_metadata")
        if (not isinstance(metadata, dict) or metadata.get("version") != 1
                or metadata.get("signature") != self.signature()):
            raise ValueError(message)
        # Validate every component BEFORE loading any component.
        for i, o in enumerate(self.opts):
            saved = state[str(i)]
            groups = saved.get("param_groups", [])
            if len(groups) != len(o.param_groups):
                raise ValueError(message)
            for old, new in zip(groups, o.param_groups):
                if (old.get("group_name") != new.get("group_name")
                        or len(old.get("params", [])) != len(new["params"])
                        # PyTorch may inject this runtime-only default on load;
                        # custom optimizer groups need not serialize it.
                        or not (set(getattr(o, "optim", o).defaults) - {"differentiable"}).issubset(old)
                        or "param_names" not in old or old["param_names"] != new.get("param_names")):
                    raise ValueError(message)
                policy = self.lr_schedule
                policy_state = state.get("_lr_schedule")
                if isinstance(policy, ComponentLRSchedules):
                    policy, policy_state = policy.saved_policy_for_optimizer(o, policy_state)
                scheduled = isinstance(policy, ScheduleFreePlus) and o in policy.optimizers
                if scheduled:
                    precision = policy_state['options']['state_precision']
                    if old.get('state_precision') != precision:
                        raise ValueError("Inconsistent saved ScheduleFree+ state precision")
                    if (old.get("algorithm") != new.get("algorithm")
                            or old.get("k") != policy_state["k"]
                            or old.get("train_mode") != policy_state["train_mode"]):
                        raise ValueError("Inconsistent ScheduleFree+ group algorithm/counter/mode")
                    cap_ratio = policy_state['options']['max_lr_ratio']
                    index = next(j for j, g in enumerate(o.param_groups) if g is new)
                    expected_cap = policy_state['base_lrs'][index] * cap_ratio if cap_ratio is not None else None
                    if old.get('max_lr') != expected_cap:
                        raise ValueError('Inconsistent saved ScheduleFree+ LR ceiling')
                    for name in ("lr", "lr_max", "weight_sum", "grad_l1_ema"):
                        if not math.isfinite(old[name]) or old[name] < 0:
                            raise ValueError("Invalid ScheduleFree+ group state")
                for key, parameter in zip(old["params"], new["params"]):
                    parameter_state = saved.get("state", {}).get(key, {})
                    if scheduled and parameter_state:
                        required = {"x", "y", "z"} | ({"momentum_buffer"} if old["algorithm"] == "muon"
                                                     else {"exp_avg", "exp_avg_sq"})
                        if not required.issubset(parameter_state):
                            raise ValueError("Incomplete ScheduleFree+ parameter state")
                    for name, value in parameter_state.items():
                        if name in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "x", "y", "z"}:
                            if not torch.is_tensor(value) or value.shape != parameter.shape:
                                raise ValueError(message)
                            if scheduled:
                                if value.dtype != policy._dtype(parameter, precision):
                                    raise ValueError("ScheduleFree+ state must retain the saved master precision")

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.validate_state_dict(state)
        # Restore policy metadata before loading optimizer state.
        if self.lr_schedule is not None:
            self.lr_schedule.load_state_dict(state["_lr_schedule"])
        for i, o in enumerate(self.opts):
            o.load_state_dict(state[str(i)])
        self.train()  # Checkpoints expose averaged x; resume restores stored y.

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for o in self.opts:
            groups.extend(o.param_groups)
        return groups


def _stable_gradient_norm(named_parameters):
    """Scale before reducing squares; BF16/FP32 norms must not overflow first.

    Returns a Python-double norm and offending names. Only two scalar values per
    tensor cross to the host, in a single batch for each device/dtype pair.
    """
    batches = {}
    for name, parameter in named_parameters:
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        if gradient.is_sparse:
            raise ValueError('Native gradient checks require dense gradients')
        dtype = torch.float64 if gradient.dtype == torch.float64 else torch.float32
        gradient = gradient.to(dtype=dtype)
        if not gradient.numel():
            continue
        scale = gradient.abs().amax()
        divisor = torch.where(torch.isfinite(scale) & (scale > 0), scale, torch.ones_like(scale))
        unit_norm = torch.linalg.vector_norm(gradient / divisor)
        batches.setdefault((gradient.device, dtype), []).append((name, torch.stack((scale, unit_norm))))
    norms, bad = [], []
    for entries in batches.values():
        values = torch.stack([value for _, value in entries]).cpu().tolist()
        for (name, _), (scale, unit_norm) in zip(entries, values):
            norm = scale * unit_norm
            if not math.isfinite(norm):
                bad.append(name)
            else:
                norms.append(norm)
    return math.hypot(*norms), bad


@torch.no_grad()
def prepare_schedulefree_gradients(model, optimizer, max_grad_norm):
    """Check all gradients, then clip only parameters outside ScheduleFree+.

    Algorithm 1 uses the objective's raw averaged gradient in its denominator,
    correction and moments. Clipping it while retaining F can amplify Polyak
    rates. Teachers and ordinary-schedule components retain norm clipping.
    """
    named = list(model.named_parameters())
    norm, bad = _stable_gradient_norm(named)
    finite = not bad and math.isfinite(norm)
    if dist.is_initialized() and dist.get_world_size() > 1:
        flag = torch.tensor(int(finite), device=named[0][1].device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        finite = bool(flag.item())
    if not finite:
        examples = ', '.join(bad[:8]) if bad else 'another rank or the aggregate norm'
        raise FloatingPointError('Non-finite gradients detected before any optimizer update: '
                                 + examples + '. Do not disable finite checks; inspect the last '
                                 'effective_lr/lr_uncapped records and restart from a finite checkpoint.')
    sf_ids = {id(p) for policy in optimizer.schedulefree_policies
              for group in policy.param_groups for p in group['params']}
    ordinary = [(name, p) for name, p in named if id(p) not in sf_ids]
    ordinary_norm, _ = _stable_gradient_norm(ordinary)
    factor = min(1., max_grad_norm / (ordinary_norm + 1e-6)) if max_grad_norm > 0 else 1.
    if factor < 1.:
        for _, parameter in ordinary:
            if parameter.grad is not None:
                parameter.grad.mul_(factor)
    return {'train/grad_norm': norm, 'train/ordinary_grad_norm': ordinary_norm,
            'train/ordinary_clip_factor': factor,
            'train/schedulefree_gradients_unclipped': 1.}


def validate_adam_options(betas, eps):
    if (not isinstance(betas,(list,tuple)) or len(betas) != 2
            or any(isinstance(b,bool) or not isinstance(b,(int,float)) or not math.isfinite(b) or not 0 <= b < 1 for b in betas)):
        raise ValueError("--adam-betas must be a JSON array of two coefficients in [0,1)")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("--adam-eps must be finite and positive")


def build_optimizer(model: DepthCausalLM, optimizer_name: str,
                    backbone_lr: float, router_lr: float, weight_decay: Optional[float],
                    muon_momentum: float = 0.95, muon_ns_steps: int = 5,
                    recursive_residual_lr: Optional[float] = None, zero_stage: int = 0,
                    schedulefree_options: Optional[Dict[str, Any]] = None,
                    lr_schedule: str = "constant", lr_schedule_options=None,
                    adam_betas=None, adam_eps: float = 1e-8,
                    optimizer_groups=None, adamc_weight_decay=None,
                    lr_schedule_groups=None, total_steps=1,
                    zero_bucket_size=5_000_000) -> HybridOptimizer:
    if lr_schedule_groups is not None and not isinstance(lr_schedule_groups, dict):
        raise ValueError('--lr-schedule-groups must be a JSON object')
    if lr_schedule_groups:
        return _build_component_optimizer(model, optimizer_name, backbone_lr, router_lr,
            weight_decay, muon_momentum, muon_ns_steps, recursive_residual_lr,
            zero_stage, schedulefree_options, lr_schedule, lr_schedule_options,
            adam_betas, adam_eps, optimizer_groups, adamc_weight_decay,
            lr_schedule_groups, total_steps, zero_bucket_size)
    use_schedulefree = lr_schedule == "schedulefree_plus"
    if use_schedulefree and zero_stage not in (0, 1):
        raise ValueError("ScheduleFree+ supports native ZeRO stages 0/1 only")
    if not use_schedulefree and schedulefree_options:
        raise ValueError("--schedulefree-options requires --lr-schedule schedulefree_plus")
    adam_betas,weight_decay = resolve_adam_defaults(adam_betas,weight_decay,lr_schedule)
    validate_adam_options(adam_betas,adam_eps)
    if zero_stage not in (0,1):
        raise ValueError("Native optimizer construction supports stages 0/1; stages 2/3 use initialize_deepspeed")
    if zero_stage and (not dist.is_initialized() or dist.get_world_size() < 2):
        raise ValueError("ZeRO stage 1 requires at least two distributed workers")
    groups = make_parameter_groups(model,optimizer_name,backbone_lr,router_lr,weight_decay,
        recursive_lr=recursive_residual_lr,overrides=optimizer_groups,
        adamc_weight_decay=adamc_weight_decay,muon_momentum=muon_momentum,muon_ns_steps=muon_ns_steps)
    policy = None
    if use_schedulefree:
        policy = ScheduleFreePlus(groups,backbone_lr,schedulefree_options,adam_betas,adam_eps,
                                  zero_stage=zero_stage, zero_bucket_size=zero_bucket_size)
        ordinary_opts = policy.optimizers
    else:
        ordinary_opts = []
        for group in groups:
            algorithm = group['algorithm']
            factory = {'adamw':torch.optim.AdamW,'adamc':AdamC}.get(algorithm)
            if algorithm == 'muon':
                factory = torch.optim.Muon
                options = dict(momentum=muon_momentum,ns_steps=muon_ns_steps,adjust_lr_fn='match_rms_adamw')
            else:
                options = dict(betas=adam_betas,eps=adam_eps)
            options.update(lr=group['lr'],weight_decay=group['weight_decay'])
            if zero_stage:
                from torch.distributed.optim import ZeroRedundancyOptimizer
                opt = ZeroRedundancyOptimizer([group],optimizer_class=factory,overlap_with_ddp=False,**options)
            else:
                opt = factory([group],**options)
            ordinary_opts.append(opt)
        if lr_schedule in ('linear','wsd'):
            policy = LRSchedule(ordinary_opts,lr_schedule,lr_schedule_options)
        elif lr_schedule != 'constant':
            raise ValueError('Unknown --lr-schedule')
    opts = list(ordinary_opts)
    teacher_params = list(model.teacher_parameters()) if hasattr(model,'teacher_parameters') else []
    if teacher_params and model.teacher_cost.named_hyperparameters():
        cfg=model.depth_config
        names={id(p):n for n,p in model.named_parameters()}
        teacher_groups=[{'params':[param],'lr':model.teacher_cost.hyperparameter_lr(name),
            'weight_decay':0.,'group_name':f'teacher_{name}_adamw','param_names':[names[id(param)]]}
            for name,param in model.teacher_cost.named_hyperparameters()]
        teacher_optimizer=torch.optim.AdamW(teacher_groups,lr=cfg.teacher_lr,weight_decay=0.)
        model._teacher_optimizer=teacher_optimizer
        opts.append(teacher_optimizer)
    return HybridOptimizer(opts,policy)


class GradientAccumulationSchedule:
    """Update-clock accumulation; only completed windows advance this clock.

    For u completed updates, linear accumulation is
    start + (cap-start)*min(u,warmup_updates)//warmup_updates.
    The clock is independent of LR schedules and optimizer-state resets.
    Checkpoints are written at boundaries, so no partial gradients are saved.
    """
    def __init__(self, cap: int, kind: str = "constant", start: int = 1,
                 warmup_updates: int = 1000):
        for name, value in (("cap", cap), ("start", start), ("warmup_updates", warmup_updates)):
            if type(value) is not int or value < 1:
                raise ValueError(f"Gradient accumulation {name} must be a positive integer")
        if kind not in ("constant", "linear"):
            raise ValueError("Gradient accumulation schedule must be constant or linear")
        if kind == "linear" and start > cap:
            raise ValueError("Gradient accumulation start must not exceed --gradient-accumulation-steps (cap)")
        self.config = dict(kind=kind, cap=cap, start=start if kind == "linear" else cap,
                           warmup_updates=warmup_updates if kind == "linear" else 0)
        self.completed_updates = 0
        self.completed_microsteps = 0

    @classmethod
    def from_args(cls, args):
        return cls(args.gradient_accumulation_steps,
                   args.gradient_accumulation_schedule,
                   args.gradient_accumulation_start,
                   args.gradient_accumulation_warmup_updates)

    def value(self, completed_updates=None):
        u = self.completed_updates if completed_updates is None else completed_updates
        c = self.config
        if c["kind"] == "constant":
            return c["cap"]
        return c["start"] + (c["cap"] - c["start"]) * min(u, c["warmup_updates"]) // c["warmup_updates"]

    def remaining_updates(self, microsteps: int) -> int:
        """Count updates exactly, including a final short accumulation window."""
        u, count = self.completed_updates, 0
        while microsteps > 0:
            size = self.value(u)
            if size == self.config["cap"]:
                return count + (microsteps + size - 1) // size
            microsteps -= size
            u += 1
            count += 1
        return count

    def complete_window(self, actual_size: int):
        if type(actual_size) is not int or not 1 <= actual_size <= self.value():
            raise ValueError("Invalid completed gradient accumulation window")
        self.completed_microsteps += actual_size
        self.completed_updates += 1

    def state_dict(self):
        return dict(version=1, config=self.config.copy(), completed_updates=self.completed_updates,
                    completed_microsteps=self.completed_microsteps)

    def load_state_dict(self, state, checkpoint_step):
        if (not isinstance(state, dict) or state.get("version") != 1
                or state.get("config") != self.config):
            raise ValueError("Exact resume requires saved gradient accumulation state with the same schedule, start, cap and warmup updates")
        u, m = state.get("completed_updates"), state.get("completed_microsteps")
        if (type(u) is not int or type(m) is not int or not 0 <= u <= m
                or (u == 0) != (m == 0) or m != checkpoint_step):
            raise ValueError("Invalid gradient accumulation checkpoint counters")
        self.completed_updates, self.completed_microsteps = u, m


def configure_accumulation_window(model, engine, schedule, actual_size, batch_size, world_size):
    """Apply a scheduled window before its first forward/backward on every rank."""
    if schedule.config["kind"] == "constant":
        return
    model.set_accumulation_progress(completed_updates=schedule.completed_updates)
    if engine is not None:
        setter = getattr(engine, "set_train_batch_size", None)
        if not callable(setter):
            raise RuntimeError("Scheduled accumulation requires DeepSpeed.set_train_batch_size")
        setter(batch_size * world_size * actual_size)
        if engine.gradient_accumulation_steps() != actual_size:
            raise RuntimeError("DeepSpeed did not apply the scheduled accumulation window")


def validate_zero_options(args: argparse.Namespace, device_kind: str, world_size: int) -> None:
    if getattr(args, 'lr_schedule_groups', {}):
        resolved = resolve_component_schedules(args.lr_schedule, args.lr_schedule_options,
            args.schedulefree_options, args.lr_schedule_groups,
            max(1, GradientAccumulationSchedule.from_args(args).remaining_updates(args.max_steps)))
        if args.zero_stage >= 2:
            raise ValueError('Component schedule overrides support native stages 0/1 only')
        if args.zero_stage not in (0, 1) and any(s['schedule'] == 'schedulefree_plus' for s in resolved.values()):
            raise ValueError('Any ScheduleFree+ component requires native ZeRO stages 0/1')
    if not getattr(args, 'lr_schedule_groups', {}) and getattr(args,"lr_schedule","constant") == "schedulefree_plus" and args.zero_stage not in (0, 1):
        raise ValueError("ScheduleFree+ supports native ZeRO stages 0/1 only")
    if getattr(args,"lr_schedule","constant") != "constant" and args.zero_stage >= 2:
        raise ValueError("New LR schedules support native stages 0/1 only; DeepSpeed stages 2/3 require constant")
    if args.zero_stage == 3 and not MODEL_CLASSES[args.method].supports_zero3:
        raise ValueError("Comparison ports do not support ZeRO-3: conditional shared-module calls require a separate integration")
    if args.zero_stage == 1 and world_size < 2:
        raise ValueError("Native --zero-stage 1 requires at least two workers")
    if args.zero_bucket_size < 1:
        raise ValueError("--zero-bucket-size must be positive (number of elements)")
    if args.zero_stage < 2:
        if args.zero_offload_optimizer != "none" or args.zero_offload_parameters != "none":
            raise ValueError("CPU offload requires DeepSpeed --zero-stage 2 or 3")
        return
    if device_kind != "cuda":
        raise ValueError("This DeepSpeed integration requires CUDA; use native stages 0/1 for CPU or Ascend NPU")
    if args.optimizer != "adamw":
        raise ValueError("DeepSpeed stages 2/3 require --optimizer adamw; Muon/auto is supported only by native stages 0/1")
    if args.zero_offload_parameters != "none" and args.zero_stage != 3:
        raise ValueError("--zero-offload-parameters cpu requires --zero-stage 3")


def build_deepspeed_config(args: argparse.Namespace, world_size: int) -> Dict[str, Any]:
    """Use explicit numeric values: this is a custom loop, not HF Trainer."""
    validate_zero_options(args, "cuda", world_size)
    if args.zero_stage not in (2, 3):
        raise ValueError("DeepSpeed requires --zero-stage 2 or 3")
    bucket = int(args.zero_bucket_size)
    zero: Dict[str, Any] = {
        "stage": args.zero_stage,
        "contiguous_gradients": True,
        "reduce_scatter": True,
        "reduce_bucket_size": bucket,
        "allgather_bucket_size": bucket,
        # Prioritize memory; overlapping communication retains extra buffers.
        "overlap_comm": False,
        "ignore_unused_parameters": True,
    }
    if args.zero_stage == 3:
        zero.update({
            "stage3_prefetch_bucket_size": 0,
            "stage3_param_persistence_threshold": 0,
            "stage3_max_live_parameters": bucket,
            "stage3_max_reuse_distance": 0,
            "sub_group_size": bucket,
            "stage3_gather_16bit_weights_on_model_save": False,
        })
    for option, key in ((args.zero_offload_optimizer, "offload_optimizer"),
                        (args.zero_offload_parameters, "offload_param")):
        if option == "cpu":
            zero[key] = {"device": "cpu", "pin_memory": bool(args.zero_pin_memory)}
    return {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "train_batch_size": args.batch_size * args.gradient_accumulation_steps * world_size,
        "gradient_clipping": max(0.0, args.max_grad_norm),
        "bf16": {"enabled": args.dtype in ("bf16", "bfloat16")},
        "fp16": {"enabled": args.dtype in ("fp16", "float16"), "loss_scale": 0},
        "zero_optimization": zero,
        "steps_per_print": 1000000000,
        "wall_clock_breakdown": False,
    }


def build_deepspeed_param_groups(model: DepthCausalLM,
                                args: argparse.Namespace) -> List[Dict[str, Any]]:
    rezero_lr = args.router_learning_rate if args.recursive_residual_lr is None else args.recursive_residual_lr
    groups = []
    for name, params, lr, decay in (
        ("backbone_adamw", model.backbone_parameters(), args.learning_rate, args.weight_decay),
        ("router_adamw", model.router_parameters(), args.router_learning_rate, args.weight_decay),
        ("recursive_residual_rezero_adamw", model.recursive_residual_parameters(), rezero_lr, 0.0),
    ):
        params = [p for p in params if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": decay, "group_name": name})
    return groups


def initialize_deepspeed(loss_adapter: nn.Module, args: argparse.Namespace,
                         world_size: int) -> Tuple[Any, Dict[str, Any], List[Dict[str, Any]]]:
    try:
        import deepspeed
        from deepspeed.utils import set_z3_leaf_modules
    except ImportError as exc:
        raise RuntimeError("Install a current CUDA-compatible DeepSpeed build (pip install deepspeed ninja)") from exc
    config = build_deepspeed_config(args, world_size)
    deepspeed.init_distributed(dist_backend="nccl", dist_init_required=False)
    model = loss_adapter.model
    groups = build_deepspeed_param_groups(model, args)
    # Record original sizes before ZeRO replaces parameters with placeholders
    # and optimizer groups with flat shards.
    group_info = [{k: v for k, v in group.items() if k != "params"} |
                  {"num_parameters": sum(p.numel() for p in group["params"])} for group in groups]
    for module in model.modules():
        if isinstance(module, TBoltDecoderLayer):
            module.deepspeed_managed = True
    # Loading and wrapping happen on CPU. Partition before engine initialization
    # so stage 3 never calls .to(cuda) on the complete unpartitioned model.
    # The generic HF loader requires full-model host RAM on every rank.
    loss_adapter.to(dtype=parse_dtype(args.dtype))
    if args.zero_stage == 3:
        set_z3_leaf_modules(loss_adapter, [TBoltDecoderLayer])
        deepspeed.zero.Init(module=loss_adapter, config_dict_or_path=config,
                            dtype=parse_dtype(args.dtype))
        # Init(module=...) partitions parameters of an already-created CPU
        # model. Move only buffers, which are not managed by ZeRO partitioning.
        for module in loss_adapter.modules():
            for name, buffer in module.named_buffers(recurse=False):
                module._buffers[name] = buffer.to(torch.device("cuda", torch.cuda.current_device()))

    def optimizer_factory(parameters: Any) -> Any:
        if args.zero_offload_optimizer == "cpu":
            from deepspeed.ops.adam import DeepSpeedCPUAdam
            return DeepSpeedCPUAdam(parameters, lr=args.learning_rate,
                                    weight_decay=args.weight_decay, adamw_mode=True)
        return torch.optim.AdamW(parameters, lr=args.learning_rate,
                                 weight_decay=args.weight_decay, foreach=False)

    engine, _, _, _ = deepspeed.initialize(
        model=loss_adapter, model_parameters=groups, optimizer=optimizer_factory,
        config=copy.deepcopy(config), dist_init_required=False,
    )
    if not callable(getattr(engine, "set_gradient_accumulation_boundary", None)):
        raise RuntimeError("DeepSpeed must provide set_gradient_accumulation_boundary; install a compatible current release")
    if (getattr(args, "gradient_accumulation_schedule", "constant") != "constant"
            and not callable(getattr(engine, "set_train_batch_size", None))):
        raise RuntimeError("Scheduled accumulation requires DeepSpeed.set_train_batch_size")
    engine._optimizer_groups = group_info
    return engine, config, group_info


def deepspeed_backward_step(engine: Any, averaged_loss: torch.Tensor,
                            update_now: bool) -> Optional[float]:
    """An explicit boundary supports resumed and final partial windows."""
    engine.set_gradient_accumulation_boundary(update_now)
    engine.backward(averaged_loss, scale_wrt_gas=False)
    engine.step()  # Called every microbatch; DeepSpeed owns clipping/zeroing.
    if update_now:
        norm = engine.get_global_grad_norm()
        return float(norm) if norm is not None else float("nan")
    return None


def capture_rank_rng_state(device: torch.device) -> Dict[str, Any]:
    state = {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
             "device_type": device.type}
    if device.type in ("cuda", "npu"):
        state["accelerator"] = getattr(torch, device.type).get_rng_state(device).cpu()
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        state["numpy"] = np.random.get_state()
    return state


def restore_rank_rng_state(state: Dict[str, Any], device: torch.device) -> None:
    if state["device_type"] != device.type:
        raise ValueError("Exact RNG resume requires the same device type")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type in ("cuda", "npu"):
        getattr(torch, device.type).set_rng_state(state["accelerator"].cpu(), device)
    if "numpy" in state:
        import numpy as np
        np.random.set_state(state["numpy"])


def collect_training_data_state(dataset: MixedPackedPretrainingDataset,
                                batch_size: int, gradient_accumulation_steps: int,
                                device: torch.device) -> Dict[str, Any]:
    """Collect consumed-row cursors; shard downloads never advance these positions."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if dataset.rank != rank or dataset.world_size != world_size:
        raise ValueError("Dataset rank topology does not match the process group")
    local = {"rank": rank, "dataset": dataset.state_dict(), "rng": capture_rank_rng_state(device)}
    ranks = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(ranks, local)
    else:
        ranks[0] = local
    return {"version": 1, "world_size": world_size, "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "device_type": device.type, "ranks": ranks}


def restore_training_data_state(state: Optional[Dict[str, Any]],
                                dataset: MixedPackedPretrainingDataset,
                                batch_size: int, gradient_accumulation_steps: int,
                                device: torch.device) -> Optional[Dict[str, Any]]:
    """Restore the rank's data now; return model RNG to restore after startup."""
    if state is None:
        raise ValueError("Checkpoint requires per-rank data/RNG state for exact resume")
    expected = {"version": 1, "world_size": dataset.world_size, "batch_size": batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps, "device_type": device.type}
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError("Exact resume requires the same world size, per-rank batch size, "
                         "gradient accumulation and device type, and a supported data-state version")
    ranks = state.get("ranks", [])
    if len(ranks) != dataset.world_size or [r.get("rank") for r in ranks] != list(range(dataset.world_size)):
        raise ValueError("Checkpoint is missing or has misordered per-rank data states")
    local = ranks[dataset.rank]
    if not local.get("rng") or local["rng"].get("device_type") != device.type:
        raise ValueError("Missing or incompatible per-rank RNG state")
    dataset.load_state_dict(local["dataset"])
    return local["rng"]


def log_data_resume_state(logger, dataset: MixedPackedPretrainingDataset,
                          step: int, stream: str = "train") -> None:
    """Expose restored cursors without opening/advancing any source iterator."""
    stage = getattr(dataset, "plan_metadata", None)
    stage_label = f" stage={stage['stage_name']}" if stage else ""
    logger.log(f"data_resume stream={stream} rank={dataset.rank}{stage_label} "
               f"samples_emitted={dataset._samples_emitted} sources={len(dataset.specs)}", step)
    if isinstance(dataset, StreamingEpochDataset):
        logger.log(f"data_resume stream={stream} streaming_epochs={dataset.epochs} "
                   f"batches_in_epoch={dataset._batches_in_epoch} "
                   f"pending_lookahead_sequences={len(dataset._pending_batch)}", step)
    for index, (spec, cursor) in enumerate(zip(dataset.specs, dataset._source_states)):
        unit = "blocks_consumed" if spec.token_file else "raw_rows_consumed"
        logger.log(f"data_resume stream={stream} rank={dataset.rank} source={index} "
                   f"repo={spec.repo} epoch={cursor['epoch']} "
                   f"{unit}={cursor['rows_consumed']} buffered_tokens={len(cursor['buffer'])}", step)


def validate_teacher_checkpoint(checkpoint: Dict[str, Any], model: DepthCausalLM) -> None:
    """Require equation identity, source hash and normalization for every teacher."""
    if not hasattr(model, "teacher_cost"):
        return
    current = model.teacher_cost.provenance()
    if "teacher_equation" not in checkpoint:
        raise ValueError("Teacher checkpoint is missing required teacher_equation provenance")
    saved = checkpoint["teacher_equation"]
    if saved != current:
        fields = [key for key in current if not isinstance(saved, dict) or saved.get(key) != current[key]]
        raise ValueError("Teacher checkpoint provenance mismatch: "
                         + ", ".join(fields or ["metadata fields"])
                         + "; restore the saved teacher source and normalization settings")


def save_deepspeed_checkpoint(path: str, model: DepthCausalLM,
                              engine: Any, step: int, extra: Dict[str, Any],
                              config: Dict[str, Any], export_model: bool = False,
                              training_state: Optional[Dict[str, Any]] = None) -> None:
    """All ranks save shards; rank 0 publishes a marker only after completion."""
    target = Path(path)
    directory = target.parent / "deepspeed_checkpoints"
    tag = f"{'final' if export_model else 'step'}-{step}"
    state = {"step": step, "model_config": asdict(model.depth_config), "extra": extra,
             "deepspeed": {"directory": directory.name, "tag": tag,
                           "config": config, "world_size": dist.get_world_size(),
                           "optimizer_groups": engine._optimizer_groups}}
    if hasattr(model, "teacher_cost"):
        state["teacher_equation"] = model.teacher_cost.provenance()
    if training_state is not None:
        state["training_state"] = training_state
    # Never put save_checkpoint behind a rank-0 guard: every optimizer shard
    # must be written, on storage shared by all ranks/nodes.
    engine.save_checkpoint(str(directory), tag=tag, client_state=state, save_latest=False)
    dist.barrier()
    error = [None]
    if dist.get_rank() == 0:
        temp = target.with_name(target.name + ".tmp")
        try:
            if export_model:
                # If CPU export fails, shell AUTO_RESUME can retry just export
                # without repeating the finished optimizer updates.
                resume_target = target.parent / f"checkpoint-{step}.pt"
                resume_temp = resume_target.with_name(resume_target.name + ".tmp")
                torch.save(state, resume_temp)
                os.replace(resume_temp, resume_target)
                from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
                weights = get_fp32_state_dict_from_zero_checkpoint(str(directory), tag=tag)
                if not weights or any(not key.startswith("model.") for key in weights):
                    raise RuntimeError("Unexpected DeepSpeed checkpoint parameter names")
                # Strip only the loss-adapter prefix, preserving tied aliases.
                state["model"] = {key[len("model."):]: value for key, value in weights.items()}
            torch.save(state, temp)
            os.replace(temp, target)
        except Exception as exc:
            temp.unlink(missing_ok=True)
            error[0] = f"Could not publish DeepSpeed checkpoint {path}: {exc}"
    # Propagate rank-0 export errors so other ranks do not start the next forward.
    dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])


def load_deepspeed_checkpoint(path: str, model: DepthCausalLM,
                              engine: Any, config: Dict[str, Any],
                              base_model: str,
                              training_state_out: Optional[Dict[str, Any]] = None) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    metadata = checkpoint.get("deepspeed") if isinstance(checkpoint, dict) else None
    if not metadata:
        raise ValueError("DeepSpeed resume requires a DeepSpeed checkpoint-<step>.pt or final.pt; native optimizer checkpoints cannot be resumed here")
    validate_teacher_checkpoint(checkpoint, model)
    checkpoint.pop("model", None)  # final.pt also carries portable CPU weights.
    if (metadata["world_size"] != dist.get_world_size() or metadata["config"] != config
            or metadata.get("optimizer_groups") != engine._optimizer_groups
            or asdict(read_model_config(checkpoint)) != asdict(model.depth_config)
            or checkpoint["extra"].get("base_model") != base_model
            or checkpoint["extra"].get("model_layer_path") != model.model_layer_path):
        raise ValueError("DeepSpeed resume requires the same world size, ZeRO/offload/batch/precision configuration, optimizer groups/rates, base model, decoder path and method settings")
    directory = Path(path).resolve().parent / metadata["directory"]
    if not (directory / metadata["tag"]).is_dir():
        raise FileNotFoundError(f"Missing DeepSpeed shards: {directory / metadata['tag']}; copy the checkpoint directory together with the .pt file")
    loaded, state = engine.load_checkpoint(str(directory), tag=metadata["tag"],
                                           load_module_strict=True,
                                           load_optimizer_states=True,
                                           load_lr_scheduler_states=True)
    if loaded is None or not state or state.get("step") != checkpoint["step"]:
        raise RuntimeError(f"DeepSpeed did not restore the requested checkpoint: {path}")
    step = int(state["step"])
    if step < 0:
        raise ValueError("Invalid negative checkpoint step")
    if training_state_out is not None:
        training_state_out["training_state"] = state.get("training_state")
        training_state_out["comparison_totals"] = (state.get("extra") or {}).get("comparison_totals", {})
    return step


def save_checkpoint(path: str, model: DepthCausalLM,
                    optimizer: HybridOptimizer, step: int,
                    extra: Optional[Dict[str, Any]] = None, *,
                    training_state: Optional[Dict[str, Any]] = None,
                    parameter_view_ready: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if getattr(optimizer, 'requires_collective_parameter_view', False) and not parameter_view_ready:
        raise ValueError('ScheduleFree+ ZeRO-1 saves require save_training_checkpoint on every rank')
    view = (optimizer.checkpoint_parameters() if not parameter_view_ready
            and hasattr(optimizer, 'checkpoint_parameters') else nullcontext())
    with view:
        state = {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "model_config": asdict(model.depth_config), "extra": extra or {}}
        if hasattr(model, "teacher_cost"):
            state["teacher_equation"] = model.teacher_cost.provenance()
        if getattr(optimizer, "uses_schedulefree", False):
            state["parameter_view"] = optimizer.parameter_view
        if training_state is not None:
            state["training_state"] = training_state
        temporary = target.with_name(target.name + ".tmp")
        try:
            torch.save(state, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def save_training_checkpoint(path: str, model: DepthCausalLM,
                             optimizer: HybridOptimizer, step: int,
                             extra: Optional[Dict[str, Any]] = None, *,
                             deepspeed_engine: Any = None,
                             deepspeed_config: Optional[Dict[str, Any]] = None,
                             export_model: bool = False,
                             dataset: Optional[MixedPackedPretrainingDataset] = None,
                             batch_size: int = 1, gradient_accumulation_steps: int = 1,
                             device: Optional[torch.device] = None,
                             accumulation_schedule: Optional[GradientAccumulationSchedule] = None) -> None:
    """Collective checkpoint save, dispatching to the selected training engine."""
    training_state = None
    if dataset is not None:
        if device is None:
            raise ValueError("Saving rank RNG state requires a device")
        training_state = collect_training_data_state(dataset, batch_size, gradient_accumulation_steps, device)
        if getattr(dataset, 'plan_metadata', None) is not None:
            training_state['training_plan'] = copy.deepcopy(dataset.plan_metadata)
            extra = {**(extra or {}), 'training_plan': copy.deepcopy(dataset.plan_metadata)}
        if accumulation_schedule is not None:
            if accumulation_schedule.completed_microsteps != step:
                raise ValueError("Checkpoint must be saved at a completed accumulation boundary")
            training_state["accumulation_schedule"] = accumulation_schedule.state_dict()
        if getattr(model, "teacher_runtime", None) is not None:
            training_state["teacher"] = model.teacher_runtime.state_dict()
        if getattr(model, "teacher_gain_runtime", None) is not None:
            training_state["teacher_gain"] = model.teacher_gain_runtime.state_dict()
    try:
        if deepspeed_engine is not None:
            if deepspeed_config is None:
                raise ValueError("DeepSpeed checkpointing requires the engine configuration")
            save_deepspeed_checkpoint(path, model, deepspeed_engine, step, extra or {},
                                      deepspeed_config, export_model=export_model,
                                      training_state=training_state)
            return
        # All ranks enter/leave x together. Consolidate AFTER the view switch
        # so checkpoint policy modes and group modes agree.
        with optimizer.checkpoint_parameters():
            optimizer.consolidate_state_dict(to=0)
            error = [None]
            if not dist.is_initialized() or dist.get_rank() == 0:
                try:
                    save_checkpoint(path, model, optimizer, step, extra, training_state=training_state,
                                    parameter_view_ready=True)
                except Exception as exc:
                    error[0] = f"Could not publish checkpoint {path}: {exc}"
            if dist.is_initialized():
                dist.broadcast_object_list(error, src=0)
            optimizer.clear_consolidated_state()
        if error[0]:
            raise RuntimeError(error[0])
    finally:
        if training_state is not None:
            # Checkpoint/export hooks must not advance the live RNG beyond the
            # state that a resumed process will restore.
            rank = dataset.rank
            restore_rank_rng_state(training_state["ranks"][rank]["rng"], device)


def load_training_checkpoint(
    path: str,
    model: DepthCausalLM,
    optimizer: HybridOptimizer,
    training_state_out: Optional[Dict[str, Any]] = None,
    *, reset_optimizer: bool = False,
) -> int:
    """Restore training state, optionally keeping a freshly built optimizer.

    reset_optimizer keeps the caller's new algorithm/hyperparameters and never
    loads old moments. Model, global step, data/RNG and totals still resume.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid training checkpoint: {path}")
    if "deepspeed" in checkpoint:
        raise ValueError("Resume this checkpoint with the original DeepSpeed --zero-stage 2/3 and offload settings")
    step = checkpoint.get("step")
    if type(step) is not int or step < 0:
        raise ValueError(f"Checkpoint {path} must contain an explicit nonnegative integer step")
    if "model" not in checkpoint or (not reset_optimizer and "optimizer" not in checkpoint):
        raise ValueError(
            f"Checkpoint {path} does not contain both model and optimizer state"
        )

    validate_teacher_checkpoint(checkpoint, model)
    saved_config = asdict(read_model_config(checkpoint))
    current_config = asdict(model.depth_config)
    # Like backbone/router optimizer rates, teacher rates may change on reset;
    # ordinary resume restores their saved optimizer group settings.
    rate_fields = {"teacher_lr", "teacher_parameter_lrs", "teacher_gain_lr"}
    if {k:v for k,v in saved_config.items() if k not in rate_fields} != {k:v for k,v in current_config.items() if k not in rate_fields}:
        raise ValueError("Resume method/config differs from checkpoint; restore the saved settings")
    if model.method_name == "tbolt" and not reset_optimizer:
        for key in rate_fields:
            setattr(model.depth_config, key, saved_config[key])
    if getattr(model, "teacher_runtime", None) is not None and not (checkpoint.get("training_state") or {}).get("teacher"):
        raise ValueError("Bilevel resume requires saved teacher/tuning state")
    if not reset_optimizer:
        if optimizer.uses_schedulefree and checkpoint.get("parameter_view") != optimizer.parameter_view:
            raise ValueError("ScheduleFree+ resume requires an averaged-x checkpoint with saved optimizer-y state")
        optimizer.validate_state_dict(checkpoint["optimizer"])
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch while resuming {path}. "
            f"Missing keys={missing[:20]}, unexpected keys={unexpected[:20]}"
        )
    if not reset_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if training_state_out is not None:
        training_state_out["training_state"] = checkpoint.get("training_state")
        training_state_out["comparison_totals"] = (checkpoint.get("extra") or {}).get("comparison_totals", {})
    return step


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in table:
        raise ValueError(f"Unknown dtype {name}")
    return table[name]


class _SilentTrainingLogger:
    """Nonzero ranks neither open a log file nor create a W&B run."""

    def log(self, *args: Any, **kwargs: Any) -> None:
        pass

    def log_config(self, *args: Any, **kwargs: Any) -> None:
        pass

    def finish(self) -> None:
        pass


class _TrainingLossAdapter(nn.Module):
    """Expose only the differentiated scalar to DDP's unused-parameter scan.

    Diagnostics contain tensors that do not contribute to the loss. Returning
    those to DDP would incorrectly mark their parameters as participating in
    backward, notably for forced-action baselines. Keep them local instead.
    """

    def __init__(self, model: DepthCausalLM):
        super().__init__()
        self.model = model
        self.outputs: Any = None
        self.stats: Any = None

    def forward(self, **batch: Any) -> torch.Tensor:
        outputs, self.stats, loss = self.model(**batch)
        # Training logs need only the scalar LM loss, not full vocabulary logits.
        self.outputs = SimpleNamespace(loss=outputs.loss.detach())
        return loss


def _global_metrics(metrics: Dict[str, float], device: torch.device,
                    world_size: int) -> Dict[str, float]:
    """Average equal-size rank batches; sum throughput and maximize memory/time."""
    if world_size == 1:
        return metrics
    result = dict(metrics)
    groups = (
        ([k for k in sorted(metrics) if not k.startswith(("throughput/", "cuda/", "npu/", "runtime/"))], dist.ReduceOp.SUM, world_size),
        ([k for k in sorted(metrics) if k.startswith("throughput/")], dist.ReduceOp.SUM, 1),
        ([k for k in sorted(metrics) if k.startswith(("cuda/", "npu/", "runtime/"))], dist.ReduceOp.MAX, 1),
    )
    for keys, operation, divisor in groups:
        if keys:
            values = torch.tensor([metrics[k] for k in keys], device=device, dtype=torch.float32 if device.type == "npu" else torch.float64)
            dist.all_reduce(values, op=operation)
            result.update(zip(keys, (values / divisor).cpu().tolist()))
    return result


def _device_kind(requested: Optional[str]) -> str:
    # Keep the existing CUDA/CPU default; Ascend is explicitly opt-in.
    kind = requested.split(":", 1)[0] if requested else ("cuda" if torch.cuda.is_available() else "cpu")
    if kind == "npu":
        try:
            import torch_npu  # noqa: F401 -- registers NPU devices and HCCL
        except ImportError as exc:
            raise RuntimeError("--device npu requires torch_npu matching PyTorch and CANN; activate the Ascend environment first") from exc
        if not torch.npu.is_available():
            raise RuntimeError("No Ascend NPU is available; check the driver, CANN and ASCEND_RT_VISIBLE_DEVICES")
    return kind


def _select_device(requested: Optional[str]) -> torch.device:
    kind = _device_kind(requested)
    device = torch.device(requested or kind)
    if kind in ("cuda", "npu"):
        api = getattr(torch, kind)
        index = device.index if device.index is not None else 0
        if not api.is_available() or index >= api.device_count():
            raise ValueError(f"No visible {kind} device at index {index}")
        device = torch.device(kind, index)
        api.set_device(device)
    return device


def _configure_npu_attention(args: argparse.Namespace, kind: str) -> None:
    if kind == "npu":
        if args.attn_implementation is None:
            args.attn_implementation = "eager"
        elif args.attn_implementation.startswith("flash_attention"):
            raise ValueError("CUDA FlashAttention is not supported by this NPU path; use --attn-implementation eager")


def train(args: argparse.Namespace) -> None:
    """Launch local accelerator workers or join an existing torchrun group."""
    validate_training_validation_options(args)
    args._training_plan = load_training_plan(args.training_plan) if args.training_plan else None
    if args._training_plan:
        if args.zero_stage >= 2:
            raise ValueError('TRAINING_PLAN currently requires native ZeRO 0/1')
        args.datasets = args._training_plan['stages'][0]['datasets']
        args.max_steps = 1  # Replaced by resolved token/epoch horizons in each worker.
    if args.reset_optimizer_on_resume:
        if not args.resume_from_checkpoint:
            raise ValueError("--reset-optimizer-on-resume requires --resume-from-checkpoint")
        if args.zero_stage >= 2:
            raise ValueError("--reset-optimizer-on-resume supports native ZeRO stages 0/1 only; "
                             "DeepSpeed stages 2/3 currently support AdamW only and require "
                             "their original optimizer/configuration for resume")
    if args.num_devices < 1:
        raise ValueError("--num-devices must be a positive integer")
    if args.gradient_accumulation_steps < 1 or args.batch_size < 1 or args.max_steps < 1:
        raise ValueError("Batch size, accumulation steps, and max steps must be positive")
    GradientAccumulationSchedule.from_args(args)  # Validate before model/data initialization.
    if args.log_every < 1 or args.distributed_timeout_seconds < 1:
        raise ValueError("Log interval and distributed timeout must be positive")
    if args.ddp_bucket_cap_mb <= 0:
        raise ValueError("--ddp-bucket-cap-mb must be positive")
    requested_world = int(os.environ.get("WORLD_SIZE", str(args.num_devices)))
    kind = _device_kind(args.device)
    use_deepspeed = args.zero_stage >= 2
    validate_zero_options(args, kind, requested_world)
    if use_deepspeed:
        # Fail before loading a model or preparing a large dataset.
        import importlib.util
        if importlib.util.find_spec("deepspeed") is None:
            raise RuntimeError("--zero-stage 2/3 requires DeepSpeed: pip install deepspeed ninja")
    _configure_npu_attention(args, kind)
    if (args.num_devices > 1 or use_deepspeed) and "LOCAL_RANK" not in os.environ:
        if kind not in ("cuda", "npu") or args.device not in (None, kind):
            raise ValueError("For torchrun use --device cuda or npu without an index; select visible devices through the backend environment variable")
        api = getattr(torch, kind)
        if not api.is_available() or args.num_devices > api.device_count():
            raise ValueError(f"Requested {args.num_devices} devices; only {api.device_count()} {kind} devices are visible")
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nnodes=1", f"--nproc-per-node={args.num_devices}", "--max-restarts=0",
                   str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(command))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(args.local_rank)))
    distributed = world_size > 1 or use_deepspeed
    if args.num_devices > 1 and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != args.num_devices:
        raise ValueError("--num-devices must match torchrun's local process count")
    if distributed:
        if kind not in ("cpu", "cuda", "npu") or args.device not in (None, kind):
            raise ValueError("Distributed training assigns devices by LOCAL_RANK; use cpu, cuda or npu without an index")
        device = _select_device(f"{kind}:{local_rank}" if kind != "cpu" else "cpu")
        backend = {"cpu": "gloo", "cuda": "nccl", "npu": "hccl"}[kind]
        dist.init_process_group(backend=backend, init_method="env://",
                                timeout=timedelta(seconds=args.distributed_timeout_seconds))
    else:
        device = _select_device(args.device)
    try:
        _train_worker(args, device, rank, world_size)
    finally:
        # Never put a barrier in exception cleanup: a failed peer may be gone.
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def validate_teacher_data_sources(train_spec, tune_spec):
    training, tuning = parse_dataset_specs(train_spec), parse_dataset_specs(tune_spec)
    for a in training:
        for b in tuning:
            if a.parquet_dir and b.parquet_dir:
                left = {str(Path(p).resolve()) for p in local_parquet_files(a.parquet_dir)}
                right = {str(Path(p).resolve()) for p in local_parquet_files(b.parquet_dir)}
                if left & right:
                    raise ValueError("Teacher tuning and training share Parquet files")
            elif (a.repo, a.config, a.split.split("[")[0]) == (b.repo, b.config, b.split.split("[")[0]):
                raise ValueError("Teacher tuning and training must use disjoint sources/splits; separate Parquet shards are recommended")



def resolve_teacher_data(args, cfg):
    """Resolve automatic holdout or explicit external tuning before model setup.

    Direct fixed/baseline training keeps all documents unless a fraction is
    supplied. The suite launcher supplies the same fraction to every method.
    """
    bilevel = cfg.method == "tbolt" and cfg.teacher_update == "bilevel"
    external = args.teacher_tune_datasets.strip()
    fraction = args.teacher_tune_fraction
    if fraction is None:
        fraction = 0.01 if bilevel and not external else 0.0
    if (isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 <= fraction < 1):
        raise ValueError("--teacher-tune-fraction must be finite and in [0,1)")
    if type(args.teacher_tune_seed) is not int or args.teacher_tune_seed < 0:
        raise ValueError("--teacher-tune-seed must be a nonnegative integer")
    if external and fraction:
        raise ValueError("Explicit --teacher-tune-datasets requires --teacher-tune-fraction 0 or unset")
    if bilevel and not external and fraction == 0:
        raise ValueError("Bilevel teacher needs a positive --teacher-tune-fraction or explicit --teacher-tune-datasets")
    if external:
        validate_teacher_data_sources(args.datasets, external)
    args.teacher_tune_fraction = float(fraction)
    train_partition = DocumentPartition(fraction, args.teacher_tune_seed, "train") if fraction else None
    tune_partition = DocumentPartition(fraction, args.teacher_tune_seed, "tune") if fraction and bilevel else None
    return train_partition, tune_partition, external or args.datasets


def _train_worker(args: argparse.Namespace, device: torch.device,
                  rank: int, world_size: int) -> None:
    validate_training_validation_options(args)
    args.hf_token = configure_dataset_cache(args.dataset_cache_dir, args.hf_token)
    if args.optimizer == "schedulefree_plus":
        raise ValueError("Choose an optimizer separately with --lr-schedule schedulefree_plus")
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError("Install the shared runtime: pip install -r requirements.txt") from e

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    is_main = rank == 0
    dtype = parse_dtype(args.dtype)
    use_deepspeed = args.zero_stage >= 2
    options = args.method_options
    if options.lstrip().startswith("{"):
        options = json.loads(options)
    else:
        options = json.loads(Path(options).read_text())
    if not isinstance(options, dict):
        raise ValueError("--method-options must be a JSON object or a path to one")
    plan = getattr(args, '_training_plan', None)
    stages, plan_index, saved_plan = None, 0, None
    if args.resume_from_checkpoint:
        probe = torch.load(args.resume_from_checkpoint, map_location='cpu', weights_only=False, mmap=True)
        saved_plan = copy.deepcopy((probe.get('training_state') or {}).get('training_plan'))
        if bool(plan) != bool(saved_plan):
            raise ValueError('Resume must use the same TRAINING_PLAN presence as the checkpoint')
        if plan:
            if saved_plan['sha256'] != plan['sha256']:
                raise ValueError('Training plan changed since checkpoint; use the original plan or a new output directory')
            stages = saved_plan['resolved_stages']
            plan_index = saved_plan['stage_index']
            if plan_index != plan_stage_at(stages, probe['step']):
                raise ValueError('Invalid saved stage index')
        del probe
    if plan:
        # Overrides are explicit optimization experiments; data-only stages do
        # not change any CLI optimizer/schedule option.
        for item in plan['stages'][:plan_index + 1]:
            plan_apply_optimization(args, item.get('optimization', {}))
        args.datasets = plan['stages'][plan_index]['datasets']
    settings = dict(
        initialization=args.initialization,
        initialization_recipe=args.initialization_recipe,
        initialization_std=args.initialization_std,
        target_protocol=args.target_protocol,
        conditioning_tokens=args.conditioning_tokens,
        comparison_category=args.comparison_category,
        comparison_compute_target=args.comparison_compute_target,
        comparison_active_parameter_target=args.comparison_active_parameter_target,
        max_executions=args.max_executions,
        compute_budget_ratio=args.compute_budget_ratio,
        budget_scope=args.budget_scope,
        parameter_budget_ratio=args.parameter_budget_ratio,
        router_hidden_size=args.router_hidden_size,
        router_init_once_probability=args.router_init_once_probability,
        temperature=args.temperature,
        use_gumbel=not args.no_gumbel,
        force_action=args.force_action,
        teacher_routing_weight=args.teacher_routing_weight,
        repeat_importance_reward=args.repeat_importance_reward,
        repeat_penalty=args.repeat_penalty,
        marginal_utility_decay_exponent=args.marginal_utility_decay_exponent,
        recursive_residual_scaling=args.recursive_residual_scaling,
        recursive_residual_scale_budget=args.recursive_residual_scale_budget,
        recursive_residual_scale_exponent=args.recursive_residual_scale_exponent,
        recursive_residual_learnable_init=args.recursive_residual_learnable_init,
        aux_weight=args.aux_weight,
        survival_consistency_weight=args.survival_consistency_weight,
        compute_budget_weight=args.compute_budget_weight,
        parameter_budget_weight=args.parameter_budget_weight,
        entropy_weight=args.entropy_weight,
        projection_safety_margin=args.projection_safety_margin,
    )
    defaults = TBoltConfig()
    # The objective weight is a routing/loss setting, not an equation control.
    teacher_keys = [k for k in defaults.__dataclass_fields__
                    if k.startswith("teacher_") and k != "teacher_routing_weight"]
    settings.update({k: getattr(args, k) for k in teacher_keys})
    for name in ("kappa", "gamma", "eta"):
        value = getattr(args, f"teacher_{name}_lr")
        if value is not None:
            settings["teacher_parameter_lrs"] = {**settings["teacher_parameter_lrs"], name: value}
    if args.method != "tbolt" and any(settings[k] != getattr(defaults,k) for k in teacher_keys):
        raise ValueError("Teacher options are T-BOLT-only")
    if args.method != "tbolt" and args.force_action is not None:
        raise ValueError("--force-action is a T-BOLT-only diagnostic")
    # CLI exposes all methods' controls; serialize only the selected config.
    accepted = CONFIG_CLASSES[args.method].__dataclass_fields__
    settings = {k: v for k, v in settings.items() if k in accepted}
    # Explicit method JSON overrides CLI defaults uniformly for every method.
    settings.update(options)
    cfg = make_model_config(args.method, options, **settings)
    train_partition, tune_partition, tune_sources = resolve_teacher_data(args, cfg)
    measured_gain = cfg.method == "tbolt" and cfg.teacher_cost == "measured_gain"
    if cfg.method == "tbolt" and (cfg.teacher_update != "fixed" or measured_gain):
        if use_deepspeed:
            raise ValueError("Learnable controls and measured-gain probes support native ZeRO 0/1 only")
        if dtype == torch.float16:
            raise ValueError("Learnable teachers require float32 or bfloat16; FP16 hypergradient scaling is not implemented")
    if measured_gain and cfg.teacher_gain_sequence_length and not cfg.conditioning_tokens < cfg.teacher_gain_sequence_length <= args.sequence_length:
        raise ValueError("Teacher gain probe length must exceed conditioning tokens and not exceed training sequence length (or use 0 for full length)")
    if cfg.method == "tbolt" and cfg.teacher_update == "bilevel":
        if not 1 <= args.teacher_meta_batch_size <= args.batch_size:
            raise ValueError("teacher-meta-batch-size must be between 1 and training batch size")
        if not cfg.conditioning_tokens < args.teacher_meta_sequence_length <= args.sequence_length or args.teacher_meta_sequence_length < 2:
            raise ValueError("Teacher meta length must be >=2, exceed conditioning length, and not exceed training length")
        if args.attn_implementation is None:
            args.attn_implementation = "eager"
        if args.attn_implementation != "eager":
            raise ValueError("Bilevel teacher requires eager attention for higher-order gradients")
    if args.cache_train_datasets:
        cache_training_datasets(args.datasets, args.hf_token, args.dataset_cache_dir,
                                download_workers=args.dataset_download_workers,
                                prefetch_shards=args.dataset_prefetch_shards)
    if cfg.conditioning_tokens >= args.sequence_length:
        raise ValueError("conditioning-tokens must be less than sequence-length")
    initial_state = MODEL_CLASSES[args.method].prepare_training_config(
        cfg, model_name=args.model, seed=args.seed,
        artifacts={"buddy_prior_file": args.buddy_prior_file,
                   "buddy_router_checkpoint": args.buddy_router_checkpoint,
                   "data_partition": train_partition.signature() if train_partition else None},
    )

    tokenizer = _hf_from_pretrained(AutoTokenizer.from_pretrained,
        args.model,
        token=args.hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if plan:
        args.target_protocol = cfg.target_protocol
        args.teacher_update = getattr(cfg, 'teacher_update', 'fixed')
        validate_plan_optimization_options(args, plan)
        if stages is None:
            preparation_rng = capture_rank_rng_state(device)
            try:
                stages = resolve_plan_runtime(plan, args, tokenizer, train_partition, world_size)
            finally:
                restore_rank_rng_state(preparation_rng, device)
        validate_plan_optimization_options(args, plan, stages)
        args.max_steps = stages[-1]['end_step']
        args.datasets = stages[plan_index]['train_sources']
        if not args.teacher_tune_datasets.strip():
            tune_sources = stages[plan_index]['tune_sources']
        for stage in plan['stages']:
            if args.teacher_tune_datasets.strip():
                validate_teacher_data_sources(stage['datasets'], args.teacher_tune_datasets)

    schedule_requested = copy.deepcopy(args.lr_schedule_options)
    component_requested = copy.deepcopy(args.lr_schedule_groups)
    accumulation = GradientAccumulationSchedule.from_args(args)
    planned_updates = optional_horizon(plan_remaining_updates(accumulation, stages, 0) if stages
                          else accumulation.remaining_updates(args.max_steps))
    resolved_schedules = resolve_component_schedules(args.lr_schedule, schedule_requested,
        args.schedulefree_options, component_requested, planned_updates)
    has_schedulefree = any(s['schedule'] == 'schedulefree_plus' for s in resolved_schedules.values())
    if has_schedulefree:
        if args.zero_stage not in (0, 1) or parse_dtype(args.dtype) not in (torch.float32, torch.bfloat16):
            raise ValueError('Any ScheduleFree+ component requires native stages 0/1 and FP32/BF16')
        args.schedulefree_options = validate_schedulefree_options(args.schedulefree_options)
    if (args.lr_schedule != 'constant' or component_requested) and args.zero_stage >= 2:
        raise ValueError('LR schedules/component overrides support native stages 0/1 only')
    if not component_requested:
        args.adam_betas, args.weight_decay = resolve_adam_defaults(args.adam_betas, args.weight_decay, args.lr_schedule)
    validate_group_options(args.optimizer_groups)
    if args.zero_stage >= 2 and (args.optimizer_groups or args.adamc_weight_decay is not None):
        raise ValueError('Optimizer group overrides/AdamC decay require native stages 0/1')
    validate_adam_options(resolve_adam_defaults(args.adam_betas, args.weight_decay, args.lr_schedule)[0], args.adam_eps)
    if args.zero_stage >= 2 and (tuple(args.adam_betas) != (0.9,0.999) or args.adam_eps != 1e-8):
        raise ValueError('Custom Adam betas/eps currently require native stages 0/1')
    args.lr_schedule_options = validate_lr_schedule_options(args.lr_schedule, schedule_requested, planned_updates)
    model = load_pretrained_model(
        args.model, cfg, torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        model_layer_path=args.model_layer_path,
        trust_remote_code=args.trust_remote_code,
        token=args.hf_token,
    )
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    del initial_state
    attach_meter(model)
    if not use_deepspeed:
        model.to(device)
    model.train()
    model.set_activation_checkpointing(args.activation_checkpointing)
    model.configure_training(gradient_accumulation_steps=args.gradient_accumulation_steps)

    specs = parse_dataset_specs(args.datasets)
    dataset = make_plan_training_dataset(specs, tokenizer, args, rank, world_size,
                                         cfg.target_protocol, train_partition,
                                         stages[plan_index] if stages else None)
    if plan:
        dataset.plan_metadata = plan_checkpoint_metadata(plan, stages, plan_index,
                                                        stages[plan_index]['start_step'])
    # DataLoader draws a base seed even with no workers. Keep it independent
    # of routing/dropout RNG, and create the iterator only after data restore.
    loader = training_data_loader(dataset, args.batch_size, args.seed + rank)

    loss_adapter = _TrainingLossAdapter(model)
    engine = None
    ds_config = None
    ds_group_info = None
    if use_deepspeed:
        engine, ds_config, ds_group_info = initialize_deepspeed(loss_adapter, args, world_size)
        optimizer = engine.optimizer
    else:
        optimizer = build_optimizer(
            model, args.optimizer,
            backbone_lr=args.learning_rate, router_lr=args.router_learning_rate,
            weight_decay=args.weight_decay, muon_momentum=args.muon_momentum,
            muon_ns_steps=args.muon_ns_steps,
            recursive_residual_lr=args.recursive_residual_lr, zero_stage=args.zero_stage, zero_bucket_size=args.zero_bucket_size,
            schedulefree_options=args.schedulefree_options,
            lr_schedule=args.lr_schedule, lr_schedule_options=args.lr_schedule_options,
            adam_betas=args.adam_betas, adam_eps=args.adam_eps,
            optimizer_groups=args.optimizer_groups, adamc_weight_decay=args.adamc_weight_decay,
            lr_schedule_groups=component_requested, total_steps=planned_updates,
        )

    teacher_runtime = None
    tune_dataset = tune_loader = None
    if cfg.method == "tbolt" and cfg.teacher_update == "bilevel":
        from depth_models.teacher_hyperopt import TeacherHyperOptimizer
        tune_dataset = MixedPackedPretrainingDataset(
            parse_dataset_specs(tune_sources), tokenizer, args.teacher_meta_sequence_length,
            args.seed + 100003, args.hf_token, args.cache_train_datasets, args.dataset_cache_dir,
            rank, world_size, cfg.target_protocol, partition=tune_partition,
            download_workers=args.dataset_download_workers, prefetch_shards=args.dataset_prefetch_shards)
        tune_loader = DataLoader(tune_dataset, batch_size=args.teacher_meta_batch_size, num_workers=0,
                                 generator=torch.Generator().manual_seed(args.seed + 100003 + rank))
        teacher_runtime = TeacherHyperOptimizer(model, model._teacher_optimizer, tune_dataset,
                                               args.teacher_meta_batch_size, args.teacher_meta_sequence_length)
        model.teacher_runtime = teacher_runtime
        loss_adapter._ddp_params_and_buffers_to_ignore = {
            "model." + name for name,p in model.named_parameters()
            if id(p) in {id(q) for q in model.teacher_parameters()}}

    gain_runtime = None
    if measured_gain:
        from depth_models.teacher_measured_gain import MeasuredGainRuntime
        gain_optimizer = torch.optim.AdamW(model.teacher_cost.gain_predictor.parameters(),
                                          lr=cfg.teacher_gain_lr, weight_decay=0.)
        gain_runtime = MeasuredGainRuntime(model, gain_optimizer)
        model.teacher_gain_runtime = gain_runtime
        # Probe fitting performs its own gradient all-reduce outside DDP.
        loss_adapter._ddp_params_and_buffers_to_ignore = {
            "model." + name for name,p in model.named_parameters()
            if id(p) in {id(q) for q in model.teacher_parameters()}}

    resume_step = 0
    loaded_state: Dict[str, Any] = {}
    pending_rng = None
    comparison_totals = {"input_tokens": 0, "supervised_tokens": 0, "forward_matmul_flops": 0.0}
    if args.resume_from_checkpoint:
        if engine is not None:
            resume_step = load_deepspeed_checkpoint(
                args.resume_from_checkpoint, model, engine, ds_config, args.model,
                training_state_out=loaded_state)
        else:
            resume_step = load_training_checkpoint(args.resume_from_checkpoint, model, optimizer,
                                                   training_state_out=loaded_state,
                                                   reset_optimizer=args.reset_optimizer_on_resume)
        pending_rng = restore_training_data_state(
            loaded_state.get("training_state"), dataset, args.batch_size,
            args.gradient_accumulation_steps, device)
        accumulation.load_state_dict(
            loaded_state["training_state"].get("accumulation_schedule"), resume_step)
        if teacher_runtime is not None:
            teacher_runtime.load_state_dict(loaded_state["training_state"].get("teacher"))
        if gain_runtime is not None:
            gain_runtime.load_state_dict(loaded_state["training_state"].get("teacher_gain"),
                                         reset_optimizer=args.reset_optimizer_on_resume)
        comparison_totals.update(loaded_state.get("comparison_totals", {}))
        del loaded_state
        if plan:
            dataset.plan_metadata = plan_checkpoint_metadata(plan, stages, plan_index, resume_step)
        if args.max_steps is not None and resume_step > args.max_steps:
            raise ValueError(
                f"Resume checkpoint step {resume_step} exceeds --max-steps "
                f"{args.max_steps}"
            )

    if (engine is None and args.reset_optimizer_on_resume and
            isinstance(optimizer.lr_schedule,LRSchedule)):
        remaining = optional_horizon(plan_remaining_updates(accumulation, stages, resume_step) if stages else accumulation.remaining_updates(args.max_steps-resume_step))
        optimizer.lr_schedule.options = validate_lr_schedule_options(args.lr_schedule,schedule_requested,remaining)
    if (engine is None and args.reset_optimizer_on_resume and
            isinstance(optimizer.lr_schedule, ComponentLRSchedules)):
        remaining = optional_horizon(plan_remaining_updates(accumulation, stages, resume_step) if stages else accumulation.remaining_updates(args.max_steps-resume_step))
        optimizer.lr_schedule.reset_horizons(resolve_component_schedules(args.lr_schedule,
            schedule_requested, args.schedulefree_options, component_requested, remaining))

    training_model: nn.Module = engine if engine is not None else loss_adapter
    if world_size > 1 and engine is None:
        training_model = DistributedDataParallel(
            loss_adapter,
            device_ids=[device.index] if device.type in ("cuda", "npu") else None,
            output_device=device.index if device.type in ("cuda", "npu") else None,
            broadcast_buffers=False,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            bucket_cap_mb=args.ddp_bucket_cap_mb,
        )
    # Initial parameters match; stochastic routing/dropout then differ by rank.
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    run_cfg = vars(args).copy()
    run_cfg["hf_token"] = "<redacted>" if args.hf_token else None
    if engine is None and optimizer.lr_schedule is not None:
        policy = optimizer.lr_schedule
        run_cfg["lr_schedule_effective"] = {
            "kind": policy.kind, "options": policy.options, "completed_updates": policy.k,
            "base_lrs": policy.base_lrs,
        }
        if isinstance(policy, ComponentLRSchedules):
            run_cfg["lr_schedule_effective"]["components"] = policy.state_dict()
        elif optimizer.uses_schedulefree:
            run_cfg["lr_schedule_effective"]["group_scales"] = policy.scales
            run_cfg["lr_schedule_effective"]["implementation"] = policy.implementation
            run_cfg["lr_schedule_effective"]["algorithm"] = SCHEDULEFREE_ALGORITHM
            run_cfg["lr_schedule_effective"]["paper_url"] = SCHEDULEFREE_PAPER_URL
    run_cfg["distributed/engine"] = "deepspeed" if use_deepspeed else "pytorch"
    if ds_config is not None:
        run_cfg["deepspeed_config"] = ds_config
    run_cfg["distributed/world_size"] = world_size
    run_cfg["distributed/batch_size_per_rank"] = args.batch_size
    next_window = (min(accumulation.value(), max(1, args.max_steps - resume_step))
                   if args.max_steps is not None else accumulation.value())
    run_cfg["distributed/effective_batch_size"] = args.batch_size * world_size * next_window
    run_cfg["distributed/effective_batch_size_cap"] = args.batch_size * world_size * args.gradient_accumulation_steps
    run_cfg["gradient_accumulation_schedule_effective"] = accumulation.state_dict()
    run_cfg["gradient_accumulation_remaining_updates"] = (plan_remaining_updates(accumulation, stages, resume_step) if stages else accumulation.remaining_updates(args.max_steps - resume_step))
    run_cfg["distributed/resource_projection"] = "rank-local; metrics averaged across ranks"
    run_cfg["model_config"] = asdict(cfg)
    run_cfg["data_partition"] = train_partition.signature() if train_partition else None
    run_cfg["teacher_tuning_data"] = ({
        "mode": "automatic_holdout" if tune_partition else "explicit",
        "datasets": tune_sources,
        "partition": tune_partition.signature() if tune_partition else None,
    } if teacher_runtime is not None else None)
    if cfg.method == "tbolt":
        run_cfg["teacher_cost_transform"] = "fixed_affine_fp32"
        run_cfg["teacher_equation"] = model.teacher_cost.provenance()
        run_cfg["teacher_virtual_optimizer"] = "router_sgd"
        run_cfg["teacher_work_excludes"] = ["backward", "hypergradient", "checkpoint_recomputation", "non_matmul_ops"]
        if model.teacher_cost.kan is not None:
            run_cfg["teacher_kan"] = {"options": model.teacher_cost.equation.options,
                "initialization": "deterministic full-action spline fit via separable-prior polynomial reproduction",
                "parameter_count": sum(p.numel() for p in model.teacher_cost.kan.parameters()),
                "optimizer": "adamw" if cfg.teacher_update == "bilevel" else None,
                "learning_rate": model.teacher_cost.hyperparameter_lr("kan.weights"),
                "ordinary_tgr_updates": False,
                "fit_max_normalized_error": float(model.teacher_cost.kan.initial_fit_error),
                "fit_max_action_difference_error": float(model.teacher_cost.kan.initial_difference_error),
                "work_excludes": ["initialization_fit", "diagnostics", "spline_basis_ops", "backward", "hypergradient"]}
        teacher_offset, teacher_upper, teacher_scale = cfg.teacher_cost_normalization()
        run_cfg["teacher_cost_normalization"] = {
            "offset": teacher_offset, "raw_cost_upper": teacher_upper,
            "scale": teacher_scale, "raw_gradient_multiplier": 1.0 / teacher_scale,
        }
    if gain_runtime is not None:
        run_cfg["teacher_measured_gain"] = {**gain_runtime.signature,
            "data": "current training batch; supervised causal-prefix probes",
            "predictor_optimizer": "adamw", "predictor_lr": cfg.teacher_gain_lr,
            "initial_gain_prediction": 0., "inference_probes": False,
            "work_excludes": ["backward", "predictor_backward", "non_matmul_ops"]}
    run_cfg["comparison"] = comparison_metadata(model)
    run_cfg["distributed/resource_projection"] = ("rank-local; prefix-isolated evaluation" if cfg.method == "tbolt" else "native method policy; no T-BOLT projection")
    run_cfg["resume_step"] = resume_step
    run_cfg["logging/all_metrics_to_local"] = True
    run_cfg["logging/all_metrics_to_wandb"] = (args.wandb_mode != "disabled")
    run_cfg["logging/wandb_online"] = (args.wandb_mode == "online")
    run_cfg["logging/live_training_log_sync"] = (args.wandb_mode != "disabled")
    logger = TrainingLogger(
        args.output_dir, args.log_file, args.wandb_project,
        args.wandb_entity, args.wandb_run_name, args.wandb_mode, run_cfg,
    ) if is_main else _SilentTrainingLogger()
    logger.log_config(run_cfg)
    if getattr(optimizer, 'requires_collective_parameter_view', False):
        logger.log(f"ScheduleFree+ ZeRO-1: optimizer master states are sharded across {world_size} "
                   "workers; parameters/gradients remain replicated. Owner statistics are summed; "
                   "validation/checkpoint x views and training y views are synchronized collectively.")
    if plan:
        logger.log(f"TRAINING_PLAN={args.training_plan} sha256={plan['sha256']} overrides DATASETS/MAX_STEPS; "
                   f"resolved_microsteps={args.max_steps if args.max_steps is not None else 'unknown (streaming epochs)'}; "
                   "optimizer/schedule continue unless explicitly reset")
        for stage in stages:
            logger.log('stage_definition=' + json.dumps(stage, sort_keys=True))
    if args.validation_every > 0:
        logger.log(f"Periodic validation: every {args.validation_every} microsteps at completed "
                   f"accumulation boundaries and the final update; "
                   f"scoring={args.validation_scoring_mode}, rank=0. "
                   "NLL/PPL use the checkpoint parameter view; validation work is excluded from training totals.")
        for _, namespace, spec, cap in validation_sources(args):
            logger.log(f"{namespace}: dataset={spec}, up to {cap} scored tokens per check")
    if teacher_runtime is not None:
        start_update = accumulation.completed_updates
        remaining_updates = (plan_remaining_updates(accumulation, stages, resume_step)
                             if stages else accumulation.remaining_updates(args.max_steps-resume_step))
        first_meta = max(start_update, cfg.teacher_meta_warmup)
        first_meta += (-first_meta) % cfg.teacher_meta_interval
        meta_remaining = (max(0, (start_update + remaining_updates - 1 - first_meta)//cfg.teacher_meta_interval+1)
                          if remaining_updates is not None else None)
        logger.log(f"Teacher hyperoptimization: remaining meta-updates={meta_remaining if meta_remaining is not None else 'unknown until epoch ends'} "
                   f"(warmup={cfg.teacher_meta_warmup}, interval={cfg.teacher_meta_interval}, optimizer-update clock).")
        if meta_remaining is not None and meta_remaining < 20:
            logger.log("WARNING: fewer than 20 remaining teacher meta-updates; use this run for smoke checks, "
                       "not conclusions about bilevel convergence.")
    if gain_runtime is not None:
        logger.log(f"Measured-gain teacher: {cfg.teacher_gain_probes} causal-prefix probe pairs every "
                   f"{cfg.teacher_gain_interval} optimizer updates; predictor LR={cfg.teacher_gain_lr:g}. "
                   f"Actions={model.teacher_cost.equation.actions}, once-anchored, no kappa. "
                   "Probe work is included in cumulative forward-matmul work; coefficients and predictor use separate objectives.")
    logger.log(f"Gradient accumulation: {accumulation.config}; "
               f"completed_updates={accumulation.completed_updates}; next_window={next_window}")
    if engine is None and optimizer.uses_schedulefree:
        precisions = sorted({p.options["state_precision"] for p in optimizer.schedulefree_policies})
        logger.log("ScheduleFree+ state_precision=" + ",".join(precisions)
                   + " (float32 uses FP32 masters for BF16 model parameters)")
        if args.resume_from_checkpoint and "parameter" in precisions and dtype == torch.bfloat16:
            logger.log("Resumed BF16 parameter-precision ScheduleFree+ state exactly. "
                       "Use --reset-optimizer-on-resume with state_precision=float32 "
                       "to adopt FP32 master iterates; existing model weights are retained.")
    if cfg.method == "tloopformer":
        logger.log("T-LoopFormer modulation initialization=" + model.modulation_initialization
                   + (" (checkpoint weights restored)" if args.resume_from_checkpoint else ""))
    if train_partition is not None or teacher_runtime is not None:
        logger.log("data_partition=" + json.dumps(run_cfg["data_partition"], sort_keys=True)
                   + " teacher_tuning_data=" + json.dumps(run_cfg["teacher_tuning_data"], sort_keys=True))
    logger.log(
        (f"world_size={world_size} effective_batch_size={run_cfg['distributed/effective_batch_size']} "
        f"model={args.model} max_executions={cfg.max_executions} "
        f"num_actions={cfg.num_actions} compute_budget_ratio={cfg.compute_budget_ratio} "
        f"budget_scope={cfg.budget_scope} "
        f"parameter_budget_ratio={cfg.parameter_budget_ratio} "
        f"p_once_init={cfg.router_init_once_probability:.6f} "
        f"once_bias={cfg.effective_router_init_once_bias():.6f} "
        f"teacher_cost={cfg.teacher_cost} teacher_initial={model.teacher_cost.initial} "
        f"recursive_residual_scaling={cfg.recursive_residual_scaling} "
        f"recursive_residual_learnable_init={cfg.recursive_residual_learnable_init} "
        f"recursive_residual_lr={args.recursive_residual_lr if args.recursive_residual_lr is not None else args.router_learning_rate} "
        f"projection_safety_margin={cfg.projection_safety_margin} "
        f"wandb_mode={args.wandb_mode}" if cfg.method == "tbolt" else
        f"method={cfg.method} model={args.model} world_size={world_size} "
        f"effective_batch_size={run_cfg['distributed/effective_batch_size']} "
        f"native_options={json.dumps(native_options(model.depth_config), sort_keys=True)}"),
        metrics={
            "logging/wandb_online": float(args.wandb_mode == "online"),
            "logging/wandb_enabled": float(args.wandb_mode != "disabled"),
        },
    )

    optimizer_group_info = {}
    for i, group in enumerate(ds_group_info if ds_group_info is not None else optimizer.param_groups):
        name = str(group.get("group_name", f"group_{i}"))
        optimizer_group_info[f"optimizer/{name}/lr"] = float(group.get("lr", 0.0))
        optimizer_group_info[f"optimizer/{name}/weight_decay"] = float(group.get("weight_decay", 0.0))
        optimizer_group_info[f"optimizer/{name}/num_parameters"] = int(
            group.get("num_parameters", sum(p.numel() for p in group.get("params", [])))
        )
    logger.log("optimizer parameter groups initialized", metrics=optimizer_group_info)
    if args.resume_from_checkpoint:
        logger.log(
            f"resumed from checkpoint: {args.resume_from_checkpoint} "
            f"(continuing at step {resume_step + 1}; exact data/RNG continuation; "
            f"optimizer {'reset using current CLI settings' if args.reset_optimizer_on_resume else 'restored'})",
            resume_step,
            {
                "checkpoint/resumed": 1.0,
                "checkpoint/resume_step": resume_step,
                "checkpoint/resume_path": args.resume_from_checkpoint,
                "checkpoint/optimizer_reset": float(args.reset_optimizer_on_resume),
            },
        )
        log_data_resume_state(logger, dataset, resume_step)
        if tune_dataset is not None:
            log_data_resume_state(logger, tune_dataset, resume_step, stream="teacher_tune")

    if engine is None:
        optimizer.zero_grad()
    else:
        engine.zero_grad()
    start = time.time()
    last_log_time = start
    last_log_step = resume_step
    last_grad_norm = float("nan")
    # Save at the first completed accumulation window reaching each absolute
    # microstep milestone. A deferred save or an off-grid resume must not shift
    # every subsequent milestone by its delay.
    next_checkpoint_step = ((resume_step // args.save_every + 1) * args.save_every
                            if args.save_every > 0 else None)
    next_validation_step = ((resume_step // args.validation_every + 1) * args.validation_every
                            if args.validation_every > 0 else None)
    window_end = resume_step
    schedulefree_loss = torch.zeros((), device=device, dtype=torch.float32) if getattr(optimizer, "uses_schedulefree", False) else None
    try:
        iterator = iter(loader)
        tune_iterator = iter(tune_loader) if tune_loader is not None else None
        # Restore last, after model/DDP/engine/logger/DataLoader initialization.
        if pending_rng is not None:
            restore_rank_rng_state(pending_rng, device)
            pending_rng = None
        step = resume_step
        while args.max_steps is None or step < args.max_steps:
            step += 1
            if stages and stages[plan_index]['end_step'] is not None and step > stages[plan_index]['end_step']:
                dataset.close()
                plan_index += 1
                stage = stages[plan_index]
                args.datasets = stage['train_sources']
                dataset = make_plan_training_dataset(parse_dataset_specs(args.datasets), tokenizer, args,
                    rank, world_size, cfg.target_protocol, train_partition, stage)
                loader = training_data_loader(dataset, args.batch_size, args.seed + rank)
                iterator = iter(loader)
                if teacher_runtime is not None and not args.teacher_tune_datasets.strip():
                    tune_dataset.close()
                    tune_dataset = MixedPackedPretrainingDataset(parse_dataset_specs(stage['tune_sources']),
                        tokenizer, args.teacher_meta_sequence_length, args.seed + 100003, args.hf_token,
                        args.cache_train_datasets, args.dataset_cache_dir, rank, world_size,
                        cfg.target_protocol, partition=tune_partition,
                        download_workers=args.dataset_download_workers, prefetch_shards=args.dataset_prefetch_shards)
                    tune_loader = DataLoader(tune_dataset, batch_size=args.teacher_meta_batch_size,
                        num_workers=0, generator=torch.Generator().manual_seed(args.seed + 100003 + rank))
                    tune_iterator = iter(tune_loader)
                    teacher_runtime.dataset = tune_dataset
                if stage['optimization']:
                    # Reinitialize explicitly from the exported parameter view.
                    with optimizer.checkpoint_parameters():
                        averaged = {n:p.detach().clone() for n,p in model.named_parameters()}
                    with torch.no_grad():
                        for name, parameter in model.named_parameters():
                            parameter.copy_(averaged[name])
                    del averaged
                    args.lr_schedule_options = copy.deepcopy(schedule_requested)
                    plan_apply_optimization(args, stage['optimization'])
                    schedule_requested = copy.deepcopy(args.lr_schedule_options)
                    remaining = plan_remaining_updates(accumulation, stages, step - 1)
                    args.lr_schedule_options = validate_lr_schedule_options(
                        args.lr_schedule, args.lr_schedule_options, remaining)
                    optimizer = build_optimizer(model, args.optimizer, args.learning_rate,
                        args.router_learning_rate, args.weight_decay, args.muon_momentum,
                        args.muon_ns_steps, recursive_residual_lr=args.recursive_residual_lr,
                        zero_stage=args.zero_stage, zero_bucket_size=args.zero_bucket_size,
                        schedulefree_options=args.schedulefree_options,
                        lr_schedule=args.lr_schedule, lr_schedule_options=args.lr_schedule_options,
                        adam_betas=args.adam_betas, adam_eps=args.adam_eps,
                        optimizer_groups=args.optimizer_groups, adamc_weight_decay=args.adamc_weight_decay,
                        lr_schedule_groups=args.lr_schedule_groups, total_steps=remaining)
                    if teacher_runtime is not None:
                        teacher_runtime.optimizer = model._teacher_optimizer
                    optimizer.zero_grad()
                    schedulefree_loss = (torch.zeros((), device=device, dtype=torch.float32)
                                         if optimizer.uses_schedulefree else None)
                logger.log(f"stage_start={stage['name']} step={step} "
                           f"optimizer_updates={accumulation.completed_updates} "
                           f"optimizer_reset={bool(stage['optimization'])}", step,
                           {'stage/index':plan_index, 'stage/name':stage['name']})
            batch = next(iterator)
            epoch = batch.pop('_plan_epoch', None)
            epoch_end = batch.pop('_plan_epoch_end', False)
            epoch_batches = batch.pop('_plan_epoch_batches', None)
            streamed_stage_end = batch.pop('_plan_stage_end', False)
            if epoch_end:
                stage = stages[plan_index]
                stage['epochs_completed'] = epoch
                stage['steps_per_epoch'] = epoch_batches
                stage['epoch_end_steps'].append(step)
                logger.log(f"stage={stage['name']} epoch={epoch}/{stage['epochs']} completed "
                           f"microbatches={epoch_batches} step={step}", step,
                           {'stage/epoch': epoch, 'stage/epoch_complete': 1,
                            'stage/epoch_microbatches': epoch_batches})
            if streamed_stage_end:
                finish_streaming_stage(stages, plan_index, step,
                                       args.batch_size * world_size * args.sequence_length)
                args.max_steps = stages[-1]['end_step']
            stage_end = bool(stages and stages[plan_index]['end_step'] is not None
                             and step == stages[plan_index]['end_step'])
            if stages:
                dataset.plan_metadata = plan_checkpoint_metadata(plan, stages, plan_index, step)
            batch = {k: v.to(device) for k, v in batch.items()}
            batch = apply_conditioning_supervision(batch, cfg.conditioning_tokens)
            new_window = step > window_end
            if new_window:
                scheduled_accumulation = accumulation.value()
                stage_stop = stages[plan_index]['end_step'] if stages else args.max_steps
                window_size = (min(scheduled_accumulation, stage_stop - step + 1)
                               if stage_stop is not None else scheduled_accumulation)
                window_start = step
                window_end = step + window_size - 1
                configure_accumulation_window(model, engine, accumulation, window_size,
                                              args.batch_size, world_size)
            elif stage_end and step < window_end:
                # Earlier losses in this window used its requested length.
                # Rescale those accumulated gradients/objectives before adding
                # the final loss with the actual, now-known window length.
                actual_size = step - window_start + 1
                rescale_partial_accumulation(model, schedulefree_loss, window_size, actual_size)
                window_size, window_end = actual_size, step
                configure_accumulation_window(model, engine, accumulation, window_size,
                                              args.batch_size, world_size)
            update_now = step == window_end
            if gain_runtime is not None and new_window and gain_runtime.due():
                probe_rng = capture_rank_rng_state(device)
                try:
                    previous_work = gain_runtime.totals["forward_matmul_flops"]
                    gain_runtime.update(batch)
                    increment = torch.tensor(gain_runtime.totals["forward_matmul_flops"]-previous_work,
                        device=device, dtype=torch.float32 if device.type == "npu" else torch.float64)
                    if world_size > 1:
                        dist.all_reduce(increment)
                    comparison_totals["teacher_gain_forward_matmul_flops"] = comparison_totals.get("teacher_gain_forward_matmul_flops", 0.)+float(increment)
                    comparison_totals["forward_matmul_flops"] += float(increment)
                finally:
                    restore_rank_rng_state(probe_rng, device)
            if teacher_runtime is not None and new_window and teacher_runtime.due():
                tune_batch = {k:v.to(device) for k,v in next(tune_iterator).items()}
                tune_batch = apply_conditioning_supervision(tune_batch, cfg.conditioning_tokens)
                # Hyperforwards must not advance ordinary dropout/Gumbel RNG.
                meta_rng = capture_rank_rng_state(device)
                try:
                    previous_work = teacher_runtime.totals["forward_matmul_flops"]
                    teacher_runtime.update(batch, tune_batch)
                    increment = torch.tensor(teacher_runtime.totals["forward_matmul_flops"] - previous_work,
                        device=device, dtype=torch.float32 if device.type == "npu" else torch.float64)
                    if world_size > 1:
                        dist.all_reduce(increment)
                    comparison_totals["teacher_meta_forward_matmul_flops"] = comparison_totals.get("teacher_meta_forward_matmul_flops", 0.) + float(increment)
                    comparison_totals["forward_matmul_flops"] += float(increment)
                finally:
                    restore_rank_rng_state(meta_rng, device)
                del tune_batch
            if engine is not None:
                engine.set_gradient_accumulation_boundary(update_now)
            total_loss = training_model(**batch)
            outputs, stats = loss_adapter.outputs, loss_adapter.stats
            # One update per microbatch; forward-only work includes auxiliary
            # trajectories but excludes backward/checkpoint recomputation.
            targets = batch["next_token_labels"] if "next_token_labels" in batch else batch["labels"][:, 1:]
            local_work = torch.tensor([float(batch["attention_mask"].sum()),
                float(getattr(stats, "comparison_metrics", {}).get("work/forward_matmul_flops", 0)),
                float((targets != -100).sum())],
                dtype=torch.float32 if device.type == "npu" else torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(local_work, op=dist.ReduceOp.SUM)
            comparison_totals["input_tokens"] += int(local_work[0].item())
            comparison_totals["forward_matmul_flops"] += float(local_work[1].item())
            comparison_totals["supervised_tokens"] += int(local_work[2].item())
            finite = torch.isfinite(total_loss.detach()).all().to(dtype=torch.int32)
            if world_size > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite.item()):
                logger.log(
                    f"non-finite loss detected at step={step}; "
                    "aborting before backward/optimizer.step()",
                    step,
                )
                raise FloatingPointError(
                    f"Non-finite training loss at step {step}; "
                    "the model state was not updated with a non-finite gradient."
                )
            # Flush and correctly normalize a final partial accumulation window.
            loss = total_loss / window_size
            if schedulefree_loss is not None:
                schedulefree_loss.add_(total_loss.detach().float() / window_size)
            if engine is not None:
                ds_norm = deepspeed_backward_step(engine, loss, update_now)
                if ds_norm is not None:
                    last_grad_norm = ds_norm
            else:
                loss.backward()  # DDP synchronizes each backward.
            if update_now and engine is None:
                if optimizer.uses_schedulefree:
                    try:
                        gradient_metrics = prepare_schedulefree_gradients(model, optimizer, args.max_grad_norm)
                    except FloatingPointError as error:
                        logger.log(f"step={step}: {error}", step)
                        raise
                    last_grad_norm = gradient_metrics['train/grad_norm']
                else:
                    if args.max_grad_norm > 0:
                        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), args.max_grad_norm,
                            error_if_nonfinite=True,
                        )
                        last_grad_norm = float(grad_norm_tensor.detach().float().cpu())
                    else:
                        sq = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                g = p.grad.detach().float()
                                sq += float(torch.sum(g * g).cpu())
                        last_grad_norm = math.sqrt(sq)
                if not math.isfinite(last_grad_norm):
                    logger.log(
                        f"non-finite gradient norm detected at step={step}; "
                        "aborting before optimizer.step()",
                        step,
                        {"train/grad_norm": last_grad_norm},
                    )
                    raise FloatingPointError(
                        f"Non-finite gradient norm at step {step}; "
                        "the optimizer update was skipped."
                    )
                if schedulefree_loss is not None:
                    # DDP already averaged gradients; average the objective here.
                    # ZeRO-1 SF policies separately SUM their disjoint parameter
                    # contributions to the L1 norm and inner-product correction.
                    if world_size > 1:
                        dist.all_reduce(schedulefree_loss, op=dist.ReduceOp.SUM)
                        schedulefree_loss.div_(world_size)
                    optimizer.step(function_value=float(schedulefree_loss))
                    update_metrics = dict(gradient_metrics)
                    summaries = []
                    uncapped_summaries = []
                    capped_groups = 0
                    for policy in optimizer.schedulefree_policies:
                        for group in policy.param_groups:
                            name = group.get('group_name', 'unnamed')
                            update_metrics[f'lr/{name}'] = group['scheduled_lr']
                            update_metrics[f'lr_uncapped/{name}'] = group['uncapped_lr']
                            update_metrics[f'lr_cap_active/{name}'] = group['lr_cap_active']
                            summaries.append(f"{name}={group['scheduled_lr']:.6g}")
                            uncapped_summaries.append(f"{name}={group['uncapped_lr']:.6g}")
                            capped_groups += int(group['lr_cap_active'])
                    if isinstance(optimizer.lr_schedule, ComponentLRSchedules):
                        update_metrics.update(optimizer.lr_schedule.logging_metrics())
                    else:
                        update_metrics.update({f'schedulefree/{key}': value
                                               for key, value in optimizer.lr_schedule.metrics.items()})
                    logger.log(f"step={step} ScheduleFree+ update={optimizer.lr_schedule.k} "
                               f"grad_norm={last_grad_norm:.6g} effective_lr[" + ', '.join(summaries)
                               + '] uncapped_lr[' + ', '.join(uncapped_summaries)
                               + f'] capped_groups={capped_groups}/{len(summaries)}',
                               step, update_metrics)
                    schedulefree_loss.zero_()
                else:
                    optimizer.step()
                optimizer.zero_grad()

            if update_now:
                accumulation.complete_window(window_size)
                model.on_optimizer_step()
                if teacher_runtime is not None:
                    teacher_runtime.train_updates += 1
                if gain_runtime is not None:
                    gain_runtime.train_updates += 1

            checkpoint_due = (next_checkpoint_step is not None and update_now
                              and step >= next_checkpoint_step)
            stage_end = bool(stages and step == stages[plan_index]['end_step'])
            if step % args.log_every == 0 or checkpoint_due or stage_end:
                now = time.time()
                elapsed = max(now - last_log_time, 1e-9)
                steps_delta = step - last_log_step
                m = stats.detached_metrics()

                # Primary LM and routing losses.
                m.update({
                    "train/loss": float(total_loss.detach().float().cpu()),
                    "train/lm_loss": float(outputs.loss.detach().float().cpu()),
                    "train/aux_loss_unscaled": float(stats.aux_loss.detach().float().cpu()),
                    "train/aux_loss_scaled": float(
                        (model.auxiliary_loss_scale * stats.aux_loss).detach().float().cpu()
                    ),
                    "train/step": step,
                    "train/optimizer_update_boundary": int(update_now),
                    "train/gradient_accumulation_steps": window_size,
                    "train/gradient_accumulation_target": scheduled_accumulation,
                    "train/gradient_accumulation_cap": args.gradient_accumulation_steps,
                    "train/effective_batch_size": args.batch_size * world_size * window_size,
                    "train/optimizer_updates": accumulation.completed_updates,
                    "train/grad_norm": float(last_grad_norm),
                    "train/temperature": float(cfg.temperature),
                    "train/max_executions": int(cfg.max_executions),
                })

                m.update(model.training_metrics(stats))
                if teacher_runtime is not None:
                    m.update(teacher_runtime.metrics())
                    # Keep training-token accounting separate from repeated
                    # inner/tuning prefixes; include meta forwards in total work.
                    m["cumulative/teacher_meta_forward_matmul_flops"] = comparison_totals.get("teacher_meta_forward_matmul_flops", 0.)

                if gain_runtime is not None:
                    m.update(gain_runtime.metrics())
                    m["cumulative/teacher_gain_forward_matmul_flops"] = comparison_totals.get("teacher_gain_forward_matmul_flops", 0.)

                # Optimizer learning rates for all parameter groups.
                for i, group in enumerate(optimizer.param_groups):
                    group_name = str(group.get("group_name", f"group_{i}"))
                    m[f"lr/{group_name}"] = float(group.get("scheduled_lr", group.get("lr", 0.0)))
                if engine is None and optimizer.lr_schedule is not None:
                    m["schedule/completed_updates"] = float(optimizer.lr_schedule.k)
                    if isinstance(optimizer.lr_schedule, ComponentLRSchedules):
                        m.update(optimizer.lr_schedule.logging_metrics())
                    elif optimizer.uses_schedulefree:
                        for key,value in optimizer.lr_schedule.metrics.items():
                            m[f"schedulefree/{key}"] = float(value)

                # Throughput / runtime / device memory.
                m["throughput/steps_per_sec"] = float(steps_delta / elapsed)
                m["throughput/sequences_per_sec"] = float(
                    steps_delta * args.batch_size / elapsed
                )
                m["throughput/tokens_per_sec"] = float(
                    steps_delta * args.batch_size * args.sequence_length / elapsed
                )
                m["runtime/elapsed_sec"] = float(now - start)
                if device.type in ("cuda", "npu"):
                    device_api = getattr(torch, device.type)
                    m[f"{device.type}/memory_allocated_bytes"] = float(device_api.memory_allocated(device))
                    m[f"{device.type}/memory_reserved_bytes"] = float(device_api.memory_reserved(device))
                    m[f"{device.type}/max_memory_allocated_bytes"] = float(device_api.max_memory_allocated(device))
                    m[f"{device.type}/max_memory_reserved_bytes"] = float(device_api.max_memory_reserved(device))

                m["cumulative/input_tokens"] = comparison_totals["input_tokens"]
                m["cumulative/supervised_tokens"] = comparison_totals["supervised_tokens"]
                m["cumulative/forward_matmul_flops"] = comparison_totals["forward_matmul_flops"]
                m = _global_metrics(m, device, world_size)
                if stages:
                    stage = stages[plan_index]
                    m.update({'stage/index': plan_index, 'stage/name': stage['name'],
                              'stage/microstep': step - stage['start_step'],
                              'stage/input_tokens': (step-stage['start_step']) * args.batch_size * world_size * args.sequence_length,
                              'stage/complete': int(stage_end)})
                if epoch is not None:
                    m['stage/epoch'] = epoch
                    m['stage/epoch_microbatch'] = epoch_batches
                msg = model.training_log(step, m)
                msg += (f" optimizer_updates={accumulation.completed_updates}"
                        f" accumulation={window_size} update_boundary={int(update_now)}")
                logger.log(msg, step, m)
                last_log_time = now
                last_log_step = step

            # Release graphs, controller records and outputs before the next
            # forward or collective checkpoint consolidation.
            loss_adapter.outputs = loss_adapter.stats = None
            model.controller.records.clear()
            del outputs, stats, total_loss, loss, batch

            if (next_validation_step is not None and update_now
                    and (step >= next_validation_step or step == args.max_steps or stage_end)):
                scheduled_step = min(next_validation_step, step)
                results = run_training_validation(model, tokenizer, optimizer, args,
                                                  device, rank, world_size)
                metrics, descriptions = {}, []
                for key, namespace, _, _ in validation_sources(args):
                    result = results[key]
                    metrics.update({f"{namespace}/{name}": value for name, value in result.items()})
                    metrics.update({
                        f"{namespace}/scoring_mode": args.validation_scoring_mode,
                        f"{namespace}/optimizer_updates": accumulation.completed_updates,
                        f"{namespace}/scheduled_microstep": scheduled_step,
                        f"{namespace}/delay_microsteps": step - scheduled_step,
                    })
                    descriptions.append(f"{key}_nll={result['nll']:.6f} "
                                        f"{key}_ppl={result['perplexity']:.6f} "
                                        f"{key}_tokens={result['tokens']}")
                logger.log(f"step={step} " + " ".join(descriptions) +
                           f" optimizer_updates={accumulation.completed_updates} "
                           f"parameter_view={next(iter(results.values()))['parameter_view']} "
                           f"scoring_mode={args.validation_scoring_mode}", step, metrics)
                # Coalesce crossed milestones and retain the absolute grid,
                # including after an off-grid checkpoint continuation.
                next_validation_step = (step // args.validation_every + 1) * args.validation_every

            if checkpoint_due or stage_end:
                checkpoint_path = os.path.join(args.output_dir, f"checkpoint-{step}.pt")
                scheduled_checkpoint = next_checkpoint_step if checkpoint_due else step
                checkpoint_clock = {
                    "step_unit": "microstep", "microstep": step,
                    "optimizer_updates": accumulation.completed_updates,
                    "scheduled_microstep": scheduled_checkpoint,
                    "delay_microsteps": step - scheduled_checkpoint,
                }
                save_training_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    step,
                    {
                        "checkpoint_clock": checkpoint_clock,
                        "comparison": comparison_metadata(model),
                        "comparison_totals": comparison_totals.copy(),
                        "datasets": args.datasets,
                        "base_model": args.model,
                        "model_layer_path": args.model_layer_path,
                        "trust_remote_code": args.trust_remote_code,
                        "dtype": args.dtype,
                        "attn_implementation": args.attn_implementation,
                    },
                    deepspeed_engine=engine, deepspeed_config=ds_config,
                    dataset=dataset, batch_size=args.batch_size,
                    gradient_accumulation_steps=args.gradient_accumulation_steps, device=device,
                    accumulation_schedule=accumulation,
                )
                logger.log(
                    f"saved checkpoint: {checkpoint_path} "
                    f"(microstep={step}, optimizer_updates={accumulation.completed_updates}, "
                    f"scheduled_microstep={scheduled_checkpoint}, "
                    f"delay_microsteps={step - scheduled_checkpoint})", step,
                    {"checkpoint/step": step, "checkpoint/path": checkpoint_path,
                     "checkpoint/optimizer_updates": accumulation.completed_updates,
                     "checkpoint/scheduled_microstep": scheduled_checkpoint,
                     "checkpoint/delay_microsteps": step - scheduled_checkpoint},
                )
                # A long accumulation window may cross several milestones;
                # one save covers them all. Continue on the original grid.
                if checkpoint_due:
                    next_checkpoint_step = (step // args.save_every + 1) * args.save_every

        args.max_steps = step
        final_checkpoint_path = os.path.join(args.output_dir, "final.pt")
        save_training_checkpoint(
            final_checkpoint_path,
            model,
            optimizer,
            args.max_steps,
            {
                "checkpoint_clock": {
                    "step_unit": "microstep", "microstep": args.max_steps,
                    "optimizer_updates": accumulation.completed_updates,
                    "scheduled_microstep": args.max_steps, "delay_microsteps": 0,
                },
                "comparison": comparison_metadata(model),
                "comparison_totals": comparison_totals.copy(),
                "datasets": args.datasets,
                "base_model": args.model,
                "model_layer_path": args.model_layer_path,
                "trust_remote_code": args.trust_remote_code,
                "dtype": args.dtype,
                "attn_implementation": args.attn_implementation,
            },
            deepspeed_engine=engine, deepspeed_config=ds_config, export_model=True,
            dataset=dataset, batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps, device=device,
            accumulation_schedule=accumulation,
        )
        if plan and is_main:
            final_stat = Path(final_checkpoint_path).stat()
            receipt = Path(final_checkpoint_path + '.plan.json')
            temporary = receipt.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(sha256=plan['sha256'], complete=True,
                size=final_stat.st_size, mtime_ns=final_stat.st_mtime_ns)))
            os.replace(temporary, receipt)
        dataset.close()
        logger.log(
            f"saved final checkpoint: {final_checkpoint_path} "
            f"(microstep={args.max_steps}, optimizer_updates={accumulation.completed_updates})",
            args.max_steps,
            {"checkpoint/final_path": final_checkpoint_path,
             "checkpoint/step": args.max_steps,
             "checkpoint/optimizer_updates": accumulation.completed_updates},
        )
        if world_size > 1:
            dist.barrier()
        logger.log(
            f"completed in {time.time()-start:.1f}s", args.max_steps,
            {"runtime/total_sec": float(time.time()-start)},
        )
    finally:
        try:
            dataset.close()
            if tune_dataset is not None:
                tune_dataset.close()
        finally:
            logger.finish()


# -----------------------------------------------------------------------------
# Causal scoring, resource accounting and comparison reporting
# -----------------------------------------------------------------------------

class ForwardMeter:
    def __init__(self, model):
        self.enabled = False
        self.linear_flops = self.attention_flops = self.teacher_kan_flops = 0
        self.handles = []
        for module in model.modules():
            if isinstance(module, nn.Linear):
                self.handles.append(module.register_forward_pre_hook(self._linear))
            if getattr(module, "kan", None) is not None and hasattr(module, "forward_matmul_flops"):
                self.handles.append(module.register_forward_pre_hook(self._teacher_kan))
            # Native HF attention calls in T-BOLT/Dense; baseline ports count their
            # explicit SDPA directly, so they are not counted twice.
            if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
                self.handles.append(module.register_forward_pre_hook(self._native_attention, with_kwargs=True))
        self.handles.append(model.register_forward_pre_hook(self._begin))
        self.handles.append(model.register_forward_hook(self._end, always_call=True))

    def _begin(self, module, args):
        self.linear_flops = self.attention_flops = self.teacher_kan_flops = 0
        self.enabled = True

    def _teacher_kan(self, module, args):
        if self.enabled and args:
            work = module.forward_matmul_flops(args[0].numel())
            self.teacher_kan_flops += work
            self.linear_flops += work

    def _linear(self, module, args):
        if self.enabled and args and torch.is_tensor(args[0]):
            self.linear_flops += 2 * (args[0].numel() // module.in_features) * module.in_features * module.out_features

    def attention(self, batch, queries, keys, heads, head_dim):
        if self.enabled:
            # Dense QK^T and AV equivalents, including masked entries. Sparse
            # ports pass the compact sequence dimensions actually processed.
            self.attention_flops += 4 * batch * queries * keys * heads * head_dim

    def _native_attention(self, module, args, kwargs):
        if not self.enabled:
            return
        x = args[0] if args else kwargs.get("hidden_states")
        if x is not None and x.ndim == 3:
            b, t, _ = x.shape
            dim = getattr(module, "head_dim", None)
            if dim:
                self.attention(b, t, t, getattr(module.config, "num_attention_heads", module.q_proj.out_features // dim), dim)

    def _end(self, module, args, output):
        self.enabled = False
        if output is not None and isinstance(output, tuple) and len(output) == 3:
            output[1].comparison_metrics = {
                "work/forward_linear_flops": float(self.linear_flops),
                "work/forward_attention_matmul_flops": float(self.attention_flops),
                "work/forward_matmul_flops": float(self.linear_flops + self.attention_flops),
                "work/forward_teacher_kan_matmul_flops": float(self.teacher_kan_flops),
                "model/total_parameters": float(sum(p.numel() for p in module.parameters())),
                "model/trainable_parameters": float(sum(p.numel() for p in module.parameters() if p.requires_grad)),
            }
            active = policy_active_decoder_fraction(module) if getattr(module, "_resource_profile_enabled", False) else None
            if active is not None:
                output[1].comparison_metrics["resource/policy_active_decoder_fraction"] = active


def policy_active_decoder_fraction(model):
    """Parameter-weighted logical path usage, not physical memory traffic.

    Count each original decoder's weights once per input token whose primary
    policy visits it; exclude embeddings, LM head, routers and auxiliary paths.
    Repeated uses do not add unique parameters. Dense candidate work still
    contributes to the separate executed matrix-operation counter.
    """
    counts = getattr(model, "reference_layer_parameter_counts", [])
    if not counts or not sum(counts):
        return None
    usage = model.decoder_usage()
    if usage is None:
        return 1.0 if model.method_name == "dense" else None
    valid, visits = usage
    numerator = sum(active.sum().item() * counts[layer] for layer, active in visits)
    return numerator / max(1, valid.sum().item() * sum(counts))


def read_resource_inputs(model, tokenizer, path, max_length, samples):
    if max_length < 1 or samples < 1:
        raise ValueError("Resource inputs require positive length/sample limits")
    data = Path(path).read_bytes()
    inputs = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, str):
            ids = tokenizer(item, add_special_tokens=False)["input_ids"]
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            ids = tokenizer(item["text"], add_special_tokens=False)["input_ids"]
        elif isinstance(item, dict) and isinstance(item.get("input_ids"), list):
            ids = item["input_ids"]
        else:
            raise ValueError(f"Invalid resource profile JSONL record at line {line_number}")
        if not ids or any(type(i) is not int or i < 0 or i >= model.base_model.config.vocab_size for i in ids):
            raise ValueError(f"Empty or invalid token IDs at line {line_number}")
        inputs.append(ids[:max_length])
        if len(inputs) == samples:
            break
    if not inputs:
        raise ValueError("Resource profile file contains no prompts")
    return inputs, data


@torch.no_grad()
def profile_resources(model, tokenizer, path, device, max_length=256, samples=32,
                      progress_interval=30.0, seed=1234):
    """Distribute the unchanged batch-one, no-cache, prefix-last-logit workload."""
    if model.training:
        raise ValueError("Resource profiling requires eval mode")
    previous = getattr(model, "scoring_mode", "causal-prefix")
    previous_enabled = getattr(model, "_resource_profile_enabled", False)
    model.scoring_mode = "causal-prefix"
    model._resource_profile_enabled = True
    logical_keys = ("routing/logical_block_ratio", "routing/unique_block_ratio", "routing/expected_block_ratio")

    def score(ids, progress):
        x = torch.tensor([ids], device=device, dtype=torch.long)
        _, metrics = score_logits(model, x, last_only=True, progress=progress)
        active = metrics.get("resource/policy_active_decoder_fraction")
        if active is None:
            raise ValueError("This backbone does not expose parameter-weighted decoder accounting")
        return {"input_tokens": len(ids), "forward_matmul_flops": metrics["work/forward_matmul_flops"],
                "policy_active_decoder_fraction": active,
                **{key.split('/')[-1]: metrics[key] for key in logical_keys}}

    pool = EvaluationWorkerPool(device, {"resource-profile": score}, seed, progress_interval)

    def coordinate(pool):
        inputs, data = read_resource_inputs(model, tokenizer, path, max_length, samples)
        rows = []
        with EvaluationProgress("resource-profile", len(inputs), "prompts", progress_interval) as progress:
            for _, row in pool.map("resource-profile", inputs, progress):
                rows.append(row)
                progress.advance()
        tokens = sum(row["input_tokens"] for row in rows)
        return {"protocol": "batch1-prefix-last-logit-no-cache-v1",
                "compute_metric": "executed_forward_matmul_estimate", "not_total_flops": True,
                "excluded_compute": ["backward", "recomputation", "convolution", "DeltaNet recurrence", "elementwise", "normalization", "softmax"],
                "active_parameter_metric": "primary_policy_unique_decoder_parameters_per_input_token",
                "file_sha256": hashlib.sha256(data).hexdigest(),
                "input_ids_sha256": hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest(),
                "max_length": max_length, "requested_samples": samples, "samples": len(inputs),
                "input_tokens": tokens, "forward_matmul_flops": sum(row["forward_matmul_flops"] for row in rows),
                "policy_active_decoder_fraction": sum(row["policy_active_decoder_fraction"]*row["input_tokens"] for row in rows)/tokens,
                "per_prompt": rows,
                **{key.split('/')[-1]: sum(row[key.split('/')[-1]]*row["input_tokens"] for row in rows)/tokens
                   for key in logical_keys},
                "evaluation_parallelism": pool.metadata()}

    try:
        return pool.run(coordinate)
    finally:
        model.scoring_mode = previous
        model._resource_profile_enabled = previous_enabled


def attach_meter(model):
    """Attach CLI work counters once; model construction stays uninstrumented."""
    if not hasattr(model, "_comparison_meter"):
        model._comparison_meter = ForwardMeter(model)
    return model


class EvaluationProgress:
    """Flushed, time-throttled progress for terminals and redirected job logs.

    Forward callbacks also report work inside a long request. No background
    thread or device synchronization is introduced just for reporting.
    """
    def __init__(self, stage, total, unit="requests", interval=30.0):
        self.stage, self.total, self.unit = stage, int(total), unit
        self.interval = evaluation_progress_interval(interval)
        self.completed = self.forwards = self.last_prefix_tokens = 0
        self.started = self.last_report = time.monotonic()

    def __enter__(self):
        self.report("started", force=True)
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.report("failed" if exc_type else "finished", force=True)
        return False

    def advance(self, count=1):
        self.completed += int(count)
        self.report("running")

    def forward(self, input_tokens):
        self.forwards += 1
        self.last_prefix_tokens = int(input_tokens)
        self.report("running")

    def report(self, status, force=False):
        if self.interval == 0:
            return
        now = time.monotonic()
        if not force and now - self.last_report < self.interval:
            return
        elapsed = max(0.0, now - self.started)
        rate = self.completed / elapsed if elapsed > 0 else 0.0
        eta = f"{max(0, self.total-self.completed)/rate:.0f}s" if rate > 0 else "unknown"
        print(f"[eval] {self.stage} {status}: {self.unit}={self.completed}/{self.total} "
              f"elapsed={elapsed:.1f}s rate={rate:.3f} {self.unit}/s "
              f"eta={eta} forwards={self.forwards} last_prefix_tokens={self.last_prefix_tokens}",
              file=sys.stderr, flush=True)
        self.last_report = now


def evaluation_progress_interval(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("Evaluation progress interval must be finite and >= 0")
    return seconds


EVALUATION_DISTRIBUTION_PROTOCOL = "whole-batch-v1"


def _evaluation_all_ranks(device, operation, function):
    """Synchronize ordinary setup/I/O failures before entering the next phase.

    The function must not itself contain collectives. A process death or failed
    communication still relies on the process-group timeout and torchrun.
    """
    value = failure = None
    try:
        value = function()
    except Exception as error:
        failure = error
    if not dist.is_initialized() or dist.get_world_size() == 1:
        if failure is not None:
            raise failure
        return value
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, None if failure is None else f"{type(failure).__name__}: {failure}")
    messages = [f"rank {rank}: {error}" for rank, error in enumerate(errors) if error is not None]
    if messages:
        raise RuntimeError(f"Evaluation {operation} failed: " + "; ".join(messages)) from failure
    return value


@contextmanager
def _evaluation_job_rng(device, seed):
    """A work unit's random draws do not depend on its assigned worker."""
    state = capture_rank_rng_state(device)
    try:
        random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if device.type in ("cuda", "npu"):
            getattr(torch, device.type).manual_seed(seed)
        if "numpy" in state:
            import numpy as np
            np.random.seed(seed % (2 ** 32))
        yield
    finally:
        restore_rank_rng_state(state, device)


class EvaluationWorkerPool:
    """Rank-zero work planning, whole-batch dispatch, ordered small results.

    Only the coordinator runs the dataset/tokenizer/request planner or Harness.
    Other ranks serve local, collective-free model forwards. At most one unit
    per worker is in flight; no logits or model tensors cross ranks. Every wave
    gathers errors before rank zero sends the common success/failure terminator.
    The same planner, work-unit seeds and aggregation order serve one device.
    """
    def __init__(self, device, handlers, seed=1234, progress_interval=30.0):
        self.device, self.handlers, self.seed = device, handlers, int(seed)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.progress_interval = progress_interval
        self.next_job = 0
        self.worker_units = [0] * self.world_size

    def metadata(self):
        return {"protocol": EVALUATION_DISTRIBUTION_PROTOCOL,
                "world_size": self.world_size, "batch_grouping": "preserved",
                "rng_protocol": "seed-operation-work-unit-v1",
                "worker_work_units": list(self.worker_units)}

    def _broadcast(self, value=None):
        objects = [value]
        dist.broadcast_object_list(objects, src=0, device=self.device)
        return objects[0]

    def _execute(self, operation, unit, progress):
        index, payload = unit
        digest = hashlib.sha256(f"{self.seed}:{operation}:{index}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little") % (2 ** 63 - 1)
        with _evaluation_job_rng(self.device, seed), torch.no_grad():
            return self.handlers[operation](payload, progress)

    def _wave(self, command):
        units, operation = command["units"], command["operation"]
        reply = None
        if self.rank < len(units):
            # Long prefix/generation units retain rank-labelled forward reports.
            # Fast units only contribute to the coordinator's aggregate report.
            counter = EvaluationProgress(f"worker/{operation}/rank{self.rank}", 1,
                                         "work_units", self.progress_interval)
            try:
                value = self._execute(operation, units[self.rank], counter)
                reply = {"value": value, "forwards": counter.forwards,
                         "last_prefix_tokens": counter.last_prefix_tokens}
            except Exception as error:
                reply = {"error": f"rank {self.rank}: {type(error).__name__}: {error}"}
        replies = [None] * self.world_size
        dist.all_gather_object(replies, reply)
        return replies[:len(units)]

    def map(self, operation, payloads, progress=None):
        if self.rank != 0:
            raise RuntimeError("Only the evaluation coordinator may plan work")
        iterator = iter(payloads)
        try:
            while True:
                payload_batch = list(itertools.islice(iterator, self.world_size))
                if not payload_batch:
                    break
                units = list(enumerate(payload_batch, self.next_job))
                self.next_job += len(units)
                if self.world_size == 1:
                    values = [self._execute(operation, units[0], progress)]
                else:
                    replies = self._wave(self._broadcast({"operation": operation, "units": units}))
                    errors = [reply["error"] for reply in replies if "error" in reply]
                    if errors:
                        raise RuntimeError("Evaluation work failed: " + "; ".join(errors))
                    if progress is not None:
                        progress.forwards += sum(reply["forwards"] for reply in replies)
                        progress.last_prefix_tokens = replies[-1]["last_prefix_tokens"]
                    values = [reply["value"] for reply in replies]
                for rank, (payload, value) in enumerate(zip(payload_batch, values)):
                    self.worker_units[rank] += 1
                    yield payload, value
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    def run(self, coordinator):
        if self.world_size == 1:
            return coordinator(self)
        if self.rank == 0:
            failure = None
            try:
                result = coordinator(self)
                terminal = {"operation": "finish", "result": result}
            except Exception as error:
                failure = error
                terminal = {"operation": "finish", "error": f"{type(error).__name__}: {error}"}
            self._broadcast(terminal)
        else:
            failure = None
            while True:
                terminal = self._broadcast()
                if terminal["operation"] == "finish":
                    break
                self._wave(terminal)
        if "error" in terminal:
            raise RuntimeError("Distributed evaluation failed: " + terminal["error"]) from failure
        return terminal["result"]


@torch.no_grad()
def score_logits(model, input_ids, attention_mask=None, start=0, last_only=False, scoring_state=None,
                 progress=None, collect_metrics=True):
    """Score targets after a known prompt boundary without future allocation.

    T-BOLT and expert-choice T-LoopFormer use isolated prefix calls. Request-mode
    BUDDY prefills the prompt, then replays already executed routes while routing
    each new token. Other causal paths need one call. start skips context logits;
    scoring_state is opaque model-owned state for incremental generation.
    """
    valid = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    mode = getattr(model, "scoring_mode", "causal-prefix")
    strict = mode == "causal-prefix" and model.requires_prefix_scoring
    sums, calls = {}, 0
    def run(x, mask):
        nonlocal calls
        # Downstream tasks consume logits only. Validation/resource profiling
        # retain the complete statistics path by default.
        fast_forward = getattr(model, "logits_for_scoring", None)
        if not collect_metrics and fast_forward is not None:
            logits = fast_forward(x, mask)
        else:
            out, stats, _ = model.forward_for_scoring(x, mask)
            logits = out.logits
            if collect_metrics:
                metrics = stats.detached_metrics()
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0.) + value
        calls += 1
        if progress is not None:
            progress.forward(x.shape[1])
        return logits
    if model.uses_request_history:
        result = model.score_with_history(
            input_ids, valid, start=start, last_only=last_only,
            state=scoring_state, forward=run,
        )
    elif strict:
        rows = []
        for b in range(input_ids.shape[0]):
            if not valid[b].bool().all():
                raise ValueError("Strict prefix scoring expects unpadded/equal-length examples")
            logits = []
            indices = [input_ids.shape[1]-1] if last_only else range(start, input_ids.shape[1])
            for j in indices:
                logits.append(run(input_ids[b:b+1,:j+1], valid[b:b+1,:j+1])[:, -1:])
            rows.append(torch.cat(logits, 1))
        result = torch.cat(rows, 0)
    else:
        all_logits = run(input_ids, valid)
        result = all_logits[:, -1:] if last_only else all_logits[:, start:]
    # Per-call averages for policy summaries, totals for actual scorer work.
    metrics = {k: v if k.startswith("work/") else v/max(1,calls) for k,v in sums.items()}
    metrics["work/scoring_forward_calls"] = calls
    return result, metrics


def likelihood_loss(logits, target):
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)

def profile_key(result):
    p = result.get('resource_profile', {})
    return (result.get('base_model'), result.get('dtype'), result.get('seed'),
            read_model_config(result).initialization,
            read_model_config(result).initialization_recipe,
            read_model_config(result).initialization_std,
            read_model_config(result).target_protocol,
            read_model_config(result).conditioning_tokens,
            (result.get('training_plan') or {}).get('sha256'),
            p.get('protocol'), p.get('file_sha256'), p.get('input_ids_sha256'),
            p.get('max_length'), p.get('requested_samples'), p.get('samples'),
            tuple(result.get('comparison', {}).get('source_sha256', {}).get(name) for name in
                  ('depth_cli.py', 'depth_models/backbone_adapters.py', 'depth_models/model_common.py')))


def resource_audit(result, dense, tolerance):
    cfg = asdict(read_model_config(result))
    category = cfg.get('comparison_category', '')
    out = {'category': category, 'resource_status': 'shared_reference' if cfg.get('method') == 'dense' else 'ablation',
           'compute_target': cfg.get('comparison_compute_target'),
           'target_active_decoder_fraction': cfg.get('comparison_active_parameter_target'),
           'achieved_forward_matmul_ratio': None, 'achieved_active_decoder_fraction': None,
           'relative_compute_error': None, 'relative_active_parameter_error': None,
           'within_resource_caps': None, 'training_tokens_match_dense': None,
           'supervised_tokens_match_dense': None,
           'total_flops_match_certified': False}
    if not category:
        return out
    p = result.get('resource_profile')
    if not p:
        out['resource_status'] = 'unprofiled'
        return out
    reference = dense.get(profile_key(result))
    if reference is None:
        out['resource_status'] = 'missing_compatible_dense_profile'
        return out
    denominator = reference['resource_profile']['forward_matmul_flops']
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError('Invalid Dense resource profile')
    f, a = p['forward_matmul_flops'] / denominator, p['policy_active_decoder_fraction']
    compute_target, active_target = out['compute_target'], out['target_active_decoder_fraction']
    if any(v is None or not math.isfinite(v) or v <= 0 for v in (compute_target, active_target, denominator)) or not (math.isfinite(f) and math.isfinite(a)):
        raise ValueError('Invalid resource profile or comparison targets')
    fe, ae = (f - compute_target) / compute_target, (a - active_target) / active_target
    caps = f <= compute_target * (1 + tolerance) and a <= active_target * (1 + tolerance)
    status = 'matched_estimates' if abs(fe) <= tolerance and abs(ae) <= tolerance else ('within_caps_not_matched' if caps else 'unmatched_estimates')
    tokens = result.get('training_totals', {}).get('input_tokens')
    ref_tokens = reference.get('training_totals', {}).get('input_tokens')
    supervised = result.get('training_totals', {}).get('supervised_tokens')
    ref_supervised = reference.get('training_totals', {}).get('supervised_tokens')
    out.update(resource_status=status, achieved_forward_matmul_ratio=f, achieved_active_decoder_fraction=a,
               relative_compute_error=fe, relative_active_parameter_error=ae, within_resource_caps=caps,
               training_tokens_match_dense=(tokens == ref_tokens) if tokens is not None and ref_tokens is not None else None,
               supervised_tokens_match_dense=(supervised == ref_supervised) if supervised is not None and ref_supervised is not None else None)
    return out



def logical_resource_audit(result, tolerance):
    """Audit every category's block-count targets separately from measured work."""
    cfg = asdict(read_model_config(result))
    # Comparison targets are audit metadata only; MoR routing never uses them.
    if cfg["method"] == "tbolt":
        target_c, target_p = cfg.get("compute_budget_ratio"), cfg.get("parameter_budget_ratio")
    else:
        target_c, target_p = cfg.get("comparison_compute_target"), cfg.get("comparison_active_parameter_target")
    out = {"logical_resource_status": "not_requested", "logical_compute_target": target_c,
           "logical_unique_target": target_p, "achieved_logical_compute": None,
           "achieved_unique_block_ratio": None,
           "comparison_role": ("active_budget_control" if cfg.get("comparison_category") and
                               cfg["method"] in {"buddy", "xmod"} else
                               "shared_dense_reference" if cfg["method"] == "dense" else
                               "uncalibrated_candidate" if cfg.get("comparison_category") else "ablation"),
           "logical_pair_feasible": (math.isclose(target_c, target_p)
               if cfg["method"] in {"buddy", "xmod"} and target_c is not None and target_p is not None
               else None)}
    if target_c is None or target_p is None:
        return out
    profile = result.get("resource_profile") or {}
    c, p = profile.get("logical_block_ratio"), profile.get("unique_block_ratio")
    out.update(achieved_logical_compute=c, achieved_unique_block_ratio=p, logical_resource_status="unprofiled")
    if c is not None and p is not None:
        matched = all(math.isfinite(v) and abs(v-t) <= tolerance * max(abs(t), 1e-12)
                      for v, t in ((c, target_c), (p, target_p)))
        out["logical_resource_status"] = "matched_logical" if matched else "unmatched_logical"
    return out


def summarize_results(args) -> None:
    """Aggregate saved evaluation results and audit resource targets."""
    matrix, _ = load_matrix(args.matrix)
    categories = {c['id']: c for c in matrix.get('categories', [])}
    root = Path(args.root)
    paths = set(root.glob('*/evaluation.json')) | set(root.glob('eval/*.json')) | set(root.glob('*.json'))
    records = []
    for path in sorted(paths):
        d = json.loads(path.read_text())
        if isinstance(d, dict) and 'checkpoint' in d:
            d['model_config'] = asdict(read_model_config(d))
            records.append((path, d))
    if not records:
        raise SystemExit('No evaluation results found in eval/*.json, */evaluation.json, or *.json')
    for path, result in records:
        if not isinstance(result.get('validation_datasets'), dict):
            raise ValueError(f'{path}: missing validation_datasets metadata; rerun checkpoint evaluation')
    validation_names = sorted({name for _, result in records for name in result['validation_datasets']})
    dense = {}
    for _, d in records:
        if d['model_config'].get('method') == 'dense' and d.get('resource_profile'):
            key = profile_key(d)
            if key in dense and dense[key]['checkpoint'] != d['checkpoint']:
                raise ValueError('Multiple Dense references for one profile protocol/seed; use a separate output root')
            dense[key] = d
    rows = []
    for path, d in records:
        cfg, work = d['model_config'], d.get('training_totals', {})
        validations = {name: d[validation_result_key(name)] for name in d['validation_datasets']}
        category = categories.get(cfg.get('comparison_category'), {})
        tolerance = args.relative_tolerance if args.relative_tolerance is not None else category.get('relative_tolerance', .05)
        if not 0 <= tolerance < 1:
            raise ValueError('Category relative tolerance must be in [0,1)')
        r = {'run': path.parent.name if path.name == 'evaluation.json' else path.stem,
             'method': cfg.get('method', 'tbolt'), 'model_name': METHOD_LABELS[cfg.get('method', 'tbolt')], 'seed': d['seed'],
             'implementation': d.get('comparison', {}).get('implementation'),
             'training_plan_sha256': (d.get('training_plan') or {}).get('sha256'),
             'scoring_mode': d.get('scoring_mode'), 'training_tokens': work.get('input_tokens'),
             'validation_protocol': json.dumps({key: {name: value.get(name) for name in (
                 'dataset_spec', 'requested_sequence_length', 'requested_max_tokens', 'conditioning_tokens')}
                 for key, value in validations.items()}, sort_keys=True),
             'training_forward_matmul_estimate': work.get('forward_matmul_flops'),
             'calibration_input_tokens': (d.get('calibration') or {}).get('input_tokens',0),
             'calibration_forward_matmul_estimate': (d.get('calibration') or {}).get('work',{}).get('forward_matmul_flops',0.),
             'calibration_backward_passes': (d.get('calibration') or {}).get('backward_passes',0),
             'conditioning_tokens': cfg.get('conditioning_tokens'),
             'parameters': d.get('comparison', {}).get('parameter_count'),
             **resource_audit(d, dense, tolerance), **logical_resource_audit(d, tolerance),
             'resource_relative_tolerance': tolerance}
        if category and (r['compute_target'] != category['compute_target'] or
                         r['target_active_decoder_fraction'] != category['active_decoder_parameter_ratio_target']):
            r['resource_status'] = 'matrix_target_mismatch'
        if category and (
                r['logical_compute_target'] != category['compute_target'] or
                r['logical_unique_target'] != category['active_decoder_parameter_ratio_target']):
            r['logical_resource_status'] = 'matrix_target_mismatch'
        r['native_options'] = json.dumps(native_options(load_model_config(cfg)), sort_keys=True)
        r['full_method_config'] = json.dumps(cfg, sort_keys=True)
        r['base_model'] = d.get('base_model')
        for name in validation_names:
            values = validations.get(name, {})
            r.update({f'{name}_nll': values.get('nll'),
                      f'{name}_perplexity': values.get('perplexity'),
                      f'{name}_validation_tokens': values.get('tokens'),
                      f'{name}_validation_spec': json.dumps(values.get('dataset'), sort_keys=True)})
            route = values.get('routing', {})
            for key in ('routing/logical_block_ratio', 'routing/unique_block_ratio',
                        'routing/ponder_total_steps', 'routing/ponder_additional_steps',
                        'routing/ponder_sequential_execution', 'work/forward_matmul_flops'):
                r[f'eval_{name}_' + key.replace('/', '_')] = route.get(key)
        rows.append(r)
    with (root / 'comparison_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    groups = {}
    for r in rows:
        key = (r['method'], r['full_method_config'], r['training_tokens'], r['scoring_mode'], r['base_model'],
               r['validation_protocol'], r['training_plan_sha256'])
        groups.setdefault(key, []).append(r)
    summary = []
    for key, items in groups.items():
        item = {'method': key[0], 'method_config': json.loads(key[1]), 'base_model': key[4],
                'training_tokens': key[2], 'scoring_mode': key[3],
                'validation_protocol': json.loads(key[5]), 'training_plan_sha256': key[6]}
        for name in validation_names:
            values = [r[f'{name}_nll'] for r in items
                      if r[f'{name}_nll'] is not None and math.isfinite(r[f'{name}_nll'])]
            item.update({f'{name}_validation_spec': json.loads(items[0][f'{name}_validation_spec']),
                         f'{name}_n': len(values),
                         f'{name}_nll_mean': statistics.mean(values) if values else None,
                         f'{name}_nll_sample_std': statistics.stdev(values) if len(values) > 1 else None})
        summary.append(item)
    missing = []
    for case in matrix['runs']:
        if not case.get('category'):
            continue
        for seed in sorted({r['seed'] for r in rows}):
            if not any(r['run'] == f'{case["run_name"]}_seed{seed}' for r in rows):
                missing.append({'category': case['category'], 'method': case['method'], 'seed': seed, 'status': 'missing_evaluation'})
    result = {'protocol': 'Three target categories; match executed forward matrix estimates and parameter-weighted policy usage; not total-FLOP or training-cost matching.',
              'categories': list(categories.values()), 'shared_dense_reference': matrix.get('reference_run'),
              'missing_candidates': missing, 'runs': rows, 'seed_summary': summary}
    (root / 'comparison_results.json').write_text(json.dumps(result, indent=2))
    print(root / 'comparison_results.csv'); print(root / 'comparison_results.json')
    if args.require_matched and (missing or any(r['category'] and r['resource_status'] != 'matched_estimates' for r in rows)):
        raise SystemExit('Resource matching incomplete; inspect achieved costs and status columns. No matched-cost claim is certified.')
    if args.require_mor_logical_matched:
        mor_rows = [r for r in rows if r['method'] == 'mor' and r['category']]
        if not mor_rows or any(r['logical_resource_status'] != 'matched_logical' for r in mor_rows):
            raise SystemExit('MoR logical resource targets are not verified for every supplied MoR evaluation; inspect logical_resource_status.')


# -----------------------------------------------------------------------------
# Checkpoint evaluation: validation NLL/PPL + LM Evaluation Harness
# -----------------------------------------------------------------------------

DEFAULT_DOWNSTREAM_TASKS = (
    "lambada_openai,hellaswag,piqa,winogrande,arc_easy,arc_challenge,mmlu"
)


def comparison_metadata(model) -> Dict[str, Any]:
    root = Path(__file__).parent
    sources = {}
    paths = [*root.glob("*.py"), *(root / "depth_models").glob("*.py")]
    paths += [root / name for name in ("upstream_sources.json", "requirements.txt", "comparison_matrix.json")]
    for path in sorted(paths):
        sources[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    runtime_versions = {}
    for package in ("torch", "transformers", "datasets", "huggingface-hub", "pyarrow"):
        try:
            runtime_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            runtime_versions[package] = "not-installed"
    method = model.depth_config.method
    return {"method": method, "runtime_versions": runtime_versions, "implementation": "tbolt-original-user-method" if method == "tbolt" else
            ("native-HF-dense" if method == "dense" else "controlled-backbone-reference-port"),
            "causal_lm_class": type(model).__name__, "model_name": METHOD_LABELS[method],
            "backbone_type": model.base_model.config.model_type,
            "cache_enabled": False, "source_sha256": sources,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "retained_original_layer_ids": getattr(model, "original_layer_ids", None),
            "config_class": type(model.depth_config).__name__,
            "resolved_method_options": native_options(model.depth_config),
            "work_definition": "forward linear + dense-equivalent QK/AV estimate; excludes convolution and DeltaNet recurrence; not measured FLOPs"}




def load_model_from_checkpoint(
    checkpoint_path: str,
    base_model_name: Optional[str],
    device: torch.device,
    dtype: torch.dtype,
    hf_token: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    enforce_hard_budget: Optional[bool] = None,
    model_layer_path: Optional[str] = None,
    trust_remote_code: bool = False,
) -> Tuple[DepthCausalLM, Any, Dict[str, Any]]:
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError("Install the shared runtime: pip install -r requirements.txt") from e

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "deepspeed" in checkpoint and "model" not in checkpoint:
        raise ValueError("This is a DeepSpeed resume marker; evaluate the exported final.pt instead")
    if "model" not in checkpoint or "model_config" not in checkpoint:
        raise ValueError("Expected a checkpoint produced by this training script")
    extra = checkpoint.get("extra") or {}
    model_name = base_model_name or extra.get("base_model")
    if not model_name:
        raise ValueError(
            "Checkpoint does not record the base model; pass --model, "
            "for example --model Qwen/Qwen3.5-0.8B."
        )

    resolved_layer_path = model_layer_path or extra.get("model_layer_path")
    resolved_trust_remote_code = bool(
        trust_remote_code or extra.get("trust_remote_code", False)
    )
    cfg = read_model_config(checkpoint)
    if enforce_hard_budget is not None and hasattr(cfg, "enforce_hard_budget"):
        cfg.enforce_hard_budget = bool(enforce_hard_budget)

    tokenizer = _hf_from_pretrained(AutoTokenizer.from_pretrained,
        model_name,
        token=hf_token,
        trust_remote_code=resolved_trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_pretrained_model(
        model_name,
        cfg,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
        model_layer_path=resolved_layer_path,
        trust_remote_code=resolved_trust_remote_code,
        token=hf_token,
    )
    attach_meter(model)
    validate_teacher_checkpoint(checkpoint, model)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch. Missing keys={missing[:20]}, "
            f"unexpected keys={unexpected[:20]}"
        )
    model.to(device)
    model.eval()
    return model, tokenizer, checkpoint


def parse_eval_dataset_spec(spec: str) -> DatasetSourceSpec:
    """Parse repo::config::split::text_field for held-out validation."""
    fields = [x.strip() for x in spec.split("::")]
    if not fields or not fields[0]:
        raise ValueError("Empty validation dataset specification")
    repo = fields[0]
    config = fields[1] if len(fields) > 1 and fields[1] not in {"", "-"} else None
    split = fields[2] if len(fields) > 2 and fields[2] else "validation"
    text_field = fields[3] if len(fields) > 3 and fields[3] else "text"
    if len(fields) > 5:
        raise ValueError("Validation format: repo::config::split::text_field[::parquet_dir]")
    parquet_dir = fields[4] if len(fields) > 4 and fields[4] else None
    return DatasetSourceSpec(repo, config, 1.0, split, text_field, parquet_dir)


def validate_training_validation_options(args: argparse.Namespace) -> None:
    """Reject invalid enabled configurations before model/data initialization."""
    if args.validation_every < 0:
        raise ValueError("--validation-every must be >= 0 (0 disables training validation)")
    if args.validation_every == 0:
        return
    if not args.validation_datasets:
        raise ValueError("Training validation requires at least one source in --validation-datasets")
    if args.validation_sequence_length < 2 or args.validation_max_tokens < 1:
        raise ValueError("Validation sequence length must be >= 2 and token cap must be positive")
    for _, _, spec, _ in validation_sources(args):
        parse_eval_dataset_spec(spec)
    if args.zero_stage >= 2:
        raise ValueError("Periodic training validation supports native ZeRO stages 0/1 only; "
                         "for DeepSpeed stages 2/3 use the evaluate command on exported checkpoints")


def validation_sources(args):
    """Every named source receives the same, independent scored-target cap."""
    return [(validation_result_key(name), f"validation/{name}",
             spec, args.validation_max_tokens)
            for name, spec in args.validation_datasets.items()]


@contextmanager
def validation_parameters(model, optimizer, device, scoring_mode, seed):
    """Score the checkpoint view without advancing training RNG or changing modes."""
    rng = capture_rank_rng_state(device)
    modes = [(module, module.training) for module in model.modules()]
    had_scoring_mode = hasattr(model, "scoring_mode")
    previous_scoring_mode = getattr(model, "scoring_mode", None)
    controller = getattr(model, "controller", None)
    controller_state = vars(controller).copy() if controller is not None else None
    try:
        # A fresh stream and fixed RNG give the same held-out prefix/policy draw
        # at each check, including methods with random inference routers.
        random.seed(seed)
        torch.manual_seed(seed)
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            np.random.seed(seed % (2 ** 32))
        model.eval()
        model.scoring_mode = scoring_mode
        view = optimizer.checkpoint_parameters() if optimizer is not None else nullcontext()
        with view, torch.no_grad():
            yield
    finally:
        if controller is not None:
            vars(controller).clear()
            vars(controller).update(controller_state)
        if had_scoring_mode:
            model.scoring_mode = previous_scoring_mode
        elif hasattr(model, "scoring_mode"):
            delattr(model, "scoring_mode")
        # Preserve deliberately frozen/eval-only submodules (e.g. BUDDY's
        # predictor stage), rather than applying train(True) to every child.
        for module, training in modes:
            module.training = training
        restore_rank_rng_state(rng, device)


@contextmanager
def _evaluation_parameters_all_ranks(model, device, scoring_mode, seed):
    stack = ExitStack()
    try:
        _evaluation_all_ranks(device, "parameter/mode setup", lambda: stack.enter_context(
            validation_parameters(model, None, device, scoring_mode, seed)))
        yield
    finally:
        _evaluation_all_ranks(device, "parameter/mode restoration", stack.close)


def run_training_validation(model, tokenizer, optimizer, args, device, rank, world_size):
    """All native training ranks score distinct complete validation chunks."""
    actual_rank = dist.get_rank() if dist.is_initialized() else 0
    actual_world = dist.get_world_size() if dist.is_initialized() else 1
    if (rank, world_size) != (actual_rank, actual_world):
        raise ValueError("Validation topology must match the training process group")
    results = {}
    # The ScheduleFree+ x/y transition and ZeRO-1 broadcasts remain collective.
    # All ranks restore their original training view after success or failure.
    with optimizer.checkpoint_parameters():
        for key, namespace, spec, cap in validation_sources(args):
            started = time.monotonic()
            with _evaluation_parameters_all_ranks(model, device,
                                                 args.validation_scoring_mode, args.seed):
                result = evaluate_validation_nll(
                    model, tokenizer, spec, args.hf_token, device,
                    args.validation_sequence_length, cap,
                    cache_all=args.cache_validation_datasets, cache_dir=args.dataset_cache_dir,
                    progress_interval=args.validation_progress_interval,
                    progress_label=namespace, seed=args.seed,
                    download_workers=args.dataset_download_workers,
                    prefetch_shards=args.dataset_prefetch_shards)
            results[key] = {name: result[name] for name in (
                "nll", "perplexity", "tokens", "examples_seen", "dataset_spec",
                "sequence_length", "requested_max_tokens", "evaluation_parallelism")}
            results[key].update(elapsed_sec=time.monotonic() - started,
                parameter_view=(optimizer.parameter_view if optimizer.uses_schedulefree
                                else "current_parameters"))
    return results


def evaluate_validation_nll(
    model: DepthCausalLM,
    tokenizer: Any,
    dataset_spec: str,
    hf_token: Optional[str],
    device: torch.device,
    sequence_length: int,
    max_tokens: int,
    cache_all: bool = False,
    cache_dir: Optional[str] = None,
    progress_interval: float = 30.0,
    progress_label: str = "validation",
    seed: int = 1234,
    download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS,
    prefetch_shards: int = 0,
) -> Dict[str, Any]:
    if sequence_length < 2 or max_tokens < 1:
        raise ValueError("Validation sequence length must be >= 2 and token cap must be positive")
    spec = parse_eval_dataset_spec(dataset_spec)
    model_max = int(getattr(model.base_model.config, "max_position_embeddings", sequence_length + 1) or (sequence_length + 1))
    chunk_size = max(1, min(int(sequence_length), model_max))
    token_limit = max(1, int(max_tokens))
    context = min(max(0, model.depth_config.conditioning_tokens-1), chunk_size-1)

    def score(ids, progress):
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        start = min(max(0, model.depth_config.conditioning_tokens - 1), x.shape[1] - 2)
        logits, metrics = score_logits(model, x[:, :-1], start=start, progress=progress)
        n = x.shape[1] - 1 - start
        return {"nll_sum": float(likelihood_loss(logits, x[:, start+1:]).cpu()) * n,
                "tokens": n, "metrics": metrics}

    pool = EvaluationWorkerPool(device, {"validation": score}, seed, progress_interval)

    def coordinate(pool):
        examples_seen = 0

        def chunks():
            nonlocal examples_seen
            # One canonical stream: pack before distributing. A per-rank token
            # cap or document sharding would alter boundaries and scored targets.
            ds = load_managed_stream(spec, hf_token, cache_all, cache_dir,
                                     download_workers=download_workers, prefetch_shards=prefetch_shards)
            rows = iter(ds)
            buffer, planned = [], 0
            eos = tokenizer.eos_token_id
            try:
                for row in rows:
                    text = row.get(spec.text_field)
                    if not isinstance(text, str) or not text.strip():
                        continue
                    examples_seen += 1
                    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
                    if eos is not None:
                        ids.append(int(eos))
                    buffer.extend(int(t) for t in ids)
                    while len(buffer) >= chunk_size + 1 and planned < token_limit:
                        want = min(chunk_size, token_limit - planned + context)
                        if len(buffer) < want + 1:
                            break
                        ids = buffer[:want+1]
                        del buffer[:want]
                        planned += want - min(max(0, model.depth_config.conditioning_tokens-1), want-1)
                        yield ids
                    if planned >= token_limit:
                        break
                if planned < token_limit and len(buffer) >= 2:
                    want = min(len(buffer)-1, token_limit-planned+context)
                    yield buffer[:want+1]
            finally:
                close = getattr(rows, "close", None)
                if close is not None:
                    close()

        total_nll, total_scored = 0.0, 0
        routing_sums, routing_weights = {}, {}
        with EvaluationProgress(progress_label, token_limit, "tokens", progress_interval) as progress:
            for _, result in pool.map("validation", chunks(), progress):
                n = result["tokens"]
                total_nll += result["nll_sum"]
                total_scored += n
                progress.advance(n)
                for key, value in result["metrics"].items():
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        if key.startswith("work/"):
                            routing_sums[key] = routing_sums.get(key, 0.0) + float(value)
                            routing_weights[key] = 1
                        else:
                            routing_sums[key] = routing_sums.get(key, 0.0) + float(value) * n
                            routing_weights[key] = routing_weights.get(key, 0) + n
        if total_scored == 0:
            raise RuntimeError("Validation dataset produced no scoreable tokens")
        nll = total_nll / total_scored
        return {"dataset": dataclasses.asdict(spec), "dataset_spec": dataset_spec,
                "examples_seen": examples_seen, "tokens": total_scored,
                "sequence_length": chunk_size, "requested_sequence_length": int(sequence_length),
                "requested_max_tokens": int(max_tokens),
                "scoring_mode": getattr(model, "scoring_mode", "parallel"),
                "conditioning_tokens": model.depth_config.conditioning_tokens,
                "nll": nll, "perplexity": math.exp(nll) if nll < 80.0 else float("inf"),
                "routing": {k: routing_sums[k] / max(1, routing_weights[k]) for k in sorted(routing_sums)},
                "evaluation_parallelism": pool.metadata()}

    return pool.run(coordinate)


class _TBoltHarnessAdapterBase:
    def _init_adapter(self, model: DepthCausalLM, tokenizer: Any,
                      device: torch.device, max_length: Optional[int], max_gen_toks: int,
                      batch_size: int = 1, progress_interval: float = 30.0) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._device = device
        configured = int(getattr(model.base_model.config, "max_position_embeddings", 2048) or 2048)
        self._max_length = int(max_length or configured)
        self._max_gen_toks = int(max_gen_toks)
        self._batch_size = positive_batch_size(batch_size)
        self._progress_interval = evaluation_progress_interval(progress_interval)
        self._scoring_progress = None
        self._evaluation_pool = None

    @contextmanager
    def _progress_stage(self, stage, total):
        previous = self._scoring_progress
        try:
            with EvaluationProgress(stage, total, interval=self._progress_interval) as progress:
                self._scoring_progress = progress
                yield progress
        finally:
            self._scoring_progress = previous

    @property
    def eot_token_id(self) -> int:
        tid = self.tokenizer.eos_token_id
        if tid is None:
            tid = self.tokenizer.bos_token_id
        if tid is None:
            raise RuntimeError("Tokenizer has neither EOS nor BOS token")
        return int(tid)

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    def tok_encode(self, string: str, **_: Any) -> List[int]:
        return list(self.tokenizer.encode(string, add_special_tokens=False))

    def tok_decode(self, tokens: Sequence[int], **_: Any) -> str:
        return self.tokenizer.decode(list(tokens), skip_special_tokens=False)

    def _forward_logits(self, ids: Sequence[int], start: int = 0, last_only: bool = False, scoring_state=None) -> torch.Tensor:
        if not ids:
            ids = [self.eot_token_id]
        x = torch.tensor(list(ids), dtype=torch.long, device=self._device).unsqueeze(0)
        logits, _ = score_logits(self.model, x, start=start, last_only=last_only,
                                 scoring_state=scoring_state, progress=self._scoring_progress,
                                 collect_metrics=False)
        return logits.detach().float()[0]

    def _score_pair(self, context: str, continuation: str) -> Tuple[float, bool]:
        ctx = self.tok_encode(context) or [self.eot_token_id]
        cont = self.tok_encode(continuation)
        if not cont:
            return 0.0, True
        if len(cont) <= self._max_length:
            ctx = ctx[-max(1, self._max_length + 1 - len(cont)):]
            seq = ctx + cont
            selected = self._forward_logits(seq[:-1], start=len(ctx) - 1)
            targets = torch.tensor(cont, dtype=torch.long, device=self._device)
            ll = F.log_softmax(selected, dim=-1).gather(-1, targets.unsqueeze(-1)).sum()
            greedy = bool(torch.equal(selected.argmax(-1), targets))
            return float(ll.cpu()), greedy
        prefix = list(ctx)
        total = 0.0
        greedy = True
        history=None
        for target in cont:
            if len(prefix)>self._max_length: history=None
            last = self._forward_logits(prefix[-self._max_length:], last_only=True,scoring_state=history)[-1]
            history = self.model.capture_scoring_state()
            total += float(F.log_softmax(last, dim=-1)[int(target)].cpu())
            greedy = greedy and int(last.argmax().item()) == int(target)
            prefix.append(int(target))
        return total, greedy

    def _score_equal_length_batch(self, items: Sequence[Any]) -> List[Tuple[float, bool]]:
        # Each item is (input_ids, continuation_start, continuation_ids).
        # Equal lengths avoid introducing padding into the routed model.
        x = torch.tensor([item[0] for item in items], dtype=torch.long, device=self._device)
        # Strict groups share their continuation boundary as well as length.
        # Single-forward models retain length-only grouping for throughput.
        strict = (getattr(self.model, "scoring_mode", "causal-prefix") == "causal-prefix"
                  and self.model.requires_prefix_scoring)
        start = min(item[1] for item in items)
        if strict and any(item[1] != start for item in items):
            raise ValueError("Likelihood batches must share a continuation boundary")
        logits, _ = score_logits(self.model, x, start=start, progress=self._scoring_progress,
                                 collect_metrics=False)
        values = []
        for row, (_, boundary, cont) in enumerate(items):
            offset = boundary - start
            selected = logits[row, offset:offset + len(cont)].detach().float()
            targets = torch.tensor(cont, dtype=torch.long, device=self._device)
            ll = F.log_softmax(selected, dim=-1).gather(-1, targets.unsqueeze(-1)).sum()
            values.append((float(ll.cpu()), bool(torch.equal(selected.argmax(-1), targets))))
        return values

    def _score_job(self, job, progress):
        previous = self._scoring_progress
        self._scoring_progress = progress
        try:
            kind = job["kind"]
            if kind == "batch":
                group = job["items"]
                values = self._score_equal_length_batch([item for _, item in group])
                return [(index, value) for (index, _), value in zip(group, values)]
            index, args = job["index"], job["args"]
            if kind == "pair":
                value = self._score_pair(*args)
            elif kind == "rolling":
                value = self._score_rolling(str(args[0]))
            elif kind == "generate":
                value = self._generate_one(*args)
            else:
                raise ValueError(f"Unknown downstream work kind: {kind}")
            return [(index, value)]
        finally:
            self._scoring_progress = previous

    def _map_jobs(self, jobs, progress):
        pool = self._evaluation_pool
        if pool is None:
            pool = EvaluationWorkerPool(self._device, {"harness": self._score_job},
                                        progress_interval=self._progress_interval)
            if pool.world_size != 1:
                raise RuntimeError("Distributed Harness requires evaluate_downstream_tasks")
        return pool.map("harness", jobs, progress)

    def loglikelihood(self, requests: Sequence[Any]) -> List[Tuple[float, bool]]:
        with self._progress_stage("downstream/loglikelihood", len(requests)) as progress:
            out = [(0.0, True)] * len(requests)

            def jobs():
                pending: Dict[Tuple[int, int], List[Any]] = {}
                strict = (getattr(self.model, "scoring_mode", "causal-prefix") == "causal-prefix"
                          and self.model.requires_prefix_scoring)
                for index, req in enumerate(requests):
                    context, continuation = map(str, req.args)
                    ctx = self.tok_encode(context) or [self.eot_token_id]
                    cont = self.tok_encode(continuation)
                    if not cont:
                        progress.advance()
                        continue
                    if self._batch_size == 1 or len(cont) > self._max_length or self.model.uses_request_history:
                        yield {"kind": "pair", "index": index, "args": (context, continuation)}
                        continue
                    ctx = ctx[-max(1, self._max_length + 1 - len(cont)):]
                    ids = (ctx + cont)[:-1]
                    key = (len(ids), len(ctx)-1 if strict else 0)
                    group = pending.setdefault(key, [])
                    group.append((index, (ids, len(ctx)-1, cont)))
                    if len(group) == self._batch_size:
                        # Dispatch the complete original batch; never repartition
                        # requests before length/boundary grouping.
                        yield {"kind": "batch", "items": pending.pop(key)}
                for key in list(pending):
                    yield {"kind": "batch", "items": pending.pop(key)}

            for _, scored in self._map_jobs(jobs(), progress):
                for index, value in scored:
                    out[index] = value
                progress.advance(len(scored))
            for req, value in zip(requests, out):
                try:
                    self.cache_hook.add_partial("loglikelihood", req.args, value)
                except Exception:
                    pass
            return out

    def _score_rolling(self, text):
        ids = self.tok_encode(text)
        total = 0.0
        prefix = [self.eot_token_id]
        for pos in range(0, len(ids), self._max_length):
            cont = ids[pos:pos + self._max_length]
            ctx = prefix[-max(1, self._max_length + 1 - len(cont)):]
            seq = ctx + cont
            selected = self._forward_logits(seq[:-1], start=len(ctx) - 1)
            targets = torch.tensor(cont, dtype=torch.long, device=self._device)
            total += float(F.log_softmax(selected, dim=-1).gather(-1, targets.unsqueeze(-1)).sum().cpu())
            prefix.extend(cont)
        return (total,)

    def loglikelihood_rolling(self, requests: Sequence[Any]) -> List[Tuple[float]]:
        with self._progress_stage("downstream/loglikelihood_rolling", len(requests)) as progress:
            out = [None] * len(requests)
            jobs = ({"kind": "rolling", "index": i, "args": (str(req.args[0]),)}
                    for i, req in enumerate(requests))
            for _, scored in self._map_jobs(jobs, progress):
                for index, value in scored:
                    out[index] = value
                progress.advance(len(scored))
            for req, value in zip(requests, out):
                try:
                    self.cache_hook.add_partial("loglikelihood_rolling", req.args, value)
                except Exception:
                    pass
            return out

    def _generate_one(self, context, gen_kwargs):
        gen_kwargs = dict(gen_kwargs or {})
        until = gen_kwargs.get("until", [])
        if isinstance(until, str):
            until = [until]
        max_new = int(gen_kwargs.get("max_gen_toks", self._max_gen_toks))
        ids = self.tok_encode(str(context)) or [self.eot_token_id]
        generated: List[int] = []
        text = ""
        history = None
        for _ in range(max_new):
            if len(ids) > self._max_length:
                history = None
            next_id = int(self._forward_logits(ids[-self._max_length:], last_only=True, scoring_state=history)[-1].argmax().item())
            history = self.model.capture_scoring_state()
            ids.append(next_id)
            generated.append(next_id)
            text = self.tok_decode(generated)
            stop_positions = [text.find(str(stop)) for stop in until if str(stop) and text.find(str(stop)) >= 0]
            if stop_positions:
                text = text[:min(stop_positions)]
                break
            if next_id == self.eot_token_id:
                break
        return text

    def generate_until(self, requests: Sequence[Any]) -> List[str]:
        with self._progress_stage("downstream/generate_until", len(requests)) as progress:
            out = [None] * len(requests)
            jobs = ({"kind": "generate", "index": i,
                     "args": (str(req.args[0]), dict(req.args[1] or {}))}
                    for i, req in enumerate(requests))
            for _, scored in self._map_jobs(jobs, progress):
                for index, value in scored:
                    out[index] = value
                progress.advance(len(scored))
            for req, value in zip(requests, out):
                try:
                    self.cache_hook.add_partial("generate_until", req.args, value)
                except Exception:
                    pass
            return out



def make_lm_eval_adapter(model: DepthCausalLM, tokenizer: Any,
                         device: torch.device, max_length: Optional[int], max_gen_toks: int,
                         batch_size: int = 1, progress_interval: float = 30.0) -> Any:
    try:
        from lm_eval.api.model import LM
    except ImportError as e:
        raise RuntimeError('Install LM Evaluation Harness: pip install "lm_eval[hf]"') from e

    class TBoltHarnessLM(_TBoltHarnessAdapterBase, LM):
        def __init__(self) -> None:
            LM.__init__(self)
            self._init_adapter(model, tokenizer, device, max_length, max_gen_toks,
                               batch_size, progress_interval)
    return TBoltHarnessLM()


def evaluate_downstream_tasks(model: DepthCausalLM, tokenizer: Any,
                              device: torch.device, tasks: Sequence[str],
                              num_fewshot: Optional[int], limit: Optional[float],
                              max_length: Optional[int], max_gen_toks: int,
                              seed: int, batch_size: int = 1,
                              progress_interval: float = 30.0) -> Dict[str, Any]:
    batch_size = positive_batch_size(batch_size)
    adapter = _evaluation_all_ranks(device, "Harness adapter setup", lambda: make_lm_eval_adapter(
        model, tokenizer, device, max_length, max_gen_toks, batch_size, progress_interval))
    pool = EvaluationWorkerPool(device, {"harness": adapter._score_job}, seed, progress_interval)
    adapter._evaluation_pool = pool

    def coordinate(pool):
        import lm_eval
        # Harness sees one logical evaluator. It must not independently shard
        # requests: the adapter preserves its complete original scoring batches.
        result = lm_eval.simple_evaluate(
            model=adapter, tasks=list(tasks), task_manager=_cache_first_harness_manager(),
            num_fewshot=num_fewshot, batch_size=batch_size, limit=limit,
            log_samples=False, random_seed=seed, numpy_random_seed=seed,
            torch_random_seed=seed, fewshot_random_seed=seed)
        result = {} if result is None else (result.to_dict() if hasattr(result, "to_dict") else dict(result))
        result["evaluation_parallelism"] = pool.metadata()
        return result

    return pool.run(coordinate)



def _configure_evaluation_cache(args):
    args.hf_token = configure_dataset_cache(args.dataset_cache_dir, args.hf_token)


def evaluate_checkpoint(args: argparse.Namespace) -> None:
    """Launch replicas on selected devices, or join an external torchrun group."""
    if args.num_devices < 1 or args.distributed_timeout_seconds < 1:
        raise ValueError("Device count and distributed timeout must be positive")
    kind = _device_kind(args.device)
    _configure_npu_attention(args, kind)
    if args.num_devices > 1 and "LOCAL_RANK" not in os.environ:
        if args.device not in (None, kind):
            raise ValueError("Multi-device evaluation requires --device cuda, npu or cpu without an index")
        if kind != "cpu" and args.num_devices > getattr(torch, kind).device_count():
            raise ValueError(f"Requested {args.num_devices} devices; only {getattr(torch, kind).device_count()} {kind} devices are visible")
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nnodes=1", f"--nproc-per-node={args.num_devices}", "--max-restarts=0",
                   str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(command))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(args.local_rank)))
    if args.num_devices > 1 and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != args.num_devices:
        raise ValueError("--num-devices must match torchrun's local process count")
    if world_size > 1:
        if args.device not in (None, kind):
            raise ValueError("Distributed evaluation assigns devices by LOCAL_RANK; omit the device index")
        device = _select_device(f"{kind}:{local_rank}" if kind != "cpu" else "cpu")
        dist.init_process_group(backend={"cpu": "gloo", "cuda": "nccl", "npu": "hccl"}[kind],
                                init_method="env://", timeout=timedelta(seconds=args.distributed_timeout_seconds))
    else:
        device = _select_device(args.device)
    try:
        _evaluate_checkpoint_worker(args, device, rank, world_size)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()  # No barrier on the failure path.


def _evaluate_checkpoint_worker(args, device, rank, world_size):
    if args.validation_datasets and (args.validation_sequence_length < 2 or args.validation_max_tokens < 1):
        raise ValueError("Validation sequence length must be >= 2 and token cap must be positive")
    if rank == 0:
        print(f"[eval] Preparing datasets and loading checkpoint; workers={world_size}",
              file=sys.stderr, flush=True)
    _evaluation_all_ranks(device, "cache configuration", lambda: _configure_evaluation_cache(args))
    if args.cache_eval_datasets:
        _evaluation_all_ranks(device, "dataset cache", lambda: cache_evaluation_datasets(
            args.validation_datasets, "", args.hf_token, args.dataset_cache_dir,
            download_workers=args.dataset_download_workers,
            prefetch_shards=args.dataset_prefetch_shards) if rank == 0 else None)

    def load():
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        override = True if args.enforce_hard_budget else (False if args.disable_hard_budget else None)
        model, tokenizer, checkpoint = load_model_from_checkpoint(
            args.checkpoint, args.model, device, parse_dtype(args.dtype), args.hf_token,
            args.attn_implementation, override, args.model_layer_path, args.trust_remote_code)
        model.scoring_mode = args.scoring_mode
        model.configure_evaluation(json.loads(args.eval_method_options))
        return model, tokenizer, checkpoint

    model, tokenizer, checkpoint = _evaluation_all_ranks(device, "checkpoint loading", load)
    evaluation_options = json.loads(args.eval_method_options)
    result: Dict[str, Any] = {
        "comparison": comparison_metadata(model),
        "scoring_mode": args.scoring_mode,
        "validation_datasets": args.validation_datasets,
        "evaluation_options": evaluation_options,
        "training_totals": (checkpoint.get("extra") or {}).get("comparison_totals", {}),
        "training_plan": (checkpoint.get("extra") or {}).get("training_plan"),
        "calibration": model.calibration_metadata(),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "parameter_view": checkpoint.get("parameter_view", "standard"),
        "base_model": args.model or (checkpoint.get("extra") or {}).get("base_model"),
        "model_config": asdict(model.depth_config),
        "device": str(device),
        "dtype": args.dtype,
        "seed": int(args.seed),
        "eval_batch_size": int(args.eval_batch_size),
        "evaluation_parallelism": {"protocol": EVALUATION_DISTRIBUTION_PROTOCOL,
                                   "world_size": world_size, "batch_grouping": "preserved",
                                   "rng_protocol": "seed-operation-work-unit-v1"},
    }
    if args.resource_profile_file:
        result["resource_profile"] = profile_resources(
            model, tokenizer, args.resource_profile_file, device,
            args.resource_profile_max_length, args.resource_profile_samples,
            args.eval_progress_interval, seed=args.seed,
        )
    for key, namespace, spec, cap in validation_sources(args):
        with _evaluation_parameters_all_ranks(model, device, args.scoring_mode, args.seed):
            result[key] = evaluate_validation_nll(
                model, tokenizer, spec, args.hf_token, device,
                args.validation_sequence_length, cap,
                args.cache_eval_datasets, args.dataset_cache_dir,
                args.eval_progress_interval, progress_label=namespace, seed=args.seed,
                download_workers=args.dataset_download_workers,
                prefetch_shards=args.dataset_prefetch_shards,
            )
        if rank == 0:
            print(f"{namespace} NLL={result[key]['nll']:.6f} "
                  f"PPL={result[key]['perplexity']:.6f} "
                  f"tokens={result[key]['tokens']} dataset={spec}", flush=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if tasks and not args.skip_downstream:
        if rank == 0:
            print("[eval] Starting downstream evaluation; Harness prepares requests on rank 0",
                  file=sys.stderr, flush=True)
        result["downstream"] = evaluate_downstream_tasks(
            model, tokenizer, device, tasks, args.num_fewshot, args.limit,
            args.eval_max_length, args.max_gen_toks, args.seed, args.eval_batch_size,
            args.eval_progress_interval,
        )
    def write_result():
        if rank != 0:
            return
        out = Path(args.output_file)
        print("[eval] Scoring and aggregation complete; writing results", file=sys.stderr, flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_name(out.name + f".tmp-{os.getpid()}")
        try:
            temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            temporary.replace(out)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Wrote evaluation results to {out}", flush=True)

    _evaluation_all_ranks(device, "result writing", write_result)


# -----------------------------------------------------------------------------
# CLI and projection self-test
# -----------------------------------------------------------------------------

def configure_dataset_cache(cache_dir: Optional[str], hf_token: Optional[str]) -> Optional[str]:
    # Set before importing Datasets/Harness (or Transformers) so task downloads
    # and our own builders use the same cache. This is a process-wide setting.
    if cache_dir:
        root = Path(cache_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ["HF_DATASETS_CACHE"] = str(root)
        import datasets.config as dataset_config
        dataset_config.HF_DATASETS_CACHE = root
        dataset_config.DOWNLOADED_DATASETS_PATH = root / "downloads"
    hf_token = normalize_hf_token(hf_token)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    elif "HF_TOKEN" in os.environ and normalize_hf_token(os.environ["HF_TOKEN"]) is None:
        os.environ.pop("HF_TOKEN", None)
    return hf_token


def _log_dataset_cache_summary(ds: Any, label: str) -> None:
    """Report prepared rows or cached shards without consuming an iterable."""
    try:
        rows = len(ds)
    except TypeError:
        # Raw Parquet stays iterable after caching its shards. Counting rows
        # would scan the whole corpus just for this log.
        files = getattr(ds, "_source_files", None)
        detail = f"{len(files)} Parquet shards for " if files is not None else ""
        print(f"Cached {detail}{label}; row count unavailable for iterable dataset",
              flush=True)
    else:
        print(f"Prepared {rows} rows for {label}", flush=True)


def cache_training_datasets(spec_string: str, hf_token: Optional[str],
                            cache_dir: Optional[str],
                            download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS,
                            prefetch_shards: int = 0) -> None:
    seen = set()
    for spec in parse_dataset_specs(spec_string):
        key = (spec.repo, spec.config, spec.split,
               str(Path(spec.parquet_dir).expanduser().resolve()) if spec.parquet_dir else None,
               spec.revision, tuple(spec.data_files or []))
        if key in seen:
            continue
        seen.add(key)
        print(f"Caching training dataset: {key}", flush=True)
        ds = load_managed_stream(spec, hf_token, cache_all=True, cache_dir=cache_dir,
                                 download_workers=download_workers, prefetch_shards=prefetch_shards)
        _log_dataset_cache_summary(ds, f"{spec.repo}/{spec.split}")
        del ds


def cache_evaluation_datasets(validation_datasets: Dict[str, str], tasks: str,
                              hf_token: Optional[str], cache_dir: Optional[str],
                              download_workers: int = DEFAULT_DATASET_DOWNLOAD_WORKERS,
                              prefetch_shards: int = 0) -> None:
    for name, source in validation_datasets.items():
        spec = parse_eval_dataset_spec(source)
        print(f"Caching validation dataset {name}: {spec.repo}/{spec.config}", flush=True)
        ds = load_managed_stream(spec, hf_token, cache_all=True, cache_dir=cache_dir,
                                 download_workers=download_workers, prefetch_shards=prefetch_shards)
        _log_dataset_cache_summary(ds, f"validation dataset {name}")
        del ds
    names = [name.strip() for name in tasks.split(",") if name.strip()]
    if names:
        try:
            from lm_eval.tasks import TaskManager, get_task_dict
        except ImportError as e:
            raise RuntimeError('Install LM Evaluation Harness: pip install "lm_eval[hf]"') from e
        print(f"Caching downstream datasets for: {', '.join(names)}", flush=True)
        # Task construction downloads/prepares its DatasetDict, including
        # evaluation and few-shot splits. Task groups expand to all leaf tasks.
        task_dict = _load_harness_tasks_cache_first(names)
        if not task_dict:
            raise RuntimeError("No downstream tasks resolved for caching")
        del task_dict
        print("Downstream dataset preparation completed", flush=True)


def cache_datasets_command(args: argparse.Namespace) -> None:
    if args.training_plan:
        plan = load_training_plan(args.training_plan)
        args.datasets = [source for stage in plan['stages'] for source in stage['datasets']]
    if not (args.cache_train_datasets or args.cache_eval_datasets):
        raise ValueError("Select --cache-train-datasets and/or --cache-eval-datasets")
    args.hf_token = configure_dataset_cache(args.dataset_cache_dir, args.hf_token)
    if args.cache_train_datasets:
        cache_training_datasets(args.datasets, args.hf_token, args.dataset_cache_dir,
                                download_workers=args.dataset_download_workers,
                                prefetch_shards=args.dataset_prefetch_shards)
    if args.cache_eval_datasets:
        cache_evaluation_datasets(args.validation_datasets, args.tasks,
                                  args.hf_token, args.dataset_cache_dir,
                                  download_workers=args.dataset_download_workers,
                                  prefetch_shards=args.dataset_prefetch_shards)
    print("Requested dataset caches are ready", flush=True)


def positive_batch_size(value: Any) -> int:
    try:
        size = int(value)
    except (TypeError, ValueError) as e:
        raise argparse.ArgumentTypeError("Evaluation batch size must be a positive integer") from e
    if size < 1:
        raise argparse.ArgumentTypeError("Evaluation batch size must be a positive integer")
    return size


def _projection_test_config(**settings):
    """Keep projection checks independent of the learned-teacher default."""
    return TBoltConfig(teacher_cost="power", teacher_update="fixed",
                      teacher_learnable="gamma,eta", teacher_normalization="auto",
                      teacher_affine_bounds=[], teacher_routing_weight=1.0,
                      teacher_lr=1e-3, **settings)


def global_budget_self_test() -> None:
    """Check cross-layer freedom, gradients, boundaries and hard completion."""
    torch.manual_seed(13)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    for K in (1, 2, 8):
        for L in (1, 4, 16):
            for rho_p, rho_c in ((0., 0.), (.5, .5), (.75, .75 * (K + 1) / 2), (.5, K / 2), (1., float(K))):
                cfg = _projection_test_config(max_executions=K, parameter_budget_ratio=rho_p,
                                  compute_budget_ratio=rho_c, budget_scope="global")
                ctl = TBoltController(L, cfg)
                ctl.begin_forward(mask, True)
                logits = torch.randn(L, *mask.shape, K + 1, requires_grad=True)
                plans = torch.stack([ctl.training_gate(logits[l], mask, l)[1] for l in range(L)])
                c = (plans * torch.arange(K + 1)).sum(-1)
                p = 1. - plans[..., 0]
                denom = L * mask.sum()
                assert torch.allclose((c * mask).sum() / denom, torch.tensor(rho_c), atol=3e-5)
                assert torch.allclose((p * mask).sum() / denom, torch.tensor(rho_p), atol=3e-5)
                assert torch.allclose(plans.sum(-1), torch.ones_like(p), atol=2e-6)
                assert plans.min() >= 0
                assert torch.all(plans[:, ~mask, 0] == 1)
                (plans.square().sum() + logits.sum() * 1e-7).backward()
                assert torch.isfinite(logits.grad).all()
                ctl.begin_forward(mask, False)
                actions = torch.stack([ctl.eval_actions(l, logits[l].detach(), mask)[2] for l in range(L)])
                goal_p = torch.floor(mask.sum(1).double() * L * rho_p + 1e-9).long()
                goal_c = torch.minimum(torch.floor(mask.sum(1).double() * L * rho_c + 1e-9).long(), K * goal_p)
                assert torch.equal((actions > 0).sum((0, 2)), goal_p)
                assert torch.equal(actions.sum((0, 2)), goal_c)
                assert torch.all(actions[:, ~mask] == 0)

    # Exactly feasible, heterogeneous layer plans must remain heterogeneous.
    # The first layer can use more than its old equal share, and the last can skip.
    cfg = _projection_test_config(max_executions=2, parameter_budget_ratio=.5, compute_budget_ratio=.75)
    ctl = TBoltController(4, cfg)
    valid = torch.ones(1, 4, dtype=torch.bool)
    distributions = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.], [1., 0., 0.]])
    ctl.begin_forward(valid, True)
    plans = torch.stack([ctl.project_layer_probabilities(l, distributions[l].expand(1, 4, 3), valid)[0]
                         for l in range(4)])
    assert torch.allclose(plans, distributions[:, None, None, :].expand_as(plans), atol=2e-6)
    # Fixed layer-only teacher scores now give nonzero allocation gradients;
    # their contribution is constant under the uniform per-layer control.
    for scope in ("global", "layer"):
        cfg = _projection_test_config(max_executions=2, parameter_budget_ratio=.5,
                          compute_budget_ratio=.75, budget_scope=scope)
        ctl = TBoltController(2, cfg)
        ctl.begin_forward(valid, True)
        logits = torch.log(torch.tensor([.5, .25, .25])).expand(2, 1, 4, 3).clone().requires_grad_()
        plans = [ctl.training_gate(logits[l], valid, l)[1] for l in range(2)]
        loss = .2 * plans[0][..., 0].mean() + .8 * plans[1][..., 0].mean()
        gradient = torch.autograd.grad(loss, logits, create_graph=True)[0]
        assert torch.isfinite(torch.autograd.grad(gradient.square().sum(), logits)[0]).all()
        if scope == "global":
            assert gradient.abs().max() > .01
        else:
            assert gradient.abs().max() < 1e-6
    print("GLOBAL_BUDGET_ALLOCATION_AND_HARD_COMPLETION_SELF_TEST_OK")


def projection_self_test() -> None:
    global_budget_self_test()
    torch.manual_seed(3)
    for K in [1, 2, 3, 8, 16]:
        candidate_pairs = [
            (0.50, 0.50),
            (0.75, 0.50),
            (1.50, 0.50),
            (min(3.0, float(K)), 1.0),
        ]
        for rho_c, rho_p in candidate_pairs:
            if (
                rho_c < rho_p
                or rho_c > K * rho_p
                or rho_c > K
            ):
                continue
            cfg = _projection_test_config(
                max_executions=K,
                compute_budget_ratio=rho_c,
                parameter_budget_ratio=rho_p,
            )
            ctl = TBoltController(4, cfg)
            logits = torch.randn(5, 23, K + 1, requires_grad=True)
            mask = torch.ones(5, 23, dtype=torch.bool)
            mask[1, -3:] = False
            raw = torch.softmax(logits, -1)
            proj, spread_p, spread_c = ctl.project_probabilities(raw, mask)
            valid = mask.float()
            denom = valid.sum()
            c = ctl.action_compute_cpu
            q = ctl.action_parameter_cpu
            C = ((proj * c).sum(-1) * valid).sum() / denom
            P = ((proj * q).sum(-1) * valid).sum() / denom
            assert torch.allclose(proj.sum(-1), torch.ones_like(valid), atol=2e-5)
            assert torch.allclose(C, torch.tensor(rho_c), atol=2e-4), (K, rho_c, C)
            assert torch.allclose(P, torch.tensor(rho_p), atol=2e-4), (K, rho_p, P)
            # Include a tiny raw-router term so boundary targets whose
            # projected policy is constant still exercise autograd.
            (
                proj[..., -1].sum()
                + spread_p
                + spread_c
                + 1e-6 * raw[..., 1:].sum()
            ).backward()
            assert torch.isfinite(logits.grad).all()

    # Regression test for the training failure mode: almost all positive mass
    # is initially assigned to execute-once. The endpoint-supported repair must
    # still reach the requested interior target without non-finite
    # probabilities or gradients.
    collapsed_cfg = _projection_test_config(
        max_executions=8,
        compute_budget_ratio=1.50,
        parameter_budget_ratio=0.75,
    )
    collapsed_ctl = TBoltController(1, collapsed_cfg)
    collapsed_logits = torch.full((2, 17, 9), -18.0, dtype=torch.float32)
    collapsed_logits[..., ACTION_ONCE] = 0.0
    collapsed_logits.requires_grad_()
    collapsed_mask = torch.ones(2, 17, dtype=torch.bool)
    collapsed_raw = torch.softmax(collapsed_logits, dim=-1)
    collapsed_proj, collapsed_spread_p, collapsed_spread_c = (
        collapsed_ctl.project_probabilities(collapsed_raw, collapsed_mask)
    )
    collapsed_valid = collapsed_mask.float()
    collapsed_denom = collapsed_valid.sum()
    collapsed_c = (
        (collapsed_proj * collapsed_ctl.action_compute_cpu).sum(-1)
        * collapsed_valid
    ).sum() / collapsed_denom
    collapsed_p = (
        (collapsed_proj * collapsed_ctl.action_parameter_cpu).sum(-1)
        * collapsed_valid
    ).sum() / collapsed_denom
    assert torch.isfinite(collapsed_proj).all()
    assert torch.isfinite(collapsed_spread_p)
    assert torch.isfinite(collapsed_spread_c)
    assert torch.allclose(collapsed_c, torch.tensor(1.50), atol=2e-4)
    assert torch.allclose(collapsed_p, torch.tensor(0.75), atol=2e-4)
    (
        collapsed_proj[..., -1].sum()
        + 1e-6 * collapsed_raw[..., 1:].sum()
    ).backward()
    assert torch.isfinite(collapsed_logits.grad).all()

    # Infeasible equality targets must fail fast instead of silently becoming
    # one-sided upper bounds.
    try:
        _projection_test_config(
            max_executions=8,
            compute_budget_ratio=0.40,
            parameter_budget_ratio=0.80,
        ).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("infeasible resource targets were accepted")

    # ReZero configuration must validate for arbitrary K and initialize with
    # a zero nominal extra-recursion scale by default.
    rezero_cfg = _projection_test_config(
        max_executions=8,
        recursive_residual_scaling="learnable_rezero",
        recursive_residual_learnable_init=0.0,
    )
    rezero_cfg.validate()
    assert rezero_cfg.recursive_residual_scale(2) == 0.0

    # Verify the survival-space consistency loss and signed, budget-normalized
    # equality-mismatch losses on a small differentiable routing example.
    cfg = _projection_test_config(
        max_executions=2,
        compute_budget_ratio=0.75,
        parameter_budget_ratio=0.50,
    )
    ctl = TBoltController(1, cfg)
    mask = torch.ones(1, 2, dtype=torch.bool)
    ctl.begin_forward(mask, training=True)
    logits = torch.tensor(
        [[[0.0, 0.2, 1.2], [0.0, 0.4, 1.0]]],
        dtype=torch.float32, requires_grad=True,
    )
    raw, proj, _gate, actions, spread_p, spread_c = ctl.training_gate(logits, mask)
    zeros = torch.zeros(cfg.max_executions + 1)
    depth_mask = torch.ones(cfg.max_executions + 1, dtype=torch.bool)
    ctl.record(
        layer_idx=0, raw_probs=raw, probs=proj, hard_actions=actions,
        block_influence=torch.full((1, 2), 0.5), valid_mask=mask,
        projection_spread_p=spread_p, projection_spread_c=spread_c, dense_passes=2,
        hidden_cosine_drift=zeros, hidden_relative_drift=zeros,
        hidden_update_ratio=zeros, hidden_norm_ratio=zeros,
        diagnostic_depth_mask=depth_mask,
    )
    stats = ctl.finalize()
    manual_c = (
        (stats.raw_expected_compute_ratio - cfg.compute_budget_ratio)
        / cfg.compute_budget_ratio
    ).square()
    manual_p = (
        (stats.raw_expected_parameter_ratio - cfg.parameter_budget_ratio)
        / cfg.parameter_budget_ratio
    ).square()
    assert torch.allclose(stats.compute_budget_loss, manual_c, atol=1e-7)
    assert torch.allclose(stats.parameter_budget_loss, manual_p, atol=1e-7)
    projected_c = ((proj * ctl.action_compute_cpu).sum(-1) * mask.float()).sum() / mask.float().sum()
    projected_p = ((proj * ctl.action_parameter_cpu).sum(-1) * mask.float()).sum() / mask.float().sum()
    assert torch.allclose(projected_c, torch.tensor(cfg.compute_budget_ratio), atol=2e-5)
    assert torch.allclose(projected_p, torch.tensor(cfg.parameter_budget_ratio), atol=2e-5)
    raw_surv = ctl._survival_from_probs(raw)
    proj_surv = ctl._survival_from_probs(proj).detach()
    manual_surv = ((raw_surv - proj_surv).square() * mask.float().unsqueeze(-1)).sum()
    manual_surv = manual_surv / (mask.float().sum() * cfg.max_executions)
    assert torch.allclose(stats.survival_consistency_loss, manual_surv, atol=1e-7)
    stats.survival_consistency_loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.norm()) > 0.0

    print("ARBITRARY_RECURSION_EXACT_RESOURCE_CALIBRATION_SELF_TEST_OK")
    print("LEARNABLE_REZERO_CONFIG_SELF_TEST_OK")
    print("SURVIVAL_CONSISTENCY_AND_NORMALIZED_TARGET_SELF_TEST_OK")


def buddy_prior_command(args):
    """Calibrate on explicit JSONL or the shared training stream; record extra work."""
    plan = load_training_plan(args.training_plan) if args.training_plan else None
    if plan:
        if args.calibration_file:
            raise ValueError('Use either --training-plan or --calibration-file')
        args.datasets = plan['stages'][0]['datasets']
    if not args.datasets and not args.calibration_file:
        raise ValueError('Specify --datasets, --training-plan or --calibration-file')
    args.hf_token = configure_dataset_cache(args.dataset_cache_dir, args.hf_token)
    from transformers import AutoTokenizer
    fraction = args.teacher_tune_fraction
    if not math.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError("--teacher-tune-fraction must be finite and in [0,1)")
    partition = DocumentPartition(fraction, args.teacher_tune_seed, "train") if fraction else None
    if partition is not None and args.calibration_file:
        raise ValueError("Automatic document partition requires --datasets, not --calibration-file")
    random.seed(args.seed); torch.manual_seed(args.seed)
    device=_select_device(args.device)
    tokenizer=_hf_from_pretrained(AutoTokenizer.from_pretrained,args.model,token=args.hf_token)
    if plan:
        prior_args = copy.copy(args)
        prior_args.sequence_length, prior_args.batch_size, prior_args.target_protocol = args.max_length, 1, 'next-token'
        args.datasets = resolve_plan_runtime({'stages': plan['stages'][:1]}, prior_args, tokenizer, partition, 1)[0]['train_sources']
    cfg = MODEL_CLASSES["buddy"].prior_calibration_config(
        initialization=args.initialization, initialization_std=args.initialization_std,
        initialization_recipe=args.initialization_recipe,
        feature_layer=args.feature_layer,
    )
    model=load_pretrained_model(args.model,cfg,torch_dtype=parse_dtype(args.dtype),
        attn_implementation=args.attn_implementation,token=args.hf_token).to(device)
    attach_meter(model)
    work={'forward_matmul_flops':0.}
    def collect(module, inputs, output):
        if output is not None:
            work['forward_matmul_flops']+=output.stats.comparison_metrics['work/forward_matmul_flops']
    handle=model.register_forward_hook(collect)
    dataset=None; source_hash=None; source_spec=None
    if args.calibration_file:
        source=Path(args.calibration_file).read_bytes();source_hash=hashlib.sha256(source).hexdigest()
        def batches():
            count=0
            for line in source.decode('utf-8').splitlines():
                if not line.strip(): continue
                record=json.loads(line)
                if isinstance(record,str): ids=tokenizer(record,add_special_tokens=False)['input_ids']
                elif isinstance(record,dict) and isinstance(record.get('text'),str): ids=tokenizer(record['text'],add_special_tokens=False)['input_ids']
                elif isinstance(record,dict) and isinstance(record.get('input_ids'),list): ids=record['input_ids']
                else: raise ValueError('Calibration JSONL requires text or input_ids records')
                if len(ids)<2 or any(type(i) is not int or not 0<=i<model.base_model.config.vocab_size for i in ids):
                    raise ValueError('Calibration requires at least two valid token IDs')
                x=torch.tensor([ids[:args.max_length+1]],device=device,dtype=torch.long)
                yield {'input_ids':x[:,:-1],'next_token_labels':x[:,1:]}
                count+=1
                if count==args.samples: return
    else:
        source_spec=args.datasets
        dataset=MixedPackedPretrainingDataset(parse_dataset_specs(args.datasets),tokenizer,args.max_length,
            args.seed,args.hf_token,args.cache_train_datasets,args.dataset_cache_dir,0,1,'next-token',
            partition=partition, download_workers=args.dataset_download_workers,
            prefetch_shards=args.dataset_prefetch_shards)
        def batches():
            iterator=iter(dataset)
            for _ in range(args.samples):
                yield {k:v[None].to(device) for k,v in next(iterator).items()}
    try:
        result = model.calibrate_prior_artifact(
            batches(), args.kind, scope=args.scope, normalization=args.normalization,
            taylor_aggregation=args.taylor_aggregation, include_norms=not args.exclude_norms,
            base_model=args.model, seed=args.seed, source_sha256=source_hash,
            datasets=source_spec, max_length=args.max_length, dtype=args.dtype,
            attn_implementation=args.attn_implementation, work=work,
        )
    finally:
        handle.remove()
        if dataset is not None: dataset.close()
    if partition is not None:
        result["data_partition"] = partition.signature()
    path=Path(args.output_file);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


def add_validation_datasets_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--validation-datasets", type=parse_validation_datasets,
                        default=DEFAULT_VALIDATION_DATASETS,
                        help="Semicolon-separated name=repo::config::split::text_field[::parquet_dir] sources. "
                             "Defaults to wikitext=WikiText-2 and fineweb=FineWeb sample-10BT. "
                             "Empty string skips validation in evaluate/cache; enabled training checks need at least one source.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser(
        "train",
        allow_abbrev=False,
        help="Continually pretrain a pretrained causal LM with the selected depth model.",
    )
    train_p.add_argument("--method", choices=METHODS, default="tbolt", help="tbolt selects T-BOLT")
    train_p.add_argument("--comparison-category", default="")
    train_p.add_argument("--comparison-compute-target", type=float, default=None,
                         help="Compute target relative to Dense; reporting only, not an enforced compute budget")
    train_p.add_argument("--comparison-active-parameter-target", type=float, default=None,
                         help="Reporting target for parameter-weighted logical decoder usage")
    train_p.add_argument("--method-options", dest="method_options", default="{}", help="JSON object or JSON file of method-specific controls; see README.md")
    train_p.add_argument("--initialization", choices=["pretrained", "random"], default="pretrained")
    train_p.add_argument("--initialization-recipe", choices=["hf", "ponderlm2"], default="hf",
                         help="Shared scratch recipe for all methods; ponderlm2 requires a Llama backbone and random initialization")
    train_p.add_argument("--conditioning-tokens", type=int, default=0, help="Mask prompt-internal training targets equally for every method; required by request-mode BUDDY")
    train_p.add_argument("--buddy-prior-file", default=None,
                         help="Explicit buddy-prior JSON; embeds normalized scores and calibration provenance in checkpoint config")
    train_p.add_argument("--buddy-router-checkpoint", default=None,
                         help="Exported BUDDY router checkpoint to initialize a separate predictor stage; retain for resume")
    train_p.add_argument("--initialization-std", type=float, default=None,
                         help="Shared scratch Linear/Embedding std; requires --initialization random. Use 0.006 for the X-MoD source distribution.")
    train_p.add_argument("--target-protocol", choices=["next-token", "shifted-labels"], default="next-token",
                         help="next-token supplies separate targets; conditioning masks apply equally to every method")
    train_p.add_argument(
        "--model",
        dest="model",
        default="LiquidAI/LFM2.5-350M-Base",
        metavar="MODEL_ID_OR_PATH",
        help=(
            "Hugging Face model ID or local pretrained checkpoint. LFM2.5-350M-Base "
            "is the default; SmolLM2-360M, Qwen3.5-0.8B, and other "
            "AutoModelForCausalLM-compatible models are supported."
        ),
    )
    train_p.add_argument(
        "--model-layer-path",
        dest="model_layer_path",
        default=None,
        help=(
            "Optional dotted path to the decoder-layer ModuleList inside the "
            "loaded model, e.g. model.layers or transformer.h. If omitted, "
            "the loader tries common Hugging Face paths automatically."
        ),
    )
    train_p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help=(
            "Allow custom model/tokenizer code from the model repository. "
            "Use only for repositories that require it."
        ),
    )
    train_p.add_argument("--training-plan", default=None,
                         help="JSON stage plan overriding --datasets/--max-steps, preserving optimizer/schedules by default.")
    train_p.add_argument("--datasets", default=DEFAULT_DATASETS_SPEC,
                         help="Semicolon-separated repo::config::weight::split::text_field[::parquet_dir] sources; a local folder overrides Hub loading for that source.")
    train_p.add_argument("--cache-train-datasets", action="store_true",
                         help="Bulk-cache configured raw training shards before training; tokenize only during consumption.")
    train_p.add_argument("--dataset-cache-dir", default=None)
    train_p.add_argument("--dataset-download-workers", type=positive_download_workers,
                        default=DEFAULT_DATASET_DOWNLOAD_WORKERS,
                        help="Concurrent shard downloads for bulk caching or each prefetch iterator (default: 8; 1 is serial).")
    train_p.add_argument("--dataset-prefetch-shards", type=nonnegative_prefetch_shards, default=0,
                        help="Future Hub Parquet shards per training/tuning/validation stream (default: 0, serial). "
                             "Bulk caching uses N+1-file snapshot windows, or a workers-sized window at 0. Schema probes stay sequential.")
    train_p.add_argument("--hf-token", type=normalize_hf_token,
                         default=normalize_hf_token(os.environ.get("HF_TOKEN")),
                         help="Hugging Face token; blank values use normal environment/cached-login lookup.")
    train_p.add_argument("--sequence-length", type=int, default=1024)
    train_p.add_argument("--batch-size", type=int, default=1, help="Sequences per device/microbatch.")
    train_p.add_argument("--num-devices", dest="num_devices", type=int, default=1,
                         help="Local accelerator count (CUDA or NPU). Values >1 launch torchrun; DeepSpeed also uses torchrun for one GPU. External torchrun is supported.")
    train_p.add_argument("--local-rank", dest="local_rank", type=int, default=0,
                         help=argparse.SUPPRESS)
    train_p.add_argument("--distributed-timeout-seconds", type=int, default=1800,
                         help="Distributed collective timeout, including checkpoint/cache waits.")
    train_p.add_argument("--zero-stage", type=int, choices=[0, 1, 2, 3], default=0,
                         help="0: native DDP; 1: native optimizer sharding; 2/3: DeepSpeed gradient/parameter sharding (CUDA, --optimizer adamw).")
    train_p.add_argument("--zero-offload-optimizer", choices=["none", "cpu"], default="none",
                         help="Move optimizer state/computation to CPU with DeepSpeed stage 2/3.")
    train_p.add_argument("--zero-offload-parameters", choices=["none", "cpu"], default="none",
                         help="Offload parameter shards to CPU (DeepSpeed stage 3 only).")
    train_p.add_argument("--zero-pin-memory", action="store_true",
                         help="Use pinned CPU memory for offload transfers; increases locked host RAM.")
    train_p.add_argument("--zero-bucket-size", type=int, default=5000000,
                         help="DeepSpeed communication bucket size in elements; default 5 million prioritizes memory.")
    train_p.add_argument("--activation-checkpointing", action="store_true",
                         help="Recompute each base decoder execution during backward to save activation memory.")
    train_p.add_argument("--ddp-bucket-cap-mb", type=float, default=25.0,
                         help="DDP communication bucket cap in MiB; gradient bucket views are enabled.")
    train_p.add_argument("--gradient-accumulation-steps", type=int, default=8,
                         help="Fixed accumulation count, or the cap when using an accumulation schedule.")
    train_p.add_argument("--gradient-accumulation-schedule", choices=["constant", "linear"], default="constant",
                         help="Opt-in linear growth at optimizer boundaries; constant preserves fixed accumulation.")
    train_p.add_argument("--gradient-accumulation-start", type=int, default=1,
                         help="Initial microbatches per optimizer update for linear accumulation (must be <= cap).")
    train_p.add_argument("--gradient-accumulation-warmup-updates", type=int, default=1000,
                         help="Completed optimizer updates before linear accumulation reaches its cap.")
    train_p.add_argument("--max-steps", type=int, default=10000)
    train_p.add_argument(
        "--resume-from-checkpoint",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume model, optimizer, global step and per-rank data/RNG state from a saved "
            "checkpoint-<step>.pt. Training continues until --max-steps."
        ),
    )
    train_p.add_argument("--seed", type=int, default=1234)
    train_p.add_argument(
        "--reset-optimizer-on-resume", action="store_true",
        help=("With --resume-from-checkpoint, keep model/step/data/RNG but reset ALL "
              "optimizer states using the current --optimizer, learning rates and "
              "other optimizer settings. Native ZeRO stages 0/1 only; default restores "
              "the checkpoint optimizer, including its saved hyperparameters."),
    )

    train_p.add_argument(
        "--max-executions", type=int, default=8,
        help="Maximum execution count K; actions are 0=skip, 1,...,K executions. "
             "Any positive K is supported, subject to memory/compute limits.",
    )
    train_p.add_argument("--compute-budget-ratio", type=float, default=0.75)
    train_p.add_argument("--budget-scope", choices=["global", "layer"], default="global",
                         help="T-BOLT: share resource targets across layers (default), or enforce uniform per-layer targets")
    train_p.add_argument("--parameter-budget-ratio", type=float, default=0.50)
    train_p.add_argument("--temperature", type=float, default=1.0)
    train_p.add_argument("--no-gumbel", action="store_true")
    train_p.add_argument("--router-hidden-size", type=int, default=0)
    train_p.add_argument(
        "--force-action", type=int, default=None,
        help=("Deterministic comparison baseline: force every valid token-layer "
              "slot to action k (0=skip, 1=dense once, k>1=fixed recursion)."),
    )
    train_p.add_argument(
        "--router-init-once-probability", type=float, default=0.9646631559719039,
        help=(
            "Target initial P(execute once), invariant to max-executions. "
        ),
    )

    teacher_defaults = TBoltConfig()
    for name in teacher_defaults.__dataclass_fields__:
        if not name.startswith("teacher_") or name == "teacher_routing_weight":
            continue
        default = getattr(teacher_defaults, name)
        value_type = json.loads if isinstance(default, (dict,list)) else type(default)
        train_p.add_argument("--" + name.replace("_", "-"), type=value_type, default=default)
    for name in ("kappa", "gamma", "eta"):
        train_p.add_argument(f"--teacher-{name}-lr", type=float, default=None)
    train_p.add_argument("--teacher-tune-datasets", default="",
                         help="Disjoint tuning source(s); unset derives a document holdout from --datasets")
    train_p.add_argument("--teacher-tune-fraction", type=float, default=None,
                         help="Document holdout fraction; default 0.01 for automatic bilevel, otherwise 0; positive values also reserve documents for fixed controls/baselines")
    train_p.add_argument("--teacher-tune-seed", type=int, default=1234,
                         help="Stable document-partition seed, independent of training/mixing seeds")
    train_p.add_argument("--teacher-meta-batch-size", type=int, default=1)
    train_p.add_argument("--teacher-meta-sequence-length", type=int, default=32)
    train_p.add_argument("--teacher-routing-weight", type=float, default=teacher_defaults.teacher_routing_weight,
                         help="Weight of the normalized Teacher-Guided Routing Loss (TGR), before aux-weight.")
    train_p.add_argument("--repeat-importance-reward", type=float, default=20.0)
    train_p.add_argument(
        "--repeat-penalty", type=float, default=2.0,
        help="kappa for power/exponential/quadratic; absent from scaling-law and measured-gain costs; KAN uses source coefficients only at initialization.",
    )
    train_p.add_argument(
        "--marginal-utility-decay-exponent",
        dest="marginal_utility_decay_exponent", type=float, default=1.0,
        help=(
            "eta >= 0 in Delta U_j = gamma*s*j^{-eta}. eta=0 exactly "
            "gives a constant-marginal-utility teacher."
        ),
    )
    train_p.add_argument(
        "--recursive-residual-scaling",
        choices=["none", "uniform", "normalized_power", "learnable_rezero"],
        default="learnable_rezero",
        help=(
            "Stabilization for extra recursive passes. 'none' uses "
            "full-strength recursion; 'uniform' uses lambda_R/(K-1); "
            "'normalized_power' uses normalized j^{-zeta}; "
            "'learnable_rezero' learns one ReZero-style alpha_{l,j} per "
            "layer and extra recursion depth, initialized by "
            "--recursive-residual-learnable-init (default mode)."
        ),
    )
    train_p.add_argument(
        "--recursive-residual-scale-budget", type=float, default=1.0,
        help="lambda_R: total residual-update budget allocated to passes j>=2.",
    )
    train_p.add_argument(
        "--recursive-residual-scale-exponent", type=float, default=1.0,
        help="zeta >= 0 for normalized-power residual scaling.",
    )
    train_p.add_argument(
        "--recursive-residual-learnable-init", type=float, default=0.0,
        help=(
            "Initial ReZero alpha for every extra recursion when "
            "--recursive-residual-scaling=learnable_rezero. Default 0.0 "
            "makes extra recursive updates identity at initialization."
        ),
    )
    train_p.add_argument("--aux-weight", type=float, default=1.0)
    train_p.add_argument(
        "--survival-consistency-weight", type=float, default=1.0,
        help=(
            "Weight of L_surv: mean squared consistency between raw and "
            "stop-gradient projected survival masses S_j=P(A>=j)."
        ),
    )
    train_p.add_argument("--compute-budget-weight", type=float, default=10.0)
    train_p.add_argument("--parameter-budget-weight", type=float, default=10.0)
    train_p.add_argument("--entropy-weight", type=float, default=0.01)
    train_p.add_argument(
        "--projection-safety-margin", type=float, default=1e-4,
        help=(
            "epsilon_chi in the closed-form projection. It scales the "
            "maximum feasible spread/repair factor while preserving exact "
            "global expected-resource equalities."
        ),
    )

    train_p.add_argument(
        "--optimizer", type=str, choices=OPTIMIZER_CHOICES,
        default="adamc",
        help="Optimizer preset, independent of --lr-schedule. Default: adamc.",
    )
    train_p.add_argument(
        "--backbone-lr",
        dest="learning_rate",
        type=float,
        default=1e-5,
        help=(
            "Base backbone LR; ScheduleFree+ uses its ratio and, by default, caps the effective rate at this value. "
        ),
    )
    train_p.add_argument(
        "--router-lr",
        dest="router_learning_rate",
        type=float,
        default=1e-4,
        help=(
            "Base router LR; ScheduleFree+ preserves its ratio and defaults to this effective-rate ceiling. "
        ),
    )
    train_p.add_argument(
        "--recursive-residual-lr", type=float, default=5e-4,
        help=(
            "Learning rate for learnable ReZero recursive residual gates. "
            "Defaults to 5e-4. The gate optimizer uses zero weight decay. "
            "ScheduleFree+ preserves its ratio and defaults to this effective-rate ceiling."
        ),
    )
    train_p.add_argument("--weight-decay", type=float, default=None,
                         help="Decay coefficient: default 0 for ScheduleFree+, 0.1 otherwise; ReZero/teacher stay zero.")
    train_p.add_argument("--adamc-weight-decay", type=float, default=None,
                         help="Override decay for AdamC groups; ScheduleFree+ follows Algorithm 1 quadratic decay at y.")
    train_p.add_argument("--optimizer-groups", type=json.loads, default={},
                         help="JSON role overrides: backbone_matrix, backbone_other, router, recursive_residual. Values adamw/adamc; muon only for backbone_matrix. muon aliases muon_adamw.")
    train_p.add_argument("--lr-schedule", choices=["constant","linear","wsd","schedulefree_plus"], default="schedulefree_plus",
                         help="Training schedule, independent of --optimizer. Default: schedulefree_plus (native ZeRO stages 0/1).")
    train_p.add_argument("--lr-schedule-groups", type=json.loads, default={},
                         help='JSON component schedules: backbone, backbone_matrix, backbone_other, router, recursive_residual, teacher. Values are schedule names or {"schedule": name, "options": {...}}.')
    train_p.add_argument("--lr-schedule-options", type=json.loads, default={},
                         help="Linear/WSD JSON: total_steps, warmup_steps, min_lr_ratio; WSD also decay_steps (optimizer updates).")
    train_p.add_argument("--adam-betas", type=json.loads, default=None,
                         help="JSON [beta1,beta2]: ScheduleFree+ defaults [0.9,0.95], others [0.9,0.999]; teacher settings stay separate.")
    train_p.add_argument("--adam-eps", type=float, default=1e-8)
    train_p.add_argument("--schedulefree-options", type=json.loads, default={},
                         help="JSON ScheduleFree+ policy options: lr is an adaptive multiplier; max_lr_ratio defaults to 1 (cap at each base LR), null selects the uncapped paper rule; state_precision defaults to float32 masters for BF16, parameter selects parameter-dtype arithmetic for numerical comparisons.")
    train_p.add_argument("--muon-momentum", type=float, default=0.95)
    train_p.add_argument("--muon-ns-steps", type=int, default=5)
    train_p.add_argument("--max-grad-norm", type=float, default=1.0,
                         help="Gradient norm clipping for ordinary optimizers/teachers. ScheduleFree+ gradients remain unclipped for consistent Polyak statistics.")

    train_p.add_argument("--dtype", default="bfloat16")
    train_p.add_argument("--device", default=None, help="cuda[:index], npu[:index], or cpu; default selects CUDA if available, otherwise CPU.")
    train_p.add_argument("--attn-implementation", default=None)
    train_p.add_argument("--output-dir", default="./qwen35-mor-arbitrary-recursion")
    train_p.add_argument("--save-every", type=int, default=10000,
                         help="Absolute microstep interval; save at the first completed accumulation boundary at/after each multiple (<=0 disables periodic saves).")
    train_p.add_argument("--log-every", type=int, default=10,
                         help="Microstep logging interval; periodic checkpoint steps are also logged.")
    train_p.add_argument("--log-file", default="training.log")
    train_p.add_argument("--validation-every", type=int, default=0,
                         help="Optional validation interval in microsteps; 0 disables it. Runs at the next completed accumulation boundary and at the final update (native ZeRO 0/1).")
    add_validation_datasets_argument(train_p)
    train_p.add_argument("--validation-sequence-length", type=int, default=1024)
    train_p.add_argument("--validation-max-tokens", type=int, default=4096,
                         help="Maximum scored tokens PER dataset per training validation check.")
    train_p.add_argument("--validation-scoring-mode", choices=["parallel", "causal-prefix"], default="parallel",
                         help="Same scoring choices as evaluate; parallel may use future-dependent routing for T-BOLT/expert-choice T-LoopFormer.")
    train_p.add_argument("--validation-progress-interval", type=evaluation_progress_interval, default=30.0,
                         help="Validation progress reporting interval in seconds; 0 disables progress reports, not the final NLL/PPL log.")
    train_p.add_argument("--cache-validation-datasets", action="store_true",
                         help="Prepare all selected periodic-validation datasets in the managed cache; independent of --cache-train-datasets.")
    train_p.add_argument("--wandb-project", default="qwen35-token-mor")
    train_p.add_argument("--wandb-entity", default=None)
    train_p.add_argument("--wandb-run-name", default=None)
    train_p.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help=(
            "W&B mode. Default: online. Every scalar written to training.log, "
            "plus configuration/event metadata and the live training.log file, "
            "is mirrored to W&B."
        ),
    )

    eval_p = sub.add_parser(
        "evaluate",
        allow_abbrev=False,
        help="Evaluate a checkpoint on validation NLL/perplexity and downstream tasks.",
    )
    eval_p.add_argument("--checkpoint", required=True)
    eval_p.add_argument("--cache-eval-datasets", action="store_true",
                        help="Prepare validation and selected downstream datasets before evaluation.")
    eval_p.add_argument("--dataset-cache-dir", default=None)
    eval_p.add_argument("--dataset-download-workers", type=positive_download_workers,
                        default=DEFAULT_DATASET_DOWNLOAD_WORKERS,
                        help="Concurrent shard downloads per bulk window or prefetch iterator (default: 8; 1 is serial).")
    eval_p.add_argument("--dataset-prefetch-shards", type=nonnegative_prefetch_shards, default=0,
                        help="Future Hub Parquet shards per validation stream; bulk snapshot window is N+1, or workers-sized at 0. Harness tasks manage their own data.")
    eval_p.add_argument(
        "--model",
        dest="model",
        default=None,
        metavar="MODEL_ID_OR_PATH",
        help=(
            "Override the base model ID/path recorded in the checkpoint."
        ),
    )
    eval_p.add_argument(
        "--model-layer-path",
        dest="model_layer_path",
        default=None,
        help="Override the decoder-layer ModuleList path saved in the checkpoint.",
    )
    eval_p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model/tokenizer code from the model repository.",
    )
    eval_p.add_argument("--hf-token", type=normalize_hf_token,
                         default=normalize_hf_token(os.environ.get("HF_TOKEN")),
                         help="Hugging Face token; blank values use normal environment/cached-login lookup.")
    eval_p.add_argument("--dtype", default="bfloat16")
    eval_p.add_argument("--device", default=None, help="cuda[:index], npu[:index], or cpu; default selects CUDA if available, otherwise CPU.")
    eval_p.add_argument("--num-devices", type=positive_batch_size, default=1,
                        help="Local evaluation worker count; replicas score complete existing batches on CUDA/NPU. Values >1 launch torchrun; external torchrun is supported.")
    eval_p.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int, default=0,
                        help=argparse.SUPPRESS)
    eval_p.add_argument("--distributed-timeout-seconds", type=positive_batch_size, default=1800,
                        help="Timeout for evaluation collectives, including checkpoint/data setup.")
    eval_p.add_argument("--attn-implementation", default=None)
    eval_p.add_argument("--eval-method-options", default="{}",
                        help="JSON object of model-approved inference overrides; PonderLM-3 accepts ponder_eval_mode and jacobi_iterations")
    eval_p.add_argument("--seed", type=int, default=1234)
    eval_p.add_argument("--scoring-mode", choices=["causal-prefix", "parallel"], default="parallel",
                        help="parallel (default) uses whole-sequence scoring where supported; causal-prefix isolates prefixes to prevent future-dependent allocation")
    add_validation_datasets_argument(eval_p)
    eval_p.add_argument("--validation-sequence-length", type=int, default=1024)
    eval_p.add_argument("--validation-max-tokens", type=int, default=100000,
                        help="Maximum scored tokens PER dataset for checkpoint evaluation.")
    eval_p.add_argument("--tasks", default=DEFAULT_DOWNSTREAM_TASKS)
    eval_p.add_argument("--num-fewshot", type=int, default=0)
    eval_p.add_argument("--eval-batch-size", dest="eval_batch_size",
                        type=positive_batch_size, default=1,
                        help="Maximum size of each preserved downstream likelihood batch, on one worker (default: 1); not split or multiplied before grouping.")
    eval_p.add_argument("--eval-progress-interval", type=evaluation_progress_interval, default=30.0,
                        help="Seconds between flushed evaluation progress reports; 0 disables work reports. Stage messages remain.")
    eval_p.add_argument("--limit", type=float, default=None,
                        help="Optional lm-eval sample limit for smoke tests.")
    eval_p.add_argument("--eval-max-length", type=int, default=None)
    eval_p.add_argument("--max-gen-toks", type=int, default=256)
    eval_p.add_argument("--skip-downstream", action="store_true")
    eval_p.add_argument("--resource-profile-file", default=None,
                        help="Measurement-only resource JSONL: text strings, {text: ...}, or {input_ids: [...]} per line")
    eval_p.add_argument("--resource-profile-max-length", type=positive_batch_size, default=256)
    eval_p.add_argument("--resource-profile-samples", type=positive_batch_size, default=32)
    hard = eval_p.add_mutually_exclusive_group()
    hard.add_argument("--enforce-hard-budget", action="store_true")
    hard.add_argument("--disable-hard-budget", action="store_true")
    eval_p.add_argument("--output-file", default="./evaluation_results.json")

    summary_p = sub.add_parser("summarize", allow_abbrev=False,
                               help="Aggregate evaluation JSON and audit resource targets.")
    summary_p.add_argument("root", help="Directory containing saved evaluation results.")
    summary_p.add_argument("--matrix", default=str(Path(__file__).with_name("comparison_matrix.json")))
    summary_p.add_argument("--relative-tolerance", type=float, default=None,
                           help="Relative resource-match tolerance in [0,1); defaults to each category's value.")
    summary_p.add_argument("--require-matched", action="store_true",
                           help="Fail if any expected category candidate is missing/unprofiled/unmatched; this checks estimates only.")
    summary_p.add_argument("--require-mor-logical-matched", action="store_true",
                           help="Require all supplied category MoR results to match their logical execution/unique-block targets; distinct from measured-resource matching")

    cache_p = sub.add_parser("cache-datasets", allow_abbrev=False, help="Download datasets without loading a model/checkpoint.")
    cache_p.add_argument("--cache-train-datasets", action="store_true")
    cache_p.add_argument("--cache-eval-datasets", action="store_true")
    cache_p.add_argument("--training-plan", default=None)
    cache_p.add_argument("--datasets", default=DEFAULT_DATASETS_SPEC,
                         help="Semicolon-separated repo::config::weight::split::text_field[::parquet_dir] sources; a local folder overrides Hub loading for that source.")
    add_validation_datasets_argument(cache_p)
    cache_p.add_argument("--tasks", default=DEFAULT_DOWNSTREAM_TASKS)
    cache_p.add_argument("--dataset-cache-dir", default=None)
    cache_p.add_argument("--dataset-download-workers", type=positive_download_workers,
                        default=DEFAULT_DATASET_DOWNLOAD_WORKERS,
                        help="Concurrent shard downloads per bulk snapshot window (default: 8; 1 is serial).")
    cache_p.add_argument("--dataset-prefetch-shards", type=nonnegative_prefetch_shards, default=0,
                        help="Bound each bulk snapshot selection to N+1 files; 0 uses a workers-sized window. No tokenization or row-count pass.")
    cache_p.add_argument("--hf-token", type=normalize_hf_token,
                         default=normalize_hf_token(os.environ.get("HF_TOKEN")),
                         help="Hugging Face token; blank values use normal environment/cached-login lookup.")
    prior_p = sub.add_parser("buddy-prior",allow_abbrev=False,help="Estimate an offline BUDDY prior on an explicit training/calibration JSONL split")
    prior_p.add_argument("--model",default="LiquidAI/LFM2.5-350M-Base")
    source=prior_p.add_mutually_exclusive_group()
    source.add_argument("--calibration-file")
    source.add_argument("--datasets")
    prior_p.add_argument("--training-plan", default=None)
    prior_p.add_argument("--teacher-tune-fraction", type=float, default=0.0)
    prior_p.add_argument("--teacher-tune-seed", type=int, default=1234)
    prior_p.add_argument("--cache-train-datasets",action="store_true")
    prior_p.add_argument("--dataset-cache-dir",default=None)
    prior_p.add_argument("--dataset-download-workers", type=positive_download_workers,
                        default=DEFAULT_DATASET_DOWNLOAD_WORKERS,
                        help="Concurrent shard downloads for bulk caching or each prefetch iterator (default: 8; 1 is serial).")
    prior_p.add_argument("--dataset-prefetch-shards", type=nonnegative_prefetch_shards, default=0,
                        help="Future Hub Parquet shards per calibration source; bulk snapshot window is N+1, or workers-sized at 0.")
    prior_p.add_argument("--feature-layer",type=int,default=0)
    prior_p.add_argument("--scope",choices=["all","middle"],default="all")
    prior_p.add_argument("--normalization",choices=["rank_zscore","rank_cdf"],default="rank_zscore")
    prior_p.add_argument("--taylor-aggregation",choices=["mean_absolute","absolute_mean"],default="mean_absolute")
    prior_p.add_argument("--exclude-norms",action="store_true")
    prior_p.add_argument("--output-file",required=True)
    prior_p.add_argument("--kind",choices=["taylor","ppl","cosine"],default="taylor")
    prior_p.add_argument("--initialization",choices=["pretrained","random"],default="pretrained")
    prior_p.add_argument("--initialization-recipe",choices=["hf","ponderlm2"],default="hf")
    prior_p.add_argument("--initialization-std",type=float,default=None)
    prior_p.add_argument("--dtype",choices=["float32","float16","bfloat16"],default="float32")
    prior_p.add_argument("--attn-implementation",choices=["sdpa","eager"],default="sdpa")
    prior_p.add_argument("--device",default=None)
    prior_p.add_argument("--seed",type=int,default=1234)
    prior_p.add_argument("--max-length",type=positive_batch_size,default=256)
    prior_p.add_argument("--samples",type=positive_batch_size,default=32)
    prior_p.add_argument("--hf-token", type=normalize_hf_token,
                         default=normalize_hf_token(os.environ.get("HF_TOKEN")),
                         help="Hugging Face token; blank values use normal environment/cached-login lookup.")
    sub.add_parser("self-test", allow_abbrev=False)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "self-test":
        projection_self_test()
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate_checkpoint(args)
    elif args.command == "summarize":
        if args.relative_tolerance is not None and not 0 <= args.relative_tolerance < 1:
            parser.error("--relative-tolerance must be in [0,1)")
        summarize_results(args)
    elif args.command == "cache-datasets":
        cache_datasets_command(args)
    elif args.command == "buddy-prior":
        buddy_prior_command(args)


if __name__ == "__main__":
    main()
