"""Two-worker offline and optional live Gloo tests; no data/model downloads.

Run: OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_schedulefree_zero1.py' -v
Set SF_RUN_GLOO=1 to also exercise actual DDP and PyTorch ZeRO-1 components.
"""
import copy
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import sys
import os
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
from depth_models.dense_config import DenseConfig

SIMULATED = False


class TinyModel(torch.nn.Module):
    method_name = 'dense'

    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4, dtype=dtype)
        self.router = torch.nn.Linear(4, 4, dtype=dtype)
        self.gate = torch.nn.Parameter(torch.ones((), dtype=dtype) * .2)
        self.depth_config = DenseConfig()
        self.controller = SimpleNamespace(records=[])
        self.scoring_mode = 'parallel'

    def router_parameters(self):
        return self.router.parameters()

    def recursive_residual_parameters(self):
        return [self.gate]

    def forward(self, x, use_router=True):
        h = self.backbone(x)
        if use_router:
            h = h + self.gate * self.router(x)
        return h.float().square().mean() + 1.


def make_optimizer(model, stage, algorithm='adamc', cap=None, components=False):
    overrides = ({
        'backbone_other': {'schedule': 'wsd', 'options': {'total_steps': 20, 'decay_steps': 4}},
        'router': {'schedule': 'linear', 'options': {'total_steps': 20}},
        # A scalar-only SF policy leaves one rank with no owned parameters.
        'recursive_residual': {'schedule': 'schedulefree_plus',
                               'options': {'lr': .015, 'max_lr_ratio': cap}},
    } if components else {})
    # Offline tests exercise SF sharding with real ordinary optimizers, but
    # cannot test PyTorch's socket-backed ZeroRedundancyOptimizer wrapper.
    ordinary = (patch('torch.distributed.optim.ZeroRedundancyOptimizer',
                      side_effect=lambda params, optimizer_class, overlap_with_ddp, **kw:
                          optimizer_class(params, **kw)) if SIMULATED else nullcontext())
    with ordinary:
        return cli.build_optimizer(model, algorithm, .03, .05, .02,
            recursive_residual_lr=.04, zero_stage=stage, zero_bucket_size=5,
            lr_schedule='schedulefree_plus', schedulefree_options={
                'lr': .02, 'max_lr_ratio': cap, 'warmup_steps': 2,
                'c_warmup': 1, 'sf_beta1_anneal_steps': 6},
            lr_schedule_groups=overrides, total_steps=20)


def compare_models(left, right, dtype, algorithm):
    tolerance = 2e-5 if 'muon' in algorithm or dtype == torch.bfloat16 else 2e-7
    for a, b in zip(left.parameters(), right.parameters()):
        torch.testing.assert_close(a, b, rtol=tolerance, atol=tolerance)


def compare_owned_states(actual, reference, dtype, algorithm):
    for policy, expected in zip(actual.schedulefree_policies, reference.schedulefree_policies):
        kernel, oracle = policy.optimizer, expected.optimizer
        for group, ref_group in zip(kernel.param_groups, oracle.param_groups):
            for key in ('k', 'grad_l1_ema', 'ip_term', 'scheduled_lr', 'uncapped_lr', 'ckp1'):
                torch.testing.assert_close(float(group.get(key, 0)), float(ref_group.get(key, 0)),
                                           rtol=2e-5, atol=2e-7)
            for parameter, ref_parameter in zip(group['params'], ref_group['params']):
                if not kernel._owned(parameter):
                    assert parameter not in kernel.state, 'Non-owner allocated optimizer state'
                    continue
                for key, value in oracle.state.get(ref_parameter, {}).items():
                    other = kernel.state[parameter][key]
                    if torch.is_tensor(value):
                        torch.testing.assert_close(other, value, rtol=3e-5, atol=3e-7)
                        assert other.dtype == value.dtype
        assert policy.k == expected.k


def update(ddp, actual, reference_model, reference, index, rank, dtype):
    actual.zero_grad()
    reference.zero_grad()
    objective = torch.zeros(())
    ref_objective = torch.zeros(())
    # Two microsteps; each worker has distinct data. The reference explicitly
    # differentiates the global average instead of using distributed gradients.
    for micro in range(2):
        base = torch.arange(8, dtype=dtype).reshape(2, 4) / 20
        local = base + (rank + index + micro) / 10
        value = ddp(local, index % 3 != 1) / 2
        value.backward()
        objective += value.detach()
        for worker in range(2):
            value = reference_model(base + (worker + index + micro) / 10,
                                    index % 3 != 1) / 4
            value.backward()
            ref_objective += value.detach()
    dist.all_reduce(objective)
    objective /= 2
    if SIMULATED:
        # Model DDP averaging explicitly; the optimizer itself and its
        # owner-only statistics, broadcasts and checkpoint path are unchanged.
        for parameter in ddp.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad /= 2
    if dtype == torch.bfloat16:
        # Isolate FP32-master sharding from BF16 backward/reduction ordering:
        # both optimizers consume the same already-averaged DDP gradient.
        for parameter, ref_parameter in zip(ddp.parameters(), reference_model.parameters()):
            ref_parameter.grad = None if parameter.grad is None else parameter.grad.clone()
        ref_objective = objective
    actual.step(float(objective))
    reference.step(float(ref_objective))


def validation_checks(model, optimizer, reference_model, reference, rank):
    args = SimpleNamespace(validation_datasets={'tiny': 'unused'}, validation_max_tokens=8,
        validation_scoring_mode='parallel', seed=1234, validation_sequence_length=8,
        hf_token=None, cache_validation_datasets=False, dataset_download_workers=3, dataset_cache_dir=None,
        validation_progress_interval=0., dataset_prefetch_shards=2)
    with reference.checkpoint_parameters():
        expected = copy.deepcopy(reference_model.state_dict())
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state().clone()
    def evaluate(candidate, *unused, **kwargs):
        assert kwargs['prefetch_shards'] == 2
        for key, value in candidate.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=3e-5, atol=3e-7)
        assert not candidate.training
        torch.rand(4)  # Must not advance training RNG.
        return dict(nll=2., perplexity=7.389056, tokens=8, examples_seen=1,
                    dataset_spec='unused', sequence_length=8, requested_max_tokens=8,
                    evaluation_parallelism={'world_size': 2})
    with patch.object(cli, 'evaluate_validation_nll', side_effect=evaluate):
        result = cli.run_training_validation(model, None, optimizer, args, torch.device('cpu'), rank, 2)
    assert result[cli.validation_result_key('tiny')]['nll'] == 2.
    assert model.training
    torch.testing.assert_close(torch.get_rng_state(), rng)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    with patch.object(cli, 'evaluate_validation_nll', side_effect=ValueError('validation fixture failure')):
        try:
            cli.run_training_validation(model, None, optimizer, args, torch.device('cpu'), rank, 2)
        except (RuntimeError, ValueError) as exc:
            assert 'validation fixture failure' in str(exc)
        else:
            raise AssertionError('Validation failure not propagated')
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def worker(rank, root, simulated):
    global dist, SIMULATED
    SIMULATED = simulated
    torch.set_num_threads(1)
    if simulated:
        from _file_collectives import FileCollectives
        dist = FileCollectives(root, rank, 2)
        cli.dist = dist
    else:
        dist.init_process_group('gloo', init_method='file://' + str(Path(root) / 'rendezvous'),
                                rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        cases = [('adamc', None, False, torch.float64), ('adamc', 1., False, torch.float64),
                 ('adamw', None, False, torch.float64), ('muon_adamc', None, False, torch.float64),
                 ('muon_adamw', 1., False, torch.float64), ('adamc', None, True, torch.float64),
                 ('adamc', 1., False, torch.bfloat16)]
        for case, (algorithm, cap, components, dtype) in enumerate(cases):
            torch.manual_seed(1234)
            model = TinyModel(dtype)
            oracle = copy.deepcopy(model)
            optimizer = make_optimizer(model, 1, algorithm, cap, components)
            reference = make_optimizer(oracle, 0, algorithm, cap, components)
            ddp = model if simulated else DDP(model, find_unused_parameters=True)
            for index in range(3):
                update(ddp, optimizer, oracle, reference, index, rank, dtype)
                compare_models(model, oracle, dtype, algorithm)
                compare_owned_states(optimizer, reference, dtype, algorithm)
                with optimizer.checkpoint_parameters(), reference.checkpoint_parameters():
                    compare_models(model, oracle, dtype, algorithm)
                compare_models(model, oracle, dtype, algorithm)
            if case == 0:
                validation_checks(model, optimizer, oracle, reference, rank)
            path = Path(root) / f'checkpoint_{case}.pt'
            cli.save_training_checkpoint(str(path), model, optimizer, 6)
            saved = torch.load(path, weights_only=False)
            with reference.checkpoint_parameters():
                for key, value in oracle.state_dict().items():
                    torch.testing.assert_close(saved['model'][key], value, rtol=3e-5, atol=3e-7)
            for policy in optimizer.schedulefree_policies:
                assert policy.train_mode
                assert policy.optimizer._consolidated_state is None
            # Real checkpoint loader: fresh stage-1 ownership, full CPU state.
            resumed = TinyModel(dtype)
            resumed_optimizer = make_optimizer(resumed, 1, algorithm, cap, components)
            assert cli.load_training_checkpoint(str(path), resumed, resumed_optimizer) == 6
            compare_models(resumed, model, dtype, algorithm)
            compare_owned_states(resumed_optimizer, reference, dtype, algorithm)
            resumed_ddp = resumed if simulated else DDP(resumed, find_unused_parameters=True)
            update(resumed_ddp, resumed_optimizer, oracle, reference, 3, rank, dtype)
            compare_models(resumed, oracle, dtype, algorithm)
            compare_owned_states(resumed_optimizer, reference, dtype, algorithm)
            # A consolidated stage-1 checkpoint is also usable by stage 0.
            portable = TinyModel(dtype)
            portable_optimizer = make_optimizer(portable, 0, algorithm, cap, components)
            cli.load_training_checkpoint(str(path), portable, portable_optimizer)
            compare_models(portable, model, dtype, algorithm)
            if case == 0:
                # Stage-0 -> stage-1 continuation and write-failure recovery.
                stage0_path = Path(root) / 'stage0.pt'
                if rank == 0:
                    cli.save_checkpoint(str(stage0_path), portable, portable_optimizer, 6)
                dist.barrier()
                cli.load_training_checkpoint(str(stage0_path), model, optimizer)
                compare_models(model, portable, dtype, algorithm)
                before = copy.deepcopy(model.state_dict())
                clock = optimizer.lr_schedule.k
                for parameter in model.parameters():
                    parameter.grad = None
                try:
                    optimizer.step(1.)
                except ValueError as exc:
                    assert 'no model gradients' in str(exc)
                else:
                    raise AssertionError('Missing gradients must fail on every owner')
                next(model.parameters()).grad = torch.full_like(next(model.parameters()), float('nan'))
                try:
                    optimizer.step(1.)
                except FloatingPointError:
                    pass
                else:
                    raise AssertionError('Nonfinite owner statistic not propagated')
                assert optimizer.lr_schedule.k == clock
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, before[key], rtol=0, atol=0)
                try:
                    cli.save_training_checkpoint(str(stage0_path / 'cannot_write.pt'), model, optimizer, 6)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('Checkpoint write error not propagated')
                compare_models(model, portable, dtype, algorithm)
            if rank == 0:
                transport = 'offline collectives' if simulated else 'live Gloo/DDP'
                print(f'PASS {transport}: {algorithm}, cap={cap}, components={components}, dtype={dtype}', flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class ScheduleFreeZero1Tests(unittest.TestCase):
    def run_workers(self, simulated):
        with tempfile.TemporaryDirectory() as root:
            context = mp.spawn(worker, args=(root, simulated), nprocs=2, join=False)
            deadline = time.monotonic() + 180
            try:
                while not context.join(timeout=1):
                    if time.monotonic() > deadline:
                        self.fail('Two-rank ScheduleFree+ test exceeded 180 seconds')
            finally:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                for process in context.processes:
                    process.join(timeout=5)

    def test_offline_shard_equivalence_validation_and_resume(self):
        self.run_workers(simulated=True)

    @unittest.skipUnless(os.environ.get('SF_RUN_GLOO') == '1', 'Set SF_RUN_GLOO=1 for live two-rank Gloo/DDP')
    def test_live_gloo_equivalence_validation_and_resume(self):
        self.run_workers(simulated=False)

    def test_stage1_requires_distributed_workers(self):
        with self.assertRaisesRegex(ValueError, 'two distributed workers'):
            cli.AdamCScheduleFreePlusPaper([torch.nn.Parameter(torch.ones(3))], zero_stage=1)


if __name__ == '__main__':
    unittest.main()
