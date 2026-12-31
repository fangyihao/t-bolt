"""Offline whole-batch evaluation checks; optional real Gloo transport.

OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_distributed_evaluation.py' -v
Set EVAL_RUN_GLOO=1 for the additional real two-process Gloo check. The default
file transport exercises processes/collective ordering, not NCCL/HCCL/Gloo.
"""
import copy
from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
from _file_collectives import FileCollectives

CPU = torch.device('cpu')


class Tokenizer:
    eos_token_id = bos_token_id = pad_token_id = 0
    name_or_path = 'offline-tiny'
    def encode(self, text, **kwargs):
        return [int(v) for v in text.split()]
    def decode(self, tokens, **kwargs):
        return ' '.join(str(int(v)) for v in tokens)
    def __call__(self, text, **kwargs):
        return {'input_ids': self.encode(text)}


class BatchSensitiveModel(torch.nn.Module):
    """Changing batch membership deliberately changes this model's predictions."""
    def __init__(self, mode='parallel', stochastic=False, history=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.125))
        self.child = torch.nn.Linear(1, 1)
        self.base_model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=16))
        self.depth_config = SimpleNamespace(conditioning_tokens=2)
        self.controller = SimpleNamespace(records=['original'])
        self.scoring_mode = mode
        self.requires_prefix_scoring = True
        self.uses_request_history = history
        self.stochastic = stochastic
        self.calls = []
        self.history_calls = 0

    def forward_for_scoring(self, ids, mask):
        self.calls.append(ids.tolist())
        self.controller.records = ['evaluated']
        signal = ids.float().cumsum(-1) + ids.float().sum()*self.weight
        if self.stochastic:
            signal += torch.rand_like(signal) + random.random()
        logits = -(torch.arange(32)[None,None,:] - signal[...,None]%32).square()/15
        metrics = {'work/forward_matmul_flops': float(ids.numel()*7),
                   'resource/policy_active_decoder_fraction': .75,
                   'routing/logical_block_ratio': 1.5, 'routing/unique_block_ratio': .75,
                   'routing/expected_block_ratio': 1.5}
        return SimpleNamespace(logits=logits), SimpleNamespace(detached_metrics=lambda: metrics), None

    def score_with_history(self, ids, valid, *, start, last_only, state, forward):
        self.history_calls += 1
        logits = forward(ids, valid)
        return logits[:, -1:] if last_only else logits[:, start:]

    def capture_scoring_state(self):
        return {'visited': self.history_calls}


PAIRS = [('1 2', '3 4'), ('2 1', '4 3'), ('3', '2'), ('4 5 1', '6'),
         ('1 3 2', '5'), ('', '2'), ('7 1', ''), ('1', '2 3 4 5 6 7 8 9 10'),
         ('2 3', '1 4'), ('4 1', '2 3'), ('5 6', '7 8')]
ROWS = [{'text': ''}, {'text': ' '.join(str((i%29)+1) for i in range(90))}, {'text': '2 4 6'}]


def adapter(model):
    result = cli._TBoltHarnessAdapterBase()
    result._init_adapter(model, Tokenizer(), CPU, 8, 4, batch_size=2, progress_interval=0)
    return result


def downstream(model, distributed=True):
    a = adapter(model)
    pool = cli.EvaluationWorkerPool(CPU, {'harness': a._score_job}, seed=37, progress_interval=0)
    a._evaluation_pool = pool
    def coordinate(pool):
        req = lambda values: [SimpleNamespace(args=v) for v in values]
        return {'likelihood': a.loglikelihood(req(PAIRS)),
                'rolling': a.loglikelihood_rolling(req([('1 2 3 4 5 6 7 8 9 10 11',), ('',), ('3 2 1',)])),
                'generation': a.generate_until(req([('1 2', {'max_gen_toks': 3}),
                                                    ('3', {'until': ['4'], 'max_gen_toks': 4}),
                                                    ('1', {'max_gen_toks': 0})])),
                'empty': a.loglikelihood([]), 'counts': pool.metadata()['worker_work_units']}
    return pool.run(coordinate)


def assert_rng_same(before, after):
    assert before['python'] == after['python']
    assert torch.equal(before['torch_cpu'], after['torch_cpu'])
    if 'numpy' in before:
        import numpy as np
        assert all(np.array_equal(a,b) for a,b in zip(before['numpy'], after['numpy']))


class ViewOptimizer:
    uses_schedulefree = True
    parameter_view = 'schedulefree_x'
    def __init__(self, model): self.model = model
    @contextmanager
    def checkpoint_parameters(self):
        old = self.model.weight.detach().clone()
        with torch.no_grad(): self.model.weight.fill_(.25)
        try: yield
        finally:
            with torch.no_grad(): self.model.weight.copy_(old)


def validation(model, cap=19, rows=ROWS):
    def load(*args, **kwargs):
        assert not cli.dist.is_initialized() or cli.dist.get_rank() == 0, 'Only coordinator reads data'
        return iter(rows)
    with patch.object(cli, 'load_managed_stream', side_effect=load):
        return cli.evaluate_validation_nll(model, Tokenizer(), 'fixture::-::validation::text',
                                          None, CPU, 8, cap, progress_interval=0, seed=37)


def tiny_tbolt():
    from transformers import Lfm2Config, Lfm2ForCausalLM
    from depth_models.tbolt_config import TBoltConfig
    from depth_models.tbolt_model import TBoltForCausalLM
    torch.manual_seed(91)
    base = Lfm2ForCausalLM(Lfm2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        layer_types=['full_attention','conv'], max_position_embeddings=32))
    cfg = TBoltConfig(max_executions=2, conditioning_tokens=2,
                      compute_budget_ratio=1.5, parameter_budget_ratio=.75,
                      teacher_cost='saturating', teacher_update='fixed', teacher_learnable='')
    model = TBoltForCausalLM(base, cfg).eval()
    model.scoring_mode = 'parallel'
    cli.attach_meter(model)
    return model


def worker(rank, root, world, live=False):
    torch.set_num_threads(1)
    if live:
        dist.init_process_group('gloo', init_method='file://'+str(Path(root)/'init'),
                                rank=rank, world_size=world, timeout=timedelta(seconds=40))
    else:
        cli.dist = FileCollectives(root, rank, world)
    outputs = {}
    try:
        for mode, random_router, history in [('parallel',False,False), ('causal-prefix',False,False),
                                             ('parallel',True,False), ('parallel',False,True)]:
            model = BatchSensitiveModel(mode, random_router, history).eval()
            before = cli.capture_rank_rng_state(CPU)
            actual = downstream(model)
            actual_validation = validation(model)
            assert_rng_same(before, cli.capture_rank_rng_state(CPU))
            # Each rank also computes a complete independent one-worker oracle.
            with patch.object(cli.dist, 'is_initialized', return_value=False):
                expected = downstream(BatchSensitiveModel(mode, random_router, history).eval())
                expected_validation = validation(BatchSensitiveModel(mode, random_router, history).eval())
            counts = actual.pop('counts'); expected.pop('counts')
            assert actual == expected, (mode, random_router, history)
            assert all(n > 0 for n in counts)
            for key in expected_validation.keys()-{'evaluation_parallelism'}:
                assert actual_validation[key] == expected_validation[key], key
            assert actual_validation['tokens'] == 19
            assert sum(actual_validation['evaluation_parallelism']['worker_work_units']) == 3
            outputs[str((mode,random_router,history))] = counts

        # A final partial wave, workers without jobs, empty dataset, small cap.
        for cap in (1, 2, 5, 8, 15):
            assert validation(BatchSensitiveModel().eval(), cap)['tokens'] == cap
        try: validation(BatchSensitiveModel().eval(), rows=[])
        except RuntimeError as error: assert 'no scoreable tokens' in str(error)
        else: raise AssertionError('Empty source accepted')

        # Periodic validation restores modes, original y weights and per-rank RNG.
        m = BatchSensitiveModel(stochastic=True).train(); m.child.eval()
        args = SimpleNamespace(validation_datasets={'a':'fixture', 'b':'fixture'},
            validation_max_tokens=19, validation_sequence_length=8, seed=37,
            validation_scoring_mode='parallel', hf_token=None, cache_validation_datasets=False, dataset_download_workers=3,
            dataset_cache_dir=None, validation_progress_interval=0, dataset_prefetch_shards=2)
        before = cli.capture_rank_rng_state(CPU)
        with patch.object(cli, 'load_managed_stream', return_value=ROWS) as data_load:
            result = cli.run_training_validation(m, Tokenizer(), ViewOptimizer(m), args, CPU, rank, world)
            if rank == 0:
                assert data_load.call_count == 2
                assert all(call.kwargs['prefetch_shards'] == 2 for call in data_load.call_args_list)
        assert m.training and not m.child.training and float(m.weight.detach()) == .125
        assert m.controller.records == ['original']
        assert_rng_same(before, cli.capture_rank_rng_state(CPU))
        assert result['validation_a']['nll'] == result['validation_b']['nll']
        outputs['periodic'] = result['validation_a']['nll']

        # Worker-forward failure and coordinator data/planning failure reach everyone.
        for failure_kind in ('worker', 'producer', 'setup', 'mode'):
            m = BatchSensitiveModel().train()
            def failing_load(*args, **kwargs): raise ValueError('producer fixture failure')
            original = m.forward_for_scoring
            def forward(*args, **kwargs):
                if rank == 1: raise ValueError('worker fixture failure')
                return original(*args, **kwargs)
            if failure_kind == 'worker': m.forward_for_scoring = forward
            if failure_kind == 'mode' and rank == 1:
                m.eval = lambda: (_ for _ in ()).throw(ValueError('mode fixture failure'))
            before = cli.capture_rank_rng_state(CPU)
            try:
                if failure_kind == 'setup':
                    cli._evaluation_all_ranks(CPU, 'fixture', lambda: (_ for _ in ()).throw(
                        ValueError('setup fixture failure')) if rank == 1 else None)
                else:
                    with patch.object(cli, 'load_managed_stream',
                        side_effect=failing_load if failure_kind=='producer' else lambda *a,**k: ROWS):
                        cli.run_training_validation(m, Tokenizer(), ViewOptimizer(m), args, CPU, rank, world)
            except RuntimeError as error: assert failure_kind+' fixture failure' in str(error), str(error)
            else: raise AssertionError('Failure not propagated: '+failure_kind)
            assert m.training and float(m.weight.detach()) == .125
            assert_rng_same(before, cli.capture_rank_rng_state(CPU))

        # Real tiny hybrid LFM2/T-BOLT, including batch-coupled routing.
        m = tiny_tbolt()
        actual = downstream(m); actual_validation = validation(m)
        profile_path = Path(root)/'profile.jsonl'
        if rank == 0:
            profile_path.write_text('\n'.join(json.dumps({'input_ids': ids}) for ids in
                                             ([1,2,3], [2,3,4,5], [6,7])))
        # The profile reader runs only on the coordinator; no shared-file barrier needed.
        actual_profile = cli.profile_resources(m, Tokenizer(), str(profile_path), CPU, 8, 3, 0, seed=37)
        with patch.object(cli.dist, 'is_initialized', return_value=False):
            reference = tiny_tbolt()
            expected = downstream(reference); expected_validation = validation(reference)
            expected_profile = cli.profile_resources(reference, Tokenizer(), str(profile_path), CPU, 8, 3, 0, seed=37)
        actual.pop('counts');expected.pop('counts');assert actual == expected
        for left,right in ((actual_validation,expected_validation),(actual_profile,expected_profile)):
            for key in right.keys()-{'evaluation_parallelism'}: assert left[key] == right[key], key
        outputs['tiny_tbolt_nll'] = actual_validation['nll']

        # Full checkpoint worker orchestration: only rank zero calls Harness,
        # while its adapter dispatches forwards; one atomic JSON writer.
        import lm_eval
        args = cli.build_parser().parse_args(['evaluate', '--checkpoint', 'fixture.pt',
            '--dataset-prefetch-shards', '3',
            '--output-file', str(Path(root)/'evaluation.json'), '--eval-progress-interval', '0',
            '--validation-max-tokens', '19', '--validation-sequence-length', '8',
            '--eval-batch-size', '2', '--eval-max-length', '8', '--seed', '37'])
        args.validation_datasets = {'tiny': 'fixture'}
        def harness(**kwargs):
            assert rank == 0
            a = kwargs['model']
            assert a.rank == 0 and a.world_size == 1
            scores = a.loglikelihood([SimpleNamespace(args=p) for p in PAIRS])
            return {'results': {'fixture': scores}}
        with patch.object(cli, 'load_model_from_checkpoint', return_value=(tiny_tbolt(), Tokenizer(),
                          {'step': 12, 'extra': {'base_model': 'fixture'}})), \
             patch.object(cli, 'configure_dataset_cache', return_value=None), \
             patch.object(cli, 'load_managed_stream', return_value=ROWS) as final_data_load, \
             patch.object(cli, '_cache_first_harness_manager', return_value=None), \
             patch.object(lm_eval, 'simple_evaluate', side_effect=harness):
            cli._evaluate_checkpoint_worker(args, CPU, rank, world)
            if rank == 0:
                assert final_data_load.call_args.kwargs['prefetch_shards'] == 3
        saved = json.loads(Path(root, 'evaluation.json').read_text())
        assert saved['evaluation_parallelism']['world_size'] == world
        assert saved['validation_tiny']['nll'] == actual_validation['nll']
        assert saved['checkpoint_step'] == 12
        assert all(v>0 for v in saved['downstream']['evaluation_parallelism']['worker_work_units'])
        assert not list(Path(root).glob('evaluation.json.tmp-*'))
        outputs['final_nll'] = saved['validation_tiny']['nll']
        Path(root, f'rank{rank}.json').write_text(json.dumps(outputs))
    finally:
        if live: dist.destroy_process_group()


class DistributedEvaluationTests(unittest.TestCase):
    def test_three_process_offline_equivalence_and_failures(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(worker, args=(root,3,False), nprocs=3, join=True)
            reports=[json.loads(Path(root,f'rank{r}.json').read_text()) for r in range(3)]
            self.assertTrue(all(r==reports[0] for r in reports))

    @unittest.skipUnless(os.environ.get('EVAL_RUN_GLOO')=='1', 'opt-in real Gloo transport')
    def test_two_process_gloo(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(worker, args=(root,2,True), nprocs=2, join=True)

    def test_cli_arguments(self):
        parser=cli.build_parser()
        args=parser.parse_args(['evaluate','--checkpoint','final.pt','--device','npu','--num-devices','4'])
        self.assertEqual(args.num_devices,4)
        self.assertEqual(args.distributed_timeout_seconds,1800)
        self.assertEqual(parser.parse_args(['evaluate','--checkpoint','final.pt']).num_devices,1)
        for value in ('0','-1'):
            with self.assertRaises(SystemExit):
                parser.parse_args(['evaluate','--checkpoint','x','--num-devices',value])

    def test_external_gpu_npu_rank_mapping(self):
        for kind, backend in (('cuda','nccl'), ('npu','hccl')):
            args=cli.build_parser().parse_args(['evaluate','--checkpoint','x',
                                               '--device',kind,'--num-devices','2'])
            device=SimpleNamespace(type=kind,index=1)
            # Global rank differs from local rank on a multi-node launcher.
            with patch.dict(os.environ, {'WORLD_SIZE':'8','LOCAL_WORLD_SIZE':'2',
                                         'LOCAL_RANK':'1','RANK':'5'}, clear=True), \
                 patch.object(cli,'_device_kind',return_value=kind), \
                 patch.object(cli,'_configure_npu_attention'), \
                 patch.object(cli,'_select_device',return_value=device) as select, \
                 patch.object(cli.dist,'init_process_group') as initialize, \
                 patch.object(cli.dist,'is_initialized',return_value=True), \
                 patch.object(cli.dist,'destroy_process_group') as destroy, \
                 patch.object(cli,'_evaluate_checkpoint_worker') as evaluate:
                cli.evaluate_checkpoint(args)
            select.assert_called_once_with(kind+':1')
            self.assertEqual(initialize.call_args.kwargs['backend'],backend)
            evaluate.assert_called_once_with(args,device,5,8)
            destroy.assert_called_once()

    def test_local_launcher_preserves_evaluation_arguments(self):
        argv=['depth_cli.py','evaluate','--checkpoint','fixture.pt','--device','cuda','--num-devices','2']
        args=cli.build_parser().parse_args(argv[1:])
        with patch.dict(os.environ,{},clear=True), patch.object(sys,'argv',argv), \
             patch.object(cli,'_device_kind',return_value='cuda'), \
             patch.object(torch.cuda,'device_count',return_value=4), \
             patch.object(cli.subprocess,'call',return_value=0) as launch:
            with self.assertRaises(SystemExit) as result: cli.evaluate_checkpoint(args)
        self.assertEqual(result.exception.code,0)
        command=launch.call_args.args[0]
        self.assertIn('--nproc-per-node=2',command)
        self.assertEqual(command[-len(argv[1:]):],argv[1:])


if __name__=='__main__': unittest.main()
