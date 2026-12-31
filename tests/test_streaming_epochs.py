"""Online epoch plans: no counting pass/token files; exact finite-stream resume."""
import copy
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
from training_plan import load_training_plan
from test_checkpoint_data_resume import NumberTokenizer


class StreamingEpochTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.rows = [None, '', ' '.join(map(str, range(1, 29))), '29 30 31',
                     ' '.join(map(str, range(32, 80))), '80']
        for i in range(2):
            pq.write_table(pa.table({'text': self.rows[i*3:(i+1)*3]}), self.data / f'{i}.parquet')
        self.spec = cli.DatasetSourceSpec('local', parquet_dir=str(self.data))
        self.tok = NumberTokenizer()
        self.args = SimpleNamespace(dataset_download_workers=2, dataset_prefetch_shards=2,
            dataset_cache_dir=str(self.root / 'cache'), hf_token=None, cache_train_datasets=False,
            batch_size=2, sequence_length=4, target_protocol='next-token')

    def dataset(self, **options):
        args = dict(sequence_length=4, epochs=3, batch_size=2, cache_dir=self.args.dataset_cache_dir,
                    prefetch_shards=2, download_workers=2)
        args.update(options)
        ds = cli.StreamingEpochDataset([self.spec], self.tok, **args)
        self.addCleanup(ds.close)
        return ds

    def equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            self.assertTrue(np.array_equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for k in a:
                self.equal(a[k], b[k])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_no_tokenizer_calls_or_token_files_during_plan_resolution(self):
        plan = {'stages': [dict(name='epochs', epochs=4, datasets=[dict(repo='local', parquet_dir=str(self.data))]),
                           dict(name='tokens', max_tokens=32, datasets=[dict(repo='local', parquet_dir=str(self.data))])]}
        class NoTokenization:
            def __call__(self, *a, **kw):
                raise AssertionError('upfront tokenization/counting')
            def get_vocab(self):
                raise AssertionError('upfront tokenizer fingerprinting')
        stages = cli.resolve_plan_runtime(plan, self.args, NoTokenization(), None, 2)
        self.assertIsNone(stages[0]['end_step'])
        self.assertIsNone(stages[1]['start_step'])
        self.assertEqual(stages[1]['microsteps'], 2)
        self.assertFalse(list(self.root.rglob('*.bin')))
        self.assertFalse(list(self.root.rglob('tbolt_plan_tokens')))
        clock = cli.GradientAccumulationSchedule(3)
        self.assertIsNone(cli.plan_remaining_updates(clock, stages, 0))
        cli.finish_streaming_stage(stages, 0, 10, 16)
        self.assertEqual((stages[1]['start_step'], stages[1]['end_step']), (10, 12))
        self.assertEqual(cli.plan_stage_at(stages, 10), 0)
        self.assertEqual(cli.plan_stage_at(stages, 11), 1)

    def test_every_batch_resume_long_rows_shards_and_epochs(self):
        original = self.dataset()
        iterator = iter(original)
        states, expected = [], []
        while True:
            states.append(original.state_dict())
            try:
                expected.append(copy.deepcopy(next(iterator)))
            except StopIteration:
                break
        self.assertEqual(sum(b['_plan_epoch_end'] for b in expected), 3)
        self.assertTrue(expected[-1]['_plan_stage_end'])
        for offset, state in enumerate(states):
            resumed = self.dataset(prefetch_shards=0 if offset % 2 else 4, download_workers=1)
            resumed.load_state_dict(state)
            actual = list(resumed)
            self.equal(expected[offset:], actual)
            self.equal(original.state_dict(), resumed.state_dict())
        # No duplicate/missing next-token targets across the first epoch.
        flat = []
        for text in self.rows:
            if text:
                flat += self.tok(text)['input_ids'] + [255]
        batches = (len(flat) - 1) // 8
        first = expected[:batches]
        targets = [t for batch in first for row in batch['next_token_labels'].tolist() for t in row]
        self.assertEqual(targets, flat[1:1+batches*8])

    def test_global_batches_rank_partition_and_incomplete_tail(self):
        for world in (2, 3):
            per_rank = [list(self.dataset(rank=rank, world_size=world, epochs=2)) for rank in range(world)]
            self.assertEqual(len({len(b) for b in per_rank}), 1)
            flat = []
            for text in self.rows:
                if text:
                    flat += self.tok(text)['input_ids'] + [255]
            count = (len(flat) - 1) // (world * 8)
            self.assertEqual(len(per_rank[0]), count * 2)
            for step in range(count):
                joined = torch.cat([per_rank[r][step]['input_ids'] for r in range(world)]).flatten().tolist()
                self.assertEqual(joined, flat[step*world*8:(step+1)*world*8])
                for rank in range(world):
                    self.assertEqual(per_rank[rank][step]['_plan_epoch_end'], step == count-1)

    def test_cap_is_before_holdout_and_does_not_resample_each_epoch(self):
        self.spec = cli.dataclasses.replace(self.spec, max_unique_tokens=70)
        for side in ('train', 'tune'):
            partition = cli.DocumentPartition(.5, 11, side)
            flat, selected = [], 0
            for text in self.rows:
                if not text:
                    continue
                ids = (self.tok(text)['input_ids'] + [255])[:max(0, 70-selected)]
                selected += len(ids)
                if partition.accepts(text):
                    flat += ids
                if selected == 70:
                    break
            if len(flat) < 9:
                continue
            result = list(self.dataset(partition=partition, epochs=2))
            n = (len(flat) - 1) // 8
            for epoch in range(2):
                for j in range(n):
                    self.assertEqual(result[epoch*n+j]['input_ids'].flatten().tolist(), flat[j*8:(j+1)*8])

    def test_capped_mixture_source_resume_and_tuning_cycle(self):
        spec = cli.dataclasses.replace(self.spec, max_unique_tokens=17)
        for rank in (0, 1):
            def make():
                ds = cli.MixedPackedPretrainingDataset([spec], self.tok, 4, rank=rank, world_size=2)
                self.addCleanup(ds.close)
                return ds
            a = make(); it = iter(a)
            for _ in range(5): next(it)
            state = a.state_dict()
            expected = [next(it) for _ in range(10)]
            b = make(); b.load_state_dict(state); other = iter(b)
            self.equal(expected, [next(other) for _ in range(10)])
            self.equal(a.state_dict(), b.state_dict())

    def test_empty_epoch_rejected_and_state_checks(self):
        self.spec = cli.dataclasses.replace(self.spec, max_unique_tokens=4)
        with self.assertRaisesRegex(ValueError, 'no complete global microbatch'):
            next(iter(self.dataset()))
        state = self.dataset().state_dict()
        del state['epoch_stream']
        with self.assertRaisesRegex(ValueError, 'lookahead'):
            self.dataset().load_state_dict(state)

    def test_schedules_require_explicit_unknown_horizon(self):
        for schedule in ('constant', 'schedulefree_plus'):
            cli.resolve_component_schedules(schedule, total_steps=None)
        for schedule in ('linear', 'wsd'):
            with self.assertRaisesRegex(ValueError, 'unknown update horizon'):
                cli.resolve_component_schedules(schedule, total_steps=None)
            cli.resolve_component_schedules(schedule, {'total_steps': 100}, total_steps=None)
        with self.assertRaisesRegex(ValueError, 'unknown update horizon'):
            cli.resolve_component_schedules('schedulefree_plus', overrides={'router': 'linear'}, total_steps=None)
        cli.resolve_component_schedules('schedulefree_plus', overrides={
            'router': {'schedule': 'linear', 'options': {'total_steps': 100}}}, total_steps=None)

    def test_partial_accumulation_matches_actual_batch_mean(self):
        model = torch.nn.Linear(2, 1).double()
        other = copy.deepcopy(model)
        objective = torch.zeros((), dtype=torch.float64)
        x = torch.tensor([[1., 2.], [3., 5.], [7., 11.]], dtype=torch.float64)
        for row in x[:2]:
            loss = model(row).square().sum()
            (loss/8).backward(); objective += loss.detach()/8
        cli.rescale_partial_accumulation(model, objective, 8, 3)
        loss = model(x[2]).square().sum(); (loss/3).backward(); objective += loss.detach()/3
        expected = other(x).square().mean(); expected.backward()
        self.assertTrue(torch.allclose(objective, expected.detach()))
        for a,b in zip(model.parameters(), other.parameters()):
            self.assertTrue(torch.allclose(a.grad, b.grad))


class StreamingTrainerTests(unittest.TestCase):
    def setUp(self):
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / 'model'
        torch.manual_seed(123)
        config = LlamaConfig(vocab_size=256, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=128, bos_token_id=0, eos_token_id=255, pad_token_id=254,
            attention_dropout=.1)
        LlamaForCausalLM(config).save_pretrained(self.model)
        raw = Tokenizer(WordLevel({str(i): i for i in range(256)}, unk_token='0'))
        raw.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=raw, eos_token='255', pad_token='254', unk_token='0').save_pretrained(self.model)
        self.data = self.root / 'data'; self.data.mkdir()
        pq.write_table(pa.table({'text': [' '.join(map(str, range(1, 80)))]}), self.data / 'data.parquet')
        self.plan = self.root / 'plan.json'
        self.definition = {'schema_version': 1, 'stages': [
            {'name': 'first', 'epochs': 2, 'datasets': [
                {'repo': 'local', 'parquet_dir': str(self.data), 'max_unique_tokens': 54}]},
            {'name': 'second', 'max_tokens': 40, 'datasets': [{'repo': 'local', 'parquet_dir': str(self.data)}]}]}
        self.plan.write_text(json.dumps(self.definition))

    equal = StreamingEpochTests.equal

    def run_training(self, output, resume=None, extras=()):
        args = ['depth_cli.py', 'train', '--model', str(self.model), '--method', 'dense',
            '--max-executions', '1', '--training-plan', str(self.plan), '--output-dir', str(output),
            '--dtype', 'float32', '--batch-size', '2', '--sequence-length', '4',
            '--conditioning-tokens', '0', '--teacher-tune-fraction', '0',
            '--gradient-accumulation-steps', '5', '--gradient-accumulation-schedule', 'linear',
            '--gradient-accumulation-start', '2', '--gradient-accumulation-warmup-updates', '3',
            '--optimizer', 'adamc', '--lr-schedule', 'schedulefree_plus', '--save-every', '1',
            '--log-every', '1', '--validation-every', '0', '--wandb-mode', 'disabled',
            '--dataset-cache-dir', str(self.root / 'cache'), '--dataset-prefetch-shards', '2']
        if resume:
            args += ['--resume-from-checkpoint', str(resume)]
        args += list(extras)
        with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main()
        return torch.load(output / 'final.pt', weights_only=False)

    def test_real_train_resume_mid_epoch_and_at_stage_boundary(self):
        output = self.root / 'original'
        expected = self.run_training(output)
        self.assertEqual(expected['step'], 17)
        plan = expected['training_state']['training_plan']
        self.assertTrue(plan['complete'])
        self.assertEqual(plan['resolved_stages'][0]['epoch_end_steps'], [6, 12])
        self.assertEqual(plan['resolved_stages'][1]['start_step'], 12)
        for step in (5, 12):
            actual = self.run_training(self.root / f'resumed{step}', output / f'checkpoint-{step}.pt',
                                       ['--dataset-prefetch-shards', '0', '--dataset-download-workers', '1'])
            for key in ('model', 'optimizer', 'step'):
                self.equal(expected[key], actual[key])
            self.equal(expected['training_state'], actual['training_state'])
            self.assertTrue(cli.plan_checkpoint_metadata(load_training_plan(self.plan),
                actual['training_state']['training_plan']['resolved_stages'], 1, 17)['complete'])
        self.assertFalse(list(self.root.rglob('train.bin')))
        self.assertFalse(list(self.root.rglob('tune.bin')))
        receipt = json.loads(Path(str(output / 'final.pt') + '.plan.json').read_text())
        self.assertTrue(receipt['complete'])

    def test_multiple_unknown_epoch_stages_and_explicit_linear_schedule(self):
        self.definition['stages'][1] = {'name': 'second', 'epochs': 1, 'datasets': [
            {'repo': 'local', 'parquet_dir': str(self.data), 'max_unique_tokens': 25}]}
        self.plan.write_text(json.dumps(self.definition))
        result = self.run_training(self.root / 'linear', extras=[
            '--optimizer', 'adamw', '--lr-schedule', 'linear',
            '--lr-schedule-options', '{"total_steps": 30}'])
        self.assertEqual(result['step'], 15)
        stages = result['training_state']['training_plan']['resolved_stages']
        self.assertEqual([s['end_step'] for s in stages], [12, 15])
        self.assertTrue(result['training_state']['training_plan']['complete'])

    def test_explicit_stage_optimizer_reset_resumes_once(self):
        self.definition['stages'][1].update(max_tokens=80, optimization={
            'reset_optimizer': True, 'optimizer': 'adamw', 'lr_schedule': 'linear',
            'lr_schedule_options': {'total_steps': 30}})
        self.plan.write_text(json.dumps(self.definition))
        output = self.root / 'reset'
        expected = self.run_training(output)
        self.assertEqual(expected['step'], 22)
        for step in (12, 17):
            actual = self.run_training(self.root / f'reset_resume{step}',
                                       output / f'checkpoint-{step}.pt')
            for key in ('model', 'optimizer', 'training_state', 'step'):
                self.equal(expected[key], actual[key])

    def test_bulk_cached_plan_tokenizes_online_and_resumes(self):
        output = self.root / 'bulk'
        expected = self.run_training(output, extras=['--cache-train-datasets'])
        actual = self.run_training(self.root / 'bulk_resume', output / 'checkpoint-5.pt',
            ['--cache-train-datasets', '--dataset-prefetch-shards', '1', '--dataset-download-workers', '1'])
        for key in ('model', 'optimizer', 'training_state', 'step'):
            self.equal(expected[key], actual[key])
        self.assertFalse(list(self.root.rglob('*.arrow')))
        self.assertFalse(list(self.root.rglob('train.bin')))
        self.assertFalse(list(self.root.rglob('tune.bin')))


if __name__ == '__main__':
    unittest.main()
