"""Offline checks: python -m unittest discover -s tests -v."""
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_plan import load_training_plan, plan_matches_receipt


class PlanSchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'plan.json'
        self.raw = {'schema_version': 1, 'stages': [
            {'name': 'hq', 'epochs': 4, 'datasets': [{'repo': 'local', 'parquet_dir': 'data'}]},
            {'name': 'anneal', 'max_tokens': 64, 'datasets': [{'repo': 'test/repo', 'weight': 3}]}]}

    def parse(self, value):
        self.path.write_text(json.dumps(value))
        return load_training_plan(self.path)

    def test_defaults_and_semantic_hash(self):
        p = self.parse(self.raw)
        self.assertEqual(p['stages'][0]['datasets'][0]['parquet_dir'], str(self.path.parent / 'data'))
        self.assertEqual(p['stages'][1]['datasets'][0]['text_field'], 'text')
        edited = copy.deepcopy(self.raw); edited['description'] = 'Formatting and commentary are not training settings.'
        self.assertEqual(p['sha256'], self.parse(edited)['sha256'])
        edited['stages'][1]['max_tokens'] += 1
        self.assertNotEqual(p['sha256'], self.parse(edited)['sha256'])

    def test_invalid_horizons_and_sources(self):
        for change in ({'epochs': 0}, {'epochs': True}, {'max_tokens': 10},
                       {'datasets': []}, {'datasets': [{'repo': 'a'}, {'repo': 'b'}]}):
            with self.subTest(change=change):
                p = copy.deepcopy(self.raw); p['stages'][0].update(change)
                with self.assertRaises(ValueError): self.parse(p)
        p = copy.deepcopy(self.raw); p['stages'][1]['datasets'][0]['data_files'] = ['/absolute/*.parquet']
        with self.assertRaises(ValueError): self.parse(p)

    def test_overrides_require_explicit_reset(self):
        for opt in ({'lr_schedule': 'linear'}, {'reset_optimizer': False},
                    {'reset_optimizer': True, 'optimizer': 'bogus'},
                    {'reset_optimizer': True, 'learning_rate': -1}):
            p = copy.deepcopy(self.raw); p['stages'][1]['optimization'] = opt
            with self.subTest(opt=opt), self.assertRaises(ValueError): self.parse(p)
        p['stages'][1]['optimization'] = {'reset_optimizer': True, 'optimizer': 'adamw', 'lr_schedule': 'wsd'}
        self.assertEqual(self.parse(p)['stages'][1]['optimization'], p['stages'][1]['optimization'])

    def test_completion_receipt_is_bound_to_file_and_plan(self):
        ckpt = self.path.parent / 'final.pt'; ckpt.write_bytes(b'checkpoint')
        st = ckpt.stat()
        Path(str(ckpt) + '.plan.json').write_text(json.dumps(dict(
            sha256='a', complete=True, size=st.st_size, mtime_ns=st.st_mtime_ns)))
        self.assertTrue(plan_matches_receipt(ckpt, 'a'))
        self.assertFalse(plan_matches_receipt(ckpt, 'b'))
        ckpt.write_bytes(b'changed checkpoint')
        self.assertFalse(plan_matches_receipt(ckpt, 'a'))

    def test_nemotron_templates_select_synthetic_code_only(self):
        root = Path(__file__).resolve().parents[1] / 'training_plans'
        for stem in ('nemotron_two_stage', 'nemotron_two_stage_full'):
            with self.subTest(plan=stem):
                plan = load_training_plan(root / (stem + '.json'))
                code = plan['stages'][1]['datasets'][2]
                self.assertEqual(code['repo'], 'nvidia/Nemotron-Pretraining-Code-v2')
                self.assertEqual(code['text_field'], 'content')
                self.assertEqual(code['weight'], 262)
                self.assertEqual(code['sample_fraction'], 0.6)
                self.assertEqual(len(code['data_files']), 5)
                self.assertTrue(all(p.startswith('Synthetic-Code/') for p in code['data_files']))
                self.assertEqual(sum(s['weight'] for s in plan['stages'][1]['datasets']), 1263)


class PackedPlanTests(unittest.TestCase):
    def setUp(self):
        import depth_cli as cli
        self.cli = cli
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(dataset_download_workers=3, dataset_cache_dir=str(self.root/'cache'), hf_token=None,
            cache_train_datasets=False, batch_size=1, sequence_length=4, target_protocol='next-token')
        class Tokenizer:
            eos_token_id = 999
            special_tokens_map = {'eos_token': '999'}
            name_or_path = 'unit-test'
            def get_vocab(self): return {str(i): i for i in range(1000)}
            def __call__(self, text, **kw): return {'input_ids': [int(x) for x in text.split()]}
        self.tokenizer = Tokenizer()

    def source(self, tokens=65):
        import numpy as np
        path = self.root/'tokens.bin'
        np.arange(tokens, dtype='<u4').tofile(path)
        return self.cli.DatasetSourceSpec(repo='local', token_file=str(path), token_count=tokens, shuffle_blocks=True)

    def dataset(self, spec, rank=0, world_size=1):
        d = self.cli.MixedPackedPretrainingDataset([spec], self.tokenizer, 4, rank=rank, world_size=world_size)
        self.addCleanup(d.close)
        return d

    def test_prepared_rank_partition_and_cursor(self):
        spec = self.source()
        ranks = []
        for rank in range(2):
            it = iter(self.dataset(spec, rank, 2))
            ranks.append([tuple(next(it)['input_ids'].tolist()) for _ in range(8)])
        self.assertEqual(len(set(ranks[0] + ranks[1])), 16)
        d = self.dataset(spec); it = iter(d)
        for _ in range(19): next(it)  # Cursor in the second epoch.
        state = d.state_dict()
        expected = [next(it)['input_ids'].tolist() for _ in range(10)]
        resumed = self.dataset(spec); resumed.load_state_dict(state)
        restored = iter(resumed)
        self.assertEqual(expected, [next(restored)['input_ids'].tolist() for _ in range(10)])

    def test_epoch_resolution_and_preparation_cache(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        folder = self.root/'data'; folder.mkdir()
        pq.write_table(pa.table({'text': [' '.join(map(str, range(40)))]}), folder/'data.parquet')
        raw = {'schema_version': 1, 'stages': [{'name': 'hq', 'epochs': 4,
            'datasets': [{'repo': 'local', 'parquet_dir': str(folder), 'max_unique_tokens': 33}]}]}
        p = self.root/'plan.json'; p.write_text(json.dumps(raw)); plan = load_training_plan(p)
        a = self.cli.resolve_plan_runtime(plan, self.args, self.tokenizer, None, 2)
        b = self.cli.resolve_plan_runtime(plan, self.args, self.tokenizer, None, 2)
        self.assertEqual(a,b)
        self.assertEqual(a[0]['selected_tokens'], [33])
        self.assertEqual(a[0]['steps_per_epoch'], 4)
        self.assertEqual(a[0]['microsteps'], 16)
        self.assertEqual(a[0]['planned_input_tokens'], 128)

    def test_later_stage_missing_text_fails_before_preparation(self):
        from unittest.mock import patch
        good = dict(repo='good', parquet_dir=str(self.root))
        bad = dict(repo='metadata', parquet_dir=str(self.root), text_field='content')
        plan = {'stages':[{'name':'hq','epochs':4,'datasets':[good]},
                          {'name':'code','max_tokens':64,'datasets':[bad]}]}
        def stream(spec, *args, **kwargs):
            return iter([{'text':'3 4 5'}] if spec.repo=='good' else [{'commit_id':'abc'}])
        with patch.object(self.cli, 'load_managed_stream', side_effect=stream), patch.object(self.cli,'prepare_plan_corpus') as prepare:
            with self.assertRaisesRegex(ValueError, 'materialized text') as raised:
                self.cli.resolve_plan_runtime(plan, self.args, self.tokenizer, None, 1)
            self.assertIn("first-row columns=['commit_id']", str(raised.exception))
            self.assertIn('parquet_dir=', str(raised.exception))
            prepare.assert_not_called()

    def test_missing_pooled_content_reports_exact_pattern(self):
        from unittest.mock import patch
        source = dict(repo='nvidia/Nemotron-Pretraining-Code-v2', revision='a'*40,
                      text_field='content', data_files=['Synthetic-Code/*/*.parquet',
                                                      'Nemotron-Code-Metadata/*.parquet'])
        plan = {'stages': [{'name': 'hq_anneal', 'max_tokens': 64, 'datasets': [source]}]}
        def stream(spec, *args, **kwargs):
            return iter([{'content': '3 4 5'}] if spec.data_files[0].startswith('Synthetic-Code/')
                        else [{'commit_id': 'abc', 'rel_path': 'example.py'}])
        with patch.object(self.cli, 'load_managed_stream', side_effect=stream), \
                patch.object(self.cli, 'prepare_plan_corpus') as prepare:
            with self.assertRaises(ValueError) as raised:
                self.cli.resolve_plan_runtime(plan, self.args, self.tokenizer, None, 1)
            message = str(raised.exception)
            self.assertIn("data_files=['Nemotron-Code-Metadata/*.parquet']", message)
            self.assertIn("first-row columns=['commit_id', 'rel_path']", message)
            self.assertIn('change to the data mixture', message)
            prepare.assert_not_called()

    def test_synthetic_code_preflight_checks_all_five_categories(self):
        from unittest.mock import patch
        root = Path(__file__).resolve().parents[1] / 'training_plans'
        plan = load_training_plan(root / 'nemotron_two_stage.json')
        plan['stages'][0]['epochs'] = 1
        plan['stages'][0]['datasets'][0]['max_unique_tokens'] = 33
        plan['stages'][1]['max_tokens'] = 16
        for stage in plan['stages']:
            for source in stage['datasets']:
                source['revision'] = 'a' * 40
        patterns = []
        def stream(spec, *args, **kwargs):
            if spec.repo.endswith('Nemotron-Pretraining-Code-v2'):
                self.assertEqual(len(spec.data_files), 1)
                self.assertTrue(spec.data_files[0].startswith('Synthetic-Code/'))
                patterns.extend(spec.data_files)
            return iter([{spec.text_field: ' '.join(str(i) for i in range(40))}])
        with patch.object(self.cli, 'load_managed_stream', side_effect=stream), \
                patch('huggingface_hub.HfApi.dataset_info', side_effect=AssertionError('Already pinned')):
            runtime = self.cli.resolve_plan_runtime(plan, self.args, self.tokenizer, None, 1)
        self.assertEqual(patterns, plan['stages'][1]['datasets'][2]['data_files'])
        self.assertEqual(len(runtime), 2)
        self.assertEqual(runtime[0]['selected_tokens'], [33])
        self.assertEqual(runtime[1]['microsteps'], 4)

    def test_holdout_and_sampling_are_stable(self):
        train = self.cli.DocumentPartition(.25, 9, 'train')
        tune = self.cli.DocumentPartition(.25, 9, 'tune')
        spec = self.cli.DatasetSourceSpec(repo='local', sample_fraction=.6, sample_seed=1)
        first = [self.cli.plan_document_selected(spec, str(i)) for i in range(200)]
        random.seed(314)
        self.assertEqual(first, [self.cli.plan_document_selected(spec, str(i)) for i in range(200)])
        self.assertTrue(any(first) and not all(first))
        for i in range(200): self.assertNotEqual(train.accepts(str(i)), tune.accepts(str(i)))

    def test_pooled_shards_reuse_manifest_offline(self):
        from unittest.mock import patch
        spec = self.cli.DatasetSourceSpec(repo='test/repo', revision='a'*40,
                                         data_files=['first/*.parquet','second/*.parquet'])
        with patch('huggingface_hub.HfApi.list_repo_files', return_value=['first/a.parquet','second/b.parquet']) as api:
            first = self.cli.load_managed_stream(spec, None, cache_dir=self.args.dataset_cache_dir)
            second = self.cli.load_managed_stream(spec, None, cache_dir=self.args.dataset_cache_dir)
            self.assertEqual(api.call_count, 1)
            self.assertEqual(first._source_files, second._source_files)
            self.assertEqual(len(first._source_files), 2)

    def test_stage_boundaries_flush_partial_windows(self):
        c = self.cli.GradientAccumulationSchedule(2)
        stages = [{'start_step':0,'end_step':3},{'start_step':3,'end_step':7}]
        self.assertEqual(self.cli.plan_remaining_updates(c, stages, 0), 4)
        self.assertEqual(self.cli.plan_stage_at(stages, 3), 0)
        self.assertEqual(self.cli.plan_stage_at(stages, 4), 1)
        self.assertEqual(c.completed_updates, 0)


if __name__ == '__main__':
    unittest.main()
