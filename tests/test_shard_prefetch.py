"""Bounded on-demand downloads and exact continuation using offline Hub fixtures.

Run: python -m unittest discover -s tests -p 'test_shard_prefetch.py' -v
"""
from contextlib import redirect_stderr
import io
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import constants
from huggingface_hub.errors import LocalEntryNotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
import test_checkpoint_data_resume as resume_fixtures


class ShardPrefetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = []
        for i in range(18):
            path = self.root / f'{i}.parquet'
            pq.write_table(pa.table({'text': [f'{i} first', f'{i} second']}), path)
            self.files.append(str(path))

    def assert_no_workers(self):
        self.assertFalse([t.name for t in threading.enumerate()
                          if t.name.startswith('tbolt-shard-prefetch')])

    def test_parallel_completion_keeps_order_and_bounded_window(self):
        barrier = threading.Barrier(3, timeout=10)
        peers_done = threading.Event()
        lock = threading.Lock()
        started, finished = [], []

        def download(file, token):
            index = self.files.index(file)
            with lock:
                started.append(index)
            if index < 3:
                barrier.wait()
                if index == 0:
                    self.assertTrue(peers_done.wait(10))
            with lock:
                finished.append(index)
                if 1 in finished and 2 in finished:
                    peers_done.set()
            return file

        with patch.object(cli, '_cached_hub_file', side_effect=download):
            rows = cli._iter_cached_parquet(self.files, None, prefetch_shards=2, download_workers=8)
            try:
                self.assertEqual(next(rows), {'text': '0 first'})
                self.assertEqual(set(started), {0, 1, 2})
                self.assertNotEqual(finished[0], 0)
                self.assertEqual(next(rows), {'text': '0 second'})
                self.assertEqual(set(started), {0, 1, 2})
                # Exactly one new shard may enter when shard zero is consumed.
                self.assertEqual(next(rows), {'text': '1 first'})
            finally:
                rows.close()
        self.assertTrue(set(started).issubset({0, 1, 2, 3}))
        self.assert_no_workers()

    def test_workers_limit_and_close_cancels_queue(self):
        blocked = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        called = []
        def download(file, token):
            called.append(file)
            if file == self.files[1]:
                blocked.set()
                self.assertTrue(release.wait(10))
            return file
        with patch.object(cli, '_cached_hub_file', side_effect=download):
            paths = cli._iter_cached_shard_paths(self.files, None, 4, 1)
            self.assertEqual(next(paths), self.files[0])
            self.assertTrue(blocked.wait(10))
            # Synchronize on cancellation, not a timing-based sleep.
            from concurrent.futures import Future
            cancel = Future.cancel
            cancel_seen = threading.Event()
            attempts = 0
            def cancelled(future):
                nonlocal attempts
                result = cancel(future)
                attempts += 1
                if attempts == 4:
                    cancel_seen.set()
                return result
            def close():
                try:
                    paths.close()
                finally:
                    closed.set()
            with patch.object(Future, 'cancel', cancelled):
                closer = threading.Thread(target=close)
                closer.start()
                try:
                    self.assertTrue(cancel_seen.wait(10))
                    self.assertFalse(closed.is_set())
                finally:
                    release.set()
                    closer.join(10)
            self.assertTrue(closed.is_set())
        self.assertEqual(called, self.files[:2])
        self.assert_no_workers()

    def test_disabled_and_complete_iteration_keep_duplicates(self):
        order = [self.files[2], self.files[0], self.files[2]]
        for lookahead in (0, 1, 8):
            with self.subTest(lookahead=lookahead):
                rows = list(cli._iter_cached_parquet(order, None, lookahead, 2))
                self.assertEqual([row['text'] for row in rows],
                                 ['2 first', '2 second', '0 first', '0 second', '2 first', '2 second'])
                self.assert_no_workers()
        with patch.object(cli, '_cached_hub_file', side_effect=lambda file, token: file) as download:
            rows = cli._iter_cached_parquet(self.files, None)
            next(rows)
            rows.close()
            self.assertEqual(download.call_count, 1)
        self.assertEqual(list(cli._iter_cached_shard_paths([], None, 3, 2)), [])

    def test_errors_surface_in_consumption_order_and_cleanup(self):
        for lookahead in (0, 2):
            def download(file, token):
                if file == self.files[1]:
                    raise OSError('later shard failed')
                return file
            with patch.object(cli, '_cached_hub_file', side_effect=download):
                rows = cli._iter_cached_parquet(self.files, None, lookahead, 2)
                self.assertEqual(next(rows)['text'], '0 first')
                self.assertEqual(next(rows)['text'], '0 second')
                with self.assertRaisesRegex(OSError, 'later shard failed'):
                    next(rows)
                self.assert_no_workers()
        bad = self.root / 'broken.parquet'
        bad.write_text('not parquet')
        rows = cli._iter_cached_parquet([str(bad)] + self.files, None, 2, 2)
        with self.assertRaises(pa.ArrowInvalid):
            next(rows)
        self.assert_no_workers()

    def test_concurrent_xet_401_retries_each_shard_once_over_http(self):
        barrier = threading.Barrier(3, timeout=10)
        calls = []
        lock = threading.Lock()
        def download(**options):
            if options.get('local_files_only'):
                raise LocalEntryNotFoundError('fixture miss')
            index = int(Path(options['filename']).stem)
            http = constants.HF_HUB_DISABLE_XET
            with lock:
                calls.append((index, http))
            if not http:
                barrier.wait()
                raise RuntimeError('File reconstruction error: CAS Client Error: 401 Unauthorized')
            return self.files[index]
        urls = [f'hf://datasets/fixture/test@{"a" * 40}/{i}.parquet' for i in range(6)]
        log = io.StringIO()
        with patch.dict(cli.os.environ, {'HF_HUB_OFFLINE': '0', 'HF_DATASETS_OFFLINE': '0'}), \
                patch.object(constants, 'HF_HUB_OFFLINE', False), \
                patch.object(constants, 'HF_HUB_DISABLE_XET', False), \
                patch('huggingface_hub.hf_hub_download', side_effect=download), redirect_stderr(log):
            rows = list(cli._iter_cached_parquet(urls, 'fixture-token', 2, 3))
        self.assertEqual([r['text'] for r in rows],
                         [f'{i} {suffix}' for i in range(6) for suffix in ('first', 'second')])
        self.assertEqual(sorted(calls), [(i, h) for i in range(6)
                                        for h in ((False, True) if i < 3 else (True,))])
        self.assertEqual(log.getvalue().count('Retrying over HTTP'), 1)
        self.assertNotIn('fixture-token', log.getvalue())
        self.assert_no_workers()

    def test_schema_probes_do_not_prefetch_or_prepare_tokens(self):
        names = [f'{i}.parquet' for i in range(len(self.files))]
        source = dict(repo='fixture/plan', revision='a' * 40, data_files=['*.parquet'],
                      max_unique_tokens=6)
        plan = {'stages': [dict(name='first', epochs=2, datasets=[source]),
                           dict(name='next', max_tokens=100, datasets=[{**source, 'max_unique_tokens': None}])]}
        for file in self.files:
            pq.write_table(pa.table({'text': ['1 2 3 4 5 6 7 8 9', '10 11']}), file)
        args = SimpleNamespace(hf_token=None, dataset_cache_dir=str(self.root / 'cache'),
            dataset_download_workers=2, dataset_prefetch_shards=2, cache_train_datasets=False,
            sequence_length=2, batch_size=1, target_protocol='next-token')
        calls = []
        def download(file, token):
            calls.append(file)
            return self.files[int(Path(file).stem)]
        load = cli.load_managed_stream
        settings = []
        def tracked(spec, *a, **kw):
            settings.append(kw.get('prefetch_shards', 0))
            return load(spec, *a, **kw)
        with patch('huggingface_hub.HfApi.list_repo_files', return_value=names), \
                patch.object(cli, '_cached_hub_file', side_effect=download), \
                patch.object(cli, 'load_managed_stream', side_effect=tracked):
            stages = cli.resolve_plan_runtime(plan, args, resume_fixtures.NumberTokenizer(), None, 1)
        self.assertEqual(settings, [0, 0])
        self.assertIsNone(stages[0]['microsteps'])
        self.assertEqual(len(calls), 2)  # Only the two schema probes.
        self.assertFalse(list(self.root.rglob('*.bin')))
        self.assertIsNone(stages[1]['train_sources'][0]['token_file'])
        self.assert_no_workers()

    def test_cli_validation(self):
        parser = cli.build_parser()
        for command in (['train'], ['evaluate', '--checkpoint', 'test.pt'],
                        ['cache-datasets'], ['buddy-prior', '--output-file', 'prior.json']):
            self.assertEqual(parser.parse_args(command).dataset_prefetch_shards, 0)
            self.assertEqual(parser.parse_args(command + ['--dataset-prefetch-shards', '4']).dataset_prefetch_shards, 4)
        for bad in ('-1', '1.5', 'abc', True, None):
            with self.subTest(bad=bad), self.assertRaises(cli.argparse.ArgumentTypeError):
                cli.nonnegative_prefetch_shards(bad)

    def test_streaming_epoch_prefetch_and_resume_preserve_lookahead(self):
        for i, file in enumerate(self.files):
            pq.write_table(pa.table({'text': [' '.join(str(i * 20 + j) for j in range(20))]}), file)
        spec = cli.DatasetSourceSpec(repo='fixture/epoch', revision='a' * 40, data_files=['*.parquet'])
        calls = []
        def download(file, token):
            calls.append(file)
            return self.files[int(Path(file).stem)]
        def make(prefetch, workers):
            return cli.StreamingEpochDataset([spec], resume_fixtures.NumberTokenizer(),
                sequence_length=4, epochs=2, batch_size=1, prefetch_shards=prefetch,
                download_workers=workers, cache_dir=str(self.root / 'cache'))
        with patch('huggingface_hub.HfApi.list_repo_files', return_value=[Path(p).name for p in self.files]), \
                patch.object(cli, '_cached_hub_file', side_effect=download):
            original = make(2, 3)
            iterator = iter(original)
            next(iterator)
            state = original.state_dict()
            self.assertEqual(len(state['epoch_stream']['pending_batch']), 1)
            original.close()
            self.assertLessEqual(len(calls), 3)  # Current shard plus bounded lookahead only.
            resumed = make(0, 1)
            resumed.load_state_dict(state)
            actual = list(resumed)
            expected = list(make(2, 2))[1:]
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                for key in a:
                    if isinstance(a[key], cli.torch.Tensor):
                        self.assertTrue(cli.torch.equal(a[key], b[key]))
                    else:
                        self.assertEqual(a[key], b[key])
            self.assertEqual(sum(b['_plan_epoch_end'] for b in actual), 2)
        self.assert_no_workers()

    def test_bulk_mode_receives_prefetch_window_without_an_outer_pool(self):
        spec = cli.DatasetSourceSpec(repo='fixture/bulk', revision='a' * 40, data_files=['*.parquet'])
        with patch('huggingface_hub.HfApi.list_repo_files', return_value=['0.parquet', '1.parquet']), \
                patch.object(cli, '_cache_hub_files', return_value=self.files[:2]) as bulk, \
                patch.object(cli, 'ThreadPoolExecutor', side_effect=AssertionError('unexpected prefetch pool')):
            ds = cli.load_managed_stream(spec, None, cache_all=True, cache_dir=str(self.root / 'cache'),
                                         prefetch_shards=4, download_workers=3)
            self.assertEqual(len(list(ds)), 4)
            self.assertEqual(bulk.call_args.args[-2:], (3, 4))

    def test_cache_only_probes_do_not_flip_offline_flags_during_transfers(self):
        from concurrent.futures import ThreadPoolExecutor
        from datasets import config as data_config
        ready = threading.Barrier(3, timeout=10)
        release = threading.Event()
        entered = threading.Event()
        def download(**options):
            if options.get('local_files_only'):
                raise LocalEntryNotFoundError('fixture miss')
            self.assertFalse(constants.HF_HUB_OFFLINE)
            ready.wait()  # Both network transfers must run concurrently.
            self.assertTrue(release.wait(10))
            self.assertFalse(constants.HF_HUB_OFFLINE)
            return self.files[0]
        def probe():
            with cli._hf_cache_only():
                entered.set()
                self.assertTrue(constants.HF_HUB_OFFLINE)
                with cli._hf_cache_only():  # Nesting restores the outer flags.
                    self.assertTrue(data_config.HF_DATASETS_OFFLINE)
                self.assertTrue(constants.HF_HUB_OFFLINE)
        with patch.dict(os.environ, {'HF_HUB_OFFLINE': '0', 'HF_DATASETS_OFFLINE': '0'}), \
                patch.object(constants, 'HF_HUB_OFFLINE', False), \
                patch.object(data_config, 'HF_DATASETS_OFFLINE', False), \
                patch('huggingface_hub.hf_hub_download', side_effect=download), \
                ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(cli._cached_hub_file, f'hf://datasets/test/repo/{i}.parquet', None)
                       for i in range(2)]
            ready.wait()
            check = pool.submit(probe)
            try:
                self.assertFalse(entered.wait(.1))
            finally:
                release.set()
            for future in futures:
                self.assertEqual(future.result(timeout=10), self.files[0])
            check.result(timeout=10)
            self.assertTrue(entered.is_set())
            self.assertFalse(constants.HF_HUB_OFFLINE)
            self.assertFalse(data_config.HF_DATASETS_OFFLINE)
            self.assertEqual(os.environ['HF_HUB_OFFLINE'], '0')

    def test_transfer_waits_until_probe_restores_online_mode(self):
        from concurrent.futures import ThreadPoolExecutor
        called = threading.Event()
        attempted = threading.Event()
        def transfer(path, token):
            self.assertFalse(constants.HF_HUB_OFFLINE)
            called.set()
            return self.files[0]
        def read():
            attempted.set()
            return cli._cached_hub_file('hf://datasets/test/repo/file.parquet', None)
        with patch.object(constants, 'HF_HUB_OFFLINE', False), \
                patch.object(cli, '_cached_hub_file_transfer', side_effect=transfer), \
                ThreadPoolExecutor(max_workers=1) as pool:
            with cli._hf_cache_only():
                result = pool.submit(read)
                self.assertTrue(attempted.wait(10))
                self.assertFalse(called.wait(.1))
            self.assertEqual(result.result(timeout=10), self.files[0])
            self.assertTrue(called.is_set())

    def test_launcher_forwards_settings_and_rejects_invalid_lookahead(self):
        root = Path(__file__).resolve().parents[1]
        env = {**os.environ, 'PYTHON': sys.executable, 'DRY_RUN': '1', 'RUN_EVAL': '1',
               'TRAINING_PLAN': str(root / 'training_plans/nemotron_two_stage.json'),
               'CACHE_TRAIN_DATASETS': '0', 'DATASET_PREFETCH_SHARDS': '4',
               'DATASET_DOWNLOAD_WORKERS': '3', 'SEEDS': '1234', 'WANDB_MODE': 'disabled'}
        for suite, selection in [('baselines', 'compare_tbolt_c075_p050'),
                                  ('tbolt', 'teacher_kan_saturating_bilevel_c150_p075'),
                                  ('baselines', 'port_buddy_c075_p050')]:
            with self.subTest(suite=suite):
                env.update(EXPERIMENT_SUITE=suite, EXPERIMENT_FILTER=selection,
                           OUTPUT_ROOT=str(self.root / suite))
                run = subprocess.run(['bash', str(root / 'run_all_experiments.sh')],
                                     cwd=root, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn('--dataset-prefetch-shards 4', run.stdout)
                self.assertIn('--dataset-download-workers 3', run.stdout)
                self.assertNotIn('--cache-train-datasets', run.stdout)
                evaluation = [line for line in run.stdout.splitlines() if line.startswith('CMD:') and ' evaluate ' in line]
                self.assertEqual(len(evaluation), 1, run.stdout)
                self.assertIn('--dataset-prefetch-shards 4', evaluation[0])
                if 'buddy' in selection:
                    commands = [line for line in run.stdout.splitlines() if line.startswith('CMD:')]
                    prior = next(line for line in commands if ' buddy-prior ' in line)
                    self.assertIn('--dataset-prefetch-shards 4', prior)
        env.update(CACHE_ONLY='1', CACHE_TRAIN_DATASETS='1')
        cached = subprocess.run(['bash', str(root / 'run_all_experiments.sh')],
                                cwd=root, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(cached.returncode, 0, cached.stdout + cached.stderr)
        self.assertIn(' cache-datasets ', cached.stdout)
        self.assertIn('--dataset-prefetch-shards 4', cached.stdout)
        env['DATASET_PREFETCH_SHARDS'] = '-1'
        run = subprocess.run(['bash', str(root / 'run_all_experiments.sh')],
                             cwd=root, env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('must be a nonnegative integer', run.stdout + run.stderr)


class PrefetchResumeTests(unittest.TestCase):
    """Reuse native Hub/Parquet checkpoint oracles with lazy, changing lookahead."""
    def setUp(self):
        resume_fixtures.CheckpointDataResumeTests.setUp(self)
        self.dataset_calls = 0

    commit = staticmethod(resume_fixtures.CheckpointDataResumeTests.commit)
    serve = resume_fixtures.CheckpointDataResumeTests.serve
    spec = resume_fixtures.CheckpointDataResumeTests.spec
    loader = staticmethod(resume_fixtures.CheckpointDataResumeTests.loader)
    disk_state = resume_fixtures.CheckpointDataResumeTests.disk_state
    assert_tree_equal = resume_fixtures.CheckpointDataResumeTests.assert_tree_equal
    optimizer = resume_fixtures.CheckpointDataResumeTests.optimizer
    train_update = resume_fixtures.CheckpointDataResumeTests.train_update

    def dataset(self, specs=None, **options):
        self.dataset_calls += 1
        options.setdefault('cache_all', False)
        options.setdefault('prefetch_shards', 2 if self.dataset_calls % 2 else 0)
        return resume_fixtures.CheckpointDataResumeTests.dataset(self, specs, **options)

    test_numbered_row_oracle = resume_fixtures.CheckpointDataResumeTests.test_numbered_rows_match_independent_oracle_through_epochs
    test_every_resume_boundary = resume_fixtures.CheckpointDataResumeTests.test_disk_resume_every_sample_boundary_long_rows_shards_and_epochs
    test_weighted_sampling_partitions = resume_fixtures.CheckpointDataResumeTests.test_weighted_sources_partition_sampling_batch_and_target_protocols
    test_rank_cursors = resume_fixtures.CheckpointDataResumeTests.test_rank_specific_raw_row_cursors
    test_real_checkpoint_optimizer_rng = resume_fixtures.CheckpointDataResumeTests.test_real_checkpoint_model_optimizer_rng_and_scheduled_accumulation
    test_teacher_tune_cursor = resume_fixtures.CheckpointDataResumeTests.test_teacher_tuning_cursor_resumes_independently
    test_prepared_plan_resume = resume_fixtures.CheckpointDataResumeTests.test_prepared_plan_blocks_resume_and_report_their_own_cursor_unit
    test_configuration_manifest_resume = resume_fixtures.CheckpointDataResumeTests.test_standard_split_manifest_prepared_cache_resume


if __name__ == '__main__':
    unittest.main()
