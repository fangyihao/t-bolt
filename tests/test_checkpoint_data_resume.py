"""Exact next-sample/checkpoint continuation across bounded bulk caching.

Uses real Parquet, Hub cache writes, shared shard worker pools, packing, optimizer
and checkpoint routines. Hub metadata and file transport are offline fixtures.
"""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import constants, RepoFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
from depth_models.dense_config import DenseConfig
from depth_models.teacher_hyperopt import TeacherHyperOptimizer


class NumberTokenizer:
    eos_token_id = 255
    name_or_path = 'number-fixture'
    special_tokens_map = {'eos_token': '255'}

    def get_vocab(self):
        return {str(i): i for i in range(256)}

    def __call__(self, text, **kwargs):
        return {'input_ids': [int(word) for word in text.split()]}


class TinyLM(torch.nn.Module):
    method_name = 'dense'

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(256, 8)
        self.dropout = torch.nn.Dropout(.2)
        self.projection = torch.nn.Linear(8, 256)
        self.depth_config = DenseConfig()

    def router_parameters(self):
        return []

    def recursive_residual_parameters(self):
        return []

    def forward(self, batch):
        logits = self.projection(self.dropout(self.embedding(batch['input_ids'])))
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1),
                                                batch['next_token_labels'].flatten())


class CheckpointDataResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tokenizer = NumberTokenizer()
        self.device = torch.device('cpu')
        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '0', 'HF_DATASETS_OFFLINE': '0'}))
        self.enterContext(patch.object(constants, 'HF_HUB_OFFLINE', False))
        self.enterContext(patch.object(constants, 'HF_HUB_DISABLE_XET', True))
        self.enterContext(patch.object(constants, 'HF_HUB_DISABLE_SHARED_BLOBS', True))
        self.enterContext(patch.object(constants, 'HF_HUB_CACHE', str(self.root / 'hub')))
        self.contents, self.rows, self.downloads = {}, {}, []
        for source in range(2):
            repo = f'fixture/source{source}'
            self.contents[repo] = {}
            for shard in range(3):
                base = source * 90 + shard * 20 + 1
                rows = [None, '', '   ', str(base),
                        ' '.join(str(base + i) for i in range(1, 18)),
                        f'{base + 18} {base + 19}']
                name = f'text/{shard}.parquet'
                output = io.BytesIO()
                pq.write_table(pa.table({'text': rows}), output)
                self.contents[repo][name] = output.getvalue()
                self.rows[repo, name] = rows
            # Must never be selected by the text-only plan.
            self.contents[repo]['metadata/unused.parquet'] = b'not a text parquet'
        self.enterContext(patch('huggingface_hub.HfApi.list_repo_files',
                                side_effect=lambda repo, **kw: list(self.contents[repo])))
        self.enterContext(patch('huggingface_hub.HfApi.repo_info',
                                side_effect=lambda repo_id, **kw: SimpleNamespace(sha=self.commit(repo_id))))
        self.enterContext(patch('huggingface_hub.HfApi.list_repo_tree', side_effect=lambda repo_id, **kw:
            iter(RepoFile(path=name, size=len(data), oid=hashlib.sha256(data).hexdigest())
                 for name, data in self.contents[repo_id].items())))
        session = self.enterContext(httpx.Client(transport=httpx.MockTransport(self.serve)))
        self.enterContext(patch('huggingface_hub.utils._http.get_session', return_value=session))

    @staticmethod
    def commit(repo):
        return hashlib.sha1(repo.encode()).hexdigest()

    def serve(self, request):
        parts = request.url.path.strip('/').split('/')
        self.assertEqual(parts[0], 'datasets')
        self.assertEqual(parts[3], 'resolve')
        repo, name = '/'.join(parts[1:3]), '/'.join(parts[5:])
        self.assertIn(parts[4], (self.commit(repo), 'main'))
        self.assertTrue(name.startswith('text/'), name)
        data = self.contents[repo][name]
        headers = {'X-Repo-Commit': self.commit(repo), 'ETag': hashlib.sha256(data).hexdigest(),
                   'Content-Length': str(len(data))}
        if request.method == 'GET':
            self.downloads.append((repo, name))
            return httpx.Response(200, headers=headers, content=data)
        self.assertEqual(request.method, 'HEAD')
        return httpx.Response(200, headers=headers)

    def spec(self, index=0, **options):
        return cli.DatasetSourceSpec(repo=f'fixture/source{index}', data_files=['text/*.parquet'],
                                     sample_seed=17, **options)

    def dataset(self, specs=None, **options):
        kwargs = dict(sequence_length=5, seed=42, cache_all=True,
                      cache_dir=str(self.root / 'datasets'), download_workers=3)
        kwargs.update(options)
        dataset = cli.MixedPackedPretrainingDataset(specs or [self.spec()], self.tokenizer, **kwargs)
        self.addCleanup(dataset.close)
        return dataset

    @staticmethod
    def loader(dataset, batch_size=1):
        return iter(cli.DataLoader(dataset, batch_size=batch_size, num_workers=0,
                                   generator=torch.Generator().manual_seed(123)))

    def assert_tree_equal(self, expected, actual):
        if torch.is_tensor(expected):
            self.assertTrue(torch.equal(expected, actual))
        elif isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual))
            for key in expected:
                self.assert_tree_equal(expected[key], actual[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual))
            for a, b in zip(expected, actual):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(expected, actual)

    def disk_state(self, dataset, batch_size=1, cap=1):
        state = cli.collect_training_data_state(dataset, batch_size, cap, self.device)
        path = self.root / 'data-state.pt'
        torch.save(state, path)
        return torch.load(path, weights_only=False)

    def test_numbered_rows_match_independent_oracle_through_epochs(self):
        spec = self.spec()
        names = sorted(n for n in self.contents[spec.repo] if n.startswith('text/'))
        random.Random(spec.sample_seed).shuffle(names)
        flat = []
        for name in names:
            for text in self.rows[spec.repo, name]:
                if isinstance(text, str) and text.strip():
                    flat.extend(map(int, text.split()))
                    flat.append(self.tokenizer.eos_token_id)
        length = 5
        chunks = [flat[i:i + length + 1] for i in range(0, len(flat) - length, length)]
        dataset = self.dataset()
        batches = self.loader(dataset)
        for i in range(len(chunks) * 2 + 3):
            expected = chunks[i % len(chunks)]
            batch = next(batches)
            self.assertEqual(batch['input_ids'][0].tolist(), expected[:-1])
            self.assertEqual(batch['next_token_labels'][0].tolist(), expected[1:])
        self.assertEqual(len(self.downloads), 3)  # Epoch restarts reuse native cache.

    def test_disk_resume_every_sample_boundary_long_rows_shards_and_epochs(self):
        # Check every boundary over more than two epochs, not just a lucky
        # document boundary. Includes a buffer longer than a whole next sample.
        dataset = self.dataset()
        batches = self.loader(dataset)
        saw_long_buffer, saw_epoch, saw_skipped_rows = False, False, False
        states, expected = [], []
        for _ in range(40):
            states.append(self.disk_state(dataset))
            expected.append(copy.deepcopy(next(batches)))
            cursor = dataset.state_dict()['sources'][0]
            saw_long_buffer |= len(cursor['buffer']) > 6
            saw_epoch |= cursor['epoch'] > 0
            saw_skipped_rows |= cursor['rows_consumed'] >= 5
        for offset, state in enumerate(states[:-5]):
            resumed = self.dataset(download_workers=1 if offset % 2 else 32)
            cli.restore_training_data_state(state, resumed, 1, 1, self.device)
            restored = self.loader(resumed)
            for batch in expected[offset:offset + 5]:
                self.assert_tree_equal(batch, next(restored))
            resumed.close()
        self.assertTrue(saw_long_buffer and saw_epoch and saw_skipped_rows)
        self.assertEqual(len(self.downloads), 3)

    def test_weighted_sources_partition_sampling_batch_and_target_protocols(self):
        specs = [self.spec(0, weight=1, sample_fraction=.85), self.spec(1, weight=3)]
        for target in ('next-token', 'shifted-labels'):
            for side in ('train', 'tune'):
                with self.subTest(target=target, side=side):
                    partition = cli.DocumentPartition(.35, 31, side)
                    original = self.dataset(specs, partition=partition, target_protocol=target)
                    batches = self.loader(original, 2)
                    for _ in range(9):
                        next(batches)
                    state = self.disk_state(original, batch_size=2, cap=4)
                    expected = [copy.deepcopy(next(batches)) for _ in range(15)]
                    resumed = self.dataset(specs, partition=partition, target_protocol=target, download_workers=32)
                    cli.restore_training_data_state(state, resumed, 2, 4, self.device)
                    restored = self.loader(resumed, 2)
                    for batch in expected:
                        self.assert_tree_equal(batch, next(restored))
                    self.assert_tree_equal(original.state_dict(), resumed.state_dict())

    def test_rank_specific_raw_row_cursors(self):
        for world_size in (2, 3):  # Three shards: row splitting vs shard splitting.
            originals, expected, gathered = [], [], []
            for rank in range(world_size):
                original = self.dataset(rank=rank, world_size=world_size)
                batches = self.loader(original)
                for _ in range(7):
                    next(batches)
                originals.append((original, batches))
                gathered.append({'rank': rank, 'dataset': original.state_dict(),
                                 'rng': cli.capture_rank_rng_state(self.device)})
            for rank, (original, batches) in enumerate(originals):
                def gather(output, local):
                    self.assertEqual(local['rank'], rank)
                    self.assert_tree_equal(local['dataset'], gathered[rank]['dataset'])
                    output[:] = copy.deepcopy(gathered)
                with patch.object(cli.dist, 'is_initialized', return_value=True), \
                        patch.object(cli.dist, 'get_rank', return_value=rank), \
                        patch.object(cli.dist, 'get_world_size', return_value=world_size), \
                        patch.object(cli.dist, 'all_gather_object', side_effect=gather):
                    saved = self.disk_state(original)
                expected = [copy.deepcopy(next(batches)) for _ in range(12)]
                resumed = self.dataset(rank=rank, world_size=world_size, download_workers=1)
                cli.restore_training_data_state(saved, resumed, 1, 1, self.device)
                restored = self.loader(resumed)
                for batch in expected:
                    self.assert_tree_equal(batch, next(restored))
                self.assert_tree_equal(original.state_dict(), resumed.state_dict())

    def test_prepared_plan_blocks_resume_and_report_their_own_cursor_unit(self):
        import numpy as np
        path = self.root / 'prepared.bin'
        np.arange(100, dtype='<u4').tofile(path)
        spec = cli.DatasetSourceSpec(repo='prepared-stage', token_file=str(path),
                                     token_count=100, shuffle_blocks=True)
        dataset = self.dataset([spec])
        dataset.plan_metadata = {'stage_name': 'hq'}
        batches = self.loader(dataset, 2)
        for _ in range(13):
            next(batches)
        state = self.disk_state(dataset, 2)
        expected = [copy.deepcopy(next(batches)) for _ in range(12)]
        resumed = self.dataset([spec], download_workers=32)
        resumed.plan_metadata = {'stage_name': 'hq'}
        cli.restore_training_data_state(state, resumed, 2, 1, self.device)
        log = []
        logger = SimpleNamespace(log=lambda message, step: log.append(message))
        before = resumed.state_dict()
        cli.log_data_resume_state(logger, resumed, 13)
        self.assert_tree_equal(before, resumed.state_dict())
        self.assertIn('stage=hq samples_emitted=26', log[0])
        self.assertIn('blocks_consumed=', log[1])
        self.assertNotIn('raw_rows_consumed', log[1])
        restored = self.loader(resumed, 2)
        for batch in expected:
            self.assert_tree_equal(batch, next(restored))
        self.assert_tree_equal(dataset.state_dict(), resumed.state_dict())

    def test_resume_logging_does_not_advance_raw_or_tuning_data(self):
        dataset = self.dataset()
        batches = self.loader(dataset, 2)
        next(batches)
        before = dataset.state_dict()
        log = []
        logger = SimpleNamespace(log=lambda message, step: log.append(message))
        cli.log_data_resume_state(logger, dataset, 1, stream='teacher_tune')
        self.assert_tree_equal(before, dataset.state_dict())
        self.assertIn('stream=teacher_tune rank=0 samples_emitted=2', log[0])
        cursor = before['sources'][0]
        self.assertIn(f"raw_rows_consumed={cursor['rows_consumed']}", log[1])
        self.assertIn(f"buffered_tokens={len(cursor['buffer'])}", log[1])

    def test_serial_file_cache_and_bounded_bulk_resume_match(self):
        original = self.dataset()
        # The former bulk path called hf_hub_download once per selected shard.
        def previous_bulk(files, token, workers, prefetch_shards=0):
            return [cli._cached_hub_file(file, token) for file in files]
        with patch.object(cli, '_cache_hub_files', side_effect=previous_bulk):
            iterator = self.loader(original)
            for _ in range(6):
                next(iterator)
            state = self.disk_state(original)
            expected = [copy.deepcopy(next(iterator)) for _ in range(3)]
        downloaded_before = list(self.downloads)
        resumed = self.dataset(download_workers=32, prefetch_shards=3)
        cli.restore_training_data_state(state, resumed, 1, 1, self.device)
        restored = self.loader(resumed)
        for batch in expected:
            self.assert_tree_equal(batch, next(restored))
        self.assertEqual(self.downloads, downloaded_before)
        self.assert_tree_equal(original.state_dict(), resumed.state_dict())

    def test_standard_split_manifest_prepared_cache_resume(self):
        spec = cli.DatasetSourceSpec(repo='fixture/source0', config='fixture')
        identity = json.dumps([spec.repo, spec.config, spec.split, spec.revision])
        manifest = self.root / 'datasets' / 'cache_first_manifests' / (hashlib.sha256(identity.encode()).hexdigest() + '.json')
        manifest.parent.mkdir(parents=True)
        names = ['text/2.parquet', 'text/0.parquet', 'text/1.parquet']
        manifest.write_text(json.dumps({'identity': identity,
            'files': [f'hf://datasets/{spec.repo}/{name}' for name in names]}))
        with patch('datasets.load_dataset', side_effect=OSError('no direct Hub prepared cache')):
            original = self.dataset([spec])
            if original.cache_all:
                # Emulate an older bulk run's prepared Arrow source. Current
                # readers must reuse it so the checkpoint identity is stable.
                from datasets import load_dataset_builder
                urls = json.loads(manifest.read_text())['files']
                local = cli._cache_hub_files(urls, None, 3)
                builder = load_dataset_builder('parquet', data_files={'train': local},
                                               cache_dir=str(self.root / 'datasets'))
                builder.download_and_prepare()
            iterator = self.loader(original, 2)
            for _ in range(4):
                next(iterator)
            saved = self.disk_state(original, 2)
            expected = [copy.deepcopy(next(iterator)) for _ in range(12)]
            resumed = self.dataset([spec], download_workers=32)
            cli.restore_training_data_state(saved, resumed, 2, 1, self.device)
            restored = self.loader(resumed, 2)
            for batch in expected:
                self.assert_tree_equal(batch, next(restored))
            self.assert_tree_equal(original.state_dict(), resumed.state_dict())
        self.assertEqual(len(self.downloads), 3)

    def test_resume_rejects_changed_data_and_settings(self):
        specs = [self.spec(0), self.spec(1)]
        original = self.dataset(specs)
        batches = self.loader(original)
        for _ in range(5):
            next(batches)
        state = self.disk_state(original)
        for changes in ({'sequence_length': 6}, {'seed': 43}, {'cache_all': False},
                        {'partition': cli.DocumentPartition(.1, 31, 'train')}, {'world_size': 2}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'Exact'):
                cli.restore_training_data_state(state, self.dataset(specs, **changes), 1, 1, self.device)
        with self.assertRaisesRegex(ValueError, 'Exact'):
            cli.restore_training_data_state(state, self.dataset(specs[::-1]), 1, 1, self.device)
        for local in (self.root / 'hub').glob('datasets--fixture--source*/blobs/*'):
            stat = local.stat()
            os.utime(local, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
        changed = self.dataset(specs)
        cli.restore_training_data_state(state, changed, 1, 1, self.device)
        with self.assertRaisesRegex(ValueError, 'Dataset source changed'):
            next(self.loader(changed))

    def optimizer(self, model, algorithm='adamc', schedule='schedulefree_plus'):
        return cli.build_optimizer(model, algorithm, .001, .001, 0.,
            lr_schedule=schedule, schedulefree_options=({'warmup_steps': 2} if schedule == 'schedulefree_plus' else {}),
            total_steps=30)

    def train_update(self, model, optimizer, iterator, clock):
        size = clock.value()
        objective, batches, losses = 0., [], []
        for _ in range(size):
            batch = next(iterator)
            batches.append(copy.deepcopy(batch))
            loss = model(batch)
            losses.append(float(loss.detach()))
            (loss / size).backward()
            objective += float(loss.detach()) / size
        optimizer.step(function_value=objective)
        optimizer.zero_grad()
        clock.complete_window(size)
        return batches, losses

    def test_real_checkpoint_model_optimizer_rng_and_scheduled_accumulation(self):
        random.seed(52)
        torch.manual_seed(52)
        dataset = self.dataset([self.spec(0), self.spec(1, weight=2)])
        iterator = self.loader(dataset, 2)
        model = TinyLM()
        optimizer = self.optimizer(model)
        clock = cli.GradientAccumulationSchedule(4, 'linear', 1, 5)
        for _ in range(4):
            self.train_update(model, optimizer, iterator, clock)
        checkpoint_step = clock.completed_microsteps
        path = str(self.root / f'checkpoint-{checkpoint_step}.pt')
        cli.save_training_checkpoint(path, model, optimizer, checkpoint_step,
            dataset=dataset, batch_size=2, gradient_accumulation_steps=4,
            device=self.device, accumulation_schedule=clock)
        expected = [self.train_update(model, optimizer, iterator, clock) for _ in range(6)]
        expected_weights = copy.deepcopy(model.state_dict())
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        resumed = self.dataset([self.spec(0), self.spec(1, weight=2)], download_workers=32)
        other_model = TinyLM()
        other_optimizer = self.optimizer(other_model)
        output = {}
        step = cli.load_training_checkpoint(path, other_model, other_optimizer, output)
        self.assertEqual(step, checkpoint_step)
        rng = cli.restore_training_data_state(output['training_state'], resumed, 2, 4, self.device)
        other_clock = cli.GradientAccumulationSchedule(4, 'linear', 1, 5)
        other_clock.load_state_dict(output['training_state']['accumulation_schedule'], step)
        other_iterator = self.loader(resumed, 2)
        cli.restore_rank_rng_state(rng, self.device)
        actual = [self.train_update(other_model, other_optimizer, other_iterator, other_clock) for _ in range(6)]
        self.assert_tree_equal(expected, actual)
        self.assert_tree_equal(expected_weights, other_model.state_dict())
        self.assert_tree_equal(expected_optimizer, other_optimizer.state_dict())
        self.assert_tree_equal(clock.state_dict(), other_clock.state_dict())
        self.assert_tree_equal(dataset.state_dict(), resumed.state_dict())
        # Reset/switch the optimizer while retaining the same checkpoint cursor.
        reset_dataset = self.dataset([self.spec(0), self.spec(1, weight=2)], download_workers=1)
        reset_model = TinyLM()
        reset_optimizer = self.optimizer(reset_model, 'adamw', 'constant')
        reset_state = {}
        cli.load_training_checkpoint(path, reset_model, reset_optimizer, reset_state, reset_optimizer=True)
        cli.restore_training_data_state(reset_state['training_state'], reset_dataset, 2, 4, self.device)
        reset_iterator = self.loader(reset_dataset, 2)
        for batch in expected[0][0]:
            self.assert_tree_equal(batch, next(reset_iterator))

    def test_teacher_tuning_cursor_resumes_independently(self):
        train = self.dataset(partition=cli.DocumentPartition(.35, 31, 'train'))
        tune = self.dataset(partition=cli.DocumentPartition(.35, 31, 'tune'), seed=100045)
        train_iterator, tune_iterator = self.loader(train, 2), self.loader(tune)
        for _ in range(7):
            next(train_iterator)
        for _ in range(3):
            next(tune_iterator)
        runtime = TeacherHyperOptimizer(None, None, tune, 1, 5)
        runtime.train_updates, runtime.updates = 7, 3
        saved_train, saved_tune = self.disk_state(train, 2), runtime.state_dict()
        expected_train = [copy.deepcopy(next(train_iterator)) for _ in range(5)]
        expected_tune = [copy.deepcopy(next(tune_iterator)) for _ in range(5)]
        train2 = self.dataset(partition=cli.DocumentPartition(.35, 31, 'train'), download_workers=32)
        tune2 = self.dataset(partition=cli.DocumentPartition(.35, 31, 'tune'), seed=100045, download_workers=32)
        cli.restore_training_data_state(saved_train, train2, 2, 1, self.device)
        runtime2 = TeacherHyperOptimizer(None, None, tune2, 1, 5)
        runtime2.load_state_dict(saved_tune)
        for expected, iterator in ((expected_train, self.loader(train2, 2)), (expected_tune, self.loader(tune2))):
            for batch in expected:
                self.assert_tree_equal(batch, next(iterator))
        self.assertEqual((runtime2.train_updates, runtime2.updates), (7, 3))


if __name__ == '__main__':
    unittest.main()
