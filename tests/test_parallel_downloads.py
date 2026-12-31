"""Shared bounded downloads against mocked Hub metadata/HTTP, never the network."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
import huggingface_hub as hub
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import LocalEntryNotFoundError

XET_401 = ("File reconstruction error: CAS Client Error: 401 Unauthorized, "
           "https://cas-server.xethub.hf.co/v2/reconstructions/fixture")


class ParallelDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.enterContext(patch.dict(os.environ))
        for key in ('HF_DATASETS_OFFLINE', 'HF_HUB_OFFLINE', 'HF_HUB_DISABLE_XET'):
            os.environ.pop(key, None)
        self.enterContext(patch.object(hub_constants, 'HF_HUB_OFFLINE', False))
        self.enterContext(patch.object(hub_constants, 'HF_HUB_DISABLE_XET', False))
        self.enterContext(patch.object(hub_constants, 'HF_HUB_CACHE', str(self.root / 'hub')))
        self.enterContext(patch.object(hub_constants, 'HF_HUB_DISABLE_SHARED_BLOBS', True))
        self.enterContext(patch('huggingface_hub.snapshot_download', side_effect=AssertionError('snapshot_download must not be used')))

    def native_hub(self, names, *, on_get=None, xet=False):
        """Use real file transfers, the shared queue, blob writes and cache refs."""
        import httpx
        repo_info = self.enterContext(patch('huggingface_hub.HfApi.repo_info',
                            return_value=SimpleNamespace(sha='b' * 40)))
        self.enterContext(patch('huggingface_hub.HfApi.list_repo_tree',
                                side_effect=AssertionError('No repeated repository tree listings')))
        requests = []
        lock = threading.Lock()

        def serve(request):
            prefix = '/datasets/example/repo/resolve/' + 'b' * 40 + '/'
            self.assertTrue(request.url.path.startswith(prefix), request.url)
            name = request.url.path[len(prefix):]
            self.assertIn(name, names)
            self.assertEqual(request.headers['Authorization'], 'Bearer fixture-token')
            with lock:
                requests.append((request.method, name))
            data = name.encode()
            digest = hashlib.sha256(data).hexdigest()
            headers = {'X-Repo-Commit': 'b' * 40, 'ETag': digest, 'Content-Length': str(len(data))}
            if xet:
                headers.update({'X-Xet-Hash': digest, 'X-Xet-Refresh-Route': '/xet-read-token'})
            if request.method == 'GET':
                if on_get:
                    on_get(name)
                return httpx.Response(200, headers=headers, content=data)
            self.assertEqual(request.method, 'HEAD')
            return httpx.Response(200, headers=headers)

        client = self.enterContext(httpx.Client(transport=httpx.MockTransport(serve)))
        self.enterContext(patch('huggingface_hub.utils._http.get_session', return_value=client))
        return requests, repo_info

    def test_native_concurrency_limit_and_original_order(self):
        names = [f'{i}.parquet' for i in range(9)]
        barrier = threading.Barrier(3, timeout=10)
        peers_done = threading.Event()
        lock = threading.Lock()
        active, peak, completed = 0, 0, []
        def on_get(name):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if name in names[:3]:
                    barrier.wait()
                    if name == names[0]:
                        self.assertTrue(peers_done.wait(10))
                with lock:
                    completed.append(name)
                    if names[1] in completed and names[2] in completed:
                        peers_done.set()
            finally:
                with lock:
                    active -= 1
        requests, _ = self.native_hub(names, on_get=on_get)
        order = names[::-1] + [names[2]]
        with patch.object(cli, '_iter_cached_shard_paths', wraps=cli._iter_cached_shard_paths) as shared:
            paths = cli._cache_hub_files([f'hf://datasets/example/repo/{n}' for n in order],
                                        'fixture-token', 3, prefetch_shards=2)
        self.assertEqual(peak, 3)
        self.assertEqual(active, 0)
        self.assertNotEqual(completed[0], names[0])
        self.assertEqual([Path(p).read_text() for p in paths], order)
        self.assertEqual(len([r for r in requests if r[0] == 'GET']), len(names))
        self.assertEqual(shared.call_count, 1)
        self.assertEqual(shared.call_args.kwargs, {'prefetch_shards': 2, 'download_workers': 3})

    def test_literal_filenames_and_zero_prefetch_is_serial(self):
        selected = ['code/a[1].parquet', 'code/question?.parquet', 'code/star*.parquet']
        names = selected + ['code/a1.parquet', 'code/questionX.parquet', 'metadata/data.parquet']
        requests, _ = self.native_hub(names)
        with patch.object(cli, 'ThreadPoolExecutor', side_effect=AssertionError('zero must be serial')):
            paths = cli._cache_hub_files([f'hf://datasets/example/repo/{n}' for n in selected],
                                        'fixture-token', 8, prefetch_shards=0)
        self.assertEqual([Path(p).read_text() for p in paths], selected)
        self.assertEqual([n for method, n in requests if method == 'GET'], selected)

    def test_bulk_queue_slides_while_another_transfer_is_running(self):
        names = [f'{i}.parquet' for i in range(7)]
        second_started, third_started = threading.Event(), threading.Event()
        lock = threading.Lock()
        active = peak = 0
        def on_get(name):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if name == names[0]:
                    self.assertTrue(second_started.wait(10))
                if name == names[1]:
                    second_started.set()
                    self.assertTrue(third_started.wait(10))
                if name == names[2]:
                    third_started.set()
            finally:
                with lock:
                    active -= 1
        requests, metadata = self.native_hub(names, on_get=on_get)
        result = cli._cache_hub_files([f'hf://datasets/example/repo/{name}' for name in names],
                                      'fixture-token', 8, prefetch_shards=1)
        self.assertEqual([Path(p).read_text() for p in result], names)
        self.assertEqual(peak, 2)
        self.assertEqual(metadata.call_count, 1)
        self.assertEqual(sum(method == 'GET' for method, _ in requests), 7)

    def test_failed_shard_retries_once_and_stops_with_bounded_lookahead(self):
        seen = []
        def download(**kw):
            if kw.get('local_files_only'):
                raise LocalEntryNotFoundError('fixture miss')
            name = kw['filename']; seen.append(name)
            if name == '1.parquet':
                if seen.count(name) == 1:
                    raise RuntimeError(XET_401)
                raise OSError('HTTP retry failed')
            path = self.root / name; path.write_text(name)
            return str(path)
        with patch('huggingface_hub.hf_hub_download', side_effect=download), \
                patch('huggingface_hub.resolve_revision', return_value='b' * 40):
            with self.assertRaisesRegex(OSError, 'HTTP retry failed'):
                cli._cache_hub_files([f'hf://datasets/example/repo/{i}.parquet' for i in range(6)], None, 1, 1)
        self.assertEqual(seen.count('0.parquet'), 1)
        self.assertEqual(seen.count('1.parquet'), 2)
        self.assertTrue(set(seen) <= {'0.parquet', '1.parquet', '2.parquet'})
        self.assertTrue((self.root / '0.parquet').is_file())
        self.assertFalse(any(t.name.startswith('tbolt-shard-prefetch') for t in threading.enumerate()))

    def test_mixed_repositories_revisions_local_files_and_duplicates(self):
        local = self.root / 'local.parquet'; local.write_text('local')
        urls = ['hf://datasets/example/one@v1/b.parquet', str(local),
                'https://huggingface.co/datasets/example/two/resolve/v2/a.parquet',
                'hf://datasets/example/one@v1/a.parquet',
                'hf://datasets/example/one@v3/c.parquet',
                'hf://datasets/example/one@v1/b.parquet']
        calls = []
        def download(**kw):
            path = self.root / kw['repo_id'] / kw['revision'] / kw['filename']
            if kw.get('local_files_only'):
                if path.is_file(): return str(path)
                raise LocalEntryNotFoundError('fixture miss')
            calls.append((kw['repo_id'], kw['revision'], kw['filename']))
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text(kw['filename'])
            return str(path)
        with patch('huggingface_hub.hf_hub_download', side_effect=download), \
                patch('huggingface_hub.resolve_revision', side_effect=lambda **kw: kw['revision']) as pin:
            paths = cli._cache_hub_files(urls, None, 32, prefetch_shards=3)
        self.assertEqual(pin.call_count, 3)
        self.assertEqual(len(calls), 4)
        self.assertEqual([Path(p).read_text() for p in paths],
                         ['b.parquet', 'local', 'a.parquet', 'a.parquet', 'c.parquet', 'b.parquet'])
        with patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('unexpected transfer')):
            self.assertEqual(cli._cache_hub_files([], None, 8), [])
            self.assertEqual(cli._cache_hub_files([str(local)], None, 8), [str(local)])
            with self.assertRaisesRegex(ValueError, 'Not a supported'):
                cli._cache_hub_files(['https://example.invalid/shard.parquet'], None, 8)

    def test_complete_cache_reuse_and_partial_offline_failure(self):
        names = ['a.parquet', 'b.parquet']
        self.native_hub(names)
        urls = [f'hf://datasets/example/repo/{n}' for n in names]
        paths = cli._cache_hub_files(urls, 'fixture-token', 2)
        with patch('huggingface_hub.snapshot_download', side_effect=AssertionError('unexpected transfer')), \
                patch('huggingface_hub.resolve_revision', side_effect=AssertionError('unexpected metadata')):
            self.assertEqual(cli._cache_hub_files(urls, None, 32), paths)
            for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE'):
                with patch.dict(os.environ, {key: '1'}):
                    self.assertEqual(cli._cache_hub_files(urls, None, 32), paths)
                    with self.assertRaises(LocalEntryNotFoundError):
                        cli._cache_hub_files(urls + ['hf://datasets/example/repo/missing.parquet'], None, 32)

    def test_concurrent_xet_failures_retry_each_failed_shard_over_http(self):
        names = [f'{i}.parquet' for i in range(6)]
        requests, repo_info = self.native_hub(names, xet=True)
        barrier = threading.Barrier(3, timeout=10)
        xet_calls = []
        lock = threading.Lock()
        def xet_download(incomplete_path, displayed_filename, **kwargs):
            with lock:
                xet_calls.append(displayed_filename)
            if displayed_filename in names[:3]:
                barrier.wait()
            if displayed_filename == names[0]:
                incomplete_path.write_bytes(displayed_filename.encode())
                return
            incomplete_path.write_bytes(b'partial')
            raise RuntimeError(XET_401)
        self.enterContext(patch('huggingface_hub.file_download.is_xet_available',
                               side_effect=lambda: not hub_constants.HF_HUB_DISABLE_XET))
        self.enterContext(patch('huggingface_hub.file_download.xet_get', side_effect=xet_download))
        log = io.StringIO()
        with patch('huggingface_hub.hf_hub_download', wraps=hub.hf_hub_download) as download, \
                redirect_stderr(log):
            paths = cli._cache_hub_files([f'hf://datasets/example/repo/{n}' for n in names],
                                        'fixture-token', 3, prefetch_shards=2)
        self.assertEqual([Path(p).read_text() for p in paths], names)
        gets = [n for method, n in requests if method == 'GET']
        self.assertEqual(set(gets), set(names[1:]))
        self.assertEqual(len(gets), len(set(gets)))
        self.assertTrue(set(names[:3]).issubset(xet_calls))
        self.assertEqual(repo_info.call_count, 1)
        remote = [call.kwargs for call in download.call_args_list if not call.kwargs.get('local_files_only')]
        self.assertTrue(all(call['revision'] == 'b' * 40 for call in remote))
        for name in names:
            self.assertEqual(sum(call['filename'] == name for call in remote),
                             2 if name in xet_calls and name != names[0] else 1)
        self.assertEqual(log.getvalue().count('Retrying over HTTP'), 1)
        self.assertNotIn('fixture-token', log.getvalue())
        self.assertTrue(hub_constants.HF_HUB_DISABLE_XET)
        self.assertEqual(os.environ['HF_HUB_DISABLE_XET'], '1')

    def test_bounded_retry_and_unrelated_error_propagation(self):
        cases = [[RuntimeError(XET_401), OSError('HTTP retry failed')],
                 [RuntimeError('401 Unauthorized accessing gated repository')],
                 [ssl.SSLCertVerificationError('self-signed certificate in certificate chain')]]
        for errors in cases:
            remote = []
            def download(**kw):
                if kw.get('local_files_only'): raise LocalEntryNotFoundError('fixture miss')
                remote.append(kw)
                raise errors[len(remote)-1]
            with self.subTest(error=str(errors[-1])), \
                    patch.object(hub_constants, 'HF_HUB_DISABLE_XET', False), \
                    patch('huggingface_hub.resolve_revision', return_value='b' * 40), \
                    patch('huggingface_hub.hf_hub_download', side_effect=download):
                with self.assertRaises(type(errors[-1])):
                    cli._cache_hub_files(['hf://datasets/example/repo/a.parquet'], None, 4)
                self.assertEqual(len(remote), len(errors))
        with patch('huggingface_hub.resolve_revision', return_value='b' * 40), \
                patch.object(cli, '_cached_hub_file', return_value=str(self.root / 'absent.parquet')), \
                self.assertRaisesRegex(FileNotFoundError, 'Missing selected dataset shard'):
            cli._cache_hub_files(['hf://datasets/example/repo/absent.parquet'], None, 2)

    def test_invalid_worker_counts_rejected_by_every_cli(self):
        commands = [('train', []), ('evaluate', ['--checkpoint', 'fixture.pt']),
                    ('cache-datasets', []), ('buddy-prior', ['--output-file', 'fixture.json'])]
        parser = cli.build_parser()
        for command, required in commands:
            with self.subTest(command=command):
                self.assertEqual(parser.parse_args([command, *required]).dataset_download_workers, 8)
                self.assertEqual(parser.parse_args([command, *required, '--dataset-download-workers', '3'])
                                 .dataset_download_workers, 3)
                for value in ['0', '-1', '1.5', 'auto', '']:
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        parser.parse_args([command, *required, '--dataset-download-workers', value])
        for value in [True, False, 1.5, 0, -1]:
            with self.assertRaises(cli.argparse.ArgumentTypeError):
                cli._cache_hub_files([], None, value)

    def test_standard_parquet_manifest_preserves_rows_and_streaming_stays_lazy(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        files = []
        for i in range(4):
            path = self.root / f'{i}.parquet'
            pq.write_table(pa.table({'text': [f'{i}-first', f'{i}-last']}), path)
            files.append(str(path))
        spec = cli.DatasetSourceSpec('example/repo', config='fixture')
        identity = json.dumps([spec.repo, spec.config, spec.split, spec.revision])
        manifest = self.root / 'cache_first_manifests' / (hashlib.sha256(identity.encode()).hexdigest() + '.json')
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(dict(identity=identity, files=files)))
        with patch('datasets.load_dataset', side_effect=OSError('no prepared cache')), \
                patch.object(cli, '_cache_hub_files', wraps=cli._cache_hub_files) as cache:
            actual = cli.load_managed_stream(spec, None, True, str(self.root), download_workers=3)
            cache.assert_called_once_with(files, None, 3, 0)
            expected = [f'{i}-{suffix}' for i in range(4) for suffix in ('first', 'last')]
            self.assertEqual([row['text'] for row in actual], expected)
            self.assertFalse(list(self.root.rglob('*.arrow')))
        with patch('datasets.load_dataset', side_effect=OSError('no prepared cache')), \
                patch.object(cli, '_cache_hub_files', side_effect=AssertionError('bulk fetch')), \
                patch.object(cli, '_cached_hub_file', wraps=cli._cached_hub_file) as fetch:
            stream = cli.load_managed_stream(spec, None, False, str(self.root), download_workers=8)
            fetch.assert_not_called()
            rows = iter(stream)
            self.assertEqual(next(rows)['text'], expected[0])
            fetch.assert_called_once_with(files[0], None)
            rows.close()

    def test_worker_count_can_change_on_exact_packed_data_resume(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        class Tokenizer:
            eos_token_id = 99
            special_tokens_map = {'eos_token': '99'}
            name_or_path = 'fixture'
            def get_vocab(self):
                return {str(i): i for i in range(100)}
            def __call__(self, text, **kwargs):
                return {'input_ids': [int(word) for word in text.split()]}
        data = self.root / 'data'
        data.mkdir()
        pq.write_table(pa.table({'text': ['1 2 3 4 5', '6 7 8 9 10', '11 12 13 14 15']}),
                       data / 'fixture.parquet')
        spec = cli.DatasetSourceSpec('local', parquet_dir=str(data))
        original = cli.MixedPackedPretrainingDataset([spec], Tokenizer(), 4, cache_all=True,
                        cache_dir=str(self.root / 'cache'), download_workers=1)
        restored = cli.MixedPackedPretrainingDataset([spec], Tokenizer(), 4, cache_all=True,
                        cache_dir=str(self.root / 'cache'), download_workers=3)
        try:
            batches = iter(original)
            next(batches)
            next(batches)
            state = original.state_dict()
            expected = [next(batches) for _ in range(5)]
            restored.load_state_dict(state)
            actual = iter(restored)
            for row in expected:
                got = next(actual)
                self.assertEqual(set(got), set(row))
                self.assertTrue(all(cli.torch.equal(row[key], got[key]) for key in row))
        finally:
            original.close()
            restored.close()


if __name__ == '__main__':
    unittest.main()
