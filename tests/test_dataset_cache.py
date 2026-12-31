"""Offline cache regressions: python -m unittest discover -s tests -v."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
from datasets import Dataset, IterableDataset, config as dataset_config
from huggingface_hub import constants as hub_constants


XET_401 = ("Task error: File reconstruction error: CAS Client Error: Request error: "
           "HTTP status client error (401 Unauthorized), domain: "
           "https://cas-server.xethub.hf.co/v2/reconstructions/" + "a" * 64)


def unread_rows(**kwargs):
    raise AssertionError("Cache completion must not iterate the dataset")
    yield {}  # Keep this a generator, as required by IterableDataset.


class DatasetCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.enterContext(patch.dict(os.environ))
        for name in ("HF_DATASETS_CACHE", "DOWNLOADED_DATASETS_PATH"):
            self.enterContext(patch.object(dataset_config, name, getattr(dataset_config, name)))

    def command(self, *arguments):
        output = io.StringIO()
        with patch.object(sys, "argv", ["depth_cli.py", "cache-datasets", *arguments]), redirect_stdout(output):
            cli.main()
        return output.getvalue()

    def test_both_nemotron_plans_cache_every_source_without_scanning(self):
        """Real iterable/shard path; remote metadata and downloads use local fixtures."""
        bundle = Path(__file__).resolve().parents[1]
        original_load = cli.load_managed_stream
        for filename in ("nemotron_two_stage.json", "nemotron_two_stage_full.json"):
            with self.subTest(plan=filename):
                plan_path = bundle / "training_plans" / filename
                plan = cli.load_training_plan(plan_path)
                sources = [s for stage in plan["stages"] for s in stage["datasets"]]
                listings = {s["repo"]: [p.replace("*", "fixture") for p in s["data_files"]]
                            for s in sources if s["data_files"]}
                cache_dir = str(self.root / filename)
                seen = []

                def load(spec, token, cache_all=False, cache_dir=None, download_workers=8, prefetch_shards=0):
                    self.assertTrue(cache_all)
                    self.assertEqual(download_workers, 3)
                    seen.append((spec.repo, spec.config))
                    if spec.data_files:
                        return original_load(spec, token, cache_all, cache_dir,
                                             download_workers=download_workers, prefetch_shards=prefetch_shards)
                    return Dataset.from_dict({"text": ["fixture"]})

                downloaded_names = []
                def download(**options):
                    from huggingface_hub.errors import LocalEntryNotFoundError
                    name = options['filename']
                    self.assertIn(name, listings[options['repo_id']])
                    target = self.root / filename / cli.plan_fingerprint(options['repo_id']) / name
                    if options.get('local_files_only'):
                        if target.is_file(): return str(target)
                        raise LocalEntryNotFoundError('fixture miss')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(b"cached shard fixture; must not be read")
                    downloaded_names.append(name)
                    return str(target)

                with patch.object(cli, "load_managed_stream", side_effect=load), \
                        patch("huggingface_hub.HfApi.list_repo_files", side_effect=lambda repo, **kw: listings[repo]) as listing, \
                        patch("huggingface_hub.hf_hub_download", side_effect=download), \
                        patch("huggingface_hub.snapshot_download", side_effect=AssertionError('must use shared downloader')), \
                        patch("huggingface_hub.resolve_revision", return_value="b" * 40), \
                        patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
                        patch.object(cli, "_iter_cached_parquet", unread_rows), \
                        patch.object(cli, "cache_evaluation_datasets") as evaluation:
                    output = self.command("--training-plan", str(plan_path),
                                          "--cache-train-datasets", "--dataset-cache-dir", cache_dir,
                                          "--dataset-download-workers", "3", "--dataset-prefetch-shards", "2")
                    self.assertEqual(seen, [(s["repo"], s["config"]) for s in sources])
                    self.assertEqual(len(seen), 8)
                    self.assertEqual(len(downloaded_names), sum(map(len, listings.values())))
                    self.assertEqual(output.count("row count unavailable for iterable dataset"), 3)
                    expected_code_shards = len(listings["nvidia/Nemotron-Pretraining-Code-v2"])
                    self.assertIn(f"Cached {expected_code_shards} Parquet shards", output)
                    self.assertIn("Requested dataset caches are ready", output)
                    evaluation.assert_not_called()
                    # A repeat can reuse the existing shard manifests without metadata calls.
                    listing.reset_mock()
                    listing.side_effect = AssertionError("Cached manifest must be reused")
                    self.command("--training-plan", str(plan_path), "--cache-train-datasets",
                                 "--dataset-cache-dir", cache_dir, "--dataset-download-workers", "3")
                    listing.assert_not_called()

    def test_local_parquet_cli_does_not_prepare_arrow_or_count_rows(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        data_dir = self.root / "data"
        data_dir.mkdir()
        pq.write_table(pa.table({"text": ["first", "second"]}), data_dir / "data.parquet")
        plan_path = self.root / "local.json"
        plan_path.write_text(json.dumps({"schema_version": 1, "stages": [
            {"name": "local", "epochs": 1, "datasets": [
                {"repo": "local", "parquet_dir": "data"}]}]}))
        output = self.command("--training-plan", str(plan_path), "--cache-train-datasets",
                              "--dataset-cache-dir", str(self.root / "cache"))
        self.assertIn("Cached 1 Parquet shards for local/train; row count unavailable", output)
        self.assertFalse(list(self.root.rglob('*.arrow')))
        self.assertFalse(list(self.root.rglob('*.bin')))
        self.assertIn("Requested dataset caches are ready", output)

    def test_validation_iterable_needs_neither_length_nor_shard_metadata(self):
        stream = IterableDataset.from_generator(unread_rows)
        with patch.object(cli, "load_managed_stream", return_value=stream) as load:
            output = self.command("--cache-eval-datasets", "--tasks", "",
                                  "--validation-datasets", "probe=local::default::train::text",
                                  "--dataset-download-workers", "5", "--dataset-prefetch-shards", "2")
        self.assertEqual(load.call_args.kwargs["download_workers"], 5)
        self.assertEqual(load.call_args.kwargs["prefetch_shards"], 2)
        self.assertTrue(load.call_args.kwargs["cache_all"])
        self.assertIn("Cached validation dataset probe; row count unavailable", output)
        self.assertIn("Requested dataset caches are ready", output)

    def test_bulk_dedup_preserves_distinct_revisions_and_shard_patterns(self):
        a = dict(repo='fixture/shared', data_files=['a/*.parquet'], revision='a'*40)
        b = {**a, 'data_files': ['b/*.parquet']}
        c = {**a, 'revision': 'b'*40}
        with patch.object(cli, 'load_managed_stream', return_value=IterableDataset.from_generator(unread_rows)) as load:
            cli.cache_training_datasets([a, b, c, a], None, str(self.root), 4, 2)
        self.assertEqual(load.call_count, 3)
        self.assertEqual([(call.args[0].revision, call.args[0].data_files) for call in load.call_args_list],
                         [(x['revision'], x['data_files']) for x in (a,b,c)])
        self.assertTrue(all(call.kwargs['prefetch_shards'] == 2 for call in load.call_args_list))

    def test_existing_prepared_local_arrow_remains_readable_without_rebuilding(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets import load_dataset_builder
        data = self.root / 'local'; data.mkdir()
        file = data / 'part.parquet'
        pq.write_table(pa.table({'text': ['1 2', '3 4']}), file)
        cache = str(self.root / 'cache')
        builder = load_dataset_builder('parquet', data_files={'train': [str(file)]}, cache_dir=cache)
        builder.download_and_prepare()
        expected = builder.as_dataset(split='train')
        with patch('datasets.builder.DatasetBuilder.download_and_prepare',
                   side_effect=AssertionError('must not rebuild Arrow')):
            actual = cli.load_managed_stream(cli.DatasetSourceSpec('local', parquet_dir=str(data)),
                                             None, True, cache, prefetch_shards=3)
        self.assertEqual(actual._fingerprint, expected._fingerprint)
        self.assertEqual(list(actual), list(expected))

    def test_nonparquet_streaming_does_not_prepare_the_entire_source(self):
        builder = Mock()
        builder.config.data_files = {'train': ['data.jsonl']}
        builder.as_dataset.side_effect = FileNotFoundError('no existing Arrow')
        builder.as_streaming_dataset.return_value = IterableDataset.from_generator(unread_rows)
        with patch('datasets.load_dataset_builder', return_value=builder):
            actual = cli.load_managed_stream(cli.DatasetSourceSpec('fixture/jsonl'), None, False,
                                             str(self.root), prefetch_shards=3)
        self.assertIsInstance(actual, IterableDataset)
        builder.download_and_prepare.assert_not_called()
        builder.as_streaming_dataset.assert_called_once_with(split='train')

    def test_empty_prepared_validation_dataset_reports_zero_rows(self):
        with patch.object(cli, "load_managed_stream", return_value=Dataset.from_dict({"text": []})):
            output = self.command("--cache-eval-datasets", "--tasks", "",
                                  "--validation-datasets", "probe=local::default::train::text")
        self.assertIn("Prepared 0 rows for validation dataset probe", output)

    def test_download_failure_is_not_hidden_by_logging(self):
        output = io.StringIO()
        with patch.object(cli, "load_managed_stream", side_effect=OSError("download failed")), \
                redirect_stdout(output), patch.object(sys, "argv", [
                    "depth_cli.py", "cache-datasets", "--cache-train-datasets", "--datasets", "local"]):
            with self.assertRaisesRegex(OSError, "download failed"):
                cli.main()
        self.assertNotIn("Requested dataset caches are ready", output.getvalue())

    def test_xet_401_retries_failed_shard_and_keeps_completed_shards(self):
        import httpx
        files = ["first.parquet", "interrupted.parquet", "last.parquet"]
        urls = [f"hf://datasets/example/repo@main/{name}" for name in files]
        self.enterContext(patch.object(hub_constants, "HF_HUB_CACHE", str(self.root / "hub")))
        self.enterContext(patch.object(hub_constants, "HF_HUB_DISABLE_XET", False))
        self.enterContext(patch.object(hub_constants, "HF_HUB_DISABLE_SHARED_BLOBS", True))
        gets = []

        def serve(request):
            name = request.url.path.rsplit("/", 1)[-1]
            self.assertIn(name, files)
            self.assertEqual(request.headers.get("Authorization"), "Bearer fixture")
            data = name.encode()
            digest = hashlib.sha256(data).hexdigest()
            headers = {"X-Repo-Commit": "b" * 40, "ETag": digest, "X-Xet-Hash": digest,
                       "X-Xet-Refresh-Route": "/xet-read-token", "Content-Length": str(len(data))}
            if request.method == "GET":
                gets.append(name)
                return httpx.Response(200, headers=headers, content=data)
            self.assertEqual(request.method, "HEAD")
            return httpx.Response(200, headers=headers)

        def download_xet(incomplete_path, displayed_filename, **kwargs):
            if displayed_filename == files[0]:
                incomplete_path.write_bytes(displayed_filename.encode())
                return
            incomplete_path.write_bytes(b"partial")
            raise RuntimeError(XET_401)

        session = self.enterContext(httpx.Client(transport=httpx.MockTransport(serve)))
        self.enterContext(patch("huggingface_hub.utils._http.get_session", return_value=session))
        xet = self.enterContext(patch("huggingface_hub.file_download.xet_get", side_effect=download_xet))
        log = io.StringIO()
        with redirect_stderr(log):
            paths = [cli._cached_hub_file(url, "fixture") for url in urls]
        self.assertEqual([Path(p).read_text() for p in paths], files)
        self.assertEqual(xet.call_count, 2)
        self.assertEqual(gets, files[1:])
        self.assertIn("Retrying over HTTP", log.getvalue())
        self.assertNotIn("fixture", log.getvalue())
        with patch("huggingface_hub.utils._http.get_session", side_effect=AssertionError("cache miss")):
            self.assertEqual([cli._cached_hub_file(u, "fixture") for u in urls], paths)

    def test_xet_fallback_is_bounded_and_preserves_errors(self):
        wrapped = RuntimeError("Dataset preparation failed")
        wrapped.__cause__ = RuntimeError(XET_401)
        cases = [
            (False, [wrapped, OSError("HTTP retry failed")], "HTTP retry failed", 2),
            (False, [RuntimeError("401 Unauthorized accessing gated repo")], "gated repo", 1),
            (False, [RuntimeError(XET_401.replace("401 Unauthorized", "503 Unavailable"))], "503", 1),
            (True, [RuntimeError(XET_401)], "401", 1),
        ]
        for disabled, errors, expected, attempts in cases:
            with self.subTest(expected=expected), patch.object(hub_constants, "HF_HUB_DISABLE_XET", disabled):
                download = Mock(side_effect=errors)
                with self.assertRaisesRegex(type(errors[-1]), expected):
                    cli._download_with_xet_fallback(download)
                self.assertEqual(download.call_count, attempts)


if __name__ == "__main__":
    unittest.main()
