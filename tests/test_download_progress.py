"""Only operation-boundary messages accompany native download progress."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_cli as cli
from huggingface_hub import constants


class DownloadProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.enterContext(patch.dict(cli.os.environ, {'HF_HUB_OFFLINE': '0', 'HF_DATASETS_OFFLINE': '0'}))
        self.enterContext(patch.object(constants, 'HF_HUB_OFFLINE', False))
        self.enterContext(patch('huggingface_hub.try_to_load_from_cache', return_value=None))
        self.enterContext(patch('huggingface_hub.resolve_revision', return_value='b' * 40))
        self.url = 'hf://datasets/example/repo/a.parquet'

    def assert_no_monitor(self):
        self.assertFalse(any(t.name == 'dataset-cache-progress' for t in threading.enumerate()))

    def test_only_start_and_finish_are_logged_in_serial_and_parallel_modes(self):
        for workers in (1, 3):
            with self.subTest(workers=workers):
                log = io.StringIO()
                def snapshot(**options):
                    self.assertEqual(log.getvalue().count('[cache] snapshot'), 1)
                    self.assertIn('snapshot started:', log.getvalue())
                    self.assert_no_monitor()
                    self.assertEqual(options['max_workers'], workers)
                    self.assertNotIn('tqdm_class', options)
                    (self.root / 'a.parquet').write_text('complete')
                    return str(self.root)
                with patch('huggingface_hub.snapshot_download', side_effect=snapshot), \
                        patch.object(cli.threading, 'Thread', side_effect=AssertionError('periodic monitor')), \
                        patch.object(cli.time, 'monotonic', side_effect=[0., 0., 65.]), redirect_stdout(log):
                    self.assertEqual(cli._cache_hub_files([self.url], 'not-for-logs', workers),
                                     [str(self.root / 'a.parquet')])
                self.assertIn('snapshot started:', log.getvalue())
                self.assertIn(f'selected=1 max_workers={workers}', log.getvalue())
                self.assertIn('snapshot finished:', log.getvalue())
                self.assertEqual(log.getvalue().count('[cache] snapshot'), 2)
                self.assertNotIn('snapshot running:', log.getvalue())
                self.assertIn('elapsed=65.0s', log.getvalue())
                self.assertNotIn('not-for-logs', log.getvalue())
                self.assert_no_monitor()

    def test_failure_is_reported_without_success_status(self):
        log = io.StringIO()
        def snapshot(**options):
            self.assertIn('snapshot started:', log.getvalue())
            raise OSError('native pool failed')
        with patch('huggingface_hub.snapshot_download', side_effect=snapshot), redirect_stdout(log):
            with self.assertRaisesRegex(OSError, 'native pool failed'):
                cli._cache_hub_files([self.url], None, 8)
        self.assertIn('snapshot failed:', log.getvalue())
        self.assertNotIn('snapshot finished:', log.getvalue())
        self.assert_no_monitor()

    def test_metadata_failure_is_reported(self):
        log = io.StringIO()
        with patch('huggingface_hub.resolve_revision', side_effect=OSError('metadata failure')), redirect_stdout(log):
            with self.assertRaisesRegex(OSError, 'metadata failure'):
                cli._cache_hub_files([self.url], None, 8)
        self.assertIn('snapshot failed:', log.getvalue())
        self.assertNotIn('snapshot finished:', log.getvalue())
        self.assert_no_monitor()

    def test_cache_hits_and_missing_selected_file_are_reported_correctly(self):
        local = self.root / 'a.parquet'
        local.write_text('cached')
        log = io.StringIO()
        with patch('huggingface_hub.try_to_load_from_cache', return_value=str(local)), \
                patch('huggingface_hub.snapshot_download', side_effect=AssertionError('cache hit')), \
                redirect_stdout(log):
            self.assertEqual(cli._cache_hub_files([self.url], None, 8), [str(local)])
        self.assertIn('Reusing 1 cached Parquet shards', log.getvalue())
        local.unlink()
        log = io.StringIO()
        with patch('huggingface_hub.snapshot_download', return_value=str(self.root)), redirect_stdout(log):
            with self.assertRaises(FileNotFoundError):
                cli._cache_hub_files([self.url], None, 8)
        self.assertIn('snapshot failed:', log.getvalue())
        self.assertNotIn('snapshot finished:', log.getvalue())
        self.assert_no_monitor()

    def test_streaming_notice_is_once_per_source_and_does_not_download(self):
        log = io.StringIO()
        spec = cli.DatasetSourceSpec('example/lazy', config='HQ')
        with patch.object(cli, '_STREAMING_SOURCE_NOTICES', set()), redirect_stdout(log):
            cli._log_streaming_source(spec)
            cli._log_streaming_source(spec)
        self.assertEqual(log.getvalue().count('[cache] Lazy streaming:'), 1)
        self.assertIn('Parallel bulk caching is not active', log.getvalue())


if __name__ == '__main__':
    unittest.main()
