"""The processor executor is built for one worker too, unless skip_mm_pool."""

import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs

_ARGS = dict(
    mm_process_config={},
    allowed_media_domains=[],
    mm_processor_worker_num=1,
    mm_io_worker_num=0,
    mm_preprocess_cache_size_mb=None,
    tokenizer_worker_num=1,
)


class TestOffLoopExecutor(unittest.TestCase):
    def _make(self, **kwargs):
        override = get_context().override_server_args(**_ARGS)
        override.install()
        self.addCleanup(override.restore)
        with patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()):
            proc = BaseMultimodalProcessor(
                hf_config=MagicMock(),
                server_args=ServerArgs(model_path="dummy", **_ARGS),
                _processor=MagicMock(),
                transport_mode=None,
                **kwargs,
            )
        if proc.mm_processor_executor is not None:
            self.addCleanup(proc.mm_processor_executor.shutdown)
        return proc

    def test_one_worker_runs_off_the_loop(self):
        proc = self._make()
        self.assertEqual(proc.mm_processor_worker_num, 1)
        self.assertIsNotNone(proc.mm_processor_executor)

    def test_skip_mm_pool_runs_inline(self):
        self.assertIsNone(self._make(skip_mm_pool=True).mm_processor_executor)


if __name__ == "__main__":
    unittest.main()
