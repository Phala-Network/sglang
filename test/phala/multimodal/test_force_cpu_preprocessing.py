"""SGLANG_FORCE_CPU_IMAGE_PREPROCESSING moves image decode and preprocessing to the CPU."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from transformers import BaseImageProcessor

from sglang.srt.multimodal import serving_preprocessing

_CUDA = SimpleNamespace(
    current_platform=SimpleNamespace(is_cuda_alike=lambda: True, device_type="cuda")
)


def _placement(force_cpu):
    return patch.multiple(
        serving_preprocessing,
        _is_cpu=False,
        _is_xpu=False,
        _is_npu=False,
        _FORCE_CPU_IMAGE_PREPROCESSING=force_cpu,
        platforms=_CUDA,
    )


class TestForcedCpuPlacement(unittest.TestCase):
    def test_fast_image_processor_runs_on_cpu(self):
        for force_cpu, device in ((False, "cuda:3"), (True, "cpu")):
            with self.subTest(force_cpu=force_cpu), _placement(force_cpu):
                self.assertEqual(
                    serving_preprocessing.fast_image_processor_device(
                        object(), base_gpu_id=3, rl_on_policy_target=None
                    ),
                    device,
                )

    def test_cpu_preprocessing_does_not_compete_with_the_scheduler(self):
        processor = SimpleNamespace(image_processor=MagicMock(spec=BaseImageProcessor))
        for force_cpu in (False, True):
            with self.subTest(force_cpu=force_cpu), _placement(force_cpu):
                self.assertEqual(
                    serving_preprocessing.preprocessing_competes_with_the_scheduler(
                        processor,
                        disable_fast_image_processor=False,
                        rl_on_policy_target=None,
                    ),
                    not force_cpu,
                )

    def test_processor_decodes_with_pil_and_hashes_before_transfer(self):
        code = (
            "from sglang.srt.multimodal.processors.base_processor import "
            "BaseMultimodalProcessor as B; "
            "print(B.gpu_image_decode, B.precompute_hash_before_cpu_transfer)"
        )
        for value, expected in (("0", "True False"), ("1", "False True")):
            with self.subTest(env=value):
                env = {**os.environ, "SGLANG_FORCE_CPU_IMAGE_PREPROCESSING": value}
                out = subprocess.run(
                    [sys.executable, "-c", code],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(out.stdout.strip().splitlines()[-1], expected)


if __name__ == "__main__":
    unittest.main()
