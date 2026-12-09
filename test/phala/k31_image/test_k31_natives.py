import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import sglang.kernels.ops.attention as attention_ops
from sglang.srt.environ import envs
from sglang.srt.utils import k31_natives


def _site(
    root: Path, limit: int, marker: bool = True, module: bool = True, corrupt=False
) -> Path:
    header = root / k31_natives._DYNBLOCK_HEADER
    header.parent.mkdir(parents=True)
    header.write_text(f"static constexpr int DynBlockKernelMaxNumExperts = {limit};\n")
    if module:
        cache = root / "flashinfer_jit_cache/lib"
        cache.mkdir(parents=True)
        (cache / "trtllm_gen_routing.so").touch()
        if marker:
            (cache / "k31-dynblock.json").write_text(
                "{" if corrupt else json.dumps({"DynBlockKernelMaxNumExperts": 1024})
            )
    return root


class TestDynBlock(unittest.TestCase):
    def _problem(self, **kwargs):
        with tempfile.TemporaryDirectory() as root:
            return k31_natives._dynblock_problem(_site(Path(root), **kwargs))

    def test_rebuilt_modules_pass(self):
        self.assertIsNone(self._problem(limit=1024))

    def test_stock_limit_is_reported(self):
        self.assertIn("does not cover 896", self._problem(limit=512))

    def test_patched_header_without_a_rebuild_is_reported(self):
        self.assertIn("not rebuilt", self._problem(limit=1024, marker=False))

    def test_no_module_is_reported(self):
        self.assertIn("no FlashInfer", self._problem(limit=1024, module=False))

    def test_corrupt_marker_is_reported(self):
        self.assertIn("unreadable", self._problem(limit=1024, corrupt=True))


class TestFlashMLA(unittest.TestCase):
    def _problem(self, native_heads=True, legacy=True):
        interface = types.SimpleNamespace(supports_native_heads=lambda: native_heads)
        flash_mla = types.SimpleNamespace(has_legacy=lambda: legacy)
        with (
            mock.patch.dict(
                sys.modules,
                {
                    "flash_mla": flash_mla,
                    "sglang.kernels.ops.attention.flash_mla_interface": interface,
                },
            ),
            mock.patch.object(
                attention_ops, "flash_mla_interface", interface, create=True
            ),
        ):
            return k31_natives._flashmla_problem()

    def test_native_heads_pass(self):
        self.assertIsNone(self._problem())

    def test_no_native_heads_is_reported(self):
        self.assertIn("no native-heads", self._problem(native_heads=False))

    def test_legacy_kernels_not_loaded_is_reported(self):
        self.assertIn("no native-heads", self._problem(legacy=False))


class TestRequire(unittest.TestCase):
    def _require(self, *, cuda=True, sm100=True):
        with (
            mock.patch.object(
                k31_natives.torch.cuda, "is_available", return_value=cuda
            ),
            mock.patch.object(
                k31_natives,
                "get_platform",
                return_value=types.SimpleNamespace(is_sm100=sm100),
            ),
            mock.patch.object(
                k31_natives,
                "missing_k31_natives",
                return_value=["sgl-flash-mla has no x"],
            ),
        ):
            k31_natives.require_k31_natives()

    def test_missing_natives_refuse_to_load(self):
        with self.assertRaisesRegex(RuntimeError, "sgl-flash-mla has no x"):
            self._require()

    def test_override_accepts_the_fallback(self):
        with envs.SGLANG_K31_ALLOW_NATIVE_FALLBACK.override(True):
            self._require()

    def test_other_platforms_have_no_such_natives(self):
        self._require(cuda=False)
        self._require(sm100=False)


if __name__ == "__main__":
    unittest.main()
