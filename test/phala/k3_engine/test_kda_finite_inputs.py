"""contiguous_kda_inputs(finite=True): every input comes back as a contiguous
copy with inf/NaN zeroed and every finite value bit-exact (signed zero too).
FlashInfer's packed KDA prefill reads the next sequence's first rows and
multiplies them by zero, so a NaN there reaches the sequence before it. Without
CUDA the Triton kernel runs in the Triton interpreter."""

import os
import subprocess
import sys
import unittest

import torch
import triton

from sglang.kernels.ops.attention import kda_input_pack
from sglang.kernels.ops.attention.kda_input_pack import contiguous_kda_inputs

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _inputs(dtype):
    g = torch.Generator().manual_seed(0)
    qkv = torch.randn(9, 3 * 4 * 8, generator=g).to(dtype)
    qkv[1, 5] = float("nan")
    qkv[4, 40] = float("inf")
    qkv[7, 90] = -float("inf")
    qkv[2, 3] = -0.0
    q, k, v = (x.reshape(1, 9, 4, 8) for x in qkv.to(DEVICE).chunk(3, -1))
    gate = q.contiguous().neg()
    gate[0, 3, 1, 2] = float("nan")
    beta = qkv.to(DEVICE)[:, :4].unsqueeze(0)
    return q, k, v, gate, beta


def _bits(x):
    return x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32)


def _pack(inputs):
    """The Triton path of contiguous_kda_inputs (interpreted on CPU)."""
    if DEVICE == "cuda":
        return contiguous_kda_inputs(*inputs, finite=True)
    sizes = tuple(t.numel() for t in inputs)
    outputs = tuple(torch.empty(t.shape, dtype=t.dtype) for t in inputs)
    kda_input_pack._pack_kda_inputs[(sum(triton.cdiv(n, 64) for n in sizes),)](
        inputs,
        outputs,
        tuple(tuple(t.shape) for t in inputs),
        tuple(tuple(t.stride()) for t in inputs),
        sizes,
        64,
        True,
    )
    return outputs


class TestFiniteKDAInputs(unittest.TestCase):
    def _check(self, inputs, outputs):
        for x, y in zip(inputs, outputs):
            self.assertTrue(y.is_contiguous())
            self.assertNotEqual(x.data_ptr(), y.data_ptr())
            self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape))
            finite = torch.isfinite(x).contiguous()
            self.assertTrue(bool((y[~finite] == 0).all()))
            self.assertTrue(torch.equal(_bits(x)[finite], _bits(y)[finite]))

    @unittest.skipUnless(
        DEVICE == "cuda" or os.environ.get("TRITON_INTERPRET") == "1",
        "run by test_kernel_interpreted",
    )
    def test_kernel(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                inputs = _inputs(dtype)
                self._check(inputs, _pack(inputs))

    @unittest.skipIf(DEVICE == "cuda" or "TRITON_INTERPRET" in os.environ, "")
    def test_kernel_interpreted(self):
        # The interpreter must be on before triton is first imported.
        env = dict(
            os.environ, TRITON_INTERPRET="1", PYTHONPATH=os.pathsep.join(sys.path)
        )
        test = f"{__name__}.TestFiniteKDAInputs.test_kernel"
        run = subprocess.run(
            [sys.executable, "-m", "unittest", "-v", test],
            env=env,
            cwd=os.path.dirname(__file__),
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 0, run.stderr[-3000:])
        self.assertRegex(run.stderr, r"test_kernel \(.*\) ... ok")

    def test_fallback(self):
        # A single strided input, or an unsupported one, takes the torch path.
        inputs = tuple(x.contiguous() for x in _inputs(torch.float16))
        self._check(inputs, contiguous_kda_inputs(*inputs, finite=True))


if __name__ == "__main__":
    unittest.main()
