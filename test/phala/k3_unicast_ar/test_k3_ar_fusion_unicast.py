"""K3 fused all-reduce dispatch in unicast mode, on CPU: when the unicast mode is
taken, and how messages split between the push kernels and the regular
all-reduce. The kernels are covered by test_k3_unicast_kernels_gpu.py."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed import communication_op
from sglang.srt.distributed.device_communicators import symm_workspace
from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion as f
from sglang.test.test_utils import CustomTestCase

WINDOW = 512 * 1024
ROW_BYTES = 7168 * 2


class GateTest(CustomTestCase):
    def _state(self, has_multicast, **env):
        lease = SimpleNamespace(
            has_multicast=has_multicast,
            world_size=8,
            get_communicator=lambda **_: None,
            request=SimpleNamespace(push_slot_bytes=2 * 1024 * 1024),
        )
        parallel = SimpleNamespace(
            tp_size=8,
            tp_group=SimpleNamespace(cpu_group=SimpleNamespace(group_name="tp")),
        )
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_K3_AR_FUSION.override(True))
            for name, value in env.items():
                stack.enter_context(getattr(envs, name).override(value))
            stack.enter_context(
                mock.patch.object(
                    symm_workspace, "request_group_workspace", return_value=lease
                )
            )
            stack.enter_context(
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel", return_value=parallel
                )
            )
            register = stack.enter_context(
                mock.patch.object(f.kimi_k3_comm, "register_comm")
            )
            stack.enter_context(mock.patch.object(f, "_UNICAST", False))
            state = f._get_state.__wrapped__()
            # the plain-buffer flag follows the mode
            self.assertEqual(f._UNICAST, state is not None and state.unicast)
        self.assertEqual(register.called, state is not None)
        return state

    def test_no_multicast_stays_off_without_the_switch(self):
        self.assertIsNone(self._state(False))

    def test_no_multicast_with_the_switch_is_unicast(self):
        state = self._state(False, SGLANG_K3_AR_FUSION_UNICAST=True)
        self.assertTrue(state.unicast)
        self.assertEqual(state.push_max_bytes, WINDOW)

    def test_multicast_ignores_the_switch(self):
        self.assertFalse(self._state(True, SGLANG_K3_AR_FUSION_UNICAST=True).unicast)
        self.assertFalse(self._state(True).unicast)


class DispatchTest(CustomTestCase):
    def setUp(self):
        self.state = SimpleNamespace(
            unicast=True, push_max_bytes=WINDOW, world_size=8, lease=None
        )
        self.calls = []
        record = lambda name: lambda *a, **k: self.calls.append((name, a, k))
        for name, value in (
            ("_get_state", lambda: self.state),
            ("_k3_push_all_reduce", record("push")),
            ("_k3_pull_all_reduce", record("pull")),
            ("_k3_push_all_reduce_norm_prefix", record("push_norm")),
            ("_k3_pull_all_reduce_norm_prefix", record("pull_norm")),
            ("get_mc_ptr", lambda x: 1),
        ):
            p = mock.patch.object(f, name, value)
            p.start()
            self.addCleanup(p.stop)

    def _names(self):
        return [c[0] for c in self.calls]

    def test_all_reduce(self):
        f.all_reduce(torch.zeros(36, 7168, dtype=torch.bfloat16))
        self.assertEqual(self.calls[-1][1][3], 0)  # the plane's default grid
        with mock.patch.object(
            f, "_regular_all_reduce", lambda x, r: self.calls.append(("regular",))
        ):
            f.all_reduce(torch.zeros(37, 7168, dtype=torch.bfloat16))
        self.state.unicast = False
        f.all_reduce(torch.zeros(37, 7168, dtype=torch.bfloat16))
        self.assertEqual(self._names(), ["push", "regular", "pull"])

    def test_all_reduce_low_sm(self):
        f.all_reduce_low_sm(torch.zeros(36, 7168, dtype=torch.bfloat16))
        self.assertEqual(self.calls[-1][1][3], f._UNICAST_LOW_SM_PUSH_BLOCKS)
        with mock.patch.object(
            f, "_regular_all_reduce", lambda x, r: self.calls.append(("regular",))
        ):
            f.all_reduce_low_sm(torch.zeros(37, 7168, dtype=torch.bfloat16))
        self.state.unicast = False
        f.all_reduce_low_sm(torch.zeros(1, 7168, dtype=torch.bfloat16))
        self.assertEqual(self._names(), ["push", "regular", "pull"])

    def test_norm_prefix_above_the_window(self):
        tokens, dim = 40, f.NORM_DIM
        x = torch.randn(tokens * 3, dim).to(torch.bfloat16)
        weight = torch.rand(dim).to(torch.bfloat16) + 0.5
        reduced = x * 2
        with mock.patch.object(
            communication_op, "tensor_model_parallel_all_reduce", lambda t: t * 2
        ):
            f.all_reduce_norm_prefix(x, weight, 1e-6, num_tokens=tokens)
        self.assertEqual(self.calls, [])
        torch.testing.assert_close(x[tokens:], reduced[tokens:], atol=0, rtol=0)
        v = reduced[:tokens].float()
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.float()
        torch.testing.assert_close(x[:tokens], v.to(torch.bfloat16))
        f.all_reduce_norm_prefix(x[:6], weight, 1e-6, num_tokens=2)
        self.assertEqual(self._names(), ["push_norm"])

    def test_regular_all_reduce_adds_the_residual_after_the_sum(self):
        x = torch.ones(4, 8, dtype=torch.bfloat16)
        residual = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
        with mock.patch.object(
            communication_op, "tensor_model_parallel_all_reduce", lambda t: t * 8
        ):
            out = f._regular_all_reduce(x, residual)
        self.assertIs(out, x)
        self.assertTrue(torch.equal(x, torch.full((4, 8), 11.0, dtype=torch.bfloat16)))

    def test_flat_large(self):
        def flat(tokens, unicast=True, on=True):
            self.state.unicast = unicast
            with envs.SGLANG_K3_UNICAST_FLAT_LARGE.override(on):
                return f.unicast_flat_large(tokens, tokens * ROW_BYTES)

        for tokens in (1, 36, 37, 511):
            self.assertFalse(flat(tokens), tokens)
        for tokens in (512, 8192):
            self.assertTrue(flat(tokens), tokens)
        self.assertFalse(flat(8192, on=False))
        self.assertFalse(flat(8192, unicast=False))
        self.assertFalse(f.unicast_flat_large(8192, WINDOW))

    def test_deferred_finalize_window(self):
        self.assertTrue(f.moe_finalize_all_reduce_norm_fits(73))
        self.assertFalse(f.moe_finalize_all_reduce_norm_fits(74))
        self.state.unicast, self.state.push_slot_bytes = False, 2 * 1024 * 1024
        self.assertTrue(f.moe_finalize_all_reduce_norm_fits(292))

    def test_no_sp_collectives_in_unicast_mode(self):
        self.assertFalse(f.register_sp_collective_comm.__wrapped__())


class BufferTest(CustomTestCase):
    def test_unicast_buffers_have_no_multicast_alias(self):
        region = torch.zeros(4, 8, dtype=torch.bfloat16)
        bufs = [f._Buffer(region, region.data_ptr(), 0, 4, 8)]
        with mock.patch.object(f, "_BUFS", bufs):
            self.assertTrue(f.in_symm_buffer(region[1:3]))
            self.assertIsNone(f.find_mc_ptr(region[1:3]))
            self.assertFalse(f.in_symm_buffer(torch.zeros(2, 8)))
            bufs[0] = bufs[0]._replace(mc_base=1 << 40)
            self.assertEqual(f.find_mc_ptr(region[1:]), (1 << 40) + 16)


if __name__ == "__main__":
    unittest.main()
