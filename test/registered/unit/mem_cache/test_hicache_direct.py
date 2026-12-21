"""CPU checks for layer-first direct transfer staging."""

import unittest
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.mem_cache.pool_host import _direct_host, direct
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.observability.metrics_collector import RadixCacheMetricsCollector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _CopyCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.copy_.default:
            self.sizes.append(args[0].nbytes)
        return func(*args, **(kwargs or {}))


def _reference(src, dst, src_ids, dst_ids, page_size):
    # CPU equivalent of transfer.cu's simultaneous +1 run copies.
    start = 0
    for end in range(1, len(src_ids) + 1):
        if (
            end < len(src_ids)
            and src_ids[end] == src_ids[end - 1] + 1
            and dst_ids[end] == dst_ids[end - 1] + 1
        ):
            continue
        for source, target in zip(src, dst):
            target.narrow(0, dst_ids[start], end - start).copy_(
                source.narrow(0, src_ids[start], end - start)
            )
        start = end


class TestHostExtension(CustomTestCase):
    def test_build_identity(self):
        key = _direct_host._build_name
        name = key("source", "2.14", "13.0")
        self.assertEqual(name, key("source", "2.14", "13.0"))
        self.assertNotEqual(name, key("changed", "2.14", "13.0"))
        self.assertNotEqual(name, key("source", "2.15", "13.0"))
        self.assertNotEqual(name, key("source", "2.14", "13.1"))

    def test_rebuild_before_import(self):
        def build(directory):
            path = Path(directory) / "helper.so"
            path.write_bytes(b"rebuilt")
            return SimpleNamespace(__file__=str(path))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "helper.so"
            stamp = root / "helper.sha256"
            for bad_digest in (
                _direct_host._receipt("helper", b"original"),
                _direct_host._receipt("other", b"changed"),
            ):
                binary.write_bytes(b"changed")
                stamp.write_bytes(bad_digest)
                _direct_host._load_verified("helper", root, build)
                self.assertEqual(binary.read_bytes(), b"rebuilt")
                self.assertEqual(
                    stamp.read_bytes(), _direct_host._receipt("helper", b"rebuilt")
                )


def _cpu_boot(samples, reference, synchronize):
    stream = SimpleNamespace(synchronize=synchronize)
    engine = SimpleNamespace(host_to_device_stream=stream, device_to_host_stream=stream)
    group = SimpleNamespace(
        entries=[
            SimpleNamespace(
                host_pool=SimpleNamespace(
                    layout="layer_first",
                    direct_transfer_samples=lambda sample=sample: [sample],
                )
            )
            for sample in samples
        ]
    )
    with (
        patch.object(torch.cuda, "stream", return_value=nullcontext()),
        patch.object(direct, "_per_run", reference),
    ):
        return direct.initialize_direct_staging("cpu", group, engine)


class TestDirectStaging(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        staging = patch.object(direct, "_staging", direct._Staging())
        staging.start()
        cls.addClassCleanup(staging.stop)
        if not _cpu_boot(
            [(torch.empty(1, 16), torch.empty(1, 16), 1)], _reference, lambda: None
        ):
            raise RuntimeError("CPU staging initialization failed")
        cls.helper = direct._staging.helper

    def test_boot_and_reuse(self):
        work = direct._staging.workspaces[torch.device("cpu")]
        self.assertEqual(set(work), {True, False})
        self.assertIsNot(work[True], work[False])
        for direction in work.values():
            self.assertEqual(direction.host.nbytes, direct._STAGE_BYTES)
            self.assertEqual(direction.device.nbytes, direct._STAGE_BYTES)
        direct.initialize_direct_staging("cpu", None, None)
        self.assertIs(work, direct._staging.workspaces[torch.device("cpu")])

    def test_permanent_fallback(self):
        host = torch.arange(32).view(16, 2)
        ids = torch.arange(16)
        for failure in ("compile", "allocation"):
            with (
                self.subTest(failure=failure),
                patch.object(direct, "_staging", direct._Staging()),
            ):
                if failure == "compile":
                    fail = patch.object(
                        direct, "host_copy", side_effect=ValueError("broken build")
                    )
                else:
                    fail = patch.object(
                        direct,
                        "_Workspace",
                        side_effect=[
                            direct._Workspace(torch.device("cpu"), 64),
                            torch.OutOfMemoryError(),
                        ],
                    )
                with (
                    patch.object(direct, "host_copy", return_value=self.helper),
                    self.assertLogs(direct.__name__, level="WARNING") as logs,
                ):
                    with fail:
                        direct.initialize_direct_staging("cpu", None, None)
                    # The failure is gone, but neither reinitialization nor a
                    # fragmented transfer may publish a partial workspace.
                    direct.initialize_direct_staging("cpu", None, None)
                    self.assertFalse(
                        direct._try_stage(
                            [host], [host.clone()], ids, ids.flip(0), 1, True
                        )
                    )
                self.assertFalse(direct._staging.workspaces)
                self.assertEqual(len(logs.output), 1)

    def test_boot_probe_preserves_registered_buffers(self):
        samples = [
            (
                torch.full((2, 1, 208), 9, dtype=torch.uint8).view(torch.float8_e4m3fn),
                torch.full((2, 1, 208), 7, dtype=torch.uint8).view(torch.float8_e4m3fn),
                64,
            ),
            (
                torch.full((2, 8448), 9, dtype=torch.uint8),
                torch.full((2, 8456), 7, dtype=torch.uint8)[:, :8448],
                1,
            ),
        ]
        synced = []
        with (
            patch.object(direct, "_staging", direct._Staging()),
            patch.object(direct, "host_copy", return_value=self.helper),
            self.assertLogs(direct.__name__, level="INFO") as logs,
        ):
            self.assertTrue(_cpu_boot(samples, _reference, lambda: synced.append(True)))
            self.assertTrue(_cpu_boot(samples, _reference, lambda: synced.append(True)))
        self.assertEqual(len(synced), 4)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("staging active", logs.output[0])
        for host, device, _ in samples:
            self.assertTrue(torch.all(host.view(torch.uint8) == 9))
            self.assertTrue(torch.all(device.view(torch.uint8) == 7))

    def test_boot_probe_disables_on_mismatch_or_stream_error(self):
        samples = [(torch.empty(1, 16), torch.empty(1, 16), 1)]
        for failure in ("load bytes", "backup bytes", "stream error"):
            syncs = []

            def synchronize():
                syncs.append(True)
                if failure == "stream error":
                    raise RuntimeError(failure)

            def reference(src, dst, *args):
                _reference(src, dst, *args)
                if (failure == "load bytes" and not syncs) or (
                    failure == "backup bytes" and syncs
                ):
                    dst[0].view(torch.uint8)[1, 0] ^= 1

            with (
                self.subTest(failure=failure),
                patch.object(direct, "_staging", direct._Staging()),
                patch.object(direct, "host_copy", return_value=self.helper),
                self.assertLogs(direct.__name__, level="WARNING") as logs,
            ):
                self.assertFalse(_cpu_boot(samples, reference, synchronize))
                self.assertFalse(_cpu_boot(samples, _reference, lambda: None))
                self.assertFalse(direct._staging.workspaces)
                self.assertEqual(len(logs.output), 1)
                self.assertIn("RuntimeError", logs.output[0])
                self.assertNotIn(failure, logs.output[0])
                self.assertEqual(len(syncs), 2 if failure == "backup bytes" else 1)

    def test_metrics(self):
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        registry = CollectorRegistry()

        class Metrics(RadixCacheMetricsCollector):
            _counter_cls = partial(Counter, registry=registry)
            _gauge_cls = partial(Gauge, registry=registry)
            _histogram_cls = partial(Histogram, registry=registry)

        labels = {"tp_rank": "2"}
        metrics = Metrics(labels)
        for enabled in (False, True):
            metrics.set_hicache_staging_enabled(enabled)
            self.assertEqual(
                registry.get_sample_value(
                    "sglang:hicache_staged_transfer_enabled", labels
                ),
                int(enabled),
            )
        src = torch.arange(128).view(16, 8)
        dst = torch.empty_like(src)
        ids = torch.arange(16)
        with (
            patch.object(direct, "_per_run", _reference),
            patch.object(torch.version, "cuda", "test"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.Tensor, "is_cuda", property(lambda t: t is dst)),
            direct.direct_transfer_plans(metrics),
        ):
            direct.transfer_kv_direct([src], [dst], ids, ids, 1)
            direct.transfer_kv_direct([src], [dst], ids, ids.flip(0), 1)
        self.assertTrue(torch.equal(dst, src.flip(0)))
        for path in ("staged", "direct"):
            self.assertEqual(
                registry.get_sample_value(
                    "sglang:hicache_transfers_total", dict(labels, path=path)
                ),
                1,
            )

    def test_run_size_threshold(self):
        # Sixteen two-row runs. The exact 1 MiB average remains direct.
        ids = torch.arange(32)
        dst = ids.view(-1, 2).flip(0).flatten()
        with direct.direct_transfer_plans():
            self.assertIsNone(direct._plan(ids, dst, 1, 524288))
            self.assertIsNotNone(direct._plan(ids, dst, 1, 524287))

    def test_wide_rows(self):
        ids = torch.arange(16)
        dst = ids.flip(0)
        for width, dtype in (
            (208, torch.int64),
            (8448, torch.int64),
            (212, torch.int32),
            (210, torch.int16),
            (209, torch.uint8),
        ):
            with self.subTest(width=width):
                host = torch.randint(256, (16, width), dtype=torch.uint8)
                device = torch.empty_like(host)
                restored = torch.empty_like(host)
                self.assertEqual(direct._wide_rows(device).dtype, dtype)
                self.assertTrue(direct._try_stage([host], [device], ids, dst, 1, True))
                self.assertTrue(torch.equal(device[dst], host))
                self.assertTrue(
                    direct._try_stage([restored], [device], ids, dst, 1, False)
                )
                self.assertTrue(torch.equal(restored, host))
        # A byte offset or a padded stride can constrain an otherwise wide row.
        sliced = torch.zeros(16, 209, dtype=torch.uint8)[:, 1:]
        self.assertEqual(direct._wide_rows(sliced).dtype, torch.uint8)

    def test_stream_switch_and_destroy(self):
        order = []
        pool = SimpleNamespace(kv_buffer=torch.empty(1), pin_memory=False)

        class Event:
            def wait(self, stream):
                order.append(("wait", stream.cuda_stream))

            def record(self, stream):
                order.append(("record", stream.cuda_stream))

            def synchronize(self):
                order.append(("sync", pool.kv_buffer is not None))

        work = direct._staging.workspaces[torch.device("cpu")]
        with (
            patch.object(work[True], "done", Event()),
            patch.object(work[False], "done", Event()),
        ):
            for stream in (3, 7):
                with (
                    patch.object(
                        torch.cuda,
                        "current_stream",
                        return_value=SimpleNamespace(cuda_stream=stream),
                    ),
                    work[True].use() as active,
                ):
                    order.append(("submit", active))
            HostKVCache.destroy(pool)
        self.assertIsNone(pool.kv_buffer)
        self.assertEqual(
            order,
            [
                ("wait", 3),
                ("submit", 3),
                ("record", 3),
                ("wait", 7),
                ("submit", 7),
                ("record", 7),
                ("sync", True),
                ("sync", True),
            ],
        )

    def test_single_chunk_copy_count(self):
        # The host is sorted as in CacheController.move_indices. Vary only
        # the number of discontinuities on the device side.
        host = torch.arange(128 * 16).view(128, 16)
        device = torch.empty_like(host)
        ids = torch.arange(128)
        for run in (1, 2, 4, 8, 16):
            dst = ids.view(-1, run).flip(0).flatten()
            with _CopyCounter() as copies:
                staged = direct._try_stage([host], [device], ids, dst, 1, True)
            if run == 16:
                self.assertFalse(staged)  # exactly eight runs
                continue
            self.assertEqual(copies.sizes, [host.nbytes + ids.nbytes])
            self.assertTrue(torch.equal(device[dst], host))
            restored = torch.empty_like(host)
            with _CopyCounter() as copies:
                direct._try_stage([restored], [device], ids, dst, 1, False)
            self.assertEqual(copies.sizes, [ids.nbytes, host.nbytes])
            self.assertTrue(torch.equal(restored, host))

    def test_transfers(self):
        rng = torch.Generator().manual_seed(348)
        for pool, page, shape, dtype, layers in (
            ("MLA", 64, (1, 208), torch.float8_e4m3fn, 2),
            ("DSA", 1, (64 * 132,), torch.uint8, 2),
            ("MHA", 64, (2, 16), torch.bfloat16, 4),
            ("K-only", 64, (1, 32), torch.float16, 1),
            ("page envelope", 1, (4096,), torch.uint8, 1),
            ("V4 state", 1, (17, 16), torch.float32, 2),
        ):

            def buffers():
                return [
                    torch.randint(
                        256,
                        (48 * page, *shape, dtype.itemsize),
                        dtype=torch.uint8,
                        generator=rng,
                    )
                    .view(dtype)
                    .squeeze(-1)
                    for _ in range(layers)
                ]

            def indices(run):
                pages = torch.randperm(48 // run, generator=rng)[: 24 // run]
                return (
                    pages[:, None] * run * page + torch.arange(run * page)
                ).flatten()

            for load in (True, False):
                for run in (1, 2, 24):
                    with self.subTest(pool=pool, load=load, run=run):
                        src, dst = buffers(), buffers()
                        expected = [t.clone() for t in dst]
                        src_ids, dst_ids = indices(run), indices(run)
                        _reference(src, expected, src_ids, dst_ids, page)
                        hosts, devices, h, d = (
                            (src, dst, src_ids, dst_ids)
                            if load
                            else (dst, src, dst_ids, src_ids)
                        )
                        # Five pages per chunk, including a short final chunk.
                        work = direct._Workspace(
                            torch.device("cpu"), 5 * (page * src[0][0].nbytes + 8)
                        )
                        with (
                            patch.dict(
                                direct._staging.workspaces,
                                {torch.device("cpu"): {load: work}},
                            ),
                            _CopyCounter() as copies,
                            direct.direct_transfer_plans(),
                        ):
                            staged = direct._try_stage(hosts, devices, h, d, page, load)
                        self.assertEqual(staged, run != 24)
                        if not staged:
                            _reference(src, dst, src_ids, dst_ids, page)
                        else:
                            self.assertEqual(
                                len(copies.sizes), layers * 5 * (1 if load else 2)
                            )
                        for actual, ref in zip(dst, expected):
                            self.assertTrue(
                                torch.equal(
                                    actual.view(torch.uint8), ref.view(torch.uint8)
                                )
                            )

    def test_strided_rows_and_arbitrary_indices(self):
        rng = torch.Generator().manual_seed(71)
        host = torch.randn(96, 1, 17, generator=rng)
        backing = torch.zeros(96, 2, 17)
        device = backing[:, :1]
        expected = backing.clone()
        with direct.direct_transfer_plans():
            for _ in range(2):
                h, d = (torch.randperm(96, generator=rng)[:64] for _ in range(2))
                _reference([host], [expected[:, :1]], h, d, 64)
                self.assertTrue(direct._try_stage([host], [device], h, d, 64, True))
                self.assertTrue(torch.equal(backing, expected))


if __name__ == "__main__":
    unittest.main()
