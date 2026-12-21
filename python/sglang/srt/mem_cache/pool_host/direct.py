"""Bound the number of direct layer-first payload copies by bytes, not runs."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Any, NamedTuple

import numpy as np
import torch

from sglang.srt.mem_cache.pool_host._direct_host import host_copy

_STAGE_BYTES = 32 << 20
_MAX_RUNS = 8


class _Workspace:
    def __init__(self, device, capacity):
        self.host = torch.empty(
            capacity, dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda"
        )
        self.device = torch.empty_like(self.host, device=device)
        self.lock = Lock()
        self.done = torch.cuda.Event() if device.type == "cuda" else None

    @contextmanager
    def use(self):
        # An on_current_stream submission can switch streams between layers.
        with self.lock:
            if self.done is None:
                yield -1
                return
            stream = torch.cuda.current_stream(self.device.device)
            self.done.wait(stream)
            try:
                yield stream.cuda_stream
            finally:
                self.done.record(stream)


_workspaces = {}
_allocation_lock = Lock()


def _workspace(device, load):
    # A concurrent first use must never leave callbacks pointing into a
    # discarded allocation. Keep both directions alive for the process.
    with _allocation_lock:
        key = (device, load)
        if key not in _workspaces:
            _workspaces[key] = _Workspace(device, _STAGE_BYTES)
        return _workspaces[key]


class _Plan(NamedTuple):
    rows: Any
    group: int
    count: int
    host_max: int
    device_max: int


_plans = ContextVar("direct_transfer_plans", default=None)


@contextmanager
def direct_transfer_plans():
    # Layer calls share immutable indices only within one L2 submission.
    token = _plans.set({})
    try:
        yield
    finally:
        _plans.reset(token)


def _plan(host, device, page_size):
    plans = _plans.get()
    # DSA derives new page tensors for every layer. Keep one map for each
    # geometry, checking values when the pool regenerated the tensors.
    key = (host.numel(), page_size)
    if plans is not None and key in plans:
        old_host, old_device, result = plans[key]
        if (old_host is host or torch.equal(old_host, host)) and (
            old_device is device or torch.equal(old_device, device)
        ):
            return result
    result = _make_plan(host, device, page_size)
    if plans is not None:
        plans[key] = (host, device, result)
    return result


def _make_plan(host, device, page_size):
    if (
        host.numel() <= _MAX_RUNS
        or host.numel() != device.numel()
        or page_size <= 0
        or host.numel() % page_size
        or host.dtype != torch.int64
        or device.dtype != torch.int64
        or host.ndim != 1
        or device.ndim != 1
    ):
        return None
    host_ids, device_ids = host.numpy(), device.numpy()
    host_breaks = host_ids[1:] != host_ids[:-1] + 1
    device_breaks = device_ids[1:] != device_ids[:-1] + 1
    if (host_breaks | device_breaks).sum() < _MAX_RUNS:
        return None
    # Coalesce whole allocator pages for the CPU memcpy and GPU index map.
    if page_size > 1 and all(
        not (ids[::page_size] % page_size).any()
        and np.all(np.diff(ids.reshape(-1, page_size), axis=1) == 1)
        for ids in (host_ids, device_ids)
    ):
        host_ids = host_ids[::page_size] // page_size
        device_ids = device_ids[::page_size] // page_size
    else:
        page_size = 1
    if min(host_ids.min(), device_ids.min()) < 0:
        raise IndexError("Negative direct transfer index")
    helper = host_copy()
    if helper is None:
        return None
    return _Plan(
        helper.Rows(host_ids, device_ids),
        page_size,
        len(host_ids),
        int(host_ids.max()),
        int(device_ids.max()),
    )


def _stage(work, plan, host, device, load):
    group = plan.group
    if plan.host_max >= len(host) // group or plan.device_max >= len(device) // group:
        raise IndexError("Direct transfer index outside pool")
    width = host[0].numel() * host.element_size() * group
    capacity = work.host.numel() // (width + 8)
    if not capacity:
        raise ValueError("Direct transfer row exceeds staging capacity")
    # Treat FP8 and packed scales as opaque bytes, including NaN payloads.
    buffer = device.view(torch.uint8).view(len(device), -1)
    if group > 1:
        buffer = buffer[: len(device) // group * group].view(-1, width)
    with work.use() as stream:
        for start in range(0, plan.count, capacity):
            size = min(capacity, plan.count - start)
            metadata = size * 8
            end = metadata + size * width
            indices = work.device[:metadata].view(torch.int64)
            packed = work.device[metadata:end].view(size, width)
            args = (work.host.data_ptr(), start, size, width, load, stream)
            if load:
                plan.rows.enqueue(host.data_ptr(), *args)
                work.device[:end].copy_(work.host[:end], non_blocking=True)
                buffer.index_copy_(0, indices, packed)
            else:
                plan.rows.enqueue(0, *args)
                work.device[:metadata].copy_(work.host[:metadata], non_blocking=True)
                torch.index_select(buffer, 0, indices, out=packed)
                work.host[metadata:end].copy_(
                    work.device[metadata:end], non_blocking=True
                )
                plan.rows.enqueue(host.data_ptr(), *args)


def _try_stage(hosts, devices, host_ids, device_ids, page_size, load):
    if (
        not len(hosts)
        or len(hosts) != len(devices)
        or page_size <= 0
        or host_ids.numel() % page_size
        or host_ids.device.type != "cpu"
        or device_ids.device.type != "cpu"
    ):
        return False
    # Strided token-major device pools have packed rows but padded pages.
    group = page_size if all(d.is_contiguous() for d in devices) else 1
    for host, device in zip(hosts, devices):
        if (
            host.device.type != "cpu"
            or not host.is_contiguous()
            or not len(host)
            or host.shape[1:] != device.shape[1:]
            or host.dtype != device.dtype
            or device.ndim < 2
            or not len(device)
            or not device[0].is_contiguous()
            or device.stride(-1) != 1
            or host[0].nbytes * group + 8 > _STAGE_BYTES
        ):
            return False
    plan = _plan(host_ids, device_ids, group)
    if plan is None:
        return False
    for host, device in zip(hosts, devices):
        _stage(_workspace(device.device, load), plan, host, device, load)
    return True


def transfer_kv_direct(src_layers, dst_layers, src_indices, dst_indices, page_size):
    from sgl_kernel.kvcacheio import transfer_kv_direct as direct

    # Host callbacks own one-shot state and cannot be replayed by a graph.
    if (
        torch.version.cuda
        and len(src_layers)
        and len(dst_layers)
        and not torch.cuda.is_current_stream_capturing()
    ):
        if dst_layers[0].is_cuda:
            if _try_stage(
                src_layers, dst_layers, src_indices, dst_indices, page_size, True
            ):
                return
        elif src_layers[0].is_cuda:
            if _try_stage(
                dst_layers, src_layers, dst_indices, src_indices, page_size, False
            ):
                return
    direct(src_layers, dst_layers, src_indices, dst_indices, page_size)
