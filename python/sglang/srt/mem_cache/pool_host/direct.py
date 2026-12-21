"""Bound the number of direct layer-first payload copies by bytes, not runs."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Any, NamedTuple

import numpy as np
import torch

from sglang.srt.mem_cache.pool_host._direct_host import host_copy

_STAGE_BYTES = 32 << 20
_MAX_RUNS = 8
_MAX_AVERAGE_RUN_BYTES = 1 << 20


class _Workspace:
    def __init__(self, device, capacity):
        self.host = torch.empty(
            capacity, dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda"
        )
        self.device = torch.empty_like(self.host, device=device)
        self.lock = Lock()
        self.done = torch.cuda.Event() if device.type == "cuda" else None
        if self.done is not None:
            # Materialize the event at boot and order the first use after allocation.
            self.done.record(torch.cuda.current_stream(device))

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


class _Staging:
    def __init__(self):
        self.lock = Lock()
        self.workspaces = {}
        self.helper = None
        self.disabled = False

    def initialize(self, device):
        with self.lock:
            if self.disabled:
                return
            try:
                device = torch.device(device)
                if device.type == "cuda" and device.index is None:
                    device = torch.device("cuda", torch.cuda.current_device())
                if device in self.workspaces:
                    return
                if self.helper is None:
                    self.helper = host_copy()
                # Publish only after both directions have been allocated.
                self.workspaces[device] = {
                    load: _Workspace(device, _STAGE_BYTES) for load in (True, False)
                }
            except Exception as exc:
                self.disabled = True
                logging.getLogger(__name__).warning(
                    "HiCache staging initialization failed, using per-run direct copies for this process: %s",
                    exc,
                )

    def synchronize(self):
        with self.lock:
            for directions in self.workspaces.values():
                for work in directions.values():
                    with work.lock:
                        if work.done is not None:
                            work.done.synchronize()


_staging = _Staging()


def initialize_direct_staging(device):
    _staging.initialize(device)


def synchronize_direct_transfers():
    _staging.synchronize()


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


def _plan(host, device, page_size, row_bytes):
    plans = _plans.get()
    # DSA derives new page tensors for every layer. Keep one map for each
    # geometry, checking values when the pool regenerated the tensors.
    key = (host.numel(), page_size, row_bytes)
    if plans is not None and key in plans:
        old_host, old_device, result = plans[key]
        if (old_host is host or torch.equal(old_host, host)) and (
            old_device is device or torch.equal(old_device, device)
        ):
            return result
    result = _make_plan(host, device, page_size, row_bytes)
    if plans is not None:
        plans[key] = (host, device, result)
    return result


def _make_plan(host, device, page_size, row_bytes):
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
    runs = 1 + int(np.count_nonzero(host_breaks | device_breaks))
    if runs <= _MAX_RUNS or host.numel() * row_bytes >= runs * _MAX_AVERAGE_RUN_BYTES:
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
    return _Plan(
        _staging.helper.Rows(host_ids, device_ids),
        page_size,
        len(host_ids),
        int(host_ids.max()),
        int(device_ids.max()),
    )


def _wide_rows(device):
    # Padded rows and sliced views may have a narrower alignment than their width.
    rows = device.view(torch.uint8).view(len(device), -1)
    alignment = rows.shape[1] | rows.stride(0) | rows.storage_offset()
    for dtype in (torch.int64, torch.int32, torch.int16):
        if alignment % dtype.itemsize == 0:
            return rows.view(dtype)
    return rows


def _stage(work, plan, host, device, load):
    group = plan.group
    if plan.host_max >= len(host) // group or plan.device_max >= len(device) // group:
        raise IndexError("Direct transfer index outside pool")
    width = host[0].numel() * host.element_size() * group
    capacity = work.host.numel() // (width + 8)
    if not capacity:
        raise ValueError("Direct transfer row exceeds staging capacity")
    # Treat FP8 and packed scales as opaque bytes, including NaN payloads.
    buffer = _wide_rows(device)
    columns = width // buffer.element_size()
    if group > 1:
        buffer = buffer[: len(device) // group * group].view(-1, columns)
    with work.use() as stream:
        for start in range(0, plan.count, capacity):
            size = min(capacity, plan.count - start)
            metadata = size * 8
            end = metadata + size * width
            indices = work.device[:metadata].view(torch.int64)
            packed = work.device[metadata:end].view(buffer.dtype).view(size, columns)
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
        _staging.disabled
        or not len(hosts)
        or len(hosts) != len(devices)
        or page_size <= 0
        or host_ids.numel() % page_size
        or host_ids.device.type != "cpu"
        or device_ids.device.type != "cpu"
    ):
        return False
    directions = _staging.workspaces.get(devices[0].device)
    if directions is None:
        return False
    # Strided token-major device pools have packed rows but padded pages.
    group = page_size if all(d.is_contiguous() for d in devices) else 1
    for host, device in zip(hosts, devices):
        if (
            device.device != devices[0].device
            or host.device.type != "cpu"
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
    row_bytes = max(host[0].nbytes for host in hosts)
    plan = _plan(host_ids, device_ids, group, row_bytes)
    if plan is None:
        return False
    for host, device in zip(hosts, devices):
        _stage(directions[load], plan, host, device, load)
    return True


def transfer_kv_direct(src_layers, dst_layers, src_indices, dst_indices, page_size):
    from sgl_kernel.kvcacheio import transfer_kv_direct as direct

    # Host callbacks own one-shot state and cannot be replayed by a graph.
    if (
        torch.version.cuda
        and not _staging.disabled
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
