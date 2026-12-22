"""How long host-to-device copies block the host, and what they cost the GPU.

Needs one CUDA GPU and no model; takes about a minute. Run it under the same
Confidential Computing mode as the server:

    python test/manual/perf/bench_h2d_waits.py

"returns" is how long the call blocks the calling thread, "done" when the copy has
ended. A copy whose "returns" is close to the queued work waited for its stream.
"""

import argparse
import statistics
import threading
import time

import torch

from sglang.kernels.ops.memory.small_copy import (
    compile_host_int_kernels,
    host_ints_to_device,
)
from sglang.srt.utils.device import is_confidential_compute, is_pin_memory_available

SIZES = {"8 B": 8, "64 KiB": 1 << 16, "256 KiB": 1 << 18, "50 MiB": 50 << 20}


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1e3


class BusyStream:
    """Queues about ``target_ms`` of GPU work on the current stream."""

    def __init__(self, target_ms):
        self.a = torch.rand(4096, 4096, device="cuda")
        self.out = torch.empty_like(self.a)
        self.steps = 16
        self.queue()
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.queue()
        torch.cuda.synchronize()
        self.steps = max(1, round(self.steps * target_ms / elapsed_ms(start)))

    def queue(self):
        for _ in range(self.steps):
            torch.mm(self.a, self.a, out=self.out)


def copy_times(host, *, non_blocking, busy, side_stream):
    torch.cuda.synchronize()
    if busy is not None:
        busy.queue()
    stream = side_stream or torch.cuda.current_stream()
    start = time.perf_counter()
    with torch.cuda.stream(stream):
        out = host.to("cuda", non_blocking=non_blocking)
        copied = stream.record_event()
    returns = elapsed_ms(start)
    copied.synchronize()
    done = elapsed_ms(start)
    assert torch.equal(out[:8].cpu(), host[:8])
    return returns, done


def median_of(repeats, fn):
    rows = [fn() for _ in range(repeats + 1)][1:]
    return [statistics.median(column) for column in zip(*rows)]


def report_copies(busy, repeats):
    side = torch.cuda.Stream()
    print(f"{'size':8} {'memory':9} {'call':12} {'stream':12} returns ms   done ms")
    for name, size in SIZES.items():
        for pinned in (False, True):
            host = torch.randint(256, (size,), dtype=torch.uint8, pin_memory=pinned)
            for non_blocking in (False, True):
                for label, work, stream in (
                    ("idle", None, None),
                    ("busy", busy, None),
                    ("side of busy", busy, side),
                ):
                    returns, done = median_of(
                        repeats,
                        lambda: copy_times(
                            host,
                            non_blocking=non_blocking,
                            busy=work,
                            side_stream=stream,
                        ),
                    )
                    memory = "pinned" if pinned else "pageable"
                    call = "non-blocking" if non_blocking else "blocking"
                    print(
                        f"{name:8} {memory:9} {call:12} {label:12} "
                        f"{returns:10.3f} {done:9.3f}"
                    )


def report_ints(busy, repeats):
    compile_host_int_kernels(torch.device("cuda"))
    values = [-(1 << 27), -1, 0, 1, 16, (1 << 27) - 1]

    def write():
        torch.cuda.synchronize()
        busy.queue()
        start = time.perf_counter()
        out = host_ints_to_device(values, torch.int32, "cuda")
        returns = elapsed_ms(start)
        assert out.tolist() == values
        return (returns,)

    print(
        f"integers by kernel behind the busy stream: {median_of(repeats, write)[0]:.3f} ms"
    )


def report_launches(launches):
    """Launch cost on this thread, alone and while another thread copies."""
    host = torch.empty(SIZES["50 MiB"], dtype=torch.uint8).random_()
    small = torch.zeros(8, device="cuda")
    stop = threading.Event()

    def copy_forever():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            while not stop.is_set():
                host.to("cuda", non_blocking=True)
                stream.synchronize()

    for copying in (False, True):
        thread = threading.Thread(target=copy_forever)
        if copying:
            thread.start()
            time.sleep(0.2)
        times = []
        for i in range(launches):
            start = time.perf_counter()
            small.add_(1)
            times.append(elapsed_ms(start) * 1e3)
            if i % 64 == 0:
                torch.cuda.current_stream().synchronize()
        if copying:
            stop.set()
            thread.join()
        times.sort()
        print(
            f"launch, {'another thread copying' if copying else 'alone'}: "
            f"median {times[launches // 2]:.1f} us, p99 {times[launches * 99 // 100]:.1f} us, "
            f"max {times[-1]:.1f} us"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--busy-ms", type=float, default=30.0)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--launches", type=int, default=5000)
    args = parser.parse_args()
    print(
        f"{torch.cuda.get_device_name()}, confidential={is_confidential_compute()}, "
        f"pins memory={is_pin_memory_available()}, {args.busy_ms} ms queued when busy"
    )
    busy = BusyStream(args.busy_ms)
    report_copies(busy, args.repeats)
    report_ints(busy, args.repeats)
    report_launches(args.launches)


if __name__ == "__main__":
    main()
