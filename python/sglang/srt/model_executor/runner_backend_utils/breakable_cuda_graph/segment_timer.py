"""Host and device time of each prefill graph replay, by segment and graph break."""

import json
import logging
import time
from collections import deque
from typing import Any, Callable

import msgspec

logger = logging.getLogger(__name__)

# Arbitrary; passes whose events never complete must not accumulate.
_MAX_PENDING_PASSES = 64


class _Mark(msgspec.Struct, frozen=True):
    name: str
    host_time: float
    record_ms: float
    event: Any


class _Pass(msgspec.Struct, frozen=True):
    bucket_tokens: int
    marks: list[_Mark]


class SegmentTimer:
    """Splits a pass at ``mark`` calls. Each mark records one device event and never
    waits: a pass is logged by a later ``begin``, once its last event completed.

    Device time runs between consecutive events, so it includes the time the device
    waited for the host. A pass is host-bound where both times match."""

    def __init__(self, *, new_event: Callable[[], Any], rank: int) -> None:
        self._new_event = new_event
        self._rank = rank
        self._free_events: list[Any] = []
        self._marks: list[_Mark] = []
        self._pending: deque[_Pass] = deque()

    def begin(self) -> None:
        while self._pending and self._pending[0].marks[-1].event.query():
            self._report(self._pending.popleft())
        # A pass that raised before finish() leaves its marks behind.
        self._recycle(self._marks)
        self._marks = []
        self.mark("begin")

    def mark(self, name: str) -> None:
        """Ends the interval since the previous mark and charges it to ``name``."""
        event = self._free_events.pop() if self._free_events else self._new_event()
        before_record = time.perf_counter()
        event.record()
        host_time = time.perf_counter()
        self._marks.append(
            _Mark(
                name=name,
                host_time=host_time,
                record_ms=(host_time - before_record) * 1e3,
                event=event,
            )
        )

    def finish(self, *, bucket_tokens: int) -> None:
        self._pending.append(_Pass(bucket_tokens=bucket_tokens, marks=self._marks))
        self._marks = []
        if len(self._pending) > _MAX_PENDING_PASSES:
            # Not recycled: the device may still have to reach these events.
            self._pending.popleft()

    def _recycle(self, marks: list[_Mark]) -> None:
        self._free_events.extend(mark.event for mark in marks)

    def _report(self, timed: _Pass) -> None:
        first = timed.marks[0]
        # [name, host ms, device ms], both since the first mark.
        marks = [
            (
                mark.name,
                (mark.host_time - first.host_time) * 1e3,
                first.event.elapsed_time(mark.event),
            )
            for mark in timed.marks[1:]
        ]
        self._recycle(timed.marks)
        totals: dict[str, list[float]] = {}
        last_host = last_device = 0.0
        for name, host, device in marks:
            total = totals.setdefault(name, [0, 0.0, 0.0])
            total[0] += 1
            total[1] += host - last_host
            total[2] += device - last_device
            last_host, last_device = host, device
        by_host_time = sorted(totals.items(), key=lambda item: -item[1][1])
        logger.info(
            "Prefill graph timing: bucket=%d host=%.2fms device=%.2fms | %s",
            timed.bucket_tokens,
            sum(host for _, host, _ in totals.values()),
            sum(device for _, _, device in totals.values()),
            ", ".join(
                f"{name} x{count} host={host:.2f} device={device:.2f}"
                for name, (count, host, device) in by_host_time
            ),
        )
        # Read by test/manual/perf/prefill_graph_timing.py. ``start`` is
        # perf_counter seconds, which the ranks of one machine share.
        logger.info(
            "Prefill graph marks: %s",
            json.dumps(
                {
                    "rank": self._rank,
                    "bucket": timed.bucket_tokens,
                    "start": round(first.host_time, 6),
                    "record_ms": round(sum(m.record_ms for m in timed.marks), 3),
                    "marks": [
                        (name, round(host, 3), round(device, 3))
                        for name, host, device in marks
                    ],
                }
            ),
        )
