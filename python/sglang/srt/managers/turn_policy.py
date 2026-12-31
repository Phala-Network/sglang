"""TP-deterministic accounting for a second partial prefill request."""

from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, move

# H200 estimates per full block: intercept (ns) and slope (ps per history
# token). These cap the estimated service lent to peers, not elapsed time.
BLOCK = 4096
BASE_NS = 233_397_007
SLOPE_PS = 139_230
PAGE_CAP = 98_304


def service_ns(prefix: int, work: int) -> int:
    # Sum the linear costs at the start of each block and prorate the tail.
    # Never query GPU timings or local clocks in a TP admission decision.
    blocks, tail = divmod(work, BLOCK)
    positions = blocks * prefix + BLOCK * blocks * (blocks - 1) // 2
    base = blocks * BASE_NS + positions * SLOPE_PS // 1000
    return (
        base + tail * (BASE_NS + (prefix + blocks * BLOCK) * SLOPE_PS // 1000) // BLOCK
    )


BUDGET_NS = service_ns(16384, PAGE_CAP)


class ServicePolicy:
    @staticmethod
    def rotate(active: IndexedReqList, held: IndexedReqList, ready: bool) -> bool:
        """Swap owners after a checkpoint, or resume the only remaining owner."""
        if not held:
            return False
        parked = held[0]
        if active:
            current = active[0]
            if not ready or current.extend_is_final or current.finished():
                return False
            move([current], held)
        move([parked], active)
        return True

    @staticmethod
    def budget(active, parked, lane_budget, floor):
        if active is None:
            return floor
        if lane_budget is not None:
            return lane_budget
        if (
            parked is None
            and len(active.full_untruncated_fill_ids) - active.prefix_len > 32768
        ):
            return 8192
        return floor

    @staticmethod
    def reserve(current, head, work: int, page: int) -> bool:
        # Charge newly nominated competitors only. The native adder still
        # accounts for actual KV and replay, independently of this budget.
        charged = (work + page - 1) // page * page
        total = getattr(current, "_turn_diverted_tokens", 0) + charged
        if total > PAGE_CAP:
            return False
        prefix = len(head.origin_input_ids) + len(head.output_ids) - work
        debt = getattr(current, "_turn_diverted_ns", 0) + service_ns(prefix, charged)
        if debt > BUDGET_NS:
            return False
        current._turn_diverted_tokens = total
        current._turn_diverted_ns = debt
        return True


def holds_other_slot(active, parked, nominated, candidate):
    # Even if active *finishes* this pass, a newly chunked waiter must not
    # inherit its slot without a fresh priority check and owner debit. Only
    # a nominated waiter can start a second partial; complete rows still fit.
    return active is not None or (bool(parked) and nominated is not candidate)
