from types import SimpleNamespace

from sglang.srt.managers.schedule_policies.rankers.hrrn import HrrnRanker


def test_replay_work_does_not_jump_queue():
    replay = SimpleNamespace(rid="a", origin_input_ids=[1], seqlen=4,
                             num_matched_prefix_tokens=1, arrival_processed_tokens=0)
    fresh = SimpleNamespace(rid="b", origin_input_ids=[2], seqlen=1,
                            num_matched_prefix_tokens=0, arrival_processed_tokens=0)
    queue = [replay, fresh]
    HrrnRanker.sort(None, queue, set(), processed_tokens=12)
    assert queue == [fresh, replay]
