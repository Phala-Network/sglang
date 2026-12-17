import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.srt.multimodal.media_io import VideoData
from sglang.srt.multimodal.processors.kimi_k3 import _k31_video_config


def test_per_video_sampling_preserves_processor_limits():
    defaults = {"sample_fps": 1, "max_num_frames_each_video": 12}
    item = VideoData(url="clip", preprocess_kwargs={"fps": 2, "max_frames": 40})
    assert _k31_video_config(defaults, item) == {
        "sample_fps": 2, "max_num_frames_each_video": 12
    }
    assert _k31_video_config(defaults, "clip")["sample_fps"] == 1
    assert _k31_video_config(defaults, {"max_frames": 3})["max_num_frames_each_video"] == 3


@pytest.mark.parametrize("field,value", [
    ("fps", 0), ("fps", -1), ("fps", float("nan")), ("fps", float("inf")),
    ("max_frames", 0), ("max_frames", -1), ("max_frames", 2.5), ("max_frames", True),
])
def test_invalid_sampling(field, value):
    with pytest.raises(ValueError, match=field):
        _k31_video_config({}, {field: value})


@pytest.mark.parametrize("sources,decoders,reason", [
    (1, 1, "staging budget"), (1, 2, "longer|shorter"), (2, 1, "longer|shorter"),
])
def test_rejection_before_decode(sources, decoders, reason):
    video = MagicMock(spec=VideoDecoderWrapper)
    video.frame_shape = (40000, 40000)
    video.avg_fps = 1
    video.__len__.return_value = 1
    processor = SimpleNamespace(
        fast_load_mm_data=AsyncMock(return_value=SimpleNamespace(videos=[video] * decoders)),
        mm_tokens=None,
        media_proc_cfg=dict(timestamp_mode="hh:mm:ss.fff", in_patch_limit_each_frame=256,
                            in_patch_limit_video=256, max_num_frames_each_video=2,
                            sample_fps=1, temporal_merge_kernel_size=2),
        _processor=SimpleNamespace(preprocess_config=SimpleNamespace(
            patch_size=14, merge_kernel_size=2, patch_limit_on_one_side=64,
            fixed_output_tokens=None,
        )),
    )
    request = SimpleNamespace(mm_content_hashes=None, video_data=["clip"] * sources)
    with pytest.raises(ValueError, match=reason):
        asyncio.run(KimiK3ImageProcessor._process_video_request(processor, [], [1], request))
    video.get_frames_at.assert_not_called()
