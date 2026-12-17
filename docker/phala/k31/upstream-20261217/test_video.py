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
