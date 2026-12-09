"""``VideoDecoderWrapper.get_frames_as_tensor(transform=...)`` decodes in steps and
returns what transforming every frame at once would."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.multimodal import media_budget
from sglang.srt.multimodal.media_budget import MediaBudgetExceeded
from sglang.srt.multimodal.qwen_vl_media_processing import preprocess_video_sync
from sglang.srt.utils import video_decoder
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

WIDTH, HEIGHT, FRAMES = 64, 48, 40
_VIDEO = torch.stack(
    [
        torch.arange(HEIGHT * WIDTH * 3, dtype=torch.int64).reshape(HEIGHT, WIDTH, 3)
        * (i + 1)
        % 251
        for i in range(FRAMES)
    ]
).to(torch.uint8)


class _FakeDecoder:
    """torchcodec's VideoDecoder: NHWC frames at the given indices."""

    calls = []
    metadata = SimpleNamespace(height=HEIGHT, width=WIDTH, average_fps=10.0)

    def __init__(self, *args, **kwargs):
        pass

    def __len__(self):
        return FRAMES

    def get_frames_at(self, indices):
        _FakeDecoder.calls.append(len(indices))
        return SimpleNamespace(data=_VIDEO[list(indices)])


def _wrapper(threads):
    vr = VideoDecoderWrapper.__new__(VideoDecoderWrapper)
    vr._decoder = _FakeDecoder()
    vr._source = b"video"
    vr._tc_kwargs = {}
    vr._num_decode_threads = threads
    vr._source_bytes = vr._source_path = vr._tmp_path = None
    return vr


def _halve(frames):
    return frames.permute(0, 3, 1, 2)[:, :, ::2, ::2].contiguous()


@patch.object(video_decoder, "_is_cpu_engine", return_value=True)
@patch.object(video_decoder, "_BACKEND", "torchcodec")
@patch.object(video_decoder, "VideoDecoder", _FakeDecoder, create=True)
class TestTransformInSteps(unittest.TestCase):
    def setUp(self):
        _FakeDecoder.calls = []

    def test_matches_transforming_all_frames_at_once(self, _):
        indices = list(range(0, FRAMES, 3))
        expected = _halve(_VIDEO[indices])
        for threads in (1, 4):
            with self.subTest(threads=threads):
                _FakeDecoder.calls = []
                with patch.object(
                    video_decoder, "_TRANSFORM_STEP_BYTES", 4 * WIDTH * HEIGHT * 3
                ):
                    got = _wrapper(threads).get_frames_as_tensor(
                        indices, transform=_halve
                    )
                self.assertTrue(torch.equal(got, expected))
                self.assertEqual(sum(_FakeDecoder.calls), len(indices))
                self.assertLessEqual(max(_FakeDecoder.calls), 4)

    def test_without_transform_decodes_all_frames_at_once(self, _):
        indices = list(range(0, FRAMES, 3))
        got = _wrapper(1).get_frames_as_tensor(indices)
        self.assertTrue(torch.equal(got, _VIDEO[indices]))
        self.assertEqual(_FakeDecoder.calls, [len(indices)])

    def test_qwen_preprocess_matches_resizing_after_decode(self, _):
        import torchvision
        from torchvision.transforms import InterpolationMode

        config = {"resized_height": 56, "resized_width": 84}
        with (
            patch.object(
                video_decoder, "_TRANSFORM_STEP_BYTES", 3 * WIDTH * HEIGHT * 3
            ),
            patch(
                "sglang.srt.multimodal.qwen_vl_media_processing.is_cpu",
                return_value=True,
            ),
        ):
            video, metadata = preprocess_video_sync(_wrapper(1), video_config=config)
        indices = list(metadata["frames_indices"])
        expected = torchvision.transforms.functional.resize(
            _VIDEO[indices].permute(0, 3, 1, 2),
            list(video.shape[-2:]),
            interpolation=InterpolationMode.BILINEAR,
        )
        self.assertTrue(torch.equal(video, expected))
        self.assertGreater(len(_FakeDecoder.calls), 1)

    def test_budget_counts_frames_in_flight_and_the_output(self, _):
        # Every sampled frame at full size is over the budget; a step of them per
        # decoder plus the halved output is not.
        indices = list(range(FRAMES))
        frame = WIDTH * HEIGHT * 3
        with (
            patch.object(video_decoder, "_TRANSFORM_STEP_BYTES", 4 * frame),
            patch.object(media_budget, "MAX_DECODED_BYTES", 20 * frame),
        ):
            for threads in (1, 2):
                with self.subTest(threads=threads):
                    got = _wrapper(threads).get_frames_as_tensor(
                        indices, transform=_halve
                    )
                    self.assertEqual(got.shape[0], FRAMES)
            with self.assertRaises(MediaBudgetExceeded):
                _wrapper(1).get_frames_as_tensor(indices)
            with self.assertRaises(MediaBudgetExceeded):
                _wrapper(1).get_frames_as_tensor(indices, transform=lambda f: f)


if __name__ == "__main__":
    unittest.main()
