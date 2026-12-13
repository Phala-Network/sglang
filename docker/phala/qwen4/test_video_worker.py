"""Regression tests for the video path in the pinned Qwen4 image."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from sglang.srt.multimodal.processors.qwen_vl import preprocess_video
from sglang.srt.utils.video_decoder import VideoDecoderWrapper


class BlockedClip(VideoDecoderWrapper):
    def __init__(self, loop, started, release):
        self.loop = loop
        self.started = started
        self.release = release

    def __len__(self):
        return 8

    @property
    def avg_fps(self):
        return 4

    def get_frames_as_tensor(self, indices):
        self.loop.call_soon_threadsafe(self.started.set_result, indices)
        if not self.release.wait(3):
            raise TimeoutError("HTTP loop could not run during video decode")
        raise ValueError("invalid frame")


class VideoResponsiveness(unittest.IsolatedAsyncioTestCase):
    async def test_loop_can_serve_while_decoder_is_blocked(self):
        loop = asyncio.get_running_loop()
        started = loop.create_future()
        release = threading.Event()
        clip = BlockedClip(loop, started, release)
        with ThreadPoolExecutor(max_workers=1) as worker:
            decoding = asyncio.create_task(
                preprocess_video(clip, video_config={"nframes": 2}, executor=worker)
            )
            try:
                self.assertEqual(await asyncio.wait_for(started, 5), [0, 7])
                self.assertFalse(decoding.done())
            finally:
                release.set()
            with self.assertRaisesRegex(ValueError, "invalid frame"):
                await decoding
            frames = [1, 2]
            result, metadata = await preprocess_video(frames, executor=worker)
            self.assertIs(result, frames)
            self.assertIsNone(metadata)


if __name__ == "__main__":
    unittest.main()
