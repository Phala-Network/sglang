"""An OSError with an errno while Pillow decodes is a server fault; malformed
payloads stay client errors."""

import errno
import io
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor


class _StubProcessor(BaseMultimodalProcessor):
    gpu_image_decode = False


def _jpeg() -> bytes:
    pixels = bytes((index * 37) % 256 for index in range(128 * 128 * 3))
    buf = io.BytesIO()
    Image.frombytes("RGB", (128, 128), pixels).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestImageDecodeOsFault(unittest.TestCase):
    def test_system_oserror_on_load_is_a_server_error(self):
        image = MagicMock(mode="RGB")
        image.load.side_effect = OSError(errno.EMFILE, "too many open files")
        with patch("sglang.srt.multimodal.media_io.Image.open", return_value=image):
            with self.assertRaises(RuntimeError):
                _StubProcessor._load_single_item(b"not-a-jpeg", Modality.IMAGE)

    def test_system_oserror_on_open_is_a_server_error(self):
        with patch(
            "sglang.srt.multimodal.media_io.Image.open",
            side_effect=OSError(errno.ENOMEM, "cannot allocate memory"),
        ):
            with self.assertRaises(RuntimeError):
                _StubProcessor._load_single_item(b"not-a-jpeg", Modality.IMAGE)

    def test_truncated_jpeg_is_a_client_error(self):
        jpeg = _jpeg()
        with self.assertRaises(ValueError):
            _StubProcessor._load_single_item(jpeg[: len(jpeg) // 2], Modality.IMAGE)


if __name__ == "__main__":
    unittest.main()
