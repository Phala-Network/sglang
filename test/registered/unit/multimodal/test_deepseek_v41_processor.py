"""DeepSeek-V4.1 image placeholders in a tokenized prompt."""

import asyncio
import base64
import io
import logging
import threading
import traceback
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch
from PIL import Image

from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.multimodal.cache import snapshot_media
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    image_token_types,
    materialize_image_gpu,
    patchify_image,
    plan_image_grid,
    prepare_image_gpu,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.parser.deepseek_recipe_renderer import IMAGE_TOKEN, DeepSeekRecipe
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
SIZES = {"wide": (640, 320), "tall": (320, 640), "square": (560, 560)}


def _tokenizer_file():
    """The V4.1 tokenizer; only outside CI does an unreachable Hub skip the test."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


def _png(name):
    buffer = io.BytesIO()
    Image.new("RGB", SIZES[name], (10, 120, 200)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _image(name):
    return {"type": "image_url", "image_url": {"url": _png(name)}}


def _text(value):
    return {"type": "text", "text": value}


class TestDeepseekV41ImageResize(CustomTestCase):
    # The public Flash-1017 vision configuration permits these aspect ratios.
    config = SimpleNamespace(
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )

    def test_narrow_image_retains_one_pixel_of_content(self):
        for size in ((1, 50_000), (100_000, 1)):
            with self.subTest(size=size):
                image = Image.new("RGB", size, "white")
                pixels, plan, lh, lw = prepare_image_gpu(image, self.config)
                self.assertEqual(
                    min(plan["resize_h"], plan["resize_w"]),
                    1,
                    "The resize would discard the source image",
                )
                pil_patches, _, _, pil_lh, pil_lw = patchify_image(image, self.config)
                self.assertEqual((lh, lw), (pil_lh, pil_lw))
                self.assertEqual(
                    (pil_patches[:, 0] == 1).sum().item(),
                    max(plan["resize_h"], plan["resize_w"]),
                )
                # CPU and CUDA normalization can differ by one BF16 step
                # at the gray padding value.
                torch.testing.assert_close(
                    materialize_image_gpu(pixels, plan),
                    pil_patches,
                    rtol=0,
                    atol=2**-15,
                )

    def test_one_pixel_wide_image_resize_preserves_pixel_values(self):
        """Resize a varying column to detect errors hidden by constant colors."""
        rng = torch.Generator().manual_seed(2026)
        for height in (20_000, 50_000):
            with self.subTest(height=height):
                rgb = torch.randint(
                    256, (height, 1, 3), generator=rng, dtype=torch.uint8
                )
                image = Image.fromarray(rgb.numpy())
                pixels, plan, _, _ = prepare_image_gpu(image, self.config)
                expected, *_ = patchify_image(image, self.config)
                # Allow one uint8 level after interpolation and BF16 rounding.
                torch.testing.assert_close(
                    materialize_image_gpu(pixels, plan), expected, rtol=0, atol=3 / 256
                )


class TestDeepseekV41ImageProcessor(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())
        cls.image_token_id = cls.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        cls.recipe = DeepSeekRecipe.from_hf_tokenizer("dsv41", cls.tokenizer)

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(
            model_path="dummy", image_processor_backend="pil", mm_process_config={}
        )
        publish(args, role="tokenizer")
        # Vision values from the V4.1 checkpoint config.
        self.config = SimpleNamespace(
            image_token_id=self.image_token_id,
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=1024,
            vision_min_pixels=295936,
            vision_max_wh_ratio=None,
        )
        self.processor = DeepseekV41ImageProcessor(
            self.config, args, self.tokenizer, "default"
        )

    def _prompt(self, content, tools=None):
        message = {"role": "system", "content": content}
        if tools:
            message["tools"] = tools
        urls = []
        ids = self.recipe.encode(
            {
                "messages": [message, {"role": "user", "content": "hi"}],
                "thinking": False,
                "tool_choice": "auto",
            },
            image_urls=urls,
        )
        return ids, [ImageData(url=url) for url in urls]

    def _process(self, prompt, images):
        return asyncio.run(
            self.processor.process_mm_data_async(images, prompt, request_obj=None)
        )

    def _expanded(self, name):
        width, height = SIZES[name]
        llm_h, llm_w, best_height, best_width = plan_image_grid(
            width, height, self.config
        )
        return len(image_token_types(llm_h, llm_w)), best_height // 14, best_width // 14

    def test_tokenized_prompt_counts_placeholders_by_id(self):
        """Text that spells the image token is not an image placeholder: the prompt
        keeps it, and each image expands at its own placeholder in order. A
        request's images are patchified in one worker call; one call per image
        put the request behind every other request's work for each image."""
        literal = f"literal {IMAGE_TOKEN}"
        tool = {"function": {"name": "create_ticket", "parameters": {"type": "object"}}}
        for names, content, tools in (
            (["wide"], [_text("see"), _image("wide"), _text(literal)], [tool]),
            (["wide"], [_text("see"), _image("wide"), _text(literal)], None),
            (
                ["tall", "wide", "square"],
                [
                    _image("tall"),
                    _text("one"),
                    _image("wide"),
                    _text("two"),
                    _image("square"),
                    _text(f"{literal} {literal}"),
                ],
                [tool],
            ),
        ):
            with self.subTest(names=names, tools=bool(tools)):
                ids, images = self._prompt(content, tools)
                self.assertEqual(ids.count(self.image_token_id), len(names))
                with patch.object(
                    asyncio, "to_thread", wraps=asyncio.to_thread
                ) as to_thread:
                    output = self._process(ids, images)
                self.assertEqual(to_thread.call_count, 1)
                expected_ids, expected_offsets, expected_grids = [], [], []
                expanded = iter(self._expanded(name) for name in names)
                for token_id in ids:
                    if token_id != self.image_token_id:
                        expected_ids.append(token_id)
                        continue
                    count, vit_h, vit_w = next(expanded)
                    start = len(expected_ids)
                    expected_ids += [self.image_token_id] * count
                    expected_offsets.append([(start, start + count - 1)])
                    expected_grids.append({"n_vit_h": vit_h, "n_vit_w": vit_w})
                self.assertEqual(output.input_ids, expected_ids)
                self.assertEqual(
                    [item.offsets for item in output.mm_items], expected_offsets
                )
                self.assertEqual(
                    [item.model_specific_data for item in output.mm_items],
                    expected_grids,
                )
        ids, images = self._prompt([_image("wide"), _text(literal)])
        with self.assertRaisesRegex(
            ValueError, "1 image placeholders but 2 image inputs"
        ):
            self._process(ids, images * 2)

    def test_each_image_moves_to_the_device_before_the_next_is_prepared(self):
        """With features kept on the device, the worker copies each image to the
        device as soon as it is prepared. Copying them after the whole request was
        prepared held a host copy of every image at once, and ran the copies on
        the event loop."""
        live, peak, copy_threads = [0], [0], []
        prepare = self.processor.cpu_patchify

        class StagedPatches:
            def __init__(self, patches):
                self.patches = patches
                live[0] += 1

            def to(self, device):
                peak[0] = max(peak[0], live[0])
                live[0] -= 1
                copy_threads.append(threading.current_thread())
                return self.patches

        def staged_patchify(image, config):
            patches, *grid = prepare(image, config)
            return (StagedPatches(patches), *grid)

        ids, images = self._prompt([_image("tall"), _image("wide"), _image("square")])
        with (
            patch.object(self.processor, "cpu_patchify", staged_patchify),
            patch.object(
                DeepseekV41ImageProcessor,
                "keep_mm_features_on_device",
                new_callable=PropertyMock,
                return_value=True,
            ),
        ):
            output = self._process(ids, images)
        self.assertEqual(len(output.mm_items), 3)
        self.assertEqual(len(copy_threads), 3)
        self.assertEqual(peak[0], 1)
        self.assertNotIn(threading.current_thread(), copy_threads)

    def test_text_prompt_counts_placeholders_by_spelling(self):
        """A text prompt has only spellings, so each one needs an image."""
        output = self._process(f"see {IMAGE_TOKEN}", [ImageData(url=_png("wide"))])
        self.assertEqual(len(output.mm_items), 1)
        with self.assertRaisesRegex(ValueError, "2 image placeholders but 1 image"):
            self._process(
                f"see {IMAGE_TOKEN} literal {IMAGE_TOKEN}",
                [ImageData(url=_png("wide"))],
            )

    def test_text_prompt_rejects_images_without_placeholders(self):
        for placeholders in (0, 1):
            with self.subTest(placeholders=placeholders):
                prompt = "see " + IMAGE_TOKEN * placeholders
                images = [ImageData(url=_png(name)) for name in ("wide", "tall")]
                with self.assertRaisesRegex(
                    ValueError, f"{placeholders} image placeholders but 2 image inputs"
                ):
                    self._process(prompt, images)

    def test_empty_tokenized_prompt_rejects_images_before_loading(self):
        images = [ImageData(url=_png("wide"))]
        with self.assertRaisesRegex(
            ValueError, "0 image placeholders but 1 image input"
        ):
            self._process([], images)


class _StubTokenizer:
    def convert_ids_to_tokens(self, token_id):
        return IMAGE_TOKEN

    def convert_tokens_to_ids(self, token):
        return _IMAGE_ID

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


_IMAGE_ID = 7


def _screenshot(seed, size=(640, 320)):
    pixels = torch.randint(
        0, 256, (size[1], size[0], 3), generator=torch.Generator().manual_seed(seed)
    )
    buffer = io.BytesIO()
    Image.fromarray(pixels.to(torch.uint8).numpy()).save(buffer, format="PNG")
    return buffer.getvalue()


def _data_uri(payload):
    return ImageData(url="data:image/png;base64," + base64.b64encode(payload).decode())


class TestDeepseekV41PreprocessCache(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _processor(self, *, cache_mb=64, backend="pil", trust=False, **vision):
        reset_context()
        args = ServerArgs(
            model_path="dummy",
            image_processor_backend=backend,
            mm_process_config={},
            mm_preprocess_cache_size_mb=cache_mb,
            trust_mm_content_hashes=trust,
        )
        publish(args, role="tokenizer")
        vision_config = {
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": None,
        }
        config = DeepseekV41Config(
            vision_config={**vision_config, **vision}, image_token_id=_IMAGE_ID
        )
        processor = DeepseekV41ImageProcessor(config, args, _StubTokenizer(), "default")
        self.addCleanup(processor.shutdown)
        processor.patchified = []
        patchify = processor.cpu_patchify

        def counted(image, config):
            processor.patchified.append(image.size)
            return patchify(image, config)

        processor.cpu_patchify = counted
        return processor

    @staticmethod
    async def _request(processor, payloads, *, salt="tenant-a", ids=None, hashes=None):
        request = GenerateReqInput(
            input_ids=[1], cache_salt=salt, mm_content_hashes=hashes
        )
        output = await processor.process_mm_data_async(
            [_data_uri(payload) for payload in payloads],
            ids or [1] + [_IMAGE_ID, 2] * len(payloads),
            request_obj=request,
        )
        processor.finalize_cache_identities(output)
        for item in output.mm_items:
            item.set_pad_value()
        return output

    def _assert_same_output(self, output, expected):
        self.assertEqual(output.input_ids, expected.input_ids)
        self.assertEqual(len(output.mm_items), len(expected.mm_items))
        for item, reference in zip(output.mm_items, expected.mm_items):
            self.assertEqual(item.feature.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(item.feature, reference.feature))
            self.assertEqual(item.offsets, reference.offsets)
            self.assertEqual(item.model_specific_data, reference.model_specific_data)
            self.assertEqual(item.identity, reference.identity)
            self.assertEqual(item.pad_values, reference.pad_values)

    def test_cached_output_is_identical_to_uncached(self):
        """Misses and hits give the patches, offsets and identities of the uncached
        path, in prompts that place the same images differently."""
        payloads = [_screenshot(0), _screenshot(1, (320, 640)), _screenshot(2)]
        prompts = (
            (payloads, [1, 7, 7, 4, 128799, 7, 9]),
            (payloads[::-1], [7, 5, 7, 3, 3, 7]),
        )
        for backend in ("pil", "auto"):
            uncached = self._processor(cache_mb=0, backend=backend)
            expected = [
                asyncio.run(self._request(uncached, images, ids=ids))
                for images, ids in prompts
            ]
            cached = self._processor(backend=backend)
            with self.subTest(backend=cached.preprocess_backend):
                for (images, ids), reference in zip(prompts, expected):
                    output = asyncio.run(self._request(cached, images, ids=ids))
                    self._assert_same_output(output, reference)
                self.assertEqual(len(cached.patchified), len(payloads))

    def test_salts_share_neither_entries_nor_running_work(self):
        processor = self._processor()
        payload = _screenshot(0)

        async def together(*salts):
            await asyncio.gather(
                *(self._request(processor, [payload], salt=salt) for salt in salts)
            )
            return len(processor.patchified)

        self.assertEqual(asyncio.run(together("a", "a")), 1)
        self.assertEqual(asyncio.run(together("b", "c")), 3)
        self.assertEqual(asyncio.run(together("a", "b", "c")), 3)
        self.assertEqual(len(processor.mm_preprocess_cache), 3)

    def test_unsalted_requests_bypass_the_cache(self):
        processor = self._processor()
        payload = _screenshot(0)
        asyncio.run(self._request(processor, [payload]))

        async def unsalted():
            await asyncio.gather(
                *(self._request(processor, [payload], salt=salt) for salt in (None, ""))
            )

        with patch.object(
            processor, "prepare_media_artifacts", side_effect=AssertionError
        ):
            asyncio.run(unsalted())
        self.assertEqual(len(processor.patchified), 3)
        self.assertEqual(processor.mm_preprocess_cache.stats()["entries"], 1)
        self.assertEqual(processor.mm_preprocess_cache.stats()["hits"], 0)

    def test_eviction_flush_and_shutdown_free_the_patches(self):
        processor = self._processor(cache_mb=4)
        cache = processor.mm_preprocess_cache

        def cached_feature(seed):
            output = asyncio.run(self._request(processor, [_screenshot(seed)]))
            return weakref.ref(output.mm_items[0].feature)

        features = [cached_feature(seed) for seed in range(5)]
        self.assertGreater(cache.evictions, 0)
        self.assertLessEqual(cache.current_size_bytes, 4 * 1024 * 1024)
        self.assertIsNone(features[0]())
        self.assertIsNotNone(features[-1]())
        processor.clear_preprocess_cache()
        self.assertIsNone(features[-1]())
        last = cached_feature(9)
        self.assertIsNotNone(last())
        processor.shutdown()
        self.assertIsNone(last())

    def test_malformed_image_fails_without_leaking_its_identity(self):
        """The error and the logs carry no image bytes, digest, artifact key or
        salt, nothing is cached, and the next request works."""
        processor = self._processor()
        good, sentinel = _screenshot(0), b"SENTINEL-IMAGE-BYTES"
        for corrupt in (sentinel, good[:200] + sentinel):
            with self.subTest(length=len(corrupt)):
                digest = snapshot_media(corrupt).content_digest
                key = processor._artifact_key(
                    digest, _data_uri(corrupt), cache_salt="SALT-SENTINEL"
                )
                records = []
                handler = logging.Handler()
                handler.emit = lambda record: records.append(record.getMessage())
                root = logging.getLogger()
                root.addHandler(handler)
                try:
                    with self.assertRaises(ValueError) as raised:
                        asyncio.run(
                            self._request(processor, [corrupt], salt="SALT-SENTINEL")
                        )
                finally:
                    root.removeHandler(handler)
                error = raised.exception
                text = "".join(traceback.format_exception(error)) + "\n".join(records)
                for secret in (
                    sentinel.decode(),
                    base64.b64encode(corrupt).decode()[-24:],
                    digest.removeprefix("sha256:"),
                    key.removeprefix("sha256:"),
                    "SALT-SENTINEL",
                ):
                    self.assertNotIn(secret, text)
                self.assertEqual(len(processor.mm_preprocess_cache), 0)
                self.assertEqual(processor.mm_preprocess_cache.stats()["inflight"], 0)
        asyncio.run(self._request(processor, [good]))
        self.assertEqual(len(processor.mm_preprocess_cache), 1)

    def test_caller_content_hash_never_selects_an_entry(self):
        """Even with trusted hashes on, a caller that names another image's digest
        gets its own image."""
        processor = self._processor(trust=True)
        victim, own = _screenshot(0), _screenshot(1)
        asyncio.run(self._request(processor, [victim]))
        expected = asyncio.run(self._request(processor, [own]))
        processor.clear_preprocess_cache()
        asyncio.run(self._request(processor, [victim]))
        output = asyncio.run(
            self._request(
                processor, [own], hashes=[snapshot_media(victim).content_digest]
            )
        )
        self._assert_same_output(output, expected)

    def test_fingerprint_covers_backend_and_vision_settings(self):
        fingerprints = [
            self._processor(**options).processor_fingerprint
            for options in (
                {},
                {"patch_size": 16},
                {"downsample_ratio": 2},
                {"max_image_tokens": 512},
                {"min_pixels": 1000},
                {"max_wh_ratio": 4},
            )
        ]
        processor = self._processor()
        self.assertEqual(processor.processor_fingerprint, fingerprints[0])
        payload = processor.preprocess_fingerprint_payload()
        processor.preprocess_backend = "rust"
        self.assertNotEqual(processor.preprocess_fingerprint_payload(), payload)
        self.assertEqual(len(set(fingerprints)), len(fingerprints))


if __name__ == "__main__":
    unittest.main()
