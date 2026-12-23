"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
import logging
from functools import partial
from typing import Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    image_token_types,
    num_image_tokens,
    patchify_image,
    patchify_image_rust,
    prepare_image_gpu,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_mm
from sglang.srt.rust_extensions import load_rust_extension

logger = logging.getLogger(__name__)


class DeepseekV41ImageArtifact(msgspec.Struct, frozen=True):
    """One image's prompt-independent CPU preprocessing output.

    Requests share ``feature``, bf16 ``[n_vit_h * n_vit_w, 3, p, p]``, so nothing
    may write to it. ``feature_hash`` is the item identity the scheduler would
    compute from the patches, so a request keys the KV and embedding caches the
    same with the preprocess cache on or off.
    """

    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int

    @property
    def has_feature(self) -> bool:
        return True

    def cache_value(self) -> "DeepseekV41ImageArtifact":
        return self

    def cache_size_items(self) -> tuple:
        return (self.content_digest, self.artifact_key, self.feature)


class DeepseekV41ImageProcessor(MediaArtifactCacheMixin, BaseMultimodalProcessor):
    models = [DeepseekV4ForCausalLM]
    preserve_processor_input_ids = True
    prefer_tokenized_input = True
    gpu_image_decode = False
    artifact_modality = Modality.IMAGE

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        self.preprocess_backend = "cpu"
        self.cpu_patchify = patchify_image
        backend = get_mm().image_processor_backend
        if backend == "pil":
            self.preprocess_backend = "cpu"
        elif envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get():
            self.preprocess_backend = "gpu"
        elif backend == "auto":
            # Resolved before super().__init__(), which fingerprints the backend;
            # a load failure falls back to PIL, later image errors do not.
            try:
                extension = load_rust_extension(
                    "sglang.srt.rust_extensions._multimodal"
                )
                resize_patchify = extension.dsv41.resize_patchify
            except (ImportError, OSError, RuntimeError, AttributeError) as error:
                logger.warning(
                    "V4.1 Rust image processor unavailable; using PIL: %s", error
                )
            else:
                self.preprocess_backend = "rust"
                self.cpu_patchify = partial(
                    patchify_image_rust, resize_patchify=resize_patchify
                )
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.image_token_id = hf_config.image_token_id
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.convert_ids_to_tokens(self.image_token_id),
            image_token_id=self.image_token_id,
        ).build(_processor)

    def preprocess_fingerprint_payload(self):
        payload = super().preprocess_fingerprint_payload()
        payload["dsv41_preprocess_backend"] = self.preprocess_backend
        return payload

    def _cache_salt(self, image_data, request_obj) -> Optional[str]:
        """The salt to cache this request's images under; None bypasses the cache.

        An unsalted request has no tenant to scope an entry or a shared
        computation to, so it neither retains nor joins one.
        """
        if (
            not image_data
            or not self.mm_preprocess_cache.enabled
            or self.preprocess_backend == "gpu"
            or self.keep_mm_features_on_device
            or not isinstance(request_obj, GenerateReqInput)
            or any(self._is_preprocessed_input(image) for image in image_data)
        ):
            return None
        return request_obj.cache_salt or None

    def _image_item(self, feature, metadata, start, count) -> MultimodalDataItem:
        return MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=feature,
            offsets=[(start, start + count - 1)],
            model_specific_data=metadata,
        )

    def prepare_artifact_batch(
        self, entries: list[MediaArtifactInput]
    ) -> list[DeepseekV41ImageArtifact]:
        return [self._prepare_artifact(entry) for entry in entries]

    def _prepare_artifact(self, entry: MediaArtifactInput) -> DeepseekV41ImageArtifact:
        patches, h, w, lh, lw = self.cpu_patchify(entry.media, self.hf_config)
        item = self._image_item(patches, {"n_vit_h": h, "n_vit_w": w}, 0, 1)
        item.bind_processor_fingerprint(self.processor_fingerprint)
        item.set_pad_value()
        return DeepseekV41ImageArtifact(
            content_digest=entry.content_digest,
            artifact_key=entry.artifact_key,
            feature_hash=int.from_bytes(item.identity, "big"),
            feature=patches,
            n_vit_h=h,
            n_vit_w=w,
            n_llm_h=lh,
            n_llm_w=lw,
        )

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        return await asyncio.to_thread(self.prepare_artifact_batch, entries)

    async def _process_cached_images(self, ids, image_data, cache_salt):
        self.validate_mm_data(image_data)
        # Caller content hashes are not passed on: this path always hashes the media.
        artifacts = iter(
            await self.prepare_media_artifacts(image_data, cache_salt=cache_salt)
        )
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            artifact = next(artifacts)
            count = num_image_tokens(artifact.n_llm_h, artifact.n_llm_w)
            item = self._image_item(
                artifact.feature,
                {"n_vit_h": artifact.n_vit_h, "n_vit_w": artifact.n_vit_w},
                len(tokens),
                count,
            )
            # Bound before the identity, which already covers the fingerprint.
            item.bind_processor_fingerprint(self.processor_fingerprint)
            item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
            tokens.extend([self.image_token_id] * count)
            items.append(item)
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )

    def _patchify_images(self, images: list) -> list:
        return [self._patchify_image(image) for image in images]

    def _patchify_image(self, image):
        plan = None
        if self.preprocess_backend == "gpu":
            patches, plan, lh, lw = prepare_image_gpu(image, self.hf_config)
            h = plan["height"] // plan["patch_size"]
            w = plan["width"] // plan["patch_size"]
        else:
            patches, h, w, lh, lw = self.cpu_patchify(image, self.hf_config)
        if self.keep_mm_features_on_device:
            # Before the next image is prepared, so one host copy is live at a time.
            patches = patches.to(torch.device("cuda", self.server_args.base_gpu_id))
        return patches, plan, h, w, lh, lw

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        is_tokenized = isinstance(input_text, list)
        ids = input_text if is_tokenized else self._processor.encode(input_text)
        # Count request images before the legacy loader can drop unmatched ones.
        # For tokenized prompts, the IDs distinguish placeholders from literal text.
        num_placeholders = ids.count(self.image_token_id)
        num_images = len(image_data or [])
        if num_placeholders != num_images:
            raise ValueError(
                f"Prompt has {num_placeholders} image placeholders "
                f"but {num_images} image inputs were provided"
            )
        cache_salt = self._cache_salt(image_data, request_obj)
        if cache_salt is not None:
            return await self._process_cached_images(ids, image_data, cache_salt)
        if is_tokenized:
            self.validate_mm_data(image_data)
            base = await self.fast_load_mm_data(
                input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                input_ids=ids,
            )
        else:
            base = await self.load_mm_data(
                input_text, image_data=image_data, multimodal_tokens=self.mm_tokens
            )
        if num_placeholders != len(base.images):
            raise ValueError("Image placeholders and images must match")
        # One worker call per request; each await resumes after every ready request.
        patchified = iter(
            await asyncio.to_thread(self._patchify_images, base.images)
            if base.images
            else []
        )
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            patches, plan, h, w, lh, lw = next(patchified)
            metadata = {"n_vit_h": h, "n_vit_w": w}
            if plan is not None:
                metadata[GPU_PLAN_KEY] = plan
            count = len(image_token_types(lh, lw))
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            items.append(self._image_item(patches, metadata, start, count))
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )
