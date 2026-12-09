"""Load Kimi-K3.1's tokenizer and processor from SGLang's pinned copies.

The checkpoint ships Python tokenizer/processor modules beside its weights. The
reviewed copies live in ``sglang.srt.multimodal.kimi_k31_hf``; checkpoint
directories supply JSON and BPE data only, never executable modules, whatever
``trust_remote_code`` says.
"""

from transformers import PretrainedConfig


def is_kimi_k31_checkpoint(model, revision=None, **kwargs):
    try:
        # PretrainedConfig only reads metadata, including for an uncached Hub
        # revision; unlike AutoConfig it never dispatches through auto_map.
        config, _ = PretrainedConfig.get_config_dict(model, revision=revision, **kwargs)
        return config.get("model_type") == "kimi_k31"
    except (OSError, ValueError):
        return False


def load_kimi_k31_tokenizer(model, *args, revision=None, **kwargs):
    from sglang.srt.multimodal.kimi_k31_hf.tokenization_kimi import TikTokenTokenizer

    # A concrete class loads JSON/BPE data without consulting AutoTokenizer's
    # auto_map, even if its caller trusts remote code.
    return TikTokenTokenizer.from_pretrained(model, *args, revision=revision, **kwargs)


def load_kimi_k31_processor(model, *args, revision=None, **kwargs):
    from sglang.srt.multimodal.kimi_k31_hf.kimi_k3_processor import KimiK3Processor
    from sglang.srt.multimodal.kimi_k31_hf.kimi_k3_vision_processing import (
        KimiK3VisionProcessor,
    )

    # Construct concrete components: ProcessorMixin.from_pretrained would call
    # the checkpoint's AutoTokenizer/AutoImageProcessor maps again.
    tokenizer = load_kimi_k31_tokenizer(model, *args, revision=revision, **kwargs)
    image_processor = KimiK3VisionProcessor.from_pretrained(
        model, revision=revision, **kwargs
    )
    return KimiK3Processor(image_processor=image_processor, tokenizer=tokenizer)
