"""Offline first-token smoke with a byte-only synthetic K3.1 checkpoint."""

import base64
import json
from array import array

from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams


def test_synthetic_checkpoint_generation(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "kimi_k31"}))
    tokens = {"bos_token": "[BOS]", "eos_token": "[EOS]", "pad_token": "[PAD]", "unk_token": "[UNK]"}
    decoder = {
        str(index): {"content": token, "special": True, "normalized": False}
        for index, token in enumerate(tokens.values(), start=256)
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        **tokens,
        "tokenizer_class": "TikTokenTokenizer",
        "added_tokens_decoder": decoder,
        "additional_special_tokens": [],
    }))
    with (tmp_path / "tiktoken.model").open("w") as stream:
        for rank in range(256):
            encoded = base64.b64encode(bytes([rank])).decode("ascii")
            print(encoded, rank, file=stream)

    tokenizer = get_tokenizer(str(tmp_path), trust_remote_code=False)
    prompt = "hi"
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    params = SamplingParams(max_new_tokens=4, temperature=0)
    params.normalize(tokenizer)
    req = Req("synthetic", prompt, array("i", ids), params, vocab_size=len(tokenizer))
    req.tokenizer = tokenizer
    req.output_ids.extend(tokenizer.encode("!", add_special_tokens=False))
    req.update_finish_state()
    assert not req.finished()
    req.output_ids.append(tokenizer.eos_token_id)
    req.update_finish_state()
    assert req.finished()
    assert req.finished_len == 2
