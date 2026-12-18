"""Run with TRITON_INTERPRET=1 in the K31 CPU qualification container."""

import asyncio
import hashlib
import json
from array import array
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang.srt.arg_groups.lora_hook import check_lora_server_args
from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.lora.kimi_k31 import OutputAdapter, load_factors, row_mask
from sglang.srt.lora.lora_registry import LoRARegistry
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_hash_str, get_storage_hash_str
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import capture_lora_variant
from sglang.srt.server_args import ServerArgs


def artifact(root, rank=1, bad_shape=False):
    config = dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=rank,
        bias="none",
        target_modules=["attn_out", "ffn_out"],
    )
    (root / "adapter_config.json").write_text(json.dumps(config))
    weights = {}
    for layer in range(93):
        for site in config["target_modules"]:
            prefix = f"base_model.model.language_model.model.layers.{layer}.{site}"
            weights[prefix + ".lora_A.weight"] = torch.zeros(
                rank, 7168, dtype=torch.bfloat16
            )
            weights[prefix + ".lora_B.weight"] = torch.zeros(
                7168, rank, dtype=torch.bfloat16
            )
    if bad_shape:
        weights[prefix + ".lora_B.weight"] = weights[
            prefix + ".lora_B.weight"
        ].T.contiguous()
    else:
        gen = torch.Generator().manual_seed(23)
        for suffix in ("A", "B"):
            weights[prefix + f".lora_{suffix}.weight"].normal_(std=0.05, generator=gen)
    save_file(weights, root / "adapter_model.safetensors")
    with (root / "SHA256SUMS").open("w") as out:
        for path in root.glob("adapter_*"):
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, file=out)
    return weights


def register(root, **opts):
    args = ServerArgs(
        model_path="dummy",
        enable_lora=True,
        lora_paths=[f"demo={root}"],
        max_loras_per_batch=2,
        speculative_algorithm="DFLASH",
        speculative_dflash_block_size=4,
        **opts,
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
    )
    check_lora_server_args(args)
    return resolving_view(args).lora_paths[0]


def batch(mode, ids, rows, lengths=None):
    return SimpleNamespace(
        forward_mode=mode,
        lora_ids=ids,
        batch_size=len(ids),
        input_ids=torch.empty(rows),
        extend_seq_lens_cpu=lengths,
        spec_info=SimpleNamespace(
            draft_token_num=4, num_tokens_per_req=4, ragged_verify_layout=None
        ),
    )


@pytest.mark.parametrize("rank", [1, 8])
def test_projection_and_replay_mask(tmp_path, rank):
    weights = artifact(tmp_path, rank)
    adapter = OutputAdapter(register(tmp_path), "cpu")
    uid = adapter.uid
    adapter.prepare(batch(ForwardMode.TARGET_VERIFY, [uid, None, uid], 12))
    assert adapter.mask[:12].tolist() == [1] * 4 + [0] * 4 + [1] * 4
    adapter.prepare(batch(ForwardMode.EXTEND, [None, uid, None], 5, [1, 3, 1]))
    assert adapter.mask[:12].tolist() == [0, 1, 1, 1] + [0] * 8
    y = torch.randn(
        8, 7168, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(97)
    )
    y[0, 0] = -0.0
    y[4, 0] = float("nan")
    before = y.clone()
    with capture_lora_variant("nolora"):
        adapter.project(y, 92, 1)
    assert torch.equal(y.view(torch.uint8), before.view(torch.uint8))
    adapter.project(y, 92, 1)
    inactive = adapter.mask[:8] == 0
    assert torch.equal(
        y[inactive].view(torch.uint8), before[inactive].view(torch.uint8)
    )
    prefix = "base_model.model.language_model.model.layers.92.ffn_out"
    a, b = [weights[prefix + f".lora_{s}.weight"].double() for s in ("A", "B")]
    x = before[1:4].double()
    # Triton's CPU interpreter truncates BF16 stores. Allow one BF16 ULP
    # plus FP32 reduction error near zero, comparing directly against FP64.
    torch.testing.assert_close(
        y[1:4].double(),
        x + (x @ a.T) @ b.T,
        rtol=torch.finfo(y.dtype).eps,
        atol=0.00002,
    )
    adapter.prepare(batch(ForwardMode.DECODE, [None, uid], 2))
    assert adapter.mask[:12].tolist() == [0, 1] + [0] * 10


def test_integrity_and_namespace(tmp_path):
    artifact(tmp_path)
    ref = register(tmp_path)
    registry = LoRARegistry([ref])
    assert asyncio.run(registry.acquire("demo")) == ref.lora_id
    asyncio.run(registry.release(ref.lora_id))
    assert register(tmp_path).lora_id == ref.lora_id
    with pytest.raises(ValueError):
        register(tmp_path, enable_two_batch_overlap=True)
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        register(tmp_path)
    artifact(tmp_path, bad_shape=True)
    replacement = register(tmp_path)
    with pytest.raises(ValueError, match="changed"):
        load_factors(ref)
    with pytest.raises(ValueError, match="factor"):
        load_factors(replacement)
    keys = [
        RadixKey(array("q", range(128)), extra_key=k)
        for k in (None, ref.lora_id, replacement.lora_id)
    ]
    assert len({key.child_key(64) for key in keys}) == 3
    pages = [get_storage_hash_str(key, page_size=64) for key in keys]
    assert pages[0] == get_hash_str(keys[0], page_size=64)
    assert all(len(set(column)) == 3 for column in zip(*pages))


def test_invalid_routing():
    for ids in (None, [None], [None, "unknown"]):
        b = batch(ForwardMode.DECODE, [None, "demo"], 2)
        b.lora_ids = ids
        with pytest.raises(ValueError, match="ID"):
            row_mask(b, "demo")
    for b in (
        batch(ForwardMode.EXTEND, [None, "demo"], 5, [2, 2]),
        batch(ForwardMode.TARGET_VERIFY, ["demo"], 3),
    ):
        with pytest.raises(ValueError, match="packing"):
            row_mask(b, "demo")


def test_streaming_session_incompatible(tmp_path):
    artifact(tmp_path)
    with pytest.raises(ValueError, match="streaming session"):
        register(tmp_path, enable_streaming_session=True)


def test_untrusted_lora_fields():
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    manager = TokenizerManager.__new__(TokenizerManager)
    for cls in (GenerateReqInput, EmbeddingReqInput):
        with pytest.raises(ValueError, match="lora_id"):
            asyncio.run(
                anext(manager.generate_request(cls(text="a", lora_id="forged")))
            )
        for options in (
            dict(text=["a", "b"], lora_path=["demo"]),
            dict(text="a", lora_path=["demo", None]),
            dict(text="a", lora_path=[]),
        ):
            with pytest.raises(ValueError, match="lora_"):
                cls(**options).normalize_batch_and_arguments()
        single = cls(text="a", lora_path=["demo"])
        single.normalize_batch_and_arguments()
        assert single.lora_path == "demo"
    batch = GenerateReqInput(
        text=["a", "b"], lora_path=[None, "demo"], sampling_params={"n": 2}
    )
    batch.normalize_batch_and_arguments()
    assert batch.lora_path == [None, "demo"] * 2


def test_base_cannot_forge_adapter_namespace(tmp_path):
    from sglang.srt.managers.io_struct import GenerateReqInput
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.events import LoRANameTable
    from sglang.srt.runtime_context import get_context
    from sglang.srt.sampling.sampling_params import SamplingParams

    artifact(tmp_path)
    ref = register(tmp_path)
    names = LoRANameTable.from_lora_refs([ref])
    tokens = array("q", range(128))

    def key(extra, uid=None):
        obj = GenerateReqInput(input_ids=list(tokens), extra_key=extra)
        obj.normalize_batch_and_arguments()
        req = Req(
            "r", "", tokens, SamplingParams(), lora_id=uid, extra_key=obj.extra_key
        )
        return RadixKey(tokens, extra_key=req.extra_key)

    with get_context().override_server_args():
        for tenant in ("", "tenant"):
            legacy = tenant + ref.lora_id[-32:]
            base = key(legacy)
            adapted = key(tenant, ref.lora_id)
            assert base.extra_key == legacy
            assert base.child_key(64) != adapted.child_key(64)
            assert get_storage_hash_str(base, page_size=64) != get_storage_hash_str(
                adapted, page_size=64
            )
            assert names.get(adapted.extra_key) == "demo"
            assert names.get(base.extra_key) is None
            with pytest.raises(ValueError, match="extra_key"):
                key(adapted.extra_key)
