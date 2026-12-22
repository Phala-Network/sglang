"""Run with TRITON_INTERPRET=1 in the K31 CPU qualification container."""

import asyncio
import hashlib
import json
import os
from array import array
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang.srt.arg_groups.lora_hook import check_lora_server_args
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.lora.kimi_k31 import OutputAdapter, load_factors, row_lengths
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_hash_str, get_storage_hash_str
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import capture_lora_variant
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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
    gen = torch.Generator().manual_seed(23)
    for layer in range(93):
        for site in config["target_modules"]:
            prefix = f"base_model.model.language_model.model.layers.{layer}.{site}"
            for name, shape in (("A", (rank, 7168)), ("B", (7168, rank))):
                weights[f"{prefix}.lora_{name}.weight"] = torch.empty(
                    shape, dtype=torch.bfloat16
                ).normal_(std=0.05, generator=gen)
    if bad_shape:
        weights[f"{prefix}.lora_B.weight"] = torch.zeros(
            rank, 7168, dtype=torch.bfloat16
        )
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
        max_device_loras=2,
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


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="requires Triton CPU interpreter"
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


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="requires Triton CPU interpreter"
)
def test_moe_tail(tmp_path):
    from sglang.srt.models.kimi_k3 import KimiK3MoE

    artifact(tmp_path)
    adapter = OutputAdapter(register(tmp_path), "cpu")
    moe = SimpleNamespace(layer_idx=92, output_adapter=adapter)
    adapter.prepare(batch(ForwardMode.TARGET_VERIFY, [adapter.uid, None], 8))
    routed = torch.ones(8, 7168, dtype=torch.bfloat16)
    shared = torch.full_like(routed, 2**-8)
    prefix = -routed
    a, b = adapter.factors[92, 1]
    a.zero_()
    a[0, 0] = 1
    b.fill_(2**-8)
    b[0, 1] = 0.25
    # Two half-ULP additions must round separately before cancellation.
    base = routed + shared
    reference = base.double() + (base.double() @ a.double().T) @ b.double()
    expected = base + prefix
    with capture_lora_variant("nolora"):
        stock = KimiK3MoE._finish_latent(moe, routed.clone(), shared, prefix)
    assert torch.equal(stock.view(torch.uint8), expected.view(torch.uint8))
    expected[:4] = reference[:4].bfloat16() + prefix[:4]
    actual = KimiK3MoE._finish_latent(moe, routed, shared, prefix)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_mask_reuse_and_padding(tmp_path):
    artifact(tmp_path)
    adapter = OutputAdapter(register(tmp_path), "cpu")
    uid = adapter.uid

    def verify(ids):
        adapter.prepare(
            batch(ForwardMode.TARGET_VERIFY, ids, 4 * len(ids)), decode_graph=True
        )

    verify([uid, uid])
    version = adapter.mask._version
    verify([None])
    verify([uid, uid])
    assert adapter.mask._version == version
    verify([None, uid])
    verify([uid])
    assert adapter.mask[:8].tolist() == [1] * 4 + [0] * 4
    adapter.prepare(batch(ForwardMode.EXTEND, [None], 8, [8]))
    assert not adapter.mask.any()
    with pytest.raises(ValueError, match="ID"):
        verify(["unknown"])


def test_read_only_hub_snapshot(tmp_path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    artifact(blobs)
    snapshot = tmp_path / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    for name in ("README.md", "LICENSE", "NOTICE"):
        (blobs / name).write_text("metadata")
    for path in blobs.iterdir():
        path.chmod(0o444)
        (snapshot / path.name).symlink_to("../../blobs/" + path.name)
    snapshot.chmod(0o555)
    try:
        ref = register(snapshot)
        assert ref.lora_id == register(blobs).lora_id
        assert load_factors(ref).shape == (93, 2, 2, 1, 7168)
    finally:
        snapshot.chmod(0o755)


def test_integrity_and_namespace(tmp_path):
    artifact(tmp_path)
    ref = register(tmp_path)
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


def test_fixed_adapter_admission_uses_device_slots():
    from sglang.srt.managers.scheduler import Scheduler

    scheduler = SimpleNamespace(
        lora_drainer=None,
        enable_lora_overlap_loading=False,
        max_device_loras=2,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(output_adapter=object())
        ),
    )
    request = SimpleNamespace(lora_id="demo")
    assert Scheduler.can_schedule_lora_req(scheduler, request, {None})
    assert not Scheduler.can_schedule_lora_req(scheduler, request, {None, "other"})


def test_invalid_routing():
    for ids in (None, [None], [None, "unknown"]):
        b = batch(ForwardMode.DECODE, [None, "demo"], 2)
        b.lora_ids = ids
        with pytest.raises(ValueError, match="ID"):
            row_lengths(b, "demo")
    for b in (
        batch(ForwardMode.EXTEND, [None, "demo"], 5, [2, 2]),
        batch(ForwardMode.TARGET_VERIFY, ["demo"], 3),
    ):
        with pytest.raises(ValueError, match="packing"):
            row_lengths(b, "demo")


def test_incompatible_options(tmp_path):
    from sglang.srt.environ import envs

    artifact(tmp_path)
    with pytest.raises(ValueError, match="serial forwards"):
        register(tmp_path, enable_two_batch_overlap=True)
    with pytest.raises(ValueError, match="streaming session"):
        register(tmp_path, enable_streaming_session=True)
    with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
        with pytest.raises(ValueError, match="static DFLASH"):
            register(tmp_path)


def test_untrusted_lora_fields():
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    for cls in (GenerateReqInput, EmbeddingReqInput):
        with pytest.raises(ValueError, match="lora_id"):
            asyncio.run(
                anext(
                    TokenizerManager.generate_request(
                        SimpleNamespace(), cls(text="a", lora_id="forged")
                    )
                )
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
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.mem_cache.events import LoRANameTable
    from sglang.srt.runtime_context import get_context
    from sglang.srt.sampling.sampling_params import SamplingParams

    artifact(tmp_path)
    ref = register(tmp_path)
    names = LoRANameTable.from_lora_refs([ref])
    manager = SimpleNamespace(enable_lora=True)
    manager.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
    )
    tokens = array("q", range(128))

    def key(extra, uid=None):
        obj = GenerateReqInput(input_ids=list(tokens), extra_key=extra)
        obj.normalize_batch_and_arguments()
        asyncio.run(TokenizerManager._validate_and_resolve_lora(manager, obj))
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


def test_internal_state_without_lora_manager(monkeypatch):
    """GET /server_info must not crash the scheduler under the output adapter."""
    from sglang.srt.managers.scheduler_components import internal_state

    monkeypatch.setattr(
        internal_state, "get_lora", lambda: SimpleNamespace(enable_lora=True)
    )
    runner = SimpleNamespace(lora_manager=None)
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    controller = internal_state.SchedulerInternalStateController(scheduler, False)

    state = {}
    controller._add_lora(state)
    assert state == {}

    ref = SimpleNamespace(lora_name="demo")
    runner.lora_manager = SimpleNamespace(lora_refs={"uid": ref})
    controller._add_lora(state)
    assert state == {"loaded_lora_ids": {"demo": "uid"}}
