# SPDX-License-Identifier: Apache-2.0
"""Run against both the maintenance baseline and the candidate image."""

import asyncio
from array import array
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest

from sglang.srt.arg_groups.lora_hook import check_lora_server_args
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.lora.lora_registry import LoRARegistry
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req import Req
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.events import LoRANameTable
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "arch",
    [
        "DeepseekV4ForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Gemma4ForConditionalGeneration",
    ],
)
def test_native_request_keys(arch):
    args = ServerArgs(model_path="dummy", enable_lora=True, lora_paths=["demo=/demo"])
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch])
    )
    check_lora_server_args(args)
    refs = resolving_view(args).lora_paths
    uid = uuid5(NAMESPACE_URL, "demo\0/demo").hex
    assert refs[0].lora_id == uid
    names = LoRANameTable.from_lora_refs(refs)

    class RequestManager:
        _resolve_lora_path = TokenizerManager._resolve_lora_path
        _validate_and_resolve_lora = TokenizerManager._validate_and_resolve_lora

    manager = RequestManager()
    manager.model_config = args._model_config
    manager.lora_registry = LoRARegistry(refs)
    tokens = array("q", range(8))
    with get_context().override_server_args():
        for enabled in (False, True):
            manager.enable_lora = enabled
            obj = GenerateReqInput(
                text=["a", "b", "c"],
                extra_key=["", "tenant", "tenant\0"],
                lora_path=[None, None, "demo"] if enabled else None,
            )
            obj.normalize_batch_and_arguments()
            asyncio.run(manager._validate_and_resolve_lora(obj))
            for i, tenant in enumerate((None, "tenant", "tenant\0")):
                item = obj[i]
                adapted = enabled and i == 2
                assert item.lora_id == (uid if adapted else None)
                req = Req(
                    "r",
                    "",
                    tokens,
                    SamplingParams(),
                    extra_key=item.extra_key,
                    lora_id=item.lora_id,
                )
                key = RadixKey(tokens, extra_key=req.extra_key)
                expected = tenant + uid if adapted else tenant
                assert key.extra_key == expected
                assert key.child_key() == ((expected, 0) if expected else 0)
                assert names.get(req.extra_key) == ("demo" if adapted else None)
            if enabled:
                asyncio.run(manager.lora_registry.release(obj.lora_id))
