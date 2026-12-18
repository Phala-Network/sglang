# SPDX-License-Identifier: Apache-2.0
"""Immutable Kimi K3.1 output adapter replicated across target TP ranks."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load

from sglang.kernels.ops.lora.dense.kimi_output import project_output
from sglang.srt.environ import envs
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_lora_variant

SITES = ("attn_out", "ffn_out")
LAYERS = 93
WIDTH = 7168
MAX_ROWS = 8192


def _read_adapter(path):
    root = Path(path)
    config = (root / "adapter_config.json").read_bytes()
    weights = (root / "adapter_model.safetensors").read_bytes()
    hashes = {
        "adapter_config.json": hashlib.sha256(config).hexdigest(),
        "adapter_model.safetensors": hashlib.sha256(weights).hexdigest(),
    }
    expected = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name in expected:
            raise ValueError("Duplicate Kimi output adapter checksum")
        expected[name] = digest
    if expected != hashes:
        raise ValueError("Kimi output adapter checksum mismatch")
    # Req appends this ID to the caller's key. NUL is reserved at admission.
    identity = "k31-output-v1:" + ":".join(hashes.values())
    return (
        "\0" + hashlib.sha256(identity.encode()).hexdigest()[:32],
        json.loads(config),
        weights,
    )


def resolve_adapter(cfg):
    if cfg.enable_streaming_session:
        raise ValueError("Kimi output adapters cannot share streaming session state")
    if len(cfg.lora_paths) != 1 or cfg.max_loras_per_batch < 2:
        raise ValueError(
            "Kimi requires one output adapter and at least two batch slots"
        )
    if (
        cfg.enable_lora_overlap_loading
        or cfg.lora_drain_wait_threshold > 0
        or cfg.enable_two_batch_overlap
        or cfg.attn_dp_size > 1
        or cfg.attn_cp_size > 1
        or cfg.pp_size > 1
        or cfg.dcp_size > 1
    ):
        raise ValueError("Kimi output adapter requires plain TP and serial forwards")
    if cfg.speculative_algorithm is not None and (
        cfg.speculative_algorithm != "DFLASH"
        or (cfg.speculative_dflash_block_size or cfg.speculative_num_draft_tokens) != 4
        or envs.SGLANG_RAGGED_VERIFY_MODE.get() != "static"
    ):
        raise ValueError("Kimi output adapter requires static DFLASH block size 4")
    ref = cfg.lora_paths[0]
    uid, config, _ = _read_adapter(ref.lora_path)
    rank = config.get("r")
    if (
        type(rank) is not int
        or not 1 <= rank <= 8
        or (cfg.max_lora_rank is not None and rank > cfg.max_lora_rank)
        or config.get("lora_alpha") != rank
        or config.get("peft_type") != "LORA"
        or config.get("task_type") != "CAUSAL_LM"
        or config.get("bias") != "none"
        or sorted(config.get("target_modules", [])) != list(SITES)
        or (cfg.lora_target_modules and set(cfg.lora_target_modules) != set(SITES))
        or any(
            config.get(k)
            for k in (
                "use_rslora",
                "use_dora",
                "rank_pattern",
                "alpha_pattern",
                "modules_to_save",
            )
        )
    ):
        raise ValueError("Invalid Kimi output adapter configuration")
    return LoRARef(
        lora_id=uid, lora_name=ref.lora_name, lora_path=ref.lora_path, pinned=True
    )


def load_factors(ref):
    uid, config, data = _read_adapter(ref.lora_path)
    if uid != ref.lora_id:
        raise ValueError("Kimi output adapter changed after registration")
    weights = load(data)
    rank = config["r"]
    factors = []
    for layer in range(LAYERS):
        for site in SITES:
            prefix = f"base_model.model.language_model.model.layers.{layer}.{site}"
            for name, shape in (("A", (rank, WIDTH)), ("B", (WIDTH, rank))):
                tensor = weights.pop(f"{prefix}.lora_{name}.weight", None)
                if (
                    tensor is None
                    or tensor.dtype != torch.bfloat16
                    or tensor.shape != shape
                ):
                    raise ValueError(
                        f"Invalid Kimi output adapter factor {prefix}.{name}"
                    )
                factors.append(tensor if name == "A" else tensor.T)
    packed = torch.stack(factors)
    if weights or not torch.isfinite(packed).all():
        raise ValueError("Unexpected or nonfinite Kimi output adapter weights")
    return packed.view(LAYERS, 2, 2, rank, WIDTH)


def row_lengths(batch, uid):
    ids = batch.lora_ids
    count = batch.batch_size
    rows = batch.input_ids.numel()
    if ids is None or len(ids) != count or any(i not in (None, uid) for i in ids):
        raise ValueError("Missing or unknown Kimi output adapter ID")
    mode = batch.forward_mode
    if mode.is_target_verify():
        spec = batch.spec_info
        if (
            spec is None
            or spec.ragged_verify_layout is not None
            or spec.draft_token_num != 4
            or spec.num_tokens_per_req != 4
        ):
            raise ValueError("Expected static DFLASH block size 4")
        lengths = [4] * count
    elif mode.is_decode():
        lengths = [1] * count
    elif mode.is_extend():
        lengths = batch.extend_seq_lens_cpu
    else:
        raise ValueError("Unsupported Kimi output adapter forward mode")
    if (
        not lengths
        or len(lengths) != count
        or min(lengths) <= 0
        or sum(lengths) != rows
        or rows > MAX_ROWS
    ):
        raise ValueError("Invalid Kimi output adapter row packing")
    return lengths


def row_mask(ids, lengths):
    mask = bytearray(MAX_ROWS)
    start = 0
    for adapter, length in zip(ids, lengths):
        if adapter is not None:
            mask[start : start + length] = b"\x01" * length
        start += length
    return mask


class OutputAdapter:
    def __init__(self, ref, device, *, enable_metrics=False):
        self.uid = ref.lora_id
        self.factors = load_factors(ref).to(device)
        self.mask = torch.zeros(MAX_ROWS, dtype=torch.uint8, device=device)
        self.active_prefix = 0
        self.replays = None
        if enable_metrics:
            from prometheus_client import Counter

            self.replays = Counter(
                "sglang:k31_output_replays_total",
                "Completed Kimi target graph replays by batch composition and graph.",
                ("batch", "variant"),
            )

    def record_replay(self, batch, variant):
        if self.replays is None:
            return
        ids = batch.lora_ids
        composition = "base"
        if self.uid in ids:
            composition = "mixed" if None in ids else "adapter"
        self.replays.labels(composition, variant).inc()

    def prepare(self, batch, *, decode_graph=False):
        active = 0
        if not batch.forward_mode.is_idle():
            lengths = row_lengths(batch, self.uid)
            if self.uid in batch.lora_ids:
                active = None if None in batch.lora_ids else batch.input_ids.numel()
        if active is not None:
            # A nolora replay never reads the mask. Keep its cached contents.
            if (decode_graph and active == 0) or active == self.active_prefix:
                return
            if active:
                self.mask[:active].fill_(1)
            self.mask[active:].zero_()
            self.active_prefix = active
            return
        host = torch.frombuffer(row_mask(batch.lora_ids, lengths), dtype=torch.uint8)
        if self.mask.is_cuda:
            host = host.pin_memory()
        self.mask.copy_(host, non_blocking=True)
        self.active_prefix = None

    def project(self, y, layer, site, *, shared=None, prefix=None) -> bool:
        """Return whether the kernel wrote y, including any MoE tail adds."""
        if get_capture_lora_variant() == "nolora" or not len(y):
            return False
        if (
            y.ndim != 2
            or y.shape[1] != WIDTH
            or y.stride(1) != 1
            or y.dtype != torch.bfloat16
            or len(y) > MAX_ROWS
        ):
            raise ValueError("Invalid Kimi output adapter activation layout")
        for operand in (shared, prefix):
            if operand is not None and (
                operand.shape != y.shape
                or operand.dtype != y.dtype
                or not operand.is_contiguous()
            ):
                raise ValueError("Invalid Kimi output adapter MoE tail layout")
        a, b = self.factors[layer, site].unbind()
        project_output(y, a, b, self.mask, shared, prefix)
        return True
