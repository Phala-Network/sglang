"""The draft's config is its own: the target's --json-model-override-args does not reach it."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.speculative_hook import _load_draft_hf_config
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

# z-lab/Qwen3.8-27B-DFlash2 at 50307d4c, trimmed to what the config parser reads.
DRAFT = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 5,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 262144,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "dflash_config": {"block_size": 8, "target_layer_ids": [1, 16, 31, 46, 61]},
}
# A Qwen3.8-shaped target: rope under text_config.
TARGET = {
    "architectures": ["Qwen3VLForConditionalGeneration"],
    "model_type": "qwen3_vl",
    "text_config": {
        **{k: DRAFT[k] for k in ("hidden_size", "num_attention_heads", "head_dim")},
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    },
}
# The target's YaRN override Qwen3.8-27B serves 1M context with.
TARGET_OVERRIDE = {
    "text_config": {
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 262144,
            "mrope_section": [11, 11, 10],
        }
    }
}


class TestDraftConfigIgnoresTargetOverrides(unittest.TestCase):
    def test_dflash_draft_keeps_its_layers(self):
        with tempfile.TemporaryDirectory() as path:
            (Path(path) / "config.json").write_text(json.dumps(DRAFT))
            cfg = SimpleNamespace(
                speculative_draft_model_path=path,
                trust_remote_code=False,
                speculative_draft_model_revision=None,
                json_model_override_args=json.dumps(TARGET_OVERRIDE),
            )
            config = _load_draft_hf_config(cfg)
        self.assertIsNone(getattr(config, "text_config", None))
        parsed = parse_dflash_draft_config(draft_hf_config=config)
        self.assertEqual(parsed.require_num_layers(), 5)
        self.assertEqual(parsed.resolve_block_size(), 8)

    def test_model_config_keeps_overrides_off_the_draft(self):
        with (
            tempfile.TemporaryDirectory() as target,
            tempfile.TemporaryDirectory() as draft,
        ):
            (Path(target) / "config.json").write_text(json.dumps(TARGET))
            (Path(draft) / "config.json").write_text(json.dumps(DRAFT))
            server_args = ServerArgs(
                model_path=target,
                speculative_algorithm="DFLASH",
                speculative_draft_model_path=draft,
                json_model_override_args=json.dumps(TARGET_OVERRIDE),
            )
            draft_config = ModelConfig.from_server_args(
                server_args, model_path=draft, is_draft_model=True
            )
            target_config = ModelConfig.from_server_args(server_args)
        self.assertEqual(draft_config.model_override_args, {})
        self.assertEqual(draft_config.hf_text_config.num_hidden_layers, 5)
        self.assertEqual(target_config.model_override_args, TARGET_OVERRIDE)
        self.assertEqual(target_config.hf_text_config.rope_parameters["factor"], 4.0)


if __name__ == "__main__":
    unittest.main()
