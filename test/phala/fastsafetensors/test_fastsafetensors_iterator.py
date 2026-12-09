"""fastsafetensors_weights_iterator frees each file's device buffer and reads large files on every rank."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_loader import weight_utils

EVENTS = []


class _Buffer:
    def __init__(self, name):
        self.name = name
        self.key_to_rank_lidx = {f"{name}.w": 0}

    def get_tensor(self, key):
        return torch.zeros(1)

    def close(self):
        EVENTS.append(("buffer.close", self.name))


class _Loader:
    def __init__(self, pg, device, nogds):
        self.pg = pg
        self.files = []

    def add_filenames(self, rank_file_map):
        self.files = rank_file_map[0]

    def copy_files_to_device(self, borrowed_tensors=False):
        EVENTS.append(("copy", type(self.pg).__name__, self.files, borrowed_tensors))
        return _Buffer(self.files[0])

    def close(self):
        EVENTS.append(("loader.close", self.files[0]))


class _Group:
    def rank(self):
        return 0

    def size(self):
        return 1


class _World(_Group):
    def size(self):
        return 2


class TestFastsafetensorsIterator(unittest.TestCase):
    def setUp(self):
        EVENTS.clear()
        for p in (
            patch.object(weight_utils, "SafeTensorsFileLoader", _Loader),
            patch.object(weight_utils, "SingleGroup", _Group),
            patch.object(weight_utils, "tqdm", lambda it, **_: it),
            patch.object(weight_utils.torch.cuda, "current_device", lambda: 0),
            patch.object(
                weight_utils.os.path,
                "getsize",
                lambda f: 33 << 30 if f.startswith("big") else 1,
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_each_file_buffer_is_closed_before_its_loader(self):
        names = [
            k
            for k, _ in weight_utils.fastsafetensors_weights_iterator(
                ["a", "b"], enable_gds=False
            )
        ]
        self.assertEqual(names, ["a.w", "b.w"])
        self.assertEqual(
            [e for e in EVENTS if e[0] != "copy"],
            [
                ("buffer.close", "a"),
                ("loader.close", "a"),
                ("buffer.close", "b"),
                ("loader.close", "b"),
            ],
        )

    def test_a_batch_with_a_large_file_is_read_by_every_rank_alone(self):
        with (
            patch.object(
                weight_utils.torch.distributed, "is_initialized", lambda: True
            ),
            patch.object(
                weight_utils.torch.distributed, "group", SimpleNamespace(WORLD=_World())
            ),
        ):
            names = [
                k
                for k, _ in weight_utils.fastsafetensors_weights_iterator(
                    ["s0", "s1", "big", "s2"], enable_gds=False
                )
            ]
        self.assertEqual(names, ["s0.w", "big.w", "s2.w"])
        self.assertEqual(
            [e for e in EVENTS if e[0] == "copy"],
            [
                ("copy", "_World", ["s0"], False),
                ("copy", "_Group", ["big"], True),
                ("copy", "_Group", ["s2"], True),
            ],
        )


if __name__ == "__main__":
    unittest.main()
