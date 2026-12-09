import fnmatch
import json
import os
import tempfile
import unittest

from sglang.srt.models.deepseek_v4_dspark import _shards_glob


class TestShardsGlob(unittest.TestCase):
    def _dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def _index(self, weight_map):
        path = self._dir()
        with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": weight_map}, f)
        return path

    def test_matches_only_mtp_shards(self):
        shard = "model-{:05d}-of-00046.safetensors".format
        weight_map = {f"layers.{i}.w": shard(i + 1) for i in range(43)}
        weight_map |= {f"mtp.{i}.w": shard(44 + i) for i in range(3)}
        pattern = _shards_glob(self._index(weight_map), "mtp.")
        matched = {f for f in set(weight_map.values()) if fnmatch.fnmatch(f, pattern)}
        self.assertTrue({shard(44), shard(45), shard(46)} <= matched)
        self.assertNotIn(shard(1), matched)
        self.assertNotIn(shard(43), matched)

    def test_falls_back_to_none(self):
        self.assertIsNone(_shards_glob(self._dir(), "mtp."))
        self.assertIsNone(_shards_glob(self._index({"layers.0.w": "a.st"}), "mtp."))
        self.assertIsNone(
            _shards_glob(self._index({"mtp.0.w": "a.st", "mtp.1.w": "bb.st"}), "mtp.")
        )


if __name__ == "__main__":
    unittest.main()
