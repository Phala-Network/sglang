import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prepare_models import inventory, prepare


class PrepareModelsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        self.files = {
            "base": {"processor/code.py": b"source", "weights": b"weights"},
            "unc": {"adapter": b"adapter"},
        }
        self.models = {
            key: {
                "repo_id": key,
                "revision": key + "-revision",
                "files": {
                    name: (len(data), hashlib.sha256(data).hexdigest())
                    for name, data in files.items()
                },
            }
            for key, files in self.files.items()
        }
        self.downloaded = []

    def transfer(self, repo_id, revision, name, destination):
        self.assertEqual(revision, self.models[repo_id]["revision"])
        self.assertTrue(destination.is_relative_to(self.root))
        self.downloaded.append((repo_id, name))
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[repo_id][name])
        return path

    def run_prepare(self):
        prepare(self.root, self.models, self.transfer)

    def test_release_inventory(self):
        models = inventory()
        self.assertEqual(len(models["base"]["files"]), 84)
        self.assertEqual(len(models["unc"]["files"]), 7)
        for i in range(1, 49):
            self.assertIn(f"model-{i:05}-of-00048.safetensors", models["base"]["files"])

    def test_bad_adapter_gates_publication_and_retry_reuses_verified_shards(self):
        self.files["unc"]["adapter"] = b"corrupt"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_prepare()
        self.assertFalse((self.root / "base").exists())
        self.assertFalse((self.root / "unc").exists())
        self.files["unc"]["adapter"] = b"adapter"
        self.downloaded.clear()
        self.run_prepare()
        self.assertEqual(self.downloaded, [("unc", "adapter")])
        self.assertEqual(
            (self.root / "base/processor/code.py").stat().st_mode & 0o777, 0o444
        )
        self.assertEqual((self.root / "unc").stat().st_mode & 0o777, 0o555)
        self.assertEqual((self.root / "unc/adapter").read_bytes(), b"adapter")
        self.downloaded.clear()
        self.run_prepare()
        self.assertEqual(self.downloaded, [])
        weights = self.root / "base/weights"
        weights.chmod(0o644)
        weights.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_prepare()
        self.assertEqual(self.downloaded, [])

    def test_verify_only_is_read_only_and_rejects_extra_or_missing_files(self):
        self.run_prepare()
        self.downloaded.clear()
        self.root.chmod(0o555)
        paths = [self.root, *self.root.rglob("*")]
        before = {p: p.stat().st_ctime_ns for p in paths}
        prepare(self.root, self.models, self.transfer, verify_only=True)
        self.assertEqual(before, {p: p.stat().st_ctime_ns for p in paths})
        base = self.root / "base"
        base.chmod(0o755)
        extra = base / "unlisted.py"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "unlisted model entry"):
            prepare(self.root, self.models, self.transfer, verify_only=True)
        extra.unlink()
        (base / "weights").unlink()
        with self.assertRaisesRegex(ValueError, "missing published model file"):
            prepare(self.root, self.models, self.transfer, verify_only=True)
        self.assertEqual(self.downloaded, [])

    def test_rejects_escape_in_inventory_and_links_in_staging(self):
        self.models["base"]["files"]["../escaped"] = (0, "0" * 64)
        with self.assertRaisesRegex(ValueError, "unsafe inventory path"):
            self.run_prepare()
        del self.models["base"]["files"]["../escaped"]
        stage = self.root / ".staging-base"
        stage.mkdir(exist_ok=True)
        (stage / "processor").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.run_prepare()
        (stage / "processor").unlink()
        outside = self.root / "other-file"
        outside.write_bytes(b"weights")
        (stage / "weights").hardlink_to(outside)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.run_prepare()
        self.assertEqual(self.downloaded, [])


if __name__ == "__main__":
    unittest.main()
