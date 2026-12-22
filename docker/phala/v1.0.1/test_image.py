"""Release approval regression tests."""

import unittest

from image import check_qualification


class ReleaseApprovalTest(unittest.TestCase):
    def test_legacy_gpu_record_cannot_replace_r2_approval(self):
        record = {
            "gpu": {
                "operator_passed": True,
                "boots": 2,
                "adapter_sha256": "a" * 64,
                "base_ratio": 1.0,
                "adapter_ratio": 1.0,
            }
        }
        check_qualification("sglang-v1.0.0-phala-r13", record)
        with self.assertRaisesRegex(ValueError, "Invalid unified r2 canary approval"):
            check_qualification("sglang-v1.0.1-phala-r2", record)


if __name__ == "__main__":
    unittest.main()
