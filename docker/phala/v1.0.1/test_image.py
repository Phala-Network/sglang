"""Release approval regression tests."""

import unittest

from image import KIMI_GATE, TAG, check_qualification


def r5_record():
    return {
        "canary_approval": {
            "tag": TAG,
            "operator": "user",
            "approved_on": "2026-01-01",
            "gpu_qualification": "DeepSeek TP2 passed on a drained replica, Kimi pending",
            "deepseek": "one replica at a time with rollback to r3",
            "kimi": "not approved, no traffic before the GPU gate passes",
        },
        "pending_kimi_gate": list(KIMI_GATE),
        "cpu": {"deepseek": {"passed": 1}, "kimi": {"passed": 1}},
    }


class ReleaseApprovalTest(unittest.TestCase):
    def test_legacy_gpu_record_cannot_replace_r5_approval(self):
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
        with self.assertRaisesRegex(ValueError, "Invalid r5 canary approval"):
            check_qualification(TAG, record)

    def test_r5_record_needs_approval_gate_and_cpu_evidence(self):
        check_qualification(TAG, r5_record())

        r4_plan = r5_record()
        r4_plan["canary_approval"]["deepseek"] = "not approved"
        undated = r5_record()
        del undated["canary_approval"]["approved_on"]
        for record in (r4_plan, undated):
            with self.assertRaisesRegex(ValueError, "Invalid r5 canary approval"):
                check_qualification(TAG, record)

        ungated = r5_record()
        ungated["pending_kimi_gate"].pop()
        with self.assertRaisesRegex(ValueError, "Missing Kimi GPU gate"):
            check_qualification(TAG, ungated)

        untested = r5_record()
        untested["cpu"]["kimi"]["passed"] = 0
        with self.assertRaisesRegex(ValueError, "Missing CPU evidence for kimi"):
            check_qualification(TAG, untested)


if __name__ == "__main__":
    unittest.main()
