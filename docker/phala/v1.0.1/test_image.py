"""Release approval regression tests."""

import unittest

from image import KIMI_GATE, TAG, check_qualification


def r6_record():
    return {
        "canary_approval": {
            "tag": TAG,
            "operator": "user",
            "approved_on": "2026-01-01",
            "gpu_qualification": "DeepSeek TP2 and the Kimi and GLM graph tests passed on test CVMs, Kimi gate pending",
            "deepseek": "one replica at a time with rollback to r5",
            "kimi": "not approved, no traffic before the GPU gate passes",
        },
        "pending_kimi_gate": list(KIMI_GATE),
        "cpu": {"deepseek": {"passed": 1}, "kimi": {"passed": 1}},
    }


class ReleaseApprovalTest(unittest.TestCase):
    def test_legacy_gpu_record_cannot_replace_r6_approval(self):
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
        with self.assertRaisesRegex(ValueError, "Invalid r6 canary approval"):
            check_qualification(TAG, record)

    def test_r6_record_needs_approval_gate_and_cpu_evidence(self):
        check_qualification(TAG, r6_record())

        r5_plan = r6_record()
        r5_plan["canary_approval"]["deepseek"] = (
            "one replica at a time with rollback to r3"
        )
        undated = r6_record()
        del undated["canary_approval"]["approved_on"]
        for record in (r5_plan, undated):
            with self.assertRaisesRegex(ValueError, "Invalid r6 canary approval"):
                check_qualification(TAG, record)

        ungated = r6_record()
        ungated["pending_kimi_gate"].pop()
        with self.assertRaisesRegex(ValueError, "Missing Kimi GPU gate"):
            check_qualification(TAG, ungated)

        untested = r6_record()
        untested["cpu"]["kimi"]["passed"] = 0
        with self.assertRaisesRegex(ValueError, "Missing CPU evidence for kimi"):
            check_qualification(TAG, untested)


if __name__ == "__main__":
    unittest.main()
