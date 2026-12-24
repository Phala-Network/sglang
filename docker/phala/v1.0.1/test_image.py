"""Release approval regression tests."""

import unittest

from image import KIMI_GATE, TAG, check_qualification

R6 = "sglang-v1.0.1-phala-r6"


def r6_record():
    return {
        "canary_approval": {
            "tag": R6,
            "operator": "user",
            "approved_on": "2026-01-01",
            "gpu_qualification": "DeepSeek TP2 passed on a test CVM, Kimi pending",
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
            check_qualification(R6, record)

    def test_r6_record_needs_approval_gate_and_cpu_evidence(self):
        check_qualification(R6, r6_record())

        r5_plan = r6_record()
        r5_plan["canary_approval"]["deepseek"] = (
            "one replica at a time with rollback to r3"
        )
        undated = r6_record()
        del undated["canary_approval"]["approved_on"]
        for record in (r5_plan, undated):
            with self.assertRaisesRegex(ValueError, "Invalid r6 canary approval"):
                check_qualification(R6, record)

        ungated = r6_record()
        ungated["pending_kimi_gate"].pop()
        with self.assertRaisesRegex(ValueError, "Missing Kimi GPU gate"):
            check_qualification(R6, ungated)

        untested = r6_record()
        untested["cpu"]["kimi"]["passed"] = 0
        with self.assertRaisesRegex(ValueError, "Missing CPU evidence for kimi"):
            check_qualification(R6, untested)

    def test_current_release_requires_both_gpu_routes_and_operator_approval(self):
        gpu = {
            "operator_passed": True,
            "boots": 2,
            "adapter_sha256": "a" * 64,
            "base_ratio": 0.95,
            "adapter_ratio": 0.95,
        }
        check_qualification(TAG, {"gpu": gpu})
        for field, value in (
            ("base_ratio", 0.94),
            ("adapter_ratio", 0.94),
            ("boots", 1),
            ("operator_passed", False),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "GPU qualification"):
                    check_qualification(TAG, {"gpu": {**gpu, field: value}})


if __name__ == "__main__":
    unittest.main()
