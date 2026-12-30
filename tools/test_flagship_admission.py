#!/usr/bin/env python3
import tempfile
import unittest
from pathlib import Path

from flagship_ab import binary_config, validate_admission


def admission():
    return {
        "passed": True,
        "ac_connected": True,
        "tuned_pinned": True,
        "sustained_watts": 88.0,
        "triad_gb_s": 350.0,
        "sw_power_cap_asserted": False,
        "clocks_event_reasons_clear": True,
    }


def sample(reason="0x0000000000000004", power=88.0, sm=2760, mem=12001):
    return {
        "clocks_event_reasons": reason,
        "power_draw_w": power,
        "sm_clock_mhz": sm,
        "memory_clock_mhz": mem,
    }


class AdmissionTest(unittest.TestCase):
    def test_clear_admission(self):
        value = admission()
        self.assertTrue(validate_admission(value)["admitted"])

    def test_sw_power_cap_requires_exception(self):
        value = admission()
        value["sw_power_cap_asserted"] = True
        with self.assertRaisesRegex(ValueError, "sw_power_cap"):
            validate_admission(value)

    def test_bounded_high_power_exception(self):
        value = admission()
        value.update(
            {
                "sw_power_cap_asserted": True,
                "sw_power_cap_exception": "meas-b-high-power-v1",
                "load_samples": [sample(), sample(sm=2750), sample(sm=2780)],
            }
        )
        self.assertTrue(validate_admission(value)["admitted"])
        self.assertTrue(value["sw_power_cap_asserted"])

    def test_exception_rejects_unhealthy_samples(self):
        mutations = (
            {"power": 79.99},
            {"sm": 2749},
            {"sm": 2781},
            {"mem": 12000},
            {"reason": "0x0000000000000008"},
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                value = admission()
                value.update(
                    {
                        "sw_power_cap_asserted": True,
                        "sw_power_cap_exception": "meas-b-high-power-v1",
                        "load_samples": [sample(), sample(**mutation)],
                    }
                )
                with self.assertRaisesRegex(ValueError, "sw_power_cap"):
                    validate_admission(value)


class BinaryConfigTest(unittest.TestCase):
    def test_source_patch_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "cwen"
            patch = root / "baseline.patch"
            binary.write_bytes(b"binary")
            patch.write_bytes(b"patch")
            result = binary_config(binary, "429ba17", patch)
            self.assertEqual(result["source_patch"], str(patch))
            self.assertEqual(len(result["source_patch_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
