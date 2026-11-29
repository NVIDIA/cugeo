# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import unittest

from tools.cugeo_proj_dev.build import contract


class TestCudaBuildContract(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = contract.load()

    def test_default_architectures_cover_hopper_and_blackwell(self) -> None:
        architectures = self.contract["architectures"]
        self.assertEqual(
            ["sm_75", "sm_89", "sm_90", "sm_100"],
            architectures["default_sass"],
        )
        self.assertEqual(["compute_75"], architectures["default_ptx"])
        self.assertEqual(
            "first configured architecture", architectures["ptx_policy"]
        )
        self.assertEqual(
            "12.8", architectures["minimum_toolkit_versions"]["sm_100"]
        )

    def test_default_target_gate_preserves_older_toolkit_builds(self) -> None:
        self.assertEqual(
            ["sm_75", "sm_89", "sm_90"],
            contract.supported_default_sass((12, 7), self.contract),
        )
        self.assertEqual(
            ["sm_75", "sm_89", "sm_90", "sm_100"],
            contract.supported_default_sass((12, 8), self.contract),
        )

    def test_contract_rejects_incoherent_ptx_fallback(self) -> None:
        incoherent = copy.deepcopy(self.contract)
        incoherent["architectures"]["default_ptx"] = ["compute_100"]
        with self.assertRaisesRegex(ValueError, "PTX must match"):
            contract.validate(incoherent)

    def test_contract_rejects_unusable_compiler_flags(self) -> None:
        for flags in (None, [], "-O3", [None], [""], ["-O3\n--use_fast_math"]):
            with self.subTest(flags=flags):
                invalid = copy.deepcopy(self.contract)
                invalid["compiler"]["flags"] = flags
                with self.assertRaises(ValueError):
                    contract.validate(invalid)

    def test_contract_rejects_missing_target_minimum(self) -> None:
        missing_minimum = copy.deepcopy(self.contract)
        del missing_minimum["architectures"]["minimum_toolkit_versions"]["sm_100"]
        with self.assertRaisesRegex(ValueError, "one minimum toolkit version"):
            contract.validate(missing_minimum)


if __name__ == "__main__":
    unittest.main()
