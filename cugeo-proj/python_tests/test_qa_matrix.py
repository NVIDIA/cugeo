# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import pathlib
import unittest

from tools import qa_matrix
from tools.cugeo_proj_dev.qa.matrix import inventory_contracts


ROOT = pathlib.Path(__file__).resolve().parent.parent


def _registry() -> dict[str, object]:
    return json.loads((ROOT / "registry/operations.json").read_text())


class QaMatrixTests(unittest.TestCase):
    def test_repository_passes_implementation_gate(self) -> None:
        results = qa_matrix.run_checks(_registry(), ROOT, "implementation")
        errors = [error for result in results for error in result.errors]
        self.assertEqual([], errors)

    def test_inventory_rejects_duplicate_family(self) -> None:
        registry = _registry()
        registry["operations"].append(copy.deepcopy(registry["operations"][0]))
        result = inventory_contracts.check_inventory(registry)
        self.assertIn("duplicate families", "; ".join(result.errors))

    def test_contracts_reject_missing_profile_identifier(self) -> None:
        registry = _registry()
        registry["operations"][0]["profiles"][0]["id"] = ""
        result = inventory_contracts.check_contracts(registry)
        self.assertIn("missing non-empty id", "; ".join(result.errors))

    def test_inventory_rejects_malformed_coordinate_contract(self) -> None:
        registry = _registry()
        registry["coordinate_operations"][0]["profiles"][0]["directions"] = []
        result = inventory_contracts.check_inventory(registry)
        self.assertTrue(result.errors)


if __name__ == "__main__":
    unittest.main()
