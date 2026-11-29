# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand existing mixed suites with explicit backend and extension skips."""

import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))
from python_tests.product_origin import assert_raster_python_origin
from cugeo.raster.io import sentinel2

assert_raster_python_origin()
assert Path(sentinel2.__file__).resolve().is_relative_to(Path(os.environ["CUGEO_RASTER_EXTENSION_PREFIX"]).resolve())

loader = unittest.TestLoader()


class Results(unittest.TextTestResult):
    successful = []

    def addSuccess(self, test):
        self.successful.append(test.id())
        super().addSuccess(test)


suite = unittest.TestSuite([loader.loadTestsFromName("python_tests.test_jpeg2000_prepared_pool_gpu"), loader.loadTestsFromName("python_tests.test_array_contract_gpu")])
result = unittest.TextTestRunner(verbosity=2, resultclass=Results).run(suite)
assert result.wasSuccessful()
for module in ("test_jpeg2000_prepared_pool_gpu", "test_array_contract_gpu"):
    assert any(module in name for name in result.successful), f"no executed {module} cases"
print(json.dumps({"tests_run": result.testsRun, "successful": result.successful,
                  "skipped": [(str(case), reason) for case, reason in result.skipped]}))
