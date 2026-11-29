# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier fresh-kernel execution of the pilot and second-batch workflow notebooks; GPU admission required.

Each notebook runs in a new python3 kernel started in its own directory, as
`jupyter execute` and Jupyter servers start it. A failing cell, a stored
output, a stage outcome outside PILOT_EXPECTED or a missing case, form or run
of the notebook's workflow fails the test.
"""

import json
from pathlib import Path
import unittest

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

TUTORIALS = Path(__file__).resolve().parents[1] / "docs/site/tutorials"
NOTEBOOKS = {"parcel": "parcel-zoning", "site": "site-suitability",
             "network": "network-service-area", "transit": "transit-service-gaps",
             "flood": "flood-exposure", "insurance": "insurance-flood",
             "vegetation": "vegetation-corridor", "corridor": "corridor-flood-priority",
             "habitat": "habitat-corridor-compliance", "retail": "retail-trade-area-screening",
             "redevelopment": "redevelopment-screening", "emergency": "emergency-response-catchments",
             "zip": "zip-stop-counts", "taxi": "taxi-reverse-geocoding"}


def _execute(notebook, directory):
    """Execute ``notebook`` in a fresh kernel started in ``directory``; return its stage records."""
    NotebookClient(notebook, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(directory)}}).execute()
    return [json.loads(line) for cell in notebook.cells if cell.cell_type == "code"
            for output in cell.outputs if output.get("name") == "stdout"
            for line in output["text"].splitlines() if line.startswith('{"workflow"')]


class PilotNotebooks(unittest.TestCase):
    def check(self, workflow):
        from tests.test_cugeo import _pilot_coverage_gaps

        path = TUTORIALS / f"{NOTEBOOKS[workflow]}.ipynb"
        notebook = nbformat.read(path, as_version=4)
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(code, "notebook has no code")
        self.assertFalse([cell for cell in code if cell.outputs or cell.execution_count is not None],
                         "stored outputs")
        records = _execute(notebook, path.parent)
        self.assertEqual({record["workflow"] for record in records}, {workflow})
        self.assertEqual(_pilot_coverage_gaps(records, (workflow,)), [])

    def test_parcel_zoning(self):
        self.check("parcel")

    def test_site_suitability(self):
        self.check("site")

    def test_network_service_area(self):
        self.check("network")

    def test_transit_service_gaps(self):
        self.check("transit")

    def test_flood_exposure(self):
        self.check("flood")

    def test_insurance_flood(self):
        self.check("insurance")

    def test_vegetation_corridor(self):
        self.check("vegetation")

    def test_corridor_flood_priority(self):
        self.check("corridor")

    def test_habitat_corridor_compliance(self):
        self.check("habitat")

    def test_retail_trade_area_screening(self):
        self.check("retail")

    def test_redevelopment_screening(self):
        self.check("redevelopment")

    def test_emergency_response_catchments(self):
        self.check("emergency")

    def test_zip_stop_counts(self):
        self.check("zip")

    def test_taxi_reverse_geocoding(self):
        self.check("taxi")

    def test_failing_cell_fails(self):
        notebook = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_code_cell("print('ran')"),
            nbformat.v4.new_code_cell("raise AssertionError('broken cell')")])
        with self.assertRaises(CellExecutionError):
            _execute(notebook, TUTORIALS)
        self.assertEqual(notebook.cells[0].outputs[0]["text"], "ran\n")


if __name__ == "__main__":
    unittest.main()
