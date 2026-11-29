# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools/wheel_requirements.py"
SPEC = importlib.util.spec_from_file_location("wheel_requirements", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

EXPECTED = {
    "nvimagecodec": (
        "nvidia-nvimgcodec-cu13[nvjpeg2k]==0.9.0.20",
        "nvidia-nvjpeg2k-cu13==0.12.0.58",
        "nvidia-nvtiff-cu13==0.9.0.86",
        "nvidia-libnvcomp-cu13==6.0.0.12",
    ),
    "nvjpeg2k": ("nvidia-nvjpeg2k-cu13==0.12.0.58",),
    "nvtiff": ("nvidia-nvtiff-cu13==0.9.0.86", "nvidia-libnvcomp-cu13==6.0.0.12"),
    "nvcomp": ("nvidia-libnvcomp-cu13==6.0.0.12",),
}

# Requires-Dist as setuptools 84.2.1 writes it for pyproject.toml.
SETUPTOOLS_84 = """\
Metadata-Version: 2.4
Name: cugeo-raster
Version: 0.1.0
Requires-Dist: numpy>=1.26
Provides-Extra: nvimagecodec
Requires-Dist: nvidia-nvimgcodec-cu13[nvjpeg2k]==0.9.0.20; extra == "nvimagecodec"
Requires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.58; extra == "nvimagecodec"
Requires-Dist: nvidia-nvtiff-cu13==0.9.0.86; extra == "nvimagecodec"
Requires-Dist: nvidia-libnvcomp-cu13==6.0.0.12; extra == "nvimagecodec"
Provides-Extra: nvjpeg2k
Requires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.58; extra == "nvjpeg2k"
Provides-Extra: nvtiff
Requires-Dist: nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"
Requires-Dist: nvidia-libnvcomp-cu13==6.0.0.12; extra == "nvtiff"
Provides-Extra: nvcomp
Requires-Dist: nvidia-libnvcomp-cu13==6.0.0.12; extra == "nvcomp"
"""

# The same requirements in the spacing and marker quoting older setuptools writes.
SPACED = """\
Metadata-Version: 2.1
Name: cugeo-raster
Version: 0.1.0
Requires-Dist: numpy >=1.26
Provides-Extra: nvimagecodec
Provides-Extra: nvjpeg2k
Provides-Extra: nvtiff
Provides-Extra: nvcomp
Requires-Dist: nvidia-nvtiff-cu13 ==0.9.0.86 ; extra == 'nvimagecodec'
Requires-Dist: nvidia-libnvcomp-cu13 ==6.0.0.12 ; extra == 'nvimagecodec'
Requires-Dist: nvidia-libnvcomp-cu13 ==6.0.0.12 ; extra == 'nvtiff'
Requires-Dist: nvidia-libnvcomp-cu13 ==6.0.0.12 ; extra == 'nvcomp'
Requires-Dist: nvidia-nvimgcodec-cu13[nvjpeg2k] ==0.9.0.20 ; extra == 'nvimagecodec'
Requires-Dist: nvidia-nvjpeg2k-cu13 ==0.12.0.58 ; extra == 'nvimagecodec'
Requires-Dist: nvidia-nvjpeg2k-cu13 ==0.12.0.58 ; extra == 'nvjpeg2k'
Requires-Dist: nvidia-nvtiff-cu13 ==0.9.0.86 ; extra == 'nvtiff'
"""


def replaced(old: str, new: str) -> str:
    assert SETUPTOOLS_84.count(old) == 1, old
    return SETUPTOOLS_84.replace(old, new)


class WheelRequirementsTests(unittest.TestCase):
    def assert_rejected(self, metadata: str, fragment: str):
        problems = TOOL.mismatches(metadata, EXPECTED)
        self.assertTrue(problems)
        self.assertTrue(any(fragment in problem for problem in problems), problems)

    def test_accepts_every_rendering_of_the_same_requirements(self):
        self.assertEqual(TOOL.mismatches(SETUPTOOLS_84, EXPECTED), [])
        self.assertEqual(TOOL.mismatches(SPACED, EXPECTED), [])

    def test_rejects_wrong_version(self):
        self.assert_rejected(
            replaced("cu13[nvjpeg2k]==0.9.0.20", "cu13[nvjpeg2k]==0.9.0.21"),
            "'nvimagecodec'",
        )
        self.assert_rejected(
            replaced(
                'nvjpeg2k-cu13==0.12.0.58; extra == "nvjpeg2k"',
                'nvjpeg2k-cu13>=0.12.0.58; extra == "nvjpeg2k"',
            ),
            "'nvjpeg2k'",
        )

    def test_rejects_missing_requirement_extra(self):
        self.assert_rejected(
            replaced("cu13[nvjpeg2k]==", "cu13=="), "'nvimagecodec'"
        )

    def test_rejects_missing_requirement(self):
        self.assert_rejected(
            replaced(
                'Requires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.58; extra == "nvjpeg2k"\n', ""
            ),
            "'nvjpeg2k'",
        )

    def test_rejects_missing_provided_extra(self):
        self.assert_rejected(
            replaced("Provides-Extra: nvjpeg2k\n", ""), "not a Provides-Extra"
        )

    def test_rejects_requirement_selected_outside_its_extras(self):
        self.assert_rejected(
            replaced(
                'nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"',
                'nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"\n'
                'Requires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.58; extra == "nvtiff"',
            ),
            "has marker 'extra == \"nvtiff\"'",
        )
        self.assert_rejected(
            replaced(
                "Requires-Dist: numpy>=1.26\n",
                "Requires-Dist: numpy>=1.26\n"
                "Requires-Dist: nvidia-nvimgcodec-cu13[nvjpeg2k]==0.9.0.20\n",
            ),
            "has marker 'None'",
        )

    def test_rejects_requirement_selected_by_an_undeclared_extra(self):
        self.assert_rejected(
            replaced(
                'nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"',
                'nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"\n'
                'Requires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.59; extra == "typo"',
            ),
            "has marker 'extra == \"typo\"'",
        )

    def test_rejects_requirement_with_an_environment_condition(self):
        for marker in (
            'extra == "nvjpeg2k" and sys_platform == "win32"',
            'extra == "nvjpeg2k" or python_version < "3"',
            'sys_platform == "win32"',
        ):
            with self.subTest(marker=marker):
                self.assert_rejected(
                    replaced(
                        'nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"',
                        'nvidia-nvtiff-cu13==0.9.0.86; extra == "nvtiff"\n'
                        f"Requires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.59; {marker}",
                    ),
                    "has marker",
                )

    def test_accepts_description_body(self):
        self.assertEqual(
            TOOL.mismatches(SETUPTOOLS_84 + "\n# cugeo-raster\n\nRequires NumPy.\n", EXPECTED),
            [],
        )

    def test_rejects_malformed_header(self):
        with self.assertRaisesRegex(ValueError, "MissingHeaderBodySeparatorDefect"):
            TOOL.mismatches(
                replaced("Requires-Dist: numpy>=1.26\n", "Requires-Dist numpy>=1.26\n"), EXPECTED
            )

    def test_rejects_field_in_body(self):
        with self.assertRaisesRegex(ValueError, "body holds a field"):
            TOOL.mismatches(
                SETUPTOOLS_84
                + '\nRequires-Dist: nvidia-nvjpeg2k-cu13==0.12.0.59; extra == "typo"\n',
                EXPECTED,
            )

    def test_rejects_empty_expectation(self):
        with self.assertRaises(ValueError):
            TOOL.mismatches(SETUPTOOLS_84, {})


if __name__ == "__main__":
    unittest.main()
