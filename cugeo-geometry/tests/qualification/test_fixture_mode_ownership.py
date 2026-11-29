# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier negative controls for offline fixture mode ownership."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

from file_fixture_modes import local_only


class FixtureModeOwnershipTests(unittest.TestCase):
    def test_only_declared_outputs_and_directory_creation_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "fixture"
            output = root / "answer.tsv"
            with local_only([output], directories=[root]):
                root.mkdir()
                output.write_text("1\n")
            with local_only():
                self.assertEqual(output.read_text(), "1\n")
            for action in (lambda: output.write_text("2\n"), lambda: output.unlink(),
                           lambda: output.rename(root / "other"), lambda: (root / "extra").mkdir()):
                with self.assertRaises(AssertionError), local_only():
                    action()
            self.assertEqual(list(root.iterdir()), [output])
            self.assertEqual(output.read_text(), "1\n")

    def test_process_and_socket_attempts_fail_even_if_caught(self):
        def connect():
            with socket.socket() as client:
                client.connect(("127.0.0.1", 1))

        for action in (lambda: subprocess.run([sys.executable, "-c", "pass"]),
                       connect):
            with self.subTest(action=action):
                intercepted = False
                with self.assertRaisesRegex(AssertionError, "fixture mode violated local ownership"), local_only():
                    try:
                        action()
                    except AssertionError:
                        intercepted = True
                self.assertTrue(intercepted)

    def test_descriptor_relative_writes_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            descriptor = os.open(root, os.O_RDONLY)
            try:
                with self.assertRaises(AssertionError), local_only([root / "answer", Path.cwd() / "answer"]):
                    fd = os.open("answer", os.O_CREAT | os.O_WRONLY, dir_fd=descriptor)
                    os.close(fd)
            finally:
                os.close(descriptor)
            self.assertEqual(list(root.iterdir()), [])
