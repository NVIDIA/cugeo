# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pathlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


REPOSITORY = pathlib.Path(__file__).parents[1]
CHECK = REPOSITORY / "tools/check-rust-format.py"
CLEAN = "pub fn value() -> u32 {\n    1\n}\n"
MISFORMATTED = "pub fn value()->u32{1}\n"


class CheckRustFormatTests(unittest.TestCase):
    """Exit codes of tools/check-rust-format.py: 0 clean, 1 differs, 2 cannot run.

    Merge tier via tools/test-native.sh; each case runs the real cargo fmt and
    rustfmt on a scratch crate that holds a copy of the check.
    """

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.crate = pathlib.Path(directory.name)
        (self.crate / "tools").mkdir()
        shutil.copy2(CHECK, self.crate / "tools/check-rust-format.py")
        shutil.copy2(REPOSITORY / "rust-toolchain.toml", self.crate)
        self.write(
            "Cargo.toml",
            '[package]\nname = "scratch"\nversion = "0.1.0"\nedition = "2021"\n',
        )

    def write(self, relative, text):
        path = self.crate / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def check(self):
        return subprocess.run(
            [sys.executable, str(self.crate / "tools/check-rust-format.py")],
            cwd=self.crate, capture_output=True, text=True, check=False,
        )

    def assert_exit(self, result, code):
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)

    def test_clean_fragment_passes(self):
        self.write("src/lib.rs", 'include!("fragment.rs");\n')
        self.write("src/fragment.rs", CLEAN)
        self.assert_exit(self.check(), 0)

    def test_misformatted_fragment_fails_and_names_it(self):
        self.write("src/lib.rs", 'include!("fragment.rs");\n')
        self.write("src/fragment.rs", MISFORMATTED)
        result = self.check()
        self.assert_exit(result, 1)
        self.assertIn("fragment.rs", result.stdout)

    def test_misformatted_nested_fragment_of_any_extension_fails(self):
        self.write("src/lib.rs", 'include!("outer.inc");\n')
        self.write("src/outer.inc", 'include!("nested/inner.inc");\n')
        self.write("src/nested/inner.inc", MISFORMATTED)
        result = self.check()
        self.assert_exit(result, 1)
        self.assertIn("inner.inc", result.stdout)

    def test_non_literal_include_in_nested_fragment_cannot_run(self):
        self.write("src/lib.rs", 'include!("outer.inc");\n')
        self.write("src/outer.inc", 'include!(concat!("inner", ".rs"));\n')
        self.write("src/inner.rs", CLEAN)
        self.assert_exit(self.check(), 2)

    def test_include_in_comments_and_literals_is_not_an_invocation(self):
        self.write("src/lib.rs", textwrap.dedent("""\
            //! include!("absent.rs");

            /// ```
            /// include!("absent.rs");
            /// ```
            pub fn documented() {}

            /* outer /* include!("absent.rs"); */ include!("absent.rs"); */

            /** include!("absent.rs"); */
            pub fn block_documented() {}

            pub const TEXT: &str = "include!(\\"absent.rs\\")";
            pub const RAW: &str = r#"" include!("absent.rs") "#;
            pub const BYTES: &[u8] = b"include!(\\"absent.rs\\")";
            pub const QUOTE: char = '"';

            pub fn longest<'a>(left: &'a str, _right: &'a str) -> &'a str {
                left
            }

            include!("fragment.rs");
            """))
        self.write("src/fragment.rs", CLEAN)
        self.assert_exit(self.check(), 0)

    def test_missing_target_cannot_run(self):
        self.write("src/lib.rs", 'include!("absent.rs");\n')
        self.assert_exit(self.check(), 2)

    def test_crate_without_fragments_cannot_run(self):
        self.write("src/lib.rs", CLEAN)
        self.assert_exit(self.check(), 2)


if __name__ == "__main__":
    unittest.main()
