# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controlled ELF inputs for the package's native-library boundary."""

import pathlib
import subprocess


def shared_library(directory: pathlib.Path, name: str, *dependencies: pathlib.Path) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / f"{name}.c"
    source.write_text("unsigned cugeo_proj_abi_version(void) { return 0; }\n")
    output = directory / name
    subprocess.run(
        ["cc", "-shared", "-fPIC", str(source), "-Wl,--no-as-needed", "-lc",
         *(str(path) for path in dependencies), f"-Wl,-soname,{name}", "-o", str(output)],
        check=True, capture_output=True, text=True,
    )
    return output
