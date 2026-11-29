# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/fail_open.py, the pre-commit lint of fail-open shell, Python and CMake code (R1, R2), of
const by-value structured bindings in C, C++ and CUDA range-for loops (R3) and of index kernel launches that
bypass launch_kernel, CCCL device algorithms run outside the primitive bridge and token pasting in the index (R4),
on a fixture git repository."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/fail_open.py"
OR_TRUE = "|" + "| true"
CLEAN_SOURCE = "int main() { return 0; }\n"
LAUNCH_OWNER = "backends/cuda/src/index/kernel_launch.cuh"
OWNER_SOURCE = ("template <class K, class... A>\n"
                "cudaError_t launch_kernel(cudaLaunchConfig_t c, K k, A... a) {\n"
                "    return cudaLaunchKernelEx(&c, k, a...);\n}\n")


class FailOpenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write("tools/run.sh", "make\n")
        self.write("src/clean.cpp", CLEAN_SOURCE)
        self.write(LAUNCH_OWNER, OWNER_SOURCE)

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def lint(self) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(TOOL), "--root", str(self.root)], capture_output=True, text=True,
                              timeout=60)

    def failure(self, expected: str) -> None:
        done = self.lint()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn(expected, done.stdout)

    def test_a_clean_tree_passes(self) -> None:
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout, "")

    def test_or_true_fails(self) -> None:
        for tail in (" true", "/bin/true", " exit 0", " :"):
            with self.subTest(tail=tail):
                self.write("tools/run.sh", f"make {OR_TRUE[:2]}{tail}\n")
                self.failure("R1 tools/run.sh:1")

    def test_an_untracked_file_is_not_read(self) -> None:
        (self.root / "tools/untracked.sh").write_text(f"make {OR_TRUE}\n")
        self.assertEqual(self.lint().returncode, 0)

    def test_a_swallowing_except_fails_and_its_waiver_needs_a_reason(self) -> None:
        body = "try:\n    run()\nexcept OSError:{}\n    pass\n"
        self.write("tools/helper.py", body.format(""))
        self.failure("R2 tools/helper.py:3")
        self.write("tools/helper.py", body.format("  # fail-open-ok:"))
        self.failure("R2 tools/helper.py:3")
        self.write("tools/helper.py", body.format("  # fail-open-ok: the file may be gone"))
        self.assertEqual(self.lint().returncode, 0)

    def test_other_spellings_of_a_swallowed_error_fail(self) -> None:
        cases = {
            "try:\n    run()\nexcept OSError:\n    ...\n": "R2 tools/helper.py:3",
            "try:\n    run()\nexcept OSError:\n    note()\n    pass\n": "R2 tools/helper.py:3",
            "try:\n    run()\nexcept OSError:\n    return None\n": "R2 tools/helper.py:3",
            "import contextlib\nwith contextlib.suppress(OSError):\n    run()\n": "R2 tools/helper.py:2",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.write("tools/helper.py", text)
                self.failure(expected)
        for text in ("try:\n    run()\nexcept OSError:\n    note()\n    raise\n",
                     "try:\n    run()\nexcept OSError:\n    if fatal():\n        raise\n    pass\n"):
            with self.subTest(text=text):
                self.write("tools/helper.py", text)
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout)

    def test_r2_reads_only_its_scope(self) -> None:
        self.write("crates/fixture/src/helper.py", "try:\n    run()\nexcept OSError:\n    pass\n")
        self.assertEqual(self.lint().returncode, 0)

    def test_a_const_structured_binding_copied_in_a_range_for_fails_with_its_line(self) -> None:
        cases = {
            "for (auto const [a, b] : pairs) {}": 2,
            "for (const auto [a, b] : pairs) {}": 2,
            "for (auto  const  [a, b] : pairs) {}": 2,
            "for (const   auto[a, b]:pairs) {}": 2,
            "for(const auto [a, b] : pairs) {}": 2,
            "for (auto const [a, b] :\n     pairs) {}": 2,
            "for (\n    auto const [a, b] : pairs) {}": 3,
            "for (const auto [a, b] :\n     {std::pair{1, 2}, std::pair{3, 4}}) {}": 2,
            "for (int i = 0; const auto [a, b] : pairs) {}": 2,
            "for (auto const [a, b] : f(x ? 1 : 2)) {}": 2,
        }
        for text, line in cases.items():
            for name in ("src/loop.cpp", "src/loop.cu", "src/loop.hpp", "src/loop.cuh", "src/loop.inc", "src/loop.c"):
                with self.subTest(text=text, name=name):
                    self.write(name, f"void f() {{\n{text}\n}}\n")
                    self.failure(f"R3 {name}:{line}:")

    def test_attributes_qualifier_orders_and_line_splices_fail_with_the_physical_line(self) -> None:
        cases = {
            "void f() {\nfor ([[maybe_unused]] const auto [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor ([[maybe_unused]] [[gnu::unused]] auto const [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor ([[ maybe_unused ]]\n    const auto [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor (const volatile auto [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor (auto volatile const [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor (volatile auto const [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor (const au\\\nto [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor (auto \\\r\n    const [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nfor (co\\\nns\\\nt auto [a, b] : pairs) {}\n}\n": 2,
            "void f() {\nint x = 1 \\\n    + 2;\nfor (auto const [a, b] : pairs) {}\n}\n": 4,
            "void f() {\nfor (\n    [[maybe_unused]] \\\n    const auto [a, b] : pairs) {}\n}\n": 3,
        }
        for text, line in cases.items():
            with self.subTest(text=text):
                self.write("src/loop.cu", text)
                self.failure(f"R3 src/loop.cu:{line}:")

    def test_any_specifier_and_nested_attribute_arguments_fail(self) -> None:
        cases = {
            "for ([[vendor::attr(a[b[0]])]] const auto [a, b] : pairs) {}": 2,
            "for ([[vendor::attr(a[b[0]])]] [[x::y({1, 2})]] const auto [a, b] : pairs) {}": 2,
            "for ([[vendor::attr(a[b[0]])]]\n    const auto [a, b] : pairs) {}": 2,
            "for (static const auto [a, b] : pairs) {}": 2,
            "for (thread_local const auto [a, b] : pairs) {}": 2,
            "for (static thread_local auto const [a, b] : pairs) {}": 2,
            "for (register const auto [a, b] : pairs) {}": 2,
            "for (MACRO_SPECIFIER const auto [a, b] : pairs) {}": 2,
            "for (__device__ const auto [a, b] : pairs) {}": 2,
            "for (alignas(8) const auto [a, b] : pairs) {}": 2,
            "for (alignas(a[0]) [[maybe_unused]] auto const [a, b] : pairs) {}": 2,
            "for (const auto [[maybe_unused]] [a, b] : pairs) {}": 2,
            "for (::const_alias const auto [a, b] : pairs) {}": 2,
            "for (const auto [a, b]: pairs) {}": 2,
            "for (static const auto\n    [a, b] : pairs) {}": 2,
        }
        for text, line in cases.items():
            with self.subTest(text=text):
                self.write("src/loop.cu", f"void f() {{\n{text}\n}}\n")
                self.failure(f"R3 src/loop.cu:{line}:")

    def test_references_pointers_and_other_declarations_with_any_specifier_pass(self) -> None:
        for text in ("for ([[vendor::attr(a[b[0]])]] const auto& [a, b] : pairs) {}",
                     "for (static const auto& [a, b] : pairs) {}",
                     "for (thread_local const auto&& [a, b] : pairs) {}",
                     "for (static auto [a, b] : pairs) {}",
                     "for ([[vendor::attr(&x)]] const auto& [a, b] : pairs) {}",
                     "for (alignas(8) auto [a, b] : pairs) {}",
                     "for (static const auto x : pairs) {}",
                     "for (static const std::pair<int, int>& p : pairs) {}",
                     "for (const std::pair<int, int> p : pairs) {}",
                     "for (const auto* [a, b] : pairs) {}",
                     "for (static const auto [a, b] = f(); a < b; ++a) {}"):
            with self.subTest(text=text):
                self.write("src/loop.cpp", f"void f() {{\n{text}\n}}\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_raw_strings_keep_their_contents_and_prefixed_literals_are_literals(self) -> None:
        loop = "for (const auto [a, b] : pairs) {}"
        passing = (
            f'auto s = R"tag(\n)tag\\\n"; {loop}\n)tag";\n',
            f'auto s = R"(\\\n)"; auto t = R"x({loop})x";\n',
            f'auto s = u8R"tag(\n)tag\\\n"; {loop}\n)tag";\n',
            f'auto s = LR"tag(\\\n)tag\\\n"; {loop} )tag";\n',
            f"auto q = u'\\''; auto r = \"{loop}\"; auto x = 'a';\n",
            f"auto q = U'\\''; auto r = U'x'; auto s = \"{loop}\";\n",
            f"auto q = L'\\''; auto x = L'x'; auto s = \"{loop}\";\n",
            f"auto q = u8'\\''; auto x = u8'x'; auto s = \"{loop}\";\n",
            f'auto q = u"\\"{loop}\\""; auto r = U"\\""; auto s = L"\\""; auto t = u8"\\"";\n',
            f"auto big = 1'000'000; auto q = 'a'; auto s = \"{loop}\";\n",
        )
        for body in passing:
            with self.subTest(body=body):
                self.write("src/loop.cpp", f"void f() {{\n{body}}}\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        failing = (
            (f"auto q = u'\\''; {loop} auto x = 'a';\n", 2),
            (f"auto q = U'x'; {loop}\n", 2),
            (f"auto q = L'\\''; {loop}\n", 2),
            (f"auto q = u8'x'; {loop}\n", 2),
            (f'auto q = u"\\""; {loop}\n', 2),
            (f'auto q = u8R"tag(\n)tag"; {loop}\n', 3),
            (f'auto q = R"tag(a\\\nb)tag"; {loop}\n', 3),
        )
        for body, line in failing:
            with self.subTest(body=body):
                self.write("src/loop.cpp", f"void f() {{\n{body}}}\n")
                self.failure(f"R3 src/loop.cpp:{line}:")

    def test_tokens_split_by_a_line_splice_are_read_after_the_splice(self) -> None:
        loop = "for (const auto [a, b] : pairs) {}"
        failing = (
            (f"/* comment *\\\n/\n{loop}\n/* later */\n", 3),
            (f"/* comment *\\\r\n/\n{loop}\n/* later */\n", 3),
            (f"/\\\n* comment *\\\n/ {loop}\n", 3),
            (f"// comment\n/\\\n/\n{loop}\n", 4),
            (f'auto s = R"tag(\n)tag\\\n"; {loop}\n)tag";\n{loop}\n', 5),
            (f"/* a *\\\n/ b */ {loop}\n", 2),
        )
        for text, line in failing:
            with self.subTest(text=text):
                self.write("src/loop.cpp", text)
                self.failure(f"R3 src/loop.cpp:{line}:")
        for text in (f"/\\\n/ {loop}\n", f"/\\\n* {loop} */\n", f'auto s = R\\\n"tag(\n{loop})tag";\n',
                     f'auto s = u8R\\\n"x({loop})x";\n', f'auto s = R"tag(\\\n{loop})tag";\n'):
            with self.subTest(text=text):
                self.write("src/loop.cpp", text)
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_raw_strings_after_many_splices_are_read_at_their_physical_offsets(self) -> None:
        loop = "for (const auto [a, b] : pairs) {}"
        self.write("src/loop.cpp", "void f() {\n" + "\\\n" * 50 +
                   f'auto a = R"x(first)x";\nauto b = R"x(second)x";\n{loop}\n}}\n')
        done = subprocess.run([sys.executable, str(TOOL), "--root", str(self.root)], capture_output=True, text=True,
                              timeout=20)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("R3 src/loop.cpp:54:", done.stdout)

    def test_directives_after_any_whitespace_or_in_the_digraph_spelling_are_not_code(self) -> None:
        loop = "for (const auto [a, b] : pairs) {}"
        for text in (f"%: define LOOP {loop}\n", f"  %:define LOOP \\\n  {loop}\n", f"\x0b# define LOOP {loop}\n",
                     f"\x0c  #define LOOP {loop}\n", f"\t\x0b\x0c# define LOOP {loop}\n",
                     f"/* a */ %: define LOOP {loop}\n"):
            with self.subTest(text=text):
                self.write("src/loop.cpp", text)
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.write("src/loop.cpp", f"%: define LOOP {loop}\n{loop}\n")
        self.failure("R3 src/loop.cpp:2:")

    def test_text_that_is_not_code_and_other_declarations_pass(self) -> None:
        loop = "for (const auto [a, b] : pairs) {}"
        cases = (
            f"#define UNUSED_LOOP {loop}\n",
            f"#define LOOP \\\n    {loop}\n",
            f"  #  define LOOP /* note */ {loop}\n",
            f"#define LOOP(x) \\\n  do {{ \\\n    {loop} \\\n  }} while (0)\n",
            f"// a comment \\\n{loop}\n",
            f"// a comment \\\r\n  {loop}\n",
            f"/* a comment\n{loop} */\n",
            "for ([[maybe_unused]] const auto& [a, b] : pairs) {}\n",
            "for ([[maybe_unused]] auto [a, b] : pairs) {}\n",
            "for ([[maybe_unused]] const volatile auto& [a, b] : pairs) {}\n",
            "for (volatile auto [a, b] : pairs) {}\n",
            "for (const volatile auto&& [a, b] : pairs) {}\n",
            "for (const au\\\nto& [a, b] : pairs) {}\n",
            "for (const volatile int x : pairs) {}\n",
        )
        for body in cases:
            with self.subTest(body=body):
                self.write("src/loop.cpp", f"void f() {{\n{body}}}\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.write("src/loop.cpp", f"#define LOOP {loop}\nvoid f() {{\n{loop}\n}}\n")
        self.failure("R3 src/loop.cpp:3:")

    def test_other_range_for_declarations_pass(self) -> None:
        for text in ("for (auto const& [a, b] : pairs) {}", "for (const auto& [a, b] : pairs) {}",
                     "for (auto const&& [a, b] : pairs) {}", "for (auto [a, b] : pairs) {}",
                     "for (auto& [a, b] : pairs) {}", "for (const auto& x : pairs) {}",
                     "for (auto const x : pairs) {}", "for (const auto [a, b] = f(); a < b; ++a) {}",
                     "for (int i = 0; i < n; ++i) { auto const [a, b] = f(i); }",
                     "for (auto const& x : pairs) { auto const [a, b] = x; }",
                     "// for (auto const [a, b] : pairs) {}", "/* for (const auto [a, b] :\n pairs) {} */",
                     'auto text = "for (auto const [a, b] : pairs) {}";',
                     'auto raw = R"x(for (auto const [a, b] : pairs) {})x";'):
            with self.subTest(text=text):
                self.write("src/loop.cpp", f"void f() {{\n{text}\n}}\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_tree_with_no_c_family_source_fails_closed(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "rm", "-q", "-f", "src/clean.cpp", LAUNCH_OWNER], check=True)
        self.failure("R3: no C, C++ or CUDA source to read")

    def test_an_index_launch_that_bypasses_launch_kernel_fails_with_its_line(self) -> None:
        index = "backends/cuda/src/index/"
        for spelling, call in (("<<<", "kernel<<<1, 32, 0, stream>>>(rows);"),
                               ("<<<", "kernel<<<\\\n1, 32>>>(rows);"),
                               ("cudaLaunchKernel", "cudaLaunchKernel(kernel, 1, 32, args, 0, stream);"),
                               ("cudaLaunchKernelEx", "cudaLaunchKernelEx(&config, kernel, rows);"),
                               ("cudaLaunchKernelExC", "cudaLaunchKernelExC(&config, kernel, args);"),
                               ("cudaLaunchCooperativeKernel",
                                "cudaLaunchCooperativeKernel(kernel, 1, 32, args, 0, stream);"),
                               ("cuLaunchKernel", "cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, s, args, 0);"),
                               ("cuLaunchKernelEx", "cuLaunchKernelEx(&config, f, args, 0);"),
                               ("cuda::launch", "cuda::launch(stream, config, kernel, rows);"),
                               ("cuda::experimental::launch",
                                "cuda::experimental::launch(stream, config, kernel, rows);"),
                               ("triple_chevron", "triple_chevron(1, 32, 0, stream).doit(kernel, rows);")):
            for name in ("build.cu", "batch.cuh", "nested/walk.cuh"):
                with self.subTest(call=call, name=name):
                    self.write(index + name, f"void f() {{\n  {call}\n}}\n")
                    self.failure(f"R4 {index}{name}:2: `{spelling}` bypasses launch_kernel")
                    subprocess.run(["git", "-C", str(self.root), "rm", "-q", "-f", index + name], check=True)
        self.write(index + "macro.cuh", "#define LAUNCH(k) \\\n  k<<<1, 32>>>()\n")
        self.failure(f"R4 {index}macro.cuh:2: `<<<` bypasses launch_kernel")

    def test_launch_kernel_calls_text_that_is_not_code_and_launches_outside_the_index_pass(self) -> None:
        index = "backends/cuda/src/index/"
        self.write(index + "build.cu", "void f(cudaLaunchConfig_t c, cudaLaunchAttribute a) {\n"
                                       "  launch_kernel(kernel, 1, 32, stream, rows);\n"
                                       "  // kernel<<<1, 32>>>(rows); cudaLaunchKernelEx(&c, kernel);\n"
                                       "  /* cuLaunchKernel(f) */ auto s = \"k<<<1, 1>>>()\";\n"
                                       "  auto r = R\"x(cudaLaunchCooperativeKernel(k))x\";\n}\n")
        self.write(index + "notes.md", "kernel<<<1, 32>>>(rows)\n")
        self.write("backends/cuda/src/device/pass.cu", "void f() { kernel<<<1, 32>>>(rows); }\n")
        self.write("backends/cuda/tests/index/probe.cu", "void f() { kernel<<<1, 32>>>(rows); }\n")
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_cccl_device_algorithm_in_the_index_fails_with_its_line(self) -> None:
        index = "backends/cuda/src/index/"
        for spelling, call in (("cub::DeviceFor", "cub::DeviceFor::Bulk(count, Sequence{out, 0}, stream);"),
                               ("cub::DeviceScan", "cub::DeviceScan::ExclusiveSum(t, b, in, out, n, stream);"),
                               ("DeviceRadixSort::", "DeviceRadixSort::SortKeys(t, b, keys, n, 0, 64, stream);"),
                               ("thrust::", "thrust::sort(thrust::cuda::par.on(stream), keys, keys + n);"),
                               ("cub::DeviceFor", "using For = cub::DeviceFor; For::Bulk(count, op, stream);"),
                               ("cub::DeviceFor", "using cub::DeviceFor;"),
                               ("cub::DeviceScan", "typedef ::cub::DeviceScan Scan;"),
                               ("THRUST_NS_QUALIFIER::", "THRUST_NS_QUALIFIER::sort(policy, keys, keys + n);")):
            with self.subTest(call=call):
                self.write(index + "build.cu", f"void f() {{\n  {call}\n}}\n")
                self.failure(f"R4 {index}build.cu:2: `{spelling}` dispatches a CCCL device algorithm outside "
                             "the primitive bridge")
        self.write(index + "build.cu", "__global__ void k() {\n  using Reduce = cub::BlockReduce<int, 128>;\n"
                                       "  using Scan = cub::WarpScan<int>;\n  DeviceRows rows;\n}\n")
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_an_alias_of_a_cuda_cub_or_thrust_namespace_in_the_index_fails_with_its_line(self) -> None:
        index = "backends/cuda/src/index/"
        for spelling, code in (("namespace c = cuda", "namespace c = cuda;\nvoid f() { c::launch(s, k); }"),
                               ("namespace ce = cuda", "namespace ce = cuda::experimental;\nvoid f() { ce::launch(s, k); }"),
                               ("namespace b = ::cub", "namespace b = ::cub;\nvoid f() { b::DeviceFor::Bulk(n, op); }"),
                               ("namespace t = thrust", "namespace t = thrust;\nvoid f() { t::sort(p, a, b); }"),
                               ("namespace t = THRUST_NS_QUALIFIER", "namespace t = THRUST_NS_QUALIFIER;\n"),
                               ("using namespace thrust", "using namespace thrust;\nvoid f() { sort(p, a, b); }"),
                               ("using namespace cub", "using namespace cub;\nvoid f() { DeviceFor::Bulk(n, op); }"),
                               ("using namespace cuda", "using namespace cuda::experimental;\nvoid f() { launch(s, k); }")):
            with self.subTest(code=code):
                self.write(index + "batch.cuh", f"\n{code}\n")
                self.failure(f"R4 {index}batch.cuh:2: `{spelling}` aliases a CUDA, CUB or Thrust namespace")
        self.write(index + "batch.cuh", "using namespace packed_str_detail;\nnamespace detail = packed_str_detail;\n"
                                        "using Reduce = cub::BlockReduce<int, 128>;\nusing namespace cudax_free;\n"
                                        "namespace cubic = cubic_math;\n")
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_run_time_symbol_lookup_in_the_index_fails_with_its_line(self) -> None:
        index = "backends/cuda/src/index/"
        for spelling, call in (("dlsym", "return dlsym(RTLD_DEFAULT, S(cuda) S(LaunchKernel));"),
                               ("dlvsym", "return dlvsym(handle, \"cudaLaunchKernel\", \"libcudart.so.13\");"),
                               ("cudaGetDriverEntryPoint", "cudaGetDriverEntryPoint(name, &fn, 0, &status);"),
                               ("cudaGetDriverEntryPointByVersion",
                                "cudaGetDriverEntryPointByVersion(name, &fn, 13000, 0, &status);"),
                               ("cuGetProcAddress_v2", "cuGetProcAddress_v2(name, &fn, 13000, 0, &status);")):
            with self.subTest(call=call):
                self.write(index + "batch.cuh", f"#define S(x) #x\nvoid* f() {{ {call} }}\n")
                self.failure(f"R4 {index}batch.cuh:2: `{spelling}` looks a symbol up at run time")

    def test_token_pasting_in_the_index_fails_with_its_line(self) -> None:
        index = "backends/cuda/src/index/"
        for paste in ("##", "%:%:"):
            with self.subTest(paste=paste):
                self.write(index + "batch.cuh", f"#define API cuda {paste} LaunchKernelEx\n"
                                                "void f() { API(&config, kernel); }\n")
                self.failure(f"R4 {index}batch.cuh:1: `{paste}` pastes tokens")
        self.write(LAUNCH_OWNER, OWNER_SOURCE + "#define NAME(a, b) a ## b\n")
        self.write(index + "batch.cuh", "// a ## b\nauto s = \"a ## b\";\n")
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_missing_or_launchless_launch_owner_fails_closed(self) -> None:
        for source in ("// cudaLaunchKernelEx(&config, kernel, rows);\n",
                       "void* entry() { return reinterpret_cast<void*>(&cudaLaunchKernel); }\n",
                       "using Launch = decltype(cudaLaunchKernelEx);\n",
                       "cudaError_t cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** a, size_t s);\n",
                       "using Status = decltype(cudaLaunchKernel(f, g, b, a, 0, s));\n",
                       "constexpr auto bytes = sizeof(cudaLaunchKernelEx(&c, k));\n"
                       "void f() noexcept(noexcept(cudaLaunchKernelEx(&c, k))) {}\n",
                       "#define LAUNCH(c, k) cudaLaunchKernelEx(&c, k)\n"
                       "#define CHEVRON(k) k<<<1, 32>>>()\n",
                       "constexpr auto bytes = sizeof !cudaLaunchKernelEx(&c, k);\n",
                       "template <class C> concept Launches = requires(C c) { cudaLaunchKernelEx(&c, k); };\n",
                       "static_assert(requires { cudaLaunchKernelEx(&c, k); });\n"):
            with self.subTest(source=source):
                self.write(LAUNCH_OWNER, source)
                self.failure(f"R4: {LAUNCH_OWNER} launches no kernel")
        subprocess.run(["git", "-C", str(self.root), "rm", "-q", "-f", LAUNCH_OWNER], check=True)
        self.failure(f"R4: {LAUNCH_OWNER}, through which every direct kernel launch")

    def test_an_evaluated_launch_in_the_owner_passes(self) -> None:
        for body in ("const auto launched = cudaLaunchKernelEx(&config, kernel, args...);",
                     "if (ready) { cudaLaunchKernelEx<Params...>(&config, kernel, args...); }",
                     "status = ok ? cudaLaunchKernel(f, g, b, a, 0, s) : cudaErrorInvalidValue;",
                     "using S = decltype(cudaLaunchKernel(f, g, b, a, 0, s)); kernel<<<1, 32, 0, stream>>>();",
                     "int f() noexcept(noexcept(cudaLaunchKernelEx(&c, k))) { return cudaLaunchKernelEx(&c, k); }"):
            with self.subTest(body=body):
                self.write(LAUNCH_OWNER, f"cudaError_t launch_kernel(cudaLaunchConfig_t config) {{\n    {body}\n}}\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_cast_or_globally_qualified_launch_in_the_owner_passes_and_its_declaration_fails(self) -> None:
        for call, declaration in (("(void)cudaLaunchKernelEx(&c, k);",
                                   "decltype(auto) cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*k)());"),
                                  ("::cudaLaunchKernelEx(&c, k);",
                                   "cudaError_t ::cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*k)());")):
            with self.subTest(call=call):
                self.write(LAUNCH_OWNER, f"void launch_kernel(cudaLaunchConfig_t c) {{\n    {call}\n}}\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            with self.subTest(declaration=declaration):
                self.write(LAUNCH_OWNER, declaration + "\n")
                self.failure(f"R4: {LAUNCH_OWNER} launches no kernel")

    def test_a_root_that_tracks_nothing_is_an_error(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "rm", "-q", "--cached", "-r", "."], check=True)
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("tracks no file", done.stderr)


class ProjectDirectoryTests(unittest.TestCase):
    """A project directory below the repository root: R1 reads every tracked file of the repository, R2 and
    the exclusions read paths relative to the project, and the default root is the project the tool belongs to."""

    SWALLOW = "try:\n    run()\nexcept OSError:\n    pass\n"

    def setUp(self) -> None:
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work)
        self.repo = work / "repo"
        self.project = self.repo / "cugeo-geometry"
        for name in ("fail_open.py", "project_root.py"):
            (self.project / "tools").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "tools" / name, self.project / "tools" / name)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.write("cugeo-geometry/src/clean.cpp", CLEAN_SOURCE)
        self.write(f"cugeo-geometry/{LAUNCH_OWNER}", OWNER_SOURCE)

    def write(self, relative: str, text: str) -> None:
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        subprocess.run(["git", "-C", str(self.repo), "add", "-A"], check=True)

    def lint(self, cwd: Path, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.project / "tools/fail_open.py"), *arguments], cwd=cwd,
                              capture_output=True, text=True, timeout=60)

    def test_a_file_outside_the_project_directory_is_read_by_r1(self) -> None:
        self.write(".githooks/bootstrap.py", "import sys\n")
        done = self.lint(self.repo)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.write(".githooks/bootstrap.py", f"run() {OR_TRUE}\n")
        for arguments in ((), ("--root", str(self.project))):
            with self.subTest(arguments=arguments):
                done = self.lint(self.repo, *arguments)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn("R1 ../.githooks/bootstrap.py:1", done.stdout)

    def test_r2_scope_and_exclusions_are_relative_to_the_project_directory(self) -> None:
        self.write("tests/outside.py", self.SWALLOW)
        self.write("cugeo-geometry/third_party/vendored.sh", f"make {OR_TRUE}\n")
        done = self.lint(self.repo)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_another_library_of_the_repository_is_not_read(self) -> None:
        self.write("cugeo-proj/tools/run.sh", f"make {OR_TRUE}\n")
        self.write("cugeo-proj/tools/helper.py", self.SWALLOW)
        for arguments in ((), ("--root", str(self.project))):
            with self.subTest(arguments=arguments):
                done = self.lint(self.repo, *arguments)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_r3_reads_only_the_project_directory(self) -> None:
        loop = "void f() { for (auto const [a, b] : pairs) {} }\n"
        self.write("tools/outside.cpp", loop)
        self.write("cugeo-proj/src/loop.cpp", loop)
        done = self.lint(self.repo)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.write("cugeo-geometry/src/loop.cpp", loop)
        done = self.lint(self.repo)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("R3 src/loop.cpp:1", done.stdout)

    def test_a_root_file_named_like_a_library_is_read(self) -> None:
        self.write("cugeo-check.sh", f"make {OR_TRUE}\n")
        for arguments in ((), ("--root", str(self.project))):
            with self.subTest(arguments=arguments):
                done = self.lint(self.repo, *arguments)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn("R1 ../cugeo-check.sh:1", done.stdout)

    def test_r2_reads_the_shared_tools_of_the_repository_root(self) -> None:
        self.write("tools/shared.py", self.SWALLOW)
        done = self.lint(self.repo)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("R2 ../tools/shared.py:3", done.stdout)

    def test_the_repository_root_and_the_project_directory_find_the_same_r2_probe(self) -> None:
        self.write("cugeo-geometry/tools/helper.py", self.SWALLOW)
        outputs = set()
        for cwd in (self.repo, self.project, self.project / "tools"):
            with self.subTest(cwd=str(cwd)):
                done = self.lint(cwd)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn("R2 tools/helper.py:3", done.stdout)
                outputs.add(done.stdout)
        self.assertEqual(len(outputs), 1, outputs)


if __name__ == "__main__":
    unittest.main()
