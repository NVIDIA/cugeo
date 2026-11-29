# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
import io
import hashlib
import importlib.util
import json
import shutil
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import jsonschema

from tools.cugeo_proj_dev.evidence.cuda_build import (
    common,
    preparation,
    resources,
)


ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "collect_cuda_build_evidence", ROOT / "tools/collect_cuda_build_evidence.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class CudaBuildEvidenceTest(unittest.TestCase):
    def test_preparation_probe_uses_package_entry_point(self):
        completed = mock.Mock(returncode=0, stdout='{"ok": true}', stderr="")
        with mock.patch.object(preparation.subprocess, "run", return_value=completed) as run:
            self.assertEqual(
                preparation._probe_subprocess(pathlib.Path("/tmp/lib.so"), 2),
                {"ok": True},
            )
        command = run.call_args.args[0]
        self.assertEqual(
            command[1:4],
            [
                "-m",
                "tools.cugeo_proj_dev.evidence.collect_cuda_build_evidence",
                "--internal-preparation-probe",
            ],
        )

    def test_preparation_measurement_uses_shared_device_name_key(self):
        probe = {
            "context_establishment_ns": 1,
            "module_registration_and_load_ns": 2,
            "operations": [
                {
                    "profile": "profile",
                    "direction": "forward",
                    "artifact_ids": ["artifact"],
                    "plan_create_crs_ns": 3,
                    "prepare_cuda_ns": 4,
                    "workspace_create_ns": 5,
                    "total_ns": 12,
                }
            ],
            "gpu": {"device_name": "GPU"},
        }
        with mock.patch.dict(
            preparation._measure_preparation.__globals__,
            {"_probe_subprocess": mock.Mock(return_value=probe)},
        ):
            measured = preparation._measure_preparation(
                pathlib.Path("/tmp/lib.so"), 0, 5, 21
            )
        self.assertTrue(measured["measured"])
        self.assertEqual(measured["gpu"]["device_name"], "GPU")

    def test_resource_parser_preserves_architecture_function_and_memory_facts(self):
        output = """
Fatbin ptx code:
================
arch = sm_75
Fatbin elf code:
================
arch = sm_75
Resource usage:
 Common:
  GLOBAL:144 CONSTANT[4]:8
 Function transform_kernel:
  REG:38 STACK:40 SHARED:0 LOCAL:0 CONSTANT[2]:872 CONSTANT[0]:692
Fatbin elf code:
================
arch = sm_89
Resource usage:
 Common:
  GLOBAL:144 CONSTANT[4]:8
 Function transform_kernel:
  REG:36 STACK:40 SHARED:0 LOCAL:0 CONSTANT[2]:872 CONSTANT[0]:692
"""
        parsed = resources.parse_resource_usage(output)
        self.assertEqual([item["architecture"] for item in parsed], ["sm_75", "sm_89"])
        self.assertEqual(parsed[0]["common"], {"GLOBAL": 144, "CONSTANT[4]": 8})
        self.assertEqual(parsed[0]["functions"][0]["resources"]["REG"], 38)
        self.assertEqual(parsed[1]["functions"][0]["resources"]["REG"], 36)

    def test_resource_parser_rejects_output_without_compiled_functions(self):
        with self.assertRaises(common.EvidenceError):
            resources.parse_resource_usage("Fatbin ptx code:\narch = sm_89\n")

    def test_resource_parser_allows_explicit_host_glue_without_functions(self):
        output = """
Fatbin elf code:
================
arch = sm_89
Resource usage:
 Common:
  GLOBAL:0
"""
        parsed = resources.parse_resource_usage(output, allow_no_functions=True)
        self.assertEqual(
            parsed,
            [{"architecture": "sm_89", "common": {"GLOBAL": 0}, "functions": []}],
        )

    def test_expected_objects_cover_shared_cuda_sources_once(self):
        manifests = MODULE._production_manifests()
        expected = MODULE._expected_objects(manifests)
        canonical = json.loads((ROOT / "config/cuda-build-contract.json").read_text())
        self.assertEqual(set(expected.values()), set(canonical["sources"]))
        self.assertEqual(len(expected), len(canonical["sources"]))
        manifest_sources = {
            item["path"] for record in manifests for item in record["manifest"]["sources"]
        }
        for source in ("kernels/cuda/operations/route.cu", "kernels/cuda/resources/device_memory.cu"):
            self.assertIn(source, expected.values())
            self.assertNotIn(source, manifest_sources)
        invalid = copy.deepcopy(manifests)
        invalid[0]["manifest"]["sources"].append({"path": "kernels/cuda/undeclared.cu"})
        with self.assertRaises(common.EvidenceError):
            MODULE._expected_objects(invalid)
        with mock.patch.dict(MODULE.CUDA_BUILD_CONTRACT, {
            "sources": [*canonical["sources"], "kernels/cuda/other/utm.cu"]
        }):
            with self.assertRaises(common.EvidenceError):
                MODULE._expected_objects(manifests)

    def test_source_bundle_binds_inspection_implementation_and_adapter(self):
        bundle = MODULE._source_bundle(MODULE._production_manifests())
        members = {item["path"]: item["sha256"] for item in bundle["members"]}
        for path in (
            pathlib.Path(resources.resource_inspection.__file__).resolve(),
            ROOT / "tools/cuda_resource_inspection.py",
        ):
            relative = path.relative_to(ROOT).as_posix()
            with self.subTest(source=relative):
                self.assertIn(relative, members)
                self.assertEqual(members[relative], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_source_bundle_binds_build_contract_and_paths_bytes(self):
        manifests = MODULE._production_manifests()
        original = MODULE._source_bundle(manifests)
        expected_paths = (
            "tools/cugeo_proj_dev/build/contract.py",
            "tools/cugeo_proj_dev/evidence/device_identity.py",
            "tools/cugeo_proj_dev/percentile.py",
            "tools/cugeo_proj_dev/paths.py",
        )
        paths = [item["path"] for item in original["members"]]
        self.assertEqual(paths, sorted(set(paths)))
        for relative in expected_paths:
            self.assertEqual(paths.count(relative), 1)
            self.assertEqual(
                original["members"][paths.index(relative)]["sha256"],
                hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(),
            )
        aggregate = hashlib.sha256()
        for relative in paths:
            aggregate.update(relative.encode() + b"\0" + (ROOT / relative).read_bytes() + b"\0")
        self.assertEqual(original["sha256"], aggregate.hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for relative in paths:
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
            globals_ = MODULE._source_bundle.__globals__
            with mock.patch.dict(globals_, {
                "ROOT": root,
                "CUDA_BUILD_CONTRACT_PATH": root / "config/cuda-build-contract.json",
                "SCHEMA_PATH": root / "schemas/cuda-build-evidence.schema.json",
                "__file__": str(root / "tools/cugeo_proj_dev/evidence/collect_cuda_build_evidence.py"),
                "cuda_resource_inspection": mock.Mock(__file__=str(root / "tools/cugeo_proj_dev/evidence/cuda_resource_inspection.py")),
            }):
                self.assertEqual(MODULE._source_bundle(manifests), original)
                for relative in expected_paths:
                    with self.subTest(source=relative):
                        path = root / relative
                        content = path.read_bytes()
                        path.write_bytes(content + b"\n")
                        changed = MODULE._source_bundle(manifests)
                        member = next(item for item in changed["members"] if item["path"] == relative)
                        self.assertEqual(member["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                        self.assertNotEqual(member["sha256"], original["members"][paths.index(relative)]["sha256"])
                        self.assertNotEqual(changed["sha256"], original["sha256"])
                        path.write_bytes(content)
                        self.assertEqual(MODULE._source_bundle(manifests), original)

    def test_manifest_source_digests_remain_required(self):
        manifests = MODULE._production_manifests()
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for record in manifests:
                for relative in [record["path"], *(s["path"] for s in record["manifest"]["sources"])]:
                    destination = root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes((ROOT / relative).read_bytes())
            with mock.patch.dict(MODULE._production_manifests.__globals__, {"ROOT": root}):
                self.assertEqual(manifests, MODULE._production_manifests())
                (root / manifests[0]["manifest"]["sources"][0]["path"]).write_bytes(b"changed")
                with self.assertRaises(common.EvidenceError):
                    MODULE._production_manifests()

    def test_archive_inventory_and_object_bytes_are_exact(self):
        expected = MODULE._expected_objects(MODULE._production_manifests())
        for defect in (None, "missing member", "duplicate member", "foreign member", "missing object", "changed object"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                paths = [root / member for member in expected]
                for path in paths:
                    path.write_bytes(expected[path.name].encode())
                archive = root / "cuda.a"
                subprocess.run(["ar", "qc", str(archive), *map(str, paths)], check=True)
                members, objects = MODULE._archive_objects(archive, root, expected)
                self.assertEqual(set(members), set(expected))
                self.assertEqual(dict(objects), {p: common._sha256_file(p) for p in paths})
                if defect is None:
                    continue
                if defect == "missing member":
                    subprocess.run(["ar", "d", str(archive), paths[0].name], check=True)
                elif defect == "duplicate member":
                    subprocess.run(["ar", "q", str(archive), str(paths[0])], check=True)
                elif defect == "foreign member":
                    foreign = root / "foreign_cuda.o"
                    foreign.write_bytes(b"foreign")
                    subprocess.run(["ar", "q", str(archive), str(foreign)], check=True)
                elif defect == "missing object":
                    paths[0].unlink()
                else:
                    paths[0].write_bytes(b"mismatch")
                with self.assertRaises(common.EvidenceError):
                    MODULE._archive_objects(archive, root, expected)

    def test_inspection_enforces_exact_zero_resource_host_glue_pairs(self):
        pairs = {
            "arrow_cuda.o": "kernels/cuda/arrow.cu",
            "device_memory_cuda.o": "kernels/cuda/resources/device_memory.cu",
            "helmert_plan_cuda.o": "kernels/cuda/operations/helmert_plan.cu",
        }
        empty = "Fatbin elf code:\narch = sm_89\nResource usage:\n Common:\n GLOBAL:0\n"
        elf = "64-bit ELF: type=ET_EXEC, sm=89\nindex value size info other shndx name\n0 0 0x80 0x12 0 1 kernel\n"
        sass = "code for sm_89\nFunction : kernel\n/*0000*/ EXIT ;\n"
        for member, source in pairs.items():
            cases = [(None, source), *[("cross source", s) for s in pairs.values() if s != source]]
            cases += [(name, source) for name in ("cross member", "nonzero common", "functions", "empty route")]
            for defect, selected_source in cases:
                with self.subTest(member=member, defect=defect), tempfile.TemporaryDirectory() as directory:
                    output = empty
                    selected_member = member
                    if defect == "cross member":
                        selected_member = "foreign_cuda.o"
                    elif defect == "nonzero common":
                        output = empty.replace("GLOBAL:0", "GLOBAL:1")
                    elif defect == "functions":
                        output += " Function kernel:\n REG:1 STACK:0 SHARED:0 LOCAL:0\n"
                    elif defect == "empty route":
                        selected_member, selected_source = "route_cuda.o", "kernels/cuda/operations/route.cu"
                    has_function = defect == "functions"
                    outputs = {"--dump-resource-usage": output,
                               "--dump-elf": elf if has_function else elf.split("0 0 0x80")[0],
                               "--dump-sass": sass if has_function else "code for sm_89\n",
                               "--list-elf": "ELF file 1: glue.sm_89.cubin", "--list-ptx": "PTX file 1: glue.sm_89.ptx"}
                    path = pathlib.Path(directory) / selected_member
                    path.write_bytes(b"object")
                    tool = pathlib.Path(directory) / "cuobjdump"
                    tool.write_bytes(b"inspection tool identity")
                    with (
                        mock.patch.object(resources, "_command", side_effect=lambda cmd: mock.Mock(stdout=outputs[cmd[1]])),
                        mock.patch.object(resources.resource_inspection, "_command", side_effect=lambda cmd: outputs[cmd[1]]),
                    ):
                        if defect:
                            with self.assertRaises(common.EvidenceError):
                                resources._inspect_object(path, selected_source, common._sha256_file(path), tool)
                        else:
                            record = resources._inspect_object(path, selected_source, common._sha256_file(path), tool)
                            self.assertEqual(record["device_function_policy"], "host-glue-no-device-functions")
                            self.assertEqual(record["architectures"], [{"architecture": "sm_89", "common": {"GLOBAL": 0}, "functions": []}])

    def test_build_object_architectures_must_match_resolved_contract(self):
        record = {
            "member": "arrow_cuda.o",
            "architectures": [{"architecture": "sm_89"}],
        }
        resources._require_expected_sass_architectures(
            record, {"sass_architectures": ["sm_89"]}
        )
        with self.assertRaisesRegex(
            common.EvidenceError,
            "set CUGEO_PROJ_CUDA_ARCHS to the exact value used for this build",
        ):
            resources._require_expected_sass_architectures(
                record, {"sass_architectures": ["sm_75", "sm_89"]}
            )

    def test_cuda_12_7_default_evidence_omits_sm_100(self):
        manifests = MODULE._production_manifests()
        nvcc = pathlib.Path("/tmp/nvcc")

        def tool_identity(path, version_arguments):
            self.assertEqual(["--version"], version_arguments)
            return {
                "path": str(path),
                "sha256": "a" * 64,
                "version_output": "Cuda compilation tools, release 12.7, V12.7.0",
            }

        with (
            mock.patch.dict(MODULE.os.environ, {}, clear=True),
            mock.patch.dict(
                MODULE._compiler_contract.__globals__, {"_tool_identity": tool_identity}
            ),
        ):
            compiler = MODULE._compiler_contract(manifests, nvcc)

        self.assertEqual(
            ["sm_75", "sm_89", "sm_90"], compiler["sass_architectures"]
        )
        self.assertEqual("compute_75", compiler["ptx_architecture"])
        self.assertNotIn("arch=compute_100,code=sm_100", compiler["resolved_options"])

    def test_explicit_evidence_architectures_are_not_default_filtered(self):
        manifests = MODULE._production_manifests()
        nvcc = pathlib.Path("/tmp/nvcc")
        override = MODULE.CUDA_BUILD_CONTRACT["architectures"][
            "environment_override"
        ]

        def tool_identity(path, version_arguments):
            return {
                "path": str(path),
                "sha256": "a" * 64,
                "version_output": "Cuda compilation tools, release 12.7, V12.7.0",
            }

        with (
            mock.patch.dict(MODULE.os.environ, {override: "100"}, clear=True),
            mock.patch.dict(
                MODULE._compiler_contract.__globals__, {"_tool_identity": tool_identity}
            ),
        ):
            compiler = MODULE._compiler_contract(manifests, nvcc)

        self.assertEqual(["sm_100"], compiler["sass_architectures"])
        self.assertEqual("compute_100", compiler["ptx_architecture"])

    def test_collector_validates_before_publishing(self):
        expected = MODULE._expected_objects(MODULE._production_manifests())
        glue = {"arrow_cuda.o", "device_memory_cuda.o", "helmert_plan_cuda.o"}
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            library, archive = root / "lib.so", root / "cuda.a"
            library.write_bytes(b"library")
            objects = []
            for member in expected:
                obj = root / member
                obj.write_bytes(member.encode())
                objects.append(obj)
            subprocess.run(["ar", "qc", str(archive), *map(str, objects)], check=True)
            nvcc, ptxas, cuobjdump = (root / name for name in ("nvcc", "ptxas", "cuobjdump"))
            for tool in (nvcc, ptxas, cuobjdump):
                tool.write_bytes(b"tool")
            output = root / "evidence.json"
            malformed = False
            real_command = common._command

            def inspection(args):
                option, path = args[1], pathlib.Path(args[-1])
                host = path.name in glue
                resource = "Fatbin elf code:\narch = sm_89\nResource usage:\n Common:\n GLOBAL:0\n"
                if not host:
                    resource += " Function kernel:\n REG:1 STACK:0 SHARED:0 LOCAL:0\n"
                if option == "--dump-resource-usage":
                    return resource
                if option == "--dump-elf":
                    return "64-bit ELF: type=ET_EXEC, sm=89\nindex value size info other shndx name\n" + ("" if host else "0 0 0x80 0x12 0 1 kernel\n")
                if option == "--dump-sass":
                    return "code for sm_89\n" + ("" if host else "Function : kernel\n/*0000*/ EXIT ;\n")
                return {"--list-elf": "ELF file 1: a.sm_89.cubin", "--list-ptx": "PTX file 1: a.sm_89.ptx"}[option]

            def command(args, **kwargs):
                if args[0] == "git":
                    return real_command(args, **kwargs)
                if args[1] == "--version":
                    value = "" if malformed and pathlib.Path(args[0]) == cuobjdump else "Cuda compilation tools, release 12.7, V12.7.0"
                elif pathlib.Path(args[0]) == cuobjdump:
                    value = inspection(args)
                else:
                    pathlib.Path(args[-1]).write_bytes(b"diagnostic")
                    value = "ptxas info : Compiling entry function 'kernel' for 'sm_89'\nptxas info : Function properties for kernel\n0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info : Used 1 registers\n"
                return subprocess.CompletedProcess(args, 0, stdout=value)

            argv = ["collector", "--library", str(library), "--archive", str(archive), "--object-dir", str(root), "--nvcc", str(nvcc), "--cuobjdump", str(cuobjdump), "--allow-dirty", "--output", str(output)]
            with (mock.patch.object(sys, "argv", argv),
                  mock.patch.dict(MODULE.os.environ, {"CUGEO_PROJ_CUDA_ARCHS": "89"}),
                  mock.patch.object(MODULE, "_command", side_effect=command),
                  mock.patch.object(common, "_command", side_effect=command),
                  mock.patch.object(resources, "_command", side_effect=command),
                  mock.patch.object(resources.resource_inspection, "_command", side_effect=inspection),
                  contextlib.redirect_stderr(io.StringIO()) as errors):
                self.assertEqual(MODULE.main(), 2)
                record = json.loads(output.read_text())
                jsonschema.Draft202012Validator(json.loads(MODULE.SCHEMA_PATH.read_text())).validate(record)
                self.assertFalse(record["passed"])
                output.unlink()
                malformed = True
                self.assertEqual(MODULE.main(), 1)
                self.assertFalse(output.exists())
                self.assertIn("version_output", errors.getvalue())

                del argv[-2:]
                malformed = False
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(MODULE.main(), 2)
                record = json.loads(stdout.getvalue())
                jsonschema.Draft202012Validator(json.loads(MODULE.SCHEMA_PATH.read_text())).validate(record)
                self.assertFalse(record["passed"])
                malformed = True
                errors.seek(0)
                errors.truncate()
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(MODULE.main(), 1)
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("version_output", errors.getvalue())

    def test_schema_requires_live_preparation_for_a_passing_record(self):
        schema = json.loads(
            (ROOT / "schemas/cuda-build-evidence.schema.json").read_text()
        )
        validator = jsonschema.Draft202012Validator(schema)
        digest = "a" * 64
        file_identity = {"path": "/tmp/a", "sha256": digest, "size_bytes": 1}
        tool_identity = {
            "path": "/tmp/tool",
            "sha256": digest,
            "version_output": "v1",
        }
        resource = {
            "member": "a_cuda.o",
            "path": "/tmp/a_cuda.o",
            "source": "kernels/cuda/a.cu",
            "device_function_policy": "required",
            "sha256": digest,
            "archive_member_sha256": digest,
            "size_bytes": 1,
            "resource_command": [
                "cuobjdump",
                "--dump-resource-usage",
                "a_cuda.o",
            ],
            "resource_output_sha256": digest,
            "resource_output": "facts",
            "elf_output_sha256": digest,
            "sass_output_sha256": digest,
            "sass_code_sha256": digest,
            "ptxas_diagnostic": {
                "command": ["nvcc", "-c", "a.cu", "-o", "<diagnostic-object>"],
                "output_sha256": digest,
                "output": "ptxas facts",
                "diagnostic_object_sha256": digest,
                "elf_output_sha256": digest,
                "sass_output_sha256": digest,
                "sass_code_sha256": digest,
            },
            "elf_images": ["a.sm_89.cubin"],
            "ptx_images": ["a.sm_89.ptx"],
            "architectures": [
                {
                    "architecture": "sm_89",
                    "common": {},
                    "functions": [
                        {
                            "name": "kernel",
                            "resources": {
                                "REG": 1,
                                "STACK": 0,
                                "SHARED": 0,
                                "LOCAL": 0,
                                "CODE": 128,
                                "SPILL_LOAD": 0,
                                "SPILL_STORE": 0,
                            },
                        }
                    ],
                }
            ],
        }
        record = {
            "schema": "cugeo.proj.cuda-build-evidence.v1",
            "passed": False,
            "identity": {
                "commit": "b" * 40,
                "working_tree_status": " M build.rs",
                "source_bundle": {
                    "sha256": digest,
                    "members": [{"path": "build.rs", "sha256": digest}],
                },
                "library": file_identity,
                "archive": {**file_identity, "members": ["a_cuda.o"]},
                "compiler": {
                    "nvcc": tool_identity,
                    "ptxas": tool_identity,
                    "resolved_options": ["-O3"],
                    "sass_architectures": ["sm_89"],
                    "ptx_architecture": "compute_89",
                },
                "cuobjdump": tool_identity,
            },
            "measurement_boundaries": {
                "preparation": "wall",
                "compiled_resources": "static",
                "steady_state_kernel_timing": "absent",
            },
            "preparation": {
                "measured": False,
                "reason": "resources only",
                "steady_state_gate_included": False,
            },
            "compiled_resources": {
                "complete": True,
                "observed_sass_architectures": ["sm_89"],
                "production_manifests": [
                    {
                        "artifact_id": "cuda-c-a-v1",
                        "path": "artifacts/cuda/a_manifest.json",
                        "sha256": digest,
                        "object_members": ["a_cuda.o"],
                    }
                ],
                "objects": [resource],
            },
        }
        validator.validate(record)
        invalid_code = copy.deepcopy(record)
        invalid_code["compiled_resources"]["objects"][0]["architectures"][0]["functions"][0]["resources"]["CODE"] = 0
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(invalid_code)
        pairs = {
            "arrow_cuda.o": "kernels/cuda/arrow.cu",
            "device_memory_cuda.o": "kernels/cuda/resources/device_memory.cu",
            "helmert_plan_cuda.o": "kernels/cuda/operations/helmert_plan.cu",
        }
        for member, source in pairs.items():
            host_glue = copy.deepcopy(record)
            host_resource = host_glue["compiled_resources"]["objects"][0]
            host_resource.update(member=member, source=source, device_function_policy="host-glue-no-device-functions")
            host_resource["architectures"][0].update(common={"GLOBAL": 0}, functions=[])
            validator.validate(host_glue)
            cases = [("cross source", s) for s in pairs.values() if s != source]
            cases += [("cross member", m) for m in pairs if m != member]
            cases += [(name, None) for name in ("nonzero common", "functions", "required policy", "empty route")]
            for defect, replacement in cases:
                with self.subTest(member=member, defect=defect, replacement=replacement):
                    invalid = copy.deepcopy(host_glue)
                    obj = invalid["compiled_resources"]["objects"][0]
                    if defect == "cross source":
                        obj["source"] = replacement
                    elif defect == "cross member":
                        obj["member"] = replacement
                    elif defect == "nonzero common":
                        obj["architectures"][0]["common"]["GLOBAL"] = 1
                    elif defect == "functions":
                        obj["architectures"][0]["functions"] = copy.deepcopy(resource["architectures"][0]["functions"])
                    elif defect == "required policy":
                        obj["device_function_policy"] = "required"
                        obj["architectures"][0]["functions"] = copy.deepcopy(resource["architectures"][0]["functions"])
                    else:
                        obj.update(member="route_cuda.o", source="kernels/cuda/operations/route.cu", device_function_policy="required")
                    with self.assertRaises(jsonschema.ValidationError):
                        validator.validate(invalid)
        record["passed"] = True
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(record)
        distribution = {"raw_ns": [1] * 21, "median_ns": 1, "p97_5_ns": 1}
        record["identity"]["working_tree_status"] = ""
        record["preparation"] = {
            "measured": True, "timer": "time.perf_counter_ns wall time",
            "cuda_module_loading": "EAGER", "warmup_processes": 5,
            "sample_processes": 21, "context_establishment": distribution,
            "module_registration_and_load": distribution,
            "operations": [{"profile": "p", "direction": "forward", "artifact_ids": ["cuda-c-a"],
                            "plan_create_crs": distribution, "prepare_cuda": distribution,
                            "workspace_create": distribution, "total": distribution}],
            "gpu": {}, "steady_state_gate_included": False,
        }
        validator.validate(record)


if __name__ == "__main__":
    unittest.main()
