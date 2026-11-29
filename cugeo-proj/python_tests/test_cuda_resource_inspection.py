# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import unittest

from tools import cuda_resource_inspection as resources


# cuobjdump 13.5.37 symbol table and function headers from a CUDA 13.4.92 object.
TYPED_ELF = """64-bit ELF: type=ET_EXEC, ABI=8, sm=89, toolkit=13.4, flags=0x6005904
.section .symtab
   Num            Value             Size  Type          Bind    Vis        Other                                Ndx  Name
     0                0                0  NOTYPE        LOCAL   DEFAULT    -                                      0  (null)
   0x1                0                0  SECTION       LOCAL   DEFAULT    -                                    0x5  .note.nv.tkinfo
   0x2                0                0  SECTION       LOCAL   DEFAULT    -                                    0x6  .note.nv.cuinfo
   0x3                0           0x2180  FUNC          LOCAL   DEFAULT    ENTRY                               0x17  _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh
   0x4                0                0  SECTION       LOCAL   DEFAULT    -                                   0x17  .text._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh
   0x5                0                0  SECTION       LOCAL   DEFAULT    -                                   0x1b  .nv.global.init
   0x6                0             0x90  OBJECT        LOCAL   DEFAULT    -                                   0x1b  __cudart_i2opi_d
   0x7                0                0  SECTION       LOCAL   DEFAULT    -                                   0x10  .nv.constant4
   0x8                0                0  SECTION       LOCAL   DEFAULT    -                                   0x11  .nv.constant2._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh
   0x9            0xe40            0x620  FUNC          LOCAL   DEFAULT    -                                   0x17  $__internal_0_$__cuda_sm20_div_rn_f64_full
   0xa           0x1460            0x2c0  FUNC          LOCAL   DEFAULT    -                                   0x17  $__internal_1_$__cuda_sm20_dsqrt_rn_f64_mediumpath_v1
   0xb           0x1720            0xa60  FUNC          LOCAL   DEFAULT    -                                   0x17  $_ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh$__internal_trig_reduction_slowpathd
   0xc                0                0  SECTION       LOCAL   DEFAULT    -                                   0x12  .nv.constant0._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh
   0xd                0           0x5f00  FUNC          LOCAL   DEFAULT    ENTRY                               0x18  _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization
   0xe                0                0  SECTION       LOCAL   DEFAULT    -                                   0x18  .text._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization
   0xf                0                0  SECTION       LOCAL   DEFAULT    -                                   0x13  .nv.constant2._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization
  0x10           0x48b0            0x2c0  FUNC          LOCAL   DEFAULT    -                                   0x18  $__internal_2_$__cuda_sm20_dblrcp_rn_slowpath_v3
  0x11           0x4b70            0x680  FUNC          LOCAL   DEFAULT    -                                   0x18  $__internal_3_$__cuda_sm20_div_rn_f64_full
  0x12           0x51f0            0x2e0  FUNC          LOCAL   DEFAULT    -                                   0x18  $__internal_4_$__cuda_sm20_dsqrt_rn_f64_mediumpath_v1
  0x13           0x54d0            0xa30  FUNC          LOCAL   DEFAULT    -                                   0x18  $_ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization$__internal_trig_reduction_slowpathd
  0x14                0                0  SECTION       LOCAL   DEFAULT    -                                   0x14  .nv.constant0._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization
  0x15                0           0x1300  FUNC          LOCAL   DEFAULT    ENTRY                               0x19  _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971526geocentric_validity_kernelE18DeviceGeocentricIo
  0x16                0                0  SECTION       LOCAL   DEFAULT    -                                   0x19  .text._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971526geocentric_validity_kernelE18DeviceGeocentricIo
  0x17                0                0  SECTION       LOCAL   DEFAULT    -                                   0x15  .nv.constant0._ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971526geocentric_validity_kernelE18DeviceGeocentricIo
  0x18                0           0x1000  FUNC          LOCAL   DEFAULT    ENTRY                               0x1a  _Z26cugeo_proj_validity_kernel20cugeo_proj_device_io
  0x19                0                0  SECTION       LOCAL   DEFAULT    -                                   0x1a  .text._Z26cugeo_proj_validity_kernel20cugeo_proj_device_io
  0x1a                0                0  SECTION       LOCAL   DEFAULT    -                                   0x16  .nv.constant0._Z26cugeo_proj_validity_kernel20cugeo_proj_device_io
  0x1b                0                0  SECTION       LOCAL   DEFAULT    -                                    0x4  .debug_frame
  0x1c                0                0  SECTION       LOCAL   DEFAULT    -                                    0xc  .nv.callgraph
  0x1d                0                0  SECTION       LOCAL   DEFAULT    -                                    0xd  .nv.rel.action
"""
TYPED_RESOURCE = """
Fatbin ptx code:
================
arch = sm_89
code version = [9,4]
host = linux
compile_size = 64bit
compressed
ptxasOptions =

Fatbin elf code:
================
arch = sm_89
code version = [1,8]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:144 CONSTANT[4]:8
 Function _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh:
  REG:36 STACK:40 SHARED:0 LOCAL:0 CONSTANT[2]:120 CONSTANT[0]:896 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization:
  REG:48 STACK:40 SHARED:0 LOCAL:0 CONSTANT[2]:304 CONSTANT[0]:892 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971526geocentric_validity_kernelE18DeviceGeocentricIo:
  REG:24 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:776 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z26cugeo_proj_validity_kernel20cugeo_proj_device_io:
  REG:28 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:680 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
TYPED_SASS = """	code for sm_89
		Function : _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971537projected_geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIoPKdS3_PKh
	.headerflags	@"EF_CUDA_SM89 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM89)"
		Function : _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971527geocentric_transform_kernelE29cugeo_proj_geocentric_plan_v118DeviceGeocentricIodd23GeocentricNormalization
	.headerflags	@"EF_CUDA_SM89 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM89)"
		Function : _ZN46_GLOBAL__N__9e0cdefb_13_geocentric_cu_82be971526geocentric_validity_kernelE18DeviceGeocentricIo
	.headerflags	@"EF_CUDA_SM89 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM89)"
		Function : _Z26cugeo_proj_validity_kernel20cugeo_proj_device_io
	.headerflags	@"EF_CUDA_SM89 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM89)"
"""


class CudaResourceInspectionTest(unittest.TestCase):
    def test_stable_ptxas_log_omits_only_compile_duration(self):
        first = """ptxas info    : Function properties for exact_kernel
ptxas info    : Compile time = 65.986 ms
ptxas info    : Used 37 registers
"""
        second = first.replace("65.986", "71.204")
        self.assertEqual(
            resources.stable_ptxas_log(first), resources.stable_ptxas_log(second)
        )

    def test_ptxas_parser_keeps_architecture_and_exact_symbol(self):
        output = """
ptxas info    : Compiling entry function 'kernel_a' for 'sm_89'
ptxas info    : Function properties for kernel_a
    40 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 37 registers, 40 bytes cumulative stack size
"""
        self.assertEqual(
            resources.parse_ptxas_verbose(output),
            {
                "sm_89": {
                    "kernel_a": {
                        "registers": 37,
                        "stack_bytes": 40,
                        "spill_store_bytes": 16,
                        "spill_load_bytes": 24,
                    }
                }
            },
        )

    def test_elf_and_sass_parsers_preserve_symbol_code_and_local_access(self):
        elf = """
64-bit ELF: type=ET_EXEC, ABI=8, sm=89, toolkit=13.1
 index           value           size      info    other  shndx    name
 0xe               0            0x80      0x12     0x10   0x10     kernel_a
"""
        sass = """
 code for sm_89
        Function : kernel_a
        /*0000*/ LDL.64 R8, [R1] ;
        /*0010*/ STL.128 [R1], R8 ;
"""
        self.assertEqual(
            resources.parse_elf_code_sizes(elf), {"sm_89": {"kernel_a": 128}}
        )
        self.assertEqual(
            resources.parse_sass_local_accesses(sass)["sm_89"]["kernel_a"],
            {"spill_load_bytes": 8, "spill_store_bytes": 16},
        )

    def test_typed_elf_preserves_entry_internal_and_architecture_identity(self):
        sizes = resources.parse_elf_code_sizes(TYPED_ELF)["sm_89"]
        parsed = resources.parse_resource_usage(TYPED_RESOURCE)
        enriched = resources.enrich_function_resources(parsed, TYPED_ELF, TYPED_SASS)
        self.assertEqual([f["resources"]["CODE"] for f in enriched[0]["functions"]], [8576, 24320, 4864, 4096])
        self.assertEqual(list(sizes.values()), [8576, 1568, 704, 2656, 24320, 704, 1664, 736, 2608, 4864, 4096])
        self.assertEqual(sizes["$__internal_0_$__cuda_sm20_div_rn_f64_full"], 1568)
        self.assertEqual(sizes["$__internal_4_$__cuda_sm20_dsqrt_rn_f64_mediumpath_v1"], 736)
        self.assertNotIn("__cudart_i2opi_d", sizes)
        other = TYPED_ELF.replace("sm=89", "sm=90").replace("0x2180", "0x2200")
        both = resources.parse_elf_code_sizes(TYPED_ELF + other)
        first = enriched[0]["functions"][0]["name"]
        self.assertEqual(both["sm_89"][first], 8576)
        self.assertEqual(both["sm_90"][first], 8704)

    def test_exact_joins_reject_missing_zero_unsupported_and_ambiguous_evidence(self):
        parsed = resources.parse_resource_usage(TYPED_RESOURCE)
        resources.enrich_function_resources(copy.deepcopy(parsed), TYPED_ELF, TYPED_SASS)
        symbol = parsed[0]["functions"][0]["name"]
        row = next(line for line in TYPED_ELF.splitlines() if line.rstrip().endswith(" " + symbol))
        for name, elf, sass in (
            ("missing ELF", TYPED_ELF.replace(row, ""), TYPED_SASS),
            ("zero ELF", TYPED_ELF.replace("0x2180", "0x0"), TYPED_SASS),
            ("unsupported ELF", TYPED_ELF.replace("Num", "Unknown"), TYPED_SASS),
            ("non-FUNC ELF", TYPED_ELF.replace(row, row.replace("FUNC", "OBJECT")), TYPED_SASS),
            ("wrong symbol", TYPED_ELF.replace(row, row + "_other"), TYPED_SASS),
            ("wrong ELF arch", TYPED_ELF.replace("sm=89", "sm=90"), TYPED_SASS),
            ("duplicate ELF symbol", TYPED_ELF + row + "\n", TYPED_SASS),
            ("duplicate ELF image", TYPED_ELF + TYPED_ELF, TYPED_SASS),
            ("missing SASS", TYPED_ELF, TYPED_SASS.replace(symbol, symbol + "_other")),
            ("empty SASS", TYPED_ELF, ""),
            ("wrong SASS arch", TYPED_ELF, TYPED_SASS.replace("sm_89", "sm_90")),
            ("duplicate SASS function", TYPED_ELF, TYPED_SASS + "Function : " + symbol + "\n"),
            ("duplicate SASS image", TYPED_ELF, TYPED_SASS + TYPED_SASS),
        ):
            with self.subTest(defect=name), self.assertRaises(resources.ResourceEvidenceError):
                resources.enrich_function_resources(copy.deepcopy(parsed), elf, sass)

    def test_same_architecture_disjoint_images_are_ambiguous(self):
        parsed = resources.parse_resource_usage(TYPED_RESOURCE)
        resources.enrich_function_resources(copy.deepcopy(parsed), TYPED_ELF, TYPED_SASS)
        other_elf = TYPED_ELF.replace("  _", "  other__").replace("  $", "  other_$")
        other_sass = TYPED_SASS.replace("Function : ", "Function : other_")
        other_resources = resources.parse_resource_usage(
            TYPED_RESOURCE.replace(" Function ", " Function other_")
        )
        resources.enrich_function_resources(other_resources, other_elf, other_sass)
        for parse, first, second in (
            (resources.parse_elf_code_sizes, TYPED_ELF, other_elf),
            (resources.parse_sass_local_accesses, TYPED_SASS, other_sass),
        ):
            self.assertTrue(set(parse(first)["sm_89"]).isdisjoint(parse(second)["sm_89"]))
        for kind, elf, sass in (
            ("ELF", TYPED_ELF + other_elf, TYPED_SASS),
            ("SASS", TYPED_ELF, TYPED_SASS + other_sass),
        ):
            with self.subTest(kind=kind), self.assertRaises(resources.ResourceEvidenceError):
                resources.enrich_function_resources(copy.deepcopy(parsed), elf, sass)

    def test_resource_function_and_architecture_identity_is_unambiguous(self):
        parsed = resources.parse_resource_usage(TYPED_RESOURCE)
        resources.enrich_function_resources(copy.deepcopy(parsed), TYPED_ELF, TYPED_SASS)
        duplicated_function = copy.deepcopy(parsed)
        duplicated_function[0]["functions"].append(copy.deepcopy(parsed[0]["functions"][0]))
        for invalid in (parsed + copy.deepcopy(parsed), duplicated_function):
            with self.subTest(resources=invalid), self.assertRaises(resources.ResourceEvidenceError):
                resources.enrich_function_resources(invalid, TYPED_ELF, TYPED_SASS)


if __name__ == "__main__":
    unittest.main()
