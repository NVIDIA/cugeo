# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile narrow mirror checks against the actual installed public header."""

import json
import os

RECORDS = {
    "Error": ("cugeo_raster_error", "abi_size code message"),
    "Raster": ("cugeo_raster_raster", "abi_size dtype data extent_bytes width height bands row_stride_bytes pixel_stride_bytes band_stride_bytes"),
    "WarpOptions": ("cugeo_raster_warp_options", "abi_size source_width source_height destination_width destination_height bands dtype interpolation destination_to_source has_source_nodata reserved source_nodata output_fill nodata_policy invalid_output_policy"),
    "LayoutCopyIo": ("cugeo_raster_layout_copy_io_v1", "abi_size flags source_residency destination_residency source destination reserved"),
    "LayoutCopyReceipt": ("cugeo_raster_layout_copy_receipt_v1", "abi_size flags source_layout destination_layout source_residency destination_residency backend path logical_bytes output_bytes conversion_bytes copy_bytes allocation_count allocated_bytes host_to_device_transfer_bytes device_to_host_transfer_bytes device_to_device_copy_bytes execution_time_ns reserved"),
    "WarpIo": ("cugeo_raster_warp_io", "abi_size reserved source destination source_validity source_validity_bytes destination_validity destination_validity_bytes status status_bytes destination_x destination_y"),
}


def write(directory):
    c = ['#include <cugeo/raster/example.h>', '#include <stddef.h>', '#include <stdio.h>',
         '_Static_assert(sizeof(cugeo_raster_error_code) == sizeof(uint32_t), "error code ABI");',
         'static cugeo_raster_error_code (*copy_signature)(const cugeo_raster_layout_copy_io_v1*, cugeo_raster_layout_copy_receipt_v1*, cugeo_raster_error*) = cugeo_raster_layout_copy_host_v1;',
         'static cugeo_raster_error_code (*create_signature)(const cugeo_raster_warp_options*, cugeo_raster_plan**, cugeo_raster_error*) = cugeo_raster_plan_create;',
         'static void (*release_signature)(cugeo_raster_plan*) = cugeo_raster_plan_release;',
         'static cugeo_raster_error_code (*warp_signature)(const cugeo_raster_plan*, const cugeo_raster_warp_io*, cugeo_raster_error*) = cugeo_raster_warp_host;',
         'static cugeo_raster_error_code (*example_signature)(const cugeo_raster_raster*, const cugeo_raster_raster*, const cugeo_raster_raster*, uint8_t*, size_t, cugeo_raster_error*) = cugeo_raster_example_copy_shift_host;',
         'int main(void) {', '(void)copy_signature; (void)create_signature; (void)release_signature; (void)warp_signature; (void)example_signature;']
    rust = ['#[allow(dead_code)] mod abi { include!(env!("CUGEO_RASTER_EXAMPLE_ABI")); }',
            'use std::mem::{size_of, align_of, offset_of};', 'use std::ffi::c_void;', 'fn main() {',
            'let _: unsafe extern "C" fn(*const abi::LayoutCopyIo, *mut abi::LayoutCopyReceipt, *mut abi::Error) -> u32 = abi::cugeo_raster_layout_copy_host_v1;',
            'let _: unsafe extern "C" fn(*const abi::WarpOptions, *mut *mut c_void, *mut abi::Error) -> u32 = abi::cugeo_raster_plan_create;',
            'let _: unsafe extern "C" fn(*mut c_void) = abi::cugeo_raster_plan_release;',
            'let _: unsafe extern "C" fn(*const c_void, *const abi::WarpIo, *mut abi::Error) -> u32 = abi::cugeo_raster_warp_host;']
    for name, (ctype, fields) in RECORDS.items():
        c += [f'printf("{name}.size=%zu\\n", sizeof({ctype}));',
              f'printf("{name}.align=%zu\\n", _Alignof({ctype}));']
        rust += [f'println!("{name}.size={{}}", size_of::<abi::{name}>());',
                 f'println!("{name}.align={{}}", align_of::<abi::{name}>());']
        for field in fields.split():
            c += [f'printf("{name}.{field}=%zu\\n", offsetof({ctype}, {field}));']
            rust += [f'println!("{name}.{field}={{}}", offset_of!(abi::{name}, {field}));']
    c += ['return 0;', '}']
    rust += ['}']
    (directory / 'layout.c').write_text('\n'.join(c)+'\n')
    (directory / 'layout.rs').write_text('\n'.join(rust)+'\n')


def parse(text):
    result = {}
    for line in text.splitlines():
        key, separator, value = line.partition('=')
        if not separator or key in result:
            raise ValueError('unrecognized or duplicate layout output')
        result[key] = int(value)
    expected = {f'{name}.{field}' for name, (_, fields) in RECORDS.items()
                for field in ['size', 'align', *fields.split()]}
    if result.keys() != expected:
        raise ValueError('missing or unexpected installed layout checks')
    return result


def ownership(run, source, binary):
    observer = run.work/'ownership.so'
    report = run.work/'ownership.json'
    run.run([os.environ.get('CC', 'cc'), '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic',
             '-shared', '-fPIC', '-I'+str(run.prefix/'include'),
             source/'consumers/ownership.c', '-ldl', '-o', observer], 'compile-ownership')
    env = dict(run.env, LD_PRELOAD=str(observer), CUGEO_RASTER_EXAMPLE_OWNERSHIP_REPORT=str(report))
    run.run([binary, run.work/'ownership-analytic.json'], 'ownership', env=env)
    packet = json.loads(report.read_text())
    if not packet['created'] or packet['live'] or packet['created'] != packet['released']:
        raise ValueError('unreleased public core plan ownership')
    return packet
