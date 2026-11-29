// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust SIMT WGS84/UTM kernels: an independent Karney forward lane and a
//! Poder/Engsager forward/inverse lane.

use cuda_core::simt::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};
use std::ffi::c_void;

mod adapter;
mod azimuthal;
mod conformal;
#[path = "generated/cuda_argument_layouts.rs"]
mod cuda_argument_layouts;
mod cylindrical;
mod equal_area;
mod operations;
mod repair;
mod sinu_robin;
mod specialized;
mod tmerc;
#[path = "generated/utm_coefficients.rs"]
mod utm_coefficients;
mod world;

const A: f64 = 6_378_137.0;
const F: f64 = 1.0 / 298.257_223_563;
const K0: f64 = 0.9996;

// These host-facing layouts mirror include/cugeo/proj/proj.h ABI 2.  The experiment
// deliberately keeps them here rather than adding a Rust-specific public API:
// a future backend selection can lower the existing C descriptor into the
// compact by-value packet consumed by the Rust kernel.
#[repr(C)]
#[derive(Clone, Copy)]
struct CugeoProjBuffer {
    abi_size: u32,
    reserved: u32,
    data: *mut c_void,
    extent_bytes: usize,
    offset_bytes: usize,
    stride_bytes: usize,
    count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CugeoProjBitmap {
    abi_size: u32,
    reserved: u32,
    data: *mut u8,
    extent_bytes: usize,
    bit_offset: usize,
    count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CugeoProjStatus {
    abi_size: u32,
    reserved: u32,
    data: *mut u8,
    extent_bytes: usize,
    offset_bytes: usize,
    stride_bytes: usize,
    count: usize,
}

#[repr(C)]
struct CugeoProjTransformIo {
    abi_size: u32,
    reserved: u32,
    x: CugeoProjBuffer,
    y: CugeoProjBuffer,
    out_x: CugeoProjBuffer,
    out_y: CugeoProjBuffer,
    input_validity: *const CugeoProjBitmap,
    output_validity: *mut CugeoProjBitmap,
    status: CugeoProjStatus,
    failure_causes: *mut CugeoProjStatus,
}

const _: () = {
    assert!(core::mem::size_of::<CugeoProjBuffer>() == 48);
    assert!(core::mem::size_of::<CugeoProjBitmap>() == 40);
    assert!(core::mem::size_of::<CugeoProjStatus>() == 48);
    assert!(core::mem::size_of::<CugeoProjTransformIo>() == 272);
};

#[repr(C)]
#[derive(Clone, Copy)]
struct BufferPacket {
    data: u64,
    offset_bytes: u64,
    stride_bytes: u64,
    count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BitmapPacket {
    data: u64,
    bit_offset: u64,
    count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StatusPacket {
    data: u64,
    offset_bytes: u64,
    stride_bytes: u64,
    count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TransformPacket {
    x: BufferPacket,
    y: BufferPacket,
    out_x: BufferPacket,
    out_y: BufferPacket,
    input_validity: BitmapPacket,
    output_validity: BitmapPacket,
    status: StatusPacket,
    has_input_validity: u32,
    has_output_validity: u32,
}

unsafe fn lower_abi(io: &CugeoProjTransformIo) -> TransformPacket {
    let buffer = |value: CugeoProjBuffer| BufferPacket {
        data: value.data as u64,
        offset_bytes: value.offset_bytes as u64,
        stride_bytes: value.stride_bytes as u64,
        count: value.count as u64,
    };
    let bitmap = |value: CugeoProjBitmap| BitmapPacket {
        data: value.data as u64,
        bit_offset: value.bit_offset as u64,
        count: value.count as u64,
    };
    TransformPacket {
        x: buffer(io.x),
        y: buffer(io.y),
        out_x: buffer(io.out_x),
        out_y: buffer(io.out_y),
        input_validity: if io.input_validity.is_null() {
            BitmapPacket {
                data: 0,
                bit_offset: 0,
                count: 0,
            }
        } else {
            bitmap(unsafe { *io.input_validity })
        },
        output_validity: if io.output_validity.is_null() {
            BitmapPacket {
                data: 0,
                bit_offset: 0,
                count: 0,
            }
        } else {
            bitmap(unsafe { *io.output_validity })
        },
        status: StatusPacket {
            data: io.status.data as u64,
            offset_bytes: io.status.offset_bytes as u64,
            stride_bytes: io.status.stride_bytes as u64,
            count: io.status.count as u64,
        },
        has_input_validity: u32::from(!io.input_validity.is_null()),
        has_output_validity: u32::from(!io.output_validity.is_null()),
    }
}

#[device]
unsafe extern "C" {
    fn __nv_fma(left: f64, right: f64, addend: f64) -> f64;
    fn __nv_rsqrt(value: f64) -> f64;
    fn __nv_dmul_rn(a: f64, b: f64) -> f64;
    fn __nv_dadd_rn(a: f64, b: f64) -> f64;
    fn __nv_dadd_rd(a: f64, b: f64) -> f64;
    fn __nv_dadd_ru(a: f64, b: f64) -> f64;
    fn __nv_dsub_rn(a: f64, b: f64) -> f64;
    fn __nv_ddiv_rn(a: f64, b: f64) -> f64;
    fn __nv_sincos(value: f64, sin: *mut f64, cos: *mut f64);
    fn __nv_rint(value: f64) -> f64;
}

/// Rounds to the nearest integer, ties to even.
#[device]
fn round_ties_even(value: f64) -> f64 {
    unsafe { __nv_rint(value) }
}

/// Returns a radian longitude relative to the radian origin with PROJ's wrap allowance.
#[device]
fn normalized_delta_longitude(longitude_degrees: f64, origin_radians: f64) -> f64 {
    let pi = core::f64::consts::PI;
    // Separate rounding preserves the reference's branch at the wrap threshold.
    let delta =
        unsafe { __nv_dsub_rn(__nv_dmul_rn(longitude_degrees, pi / 180.0), origin_radians) };
    if delta.abs() < pi + 1e-12 {
        return delta;
    }
    let shifted = delta + pi;
    shifted - (2.0 * pi) * (shifted / (2.0 * pi)).floor() - pi
}

#[cfg(all(test, feature = "device-tests"))]
mod device_tests;

#[cuda_module]
mod kernels {
    use super::*;

    const ROW_OK: u8 = 0;
    const ROW_NULL_INPUT: u8 = 1;
    const ROW_INVALID_INPUT: u8 = 2;
    const ROW_OUT_OF_DOMAIN: u8 = 3;
    const ROW_NUMERICAL_FAILURE: u8 = 4;

    #[derive(Clone, Copy)]
    struct Coeffs {
        qn: f64,
        cgb: [f64; 6],
        cbg: [f64; 6],
        utg: [f64; 6],
        gtu: [f64; 6],
    }

    #[device]
    fn coefficients() -> Coeffs {
        Coeffs {
            qn: crate::utm_coefficients::QN,
            cgb: crate::utm_coefficients::CGB,
            cbg: crate::utm_coefficients::CBG,
            utg: crate::utm_coefficients::UTG,
            gtu: crate::utm_coefficients::GTU,
        }
    }

    #[device]
    fn central_meridian(zone: u32) -> f64 {
        -183.0 + 6.0 * zone as f64
    }

    #[device]
    fn delta_lon(lon: f64, origin: f64) -> f64 {
        let mut delta = lon - origin;
        while delta >= 180.0 {
            delta -= 360.0;
        }
        while delta < -180.0 {
            delta += 360.0;
        }
        delta
    }

    #[device]
    fn adjust_utm_longitude(mut value: f64) -> f64 {
        let pi = core::f64::consts::PI;
        if value.abs() < pi + 1e-12 {
            return value;
        }
        value += pi;
        value -= multiply::<true>(2.0 * pi, (value / (2.0 * pi)).floor());
        value - pi
    }

    #[device]
    fn prepare_utm(lon: f64, lat: f64, zone: u32, arithmetic: u32) -> (f64, f64, u8) {
        if !lon.is_finite() || !lat.is_finite() {
            return (0.0, 0.0, ROW_INVALID_INPUT);
        }
        let pi = core::f64::consts::PI;
        let mut lambda = lon * (pi / 180.0);
        let mut phi = lat * (pi / 180.0);
        if phi.abs() > pi / 2.0 {
            if ((arithmetic == 3 || arithmetic == 6 || arithmetic == 9) && phi < 0.0)
                || phi.abs() - pi / 2.0 > 1e-12
            {
                return (0.0, 0.0, ROW_OUT_OF_DOMAIN);
            }
            phi = libm::copysign(pi / 2.0, phi);
        }
        if lambda.abs() > 10.0 {
            return (0.0, 0.0, ROW_OUT_OF_DOMAIN);
        }
        lambda = adjust_utm_longitude(lambda);
        lambda = adjust_utm_longitude(unsafe { __nv_dsub_rn(lambda, meridian_radians(zone)) });
        (lambda, phi, ROW_OK)
    }

    #[device]
    fn sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe {
            __nv_sincos(value, &raw mut sin, &raw mut cos);
        }
        (sin, cos)
    }

    // Separate product rounding limits amplification in the complex series.
    #[device]
    fn multiply<const PRECISE: bool>(a: f64, b: f64) -> f64 {
        if PRECISE {
            unsafe { __nv_dmul_rn(a, b) }
        } else {
            a * b
        }
    }

    #[device]
    fn meridian_radians(zone: u32) -> f64 {
        unsafe {
            __nv_dsub_rn(
                __nv_ddiv_rn(
                    multiply::<true>(zone as f64 - 0.5, core::f64::consts::PI),
                    30.0,
                ),
                core::f64::consts::PI,
            )
        }
    }

    // Borges' norm correction: https://arxiv.org/abs/1904.09481 (Algorithm 4).
    #[device]
    fn forward_hypot(x: f64, y: f64, fused: bool) -> f64 {
        let a = x.abs().max(y.abs());
        let b = x.abs().min(y.abs());
        if b <= multiply::<true>(a, f64::from_bits(0x3c90000000000000)) {
            return a + b;
        }
        if fused {
            let delta = a - b;
            return if 2.0 * b >= a {
                unsafe { __nv_fma(2.0 * b, a, multiply::<true>(delta, delta)) }.sqrt()
            } else {
                unsafe { __nv_fma(a, a, multiply::<true>(b, b)) }.sqrt()
            };
        }
        let root = (multiply::<true>(a, a) + multiply::<true>(b, b)).sqrt();
        let residual = if root <= 2.0 * b {
            let delta = root - b;
            multiply::<true>(a, 2.0 * delta - a) + multiply::<true>(delta - 2.0 * (a - b), delta)
        } else {
            let delta = root - a;
            multiply::<true>(2.0 * delta, a - 2.0 * b)
                + (multiply::<true>(4.0 * delta - b, b) + multiply::<true>(delta, delta))
        };
        root - residual / (2.0 * root)
    }

    // c + z*t for a two-word c with |z*t| < |c|, keeping the rounding of c + q.
    #[device]
    fn series_head(c: f64, c_tail: f64, z: f64, t: f64) -> (f64, f64) {
        unsafe {
            let q = __nv_dmul_rn(z, t);
            let s = __nv_dadd_rn(c, q);
            (s, __nv_dadd_rn(__nv_dadd_rn(__nv_dsub_rn(c, s), q), c_tail))
        }
    }

    #[device]
    fn series_product(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        unsafe {
            let h = __nv_dmul_rn(a.0, b.0);
            (
                h,
                __nv_dadd_rn(
                    __nv_fma(a.0, b.0, -h),
                    __nv_fma(a.0, b.1, __nv_dmul_rn(a.1, b.0)),
                ),
            )
        }
    }

    /// `reduce_quadrant` in `utm_trigonometry.cuh`: r = x - k pi/2 as
    /// (rh, rl) and the quadrant k mod 4, for |x| <= `SINCOS_LIMIT`.
    #[device]
    fn reduce_quadrant(x: f64) -> (f64, f64, i32) {
        use crate::utm_coefficients::{HALF_PI_LOW, HALF_PI_MIDDLE};
        use core::f64::consts::{FRAC_PI_2, PI};
        const LANE: f64 = 6_755_399_441_055_744.0;
        unsafe {
            let shifted = __nv_fma(x, 2.0 / PI, LANE);
            let k = __nv_dsub_rn(shifted, LANE);
            let r1 = __nv_fma(-k, FRAC_PI_2, x);
            let t = __nv_dmul_rn(k, HALF_PI_MIDDLE);
            let rh = __nv_dsub_rn(r1, t);
            let rl = __nv_fma(-k, HALF_PI_LOW, __nv_dsub_rn(__nv_dsub_rn(r1, rh), t));
            (rh, rl, shifted.to_bits() as u32 as i32)
        }
    }

    /// `expand_node` in `utm_trigonometry.cuh`: the node's S, sl, C, cl and
    /// d, u, v.
    #[device]
    fn expand_node(rh: f64, rl: f64) -> [f64; 7] {
        use crate::utm_coefficients::{ANGLE_NODES, NODE_COSINE, NODE_SINE};
        const LANE: f64 = 6_755_399_441_055_744.0;
        unsafe {
            let m = rh.abs();
            let dl = if rh < 0.0 { -rl } else { rl };
            let shifted = __nv_fma(m, 128.0, LANE);
            let node = &ANGLE_NODES[shifted.to_bits() as u32 as usize];
            let d = __nv_dsub_rn(m, __nv_dmul_rn(__nv_dsub_rn(shifted, LANE), 0.0078125));
            let z = __nv_dmul_rn(d, d);
            let s3 = __nv_dmul_rn(
                __nv_dmul_rn(d, z),
                __nv_fma(__nv_fma(z, NODE_SINE[2], NODE_SINE[1]), z, NODE_SINE[0]),
            );
            let c2 = __nv_dmul_rn(
                z,
                __nv_fma(
                    __nv_fma(z, NODE_COSINE[2], NODE_COSINE[1]),
                    z,
                    NODE_COSINE[0],
                ),
            );
            [
                node[0],
                node[1],
                node[2],
                node[3],
                d,
                __nv_fma(dl, c2, __nv_dadd_rn(dl, s3)),
                __nv_fma(-dl, d, c2),
            ]
        }
    }

    /// `node_estimate` in `utm_trigonometry.cuh`: sin|r| and cos r.
    #[device]
    fn node_estimate(n: &[f64; 7]) -> (f64, f64) {
        let [sh, sl, ch, cl, d, u, v] = *n;
        unsafe {
            (
                __nv_dadd_rn(sh, __nv_fma(ch, d, __nv_fma(ch, u, __nv_fma(sh, v, sl)))),
                __nv_dadd_rn(ch, __nv_fma(-sh, d, __nv_fma(ch, v, __nv_fma(-sh, u, cl)))),
            )
        }
    }

    /// `node_sincos` in `utm_trigonometry.cuh`: sin|r| and cos r and whether
    /// they are proven correctly rounded.
    #[device]
    fn node_sincos(n: &[f64; 7]) -> (f64, f64, bool) {
        use crate::utm_coefficients::NODE_ERROR;
        let [sh, sl, ch, cl, d, u, v] = *n;
        const FLOOR: f64 = f64::from_bits(0x4000);
        unsafe {
            let ph = __nv_dmul_rn(ch, d);
            let pl = __nv_fma(ch, d, -ph);
            let qh = __nv_dmul_rn(sh, d);
            let ql = __nv_fma(sh, d, -qh);
            let s = __nv_dadd_rn(sh, ph);
            let c = __nv_dsub_rn(ch, qh);
            let s_lo = __nv_dadd_rn(
                __nv_dadd_rn(__nv_dsub_rn(sh, s), ph),
                __nv_dadd_rn(pl, __nv_fma(ch, u, __nv_fma(sh, v, __nv_fma(cl, d, sl)))),
            );
            let c_lo = __nv_dadd_rn(
                __nv_dsub_rn(__nv_dsub_rn(ch, c), qh),
                __nv_dsub_rn(__nv_fma(ch, v, __nv_fma(-sh, u, __nv_fma(-sl, d, cl))), ql),
            );
            let bs = __nv_fma(s, NODE_ERROR, FLOOR);
            let bc = __nv_fma(c, NODE_ERROR, FLOOR);
            let s0 = __nv_dadd_rn(s, __nv_dadd_rd(s_lo, -bs));
            let s1 = __nv_dadd_rn(s, __nv_dadd_ru(s_lo, bs));
            let c0 = __nv_dadd_rn(c, __nv_dadd_rd(c_lo, -bc));
            let c1 = __nv_dadd_rn(c, __nv_dadd_ru(c_lo, bc));
            (s0, c0, s0 == s1 && c0 == c1)
        }
    }

    /// `series_sincos` in `utm_trigonometry.cuh`: sin r and cos r.
    #[device]
    fn series_sincos(rh: f64, rl: f64) -> (f64, f64) {
        use crate::utm_coefficients::{
            COSINE_TAYLOR, COSINE_TAYLOR_TAIL, SINE_TAYLOR, SINE_TAYLOR_TAIL,
        };
        unsafe {
            let zh = __nv_dmul_rn(rh, rh);
            let z = (zh, __nv_fma(rh, rh, -zh));
            let mut ts = SINE_TAYLOR[8];
            let mut tc = COSINE_TAYLOR[7];
            for j in (1..8).rev() {
                ts = __nv_fma(ts, z.0, SINE_TAYLOR[j]);
            }
            for j in (1..7).rev() {
                tc = __nv_fma(tc, z.0, COSINE_TAYLOR[j]);
            }
            let s = series_head(SINE_TAYLOR[0], SINE_TAYLOR_TAIL, z.0, ts);
            let h = series_head(COSINE_TAYLOR[0], COSINE_TAYLOR_TAIL, z.0, tc);
            let ph = __nv_dmul_rn(z.0, h.0);
            let pl = __nv_fma(z.0, h.0, -ph);
            let eh = __nv_dadd_rn(-0.5, ph);
            let e = (
                eh,
                __nv_dadd_rn(
                    __nv_dadd_rn(__nv_dsub_rn(-0.5, eh), ph),
                    __nv_dadd_rn(pl, __nv_fma(z.0, h.1, __nv_dmul_rn(z.1, h.0))),
                ),
            );
            let ys = series_product(z, s);
            let yc = series_product(z, e);
            let wh = __nv_dmul_rn(rh, ys.0);
            let wl = __nv_fma(rh, ys.0, -wh);
            let sh = __nv_dadd_rn(rh, wh);
            let ch = __nv_dadd_rn(1.0, yc.0);
            let sl = __nv_dadd_rn(
                __nv_dadd_rn(__nv_dsub_rn(rh, sh), wh),
                __nv_fma(rh, ys.1, wl),
            );
            let cl = __nv_dadd_rn(__nv_dadd_rn(__nv_dsub_rn(1.0, ch), yc.0), yc.1);
            (
                libm::copysign(__nv_dadd_rn(sh, __nv_fma(rl, ch, sl)), rh),
                __nv_dadd_rn(ch, __nv_fma(-rl, sh, cl)),
            )
        }
    }

    /// sin and cos of the exact binary64 angle, bitwise as the CUDA
    /// `precise_sincos` in `utm_trigonometry.cuh`, which states the contract.
    #[device]
    fn precise_sincos(x: f64, rounded: bool) -> (f64, f64) {
        use crate::utm_coefficients::SINCOS_LIMIT;
        if !(x.abs() <= SINCOS_LIMIT) {
            return sincos(x);
        }
        let (rh, rl, quadrant) = reduce_quadrant(x);
        let n = expand_node(rh, rl);
        let (sin_r, cos_r) = if !rounded {
            node_estimate(&n)
        } else {
            match node_sincos(&n) {
                (sine, cosine, true) => (sine, cosine),
                _ => series_sincos(rh, rl),
            }
        };
        let sin_r = libm::copysign(sin_r, rh);
        let (a, b) = if quadrant & 1 != 0 {
            (cos_r, sin_r)
        } else {
            (sin_r, cos_r)
        };
        (
            if quadrant & 2 != 0 { -a } else { a },
            if (quadrant + 1) & 2 != 0 { -b } else { b },
        )
    }

    #[device]
    fn gatg<const PRECISE: bool>(
        coefficients: &[f64; 6],
        angle: f64,
        cos_2angle: f64,
        sin_2angle: f64,
        fused: bool,
    ) -> f64 {
        let recurrence = 2.0 * cos_2angle;
        let mut previous_2 = 0.0;
        let mut previous_1 = coefficients[5];
        let mut i = 5;
        while i > 0 {
            i -= 1;
            let current = if PRECISE && fused {
                (unsafe { __nv_fma(recurrence, previous_1, -previous_2) }) + coefficients[i]
            } else {
                -previous_2 + multiply::<PRECISE>(recurrence, previous_1) + coefficients[i]
            };
            previous_2 = previous_1;
            previous_1 = current;
        }
        if PRECISE && fused {
            unsafe { __nv_fma(previous_1, sin_2angle, angle) }
        } else {
            angle + multiply::<PRECISE>(previous_1, sin_2angle)
        }
    }

    #[device]
    fn clenshaw_complex<const PRECISE: bool>(
        coefficients: &[f64; 6],
        sin_real: f64,
        cos_real: f64,
        sinh_imaginary: f64,
        cosh_imaginary: f64,
        arithmetic: u32,
    ) -> (f64, f64) {
        let fused = arithmetic >= 4;
        let recurrence_real = multiply::<PRECISE>(2.0 * cos_real, cosh_imaginary);
        let recurrence_imaginary = multiply::<PRECISE>(-2.0 * sin_real, sinh_imaginary);
        let mut h_real = coefficients[5];
        let mut h_imaginary = 0.0;
        let mut previous_real = 0.0;
        let mut previous_imaginary = 0.0;
        let mut i = 5;
        while i > 0 {
            i -= 1;
            let previous_2_real = previous_real;
            let previous_2_imaginary = previous_imaginary;
            previous_real = h_real;
            previous_imaginary = h_imaginary;
            if PRECISE && fused {
                h_real = (unsafe {
                    __nv_fma(
                        -recurrence_imaginary,
                        previous_imaginary,
                        __nv_fma(recurrence_real, previous_real, -previous_2_real),
                    )
                }) + coefficients[i];
                h_imaginary = if i == 3 && arithmetic < 7 {
                    unsafe {
                        __nv_fma(
                            recurrence_imaginary,
                            previous_real,
                            multiply::<true>(recurrence_real, previous_imaginary),
                        )
                    }
                } else {
                    unsafe {
                        __nv_fma(
                            recurrence_real,
                            previous_imaginary,
                            __nv_fma(recurrence_imaginary, previous_real, -previous_2_imaginary),
                        )
                    }
                };
            } else {
                h_real = -previous_2_real + multiply::<PRECISE>(recurrence_real, previous_real)
                    - multiply::<PRECISE>(recurrence_imaginary, previous_imaginary)
                    + coefficients[i];
                h_imaginary = -previous_2_imaginary
                    + multiply::<PRECISE>(recurrence_imaginary, previous_real)
                    + multiply::<PRECISE>(recurrence_real, previous_imaginary);
            }
        }
        let real = multiply::<PRECISE>(sin_real, cosh_imaginary);
        let imaginary = multiply::<PRECISE>(cos_real, sinh_imaginary);
        if PRECISE && fused {
            unsafe {
                (
                    __nv_fma(-imaginary, h_imaginary, multiply::<true>(real, h_real)),
                    __nv_fma(real, h_imaginary, multiply::<true>(imaginary, h_real)),
                )
            }
        } else {
            (
                multiply::<PRECISE>(real, h_real) - multiply::<PRECISE>(imaginary, h_imaginary),
                multiply::<PRECISE>(real, h_imaginary) + multiply::<PRECISE>(imaginary, h_real),
            )
        }
    }

    /// Poder/Engsager forward with selected runtime preparation.
    #[device]
    pub fn project_one_clenshaw(
        lon: f64,
        lat: f64,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) -> (f64, f64, u8) {
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_INVALID_INPUT);
        }
        let (lambda, phi, prepared) = prepare_utm(lon, lat, zone, arithmetic);
        if prepared != ROW_OK {
            return (f64::NAN, f64::NAN, prepared);
        }
        let ordinary = delta_lon(lon, central_meridian(zone)).abs() <= 3.0
            && phi.abs() <= core::f64::consts::PI / 2.0;
        if ordinary {
            forward_coordinates::<false>(phi, lambda, zone, south, arithmetic)
        } else {
            forward_coordinates::<true>(phi, lambda, zone, south, arithmetic)
        }
    }

    #[device]
    fn forward_coordinates<const PRECISE: bool>(
        phi: f64,
        lambda: f64,
        _zone: u32,
        south: bool,
        arithmetic: u32,
    ) -> (f64, f64, u8) {
        let c = coefficients();
        // The rounding choice of `forward_coordinates` in `utm_row.cuh`.
        let rounded = lambda.abs() > core::f64::consts::PI / 3.0
            && phi.abs() < core::f64::consts::PI / 6.0 + 1.0 / 256.0;
        let (sin_2phi, cos_2phi) =
            if !PRECISE || (arithmetic == 1 || arithmetic == 4 || arithmetic == 7) {
                if PRECISE {
                    precise_sincos(2.0 * phi, rounded)
                } else {
                    sincos(2.0 * phi)
                }
            } else {
                let (sin, cos) = precise_sincos(phi, rounded);
                (
                    multiply::<PRECISE>(2.0 * sin, cos),
                    multiply::<PRECISE>(cos - sin, cos + sin),
                )
            };
        let mut cn = gatg::<PRECISE>(&c.cbg, phi, cos_2phi, sin_2phi, arithmetic >= 4);
        let (sn, co) = if PRECISE {
            precise_sincos(cn, rounded)
        } else {
            sincos(cn)
        };
        let (sl, cl) = if PRECISE {
            precise_sincos(lambda, rounded)
        } else {
            sincos(lambda)
        };
        let product = multiply::<PRECISE>(co, cl);
        cn = sn.atan2(product);
        let inv = if PRECISE {
            1.0 / forward_hypot(sn, product, arithmetic >= 4)
        } else {
            unsafe { __nv_rsqrt(sn * sn + product * product) }
        };
        let tan_ce = multiply::<PRECISE>(multiply::<PRECISE>(sl, co), inv);
        let mut ce = tan_ce.asinh();
        let two_inv = 2.0 * inv;
        let two_inv_sq = multiply::<PRECISE>(two_inv, inv);
        let tmp = multiply::<PRECISE>(product, two_inv_sq);
        let (dn, de) = clenshaw_complex::<PRECISE>(
            &c.gtu,
            multiply::<PRECISE>(sn, tmp),
            if PRECISE && arithmetic >= 4 {
                unsafe { __nv_fma(product, tmp, -1.0) }
            } else {
                multiply::<PRECISE>(product, tmp) - 1.0
            },
            multiply::<PRECISE>(tan_ce, two_inv),
            two_inv_sq - 1.0,
            arithmetic,
        );
        cn += dn;
        ce += de;
        if !(ce.abs() <= crate::utm_coefficients::MAXIMUM_CONFORMAL_EASTING) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (x, y) = if PRECISE {
            (
                500000.0 + multiply::<true>(A, multiply::<true>(c.qn, ce)),
                multiply::<true>(A, multiply::<true>(c.qn, cn))
                    + if south { 10000000.0 } else { 0.0 },
            )
        } else {
            (
                500000.0 + A * c.qn * ce,
                A * c.qn * cn + if south { 10000000.0 } else { 0.0 },
            )
        };
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    /// Poder/Engsager inverse without nominal zone or latitude snapping.
    #[device]
    pub fn unproject_one_clenshaw(
        x: f64,
        y: f64,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) -> (f64, f64, u8) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN, ROW_INVALID_INPUT);
        }
        let radius = A * coefficients().qn;
        if (x - 500000.0).abs() <= radius / 8.0
            && (y - if south { 10000000.0 } else { 0.0 }).abs() <= radius * 1.5
        {
            inverse_evaluate::<false>(x, y, zone, south, arithmetic)
        } else {
            inverse_evaluate::<true>(x, y, zone, south, arithmetic)
        }
    }

    #[device]
    fn inverse_evaluate<const PRECISE: bool>(
        x: f64,
        y: f64,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) -> (f64, f64, u8) {
        let c = coefficients();
        let mut cn = if PRECISE {
            multiply::<true>(y - if south { 10000000.0 } else { 0.0 }, 1.0 / A) / c.qn
        } else {
            (y - if south { 10000000.0 } else { 0.0 }) / (A * c.qn)
        };
        let mut ce = if PRECISE {
            multiply::<true>(x - 500000.0, 1.0 / A) / c.qn
        } else {
            (x - 500000.0) / (A * c.qn)
        };
        if !cn.is_finite() || !(ce.abs() <= crate::utm_coefficients::MAXIMUM_CONFORMAL_EASTING) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (sr, cr) = sincos(2.0 * cn);
        let exp = (2.0 * ce).exp();
        let half_inv = 0.5 / exp;
        let (dn, de) = clenshaw_complex::<PRECISE>(
            &c.utg,
            sr,
            cr,
            0.5 * exp - half_inv,
            0.5 * exp + half_inv,
            arithmetic,
        );
        cn += dn;
        ce += de;
        let (sn, co) = sincos(cn);
        let sh = ce.sinh();
        ce = sh.atan2(co);
        let modulus = sh.hypot(co);
        cn = sn.atan2(modulus);
        let (sine, cosine) = if !PRECISE || (arithmetic == 1 || arithmetic == 4 || arithmetic == 7)
        {
            let tmp = 2.0 * modulus / (multiply::<PRECISE>(sh, sh) + 1.0);
            (
                multiply::<PRECISE>(sn, tmp),
                multiply::<PRECISE>(tmp, modulus) - 1.0,
            )
        } else {
            let r = sn.hypot(modulus);
            let sin = sn / r;
            let cos = modulus / r;
            (
                multiply::<PRECISE>(2.0 * sin, cos),
                multiply::<PRECISE>(cos - sin, cos + sin),
            )
        };
        let lat = gatg::<PRECISE>(&c.cgb, cn, cosine, sine, arithmetic >= 4)
            * (180.0 / core::f64::consts::PI);
        let lon =
            adjust_utm_longitude(ce + meridian_radians(zone)) * (180.0 / core::f64::consts::PI);
        if lon.is_finite() && lat.is_finite() {
            (lon, lat, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    unsafe fn load_packet(buffer: BufferPacket, row: u64) -> f64 {
        let address = buffer.data + buffer.offset_bytes + row * buffer.stride_bytes;
        unsafe { *(address as *const f64) }
    }

    #[device]
    unsafe fn store_packet(buffer: BufferPacket, row: u64, value: f64) {
        let address = buffer.data + buffer.offset_bytes + row * buffer.stride_bytes;
        unsafe {
            *(address as *mut f64) = value;
        }
    }

    #[device]
    unsafe fn input_valid(packet: TransformPacket, row: u64) -> bool {
        if packet.has_input_validity == 0 {
            return true;
        }
        let bit = packet.input_validity.bit_offset + row;
        let byte = unsafe { *((packet.input_validity.data + bit / 8) as *const u8) };
        byte & (1 << (bit % 8)) != 0
    }

    #[device]
    unsafe fn store_status(packet: TransformPacket, row: u64, value: u8) {
        let address =
            packet.status.data + packet.status.offset_bytes + row * packet.status.stride_bytes;
        unsafe {
            *(address as *mut u8) = value;
        }
    }

    /// Compatibility kernel for the existing cugeo-proj transform descriptor.
    /// The host shim lowers public-ABI pointer/size fields into `TransformPacket`;
    /// no public ABI or operation-selection surface is added for this
    /// experimental backend.
    #[kernel]
    pub fn utm_transform(
        packet: TransformPacket,
        zone: u32,
        south: bool,
        direction: u32,
        arithmetic: u32,
    ) {
        let row = thread::index_1d().get() as u64;
        if row >= packet.x.count {
            return;
        }

        // Both inputs are loaded before either output is written, preserving
        // exact in-place operation for SoA and interleaved AoS descriptors.
        let first = unsafe { load_packet(packet.x, row) };
        let second = unsafe { load_packet(packet.y, row) };
        let result = if unsafe { input_valid(packet, row) } {
            if direction == 0 {
                project_one_clenshaw(first, second, zone, south, arithmetic)
            } else {
                unproject_one_clenshaw(first, second, zone, south, arithmetic)
            }
        } else {
            (f64::NAN, f64::NAN, ROW_NULL_INPUT)
        };
        unsafe {
            store_packet(packet.out_x, row, result.0);
            store_packet(packet.out_y, row, result.1);
            store_status(packet, row, result.2);
        }
    }

    /// One thread owns each output byte, avoiding bitmap read-modify-write
    /// races while preserving bits outside the requested logical slice.
    #[allow(clippy::manual_div_ceil)]
    #[kernel]
    pub fn validity(packet: TransformPacket) {
        if packet.has_output_validity == 0 || packet.x.count == 0 {
            return;
        }
        let byte_index = thread::index_1d().get() as u64;
        let first_byte = packet.output_validity.bit_offset / 8;
        let end_bit = packet.output_validity.bit_offset + packet.x.count;
        let byte_count = (end_bit + 7) / 8 - first_byte;
        if byte_index >= byte_count {
            return;
        }
        let absolute_byte = first_byte + byte_index;
        let address = packet.output_validity.data + absolute_byte;
        let mut value = unsafe { *(address as *const u8) };
        let mut lane = 0u64;
        while lane < 8 {
            let bit = absolute_byte * 8 + lane;
            if bit >= packet.output_validity.bit_offset && bit < end_bit {
                let row = bit - packet.output_validity.bit_offset;
                let status_address = packet.status.data
                    + packet.status.offset_bytes
                    + row * packet.status.stride_bytes;
                let status = unsafe { *(status_address as *const u8) };
                let mask = 1u8 << lane;
                if status == ROW_OK {
                    value |= mask;
                } else {
                    value &= !mask;
                }
            }
            lane += 1;
        }
        unsafe {
            *(address as *mut u8) = value;
        }
    }

    /// Device-callable coordinate operation used by both this bulk kernel and
    /// downstream composition experiments.
    #[device]
    pub fn project_one(
        lon: f64,
        lat: f64,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) -> (f64, f64, u8) {
        let (lambda, phi, prepared) = prepare_utm(lon, lat, zone, arithmetic);
        if prepared != ROW_OK {
            return (f64::NAN, f64::NAN, prepared);
        }
        let delta = delta_lon(lon, central_meridian(zone));
        if delta.abs() > 3.0 {
            return project_one_clenshaw(lon, lat, zone, south, arithmetic);
        }
        let n = F / (2.0 - F);
        let n2 = n * n;
        let n3 = n2 * n;
        let n4 = n2 * n2;
        let n5 = n4 * n;
        let n6 = n3 * n3;
        let scale = A / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
        let e = (F * (2.0 - F)).sqrt();
        let alpha = [
            n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0 - 127.0 * n5 / 288.0
                + 7891.0 * n6 / 37800.0,
            13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1440.0 + 281.0 * n5 / 630.0
                - 1983433.0 * n6 / 1935360.0,
            61.0 * n3 / 240.0 - 103.0 * n4 / 140.0
                + 15061.0 * n5 / 26880.0
                + 167603.0 * n6 / 181440.0,
            49561.0 * n4 / 161280.0 - 179.0 * n5 / 168.0 + 6601661.0 * n6 / 7257600.0,
            34729.0 * n5 / 80640.0 - 3418889.0 * n6 / 1995840.0,
            212378941.0 * n6 / 319334400.0,
        ];
        let lam = lambda;
        let tau = libm::tan(phi);
        let sigma = libm::sinh(e * libm::atanh(e * tau / libm::hypot(1.0, tau)));
        let taup = tau * libm::hypot(1.0, sigma) - sigma * libm::hypot(1.0, tau);
        let xip = libm::atan2(taup, libm::cos(lam));
        let etap = libm::asinh(libm::sin(lam) / libm::hypot(taup, libm::cos(lam)));
        let mut xi = xip;
        let mut eta = etap;
        let mut i = 0;
        while i < 6 {
            let j = (i + 1) as f64;
            xi += alpha[i] * libm::sin(2.0 * j * xip) * libm::cosh(2.0 * j * etap);
            eta += alpha[i] * libm::cos(2.0 * j * xip) * libm::sinh(2.0 * j * etap);
            i += 1;
        }
        let x = 500000.0 + K0 * scale * eta;
        let y = K0 * scale * xi + if south { 10000000.0 } else { 0.0 };
        if x.is_finite() && y.is_finite() {
            (x, y, 0)
        } else {
            (f64::NAN, f64::NAN, 4)
        }
    }

    #[kernel]
    pub fn utm_forward(
        lon: &[f64],
        lat: &[f64],
        mut x: DisjointSlice<f64>,
        mut y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) {
        let i = thread::index_1d().get();
        if i >= lon.len() {
            return;
        }
        let result = project_one(lon[i], lat[i], zone, south, arithmetic);
        if let Some(out_x) = x.get_mut(thread::index_1d()) {
            *out_x = result.0;
        }
        if let Some(out_y) = y.get_mut(thread::index_1d()) {
            *out_y = result.1;
        }
        if let Some(out_status) = status.get_mut(thread::index_1d()) {
            *out_status = result.2;
        }
    }

    #[kernel]
    pub fn utm_forward_clenshaw(
        lon: &[f64],
        lat: &[f64],
        mut x: DisjointSlice<f64>,
        mut y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        if i >= lon.len() {
            return;
        }
        let result = project_one_clenshaw(lon[i], lat[i], zone, south, arithmetic);
        if let Some(out_x) = x.get_mut(thread::index_1d()) {
            *out_x = result.0;
        }
        if let Some(out_y) = y.get_mut(thread::index_1d()) {
            *out_y = result.1;
        }
        if let Some(out_status) = status.get_mut(thread::index_1d()) {
            *out_status = result.2;
        }
    }

    #[kernel]
    pub fn utm_inverse_clenshaw(
        x: &[f64],
        y: &[f64],
        mut lon: DisjointSlice<f64>,
        mut lat: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        zone: u32,
        south: bool,
        arithmetic: u32,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        if i >= x.len() {
            return;
        }
        let result = unproject_one_clenshaw(x[i], y[i], zone, south, arithmetic);
        if let Some(out_lon) = lon.get_mut(thread::index_1d()) {
            *out_lon = result.0;
        }
        if let Some(out_lat) = lat.get_mut(thread::index_1d()) {
            *out_lat = result.1;
        }
        if let Some(out_status) = status.get_mut(thread::index_1d()) {
            *out_status = result.2;
        }
    }
}

fn descriptor_buffer<T>(
    buffer: &DeviceBuffer<T>,
    offset: usize,
    stride: usize,
    count: usize,
) -> CugeoProjBuffer {
    CugeoProjBuffer {
        abi_size: core::mem::size_of::<CugeoProjBuffer>() as u32,
        reserved: 0,
        data: buffer.cu_deviceptr() as usize as *mut c_void,
        extent_bytes: buffer.num_bytes(),
        offset_bytes: offset,
        stride_bytes: stride,
        count,
    }
}

fn descriptor_status(buffer: &DeviceBuffer<u8>, count: usize) -> CugeoProjStatus {
    CugeoProjStatus {
        abi_size: core::mem::size_of::<CugeoProjStatus>() as u32,
        reserved: 0,
        data: buffer.cu_deviceptr() as usize as *mut u8,
        extent_bytes: buffer.num_bytes(),
        offset_bytes: 0,
        stride_bytes: 1,
        count,
    }
}

fn descriptor_bitmap(
    buffer: &DeviceBuffer<u8>,
    bit_offset: usize,
    count: usize,
) -> CugeoProjBitmap {
    CugeoProjBitmap {
        abi_size: core::mem::size_of::<CugeoProjBitmap>() as u32,
        reserved: 0,
        data: buffer.cu_deviceptr() as usize as *mut u8,
        extent_bytes: buffer.num_bytes(),
        bit_offset,
        count,
    }
}

struct UtmRuntime {
    arithmetic: u32,
}

fn selected_utm_runtime() -> cugeo_proj::Result<&'static UtmRuntime> {
    static VALUE: std::sync::OnceLock<UtmRuntime> = std::sync::OnceLock::new();
    if let Some(runtime) = VALUE.get() {
        return Ok(runtime);
    }
    let plan = cugeo_proj::Plan::from_epsg(4326, 32631, None)?;
    let arithmetic = plan.experimental_cuda_stages()?[0].parameters
        [cuda_argument_layouts::slot::utm_fixed::ARITHMETIC_PROFILE] as u32;
    Ok(VALUE.get_or_init(|| UtmRuntime { arithmetic }))
}

fn fixed_zone_utm(
    wire: &cugeo_proj::experimental::CudaPlanWire,
) -> Result<(bool, u32, bool, u32), String> {
    use cuda_argument_layouts::slot::utm_fixed;
    if wire.argument_layout_version != cuda_argument_layouts::ARGUMENT_LAYOUT_VERSION {
        return Err(format!(
            "CUDA argument layout {} is not supported by Rust SIMT layout {}",
            wire.argument_layout_version,
            cuda_argument_layouts::ARGUMENT_LAYOUT_VERSION
        ));
    }
    use cuda_argument_layouts::variant::utm_arithmetic as arithmetic;
    if ![
        arithmetic::DOUBLE_ANGLE,
        arithmetic::AUXILIARY_LATITUDE,
        arithmetic::AUXILIARY_LATITUDE_SOUTH_POLE_STRICT,
        arithmetic::DOUBLE_ANGLE_FUSED,
        arithmetic::AUXILIARY_LATITUDE_FUSED,
        arithmetic::AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED,
        arithmetic::DOUBLE_ANGLE_FUSED_LOOP,
        arithmetic::AUXILIARY_LATITUDE_FUSED_LOOP,
        arithmetic::AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP,
    ]
    .iter()
    .any(|&known| wire.parameters[utm_fixed::ARITHMETIC_PROFILE] == f64::from(known))
    {
        return Err("unknown fixed-zone UTM arithmetic profile".into());
    }
    let inverse = match wire.direction {
        1 => false,
        2 => true,
        other => return Err(format!("CUDA direction {other} is not forward or inverse")),
    };
    if wire.parameters[utm_fixed::ELLIPSOID]
        != f64::from(cuda_argument_layouts::variant::utm_ellipsoid::WGS84)
    {
        return Err("Rust SIMT fixed-zone UTM implements WGS84 only".into());
    }
    let zone = wire.parameters[utm_fixed::ZONE];
    let south = wire.parameters[utm_fixed::SOUTH];
    if !zone.is_finite() || zone.fract() != 0.0 || !(1.0..=60.0).contains(&zone) {
        return Err(format!("fixed-zone UTM zone {zone} is not 1 through 60"));
    }
    if !matches!(south, 0.0 | 1.0) {
        return Err(format!(
            "fixed-zone UTM hemisphere flag {south} is not 0 or 1"
        ));
    }
    Ok((
        inverse,
        zone as u32,
        south == 1.0,
        wire.parameters[utm_fixed::ARITHMETIC_PROFILE] as u32,
    ))
}

fn run_adapter(
    request_path: &std::path::Path,
    response_path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let request_bytes = std::fs::read(request_path)?;
    let request = adapter::parse_request(&request_bytes)?;
    if response_path.as_os_str().is_empty() {
        return Err("adapter response path must not be empty".into());
    }
    let data_paths = [
        Some(request.input_x.as_path()),
        Some(request.input_y.as_path()),
        request.input_z.as_deref(),
        request.input_epoch.as_deref(),
        Some(request.output_x.as_path()),
        Some(request.output_y.as_path()),
        request.output_z.as_deref(),
        request.output_epoch.as_deref(),
        Some(request.output_status.as_path()),
    ];
    if data_paths
        .iter()
        .flatten()
        .any(|path| *path == response_path)
    {
        return Err("adapter response path must be distinct from request and data paths".into());
    }
    if data_paths
        .iter()
        .flatten()
        .any(|path| *path == request_path)
    {
        return Err("adapter request path must be distinct from all data paths".into());
    }

    let x_bytes = std::fs::read(&request.input_x)?;
    let y_bytes = std::fs::read(&request.input_y)?;
    let x = adapter::decode_f64_le(&x_bytes, request.row_count, "inputs.x")?;
    let y = adapter::decode_f64_le(&y_bytes, request.row_count, "inputs.y")?;
    let z = if let Some(path) = &request.input_z {
        adapter::decode_f64_le(&std::fs::read(path)?, request.row_count, "inputs.z")?
    } else {
        vec![0.0; request.row_count]
    };
    let epoch = if let Some(path) = &request.input_epoch {
        adapter::decode_f64_le(&std::fs::read(path)?, request.row_count, "inputs.epoch")?
    } else {
        vec![0.0; request.row_count]
    };

    let context = CudaContext::new(request.device_ordinal)?;
    let stream = context.new_stream()?;
    let device_x = DeviceBuffer::from_host(&stream, &x)?;
    let device_y = DeviceBuffer::from_host(&stream, &y)?;
    let device_z = DeviceBuffer::from_host(&stream, &z)?;
    let device_epoch = DeviceBuffer::from_host(&stream, &epoch)?;
    let mut device_out_x = DeviceBuffer::<f64>::zeroed(&stream, request.row_count)?;
    let mut device_out_y = DeviceBuffer::<f64>::zeroed(&stream, request.row_count)?;
    let mut device_out_z = DeviceBuffer::<f64>::zeroed(&stream, request.row_count)?;
    let mut device_out_epoch = DeviceBuffer::<f64>::zeroed(&stream, request.row_count)?;
    let mut device_status = DeviceBuffer::<u8>::zeroed(&stream, request.row_count)?;
    let launch = LaunchConfig::for_num_elems(request.row_count as u32);

    let mut durations_ms = [0.0f32; 4];
    let implementation = match &request.operation {
        adapter::AdapterOperation::Projection {
            source_crs,
            target_crs,
        } => {
            let plan = cugeo_proj::Plan::from_crs(source_crs, target_crs, None)?;
            let stages = plan.experimental_cuda_stages()?;
            if stages.len() != 1 {
                return Err("Rust SIMT projection adapter requires one CUDA stage".into());
            }
            let wire = &stages[0];
            if matches!(
                wire.method,
                cuda_argument_layouts::method::WEB_MERCATOR
                    | cuda_argument_layouts::method::MERCATOR
                    | cuda_argument_layouts::method::EQUIDISTANT_CYLINDRICAL
            ) {
                let selected = cylindrical::CylindricalPlan::from_wire(wire)?;
                let module = cylindrical::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        module.cylindrical_transform(
                            &stream,
                            launch,
                            &device_x,
                            &device_y,
                            &mut device_out_x,
                            &mut device_out_y,
                            &mut device_status,
                            selected.method,
                            selected.direction,
                            selected.parameters,
                        )?;
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-cylindrical-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::ALBERS_EQUAL_AREA
                    | cuda_argument_layouts::method::CYLINDRICAL_EQUAL_AREA
                    | cuda_argument_layouts::method::LAMBERT_AZIMUTHAL_EQUAL_AREA
            ) {
                let selected = equal_area::EqualAreaPlan::from_wire(wire)?;
                let module = equal_area::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        module.equal_area_transform(
                            &stream,
                            launch,
                            &device_x,
                            &device_y,
                            &mut device_out_x,
                            &mut device_out_y,
                            &mut device_status,
                            selected.method,
                            selected.direction,
                            selected.variant,
                            selected.parameters,
                        )?;
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-equal-area-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::SINUSOIDAL | cuda_argument_layouts::method::ROBINSON
            ) {
                let selected = sinu_robin::SinuRobinPlan::from_wire(wire)?;
                let module = sinu_robin::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        module.sinu_robin_transform(
                            &stream,
                            launch,
                            &device_x,
                            &device_y,
                            &mut device_out_x,
                            &mut device_out_y,
                            &mut device_status,
                            selected.method,
                            selected.direction,
                            selected.parameters,
                        )?;
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-sinu-robin-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::EQUAL_EARTH
                    | cuda_argument_layouts::method::MOLLWEIDE
                    | cuda_argument_layouts::method::ECKERT_IV
                    | cuda_argument_layouts::method::ECKERT_VI
                    | cuda_argument_layouts::method::NATURAL_EARTH
            ) {
                let selected = world::WorldPlan::from_wire(wire)?;
                let module = world::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        module.world_transform(
                            &stream,
                            launch,
                            &device_x,
                            &device_y,
                            &mut device_out_x,
                            &mut device_out_y,
                            &mut device_status,
                            selected.method,
                            selected.direction,
                            selected.parameters,
                        )?;
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-world-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::OBLIQUE_MERCATOR
                    | cuda_argument_layouts::method::KROVAK
                    | cuda_argument_layouts::method::GEOSTATIONARY
            ) {
                let selected = specialized::SpecializedPlan::from_wire(wire)?;
                let module = specialized::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        match selected {
                            specialized::SpecializedPlan::Omerc {
                                direction,
                                variant,
                                parameters,
                            } => module.oblique_mercator_transform(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                direction,
                                variant,
                                parameters,
                            )?,
                            specialized::SpecializedPlan::Krovak {
                                direction,
                                orientation,
                                parameters,
                            } => module.krovak_transform(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                direction,
                                orientation,
                                parameters,
                            )?,
                            specialized::SpecializedPlan::Geos {
                                direction,
                                sweep,
                                parameters,
                            } => module.geostationary_transform(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                direction,
                                sweep,
                                parameters,
                            )?,
                        }
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-specialized-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::OBLIQUE_STEREOGRAPHIC
                    | cuda_argument_layouts::method::WINKEL_TRIPEL
            ) {
                let selected = repair::RepairPlan::from_wire(wire)?;
                let module = repair::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        match selected {
                            repair::RepairPlan::Sterea {
                                direction,
                                parameters,
                            } => module.oblique_stereographic_transform(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                direction,
                                parameters,
                            )?,
                            repair::RepairPlan::Wintri {
                                direction,
                                parameters,
                            } => module.winkel_tripel_transform(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                direction,
                                parameters,
                            )?,
                        }
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-repair-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::ORTHOGRAPHIC
                    | cuda_argument_layouts::method::GNOMONIC
                    | cuda_argument_layouts::method::AZIMUTHAL_EQUIDISTANT
            ) {
                let selected = azimuthal::AzimuthalPlan::from_wire(wire)?;
                let module = azimuthal::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        module.azimuthal_transform(
                            &stream,
                            launch,
                            &device_x,
                            &device_y,
                            &mut device_out_x,
                            &mut device_out_y,
                            &mut device_status,
                            selected.method,
                            selected.direction,
                            selected.parameters,
                        )?;
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-azimuthal-fp64-v1"
            } else if matches!(
                wire.method,
                cuda_argument_layouts::method::LAMBERT_CONFORMAL_CONIC
                    | cuda_argument_layouts::method::POLAR_STEREOGRAPHIC
            ) {
                let selected = conformal::ConformalPlan::from_wire(wire)?;
                let module = conformal::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        module.conformal_transform(
                            &stream,
                            launch,
                            &device_x,
                            &device_y,
                            &mut device_out_x,
                            &mut device_out_y,
                            &mut device_status,
                            selected.method,
                            selected.direction,
                            selected.parameters,
                        )?;
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-conformal-fp64-v1"
            } else if wire.method == cuda_argument_layouts::method::UTM
                && wire.variant == cuda_argument_layouts::variant::utm::FIXED_ZONE
            {
                let (inverse, zone, south, arithmetic) = fixed_zone_utm(wire)?;
                let module = kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        if inverse {
                            module.utm_inverse_clenshaw(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                zone,
                                south,
                                arithmetic,
                            )?;
                        } else {
                            module.utm_forward_clenshaw(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                zone,
                                south,
                                arithmetic,
                            )?;
                        }
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-poder-engsager6-v2"
            } else if wire.method == cuda_argument_layouts::method::UTM
                && wire.variant == cuda_argument_layouts::variant::utm::GENERAL_TMERC
            {
                let selected = tmerc::TmercPlan::from_wire(wire)?;
                let module = tmerc::kernels::load(&context)?;
                for duration_ms in &mut durations_ms {
                    let start = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    unsafe {
                        match selected {
                            tmerc::TmercPlan::Forward(parameters) => module.tmerc_forward(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                parameters,
                            )?,
                            tmerc::TmercPlan::Inverse(parameters) => module.tmerc_inverse(
                                &stream,
                                launch,
                                &device_x,
                                &device_y,
                                &mut device_out_x,
                                &mut device_out_y,
                                &mut device_status,
                                parameters,
                            )?,
                        }
                    }
                    let end = stream
                        .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                    *duration_ms = start.elapsed_ms(&end)?;
                }
                "rust-simt-tmerc-general-fp64-v1"
            } else {
                return Err(format!(
                    "Rust SIMT projection adapter does not support CUDA method {} variant {}",
                    wire.method, wire.variant
                )
                .into());
            }
        }
        adapter::AdapterOperation::Geocentric { profile, direction } => {
            let module = operations::kernels::load(&context)?;
            let direction = match direction {
                adapter::Direction::Forward => operations::FORWARD,
                adapter::Direction::Inverse => operations::INVERSE,
            };
            let parameters =
                operations::GeocentricParameters::registered(*profile, direction, || {
                    Ok(selected_utm_runtime()?.arithmetic)
                })?;
            for duration_ms in &mut durations_ms {
                let start = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                unsafe {
                    module.geocentric_transform(
                        &stream,
                        launch,
                        &device_x,
                        &device_y,
                        &device_z,
                        &mut device_out_x,
                        &mut device_out_y,
                        &mut device_out_z,
                        &mut device_status,
                        *profile,
                        direction,
                        parameters,
                    )?;
                }
                let end = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                *duration_ms = start.elapsed_ms(&end)?;
            }
            "rust-simt-geocentric-fp64-v1"
        }
        adapter::AdapterOperation::Helmert {
            profile,
            direction,
            epoch_mode,
            coordinate_epoch,
        } => {
            let module = operations::kernels::load(&context)?;
            let direction = match direction {
                adapter::Direction::Forward => operations::FORWARD,
                adapter::Direction::Inverse => operations::INVERSE,
            };
            let epoch_mode = match epoch_mode {
                adapter::EpochMode::Static => operations::STATIC_EPOCH,
                adapter::EpochMode::Fixed => operations::FIXED_EPOCH,
                adapter::EpochMode::PerRow => operations::PER_ROW_EPOCH,
            };
            let parameters = operations::HelmertParameters::registered(
                *profile,
                direction,
                epoch_mode,
                *coordinate_epoch,
            )?;
            for duration_ms in &mut durations_ms {
                let start = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                unsafe {
                    module.helmert_transform(
                        &stream,
                        launch,
                        &device_x,
                        &device_y,
                        &device_z,
                        &device_epoch,
                        &mut device_out_x,
                        &mut device_out_y,
                        &mut device_out_z,
                        &mut device_out_epoch,
                        &mut device_status,
                        parameters,
                    )?;
                }
                let end = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                *duration_ms = start.elapsed_ms(&end)?;
            }
            "rust-simt-helmert-fp64-v1"
        }
        adapter::AdapterOperation::Frame { direction } => {
            let module = operations::kernels::load(&context)?;
            let direction = match direction {
                adapter::Direction::Forward => operations::FORWARD,
                adapter::Direction::Inverse => operations::INVERSE,
            };
            let parameters = operations::FrameParameters::registered(direction)?;
            for duration_ms in &mut durations_ms {
                let start = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                unsafe {
                    module.frame_transform(
                        &stream,
                        launch,
                        &device_x,
                        &device_y,
                        &device_z,
                        &mut device_out_x,
                        &mut device_out_y,
                        &mut device_out_z,
                        &mut device_status,
                        parameters,
                    )?;
                }
                let end = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
                *duration_ms = start.elapsed_ms(&end)?;
            }
            "rust-simt-frame-composition-fp64-v1"
        }
    };

    let out_x = device_out_x.to_host_vec(&stream)?;
    let out_y = device_out_y.to_host_vec(&stream)?;
    let status = device_status.to_host_vec(&stream)?;
    std::fs::write(&request.output_x, adapter::encode_f64_le(&out_x))?;
    std::fs::write(&request.output_y, adapter::encode_f64_le(&out_y))?;
    if let Some(path) = &request.output_z {
        std::fs::write(
            path,
            adapter::encode_f64_le(&device_out_z.to_host_vec(&stream)?),
        )?;
    }
    if let Some(path) = &request.output_epoch {
        std::fs::write(
            path,
            adapter::encode_f64_le(&device_out_epoch.to_host_vec(&stream)?),
        )?;
    }
    std::fs::write(&request.output_status, status)?;
    std::fs::write(
        response_path,
        adapter::response_json(&request, &durations_ms, implementation, || {
            Ok(selected_utm_runtime()?.arithmetic)
        })?,
    )?;
    Ok(())
}

fn run_exhaustive(benchmark: bool) -> Result<(), Box<dyn std::error::Error>> {
    let context = CudaContext::new(0)?;
    let stream = context.new_stream()?;
    let module = kernels::load(&context)?;

    // Exercise the public ABI compatibility shape on a non-default stream.
    // The input and output descriptors alias exactly and use an AoS stride;
    // validity is sliced at a nonzero bit offset and includes a null row.
    let mut interleaved = vec![3.0, 0.0, 3.0, 40.0, 1e300, 40.0];
    let expected_abi = cugeo_proj::Plan::from_epsg(4326, 32631, None)?.transform_slices(
        &[interleaved[0]],
        &[interleaved[1]],
        None,
    )?;
    let device_interleaved = DeviceBuffer::from_host(&stream, &interleaved)?;
    let device_input_validity = DeviceBuffer::from_host(&stream, &[0b0001_0100u8])?;
    let device_output_validity = DeviceBuffer::from_host(&stream, &[0b1010_0001u8])?;
    let device_abi_status = DeviceBuffer::<u8>::zeroed(&stream, 3)?;
    let input_validity = descriptor_bitmap(&device_input_validity, 2, 3);
    let mut output_validity = descriptor_bitmap(&device_output_validity, 2, 3);
    let abi_io = CugeoProjTransformIo {
        abi_size: core::mem::size_of::<CugeoProjTransformIo>() as u32,
        reserved: 0,
        x: descriptor_buffer(&device_interleaved, 0, 16, 3),
        y: descriptor_buffer(&device_interleaved, 8, 16, 3),
        out_x: descriptor_buffer(&device_interleaved, 0, 16, 3),
        out_y: descriptor_buffer(&device_interleaved, 8, 16, 3),
        input_validity: &input_validity,
        output_validity: &mut output_validity,
        status: descriptor_status(&device_abi_status, 3),
        failure_causes: core::ptr::null_mut(),
    };
    let packet = unsafe { lower_abi(&abi_io) };
    unsafe {
        module.utm_transform(
            &stream,
            LaunchConfig::for_num_elems(3),
            packet,
            31,
            false,
            0,
            selected_utm_runtime()?.arithmetic,
        )?;
        module.validity(&stream, LaunchConfig::for_num_elems(1), packet)?;
    }
    interleaved = device_interleaved.to_host_vec(&stream)?;
    let abi_status = device_abi_status.to_host_vec(&stream)?;
    let abi_validity = device_output_validity.to_host_vec(&stream)?;
    if abi_status != [0, 1, 3]
        || (interleaved[0] - expected_abi.0[0]).hypot(interleaved[1] - expected_abi.1[0]) > 1e-6
        || !interleaved[2].is_nan()
        || !interleaved[3].is_nan()
        || !interleaved[4].is_nan()
        || !interleaved[5].is_nan()
        || abi_validity != [0b1010_0101]
    {
        return Err("public ABI compatibility check failed".into());
    }
    println!(
        "rust-simt-poder-engsager6-v2: public-ABI AoS, exact in-place, sliced validity, row status, and non-default stream check passed"
    );
    let mut rows = 0usize;
    let mut maximum_error = 0.0f64;
    let mut clenshaw_forward_rows = 0usize;
    let mut clenshaw_inverse_rows = 0usize;
    let mut clenshaw_forward_maximum_error = 0.0f64;
    let mut clenshaw_inverse_maximum_error = 0.0f64;
    for south in [false, true] {
        for zone in 1..=60u32 {
            let centre = -183.0 + 6.0 * zone as f64;
            let mut lats = vec![
                -80.0,
                -40.0,
                -f64::MIN_POSITIVE,
                -0.0,
                0.0,
                f64::MIN_POSITIVE,
                40.0,
                84.0,
            ];
            for latitude in [
                -90.0,
                90.0,
                -90.0 - 1e-12 * 180.0 / std::f64::consts::PI,
                90.0 + 1e-12 * 180.0 / std::f64::consts::PI,
            ] {
                lats.extend([
                    f64::from_bits(latitude.to_bits() - 1),
                    latitude,
                    f64::from_bits(latitude.to_bits() + 1),
                ]);
            }
            let mut lon = Vec::new();
            let mut lat = Vec::new();
            for value in lats {
                for longitude in [centre - 3.0, centre, centre + 3.0] {
                    for wrap in [-360.0, 0.0, 360.0] {
                        lon.push(longitude + wrap);
                        lat.push(value);
                    }
                }
            }
            lon.extend([f64::NAN, centre + 4.0]);
            lat.extend([0.0, 0.0]);
            if !south && zone == 31 {
                for a in [3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    for b in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        lon.push(a);
                        lat.push(b);
                    }
                }
                lon.extend([f64::MAX, -f64::MAX]);
                lat.extend([f64::MAX, -f64::MAX]);
            }
            let epsg = if south { 32700 + zone } else { 32600 + zone };
            let oracle = cugeo_proj::Plan::from_epsg(4326, epsg, None)?;
            let expected = oracle.transform_slices(&lon, &lat, None)?;
            let dlon = DeviceBuffer::from_host(&stream, &lon)?;
            let dlat = DeviceBuffer::from_host(&stream, &lat)?;
            let mut dx = DeviceBuffer::<f64>::zeroed(&stream, lon.len())?;
            let mut dy = DeviceBuffer::<f64>::zeroed(&stream, lon.len())?;
            let mut ds = DeviceBuffer::<u8>::zeroed(&stream, lon.len())?;
            unsafe {
                module.utm_forward(
                    &stream,
                    LaunchConfig::for_num_elems(lon.len() as u32),
                    &dlon,
                    &dlat,
                    &mut dx,
                    &mut dy,
                    &mut ds,
                    zone,
                    south,
                    selected_utm_runtime()?.arithmetic,
                )?;
            }
            let x = dx.to_host_vec(&stream)?;
            let y = dy.to_host_vec(&stream)?;
            let status = ds.to_host_vec(&stream)?;
            for i in 0..lon.len() {
                if status[i] != expected.2[i] as u8 {
                    return Err(
                        format!("status mismatch at zone {zone}, south={south}, row {i}").into(),
                    );
                }
                if status[i] == 0 {
                    let error = (x[i] - expected.0[i]).hypot(y[i] - expected.1[i]);
                    maximum_error = maximum_error.max(error);
                    if !error.is_finite() || error > 1e-6 {
                        return Err(format!("error {error} exceeds 1 micrometre at zone {zone}, south={south}, row {i}").into());
                    }
                } else if [x[i], y[i]]
                    .iter()
                    .any(|v| v.to_bits() & 0x7ff8_0000_0000_0000 != 0x7ff8_0000_0000_0000)
                {
                    return Err("Karney failure lacks quiet NaNs".into());
                }
            }

            unsafe {
                module.utm_forward_clenshaw(
                    &stream,
                    LaunchConfig::for_num_elems(lon.len() as u32),
                    &dlon,
                    &dlat,
                    &mut dx,
                    &mut dy,
                    &mut ds,
                    zone,
                    south,
                    selected_utm_runtime()?.arithmetic,
                )?;
            }
            let clenshaw_x = dx.to_host_vec(&stream)?;
            let clenshaw_y = dy.to_host_vec(&stream)?;
            let clenshaw_status = ds.to_host_vec(&stream)?;
            for i in 0..lon.len() {
                if clenshaw_status[i] != expected.2[i] as u8 {
                    return Err(format!(
                        "Clenshaw forward status mismatch at zone {zone}, south={south}, row {i}: got {}, expected {}",
                        clenshaw_status[i], expected.2[i] as u8
                    )
                    .into());
                }
                if clenshaw_status[i] == 0 {
                    let error =
                        (clenshaw_x[i] - expected.0[i]).hypot(clenshaw_y[i] - expected.1[i]);
                    clenshaw_forward_maximum_error = clenshaw_forward_maximum_error.max(error);
                    if error > 1e-6 {
                        return Err(format!(
                            "Clenshaw forward error {error} exceeds 1 micrometre at zone {zone}, south={south}, row {i}"
                        )
                        .into());
                    }
                }
            }
            clenshaw_forward_rows += lon.len();

            let mut projected_x = Vec::new();
            let mut projected_y = Vec::new();
            for i in 0..lon.len() {
                if expected.2[i] as u8 == 0 {
                    projected_x.push(expected.0[i]);
                    projected_y.push(expected.1[i]);
                }
            }
            let lower_northing = if south { 600_000.0 } else { 0.0 };
            let upper_northing = if south { 10_000_000.0 } else { 9_400_000.0 };
            projected_x.extend([
                f64::NAN,
                99_999.0,
                900_001.0,
                500_000.0,
                500_000.0,
                f64::MAX,
            ]);
            projected_y.extend([
                lower_northing,
                lower_northing,
                upper_northing,
                lower_northing - 1.0,
                upper_northing + 1.0,
                f64::MAX,
            ]);
            let inverse_oracle = cugeo_proj::Plan::from_epsg(epsg, 4326, None)?;
            let expected_inverse =
                inverse_oracle.transform_slices(&projected_x, &projected_y, None)?;
            let device_x = DeviceBuffer::from_host(&stream, &projected_x)?;
            let device_y = DeviceBuffer::from_host(&stream, &projected_y)?;
            let mut device_lon = DeviceBuffer::<f64>::zeroed(&stream, projected_x.len())?;
            let mut device_lat = DeviceBuffer::<f64>::zeroed(&stream, projected_x.len())?;
            let mut device_status = DeviceBuffer::<u8>::zeroed(&stream, projected_x.len())?;
            unsafe {
                module.utm_inverse_clenshaw(
                    &stream,
                    LaunchConfig::for_num_elems(projected_x.len() as u32),
                    &device_x,
                    &device_y,
                    &mut device_lon,
                    &mut device_lat,
                    &mut device_status,
                    zone,
                    south,
                    selected_utm_runtime()?.arithmetic,
                )?;
            }
            let inverse_lon = device_lon.to_host_vec(&stream)?;
            let inverse_lat = device_lat.to_host_vec(&stream)?;
            let inverse_status = device_status.to_host_vec(&stream)?;
            let reprojected = oracle.transform_slices(&inverse_lon, &inverse_lat, None)?;
            for i in 0..projected_x.len() {
                if inverse_status[i] != expected_inverse.2[i] as u8 {
                    return Err(format!(
                        "Clenshaw inverse status mismatch at zone {zone}, south={south}, row {i}: got {}, expected {}",
                        inverse_status[i], expected_inverse.2[i] as u8
                    )
                    .into());
                }
                if inverse_status[i] == 0 {
                    let error = (reprojected.0[i] - projected_x[i])
                        .hypot(reprojected.1[i] - projected_y[i]);
                    clenshaw_inverse_maximum_error = clenshaw_inverse_maximum_error.max(error);
                    if error > 1e-6 {
                        return Err(format!(
                            "Clenshaw inverse error {error} exceeds 1 micrometre at zone {zone}, south={south}, row {i}"
                        )
                        .into());
                    }
                }
            }
            clenshaw_inverse_rows += projected_x.len();
            rows += lon.len();
        }
    }
    println!(
        "rust-simt-karney6-v1: {rows} rows satisfy status and 1 micrometre gates; max error {maximum_error:.3e} m"
    );
    println!(
        "rust-simt-poder-engsager6-v2: {clenshaw_forward_rows} forward and {clenshaw_inverse_rows} inverse rows satisfy status and 1 micrometre gates; max errors {clenshaw_forward_maximum_error:.3e} m forward and {clenshaw_inverse_maximum_error:.3e} m inverse"
    );

    if !benchmark {
        return Ok(());
    }

    const BENCH_ROWS: usize = 1_000_000;
    const WARMUPS: usize = 20;
    const SAMPLES: usize = 101;
    let lon: Vec<f64> = (0..BENCH_ROWS)
        .map(|i| 0.25 + 5.5 * (i % 1000) as f64 / 999.0)
        .collect();
    let lat: Vec<f64> = (0..BENCH_ROWS)
        .map(|i| 2.0 + 78.0 * ((i / 1000) % 1000) as f64 / 999.0)
        .collect();
    let expected = cugeo_proj::Plan::from_epsg(4326, 32631, None)?.transform_slices(&lon, &lat, None)?;
    let dlon = DeviceBuffer::from_host(&stream, &lon)?;
    let dlat = DeviceBuffer::from_host(&stream, &lat)?;
    let mut dx = DeviceBuffer::<f64>::zeroed(&stream, BENCH_ROWS)?;
    let mut dy = DeviceBuffer::<f64>::zeroed(&stream, BENCH_ROWS)?;
    let mut ds = DeviceBuffer::<u8>::zeroed(&stream, BENCH_ROWS)?;
    let launch = LaunchConfig::for_num_elems(BENCH_ROWS as u32);
    for _ in 0..WARMUPS {
        unsafe {
            module.utm_forward(
                &stream,
                launch,
                &dlon,
                &dlat,
                &mut dx,
                &mut dy,
                &mut ds,
                31,
                false,
                selected_utm_runtime()?.arithmetic,
            )?;
        }
    }
    stream.synchronize()?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start =
            stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        unsafe {
            module.utm_forward(
                &stream,
                launch,
                &dlon,
                &dlat,
                &mut dx,
                &mut dy,
                &mut ds,
                31,
                false,
                selected_utm_runtime()?.arithmetic,
            )?;
        }
        let end = stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        samples.push(f64::from(start.elapsed_ms(&end)?));
    }
    let mut sorted_samples = samples.clone();
    sorted_samples.sort_by(f64::total_cmp);
    let median_ms = sorted_samples[SAMPLES / 2];
    let x = dx.to_host_vec(&stream)?;
    let y = dy.to_host_vec(&stream)?;
    let status = ds.to_host_vec(&stream)?;
    let mut benchmark_maximum_error = 0.0f64;
    for i in 0..BENCH_ROWS {
        if status[i] != expected.2[i] as u8 {
            return Err(format!("benchmark status mismatch at row {i}").into());
        }
        if status[i] == 0 {
            benchmark_maximum_error =
                benchmark_maximum_error.max((x[i] - expected.0[i]).hypot(y[i] - expected.1[i]));
        }
    }
    if benchmark_maximum_error > 1e-6 {
        return Err(format!(
            "benchmark maximum error {benchmark_maximum_error} exceeds 1 micrometre"
        )
        .into());
    }
    println!(
        "rust-simt-karney6-v1: {BENCH_ROWS} device-resident rows in {median_ms:.6} ms median ({:.3} million points/s); max error {benchmark_maximum_error:.3e} m",
        BENCH_ROWS as f64 / median_ms / 1000.0
    );

    for _ in 0..WARMUPS {
        unsafe {
            module.utm_forward_clenshaw(
                &stream,
                launch,
                &dlon,
                &dlat,
                &mut dx,
                &mut dy,
                &mut ds,
                31,
                false,
                selected_utm_runtime()?.arithmetic,
            )?;
        }
    }
    stream.synchronize()?;
    let mut forward_samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start =
            stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        unsafe {
            module.utm_forward_clenshaw(
                &stream,
                launch,
                &dlon,
                &dlat,
                &mut dx,
                &mut dy,
                &mut ds,
                31,
                false,
                selected_utm_runtime()?.arithmetic,
            )?;
        }
        let end = stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        forward_samples.push(f64::from(start.elapsed_ms(&end)?));
    }
    let mut sorted_forward_samples = forward_samples.clone();
    sorted_forward_samples.sort_by(f64::total_cmp);
    let clenshaw_forward_median_ms = sorted_forward_samples[SAMPLES / 2];
    let clenshaw_x = dx.to_host_vec(&stream)?;
    let clenshaw_y = dy.to_host_vec(&stream)?;
    let clenshaw_status = ds.to_host_vec(&stream)?;
    let mut clenshaw_benchmark_forward_error = 0.0f64;
    for i in 0..BENCH_ROWS {
        if clenshaw_status[i] != expected.2[i] as u8 {
            return Err(format!("Clenshaw benchmark forward status mismatch at row {i}").into());
        }
        if clenshaw_status[i] == 0 {
            clenshaw_benchmark_forward_error = clenshaw_benchmark_forward_error
                .max((clenshaw_x[i] - expected.0[i]).hypot(clenshaw_y[i] - expected.1[i]));
        }
    }
    if clenshaw_benchmark_forward_error > 1e-6 {
        return Err(format!(
            "Clenshaw benchmark forward error {clenshaw_benchmark_forward_error} exceeds 1 micrometre"
        )
        .into());
    }

    let device_easting = DeviceBuffer::from_host(&stream, &expected.0)?;
    let device_northing = DeviceBuffer::from_host(&stream, &expected.1)?;
    let expected_inverse = cugeo_proj::Plan::from_epsg(32631, 4326, None)?.transform_slices(
        &expected.0,
        &expected.1,
        None,
    )?;
    for _ in 0..WARMUPS {
        unsafe {
            module.utm_inverse_clenshaw(
                &stream,
                launch,
                &device_easting,
                &device_northing,
                &mut dx,
                &mut dy,
                &mut ds,
                31,
                false,
                selected_utm_runtime()?.arithmetic,
            )?;
        }
    }
    stream.synchronize()?;
    let mut inverse_samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start =
            stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        unsafe {
            module.utm_inverse_clenshaw(
                &stream,
                launch,
                &device_easting,
                &device_northing,
                &mut dx,
                &mut dy,
                &mut ds,
                31,
                false,
                selected_utm_runtime()?.arithmetic,
            )?;
        }
        let end = stream.record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        inverse_samples.push(f64::from(start.elapsed_ms(&end)?));
    }
    let mut sorted_inverse_samples = inverse_samples.clone();
    sorted_inverse_samples.sort_by(f64::total_cmp);
    let clenshaw_inverse_median_ms = sorted_inverse_samples[SAMPLES / 2];
    let inverse_lon = dx.to_host_vec(&stream)?;
    let inverse_lat = dy.to_host_vec(&stream)?;
    let inverse_status = ds.to_host_vec(&stream)?;
    let reprojected = cugeo_proj::Plan::from_epsg(4326, 32631, None)?.transform_slices(
        &inverse_lon,
        &inverse_lat,
        None,
    )?;
    let mut clenshaw_benchmark_inverse_error = 0.0f64;
    for i in 0..BENCH_ROWS {
        if inverse_status[i] != expected_inverse.2[i] as u8 {
            return Err(format!("Clenshaw benchmark inverse status mismatch at row {i}").into());
        }
        if inverse_status[i] == 0 {
            clenshaw_benchmark_inverse_error = clenshaw_benchmark_inverse_error
                .max((reprojected.0[i] - expected.0[i]).hypot(reprojected.1[i] - expected.1[i]));
        }
    }
    if clenshaw_benchmark_inverse_error > 1e-6 {
        return Err(format!(
            "Clenshaw benchmark inverse error {clenshaw_benchmark_inverse_error} exceeds 1 micrometre"
        )
        .into());
    }
    println!(
        "rust-simt-poder-engsager6-v2: {BENCH_ROWS} device-resident rows in {clenshaw_forward_median_ms:.6} ms forward ({:.3} million points/s) and {clenshaw_inverse_median_ms:.6} ms inverse ({:.3} million points/s); max errors {clenshaw_benchmark_forward_error:.3e} m forward and {clenshaw_benchmark_inverse_error:.3e} m inverse",
        BENCH_ROWS as f64 / clenshaw_forward_median_ms / 1000.0,
        BENCH_ROWS as f64 / clenshaw_inverse_median_ms / 1000.0,
    );
    if let Some(path) = std::env::var_os("CUGEO_PROJ_RUST_SIMT_OUTPUT") {
        let record = serde_json::json!({
            "schema": "cugeo.proj.rust-simt-run.v1",
            "qualification_status": "experimental-not-qualified",
            "backend": "cuda-oxide",
            "architecture": "sm_89",
            "public_abi": public_abi_record(),
            "correctness": {
                "oracle": "host PROJ selected by explicit EPSG pair through cugeo_proj::Plan",
                "horizontal_tolerance_metres": 1e-6,
                "karney_forward_rows": rows,
                "karney_forward_maximum_error_metres": maximum_error,
                "clenshaw_forward_rows": clenshaw_forward_rows,
                "clenshaw_inverse_rows": clenshaw_inverse_rows,
                "clenshaw_forward_maximum_error_metres": clenshaw_forward_maximum_error,
                "clenshaw_inverse_maximum_error_metres": clenshaw_inverse_maximum_error,
                "benchmark_forward_maximum_error_metres": clenshaw_benchmark_forward_error,
                "benchmark_inverse_maximum_error_metres": clenshaw_benchmark_inverse_error
            },
            "performance": {
                "corpus": "representative-zone31",
                "rows": BENCH_ROWS,
                "warmups": WARMUPS,
                "samples": SAMPLES,
                "timed_boundary": "single device-resident kernel launch on caller stream; preparation, allocation, transfer, synchronization, and materialization excluded",
                "karney_forward_raw_milliseconds": samples,
                "clenshaw_forward_raw_milliseconds": forward_samples,
                "clenshaw_inverse_raw_milliseconds": inverse_samples
            },
            "limits": [
                "Rust versus current CUDA C interleaved A/B is not part of this run",
                "adversarial performance corpus is not part of this run",
                "graph capture, concurrent workspace, Arrow Device, package integration, CUDA 12 and sm_75 remain unqualified"
            ]
        });
        std::fs::write(path, serde_json::to_vec_pretty(&record)?)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => run_exhaustive(true),
        [mode, request, response] if mode == "adapter" => run_adapter(
            std::path::Path::new(request),
            std::path::Path::new(response),
        ),
        _ => Err("usage: cugeo-proj-rust-simt [adapter <request.json> <response.json>]".into()),
    }
}

/// The `public_abi` object of the run record: the cugeo-proj C ABI version
/// whose `cugeo_proj_transform_io` the host layouts mirror, and the
/// compatibility checks the run performs.
fn public_abi_record() -> serde_json::Value {
    serde_json::json!({
        "version": cugeo_proj::ABI_VERSION,
        "compatibility_packet": "private lowering of cugeo_proj_transform_io",
        "checks": [
            "strided-aos",
            "exact-in-place",
            "sliced-input-validity",
            "sliced-output-validity",
            "row-status",
            "non-default-stream"
        ]
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn fixed_utm_accepts_real_plans_and_rejects_unknown_interpretations() {
        use super::cuda_argument_layouts as layout;
        let plan = cugeo_proj::Plan::from_crs("EPSG:4326", "EPSG:32631", None).unwrap();
        let mut wire = plan.experimental_cuda_stages().unwrap()[0];
        assert_eq!(
            super::fixed_zone_utm(&wire).unwrap(),
            (
                false,
                31,
                false,
                super::selected_utm_runtime().unwrap().arithmetic
            )
        );
        let catalog: serde_json::Value =
            serde_json::from_str(include_str!("../../../registry/cuda_argument_layouts.json"))
                .unwrap();
        let arithmetic = catalog["variants"]["utm_arithmetic"].as_object().unwrap();
        for profile in arithmetic
            .values()
            .map(|value| value.as_u64().unwrap() as f64)
        {
            wire.parameters[layout::slot::utm_fixed::ARITHMETIC_PROFILE] = profile;
            assert_eq!(
                super::fixed_zone_utm(&wire).unwrap(),
                (false, 31, false, profile as u32)
            );
        }
        let unknown = arithmetic
            .values()
            .map(|value| value.as_u64().unwrap())
            .max()
            .unwrap()
            + 1;
        for profile in [0.0, unknown as f64, 1.5, f64::NAN, f64::INFINITY] {
            wire.parameters[layout::slot::utm_fixed::ARITHMETIC_PROFILE] = profile;
            assert!(super::fixed_zone_utm(&wire).is_err());
        }
        wire.parameters[layout::slot::utm_fixed::ARITHMETIC_PROFILE] = 1.0;
        wire.argument_layout_version -= 1;
        assert!(super::fixed_zone_utm(&wire).is_err());
    }

    #[test]
    fn run_record_names_the_public_header_abi_version() {
        let header = include_str!("../../../include/cugeo/proj/proj.h");
        let version: u64 = header
            .lines()
            .find_map(|line| line.strip_prefix("#define CUGEO_PROJ_ABI_VERSION "))
            .and_then(|value| value.trim().trim_end_matches('u').parse().ok())
            .expect("proj.h defines CUGEO_PROJ_ABI_VERSION as a decimal");
        assert_eq!(super::public_abi_record()["version"], version);
    }
}
