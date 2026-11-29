// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a test compares an overlay vertex or area with the reference's,
//! the Rust statement of the overlay contract's tolerance
//! (`backends/cuda/contracts/geometry-overlay.md`, "Numerics"; the
//! SDK tests' statement is `backends/cuda/tests/geometry/overlay_tolerance.hpp`):
//! a computed crossing lies within 4 eps x S of the reference's (the
//! engine's crossings are double-double, within an ulp plus
//! 2^-98 S / sin(angle) of the exact point), and an area within
//! 8 eps x S^2 of the reference's, S the largest coordinate magnitude involved.
//! A caller here
//! does not know which vertices are operand vertices, so every vertex may
//! move by that much; the SDK tests hold operand vertices bit for bit.

/// A computed vertex may lie this many binary64 epsilons times S away.
pub const VERTEX_EPSILONS: f64 = 4.0;

/// Whether `actual` is `expected` within the contract's tolerance at scale `s`.
pub fn vertex_within(actual: (f64, f64), expected: (f64, f64), s: f64) -> bool {
    if actual.0.to_bits() == expected.0.to_bits() && actual.1.to_bits() == expected.1.to_bits() {
        return true;
    }
    (actual.0 - expected.0).hypot(actual.1 - expected.1) <= VERTEX_EPSILONS * f64::EPSILON * s
}

/// Whether `actual` is `expected` within the tolerance of a record whose
/// near-coincident input vertices cuGeo may represent by other copies than
/// the reference (`backends/cuda/contracts/region-union.md`,
/// "Tolerance noder"): every vertex compares as a computed one, within the
/// paired retry's first tolerance S / 1e12.
pub fn snap_order_vertex_within(actual: (f64, f64), expected: (f64, f64), s: f64) -> bool {
    vertex_within(actual, expected, s)
        || (actual.0 - expected.0).hypot(actual.1 - expected.1) <= s / 1e12
}

/// An area may lie this many binary64 epsilons times S^2 away.
pub const AREA_EPSILONS: f64 = 8.0;

/// Whether the finite `actual` area is the finite `expected` one within the
/// contract's tolerance at scale `s`.
pub fn area_within(actual: f64, expected: f64, s: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && (actual - expected).abs() <= AREA_EPSILONS * f64::EPSILON * s * s
}
