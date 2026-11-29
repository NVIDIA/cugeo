// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_cuda::Pairing;
#[test]
fn descriptor_guards_precede_empty_evaluation_and_preserve_missing_rows() {
    assert_eq!(Pairing::BroadcastPoint.pair_count(1, 0).unwrap(), 0);
    assert_eq!(Pairing::BroadcastRegion.pair_count(0, 1).unwrap(), 0);
    assert_eq!(
        Pairing::BroadcastPoint.pair_count(0, 0).unwrap_err().status,
        1
    );
    assert_eq!(
        Pairing::BroadcastRegion
            .pair_count(0, 2)
            .unwrap_err()
            .status,
        1
    );
    assert_eq!(Pairing::Aligned.pair_count(0, 1).unwrap_err().status, 1);
    assert_eq!(
        Pairing::Indexed {
            points: &[],
            regions: &[]
        }
        .pair_count(5, 6)
        .unwrap(),
        0
    );
    assert_eq!(
        Pairing::Indexed {
            points: &[u64::MAX, 1, 1],
            regions: &[0, u64::MAX, 0]
        }
        .pair_count(2, 1)
        .unwrap(),
        3
    );
    for pairing in [
        Pairing::Indexed {
            points: &[2],
            regions: &[0],
        },
        Pairing::Indexed {
            points: &[0],
            regions: &[1],
        },
        Pairing::Indexed {
            points: &[],
            regions: &[0],
        },
    ] {
        assert_eq!(pairing.pair_count(2, 1).unwrap_err().status, 1);
    }
}
