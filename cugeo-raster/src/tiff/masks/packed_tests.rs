// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn mask_storage_test_block(stored: usize, decoded: usize, fill_order: u16) -> MaskStorageBlock {
    MaskStorageBlock {
        chunk: 0,
        file_offset: 0,
        stored_bytes: stored,
        origin: [0, 0],
        width: 1,
        rows: 1,
        row_bytes: 1,
        decoded_bytes: decoded,
        crop: [0, 0, 1, 1],
        destination: [0, 0],
        fill_order,
        #[cfg(feature = "cuda")]
        plane: 0,
        #[cfg(feature = "cuda")]
        pixel_bits: 1,
    }
}

#[test]
fn mask_storage_physical_length_bounds_are_resource_errors() {
    for (stored, decoded) in [(0, 0), (MAX_CHUNK_BYTES, 1), (1, MAX_CHUNK_BYTES)] {
        assert!(mask_storage_test_block(stored, decoded, 1)
            .validate_lengths()
            .is_ok());
    }
    for (stored, decoded) in [(MAX_CHUNK_BYTES + 1, 1), (1, MAX_CHUNK_BYTES + 1)] {
        let block = mask_storage_test_block(stored, decoded, 1);
        assert!(matches!(
            block.validate_lengths(),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            block.validate_workspace(0, 0, usize::MAX),
            Err(Error::ResourceLimit(_))
        ));
    }
}

#[test]
fn mask_storage_host_workspace_keeps_all_live_buffers_and_overflow_guards() {
    for fill_order in [1, 2] {
        let block = mask_storage_test_block(17, 13, fill_order);
        let (output, codec_owner) = (11, 7);
        // The host decoder keeps output, encoded input, decoded bytes plus
        // overflow sentinel, codec state and optional reversed input live.
        let allocations = [
            output,
            17,
            13 + 1,
            codec_owner,
            if fill_order == 2 { 17 } else { 0 },
        ];
        let exact: usize = allocations.into_iter().sum();
        assert_eq!(
            block
                .validate_workspace(output, codec_owner, exact)
                .unwrap(),
            exact
        );
        assert!(matches!(
            block.validate_workspace(output, codec_owner, exact - 1),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            block.validate_workspace(usize::MAX, codec_owner, usize::MAX),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            block.validate_workspace(output, usize::MAX, usize::MAX),
            Err(Error::ResourceLimit(_))
        ));
    }
}
