// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The probe outcomes of the reference catalog fixture
//! (`tests/fixtures/reference-catalog`): the `resolutions-NN.json`
//! shards its manifest hashes, read in name order and concatenated.

use sha2::{Digest, Sha256};

/// Every probe, in the generator's derived order. Panics when the manifest
/// lists no shard, a shard is unreadable or differs from its manifest
/// SHA-256, or the probes differ in number from the manifest's
/// `probe_count`.
pub fn reference_probes() -> Vec<serde_json::Value> {
    let directory = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/reference-catalog"
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(format!("{directory}/manifest.json")).expect("catalog manifest"),
    )
    .expect("catalog manifest JSON");
    let mut shards: Vec<_> = manifest["sha256"]
        .as_object()
        .expect("manifest digests")
        .iter()
        .filter(|(name, _)| name.starts_with("resolutions-"))
        .collect();
    shards.sort_by(|left, right| left.0.cmp(right.0));
    assert!(!shards.is_empty(), "the manifest lists no resolution shard");
    let mut probes = Vec::new();
    for (name, digest) in shards {
        let payload = std::fs::read(format!("{directory}/{name}")).expect("resolution shard");
        assert_eq!(
            Some(format!("{:x}", Sha256::digest(&payload)).as_str()),
            digest.as_str(),
            "{name} differs from its manifest digest"
        );
        probes.extend(
            serde_json::from_slice::<Vec<serde_json::Value>>(&payload).expect("shard JSON"),
        );
    }
    assert_eq!(
        manifest["probe_count"].as_u64(),
        Some(probes.len() as u64),
        "probe count"
    );
    probes
}
