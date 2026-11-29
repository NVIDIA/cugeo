// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::data::{
    ContextIdentity, DataResidency, DataVersion, DeviceIdentity, IdentityErrorCode, OwnerIdentity,
    ProducerSynchronization, RowDomain, RowDomainOwner, SynchronizationState, SynchronizationToken,
    MAX_CANONICAL_TOKEN_BYTES,
};
use std::collections::BTreeSet;

fn assert_copy<T: Copy>(_: T) {}

#[test]
fn cloned_domains_retain_identity_and_rebuilt_domains_do_not() {
    let original = RowDomain::try_new("catalog.points", 17).unwrap();
    let cloned = original.clone();
    let rebuilt = RowDomain::try_new("catalog.points", 17).unwrap();

    assert_eq!(original, cloned);
    assert_eq!(original.version(), cloned.version());
    assert_eq!(original.owner(), cloned.owner());
    assert_ne!(original, rebuilt);
    assert_ne!(original.version(), rebuilt.version());
    assert_ne!(original.owner(), rebuilt.owner());
    assert!(!original.same_owner(&rebuilt));
    assert_copy(original.version());
    assert_copy(original.owner());
}

#[test]
fn an_owner_handle_publishes_fresh_immutable_versions() {
    let owner = RowDomainOwner::try_new("input:0").unwrap();
    let first = owner.publish(0).unwrap();
    let next = owner.publish(u64::MAX).unwrap();

    assert_eq!(first.owner(), next.owner());
    assert_ne!(first.version(), next.version());
    assert!(first.same_owner(&next));
    assert_eq!(first.name(), "input:0");
    assert_eq!(next.name(), "input:0");
    assert_eq!(next.row_count(), u64::MAX);
}

#[test]
fn owner_names_are_fixed_and_preserve_arbitrary_utf8_exactly() {
    let name = "public schema/Δ rows\n(snapshot)";
    let owner = RowDomainOwner::try_new(name).unwrap();
    let empty = owner.publish(0).unwrap();
    let populated = owner.publish(42).unwrap();

    assert_eq!(owner.name(), name);
    assert_eq!(empty.name(), name);
    assert_eq!(populated.name(), name);
    assert_eq!(empty.owner(), owner.identity());
    assert_eq!(populated.owner(), owner.identity());

    let long_ascii = "a".repeat(MAX_CANONICAL_TOKEN_BYTES * 4 + 1);
    let long_ascii_owner = RowDomainOwner::try_new(long_ascii.clone()).unwrap();
    assert_eq!(long_ascii_owner.publish(1).unwrap().name(), long_ascii);

    let long_multibyte = "領域 🛰️ ".repeat(MAX_CANONICAL_TOKEN_BYTES);
    assert!(long_multibyte.len() > MAX_CANONICAL_TOKEN_BYTES);
    let multibyte_owner = RowDomainOwner::try_new(long_multibyte.clone()).unwrap();
    assert_eq!(multibyte_owner.name(), long_multibyte);
    assert_eq!(multibyte_owner.publish(2).unwrap().name(), long_multibyte);
}

#[test]
fn row_domain_names_reject_only_empty_values() {
    let error = RowDomainOwner::try_new("").err().unwrap();
    assert_eq!(error.code(), IdentityErrorCode::InvalidName);
    assert_eq!(error.subject(), "row domain name");
    assert_eq!(
        error.to_string(),
        "invalid row domain name: expected a nonempty UTF-8 string"
    );
    assert_eq!(
        RowDomain::try_new("", 0).unwrap_err().code(),
        IdentityErrorCode::InvalidName
    );
}

#[test]
fn independent_owner_handles_never_share_authority() {
    let first_owner = RowDomainOwner::try_new("same metadata").unwrap();
    let second_owner = RowDomainOwner::try_new("same metadata").unwrap();
    let first = first_owner.publish(9).unwrap();
    let second = second_owner.publish(9).unwrap();

    assert_ne!(first_owner.identity(), second_owner.identity());
    assert_ne!(first.owner(), second.owner());
    assert_ne!(first.version(), second.version());
    assert!(!first.same_owner(&second));
}

#[test]
fn fresh_versions_are_unique_under_concurrent_generation() {
    let threads: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                (0..256)
                    .map(|_| DataVersion::fresh().unwrap())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let versions: Vec<_> = threads
        .into_iter()
        .flat_map(|thread| thread.join().unwrap())
        .collect();
    let unique: BTreeSet<_> = versions.iter().copied().collect();
    assert_eq!(unique.len(), versions.len());

    let owner_a = RowDomain::try_new("owner-a", 0).unwrap().owner();
    let owner_b = RowDomain::try_new("owner-b", 0).unwrap().owner();
    assert_ne!(owner_a, owner_b);
    assert_copy::<OwnerIdentity>(owner_a);
}

#[test]
fn device_identity_distinguishes_kind_ordinal_context_and_sync() {
    let context_a = ContextIdentity::fresh().unwrap();
    let context_b = ContextIdentity::fresh().unwrap();
    let sync_a = SynchronizationToken::fresh().unwrap();
    let sync_b = SynchronizationToken::fresh().unwrap();
    let base = DeviceIdentity::try_new(
        "cuda",
        0,
        context_a,
        ProducerSynchronization::Pending(sync_a),
    )
    .unwrap();

    assert_eq!(base, base.clone());
    assert_ne!(
        base,
        DeviceIdentity::try_new(
            "hip",
            0,
            context_a,
            ProducerSynchronization::Pending(sync_a)
        )
        .unwrap()
    );
    assert_ne!(
        base,
        DeviceIdentity::try_new(
            "cuda",
            1,
            context_a,
            ProducerSynchronization::Pending(sync_a)
        )
        .unwrap()
    );
    assert_ne!(
        base,
        DeviceIdentity::try_new(
            "cuda",
            0,
            context_b,
            ProducerSynchronization::Pending(sync_a)
        )
        .unwrap()
    );
    assert_ne!(
        base,
        DeviceIdentity::try_new(
            "cuda",
            0,
            context_a,
            ProducerSynchronization::Pending(sync_b)
        )
        .unwrap()
    );
    assert_ne!(
        base,
        DeviceIdentity::try_new("cuda", 0, context_a, ProducerSynchronization::Ready).unwrap()
    );

    assert_eq!(base.kind(), "cuda");
    assert_eq!(base.ordinal(), 0);
    assert_eq!(base.context(), context_a);
    assert_eq!(
        base.producer_synchronization().state(),
        SynchronizationState::Pending
    );
    assert_eq!(base.producer_synchronization().token(), Some(sync_a));
}

#[test]
fn residency_equality_is_an_exact_snapshot_comparison() {
    let context = ContextIdentity::fresh().unwrap();
    let device =
        DeviceIdentity::try_new("cuda", 2, context, ProducerSynchronization::Ready).unwrap();
    assert_eq!(DataResidency::Host, DataResidency::Host);
    assert_eq!(
        DataResidency::Device(device.clone()),
        DataResidency::Device(device)
    );
    assert_ne!(
        DataResidency::Host,
        DataResidency::Device(
            DeviceIdentity::try_new("cuda", 2, context, ProducerSynchronization::Ready).unwrap()
        )
    );
}

#[test]
fn device_kind_uses_the_same_bounded_canonical_vocabulary() {
    assert_eq!(MAX_CANONICAL_TOKEN_BYTES, 1_024);
    let context = ContextIdentity::fresh().unwrap();
    for kind in ["", "cuda device", "cuda/device"] {
        let error =
            DeviceIdentity::try_new(kind, 0, context, ProducerSynchronization::Ready).unwrap_err();
        assert_eq!(error.code(), IdentityErrorCode::InvalidName);
        assert_eq!(error.subject(), "device kind");
        assert!(error.to_string().contains("[A-Za-z0-9._:-]"));
    }
    assert!(DeviceIdentity::try_new(
        "x".repeat(MAX_CANONICAL_TOKEN_BYTES),
        0,
        context,
        ProducerSynchronization::Ready
    )
    .is_ok());
    assert_eq!(
        DeviceIdentity::try_new(
            "x".repeat(MAX_CANONICAL_TOKEN_BYTES + 1),
            0,
            context,
            ProducerSynchronization::Ready
        )
        .unwrap_err()
        .code(),
        IdentityErrorCode::InvalidName
    );
}
