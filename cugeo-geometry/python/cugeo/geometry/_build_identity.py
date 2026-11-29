# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed view of the native image's build identity.

Owns: the Python types of ``cugeo.geometry.build_identity()`` and their JSON
form. Does not own: loading or validating the image; Rust does both through
the same bootstrap that SQL execution uses.
"""

from dataclasses import asdict, dataclass

from . import _rust


@dataclass(frozen=True)
class BuildComponent:
    """One record of the image's build identity.

    ``kind`` is the record's ``CUGEO_GEOMETRY_CUDF_BUILD_*`` value. ``identity`` is the
    record's SHA-256 digest of the exact paths, file hashes, versions and
    flags that went into it, in lowercase hexadecimal. Kinds 7–10 carry the
    content-derived component schema identity in ``version``. For the
    ``cuda-provider`` and ``cuda-profile`` records, ``version`` holds
    the provider or profile name rather than a version.
    """

    kind: int
    name: str
    version: str
    identity: str


@dataclass(frozen=True)
class CudaSdkIdentity:
    """The cugeo-geometry-cuda SDK the image was built against and binds to.

    ``version`` and ``identity`` are the ``cugeo-geometry-cuda`` record's; the
    provider identity equals ``identity``. ``qualification_identity`` is the
    ``cuda-profile`` record's digest.
    """

    version: str
    identity: str
    provider: str
    profile: str
    qualification_identity: str


@dataclass(frozen=True)
class BuildIdentity:
    """The exact cuGeo native build that queries in this process load.

    ``complete_backend_digest`` covers the ten build-input records and is the
    value ``CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST`` pins. ``library`` is the
    canonical path of the loaded image.
    """

    library: str
    contract_digest: str
    complete_backend_digest: str
    components: tuple[BuildComponent, ...]
    cuda_sdk: CudaSdkIdentity

    def component(self, name: str) -> BuildComponent:
        """The record with this name, such as ``"libcudf"`` or ``"cccl"``."""
        for component in self.components:
            if component.name == name:
                return component
        raise KeyError(name)

    def to_dict(self) -> dict:
        """A JSON-serialisable dictionary of every field."""
        out = asdict(self)
        out["components"] = list(out["components"])
        return out


def build_identity() -> BuildIdentity:
    """Report the build identity of the image named by CUGEO_GEOMETRY_CUDF_LIBRARY.

    This is the image ``cugeo.geometry.sql`` loads, checked against the
    optional CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST pin in the same way. Reading
    it does not initialize CUDA. A missing or unloadable library, a pin
    mismatch, or an identity that breaks the C ABI contract raises
    ``cugeo.geometry.QueryError``; an image that a library loaded first keeps
    from loading raises it with ``refusal_class`` ``"missing_capability"`` and
    ``conflicting_library`` naming that library's soname.
    """
    report = _rust.build_identity()
    components = tuple(BuildComponent(**component) for component in report["components"])
    by_name = {component.name: component for component in components}

    def record(name):
        if name not in by_name:
            raise _rust.QueryError(f"the native build identity has no {name} record")
        return by_name[name]

    spatial, provider, profile = (
        record(name) for name in ("cugeo-geometry-cuda", "cuda-provider", "cuda-profile")
    )
    return BuildIdentity(
        library=report["library"],
        contract_digest=report["contract_digest"],
        complete_backend_digest=report["complete_backend_digest"],
        components=components,
        cuda_sdk=CudaSdkIdentity(
            version=spatial.version,
            identity=spatial.identity,
            provider=provider.version,
            profile=profile.version,
            qualification_identity=profile.identity,
        ),
    )
