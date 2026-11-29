CCCL headers are dependencies, not copied into the public SDK. Supported builds
use CCCL >=3.3,<4, matching the RAPIDS 26.12 RMM floor, and record the exact
version, provenance and complete public-header closure in their build identity.
The reference CCCL 3.3.0 archive and normalized header-closure SHA-256 values are
recorded in ../../contracts/dependencies.json for reproducible floor qualification.

Ordinary builds accept compatible releases in that range. Qualification may
provide an exact expected closure digest, so a future minor update is an explicit
requalification event without making that minor version a build-time requirement.

The accompanying LICENSE is copied unchanged from that pinned CCCL source.
Individual source files also retain their original licensing notices upstream.
