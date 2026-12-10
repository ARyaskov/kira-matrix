# Security

Report suspected vulnerabilities through private security reporting on the repository if enabled. Avoid including secrets, private input data or personal information in diagnostic examples.

The normal security workflow checks the exact lockfile with RustSec through both cargo-audit and cargo-deny, enforces dependency source and license policy, and gates asset and crate publication. It refreshes advisory data. Native HDF5 is optional. The exact sparse H5AD reader accepts only built-in shuffle, Fletcher32 and DEFLATE filters.

The Rust SIMD unsafe blocks operate only after context-specific feature detection. Each reads and writes a complete in-bounds segment over separate input and output buffers. The two kernels use instructions requiring AVX2 or Advanced SIMD, respectively. Mapping and atomic cache writes use upstream facilities. Keep mapped KIRA files immutable for the lifetime of a view.

Sparse and archived input lengths, offsets and indexes are validated. NPZ reads cap compressed and uncompressed sizes, check storage categories, and reject object arrays. Parsed records are never treated as executable code. CLI matrix outputs are staged in the destination directory before publication.

The optional HDF5 record adapter checks field names, subarray extents and buffer lengths before synchronous HDF5 reads and writes under the HDF5 lock. The native memory layout uses aligned initialized buffers and a call-scoped owner for variable-length strings. The Zarr compound adapter checks field paths and payload widths before applying extension metadata. Outputs publish only after all blocks succeed.

## Scoped build dependency exception

[RUSTSEC-2024-0436](https://rustsec.org/advisories/RUSTSEC-2024-0436.html) identifies `paste` 1.0.15 as unmaintained. The verified Zarr 0.23.14 build pulls this procedural macro through `zarrs`, `zarrs_data_type` and `zarrs_plugin`. The recorded advisory concerns maintenance status. The macro executes at build time, and the default binaries omit the optional Zarr feature.

The gate accepts this exact version and dependency path until 2027-01-10 UTC. Cargo.lock fixes the source checksum. The exception expires automatically and ceases to apply if the version or any immediate user changes. Other advisories retain the normal gate. Review for an upstream removal before expiry. [RustSec tracking issue](https://github.com/rustsec/advisory-db/issues/2203)

[RUSTSEC-2026-0253](https://rustsec.org/advisories/RUSTSEC-2026-0253.html) covers panic safety in `lru` 0.16.4 when popping a key whose destructor panics. The locked consumers are `zarrs` 0.23.14 and `zarrs_filesystem` 0.3.14. This adapter explicitly disables the filesystem handle cache and uses ordinary array subset APIs without constructing the optional decoded chunk LRU. The filesystem cache key is also a wrapper around `String` with no custom destructor. The default binaries omit Zarr.

The gate accepts the reviewed graph through the same expiry. A changed consumer or package version restores the normal gate. Recheck the upstream manifests for a dependency on lru 0.18.2 or newer before expiry. [Upstream lru fix](https://github.com/jeromefroe/lru-rs/pull/238)
