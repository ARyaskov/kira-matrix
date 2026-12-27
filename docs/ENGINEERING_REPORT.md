# Engineering report

## Implementation

The project is a single Rust 2024 library and CLI pinned to 1.100.1. The numerical layer provides typed COO, CSR and CSC, validated borrowed views, sparse block iteration, independent offsets and index widths, layout conversion, selection and reindexing, stacking, reductions and sparse algebra. Kernels return structured errors. Explicit zeros remain structural entries until eliminated. Masked measurements and optional metadata fields retain a separate missing state.

See [feature inventory](FEATURES.toml) for commands and build features, [matrix model](MATRIX_MODEL.md) for invariants, [algorithm notes](ALGORITHMS.md) for construction, transpose, statistics, arithmetic and SIMD, and [KIRA integration](KIRA_INTEGRATION.md) for inspected upstream revisions and migration boundaries.

## Numerical evidence

Compact integer values widen to checked 64-bit accumulation for ordinary count reductions, grouping and products. Streamed integer totals use checked i128. Explicit dtype conversion rejects unrepresentable values. Floating operations accumulate in deterministic traversal order. Matrix products have configurable fill and work limits. Stable moments account for implicit zeros, and clipped or fused value operations preserve mathematical zero.

The native release suite passed 28 integration tests and a Rustdoc example. Two additional parser tests passed 32,768 deterministic mutations each. The native host tests cover array validation, count exactness above 2^53, offsets and large coordinates, matrix-selection semantics, KIRA binary reads, a dense oracle for generated sparse products, and analytic PCA/SVD validation. The AVX2 SpMM path is exercised with full vectors and tails. The NEON implementation is compiled on the AArch64 target without native runtime evidence on the local host. See [decomposition details](PCA_SVD_LSI.md).

## Interoperability

SciPy 1.18.1 with NumPy 2.5.5 passed 36 format round trips and separate duplicate and f32 checks. AnnData 0.14.0 with h5py 3.16.0 passed gzip-compressed X, counts layer, raw/X and label checks. Matrix Market, supported SciPy sparse NPZ archives, published KIRA count cache v1 and dense expression cache v1 are supported at the levels described in [compatibility](COMPATIBILITY.md). AnnData sparse slot ingestion preserves primitive values and independent layer patterns. The follow-up adds metadata-preserving H5AD and Zarr writes for operations that retain the axes. R Matrix object transport and BPCells comparisons remain open. No external KIRA repositories were changed.

## Performance and memory

The [benchmark record](BENCHMARKS.md) documents measured reference results, data, CPU and limitations. Aligned axis sums and dense panel products can distribute independent compressed segments across workers. Streamed Matrix Market sums, external coordinate canonicalization and existing KIRA mappings cover limited out-of-core paths. Multithreaded scaling measurements, custom compressed formats and end-to-end time and RSS benchmarks on real biological workloads remain open.

## Security and release

CI covers pinned Rust builds, format, Clippy, tests, Rustdoc, compatibility, security and package inspection. The initial baseline passed Cargo-audit 0.23.0 and cargo-deny. The later Zarr dependency graph adds two version-scoped advisory exceptions with an enforced expiry and source-level review in the security policy. Cargo-deny also passed all-feature bans, license and source policy with warnings about dependency versions and unused license allowances. The HDF5 license allowance is pinned to the inspected native source package version. The initial faer projection dependency was replaced by nalgebra 0.35.0 after RustSec reported an unmaintained transitive macro. Publishing is gated by audit and validation. Actionlint 1.7.12 passed for all configured workflows. The Linux x86_64 GNU archive passed an exact-count smoke test and SHA-256 verification. Its CycloneDX SBOM passed the 1.7.2 schema and dependency graph checks for 79 locked components. The local work does not create tags or publish artifacts. See [security policy](../SECURITY.md) and [release configuration](RELEASING.md). The hosted target matrix, sanitizer and Miri runs, R/BPCells tests and full production distribution are not demonstrated here.

## Local commit sequence

- `7fd18b1` adds typed matrix storage, invariant checks and the pinned toolchain.
- `4231f61` adds sparse numerical algorithms and the AVX2 and NEON kernels.
- `3d02440` adds the first Matrix Market CLI and KIRA cache adapters.
- `b5c34cb` adds sparse interchange, exact casts, external sorting, annotation, decompositions and numerical coverage.
- The final documentation and workflow commit records the release procedures, measurements and remaining scope.

## AnnData follow-up

`ab65938` adds byte-for-byte H5AD copies and atomic sparse updates using the source dataset as the metadata owner. The AnnData fixture verifies the full dataset components alongside independent sparse slot values. The Zarr follow-up uses the same axis-preserving contract for local v2 and v3 stores, retaining independent layer and raw patterns. AnnData 0.14.0 and Python Zarr 3.4.2 provide the external reference.

Backed H5AD and Zarr support sums, statistics, contiguous slicing, arbitrary selection and reindexing, grouping, sparse-dense products, Matrix Market export, transposition and concatenation, and row normalization. The native range-reader test bounds all requests and checks duplicate indexes that straddle blocks. The final debug suites passed 32 tests with all features and 23 with no default features. The AnnData fixture compares backed operations against NumPy and SciPy for H5AD and both Zarr versions.

A Linux x86-64 debug run summed a synthetic H5AD file of 192,008,208 bytes with 16,000,000 stored uint64 values equal to 2^53 + 1 in one CSR row. With 65,536 entries per read, the exact result matched a Python integer oracle under a 96 MiB virtual memory limit. Peak RSS was 24,880 KiB. This measurement covers one HDF5 streaming reduction. Spillable annotation-aware concatenation and reindexing, spillable group accumulators and out-of-core decompositions remain open. The subsequent native transfer supports H5AD and Zarr for the portable AnnData encodings and applies axis selection to aligned annotations. AnnData 0.14.0 checked both transfer directions for the v0.13 and v0.14 writer profiles, plus cross-format and same-container selection for H5AD and Zarr v2/v3 inputs. The interoperability fixture verifies preserved annotations, dense and sparse arrays, repeated and empty selections, source immutability and atomic rejection of unsupported metadata. Whole-dataset transcoding and annotated axis selection now read array payloads in configurable blocks and spill sparse projection maps to disk. Native record transfer and reversible custom attribute envelopes extend the portable metadata coverage. See [Zarr compatibility](ZARR_COMPATIBILITY.md) and [backed operations](OUT_OF_CORE.md).

The streaming follow-up checked both transfer directions and an annotated dense slice against every element of a 270,349,392-byte input under a 192 MiB Linux address-space limit. The three CLI operations peaked at 42,988, 42,740 and 43,136 KiB RSS, respectively. A separate 206,721,072-byte sparse H5AD input verified 15,250,122 selected values and their compressed indexes under the same limit, with 57,148 KiB peak RSS. These are synthetic x86-64 debug measurements. The compatibility fixture also verifies structured records through AnnData 0.14.0 and the exact restoration of nested JSON, high-precision numbers, floating-point bit patterns and empty attribute dimensions.

The recursive record fixture uses independent Python H5AD and Zarr v2/v3 encoders, plus a manually serialized Zarr v2 subarray dtype. AnnData 0.14.0 verifies signed and unsigned widths, field order, exact nested values, multidimensional subarrays restored to HDF5, empty arrays and the forward Zarr bytes and schema. h5py verifies native HDF5 fixed UTF-8 compound data that the AnnData reader cannot decode.
