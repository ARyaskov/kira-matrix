# KIRA integration

The table records GitHub default branches, local tracking checkouts and the published kira-umi release. HTTP access did not expose the remote default branch for the marked local checkouts. Availability for `kira-count` remains unverified.

| Repository | Revision | Manifest version | Responsibility |
| --- | --- | --- | --- |
| kira-scio | [685992afe445](https://github.com/ARyaskov/kira-scio/tree/685992afe445a5a659cb4d3bbfaaa40597adfe5e) | 0.3.0 | Single-cell ingestion and format-specific metadata |
| kira-shared-sc-cache | [138b23ed4c2e](https://github.com/ARyaskov/kira-shared-sc-cache/tree/138b23ed4c2e2f14e9991b508237d6a94cb8f93d) | 0.3.0 | Cache storage and memory mapping |
| kira-scg | [3b7c93459095](https://github.com/ARyaskov/kira-scg/tree/3b7c934590958acc74d05f096b292464267be9c5) | 0.2.0 | Single-cell workflow, statistics, HVG, marker tests, pseudobulk and PCA |
| kira-simd | [abc71ac637f9](https://github.com/ARyaskov/kira-simd/tree/abc71ac637f9145eecba001db751d8dd6cf80e05) | 0.1.0 | Shared byte scanning, parsing, masks and numerical SIMD |
| kira_kv_engine | [0b27a4cbcd71](https://github.com/ARyaskov/kira_kv_engine/tree/0b27a4cbcd716c4805af39e609f0a3f86c10267b) | 0.13.2 | MPH, PtrHash, PHastR, PGM, exact membership and hybrid indexing |
| kira-organelle | [64a6e4ad96e0](https://github.com/ARyaskov/kira-organelle/tree/64a6e4ad96e0ab6e929c1a9eef21dc71840fcb27) | 0.3.0 | QC orchestration and contract exports |
| kira-spliceqc | [8fc91bcb9cbb](https://github.com/ARyaskov/kira-spliceqc/tree/8fc91bcb9cbba8508ab009edb677b1df7aaec9a4) | 0.5.0 | Splicing workflow and measured PSI |
| kira-mitoqc | [f985518fa283](https://github.com/ARyaskov/kira-mitoqc/tree/f985518fa283ceef04e0611ea9f932bd107a11bb) | 0.3.0 | Mitochondrial QC workflow |
| kira-riboqc | [29f762f70d9a](https://github.com/ARyaskov/kira-riboqc/tree/29f762f70d9a11eb88ac3be4deff8b5d724fb536) | 0.2.0 | Ribosomal QC workflow |
| kira-spatial | [09f6a7070d77](https://github.com/ARyaskov/kira-spatial/tree/09f6a7070d77a3aa0771bd09de07031b96299247) | 0.4.0 | Spatial pipeline orchestration |
| kira-spatial-io | [72ce1aad4467](https://github.com/ARyaskov/kira-spatial-io/tree/72ce1aad4467507b078e827ecfd973cde01300cf) | 0.3.0 | Spatial dataset adapters and H5AD export |
| kira-spatial-field | [42552fe2af40](https://github.com/ARyaskov/kira-spatial-field/tree/42552fe2af40028b113d058ad3a2084baf214850) | 0.3.0 | Spatial field, normalization and gene panel reductions |
| kira-fastq | [4d1ed9b6ea7f](https://github.com/ARyaskov/kira-fastq/tree/4d1ed9b6ea7ff55185b4a81be5a1402227a1373a) | 0.5.0 | FASTQ parsing, validation and streaming |
| kira-atac | [c737f45816e6](https://github.com/ARyaskov/kira-atac/tree/c737f45816e643f7a056daf212045b8afa865afa9e192d92cdf2348ff648d98f) (local tracking checkout) | 0.1.0 | ATAC workflow |
| kira-count | GitHub did not expose HEAD | Unverified | Unverified |
| kira-umi | [v0.1.0](https://github.com/ARyaskov/kira-umi/releases/tag/v0.1.0) | [0.1.0](https://crates.io/crates/kira-umi/0.1.0) | UMI processing and molecule counts in MEX format |
| kira-junctions | [83821757045b](https://github.com/ARyaskov/kira-junctions/tree/83821757045b975e6951508cd9fcdc3ffd33aef6b5a7394c9a2343c0d52e22df) (local tracking checkout) | 0.1.0 | Splice-junction workflow |
| kira-pairs | [7d7b1fa3d13a](https://github.com/ARyaskov/kira-pairs/tree/7d7b1fa3d13a7b049103254c5d12450c3feb6302) | 0.2.0 | Paired-contact parsing, sorting, binning and deduplication |
| kira-biodata-manager | [47c66da226d6](https://github.com/ARyaskov/kira-biodata-manager/tree/47c66da226d6c81c33ad04315f6e6ab753b65c9d) | 0.4.0 | Dataset discovery, transport and provenance |

## Published kira-umi matrices

The [PBMC fixture](../tests/fixtures/pbmc_umi/README.md) checks integer
molecule counts, labeled feature rows and namespaced cell columns. The
standard test reads a saved MEX. Rebuild plain and compressed MEX with the
published CLI and check both through the same reader and column sums with

```sh
cargo install kira-umi --version '=0.1.0' --locked
cargo test --locked -p kira-matrix --test umi_release -- --include-ignored
```

## Ingestion and storage

The external kira-scio 0.4 reader returns typed CSC arrays and ordered feature and barcode annotations. Use its typed reads for exact integers. The integration checks the shared structural invariants and borrows all buffers. The table above records historical snapshots.

The CLI reads KORG v1 and dense KIRAMTX v1 using the published
[`kira-shared-sc-cache 0.3.0`](https://crates.io/crates/kira-shared-sc-cache/0.3.0).
Rebuild caches from older writers even if the numeric version is v1.
Both CLI paths take a validated private snapshot. The library adapters
borrow the resulting slices. A caller using a file-backed mapping must
prevent in-place changes until the view and its borrows are dropped.

KORG stores features by cells in CSC order. Stable IDs take priority over
display names. Dense expression stores features by samples in row-major
order with f32 expression values or exact u64 counts. Use `inspect` for the
transform and mode, `var` for IDs, `var --symbols` for display names, and
`obs` for column labels. Layer export and independent sparse layer alignment
remain the responsibility of the cache producer.

## Numerical boundaries

`kira-scg` pins `kira-scio` 0.3.0 in its lockfile and reexports its matrix. The first migration can use borrowed views for generic reduction and multiplication. Compare the moments, PCA residuals, marker test conventions and pseudobulk count behavior before replacing those workflow calls. Keep HVG, rank tests, AUROC, cell annotation and threshold decisions in `kira-scg`. Its dependency should point to the numerical crate. The numerical crate must never depend on it.

`kira-simd` 0.1.0 supplies f32 AXPY, dot products, f32/f64 and u32/u64 reductions, byte scanning and comparisons. The f64 SpMM kernel in this crate requires a contiguous f64 AXPY, which that release does not export. Existing f32 operations can be shared with the runtime dispatch, AVX2 and NEON features once the numerical semantics match. The optional SSE backend is unnecessary.

`kira_kv_engine` exposes exact integer indexes, membership modes, PtrHash, PHastR, PGM and hybrid builders. Use membership-verified mappings when attaching these to persistent axis metadata. In-memory selection currently needs only temporary hash lookups. Benchmark repeated large-axis indexing before adding static index construction.

`kira-spatial-io` exposes bins-by-features `BinsCsr` with u32 feature indexes and a choice of u32 or u64 offsets. Adopt a borrowed adapter after validating the payload semantics. Keep field materialization and panel scoring in `kira-spatial-field`. SpliceQC now requires explicit Gene Expression annotations in KORG v1 files written by `kira-shared-sc-cache` 0.3.0. Splicing PSI needs measurement masks. ATAC and junction producers should pass axis identities with their sparse values. `kira-pairs` keeps contact binning and pair processing, and can hand generic matrix code validated bin coordinates. FASTQ, UMI grouping and data acquisition remain producer responsibilities.
