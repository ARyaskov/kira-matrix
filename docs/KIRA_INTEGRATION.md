# KIRA integration

The revisions below were inspected from GitHub default branches or local tracking checkouts. HTTP access did not expose the remote default branch for the marked local checkouts. Availability for `kira-count` remains unverified.

| Repository | Revision | Manifest version | Responsibility |
| --- | --- | --- | --- |
| kira-scio | [685992afe445](https://github.com/ARyaskov/kira-scio/tree/685992afe445a5a659cb4d3bbfaaa40597adfe5e) | 0.3.0 | Single-cell ingestion and format-specific metadata |
| kira-shared-sc-cache | [e2ad2d043438](https://github.com/ARyaskov/kira-shared-sc-cache/tree/e2ad2d043438e695484c3626bd2311f9c7fc5230) | 0.3.0 | Cache storage and memory mapping |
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
| kira-umi | [0b7ccdf849be](https://github.com/ARyaskov/kira-umi/tree/0b7ccdf849bef46bc00434a2e04a1c9e3ee661122b2a0096c10f29e482f67393) (local tracking checkout) | 0.1.0 | UMI processing and counting |
| kira-junctions | [83821757045b](https://github.com/ARyaskov/kira-junctions/tree/83821757045b975e6951508cd9fcdc3ffd33aef6b5a7394c9a2343c0d52e22df) (local tracking checkout) | 0.1.0 | Splice-junction workflow |
| kira-pairs | [7d7b1fa3d13a](https://github.com/ARyaskov/kira-pairs/tree/7d7b1fa3d13a7b049103254c5d12450c3feb6302) | 0.2.0 | Paired-contact parsing, sorting, binning and deduplication |
| kira-biodata-manager | [47c66da226d6](https://github.com/ARyaskov/kira-biodata-manager/tree/47c66da226d6c81c33ad04315f6e6ab753b65c9d) | 0.4.0 | Dataset discovery, transport and provenance |

## Ingestion and storage

The published `kira-scio` 0.3.0 `Reader` exposes shape, metadata, matrix and combined reads. `SoaCscMatrix` stores genes by cells with u64 offsets, u32 gene indexes and f32 values. `try_from_csc` expects strict segments with finite nonzero values. `try_from_triplets` takes column/row/value tuples, merges duplicates and drops zeros. The adapter borrows from this owner. H5AD input is normalized to the same internal orientation by upstream. Upstream ingestion can round integers above 2^24, so CLI use requires explicit `--input-format scio-f32`. An upstream lossless count API could replace this limitation. Matrix Market coordinate exchange in this project handles exact integers and explicit zeros that the upstream f32 ingestion cannot retain.

The latest published `kira-shared-sc-cache` is 0.2.1, revision [73250fa9fca3](https://github.com/ARyaskov/kira-shared-sc-cache/tree/73250fa9fca3d0b5fc383035f55dd342497ff676). It exposes `SharedCacheMmap`, `SharedCacheOwned`, `mmap_shared_cache` and the validated writer. The cache uses genes-by-cells CSC with u64 offsets, u32 indexes and exact u32 count values. The adapter borrows upstream-validated data, then verifies the canonical matrix contract. The CLI opens the existing upstream mapping and can reduce it without creating an owned copy. The file must stay immutable while mapped. `expr.bin` is dense row-major f32 with genes on rows and samples on columns, and is exposed as a separate borrowed view.

Cache default-branch 0.3.0 adds `SharedCacheOpenOptions`, `Layer`, `LayerDtype`, `LayerValues`, `MatrixState`, `Provenance`, `ExprTransform`, optional CRC and atomic writers. Layers reuse the primary matrix structure and accept u32 or f32 payloads. The published 0.2.1 adapter does not handle those new blocks or dense expression format v2. After publication, add versioned fixtures and expose layer, provenance and matrix-state semantics through the upstream API. Independent AnnData layer coordinates must remain independent when they cannot be represented on the cache structure. Validate stable feature IDs and layer dtype before any writes.

## Numerical boundaries

`kira-scg` pins `kira-scio` 0.3.0 in its lockfile and reexports its matrix. The first migration can use borrowed views for generic reduction and multiplication. Compare the moments, PCA residuals, marker test conventions and pseudobulk count behavior before replacing those workflow calls. Keep HVG, rank tests, AUROC, cell annotation and threshold decisions in `kira-scg`. Its dependency should point to the numerical crate. The numerical crate must never depend on it.

`kira-simd` 0.1.0 supplies f32 AXPY, dot products, f32/f64 and u32/u64 reductions, byte scanning and comparisons. The f64 SpMM kernel in this crate requires a contiguous f64 AXPY, which that release does not export. Existing f32 operations can be shared with the runtime dispatch, AVX2 and NEON features once the numerical semantics match. The optional SSE backend is unnecessary.

`kira_kv_engine` exposes exact integer indexes, membership modes, PtrHash, PHastR, PGM and hybrid builders. Use membership-verified mappings when attaching these to persistent axis metadata. In-memory selection currently needs only temporary hash lookups. Benchmark repeated large-axis indexing before adding static index construction.

`kira-spatial-io` exposes bins-by-features `BinsCsr` with u32 feature indexes and a choice of u32 or u64 offsets. Adopt a borrowed adapter after validating the payload semantics. Keep field materialization and panel scoring in `kira-spatial-field`. The QC consumers lock `kira-shared-sc-cache` 0.2.1 and `kira-scio` 0.2.1 at the inspected revisions. Preserve their file compatibility while moving only generic operations. Splicing PSI needs measurement masks. ATAC and junction producers should pass axis identities with their sparse values. `kira-pairs` keeps contact binning and pair processing, and can hand generic matrix code validated bin coordinates. FASTQ, UMI grouping and data acquisition remain producer responsibilities.
