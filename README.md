# kira-matrix

`kira-matrix` is a CLI and Rust library for working with sparse matrices in
single-cell analysis and scientific computing. Inspect or convert count matrices,
aggregate observations, normalize values and run PCA without first converting the
input to a dense table.

## Installation

Install from [crates.io](https://crates.io/crates/kira-matrix) with Rust 1.100.1 or newer.

```sh
cargo install kira-matrix --locked
kira-matrix --help
```

For H5AD and Zarr support, use this command instead.

```sh
cargo install kira-matrix --locked --features hdf5,zarr
```

The library provides typed COO, CSR and CSC storage, borrowed views, exact integer reductions, sparse algebra, transforms, and matrix-free decompositions. The CLI works directly with Matrix Market, SciPy NPZ and existing KIRA cache files. Optional H5AD and Zarr features support exact sparse reads, whole-dataset conversion for supported AnnData encodings, and metadata-aware axis selection.

## Workspace

The root package provides the `kira_matrix` library and the `kira-matrix` executable.

| Package | Responsibility |
| --- | --- |
| `kira-matrix-core` | Dependency-free sparse storage, validation, compression, borrowed views and numerical kernels |
| `kira-matrix-io` | Shared format definitions and optional Matrix Market, NPZ, H5AD and Zarr adapters |
| [`kira-scio` 0.4](https://crates.io/crates/kira-scio/0.4.0) (external) | Single-cell discovery, label alignment, feature selection, ingestion diagnostics and QC |
| `kira-matrix` | Public API, annotated datasets, algebra, decompositions, KIRA integration and command execution |
| `kira-matrix-cli` | Command definitions, argument parsing and validation |

The root package uses the published core, I/O and CLI crates from crates.io.
The I/O and CLI crates also use the published core. Workspace tests exercise
local members separately. Changes to a member reach its dependents after
publication and a dependency update.

Use `cargo test --locked --workspace --all-features` to test every member.
For text-only integration run `cargo test --locked -p kira-matrix --no-default-features --features kira --test workspace --test interoperability`.
The registry reader owns typed CSC storage. The adapter validates and borrows its arrays without copying.

See [consumer compatibility](docs/COMPATIBILITY.md#workspace-consumers)
for local dependency overrides and axis conventions.

## Build and use

The toolchain is pinned to Rust 1.100.1 and uses Edition 2024. Run on 64-bit x86 with AVX2 and operating-system AVX support, or on AArch64 with Advanced SIMD, including Apple M1. The target machine should have at least 4 GiB of RAM. Inputs and workspace still need to fit the selected operation and resource limits.

```sh
kira-matrix inspect --input counts.mtx
kira-matrix convert --input counts.mtx --output counts.npz --storage csc
kira-matrix sum --input kira-organelle.bin --axis rows
kira-matrix sum --input ordered.mtx --stream-order csr
kira-matrix canonicalize --external --input unsorted.mtx --output ordered.mtx
kira-matrix aggregate --input counts.npz --observations rows --groups group-ids.txt --group-count 3 --output grouped.npz
kira-matrix spgemm --input left.npz --right right.mtx --max-row-candidates 10000 --output product.npz
kira-matrix run --input counts.npz --input-state counts --operations scale:0.01,log1p --output transformed.npz
kira-matrix pca --input transformed.npz --observations rows --rank 10 --memory-bytes 1073741824
kira-matrix select-layer --input experiment.h5ad --layer counts --output layer.npz
kira-matrix log1p --input experiment.h5ad --layer counts --input-state counts --output logged.h5ad --output-layer logged
kira-matrix sum --input experiment.zarr --layer counts --block-entries 65536
kira-matrix convert --input experiment.h5ad --output experiment.zarr
kira-matrix slice --input experiment.h5ad --rows 0:100 --output subset.h5ad
```

Use `kira-matrix --help` for commands and option defaults. Matrix Market coordinates are one-based in the file. Rust coordinates, CLI selections and grouping IDs are zero-based. KIRA cache rows are features and its columns are cells. Direct AnnData input has observations on rows and variables on columns.

```rust
use kira_matrix::{Axis, CooMatrix, DuplicatePolicy, Layout, Shape, ZeroPolicy};

let matrix = CooMatrix::new(
    Shape::new(2, 3),
    vec![(0_u32, 2, 9_u64), (1, 0, 9_007_199_254_740_993)],
)?
.compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)?;

assert_eq!(matrix.view().sums(Axis::Rows)?, [9, 9_007_199_254_740_993]);
assert_eq!(matrix.view().transpose().shape(), Shape::new(3, 2));
# Ok::<(), kira_matrix::Error>(())
```

KIRA cache summation borrows values from a validated private snapshot. Allow memory for one cache-sized copy. Streaming Matrix Market summation uses one bounded text buffer and works on general files with strictly ordered unique coordinates. External merge sorting canonicalizes unordered general coordinates under a scratch-space limit. Other operations can materialize sparse inputs or dense output panels and have operation-specific limits.

A single x86_64 reference run on an Intel Core i7-12700 reduced 800,000 stored entries into 100,000 row sums in 2.948 ms. See the [benchmark record](docs/BENCHMARKS.md) for the dataset and other measured operations.

The [compatibility guide](docs/COMPATIBILITY.md) records supported formats and the gaps in AnnData, R Matrix, BPCells and out-of-core support. The [engineering report](docs/ENGINEERING_REPORT.md) records verification, benchmark scope and release readiness.

## Integration boundaries

The core implements numerical kernels on mathematical axes. It has no
dependency on a sample pipeline. File adapters validate and expose data.
The root library combines typed layers, measurement provenance, axis roles
and transformations. A consumer chooses the biological model, feature
filtering, QC thresholds and statistical design. For example, pseudobulk
membership belongs to the caller. The kernel sums the supplied groups.

`Orientation::observations` distinguishes an unspecified numerical axis from
a known biological role. `observations_as_rows` provides a borrowed view for
row-oriented kernels regardless of storage. For biological operations, pass `--observations rows|columns` on bare
Matrix Market or NPZ files. AnnData defaults to rows. Labelled MEX, single-cell
readers, count bundles and the shared cache default to columns. Use
`--input-state counts` or `--input-state fractional-counts` for normalization,
TF-IDF, LSI and pseudobulk. Log1p also accepts normalized data. A pipeline
cannot apply log1p twice. Mixed feature types require explicit selection or
`--feature-type all`. The single-cell reader supports `--feature-type separate`
for per-modality normalization.

`aggregate` accepts ordered numeric group IDs. For `pseudobulk`, provide a
metadata TSV with a header containing `barcode` and the grouping columns
(default `sample_id`). Each observation must have exactly one metadata row.
For composite keys, add `--sample-key --cell-ids ordered.tsv`, with sample ID
and barcode in two tab-separated columns without a header in matrix order.
The barcode column must match the labelled matrix. The design is written to
standard output, with groups sorted by key.

See [consumer verification](docs/CONSUMERS.md), [bounded HDF5 input](docs/SCIO_HDF5.md),
[streaming and alignment](docs/OUT_OF_CORE.md), and [decompositions](docs/PCA_SVD_LSI.md).

### Reproducibility records

Add `--provenance run.json` to record the argument vector, version, thread count,
selected layer, decomposition settings and SHA-256 digests of source files and
auxiliary inputs. Use a new path outside the source dataset. MEX records hash the exact matrix
and sidecars selected by the reader. Container directories include metadata.
The build block records the target, compiler, root features, workspace revision
and locked registry sources. Axis hashes use the ordered sequence of UTF-8
identifiers, each preceded by its byte length as a little-endian u64. Keep inputs immutable during a run.
Records contain local paths and arguments and should be treated as private.
Use the atomically published sidecar as a completion manifest. Accept results
only when its status is `complete` and file or stdout digests match. A sidecar
write failure leaves an uncommitted result which consumers must ignore.

### Reproducible MEX builds

The workspace resolves kira-scio from crates.io. Version 0.4.1 includes
zero-valued repeats in duplicate reports. Use `cargo build --locked` from
a clean checkout. No sibling repositories are required.

### Labelled pseudobulk output

With the `kira` feature, choose `pseudobulk --bundle kira-count` or
`pseudobulk --bundle kira-scg` and pass a new directory to `--output`.
Both profiles require a metadata TSV with `barcode` and `sample_id`. An
unlabelled source also needs ordered `--cell-ids` and `--feature-ids`.
The staged output always has features on rows and groups on columns. Read
`design.tsv` to map each `pseudobulk_N` to its group, membership and donor.
Pooling several biological samples requires `--allow-mixed-samples`. Such groups are marked as pooled. Only complete
coverage is supported, with observed cell counts in `coverage.tsv.gz`.

The kira-count schema uses gzip Matrix Market, single-column feature and
sample lists and a schema 1 manifest. Weighted assignments remain real.
The integer-only kira-scg profile emits `counts.mtx`, `samples.tsv`,
`genes.tsv`, `design.tsv`, `summary.json` and `pipeline_step.json`.
Both include source units and provenance. These profiles reproduce the
tools’ exported matrix tables for downstream use.
