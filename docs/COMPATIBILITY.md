# Compatibility

| Input | Read path | Output and preservation |
| --- | --- | --- |
| Matrix Market | General, symmetric and skew-symmetric coordinate matrices with integer, real or pattern data | Writes general coordinates. Integers are preserved in i64 or u64. Matrix Market cannot encode the original primitive width, axis labels or metadata. |
| SciPy NPZ | Primitive bool, unsigned 8/16/32/64-bit, signed 32/64-bit and f32/f64 in CSR, CSC or COO. Stored and DEFLATE ZIP entries. | Writes CSR, CSC or COO sparse array archives with the exact value dtype and signed 64-bit structural arrays. Explicit zeros are retained. Input array and legacy matrix use the same numerical model. |
| KIRA cache | Published `kira-shared-sc-cache` 0.2.1 through borrowed mmap or owned data adapters | Values remain u32. Matrix export omits cache metadata. Cache writes remain the responsibility of the upstream crate. |
| KIRA expression | Published `expr.bin` v1, borrowed dense row-major f32 view, plus CLI shape, inspection, validation and sums | The upstream crate owns file writes. |
| H5AD | Optional `hdf5` feature. Exact typed canonical CSR/CSC `X`, `raw/X` and named layer reads; variable-length string indexes for `obs` and `var`. | Supports dataset copies, sparse slot edits, annotated axis selection and bidirectional transfer with Zarr. Selected matrices can also be exported to Matrix Market or NPZ. |
| Zarr | Optional `zarr` feature. Local v2 and v3 canonical sparse slots and standard text indexes. | Supports dataset copies, sparse slot edits, annotated axis selection and bidirectional transfer with H5AD. Whole-dataset outputs use Zarr v3. |
| KIRA ingestion | Explicit `--input-format scio-f32` uses `kira-scio` for supported 10x MEX, BD Rhapsody and other single-cell text formats. The optional `hdf5` feature adds single-cell HDF5 reads. | The f32 reader merges duplicate coordinates and drops stored zeros. The exact sparse H5AD reader uses the original primitive data instead. |

NPZ input canonicalizes via the requested duplicate policy. COO input normalizes to CSR in memory. The bounded reader accepts flat member names, primitive one-dimensional NPY records and a small single-disk ZIP central directory without an archive comment. Global ZIP64, object dtypes, DIA, BSR, complex numbers and multidimensional sparse arrays are rejected.

The independent SciPy harness runs compressed and stored archive round trips across CSR, CSC and COO, and verifies duplicate aggregation, shape, dtype and exact values. The AnnData harness writes an independent fixture containing three matrices with different patterns and an independent raw variable axis. Both harnesses run through the normal CLI. Rust tests include dense or analytic oracles for selection, multiplication, moments and decomposition.

R Matrix users can exchange compatible Matrix Market data. Cross-products and numerical row/column sums are implemented in Rust. R S4 objects and R differential tests remain open. BPCells comparison and compatibility are unverified. Remote Zarr, standalone dense NPY, Arrow and Parquet are outside the implemented modes.

See [the command inventory](FEATURES.toml) and `kira-matrix --help` for exact command names. Binary CLI operations currently take a Matrix Market right operand. When needed that operand is converted exactly to the left operand's working dtype. Unsigned subtraction reports a negative result as an underflow. Use an explicit signed cast before subtracting when signed results are intended.

## Workspace consumers

The reader was imported from `kira-scio` commit
`685992afe445a5a659cb4d3bbfaaa40597adfe5e` (0.3.0). The workspace package
is 0.3.1. It keeps the `kira_scio` import, reader options, entry points, error
codes and optional format features. Error text from structural validation can
differ. Use the error code for programmatic decisions.

For a local 0.3 consumer checked out alongside this repository, place the
following in the consumer's workspace root manifest.

```toml
[patch.crates-io]
kira-scio = { path = "../kira-matrix/crates/kira-scio" }
```

If its lockfile still selects the registry version, run
`cargo update -p kira-scio --precise 0.3.1` in the consumer and inspect
`cargo tree -i kira-scio`. Remove the override and restore the original
lockfile to return to the published version. Code using both libraries should
resolve a single source of `kira-scio` or import it via
`kira_matrix::integration::kira_scio` so that Rust sees one type identity.

Consumers on 0.2.x keep their published dependency and lockfile. The 0.3
reader cannot substitute for 0.2 source code that constructs the two-field
`ReaderOptions`, takes ownership of public CSC vectors or uses old path helpers.
Migrate such consumers separately. Use `..ReaderOptions::default()` to fill
new options, the matrix accessors for borrowed buffers and `cache_paths` for
cache naming. Verify labels, duplicate handling and totals before switching.

| Entry point | Shape and coordinates | Values |
| --- | --- | --- |
| `Reader::read_shape()` | `(n_cells, n_genes)` | Header and label inspection |
| `SoaCscMatrix::try_from_triplets` | `(cell, gene, value)` | Stable f32 duplicate sums with overflow recovery |
| `SoaCscMatrix::view()` and `integration::scio` | Gene rows, cell columns | Validated borrowed f32 CSC |
| `Reader::read_mtx_counts()` | Gene rows, cell columns | Checked u64 sums for integer or pattern 10x MTX |
| `h5ad::read_sparse` | Observation rows, variable columns | Original supported primitive type |

For the same AnnData slot, compare the direct view with the transpose of
the reader view after accounting for any selected features and f32 conversion.
The direct reader expects canonical compressed arrays. The single-cell reader
also accepts dense input and records repairs. The original cache format and
its owner, `kira-shared-sc-cache`, are unchanged.
