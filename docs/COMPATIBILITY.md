# Compatibility

| Input | Read path | Output and preservation |
| --- | --- | --- |
| Matrix Market | General, symmetric and skew-symmetric coordinate matrices with integer, real or pattern data | Writes general coordinates. Integers are preserved in i64 or u64. Matrix Market cannot encode the original primitive width, axis labels or metadata. |
| SciPy NPZ | Primitive bool, unsigned 8/16/32/64-bit, signed 8/16/32/64-bit and f32/f64 in CSR, CSC or COO. Stored and DEFLATE ZIP entries. | Writes CSR, CSC or COO sparse array archives with the in-memory value dtype and signed 64-bit structural arrays. Explicit zeros are retained. Input array and legacy matrix use the same numerical model. |
| KIRA cache | Published `kira-shared-sc-cache` 0.2.1 through borrowed mmap or owned data adapters | Values remain u32. Matrix export omits cache metadata. Cache writes remain the responsibility of the upstream crate. |
| KIRA expression | Published `expr.bin` v1, borrowed dense row-major f32 view, plus CLI shape, inspection, validation and sums | The upstream crate owns file writes. |
| H5AD | Optional `hdf5` feature. Exact typed canonical CSR/CSC `X`, `raw/X` and named layer reads; variable-length and nonmissing nullable string indexes for `obs` and `var`. | Supports dataset copies, sparse slot edits, annotated axis selection and bidirectional transfer with Zarr. Selected matrices can also be exported to Matrix Market or NPZ. |
| Zarr | Optional `zarr` feature. Local v2 and v3 canonical sparse slots and standard or nonmissing nullable text indexes. | Supports dataset copies, sparse slot edits, annotated axis selection and bidirectional transfer with H5AD. Whole-dataset outputs use Zarr v3. |
| KIRA ingestion | Select `scio-u64` for exact counts, `scio-f64` for estimates or `scio-f32` for lower precision. Supports 10x MEX and dense text. The optional `hdf5` feature enables 10x HDF5, H5AD and Loom. | The typed reader returns features by cells. Use `validate` or `convert --reject-duplicates` to reject duplicate records. |

| Format | Streamed CLI reads and exports | Annotation and coverage |
| --- | --- | --- |
| Matrix Market | Ordered reductions and external canonicalization. General coordinates may require sorting. | Bare matrix values only. |
| Matrix Market bundle | Includes a Matrix Market payload and tab-delimited axes, join policy and coverage. | Numerical use requires complete coverage or explicit zero imputation. |
| SciPy NPZ | Materialized sparse input and output. Independent archive, expansion, matrix and axis limits. | Numerical values and sparse shape. |
| H5AD and Zarr | Backed canonical CSR/CSC operations, annotated joins and selections, full supported dataset transfer. | Selected slots retain ordered axes. Annotation-aware writes retain compatible metadata and supported coverage. |

For NPZ input the compressed archive size and the sum of the uncompressed
member sizes default to 512 MiB each. Set `--max-npz-archive-bytes` and
`--max-npz-uncompressed-bytes` independently to adjust those bounds. Each
member must also satisfy the expansion ratio set by
`--max-npz-expansion-ratio`, with a default of 4096. The sparse entry and axis
limits still apply.

In direct sparse H5AD, Zarr and NPZ reads, signed 8-bit and 16-bit data widen exactly to i32. NPZ input canonicalizes via the requested duplicate policy. COO input normalizes to CSR in memory. The bounded reader accepts flat member names, primitive one-dimensional NPY records and a small single-disk ZIP central directory without an archive comment. Global ZIP64, object dtypes, DIA, BSR, complex numbers and multidimensional sparse arrays are rejected.

The independent SciPy harness runs compressed and stored archive round trips across CSR, CSC and COO, and verifies duplicate aggregation, shape, dtype and exact values. The AnnData harness writes an independent fixture containing three matrices with different patterns and an independent raw variable axis. Both harnesses run through the normal CLI. Rust tests include dense or analytic oracles for selection, multiplication, moments and decomposition.

See the [external interoperability checks](ECOSYSTEMS.md) for Scanpy, R Matrix,
Seurat, SingleCellExperiment, BPCells and Arrow/Parquet sidecars. Remote
Zarr, standalone dense NPY and native R object files are outside the CLI.

See [the command inventory](FEATURES.toml) and `kira-matrix --help` for exact command names.
AnnData concatenation uses [shared axis labels](OUT_OF_CORE.md#annotated-concatenation).
Numerical arithmetic uses a Matrix Market right operand. When needed that operand is converted exactly to the left operand's working dtype. Unsigned subtraction reports a negative result as an underflow. Use an explicit signed cast before subtracting when signed results are intended.

## Workspace consumers

The optional integration uses the published kira-scio 0.4.1 reader.
Import it via `kira_matrix::integration::kira_scio` to share one type identity.
Use `Reader::read_typed::<u64>()` for integer data and annotations together,
or `read_typed::<f64>()` for fractional estimates. Unsigned MTX reads accept
integer tokens even under a real banner. Decimal tokens such as 1.0 fail.
The adapter validates borrowed CSC buffers. No matrix arrays are copied.
The shape probe returns (cells, features), while `integration::scio` returns
features by cells. Transpose the view to compare with a direct AnnData read.

The single-cell reader requires matching annotation prefixes by default.
Use `--shared-labels` only for a verified common feature or barcode table.
Empty measurements fail by default. Use `--missing-as-zero` only when the
producer defines omitted entries as zero. For unquoted labeled TSV or CSV,
`integration::masked_table` retains missing observations in a sparse mask.
The `var` command reports IDs by default and supports `--symbols` for display.
Set `--gene-id-column` and `--gene-symbol-column` for custom H5AD columns.
