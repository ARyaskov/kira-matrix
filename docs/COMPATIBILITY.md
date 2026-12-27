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

The optional integration uses the published kira-scio 0.4.0 reader.
Import it via `kira_matrix::integration::kira_scio` to share one type identity.
Use `Reader::read_typed::<u64>()` for integer data and annotations together,
or `read_typed::<f64>()` for fractional estimates. Unsigned MTX reads accept
integer tokens even under a real banner. Decimal tokens such as 1.0 fail.
The adapter validates borrowed CSC buffers. No matrix arrays are copied.
The shape probe returns (cells, features), while `integration::scio` returns
features by cells. Transpose the view to compare with a direct AnnData read.
