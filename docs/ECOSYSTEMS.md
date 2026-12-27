# Interoperability checks

Build the CLI with `zarr`, `hdf5`, `npz`, `kira`, and `linalg` enabled. The
reference script uses installed Scanpy, AnnData, NumPy, SciPy, pandas, and h5py.
It creates independent fixtures in a temporary directory and invokes the CLI.

```sh
cargo build --locked --release --all-features
python scripts/check_ecosystems.py target/release/kira-matrix
python scripts/check_ecosystems.py target/release/kira-matrix --r-peer matrix --r-peer seurat --r-peer sce --parquet
```

Each requested peer must be installed. The script reports skipped optional
peers and their activation flags. The R dependencies are R Matrix, Seurat,
SingleCellExperiment, or BPCells as selected. The Parquet check uses PyArrow.
The script prints the versions of the peers it runs.

| Peer | Check and exchange boundary |
| --- | --- |
| [Scanpy](https://scanpy.scverse.org/en/stable/api/generated/scanpy.pp.calculate_qc_metrics.html) | Cell and gene totals, detected features and cells, and mitochondrial percentage for nonempty cells. Normalization uses an explicit target of 10,000 and retains a distinct counts layer. PCA compares the variance, feature projector, and observation score Gram matrix on the same serialized normalized input. |
| [AnnData](https://anndata.scverse.org/en/stable/fileformat-prose.html) | Named count layers survive normalized-layer writes. The typed single-cell path preserves `u64` counts above 2^53, canonicalizes noncanonical sparse coordinates, and rejects duplicates on request. Signed `i8` and `i16` widen to `i32` in direct H5AD, Zarr and SciPy NPZ reads. The `scio-f64` reader widens to `f64` and puts genes on rows. |
| [R Matrix](https://stat.ethz.ch/R-manual/R-devel/library/Matrix/html/externalFormats.html) | Matrix Market loads into `dgCMatrix`. A round trip checks exact small counts and the cross-product against R. Axis labels are exchanged separately because Matrix Market does not store names. |
| [Seurat](https://satijalab.org/seurat/reference/read10x) | The example writes a 10x MEX bundle using the CLI matrix and explicitly emitted labels. `Read10X` selects the feature ID column. The RNA counts layer retains each named entry in the R object. |
| [SingleCellExperiment](https://bioconductor.org/packages/SingleCellExperiment) | The labeled `dgCMatrix` can populate a counts assay. This checks MEX exchange followed by construction of the R object. |
| [BPCells](https://bnprks.github.io/BPCells/reference/matrix_io.html) | The optional check transfers the labeled `dgCMatrix` into a BPCells directory using the BPCells API and compares its names, values, and column sums. The CLI does not read that directory directly. |
| [Loom 3](https://linnarssonlab.org/loompy/format/) | The scio input reads a standard dense Loom fixture with feature IDs, symbols, cell IDs, and a separately selected named layer. |
| [Arrow and Parquet](https://arrow.apache.org/docs/python/parquet.html) | The script creates an external metadata sidecar from CLI barcodes and totals, preserving nullable metadata and exact `u64` counts across Parquet. It deliberately reorders the sidecar before joining it back by barcode. |

Returning to R through Matrix Market requires the axis sidecars. Choose an
interchange path that preserves the intended count type. R Matrix uses doubles
for `dgCMatrix` values, so the R example uses counts within its exact integer
range.

The sidecar and R examples are external bridges. Native R object exchange,
BPCells directory import, Loom writing, and Arrow/Parquet storage in the CLI
remain outside these checks. For separate process timings and memory measurements, see
[benchmark workloads](BENCHMARKS.md). Both numerical readers support
nullable string indexes without missing identifiers.
