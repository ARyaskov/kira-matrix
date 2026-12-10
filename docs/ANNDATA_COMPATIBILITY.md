# AnnData compatibility

Build with `--features hdf5` to read modern canonical sparse CSR and CSC encoding 0.1.0. Select `X`, `raw/X` or a named layer with `--layer`. Sparse reads preserve observations-by-variables orientation, primitive value types and explicit zeros. Raw features may use a separate variable axis. Named layers may have independent sparsity.

## H5AD output

`convert --input source.h5ad --output copy.h5ad` copies a standalone AnnData file byte for byte. An explicit `--storage csr|csc` rewrites the sparse slot in the copy. Axis-preserving transforms support H5AD output directly. `--output-layer NAME` writes a new layer or replaces an existing layer on the primary axes. Without this flag the operation updates the selected slot. Transforming `raw/X` retains the independent raw variable axis.

```sh
kira-matrix normalize --input source.h5ad --layer counts --target-sum 10000 \
  --output normalized.h5ad --output-layer normalized
```

The writer copies the full file before changing the selected sparse arrays. It preserves `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `uns`, unrelated layers and the other raw objects with their stored encodings. It validates the unchanged mathematical shape, preserves the edited matrix group's attributes, and atomically publishes the staged file. Sparse dataset attributes on arrays that would be replaced are rejected. The supported input is a standalone file using AnnData encodings. Axis-changing operations require metadata-aware projection and currently export only to matrix formats.

`obs` and `var` read text indices and `layers` lists layer names. A selected sparse slot can also be exported to NPZ or Matrix Market. These formats carry the numerical matrix. `AnnotatedMatrix` provides in-memory alignment for its typed Rust annotations.

The AnnData compatibility fixture includes ordered categoricals, nullable integers and booleans, nested `uns`, dense and structured embeddings, sparse graphs, independent layers and raw variables. It verifies byte-for-byte copying, CSR-to-CSC rewriting, a new layer, raw rewriting, dtype and zero preservation, and unchanged destination bytes after a failed edit.

For local Zarr stores, see [AnnData Zarr compatibility](ZARR_COMPATIBILITY.md). For bounded scans over either format, see [out-of-core operations](OUT_OF_CORE.md).
