# Out-of-core operations

The read-only KIRA adapter borrows offsets, indexes and values directly from the upstream disk mapping. The OS faults pages as required. Layout conversion, annotated selection and sparse multiplication construct output buffers in memory. The mapped source file must remain immutable.

`SparseView::blocks` groups complete compressed rows or columns into borrowed ranges. Both the number of complete segments and the number of stored entries in a block are capped. If a single segment exceeds the entry cap, the iterator returns an error. The block iterator neither prefetches nor manages the OS page cache.

`sum --stream-order csr|csc` validates a general Matrix Market file and accumulates its values using one bounded line buffer. It accepts stdin if the input format is explicit. The matrix must be strictly ordered and duplicate-free. Integer results use checked signed 128-bit accumulation. The ordinary reader handles arbitrary order and symmetric expansion in memory.

`canonicalize --external` sorts general Matrix Market coordinates in bounded runs and merges at a configurable fan-in. Stable duplicate accumulation follows source record order, including across merge rounds. The scratch limit includes binary runs and the staged text body, separate from the destination file. The number of runs is capped. Temporary files are cleaned up by scope, and the CLI publishes the finished destination atomically.

## H5AD and Zarr scans

Use `--block-entries` with a canonical sparse AnnData input. The scanner reads offsets in windows and validates every visited index, including order across block boundaries. A compressed segment longer than the configured read window is split into successive reads. The HDF5 and Zarr readers share the scan logic.

- `sum` supports total, row and column reductions. Integer totals and axis accumulators use checked i128 arithmetic.
- `stats` calculates stable per-axis moments, accounting for implicit zeros.
- `slice` reads only the compressed segments intersecting the contiguous slice and materializes the selected sparse output.
- `matvec` streams the source and retains the dense input and output vectors. Integer matrices accept decimal integer vector entries and use checked i128 products and sums.
- `convert` and `transpose` stream to Matrix Market in source traversal order. Transposition swaps emitted coordinates.
- `normalize` streams nonnegative row normalization to Matrix Market in two scans, retaining one total per source row.

```sh
kira-matrix sum --input experiment.h5ad --layer counts --block-entries 65536
kira-matrix slice --input experiment.zarr --rows 1000:2000 --block-entries 65536 --output selected.npz
kira-matrix transpose --input experiment.zarr --block-entries 65536 --output transposed.mtx
```

The entry window controls application-level range reads. Codec chunks and backend caches have their own working memory. Axis outputs and dense vectors consume memory proportional to the requested axes. Raise `--max-entries` and `--max-segments` to admit larger declared inputs where appropriate. Synthetic tests cover a single segment split across multiple reads and exact output when malformed data arrives late.

Spillable annotated concatenation and reindexing, block-aware grouped aggregation, custom sparse compression, prefetching and out-of-core decompositions remain open.
