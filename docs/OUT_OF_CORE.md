# Out-of-core operations

The read-only KIRA adapter borrows offsets, indexes and values directly from the upstream disk mapping. The OS faults pages as required. Layout conversion, annotated selection and sparse multiplication construct output buffers in memory. The mapped source file must remain immutable.

`SparseView::blocks` groups complete compressed rows or columns into borrowed ranges. Both the number of complete segments and the number of stored entries in a block are capped. If a single segment exceeds the entry cap, the iterator returns an error. The block iterator neither prefetches nor manages the OS page cache.

`sum --stream-order csr|csc` validates a general Matrix Market file and accumulates its values using one bounded line buffer. It accepts stdin if the input format is explicit. The matrix must be strictly ordered and duplicate-free. Integer results use checked signed 128-bit accumulation. The ordinary reader handles arbitrary order and symmetric expansion in memory.

`canonicalize --external` sorts general Matrix Market coordinates in bounded runs and merges at a configurable fan-in. Stable duplicate accumulation follows source record order, including across merge rounds. The scratch limit includes binary runs and the staged text body, separate from the destination file. The number of runs is capped. Temporary files are cleaned up by scope, and the CLI publishes the finished destination atomically.

Arbitrary backed H5AD slicing, backed Zarr, spillable concatenation/reindexing, compression, prefetching and out-of-core decompositions remain open.
