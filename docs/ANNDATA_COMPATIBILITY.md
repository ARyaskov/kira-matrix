# AnnData compatibility

Build with `--features hdf5` to read modern canonical sparse CSR and CSC encoding 0.1.0. Use `--layer X`, `--layer raw/X` or a layer name to choose the matrix. The original observations-by-variables orientation, primitive value types and explicit zeros are retained. Raw features may differ from the main variable axis. Named layers may have independent sparse patterns.

The CLI reads text axis indexes with `obs` and `var`, and lists names with `layers`. Selected sparse matrices can be exported to NPZ or Matrix Market. Those formats do not carry AnnData metadata. `AnnotatedMatrix` provides in-memory alignment of a typed subset of metadata; it is not an AnnData serialization implementation. Writing H5AD and Zarr and round-tripping `obsm`, `varm`, `obsp`, `varp` and `uns` remain open.

The compatibility harness writes gzip-compressed AnnData with a f32 X, u64 counts and i64 raw/X. It checks exact dtypes and values after export, independent patterns, stored zeros and the independent raw variable index.
