# Bounded single-cell HDF5 input

The `hdf5` build feature enables typed `kira-scio` reads from Cell Ranger HDF5,
H5AD, and Loom. Choose the desired value type and read buffer size explicitly.

```sh
kira-matrix sum --input-format scio-u64 --input feature_bc_matrix.h5 \
  --axis columns --hdf5-buffer-bytes 524288

kira-matrix convert --input-format scio-u64 --input assay.loom \
  --layer counts --hdf5-buffer-bytes 524288 --output counts.mtx
```

The single-cell reader returns features on rows and cells on columns for
these formats. Loom supports its main matrix and named layers. H5AD also
supports `raw/X`, whose feature axis can differ from that of `X`.

The input budget applies to each fixed-size read buffer or decoded label
dataset. Sparse pointers, indices, and values are read in slices. H5AD
with CSC storage reads the payload twice to count and scatter entries.
Dense H5AD requires space for at least one full row of features. Loom can
read a feature column in slices when a complete column would exceed the
budget. Labels must also fit the configured limit.

The complete CSC result and validated pointer arrays can remain resident.
Native HDF5 allocations and codec caches can consume additional memory.
Use `--max-entries` and `--max-segments` to limit admitted matrix dimensions
and input records. For canonical sparse H5AD reductions below the memory
needed for a complete CSC matrix, see [backed operations](OUT_OF_CORE.md).

To verify named axes and exact values across all three formats and exercise
malformed input beyond the first read, run the executable built with
`--features hdf5` through the compatibility harness.

```sh
python scripts/check_scio_hdf5.py target/release/kira-matrix
```
