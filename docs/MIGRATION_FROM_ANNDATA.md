# Migration from AnnData

Use the optional HDF5 feature to read a supported sparse matrix slot. Keep the original H5AD as the source of metadata while working with a numerical export. Use `layers`, `obs` and `var` to inspect names and label order before attaching external metadata. `raw/X` may have its own variable axis.
