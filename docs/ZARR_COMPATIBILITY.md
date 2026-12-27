# AnnData Zarr compatibility

Build with `--features zarr` for local Zarr v2 and v3 directory stores. The adapter reads canonical primitive CSR and CSC `X`, `raw/X` and named layers. It keeps the stored dtype, explicit zeros and observations-by-variables orientation. Standard text indexes and named layers are available through `obs`, `var` and `layers`.

`convert --input source.zarr --output copy.zarr` copies the entire directory store. Axis-preserving edits copy the store, replace the chosen sparse arrays and publish to a new destination. Value-changing edits write a new layer by default, with the name overridden by `--output-layer`. Use `--overwrite-slot` to replace an existing slot and consult the [layer history](ANNDATA_COMPATIBILITY.md#h5ad-output) for dependency information. The destination must be outside the source and must be absent. A writer must have exclusive use of the target path. Keep the source store quiescent during copying or scanning.

Untouched object files and attributes remain byte-for-byte copies. The writer invalidates derived consolidated metadata for the edited group and its ancestors. An AnnData reader can reopen the resulting unconsolidated metadata immediately. New numerical chunks retain the major layout unless explicitly changed and are stored without compression. Custom attributes on the three sparse numerical arrays require an explicit compatible copy and are rejected during replacement. Standard axis-preserving edits keep the other dataset components.

The interoperability fixture writes both Zarr versions through AnnData with consolidated metadata. The reference reader verifies complete dataset annotations, numerical dtype and values, an independent count layer, an independent raw variable axis, mathematical preservation on CSR-to-CSC conversion, and the absence of overwrites. Whole-dataset transcoding and axis selection share the [AnnData transfer contract](ANNDATA_COMPATIBILITY.md#whole-dataset-conversion-and-axis-selection). Remote stores and arbitrary third-party codecs are outside the supported modes.

See [backed numerical operations](OUT_OF_CORE.md) for streaming access to either directory-store version.
