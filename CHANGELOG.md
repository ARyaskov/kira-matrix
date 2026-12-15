# Changelog

## Unreleased

- Bring the single-cell reader into the workspace and share validated sparse storage, compression and format definitions.
- Add a borrowed CSC view and checked u64 Matrix Market counts to `kira-scio` while retaining its f32 reader API.
- Keep the root library, executable, feature names and existing imports stable.
- Add an AnnData-compatible H5AD write mode for fixed UTF-8 compound fields.
- Preserve nested records, shaped compound fields and fixed-width HDF5 strings across AnnData transfers.
- Stream AnnData dataset conversions and axis projections with block sizing and sparse scratch runs.
- Preserve supported compound records and restore custom attributes carried in reversible envelopes.
- Added native H5AD and Zarr dataset transcoding and annotated axis selection.
- Added backed coordinate selection, group-by sums, concatenation and sparse-dense multiplication for H5AD and Zarr.
- Added typed COO, CSR and CSC sparse storage and borrowed matrix views.
- Added checked integer reductions, sparse algebra and modern SpMM kernels.
- Added matrix-free PCA, SVD and LSI with managed workspace limits.
- Added Matrix Market, SciPy sparse NPZ, KIRA cache, H5AD and local Zarr v2/v3 interoperability.
- Added metadata-preserving AnnData writes and backed numerical operations for H5AD and Zarr.
- Added streaming Matrix Market totals and bounded external canonicalization.
- Added typed axis annotations, independent layers, missing masks and fused value transforms.
- Added compatibility, security, performance and publication workflows.
