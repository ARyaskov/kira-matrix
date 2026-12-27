# Metadata

Stable axis identifiers are separate from stored coordinates. Axis metadata supports optional text, signed integer, finite real and boolean fields. Named matrices share axis dimensions but keep their own structure and provenance. Named Rust layers can carry different value types. Insert a typed `MatrixLayer` directly and match on the resulting `TypedMatrixLayer` to use the original scalar type. Selection preserves the type and sparse structure of each layer, including exact integer counts next to floating-point normalized values.

Metadata-aware joins, file-level rename and preservation of all AnnData object components remain open.

## Expression units

A count-shaped numeric distribution does not establish the origin or units of a measurement. Record the original state, unit and evidence in `LayerProvenance`. Use `LayerProvenance::unknown` when only the source paths are available. Declare observed UMI, read or molecule counts separately from weighted contributions and binary indicators. The `kira` feature maps the corresponding evidence declared to the `kira-scio` reader, retaining the source slot and selected axis label paths.

## Checked layer transitions

Construct layers with `MatrixLayer::new` or `MatrixLayer::from_source`. Both check the declared numeric domain and consistency with any supplied source evidence. A value verified to be a nonnegative integer is compatible with the count domain. The measurement scale still requires a declaration.

Layer methods record their ordered operations and parameters in the original source lineage. Total normalization and grouped summation require observed or fractional counts. `log1p` accepts counts or normalized values. Binarization records mathematical nonzero presence for any valid layer. Bare sparse matrix methods remain available for numerical work outside these domains.
