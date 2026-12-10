# Metadata

Stable axis identifiers are separate from stored coordinates. Axis metadata supports optional text, signed integer, finite real and boolean fields. Named matrices share axis dimensions but keep their own structure and provenance. These Rust layers currently share a value dtype, while an H5AD reader can select slots with different dtypes independently.

Metadata-aware joins, file-level rename and preservation of all AnnData object components remain open.
