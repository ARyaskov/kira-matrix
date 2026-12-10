# Zeros and missing values

Implicit zeros have no stored coordinate. Explicit zeros have a coordinate and count toward nnz. Matrix arithmetic and grouping that create new coordinates generally drop zeros, with an explicit preserve option for elementwise operations and COO construction. Moments and quantiles include all mathematical zeros.

A missing coordinate is a separate state. `AnnotatedMatrix` can carry a sparse boolean missing mask. Dataset selection aligns the mask, metadata and every layer with the data. Numeric operations on a bare sparse view have no observation-missingness semantics. Nonfinite values cannot act as missing markers.
