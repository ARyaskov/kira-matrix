# Library API

Use `CooMatrix::new` for unordered mathematical coordinates or `SparseView::new` to validate borrowed compressed data. `SparseMatrix::new` takes ownership of compressed vectors. Choose independent u32/u64 coordinate and offset types. `TypedSparseMatrix` exposes a runtime-selected value dtype at file boundaries.

Borrowed views can iterate segments, coordinates and bounded blocks. Reorient physically with `to_layout` or transpose the mathematical matrix with `transpose`. Sorted segment access and `slice` avoid materializing dense zeros. `select` accepts repeated indexes for numerical matrices and enforces a caller-provided entry count limit.

`MatrixOperator` uses row-major input/output panels and exposes workspace size. Callers can write custom backed operators and pass them to `truncated_svd`. Library panics are not used to report malformed numerical inputs. Format and kernel APIs return typed errors.
