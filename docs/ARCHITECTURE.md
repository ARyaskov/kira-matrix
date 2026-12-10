# Architecture

A single package contains typed sparse storage and a separate CLI. Library APIs report typed errors and do not write to stdout. Math APIs use borrowed compressed views with validated structure, append-only builders, and immutable numerical operator wrappers. Exact conversion is separate from application-level inference of a matrix's semantics.

The `kira`, `npz`, `linalg` and `hdf5` features gate their respective integrations. KIRA readers own format I/O. The exact sparse H5AD reader covers original dtypes and structural zeros that upstream f32 conversion cannot preserve. The decomposition uses nalgebra for a projected dense subproblem. Sparse values and kernel buffers stay in the matrix crate. Higher-level workflows can borrow through stable views without a dependency on the CLI.

AnnData-style metadata has separate Rust ownership. `AnnotatedMatrix` applies the same selection to axes, primary data, all named layers, and the missingness mask. File formats lacking metadata reject or explicitly document the missing representation.
