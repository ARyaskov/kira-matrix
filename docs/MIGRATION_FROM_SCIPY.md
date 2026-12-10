# Migration from SciPy

Use `save_npz` to exchange supported CSR, CSC or COO sparse matrices. The Rust reader validates and canonicalizes coordinates. The writer preserves numeric dtype and creates a sparse array archive. Use `multiply` for elementwise products and `matmul` for matrix products. Use `--storage csr` or `csc` to change physical orientation without transposing values.
