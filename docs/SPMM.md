# Sparse-dense multiplication

CSR row updates use contiguous f64 RHS panels. The implementation checks shape, target CPU, finite dense input, exact cast of sparse values and managed output entries. AVX2 uses four f64 lanes. Advanced SIMD uses two f64 lanes. Scalar remainder arithmetic handles rows shorter than a vector and tails. SpMM retains one result panel and does not materialize a dense sparse operand.
