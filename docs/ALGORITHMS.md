# Numerical algorithms

Axis sums widen compact integers to 64-bit accumulators and perform checked addition. Floating-point sums use f64 accumulation in physical traversal order. Grouping combines row IDs with feature coordinates, then reduces duplicates in a stable order. Group output remains sparse and retains empty groups.

Elementwise addition and subtraction merge sorted segment unions, and multiplication intersects them. The result uses the left layout. Right-hand storage conversion is explicit in the implementation when layouts differ. Integer arithmetic reports overflow or unsigned underflow. Matrix-vector multiplication visits stored entries once, uses widened arithmetic and explicitly allocates one result per row.

Sparse matrix multiplication expands CSR rows into a reusable hash accumulator. Keys are sorted before each row is emitted and each key receives products in canonical traversal order. Users must set independent limits on the number of nonzero products, distinct candidates per row and retained output entries. These limits describe logical work and storage, and do not include allocation overhead or buffer capacity rounding.

Sparse-dense multiplication accepts a row-major f64 matrix and returns a row-major f64 matrix with an explicit entry limit. Its contiguous row updates use AVX2 or Advanced SIMD after feature detection and use ordinary arithmetic for short tails. The kernels do not request FMA. The implementation has one output row accumulator and does not materialize the sparse operand as dense.

Moments use Welford updates, with a single group merge for implicit zeros. Empty dimensions and insufficient degrees of freedom return undefined values. Floating operations are deterministic for a fixed layout and traversal order. Stored integers that cannot be represented exactly in f64 are rejected at the point of conversion. Square root and log1p validate their domains. Row normalization accepts finite positive totals and nonnegative rows, and leaves empty or all-zero rows at zero.
