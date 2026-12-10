# Grouped reductions

Grouped row sums pair a zero-based caller-supplied group ID with each feature coordinate. Stable duplicate reduction retains deterministic accumulation order. Empty groups remain in the output shape. Pseudobulk is an alias for this exact numerical aggregation; sample and annotation interpretation belong to a caller.
