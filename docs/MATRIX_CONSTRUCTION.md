# Matrix construction

COO accepts mathematical zero-based triplets and validates each coordinate. Compression sorts by major and minor axes, preserving order within leading duplicates. The duplicate policy either rejects or adds in the stored type with validation. Presorted coordinates skip sorting. Empty segments retain their offset.

Canonical compression and 32/64-bit index conversion report structural, arithmetic or allocation errors. Stable sorting uses allocation scratch proportional to coordinate count. The external Matrix Market general path writes bounded sorted runs and stably merges them.
