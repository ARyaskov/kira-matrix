# Sparse matrix multiplication

CSR row expansion traverses the left row and corresponding right rows. A reused hash table accumulates candidate columns. Candidate keys are sorted before emission. Separate limits cap intermediate nonzero products, candidate keys per row and retained output entries.

Hash table capacity can exceed the current live count, and allocation overhead is excluded from the logical limits. An adaptive sparse/dense accumulator planner, symbolic reuse and external-memory output remain open.
