# Sparse matrix-vector multiplication

SpMV visits each stored entry with O(rows + nnz) numerical work. Inputs and outputs are explicit dense vectors. Products and additions use the widened value dtype and report overflow. The loop follows stored physical order, avoiding a full storage conversion.
