# Sparse matrix model

The core keeps mathematical shape, compressed orientation and numeric type independent. Biological labels and measurement status belong to dataset metadata. For example, converting feature-by-cell CSC to CSR preserves the feature rows and cell columns. Transposing the same CSC as a borrowed view yields cell-by-feature CSR over the original buffers.

A canonical compressed array has one offset per major segment plus a terminal offset. Offsets begin at zero, are nondecreasing, and end at the common length of the coordinate and value arrays. Minor coordinates are in bounds and strictly increasing within each segment. Coordinates and offsets independently use unsigned 32-bit or 64-bit storage. Shape dimensions are unsigned 64-bit, while compressed segments and buffers must fit host addressing limits.

COO uses zero-based mathematical coordinates and supports explicit duplicate rejection or stable accumulation in input order. Fixed-width integer addition is checked. Boolean duplicates use logical OR. Floating point accepts finite values and rejects overflow. Callers can choose whether to preserve explicitly stored zeros, including zero-weight edges. A structural entry and a mathematical nonzero have separate counts. An unstored coordinate has numerical value zero. Missing data must be represented separately by the caller.

Storage conversion uses a histogram, prefix offsets and stable scatter into the opposite layout. It takes linear time in the number of stored entries and both compressed dimensions, and its extra scratch space is linear in the destination major dimension. A borrowed transpose takes constant time and space.
