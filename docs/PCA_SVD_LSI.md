# PCA, SVD and LSI

The input is exposed as forward and adjoint panel multiplication. A seeded centered uniform sketch is multiplied by the source and orthogonalized twice per basis column during each power iteration. The solver decomposes the thin projection instead of densifying the sparse input or forming a full covariance matrix. The maintained nalgebra backend solves that subproblem. The projected solver has an explicit iteration limit.

For PCA, feature means are subtracted in the operator. Explained variance is the squared singular value divided by the number of observations minus one. LSI applies native smoothed KIRA TF-IDF and calls the uncentered SVD. Input rows are the observations unless the CLI requests `--observations columns`.

The report includes a combined forward and adjoint residual norm for each component and Frobenius deviation of the Gram matrices from identity. Each right vector is oriented by its largest-magnitude loading. For degenerate singular subspaces, use a projector or principal-angle comparison because an orthonormal rotation is equally valid. On the local analytic tests, the expected values and reconstruction were within 1e-12. Workspace limits charge dense panels, projected solver buffers and wrapper working space, separate from resident sparse inputs and allocator overhead.

## Independent numerical checks

`scripts/check_decomposition.py` runs the CLI on a sparse matrix with a
repeated leading singular value and compares against NumPy's dense SVD.
The sketch width is smaller than either matrix dimension. The check compares
singular values, explained variance, forward and adjoint residuals, and the
largest sine of the principal angles for both singular subspaces. It uses
two seeds and exercises both observation orientations.

```sh
python scripts/check_decomposition.py target/release/kira-matrix
python scripts/check_decomposition.py target/release/kira-matrix --pbmc-mtx /path/to/filtered_gene_bc_matrices/hg19/matrix.mtx
```

The optional second command accepts the filtered gene-barcode matrix from
[10x Genomics PBMC 3k](https://www.10xgenomics.com/datasets/3-k-pbm-cs-from-a-healthy-donor-1-standard-1-1-0).
It records the input SHA-256 and checks a reproducible subset of 256 nonempty
cells and 256 variable genes after per-cell normalization and log1p.
These preprocessing steps define the input to the decomposition comparison.
The reported convergence flag bounds Ritz residuals relative to the leading
returned singular value. The reference comparisons additionally test the
accuracy of the leading spectrum and subspace.
