# PCA, SVD and LSI

The input is exposed as forward and adjoint panel multiplication. A seeded centered uniform sketch is multiplied by the source and orthogonalized twice per basis column during each power iteration. The solver decomposes the thin projection instead of densifying the sparse input or forming a full covariance matrix. The maintained nalgebra backend solves that subproblem. The projected solver has an explicit iteration limit.

For PCA, feature means are subtracted in the operator. Explained variance is the squared singular value divided by the number of observations minus one. LSI applies native smoothed KIRA TF-IDF and calls the uncentered SVD. Input rows are the observations unless the CLI requests `--observations columns`.

The report includes a combined forward and adjoint residual norm for each component and Frobenius deviation of the Gram matrices from identity. Each right vector is oriented by its largest-magnitude loading. For degenerate singular subspaces, use a projector or principal-angle comparison because an orthonormal rotation is equally valid. On the local analytic tests, the expected values and reconstruction were within 1e-12. Workspace limits charge dense panels, projected solver buffers and wrapper working space, separate from resident sparse inputs and allocator overhead.
