# PCA, SVD and LSI

The input is exposed as forward and adjoint panel multiplication. A seeded centered uniform sketch is multiplied by the source and orthogonalized twice per basis column during each power iteration. The solver decomposes the thin projection instead of densifying the sparse input or forming a full covariance matrix. The maintained nalgebra backend solves that subproblem. The projected solver has an explicit iteration limit.

For PCA, feature means use compensated accumulation. Fully stored features
keep a separate origin and mean offset so the operator computes small
centered values accurately even at a large common offset. Other features
use an implicit correction for the mean, including the effect of their
implicit zeros. Explained variance is the squared singular value divided by the number of observations minus one. LSI applies native smoothed KIRA TF-IDF and calls the uncentered SVD. AnnData observations are rows. KIRA and scio observations are columns. Supply `--observations rows|columns` for bare Matrix Market and NPZ input to PCA or LSI.

The report includes a combined forward and adjoint residual norm for each component and Frobenius deviation of the Gram matrices from identity. Each right vector is oriented by its largest-magnitude loading. For degenerate singular subspaces, use a projector or principal-angle comparison because an orthonormal rotation is equally valid. On the local analytic tests, the expected values and reconstruction were within 1e-12. Workspace limits charge dense panels, projected solver buffers and wrapper working space, separate from resident sparse inputs and allocator overhead.

## Independent numerical checks

`scripts/check_decomposition.py` runs the CLI on a sparse matrix with a
repeated leading singular value and compares against NumPy's dense SVD.
The sketch width is smaller than either matrix dimension. The check compares
singular values, explained variance, forward and adjoint residuals, and the
largest sine of the principal angles for both singular subspaces. It uses
three seeds and exercises both observation orientations. Rank-deficient
controls compare the nonzero projector and verify that the remaining
vectors are in the appropriate null spaces. PCA and LSI projection scores
are compared against NumPy for both observation orientations and for
individual observations within a batch.

```sh
python scripts/check_decomposition.py target/release/kira-matrix
python scripts/check_decomposition.py target/release/kira-matrix --pbmc-mtx /path/to/filtered_gene_bc_matrices/hg19/matrix.mtx
```

The optional second command accepts the filtered gene-barcode matrix from
[10x Genomics PBMC 3k](https://www.10xgenomics.com/datasets/3-k-pbm-cs-from-a-healthy-donor-1-standard-1-1-0).
It records the input SHA-256 and checks a reproducible subset of 256 nonempty
cells and 256 variable genes after per-cell normalization and log1p.
These preprocessing steps define the input to the decomposition comparison.
The reported convergence flag checks each two-sided residual against the
requested tolerance times its corresponding singular value, with an
absolute roundoff allowance of 32 machine epsilons times the largest
returned singular value. The reported per-component relative residual
uses the same roundoff allowance as a denominator floor. The flag also
checks the left and right Gram errors against the requested tolerance with
a rank-dependent roundoff floor. These checks characterize the returned
triplets. An exact triplet from outside the leading subspace can also
satisfy both checks. Estimating the leading subspace depends on the
spectral gap, sketch width and seed. The reference comparisons separately
test the leading singular values and projectors.

The same script exercises the CLI without decomposition tuning flags for
PCA, SVD and LSI. The separated-spectrum controls require accurate leading
singular values and vectors. Weak-gap and optional PBMC cases report singular
value error, principal angle sines, residuals, reconstruction error and
convergence. These cases let the CLI emit the final approximation for
comparison if adaptive iteration reaches its bound. Pass
`--iteration-sweep` to add fixed runs at 0, 1, 2, 4, 8 and 16 power
iterations. The LSI example is a synthetic count control.

## TF-IDF profiles

The default `kira-native` profile counts how many observations detect a
feature. The Signac profiles use the feature's total counts to infer IDF,
so features with repeated counts can receive weights different from KIRA.
In the table, `tf` is the value divided by the observation total, `s` is
the scale, and `idf` is the number of observations divided by the feature
total. The input has observations on rows. Empty observations and features
stay zero. Signac 4 uses the original count times IDF and
does not apply per-observation normalization or the scale factor.

| Profile | Weight |
| --- | --- |
| `kira-native` | `s * tf * (1 + ln((1 + n_obs) / (1 + document_frequency)))` |
| `signac-1` | `log1p(s * tf * idf)` |
| `signac-2` | `tf * log1p(idf)` |
| `signac-3` | `log1p(s * tf) * log1p(idf)` |
| `signac-4` | `count * idf` |

The Signac weighting follows the [RunTFIDF implementation](https://cran.r-project.org/package=Signac),
using its internally computed IDF. The scale does not affect method 2.
LSI performs an uncentered decomposition of the selected weighted matrix.

Run `python scripts/check_signac.py target/release/kira-matrix` with an
installed Signac package to compare the CLI outputs with `RunTFIDF.default`.
The optional `--signac-source` argument selects the corresponding R source
file from a trusted Signac release when only the Matrix package is installed.
The script prints the package version or the source digest used by the oracle.

LSI borrows the original sparse arrays and computes weights while applying
forward and adjoint products. It budgets one `f64` per observation and one
per feature in addition to the dense SVD workspace. Logarithmic Signac
weights are evaluated on each sparse pass. The native and Signac 2 profiles
have no per-entry logarithm.

For TF-IDF and LSI, `--idf FILE` supplies the effective IDF vector as one
finite nonnegative number per feature in input order. For Signac 2 or 3
the supplied vector already includes the IDF logarithm, as required by
Signac. A zero weight suppresses a feature. The Rust `TfidfModel` exposes
the fitted vector, scale and profile and can reconstruct the same
transformation on another matrix with the same ordered feature axis.

The Signac reference script compares inferred and supplied IDF for all
four Signac formulas. It also compares uncentered LSI against NumPy SVD
of the exact matrix emitted by Signac, with the same selected rank. This
comparison does not apply optional downstream embedding scaling.

## Reusing a fitted projection

`ProjectionModel::fit_pca` and `ProjectionModel::fit_lsi` retain the ordered
feature IDs, singular values, feature loadings and preprocessing needed
to project new observations. PCA retains the split feature centers. LSI
retains its fitted IDF, profile and scale. Neither method applies other
preprocessing steps to the query. Apply the same upstream transformations
used on the reference and pass identical feature IDs in identical order.

Use `ProjectionModel::write` and the byte-bounded `ProjectionModel::read`
to reload a persisted model. The version 3 format starts with `KIRAPRJ3`
and ends with a SHA-256 checksum of the preceding bytes. It also stores a
digest of the ordered feature IDs. Loading checks both digests, dimensions
and orthonormality. Models include training options and diagnostics.

Both fitting and projection require the input state, annotation release
and feature type. Known stored feature types must all match the model
modality. Set `--model-reference-assembly` for inputs with reference
assembly metadata. A transformed input must describe its ordered upstream
operations with `--model-preprocessing`. Supported steps are
`normalize-total:TARGET`, `log:BASE:PSEUDOCOUNT` and
`standardize:PARAMETERS_SHA256`. The log step represents the logarithm
of one plus the value divided by the pseudocount. The standardization
digest identifies the reference parameters in feature order. Use
`--model-source-unit` to declare the original unit before preprocessing.
These declarations must agree for training and query. They describe
steps already performed by the producer or caller.

For a matrix without embedded labels, supply `--feature-ids` in matrix
order. Projection also requires ordered `--observation-ids` if the input
has no embedded observation IDs. The TSV output begins with a header.
Each following row contains an observation ID and its PC or LSI scores.

```sh
kira-matrix fit-pca --input reference.mtx --observations rows --feature-ids features.txt \
  --input-state log-transformed --annotation-release GRCh38-GENCODE-49 \
  --model-reference-assembly GRCh38 --model-feature-type "Gene Expression" \
  --model-source-unit umi --model-preprocessing normalize-total:10000,log:2:1 \
  --model reference.kmp
kira-matrix project --input query.mtx --observations rows --feature-ids features.txt \
  --observation-ids cells.txt --input-state log-transformed \
  --annotation-release GRCh38-GENCODE-49 --model-reference-assembly GRCh38 \
  --model-feature-type "Gene Expression" --model-source-unit umi \
  --model-preprocessing normalize-total:10000,log:2:1 --model reference.kmp > scores.tsv
```

Fitting a model requires a decomposition that satisfies the configured
residual and orthogonality tolerances.
