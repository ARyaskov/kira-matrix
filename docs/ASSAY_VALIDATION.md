# Independent assay validation

Use features-by-observations Matrix Market files. Record the dataset release
and reference annotation alongside the JSON emitted by each run. The script
checks every normalized coordinate against SciPy in blocks of 2048 columns.
The reference loads the complete input, so a large run needs adequate RAM
for SciPy even when the CLI is processing small blocks.

```sh
python scripts/check_assays.py target/debug/kira-matrix rna pbmc3k/matrix.mtx
python scripts/check_assays.py target/debug/kira-matrix atac peaks.mtx
python scripts/check_assays.py target/debug/kira-matrix multimodal matrix.mtx.gz --features features.tsv.gz
```

For a small public ATAC oracle use the peaks assay of Signac's
[atac_small](https://stuartlab.org/signac/reference/atac_small) from
10x human PBMC. With the release data object loaded, export the original
counts with `Matrix::writeMM(atac_small@assays$peaks@counts, "peaks.mtx")`.
The ATAC check independently computes native TF-IDF and the leading two
singular values of up to 512 features and 256 cells. It uses 40 iterations
and a fixed seed. Use `check_decomposition.py --iteration-sweep` for default
and convergence comparisons. The two-iteration default on the 256 by 256
PBMC3k fixture returned a relative singular error of 0.00103 and did not
meet its convergence threshold. Sixteen iterations passed on that fixture.
Decomposition checks residuals and orthogonality from `--power-iterations` onward.
It increases the iteration count until convergence or `--max-power-iterations`
(default 32, or the requested initial count if higher). The report gives the
iterations actually used. Use `--allow-unconverged` to inspect an approximation
that reached the limit.

Use the RNA profile for PBMC68k and large brain matrices, multimodal for
Multiome and CITE-seq, spatial for Visium, panel for targeted matrices,
and bulk for fractional assignments. Each profile checks numerical behavior
on its input. Measure wall time and RSS separately with the workload runner.
The normalization check alone cannot establish biological validity, assay
identity, or comparability of independent panels.
