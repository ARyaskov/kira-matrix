# Independent assay validation

Use features-by-observations Matrix Market files. Record the dataset release
and reference annotation alongside the JSON emitted by each run. The script
checks every normalized coordinate against SciPy in configurable blocks.
The eager reference loads the complete sparse input. For a column-ordered
input use the bounded reference described below.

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
on its input. The normalization check alone cannot establish biological validity, assay
identity, or comparability of independent panels.

The bounded reference mode accepts general integer or real coordinate files
whose one-based column indices are nondecreasing. It validates ordering,
coordinate bounds and record counts while building one sparse block at a
time. Gzip files are decompressed while reading. Each block retains empty
columns and is limited by both `--block-columns` and `--max-block-entries`.
An unsorted input requires the eager reference or a separately sorted file.
The ATAC decomposition check uses the eager reference and caps its dense
subset at 512 features by 256 cells.

```sh
python scripts/check_assays.py target/debug/kira-matrix rna pbmc68k/matrix.mtx.gz \
  --dataset PBMC68k --column-sorted --block-columns 1024
python scripts/check_assays.py target/debug/kira-matrix rna brain-1.3m/matrix.mtx.gz \
  --dataset Brain-1.3M --column-sorted --block-columns 1024
python scripts/check_assays.py target/debug/kira-matrix panel targeted-rna/matrix.mtx.gz \
  --dataset targeted-RNA --column-sorted
```

Use the corresponding original dataset files for these commands. The report
includes the input checksum, number of visited observations and stored
entries, largest normalized block, maximum numerical errors, elapsed
time for all CLI normalization calls and total validation wall time.
On Linux and macOS it reports high-water RSS for the Python process and
the largest completed child process in this run.

Add `--r-peer sce` or `--r-peer bpcells` to require the named independent
R interoperability check. These checks use the labelled exchange fixture
in `check_ecosystems.py`. They require the Scanpy validation environment and
the requested R packages, and fail if a requested peer is unavailable.
Run `python scripts/test_check_assays.py` to check the numerical comparator
and bounded input reader with valid and malformed inputs.

## Full sparse decomposition and held-out projection

Use feature-by-observation count matrices without filtering, with enough
memory for the sparse reference and the CLI matrix at the same time.

```sh
python scripts/check_sparse_projection.py target/release/kira-matrix \
  --pbmc-mtx pbmc3k/matrix.mtx --atac-mtx atac/matrix.mtx --json projection.json
python scripts/check_assay_contracts.py target/release/kira-matrix
```

The first command compares centered log-normalized PCA and TF-IDF LSI
against independent SciPy sparse operators and ARPACK. The report includes
the source and executable hashes, singular values' relative errors, residuals,
subspace angles and reconstruction errors. The held-out comparison uses the
saved loadings with independently computed reference centers or reference IDF.
The default rank is two. A tie across the requested subspace boundary makes
the comparison ambiguous and fails the check. The second command exercises
deterministic synthetic panels, spatial annotations, shared display names
across modalities, small sparse models and a 1.3 million observation stream.
Synthetic checks do not establish accuracy on the corresponding real assays.

## Bidirectional consumer checks

`scripts/check_consumers.py` accepts `--kira-count` and `--kira-scg` producer
executables. Once the consumers support reading matrix bundles, supply
`--kira-count-reader` and `--kira-scg-reader` as well. Each reader adapter
takes a bundle directory as its sole argument and prints a JSON object
containing decoded `features`, `samples`, `value_units` and `entries`.
Entries are triples of one-based row, one-based column and exact value.
Use decimal text for values if the reader's JSON encoder rounds integers.
Adapters must exercise the corresponding consumer's import implementation.
The runner reports missing readers separately from producer comparisons.
