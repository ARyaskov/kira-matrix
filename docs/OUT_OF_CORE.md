# Out-of-core operations

The read-only KIRA adapter borrows offsets, indexes and values directly from the upstream disk mapping. The OS faults pages as required. Layout conversion and sparse multiplication can construct output buffers in memory. The mapped source file must remain immutable.

`SparseView::blocks` groups complete compressed rows or columns into borrowed ranges. Both the number of complete segments and the number of stored entries in a block are capped. If a single segment exceeds the entry cap, the iterator returns an error. The block iterator neither prefetches nor manages the OS page cache.

`sum --stream-order csr|csc` validates a general Matrix Market file and accumulates its values using one bounded line buffer. It accepts stdin if the input format is explicit. The matrix must be strictly ordered and duplicate-free. Integer results use checked signed 128-bit accumulation. The ordinary reader handles arbitrary order and symmetric expansion in memory.

`canonicalize --external` sorts general Matrix Market coordinates in bounded runs and merges at a configurable fan-in. Stable duplicate accumulation follows source record order, including across merge rounds. The scratch limit includes binary runs and the staged text body, separate from the destination file. The number of runs is capped. Temporary files are cleaned up by scope, and the CLI publishes the finished destination atomically.

## H5AD and Zarr scans

Use `--block-entries` with a canonical sparse AnnData input. The scanner reads offsets in windows and validates every visited index, including order across block boundaries. A compressed segment longer than the configured read window is split into successive reads. The HDF5 and Zarr readers share the scan logic.

- `sum` supports total, row and column reductions. Integer totals and axis accumulators use checked i128 arithmetic. Reductions along the source compressed axis can use several workers.
- `stats` calculates stable per-axis moments, accounting for implicit zeros.
- `slice` reads only the compressed segments intersecting the contiguous slice and materializes the selected sparse output.
- `select` filters or reindexes in the requested order, preserving duplicates and explicit zeros. It scans only the selected compressed ranges and materializes the selected sparse output.
- `aggregate` scans in source order and keeps a sparse accumulator capped by `--max-entries` and the group labels capped by `--max-segments`. Empty groups are retained.
- `vstack` and `hstack` stream two same-format inputs with matching dtypes to Matrix Market. The right slot inherits the left selection by default. Request ordered output only if both inputs are compressed along the axis being joined.
- `spmm` scans either sparse layout and retains the dense input and result panels, each capped by `--max-entries`. CSR panels can use several workers on disjoint row ranges.
- `matvec` streams the source and retains the dense input and output vectors. Integer matrices accept decimal integer vector entries and use checked i128 products and sums.
- `convert` and `transpose` stream to Matrix Market in source traversal order. Transposition swaps emitted coordinates.
- `normalize` streams normalization over the observation axis in two scans, retaining one total per observation.

```sh
kira-matrix sum --input experiment.h5ad --layer counts --block-entries 65536
kira-matrix slice --input experiment.zarr --rows 2:5 --block-entries 65536 --output selected.npz
kira-matrix transpose --input experiment.zarr --block-entries 65536 --output transposed.mtx
```

The entry window controls application-level range reads. Codec chunks and backend caches have their own working memory. Axis outputs and dense vectors consume memory proportional to the requested axes. Use `--max-input-entries` to control backed input size, `--max-entries` to control materialized data and `--max-segments` to control axis lengths. Synthetic tests cover a single segment split across multiple reads and exact output when malformed data arrives late.

Whole-dataset AnnData `convert`, `slice` and `select` use rectangular blocks. Annotated sparse selection writes coordinate maps and merge runs into the staging directory by default. The payload read window is independent of matrix extent. Metadata, selection vectors, variable-length elements and codec working sets require additional memory. Spilling large group accumulators, custom sparse compression, prefetching and out-of-core decompositions remain open.

Changed AnnData axes are recorded in `uns/kira_axis_history`. Selections
preserve unstructured metadata by default and flag known analysis entries
such as `pca`, `neighbors`, `rank_genes_groups` and `dendrogram_*` as
potentially stale. Choose `--uns-policy preserve` to omit the known-entry
list or `--uns-policy drop-known` to remove listed entries. Unknown entries
stay intact under every policy. Coverage flags in `uns/kira_concat` are
projected onto the selected shared axis and remain valid under every policy.

### Annotated concatenation

AnnData `vstack` aligns variable IDs and `hstack` aligns observation IDs.
The default `--join exact` checks uniqueness and ordered equality. Use
`inner` for the intersection in left order, `outer` for left order followed
by right-only labels, or `positional` to skip identifier matching. An outer
join rejects keys absent from one input by default. Use `--fill-policy zero`
when an absent key represents a measured zero or `--fill-policy missing`
when the coordinate was unavailable. A matrix value is implicit zero for
either policy, so missing fill requires a result that also carries coverage.

Plain `.mtx` writes the numerical matrix only. A `.mtxbundle` output
directory is published with `matrix.mtx`, `obs.tsv`, `var.tsv`,
`coverage.tsv`, and `join.tsv`. Select `.h5ad` or `.zarr` to write a
standalone AnnData object with the joined matrix in `X`. The matrix payload
is spooled in bounded blocks to temporary files. Aligned
ordered inputs use a single pass through the source records. Layout changes
and reordered keys use external sort runs. Allow temporary disk space
proportional to the stored coordinates. Source annotation columns are read in blocks. Category dictionaries, ordered axis maps and encoded output columns occupy memory. The stacked axis
gets `left:` and `right:` identifier prefixes and columns with the original
identifiers and their input membership. Observation and variable metadata
are merged using the same axis alignment as the matrix. The default
`--metadata-merge preserve-compatible` rejects conflicting non-null values
and rejects a column when some output identifiers have no corresponding
source value. Use `require-equal` to require the same input column names and
equal metadata on matched keys, `allow-missing` to admit one-sided columns
with missing values, or `drop-explicitly` to discard source annotations.
Conflicts and incompatible dtypes require source corrections or explicit
discard. Derived analysis objects are outside the joined object.

The coverage flags record the presence of every shared key in each input.
For AnnData, they appear at `uns/kira_concat/left` and
`uns/kira_concat/right` in shared-axis order. When the recorded fill policy
is `missing`, a false flag for the relevant input means every value for
that key from that input is unavailable. A missing-fill AnnData export requires `--missing-export compact` or
`--missing-export mask-layer`. Compact mode keeps the flags. Mask-layer
mode also writes a boolean layer named `kira_observed` in bounded tiles.
The uncompressed layer is capped by `--missing-mask-bytes`, with a default
of 64 MiB. Both modes warn because readers still expose placeholders in
`X`. Apply the observed mask before interpreting zeros and before calculating
statistics. The Python function in `scripts/anndata_coverage.py` and the R
function in `scripts/anndata_coverage.R` reconstruct a bounded dense mask
from the compact metadata. The R function returns observations by variables
and needs a transpose for assays stored as variables by observations.
Numerical commands reject unknown measurements unless the caller passes
`--treat-unmeasured-as-zero`. Annotated axis selection reindexes the coverage
alongside the selected matrix. A repeated join along the same axis preserves
compact coverage when the retained stacked elements in each operand share
one missingness pattern on the shared axis. Other patterns require explicit
zero imputation to proceed.

The Matrix Market writers stream bounded blocks. The inner join counts
retained records in a separate pass. Annotation-aware joins and selections
with H5AD or Zarr output stream sparse records through temporary files.

The right slot inherits `--layer`. To combine differently named slots, set
`--right-layer` and declare identical `--left-state` and `--right-state`.
These are caller assertions. AnnData slot names alone cannot certify units.
Bare numerical matrices are combined by position.

For biological joins, point `--join-key` at a stable text ID column on the
shared axis. Use `--left-join-key` and `--right-join-key` when the same
namespace is recorded under different column names. For example, `vstack
--join-key gene_ids` uses that column from each input's feature metadata.
The axis index is the default, so verify that it contains the desired IDs
before relying on it. Nulls and duplicate keys are rejected. A categorical
text key is compared by its label and each input may use a different code
ordering.

Use paired `--left-reference` / `--right-reference`, `--left-unit` /
`--right-unit`, and `--left-feature-type` / `--right-feature-type`
declarations to assert a common reference and annotation release, measurement
unit and assay modality. The command compares the declared values exactly.
File content alone cannot verify these caller assertions.

### Independent limits

| Option | Scope |
| --- | --- |
| `--max-input-entries` | Records per streamed numerical input. Applies to backed AnnData scans, ordered Matrix Market and external Matrix Market sort. |
| `--max-entries` | Eager inputs and materialized sparse or dense results. |
| `--max-output-entries` | Sparse records per result matrix in an annotated AnnData join or selection. Defaults to the original `--max-entries` value before memory-based caps. |
| `--block-entries` | Records per application read window and sparse sort block. |
| `--max-segments` | Axis length. |
| `--max-temp-bytes` | Live temporary sparse payload, with a 64 GiB CLI default for annotated joins, selections and external Matrix Market sorting. Budget includes each simultaneously retained run and excludes the final dataset. |
| `--temp-dir` | Existing directory for scratch files. Annotated output uses the staging directory by default. |
| `--max-metadata-bytes` | Optional conservative quota for decoded and encoded dataframe payload during an annotated AnnData join. The budget also charges data discarded by alignment. Axis labels, codec internals and a backend's current variable-width read are separate. |
| `--memory-bytes` | Managed decomposition workspace. |

The effective backed worker count for sums and panel multiplication is recorded
as `backed_workers` when provenance is requested. Total and non-compressed-axis
sums and CSC panel multiplication execute serially. `--threads` caps the
worker count and `--parallel-min-work` controls when parallel work starts.

## Reduction arithmetic

The CLI uses checked signed 128-bit integers for integer sums and
matrix-vector products in either execution mode. The input element type
restricts stored values. It does not constrain the sign of the integer
vector or limit an integer result to 64 bits. Both execution modes use
64-bit Neumaier compensated accumulation for real sums and dot products.
Block size and worker count preserve the order of terms in each accumulator
for a fixed stored layout. Converting between CSR and CSC can change the
order of a total reduction, so compensation does not guarantee bitwise
identical results across layouts for arbitrary real values.

### Managed numerical memory

`--max-memory-bytes` imposes a conservative admission budget in addition to
entry, segment and solver limits. It reserves fixed I/O and parallel scratch
first, then divides the remainder between simultaneous entry buffers (half),
axis vectors (one quarter), read blocks and operator workspaces (one eighth
each). The entry charge includes conversion, sorting, temporary operands and
output. Group and sparse product plans also allow for hash accumulators.
The effective caps are in the provenance plan. This can reject a workload
whose actual peak would fit. Total process RSS also includes variable-length
labels, native libraries, page cache and compression workspace.
