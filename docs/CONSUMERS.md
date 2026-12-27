# KIRA consumer verification

The Rust workspace tests exercise the published `kira-scio` and shared-cache entry points with independently expected data. Consumer binaries can be exercised separately to confirm what an actual release writes.

| Contract | Required fixture | Comparison |
| --- | --- | --- |
| Named counts | Three features by two cells, distinct IDs and repeated symbols | 10x MEX and memory-mapped shared count cache agree at each named coordinate |
| Pseudobulk | Two cells with one count above `2^53`, pooled together or assigned in reverse group order | Exact count, group order and per-feature totals |
| Measured PSI | One missing observation, one measured zero and two positive values | Named measurements, observed counts and per-event moments |
| Reader formats | Equivalent 10x MEX, 10x HDF5 and AnnData matrices | Exact named values and orientation, including direct AnnData and the selected count layer |
| `kira-count` | Native bulk bundles written from two synthetic SAM files | Original feature/sample IDs, declared units and exact integer or fractional values |
| `kira-scg` | Pseudobulk from exact integer MEX with metadata in reversed cell order | Sample membership, named counts and library total from the serialized artifacts |
| `kira-spliceqc` | Public cell table or legacy expression cache from a MEX fixture | Barcode identities and depth flags at the median count threshold, or legacy named counts and per-cell totals |

Run the first three contracts in the regular Rust suite.

```sh
cargo test --locked --no-default-features --features kira --test consumers
```

Build with `hdf5` for the external format comparison. Run the following command with Python 3.11 or newer and its AnnData, SciPy and h5py dependencies installed.

```sh
cargo build --locked --features hdf5
python3 scripts/check_consumers.py target/debug/kira-matrix --cross-formats
```

Supply the peer executables to validate their serialized output.

```sh
python3 scripts/check_consumers.py target/debug/kira-matrix \
  --kira-count /path/to/kira-count --kira-scg /path/to/kira-scg \
  --kira-spliceqc /path/to/kira-spliceqc
```

The runner lists checkout manifest versions, locked dependencies, executable versions, and unexecuted peers. Its default checkout directory is the parent of this repository. Use `--projects` for a different location. Record the consumer commit and its build settings separately when comparing source changes. Matching version strings alone do not identify a build.

A bulk bundle stores sample IDs in `samples.tsv.gz`. Pass the directory directly or use `--input-format kira-count`. The schema 1 reader validates both axes, shape, field, assignment units and producer version. Columns are samples. Integer and weighted assignments are distinct from UMI counts. Use `--input-state counts` or `--input-state fractional-counts` accordingly for biological commands. The sparse `KIRAEXP1` cache produced by `kira-spliceqc` differs from the dense `KIRAMTX` format accepted by the generic `expr.bin` adapter. The runner decodes legacy public caches for comparison. Version 0.5.0 removes its private cache, so the runner checks the public cell table by barcode with the minimum gene filter disabled for this small fixture. The PSI fixture exercises matrix-level missingness separately from the peer's splicing workflow.
