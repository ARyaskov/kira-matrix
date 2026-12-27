# AnnData compatibility

Build with `--features hdf5` to read modern canonical sparse CSR and CSC encoding 0.1.0. Select `X`, `raw/X` or a named layer with `--layer`. Sparse reads preserve observations-by-variables orientation, primitive value types and explicit zeros. Raw features may use a separate variable axis. Named layers may have independent sparsity.

## H5AD output

`convert --input source.h5ad --output copy.h5ad` copies a standalone AnnData file byte for byte. An explicit `--storage csr|csc` rewrites the sparse slot in the copy. Axis-preserving transforms support H5AD output directly. A value-changing
operation writes a new layer by default, such as `kira_normalized` or
`kira_log1p`. Use `--output-layer NAME` to choose a new name. An existing
destination slot requires `--overwrite-slot`. With that flag and no named
destination, the operation replaces the selected slot in the output copy.
Since `raw/X` can have independent variables, transform it with explicit
overwrite or export a separate numerical matrix.

Value-changing writes append a versioned record to
`uns/kira_layer_history`. Records are UTF-8 JSON stored as standard AnnData
`uint8` arrays and can be decoded with `json.loads(record.tobytes())`.
Version two records contain source and target measurement declarations
alongside the operation and its parameters. Read the selected slot's record
before interpreting its stored values. For example, normalization may produce
integer-looking values even though the slot contains normalized abundance.
Legacy variable-level measurement metadata applies to `X` and `raw/X`.
Kira-defined normalized and log-transformed states describe nonnegative
measurements derived from counts. Signed, centered data use the standardized
state when that describes the applied transformation.
Explicit replacements flag that copied dependent analyses may be stale.
Recompute dependent embeddings, graphs or statistics from the new values.
Other annotations remain available in the resulting object.

```sh
kira-matrix normalize --input source.h5ad --layer counts --input-state counts --target-sum 10000 \
  --output normalized.h5ad --output-layer normalized
```

The writer copies the full file before changing the selected sparse arrays. It preserves `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `uns`, unrelated layers and the other raw objects with their stored encodings. It validates the unchanged mathematical shape, preserves the edited matrix group's attributes, and atomically publishes the staged file. Sparse dataset attributes on arrays that would be replaced are rejected. The supported input is a standalone file using AnnData encodings.

`obs` and `var` read text indices and `layers` lists layer names. A selected sparse slot can also be exported to NPZ or Matrix Market. These formats carry the numerical matrix. `AnnotatedMatrix` provides in-memory alignment for its typed Rust annotations.

The AnnData compatibility fixture includes ordered categoricals, nullable integers and booleans, nested `uns`, dense and structured embeddings, sparse graphs, independent layers and raw variables. It verifies byte-for-byte copying, CSR-to-CSC rewriting, a new layer, raw rewriting, dtype and zero preservation, and unchanged destination bytes after a failed edit.

Floating-point axis annotations use NaN to represent missing values. Joins
treat two missing values as equal. With compatible missing values permitted,
a present value fills a missing annotation and two conflicting present values
still cause an error. The output retains the floating-point width and writes
a NaN where both inputs are missing.

For local Zarr stores, see [AnnData Zarr compatibility](ZARR_COMPATIBILITY.md). For bounded scans over either format, see [out-of-core operations](OUT_OF_CORE.md).

## Whole-dataset conversion and axis selection

Enable both `hdf5` and `zarr` to transfer a dataset between the two formats. Zarr input can be v2 or v3. Newly written stores use Zarr v3.

```sh
kira-matrix convert --input cells.h5ad --output cells.zarr
kira-matrix convert --input cells.zarr --output cells.h5ad
kira-matrix slice --input cells.h5ad --rows 0:100 --cols 10:20 --output subset.h5ad
kira-matrix select --input cells.zarr --rows 4,1,4 --cols 2,0 --output selected.h5ad
```

Whole-dataset transfer moves `X`, `obs`, `var`, `layers`, `obsm`, `varm`, `obsp`, `varp`, `raw` and `uns` as a hierarchy of typed arrays. It preserves primitive array widths and values, stored sparse zeros and the independent sparse index and offset arrays. Strings are transcoded between the formats' UTF-8 encodings. The writer preserves shared attribute values representable as JSON and HDF5 homogeneous scalar or rectangular attributes. Chunking, compression and native attribute storage widths are properties of the destination encoding. Compound records carry ordered boolean, integer, floating-point and text fields, including nested records. HDF5 supports fixed-width ASCII and UTF-8 strings and multidimensional subarrays. The HDF5 writer uses NUL padding and preserves the logical string values and widths. Compatible records use native fields in both formats.

Slice ranges are zero-based and half-open. Selection accepts ordered zero-based positions, including repeats. `X` and all layers follow both axes. `obs`, `var` and the first dimensions of `obsm` and `varm` follow their respective axes. `obsp` and `varp` apply the selection to both matrix axes. `raw/X` follows the observation axis and keeps its own variable axis, `raw/var` and `raw/varm`. Categorical dictionaries and `uns` are retained, corresponding to AnnData with `remove_unused_categories=False`. AnnData 0.14.0 omits `raw` when opening a zero-observation Zarr dataset with `read_zarr`, including stores it writes itself. The raw group remains present and can be read with `anndata.io.read_elem`.

Whole-dataset operations validate before publishing staged output and require exclusive use of the destination path. Zarr output requires an absent destination. They scan array data using rectangular blocks of at most `--block-entries` values or records, defaulting to 65,536. Dense projection reads the selected ranges and preserves order and repeats. Sparse selection validates the accessed source segments and spools projected indices and positions next to the destination. Large segments are sorted in bounded runs and merged, preserving repeated coordinates and the order of equal keys.

Metadata, explicit selection vectors, variable-length values, native codecs and source chunk caches have separate memory costs. Temporary disk use grows with the selected sparse entries and offsets. A source chunk can require more decoder memory than the selected block. The transfer uses a private single-worker Zarr codec pool. String fields in HDF5 records are scanned before writing to determine fixed Zarr widths.

Custom attributes without a native equivalent can survive a round trip through the two formats. Zarr JSON values that cannot be represented as homogeneous HDF5 attributes are saved as JSON in the scalar HDF5 attribute `kira-matrix:zarr-attrs:v1`. HDF5 primitives that JSON cannot represent losslessly, such as nonfinite floats or arrays with dimensions after an empty axis, use the Zarr JSON attribute `kira-matrix:hdf5-attrs:v1`. The corresponding native attributes are restored on reverse conversion. The envelope keys are reserved and malformed or conflicting envelopes fail. AnnData's own readers expose the envelope as a custom storage attribute. Standard AnnData encoding metadata uses its native attrs.

AnnData 0.14.0 and Zarr-Python 3.4.2 can open structured Zarr arrays but lack a readable native subarray-field representation. In Zarr output, affected fields carry fixed-width byte values. The `kira-matrix:record-fields:v1` attribute records their field paths, data types and shapes. Numeric subarrays use little-endian values in C order. Fixed-width UTF-8 fields use the same mechanism to avoid AnnData's ASCII decoding of fixed byte strings. When converting back, the HDF5 writer restores shaped fields and the fixed string widths. AnnData exposes those Zarr fields as bytes. Use the schema to interpret them before converting back. AnnData's HDF5 reader has upstream limitations with fixed-width UTF-8 and some nested HDF5 string fields. Use h5py to inspect those native HDF5 fields, or select the compatible writer described below.

Unsupported custom data types fail with the affected object path. Unsupported encodings on aligned annotations also produce an error during axis selection. See the [AnnData on-disk format](https://anndata.scverse.org/en/stable/fileformat-prose.html).


### AnnData-compatible compound UTF-8

Pass `--anndata-compatible` to `convert`, `slice` or `select` with H5AD output. The writer converts fixed-width UTF-8 in top-level compound fields to HDF5 variable-length UTF-8. Other fields retain their types and the record keeps its field order. The flag also allows a whole-file H5AD-to-H5AD rewrite.

```sh
kira-matrix convert --input records.h5ad --output readable.h5ad --anndata-compatible
kira-matrix convert --input records.zarr --output readable.h5ad --anndata-compatible
```

`anndata.read_h5ad` returns scalar field values as Python strings. Its compound subarray fields retain their shape and expose individual values as UTF-8 bytes. Removing fixed-width NUL padding preserves the original text, including empty strings and trailing spaces. The writer rejects embedded NULs, invalid UTF-8 and fixed UTF-8 inside nested compound records. AnnData 0.14.0 also rejects variable-length text inside those nested records. The previous destination is preserved on error. The default writer preserves fixed widths and remains available for physical round trips.
