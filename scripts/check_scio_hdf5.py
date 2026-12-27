"""Check bounded single-cell HDF5 input through the public CLI."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


GENES = [f"gene{i:02d}" for i in range(18)]
CELLS = [f"cell{i:02d}" for i in range(19)]
BUFFER_BYTES = 152
TENX_BUFFER_BYTES = 320


def expected_counts():
    gene, cell = np.indices((len(GENES), len(CELLS)), dtype=np.uint64)
    counts = np.where((gene * 3 + cell * 2) % 7 < 4, gene * 19 + cell * 23 + 1, 0)
    counts[0, 0] = 2**53 + 1
    counts[:, -2] = 0
    return counts


def strings(group, key, labels):
    group.create_dataset(key, data=labels, dtype=h5py.string_dtype(encoding="utf-8"))


def write_tenx(path, counts):
    matrix = sparse.csc_matrix(counts)
    with h5py.File(path, "w") as handle:
        root = handle.create_group("matrix")
        features = root.create_group("features")
        strings(features, "id", GENES)
        strings(features, "name", [f"S{i:02d}" for i in range(len(GENES))])
        strings(features, "feature_type", ["Gene Expression"] * len(GENES))
        strings(root, "barcodes", CELLS)
        root.create_dataset("shape", data=np.array(matrix.shape, dtype=np.uint64))
        for key, values in (("indptr", matrix.indptr), ("indices", matrix.indices), ("data", matrix.data)):
            root.create_dataset(key, data=values, chunks=(7,), compression="gzip")
        assert root["data"].nbytes > TENX_BUFFER_BYTES
        assert root["indices"].nbytes > TENX_BUFFER_BYTES


def write_anndata(path, counts, representation):
    constructors = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": np.asarray}
    data = anndata.AnnData(
        X=constructors[representation](counts.T),
        obs=pd.DataFrame(index=CELLS),
        var=pd.DataFrame(index=GENES),
    )
    data.write_h5ad(path, compression="gzip")
    with h5py.File(path, "r") as handle:
        if representation == "dense":
            assert handle["X"].nbytes > BUFFER_BYTES
        else:
            assert handle["X/data"].nbytes > BUFFER_BYTES
            assert handle["X/indices"].nbytes > BUFFER_BYTES


def write_loom(path, counts, layer):
    with h5py.File(path, "w") as handle:
        row_attrs = handle.create_group("row_attrs")
        col_attrs = handle.create_group("col_attrs")
        layers = handle.create_group("layers")
        strings(row_attrs, "Accession", GENES)
        strings(col_attrs, "CellID", CELLS)
        handle.create_dataset("matrix", data=counts, chunks=(3, 5), compression="gzip")
        layers.create_dataset("counts", data=layer, chunks=(3, 5), compression="gzip")
        assert handle["matrix"].nbytes > BUFFER_BYTES


def invoke(binary, command, source, budget, *options, layer=None):
    arguments = [
        str(binary), command, "--input", str(source), "--input-format", "scio-u64",
        "--hdf5-buffer-bytes", str(budget),
        *map(str, options),
    ]
    if layer is not None:
        arguments.extend(("--layer", layer))
    return subprocess.run(arguments, text=True, capture_output=True, timeout=30)


def checked(result):
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return result.stdout


def check_input(binary, source, budget, counts, output, *, layer=None):
    got = checked(invoke(binary, "obs", source, budget, layer=layer))
    assert [json.loads(line) for line in got.splitlines()] == CELLS
    got = checked(invoke(binary, "var", source, budget, layer=layer))
    assert [json.loads(line) for line in got.splitlines()] == GENES

    checked(invoke(binary, "convert", source, budget, "--output", output, layer=layer))
    observed = mmread(output, spmatrix=False).tocoo()
    assert observed.shape == counts.shape
    assert observed.nnz == np.count_nonzero(counts)
    assert observed.dtype.kind in "iu" and np.all(observed.data >= 0)
    # Use matching integer dtypes so a mixed signed/unsigned comparison
    # cannot silently round adjacent large counts to one f64 value.
    np.testing.assert_array_equal(observed.toarray().astype(np.uint64), counts.astype(np.uint64))
    got = checked(invoke(binary, "sum", source, budget, "--axis", "columns", layer=layer))
    assert list(map(int, got.splitlines())) == [
        sum(int(value) for value in column) for column in counts.T
    ]

    too_small = invoke(binary, "sum", source, 8, layer=layer)
    assert too_small.returncode != 0
    assert "limit" in too_small.stderr.lower(), too_small.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        counts = expected_counts()
        output = directory / "result.mtx"

        tenx_counts = counts.astype(np.uint32)
        tenx_counts[0, 0] = 2**24 + 1
        tenx = directory / "feature_bc_matrix.h5"
        write_tenx(tenx, tenx_counts)
        check_input(binary, tenx, TENX_BUFFER_BYTES, tenx_counts, output)

        for representation in ("csr", "csc", "dense"):
            source = directory / f"{representation}.h5ad"
            write_anndata(source, counts, representation)
            check_input(binary, source, BUFFER_BYTES, counts, output)

        loom = directory / "experiment.loom"
        alternate = np.roll(counts, 1, axis=0)
        write_loom(loom, counts, alternate)
        check_input(binary, loom, BUFFER_BYTES, counts, output)
        check_input(binary, loom, BUFFER_BYTES, alternate, output, layer="counts")

        damaged = directory / "bad_index.h5ad"
        shutil.copyfile(directory / "csr.h5ad", damaged)
        with h5py.File(damaged, "r+") as handle:
            handle["X/indices"][-1] = len(GENES)
        rejected = invoke(binary, "sum", damaged, BUFFER_BYTES)
        assert rejected.returncode != 0
        assert "out of range" in rejected.stderr, rejected.stderr

    print("Verified bounded reads for 10x HDF5, sparse and dense H5AD, and Loom layers.")


if __name__ == "__main__":
    main()
