"""Build an independent AnnData fixture and compare Rust-selected sparse slots."""

import argparse
from collections.abc import Mapping
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def assert_value(actual, expected):
    if sparse.issparse(expected):
        assert sparse.issparse(actual)
        assert actual.dtype == expected.dtype
        assert actual.nnz == expected.nnz
        np.testing.assert_array_equal(actual.toarray(), expected.toarray())
    elif isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
    elif isinstance(expected, Mapping):
        assert set(actual) == set(expected)
        for key in expected:
            assert_value(actual[key], expected[key])
    else:
        np.testing.assert_array_equal(actual, expected)
        if isinstance(expected, np.ndarray):
            assert actual.dtype == expected.dtype


def assert_metadata(actual, expected):
    for name in ("obs", "var", "obsm", "varm", "obsp", "varp", "uns"):
        assert_value(getattr(actual, name), getattr(expected, name))
    assert_value(actual.raw.X, expected.raw.X)
    assert_value(actual.raw.var, expected.raw.var)
    assert_value(actual.raw.varm, expected.raw.varm)


def assert_copied_slot(actual, expected):
    history = actual.uns.pop("kira_layer_history")
    record, = (json.loads(data.tobytes()) for data in history.values())
    assert record["schema"] == "kira.layer-transform/2"
    assert record["operation"] == "copy"
    assert record["source_slot"] == "X" and record["target_slot"] == "layers/nonzero"
    assert record["target_measurement"] == record["source_measurement"] == {"state": None, "unit": None}
    assert not record["replaced_existing_slot"]
    assert_metadata(actual, expected)


def assert_backed(invoke, source, expected, directory):
    layer = expected.layers["counts"]
    total = invoke("sum", "--input", source, "--layer", "counts", "--block-entries", "1")
    assert int(total) == sum(map(int, layer.data))
    columns = invoke("sum", "--input", source, "--layer", "counts", "--axis", "columns", "--block-entries", "1")
    assert list(map(int, columns.splitlines())) == list(map(int, layer.toarray().sum(axis=0)))
    stats = invoke("stats", "--input", source, "--axis", "columns", "--ddof", "1", "--block-entries", "1")
    rows = [line.split("\t") for line in stats.splitlines()[1:]]
    np.testing.assert_allclose([float(row[4]) for row in rows], expected.X.toarray().mean(axis=0))
    np.testing.assert_allclose([float(row[5]) for row in rows], expected.X.toarray().var(axis=0, ddof=1))
    output = directory / "backed-slice.npz"
    invoke("slice", "--input", source, "--layer", "raw/X", "--rows", "0:1", "--cols", "2:4",
           "--block-entries", "1", "--output", output)
    assert_value(sparse.load_npz(output), expected.raw.X[:1, 2:4])
    transpose = directory / "backed-transpose.mtx"
    invoke("transpose", "--input", source, "--layer", "raw/X", "--block-entries", "1",
           "--output", transpose)
    from scipy.io import mmread
    assert_value(mmread(transpose, spmatrix=True).tocsc(), expected.raw.X.T)

    vector = directory / "vector.txt"
    vector.write_text("1\n-2\n3\n4\n", encoding="ascii")
    observed = invoke("matvec", "--input", source, "--layer", "raw/X", "--block-entries", "1", "--vector", vector)
    assert list(map(int, observed.splitlines())) == [13, -4]
    normalized = directory / "backed-normalized.mtx"
    invoke("normalize","--input-state","counts", "--input", source, "--layer", "raw/X", "--block-entries", "1",
           "--target-sum", "12", "--output", normalized)
    result = mmread(normalized, spmatrix=True).tocsr()
    assert result.nnz == expected.raw.X.nnz
    np.testing.assert_array_equal(result.toarray(), [[3.0, 0.0, 0.0, 9.0], [0.0, 12.0, 0.0, 0.0]])

    rows, columns = [1, 0, 1], [2, 0, 0]
    invoke("select", "--input", source, "--layer", "counts", "--block-entries", "1",
           "--rows", "1,0,1", "--cols", "2,0,0", "--output", output)
    assert_value(sparse.load_npz(output), layer[rows, :][:, columns])
    invoke("select", "--input", source, "--layer", "raw/X", "--block-entries", "1",
           "--rows", "1,0,1", "--cols", "2,0,0", "--output", output)
    assert_value(sparse.load_npz(output), expected.raw.X[rows, :][:, columns])

    groups = directory / "groups.txt"
    groups.write_text("1\n1\n", encoding="ascii")
    invoke("aggregate", "--input", source, "--layer", "counts", "--block-entries", "1",
           "--groups", groups, "--group-count", "3", "--output", output)
    combined = np.zeros((3, layer.shape[1]), dtype=np.uint64)
    combined[1] = layer.toarray().sum(axis=0, dtype=np.uint64)
    assert_value(sparse.load_npz(output), sparse.csr_matrix(combined))

    panel = np.arange(8, dtype=np.float64).reshape(4, 2) - 2
    np.savetxt(vector, panel.ravel(), fmt="%d")
    observed = invoke("spmm", "--input", source, "--layer", "raw/X", "--block-entries", "1",
                      "--right", vector, "--right-columns", "2")
    np.testing.assert_array_equal(np.fromstring(observed, sep=" ").reshape(2, 2), expected.raw.X @ panel)

    joined = directory / "joined.mtx"
    invoke("vstack", "--input", source, "--right", source, "--block-entries", "1",
           "--storage", "csr", "--output", joined)
    assert_value(mmread(joined, spmatrix=True).tocsr(), sparse.vstack([expected.X, expected.X]).astype(np.float64))
    invoke("hstack", "--input", source, "--right", source, "--block-entries", "1", "--output", joined)
    assert_value(mmread(joined, spmatrix=True).tocsr(), sparse.hstack([expected.X, expected.X]).astype(np.float64))


def fixture():
    primary = sparse.csr_matrix(
        (np.array([0.0, 1.5], dtype=np.float32), ([0, 1], [1, 2])),
        shape=(2, 3),
    )
    counts = sparse.csc_matrix(
        (np.array([2**53 + 1, 2**63 + 5], dtype=np.uint64), ([0, 1], [0, 2])),
        shape=(2, 3),
    )
    obs = pd.DataFrame({
        "sample": pd.Categorical(["one", "two"], categories=["two", "one"], ordered=True),
        "batch": pd.array([7, None], dtype="Int64"),
        "keep": pd.array([True, None], dtype="boolean"),
    }, index=pd.Index(["cell-A", "cell-B"], name="barcode"))
    var = pd.DataFrame({
        "kind": pd.Categorical(["gene", "peak", "gene"]),
        "weight": np.array([1.5, np.nan, 2.5], dtype=np.float32),
    }, index=pd.Index(["feature-a", "feature-b", "feature-c"], name="feature"))
    adata = anndata.AnnData(primary, obs=obs, var=var)
    adata.layers["counts"] = counts
    adata.obsm["embedding"] = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    adata.varm["loadings"] = pd.DataFrame({"pc1": [0.5, -0.5, 2.0]}, index=var.index)
    adata.obsp["graph"] = sparse.csr_matrix([[0, 1], [1, 0]], dtype=np.int32)
    adata.varp["graph"] = sparse.csc_matrix(np.eye(3, dtype=np.float32))
    adata.uns["nested"] = {"weights": np.array([1, 3], dtype=np.int16), "enabled": True}
    adata.uns["labels"] = np.array(["alpha", "beta"], dtype=object)
    raw = anndata.AnnData(
        sparse.csr_matrix([[1, 0, 0, 3], [0, 2, 0, 0]], dtype=np.int64),
        obs=obs,
        var=pd.DataFrame(index=["raw-a", "raw-b", "raw-c", "raw-d"]),
    )
    raw.varm["raw_embedding"] = np.array([[1], [2], [3], [4]], dtype=np.int16)
    adata.raw = raw
    return adata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()

    def invoke(*arguments):
        return subprocess.run([binary, *arguments], check=True, capture_output=True, text=True)

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        input_path = directory / "fixture.h5ad"
        output_path = directory / "selected.npz"
        adata = fixture()
        primary = adata.X
        counts = adata.layers["counts"]
        raw = adata.raw
        adata.write_h5ad(input_path, compression="gzip")

        assert invoke("layers", "--input", input_path).stdout == "counts\n"
        assert invoke("obs", "--input", input_path).stdout.splitlines() == ['"cell-A"', '"cell-B"']
        assert invoke("var", "--input", input_path, "--layer", "raw/X").stdout.splitlines() == [
            '"raw-a"', '"raw-b"', '"raw-c"', '"raw-d"',
        ]
        for slot, expected in (("X", primary), ("counts", counts), ("raw/X", raw.X)):
            shape = invoke("shape", "--input", input_path, "--layer", slot).stdout
            assert shape == f"{expected.shape[0]}\t{expected.shape[1]}\n"
            invoke(
                "select-layer", "--input", input_path,
                "--layer", slot, "--output", output_path,
            )
            actual = sparse.load_npz(output_path)
            assert actual.dtype == expected.dtype
            assert actual.nnz == expected.nnz
            np.testing.assert_array_equal(actual.toarray(), expected.toarray())

        rewritten = directory / "rewritten.h5ad"
        assert_backed(lambda *args: invoke(*args).stdout, input_path, adata, directory)
        copied = directory / "copied.h5ad"
        with h5py.File(input_path, "r+") as h5:
            h5.attrs["producer"] = "external-fixture"
            h5["X"].attrs["matrix-author"] = "fixture"
        before = hashlib.sha256(input_path.read_bytes()).digest()
        source = anndata.read_h5ad(input_path)
        invoke("convert", "--input", input_path, "--output", copied)
        assert hashlib.sha256(copied.read_bytes()).digest() == before
        invoke("convert", "--input", input_path, "--output", rewritten, "--storage", "csc")
        reread = anndata.read_h5ad(rewritten)
        assert sparse.isspmatrix_csc(reread.X)
        assert_value(reread.X, source.X)
        assert_value(reread.layers, source.layers)
        assert_metadata(reread, source)
        with h5py.File(rewritten) as h5:
            assert h5.attrs["producer"] == "external-fixture"
            assert h5["X"].attrs["matrix-author"] == "fixture"

        invoke("eliminate-zeros", "--input", input_path, "--output", rewritten, "--output-layer", "nonzero")
        reread = anndata.read_h5ad(rewritten)
        assert_value(reread.X, source.X)
        assert_value(reread.layers["counts"], source.layers["counts"])
        expected_nonzero = source.X.copy()
        expected_nonzero.eliminate_zeros()
        assert_value(reread.layers["nonzero"], expected_nonzero)
        assert_copied_slot(reread, source)
        invoke("convert", "--input", input_path, "--layer", "raw/X", "--output", rewritten, "--storage", "csc")
        reread = anndata.read_h5ad(rewritten)
        assert sparse.isspmatrix_csc(reread.raw.X)
        assert_metadata(reread, source)
        assert_value(reread.X, source.X)
        assert_value(reread.layers, source.layers)

        invalid_path = directory / "invalid.h5ad"
        invalid_output = directory / "invalid.mtx"
        invoke("convert", "--input", input_path, "--output", invalid_path)
        with h5py.File(invalid_path, "r+") as h5:
            h5["raw/X/indices"][-1] = 99
        invalid_output.write_bytes(b"existing output")
        bad_write = subprocess.run([binary, "transpose", "--input", invalid_path, "--layer", "raw/X",
                                    "--output", invalid_output, "--block-entries", "1"],
                                   capture_output=True, text=True)
        assert bad_write.returncode != 0
        assert invalid_output.read_bytes() == b"existing output"
        with h5py.File(input_path, "r+") as h5:
            h5["X/data"].attrs["unit"] = "custom"
        saved = hashlib.sha256(rewritten.read_bytes()).digest()
        failure = subprocess.run([binary, "scale", "--input", input_path, "--output", rewritten, "--factor", "2",
                                  "--overwrite-slot"],
                                 text=True, capture_output=True)
        assert failure.returncode != 0 and "custom attributes" in failure.stderr
        assert hashlib.sha256(rewritten.read_bytes()).digest() == saved
        with h5py.File(input_path, "r+") as h5:
            del h5["X/data"].attrs["unit"]
        unchanged = anndata.read_h5ad(input_path)
        assert_metadata(unchanged, source)
        assert_value(unchanged.X, source.X)
        assert_value(unchanged.layers, source.layers)

    print(f"AnnData {version('anndata')}: sparse slot round trips, full dataset annotations, backed operations, and atomic failure passed")


if __name__ == "__main__":
    main()
