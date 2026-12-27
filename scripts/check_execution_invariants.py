"""Compare generated eager and backed operations with independent dense results."""

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile

import anndata
import numpy as np
from scipy import sparse
from scipy.io import mmread


def check_case(binary, directory, rng, kind, layout, storage):
    # Nonsquare matrices with empty rows/columns and an explicit stored zero.
    data = rng.integers(0, 32, size=(7, 13)).astype(kind)
    if np.issubdtype(kind, np.floating):
        data /= 8
    data[rng.random(data.shape) < 0.8] = 0
    if np.issubdtype(kind, np.integer):
        data[1, 1] = 2**53 + 1
    data[0, :] = 0
    data[:, -1] = 0
    rows, cols = np.nonzero(data)
    rows = np.append(rows, 0)
    cols = np.append(cols, 0)
    stored = sparse.coo_matrix((data[rows, cols], (rows, cols)), shape=data.shape)
    annotated = anndata.AnnData(stored.asformat(layout))
    source = directory / f"source.{storage}"
    if storage == "h5ad":
        annotated.write_h5ad(source)
    else:
        annotated.write_zarr(source)
    output = directory / "result.mtx"

    def run(command, args, block=None):
        mode = [] if block is None else ["--block-entries", str(block)]
        mode += ["--threads", "4" if block is None else "1"]
        result = subprocess.run(
            [binary, command, "--input", source, *args, *mode],
            check=False, capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"{kind}, {layout}, {storage}, {command}, block={block}: {result.stderr}")
        return result.stdout

    expected_sum = data.sum(axis=0)
    row_indices, col_indices = [6, 0, 3, 1, 3], [12, 1, 0, 3]
    selected = data[np.ix_(row_indices, col_indices)]
    groups = (np.arange(data.shape[0]) * 2) % 3
    grouped = np.stack([data[groups == label].sum(axis=0) for label in range(4)])
    group_file = directory / "groups.txt"
    np.savetxt(group_file, groups, fmt="%d")
    parse_number = float if np.issubdtype(kind, np.floating) else int
    for block in (None, 1, 4, 64):
        message = f"{kind}, {layout}, {storage}, block={block}"
        sums = run("sum", ["--axis", "columns"], block)
        np.testing.assert_array_equal(list(map(parse_number, sums.splitlines())), expected_sum, err_msg=message)
        run("select", [
            "--rows", ",".join(map(str, row_indices)),
            "--cols", ",".join(map(str, col_indices)),
            "--output", output,
        ], block)
        np.testing.assert_array_equal(mmread(output, spmatrix=True).toarray(), selected, err_msg=message)
        run("aggregate", ["--groups", group_file, "--group-count", "4", "--output", output], block)
        np.testing.assert_array_equal(mmread(output, spmatrix=True).toarray(), grouped, err_msg=message)
        if np.issubdtype(kind, np.floating):
            expected = np.zeros_like(data, dtype=np.float64)
            totals = data.sum(axis=1, dtype=np.float64, keepdims=True)
            np.divide(data, totals, out=expected, where=totals > 0)
            run("normalize", [
                "--input-state", "fractional-counts", "--target-sum", "9", "--output", output,
            ], block)
            np.testing.assert_allclose(mmread(output, spmatrix=True).toarray(), expected * 9, rtol=1e-12, atol=1e-13, err_msg=message)
    return 16 if np.issubdtype(kind, np.floating) else 12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve()
    checks = 0
    # The same seed yields the same input for each storage and layout.
    for kind in (np.int64, np.float32):
        for layout in ("csr", "csc"):
            for storage in ("h5ad", "zarr"):
                with tempfile.TemporaryDirectory() as directory:
                    checks += check_case(binary, Path(directory), np.random.default_rng(1701),
                                         kind, layout, storage)
    print(f"{checks} executions passed against NumPy {np.__version__} through AnnData {version('anndata')}")


if __name__ == "__main__":
    main()
