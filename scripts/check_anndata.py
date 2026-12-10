"""Build an independent AnnData fixture and compare Rust-selected sparse slots."""

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile

import anndata
import numpy as np
import pandas as pd
from scipy import sparse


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
        primary = sparse.csr_matrix(
            (np.array([0.0, 1.5], dtype=np.float32), ([0, 1], [1, 2])),
            shape=(2, 3),
        )
        counts = sparse.csc_matrix(
            (np.array([2**53 + 1, 2**63 + 5], dtype=np.uint64), ([0, 1], [0, 2])),
            shape=(2, 3),
        )
        obs = pd.DataFrame({"sample": ["one", "two"]}, index=["cell-A", "cell-B"])
        var = pd.DataFrame(index=["feature-a", "feature-b", "feature-c"])
        adata = anndata.AnnData(primary, obs=obs, var=var)
        adata.layers["counts"] = counts
        raw = anndata.AnnData(
            sparse.csr_matrix([[1, 0, 0, 3], [0, 2, 0, 0]], dtype=np.int64),
            obs=obs,
            var=pd.DataFrame(index=["raw-a", "raw-b", "raw-c", "raw-d"]),
        )
        adata.raw = raw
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

    print(f"AnnData {version('anndata')}: sparse X, independent counts, raw/X, axis labels and dtype passed")


if __name__ == "__main__":
    main()
