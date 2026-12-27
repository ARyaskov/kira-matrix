"""Compare exact reductions through eager and backed H5AD CLI paths."""

from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
from scipy import sparse
import numpy as np


def compare(binary, directory):
    vector = directory / "signed.txt"
    vector.write_text("-1\n2\n", encoding="ascii")
    for layout in ["csr", "csc"]:
        path = directory / f"integer-{layout}.h5ad"
        with h5py.File(path, "w") as target:
            x = target.create_group("X")
            x.attrs.update({"encoding-type": f"{layout}_matrix", "encoding-version": "0.1.0",
                            "shape": np.array([1, 2], dtype=np.int64)})
            x.create_dataset("indptr", data=np.array([0, 2] if layout == "csr" else [0, 1, 2],
                                                    dtype=np.int64))
            x.create_dataset("data", data=np.array([2**64 - 1, 1], dtype=np.uint64))
            x.create_dataset("indices", data=np.array([0, 1] if layout == "csr" else [0, 0],
                                                     dtype=np.int32))
        for options in [[], ["--block-entries", "1"]]:
            for command, arguments, expected in [
                ("sum", [], [2**64]),
                ("sum", ["--axis", "rows"], [2**64]),
                ("sum", ["--axis", "columns"], [2**64 - 1, 1]),
                ("matvec", ["--vector", vector], [-(2**64 - 1) + 2]),
            ]:
                run = subprocess.run([binary, command, "--input", path, *options, *arguments],
                                     capture_output=True, text=True, check=True)
                assert list(map(int, run.stdout.splitlines())) == expected, run.stdout


def compare_cancellation(binary, directory):
    vector = directory / "real.txt"
    vector.write_text("1\n1\n1\n", encoding="ascii")
    for factory in [sparse.csr_matrix, sparse.csc_matrix]:
        matrix = factory([[1e16, 1, -1e16], [1, 0, 0]])
        path = directory / f"real-{matrix.format}.h5ad"
        with h5py.File(path, "w") as target:
            x = target.create_group("X")
            x.attrs.update({"encoding-type": f"{matrix.format}_matrix", "encoding-version": "0.1.0",
                            "shape": np.array(matrix.shape, dtype=np.int64)})
            x.create_dataset("indptr", data=matrix.indptr)
            x.create_dataset("data", data=matrix.data)
            x.create_dataset("indices", data=matrix.indices)
        for options in [[], ["--block-entries", "1"], ["--block-entries", "3"]]:
            for command, arguments, expected in [
                ("sum", [], [2.0]),
                ("sum", ["--axis", "rows"], [1.0, 1.0]),
                ("matvec", ["--vector", vector], [1.0, 1.0]),
            ]:
                run = subprocess.run([binary, command, "--input", path, *options, *arguments],
                                     capture_output=True, text=True, check=True)
                assert list(map(float, run.stdout.splitlines())) == expected, run.stdout


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        binary = Path(sys.argv[1]).resolve()
        compare(binary, Path(scratch))
        compare_cancellation(binary, Path(scratch))
