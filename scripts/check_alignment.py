"""Test annotation-aware joins using independently written sparse AnnData inputs."""
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.io import mmread


def exercise(directory, suffix):
    left, right = (directory / (name + suffix) for name in ("left", "right"))
    out = directory / "out.mtx"

    def store(path, names, values):
        data = ad.AnnData(sparse.csr_matrix([values], dtype=np.int32))
        data.var_names = names
        data.layers["counts"] = data.X * 2
        (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)

    def join(*flags, fail=False):
        before = out.read_bytes() if out.exists() else None
        result = subprocess.run([sys.argv[1], "vstack", "--input", left, "--right", right,
                                 "--output", out, *flags], capture_output=True)
        assert (result.returncode != 0) == fail, (flags, result.stderr)
        if fail:
            assert (out.read_bytes() if out.exists() else None) == before
        else:
            return mmread(out, spmatrix=True).toarray()

    store(left, ["a", "b", "d"], [1, 2, 3])
    store(right, ["b", "c", "a"], [4, 5, 6])
    join(fail=True)
    np.testing.assert_array_equal(join("--join", "inner", "--block-entries", "1"), [[1, 2], [6, 4]])
    np.testing.assert_array_equal(join("--join", "outer"), [[1, 2, 3, 0], [6, 4, 0, 5]])
    np.testing.assert_array_equal(join("--join", "positional"), [[1, 2, 3], [4, 5, 6]])
    join("--join", "outer", "--right-layer", "counts", fail=True)
    join("--join", "inner", "--left-state", "counts", "--right-state", "normalized", fail=True)
    np.testing.assert_array_equal(join("--join", "inner", "--layer", "counts"), [[2, 4], [12, 8]])
    np.testing.assert_array_equal(join("--join", "inner", "--right-layer", "counts",
                                       "--left-state", "counts", "--right-state", "counts"),
                                  [[1, 2], [12, 8]])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for suffix in (".h5ad", ".zarr"):
            exercise(Path(tmp), suffix)
            print(suffix, "ordered, intersected, union and positional joins passed")
