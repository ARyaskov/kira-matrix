"""Verify backed admission and output budgets without constructing a large dense matrix."""
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np


def verify(directory):
    path = directory / "large.h5ad"
    size = 3163
    records = size * size
    assert records > 10_000_000
    with h5py.File(path, "w") as h:
        x = h.create_group("X")
        x.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0",
                        "shape": np.array([size, size], dtype=np.int64)})
        x.create_dataset("indptr", data=np.arange(size + 1, dtype=np.int64) * size)
        x.create_dataset("data", shape=(records,), dtype="u1", fillvalue=1)
        ix = x.create_dataset("indices", shape=(records,), dtype="i4", compression="gzip")
        for start in range(0, size, 64):
            stop = min(size, start + 64)
            ix[start * size:stop * size] = np.tile(np.arange(size, dtype=np.int32), stop - start)

    def run(op, *args, fail=False):
        result = subprocess.run([sys.argv[1], op, "--input", path, "--max-entries", "1",
                                 "--block-entries", "65536", *args], capture_output=True)
        assert (result.returncode != 0) == fail, result.stderr
        return result.stdout

    assert int(run("sum")) == records
    run("sum", "--max-input-entries", str(records - 1), fail=True)
    out = directory / "result.mtx"
    run("slice", "--rows", "0:1", "--cols", "0:2", "--output", out, fail=True)
    assert not out.exists()
    run("slice", "--rows", "0:1", "--cols", "0:1", "--output", out)
    assert out.read_text().strip().endswith("1 1 1")
    print("verified", records, "streamed entries under a one-entry materialization cap")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
