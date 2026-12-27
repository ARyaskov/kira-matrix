"""Check AnnData resource limits against independently serialized matrices."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


def check_buffer_budget(binary, directory, suffix):
    left, right, output = [directory / (name + suffix) for name in ("left", "right", "out")]
    logical = np.arange(1, 257, dtype=np.int32).reshape(8, 32)
    names = [f"feature-{i}" for i in range(32)]
    lhs = ad.AnnData(sparse.csr_matrix(logical))
    rhs = ad.AnnData(sparse.csc_matrix((logical + 256)[:, ::-1]))
    lhs.var_names = names
    rhs.var_names = names[::-1]
    for path, data in ((left, lhs), (right, rhs)):
        (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)
    read = ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr
    command = [
        binary, "vstack", "--input", left, "--right", right, "--output", output,
        "--join", "outer", "--fill-policy", "zero", "--block-entries", "1", "--storage", "csc",
    ]
    insufficient = subprocess.run([*command, "--max-memory-bytes", "8192"], capture_output=True)
    assert insufficient.returncode and b"too small for fixed buffers" in insufficient.stderr
    assert not output.exists()
    capped = subprocess.run(
        [*command, "--max-memory-bytes", "65536", "--max-output-entries", "511"],
        capture_output=True,
    )
    assert capped.returncode and b"streamed concatenation entries" in capped.stderr, capped.stderr
    assert not output.exists()
    result = subprocess.run([*command, "--max-memory-bytes", "65536"], capture_output=True)
    assert result.returncode == 0, result.stderr
    checked = read(output)
    assert checked.X.nnz == 512 and list(checked.var_names) == names
    np.testing.assert_array_equal(checked.X.toarray(), np.concatenate([logical, logical + 256]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--format", choices=["h5ad", "zarr"], required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check_buffer_budget(args.binary, Path(directory), "." + args.format)


if __name__ == "__main__":
    main()
