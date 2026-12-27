"""Check AnnData resource limits against independently serialized matrices."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def check_resource_limits(binary, directory, suffix):
    left, right, output = [directory / (name + suffix) for name in ("left", "right", "out")]
    logical = np.arange(1, 257, dtype=np.int32).reshape(8, 32)
    names = [f"feature-{i}" for i in range(32)]
    lhs = ad.AnnData(sparse.csr_matrix(logical))
    rhs = ad.AnnData(sparse.csc_matrix((logical + 256)[:, ::-1]))
    lhs.var_names = names
    lhs.obs["sample"] = pd.Categorical(["left"] * 8, categories=["left", "right"])
    rhs.obs["sample"] = pd.Categorical(["right"] * 8, categories=["right", "left"])
    lhs.layers["counts"] = lhs.X * 2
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
    scratch = directory / "scratch"
    scratch.mkdir()
    quota_args = ["--temp-dir", scratch]
    # The 512 retained records alone occupy 12288 bytes. A budget that could
    # hold that file must still account for the run files alive during merge.
    limited_disk = subprocess.run(
        [*command, *quota_args, "--max-temp-bytes", "13000"], capture_output=True,
    )
    assert limited_disk.returncode and b"exceeds --max-temp-bytes" in limited_disk.stderr, limited_disk.stderr
    assert not output.exists() and not list(scratch.iterdir())
    metadata = subprocess.run([*command, *quota_args, "--max-metadata-bytes", "100"], capture_output=True)
    assert metadata.returncode and b"exceeds --max-metadata-bytes" in metadata.stderr, metadata.stderr
    assert not output.exists() and not list(scratch.iterdir())
    result = subprocess.run(
        [*command, *quota_args, "--max-memory-bytes", "65536", "--max-temp-bytes", "26000",
         "--max-metadata-bytes", "32768"],
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    checked = read(output)
    assert checked.X.nnz == 512 and list(checked.var_names) == names
    np.testing.assert_array_equal(checked.X.toarray(), np.concatenate([logical, logical + 256]))
    assert list(checked.obs["sample"]) == ["left"] * 8 + ["right"] * 8
    assert not list(scratch.iterdir())

    selected = directory / ("selected" + suffix)
    choose = [
        binary, "select", "--input", left, "--output", selected, "--rows", "6,4,2,0",
        "--cols", ",".join(map(str, range(31, -1, -1))), "--block-entries", "1", *quota_args,
    ]
    # Two sparse matrices must share one quota. One selection requires
    # 128 * 16 + 5 * 8 bytes, plus run files while sorting its rows.
    single_layer = subprocess.run([*choose, "--max-temp-bytes", "3000"], capture_output=True)
    assert single_layer.returncode and b"exceeds --max-temp-bytes" in single_layer.stderr, single_layer.stderr
    assert not selected.exists() and not list(scratch.iterdir())
    subprocess.run([*choose, "--max-temp-bytes", "5000"], check=True)
    sampled = read(selected)
    expected = logical[[6, 4, 2, 0], ::-1]
    np.testing.assert_array_equal(sampled.X.toarray(), expected)
    np.testing.assert_array_equal(sampled.layers["counts"].toarray(), 2 * expected)
    assert not list(scratch.iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--format", choices=["h5ad", "zarr"], required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check_resource_limits(args.binary, Path(directory), "." + args.format)


if __name__ == "__main__":
    main()
