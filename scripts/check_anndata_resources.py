"""Check AnnData resource limits against independently serialized matrices."""

import argparse
import io
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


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


def check_backed_execution(binary, directory, suffix):
    source, bad = [directory / (name + suffix) for name in ("checked", "bad")]
    values = np.arange(1, 129, dtype=np.int32).reshape(16, 8)
    invalid = values.copy()
    invalid[-1, -1] = -7
    for path, data in ((source, values), (bad, invalid)):
        annotated = ad.AnnData(sparse.csr_matrix(data))
        (annotated.write_h5ad if suffix == ".h5ad" else annotated.write_zarr)(path)
    panel = np.arange(1, 17, dtype=np.int32).reshape(8, 2)
    right = directory / "panel.txt"
    np.savetxt(right, panel.ravel(), fmt="%d")
    vector = directory / "vector.txt"
    np.savetxt(vector, panel[:, 0], fmt="%d")
    output = directory / "normalized.mtx"
    options = ["--input-state", "counts", "--block-entries", "3", "--parallel-min-work", "1"]

    def run(path, command, *args, threads):
        return subprocess.run(
            [binary, command, "--input", path, *options, "--threads", str(threads), *args],
            capture_output=True,
        )

    for command, args, expected in (
        ("sum", ["--axis", "rows"], values.sum(axis=1)),
        ("spmm", ["--right", right, "--right-columns", "2"], values @ panel),
    ):
        sequential = run(source, command, *args, threads=1)
        record = directory / f"{command}.json"
        parallel = run(source, command, *args, "--provenance", record, threads=4)
        assert sequential.returncode == parallel.returncode == 0, (sequential.stderr, parallel.stderr)
        assert sequential.stdout == parallel.stdout
        np.testing.assert_array_equal(np.loadtxt(io.BytesIO(parallel.stdout)), expected)
        workers = json.loads(record.read_text())["backed_workers"]
        assert 1 <= workers <= 4, workers
        print(f"{suffix} {command} used {workers} workers")

    for command, args in (
        ("sum", ["--axis", "rows"]),
        ("spmm", ["--right", right, "--right-columns", "2"]),
        ("stats", []),
        ("matvec", ["--vector", vector]),
        ("normalize", ["--output", output, "--target-sum", "100"]),
    ):
        rejected = run(bad, command, *args, threads=4)
        assert rejected.returncode and b"measurement" in rejected.stderr, rejected.stderr
        assert not rejected.stdout and not output.exists()
    normalized = run(source, "normalize", "--output", output, "--target-sum", "100", threads=4)
    assert normalized.returncode == 0, normalized.stderr
    np.testing.assert_allclose(
        mmread(output, spmatrix=True).toarray(),
        (values / values.sum(axis=1, keepdims=True)) * 100,
        rtol=1e-14,
    )


def check_documented_commands(binary, directory, suffix):
    values = np.arange(1, 49, dtype=np.int32).reshape(8, 6)
    data = ad.AnnData(sparse.csr_matrix(values))
    data.layers["counts"] = data.X * 2
    source = directory / ("experiment" + suffix)
    (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(source)
    documentation = Path(__file__).resolve().parents[1] / "docs" / "OUT_OF_CORE.md"
    commands = documentation.read_text().split("```sh\n", 1)[1].split("```", 1)[0].splitlines()
    checked = set()
    for line in commands:
        tool, operation, *args = shlex.split(line)
        assert tool == "kira-matrix"
        if Path(args[args.index("--input") + 1]).suffix != suffix:
            continue
        result = subprocess.run([binary, operation, *args], cwd=directory,
                                capture_output=True, check=True)
        checked.add(operation)
        if operation == "sum":
            assert int(result.stdout) == 2 * values.sum()
        elif operation == "slice":
            selected = sparse.load_npz(directory / "selected.npz")
            np.testing.assert_array_equal(selected.toarray(), values[2:5])
        elif operation == "transpose":
            transposed = mmread(directory / "transposed.mtx", spmatrix=True)
            np.testing.assert_array_equal(transposed.toarray(), values.T)
    assert checked == ({"sum"} if suffix == ".h5ad" else {"slice", "transpose"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda value: Path(value).resolve())
    parser.add_argument("--format", choices=["h5ad", "zarr"], required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check_resource_limits(args.binary, Path(directory), "." + args.format)
        check_backed_execution(args.binary, Path(directory), "." + args.format)
        check_documented_commands(args.binary, Path(directory), "." + args.format)


if __name__ == "__main__":
    main()
