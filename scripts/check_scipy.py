"""Compare public NPZ conversion against installed SciPy and NumPy."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import sparse
import scipy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()

    def invoke(*arguments):
        return subprocess.run([binary, *arguments], check=True, capture_output=True, text=True)

    count = 2**53 + 13
    values = np.array([count, 0, 6], dtype=np.uint64)
    matrix = sparse.coo_array((values, ([0, 1, 3], [1, 2, 0])), shape=(5, 4))
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        raw = directory / "repeated.npz"
        for pair in [(-1., 3.), (.5, .5), (float(2**53), 1.), (1., 2.)]:
            sparse.save_npz(raw, sparse.coo_matrix((pair, ([0, 0], [0, 0])), shape=(1, 1)))
            result = subprocess.run([binary, "sum", "--input", raw, "--input-state", "counts"],
                                    capture_output=True)
            assert result.returncode == 0 if pair[0] == 1 else result.returncode != 0, result

        compressible = directory / "compressed.npz"
        sparse.save_npz(compressible, sparse.csr_matrix(np.ones((1, 1000), dtype=np.uint32)))
        rejected = subprocess.run(
            [binary, "sum", "--input", compressible, "--max-npz-expansion-ratio", "1"],
            capture_output=True,
        )
        assert rejected.returncode and b"NPZ member expansion ratio" in rejected.stderr
        assert invoke("sum", "--input", compressible, "--max-npz-expansion-ratio", "4096").stdout == "1000\n"
        for source_format in ("csr", "csc", "coo"):
            for source_class in ("array", "matrix"):
                source = getattr(sparse, f"{source_format}_{source_class}")(matrix)
                for compressed in (False, True):
                    path = directory / "source.npz"
                    sparse.save_npz(path, source, compressed=compressed)
                    inspection = invoke("inspect", "--input", path).stdout
                    assert "nnz\t3\n" in inspection
                    assert "count_nonzero\t2\n" in inspection
                    for result_format in ("csr", "csc", "coo"):
                        output = directory / "output.npz"
                        invoke("convert", "--input", path, "--output", output, "--storage", result_format)
                        actual = sparse.load_npz(output)
                        assert actual.format == result_format
                        assert actual.dtype == source.dtype
                        assert actual.nnz == source.nnz
                        np.testing.assert_array_equal(actual.toarray(), source.toarray())

        # Cover non-native byte order without asking SciPy to normalize it first.
        for dtype in ("i1", "<i2", ">i2"):
            bounds = np.iinfo(dtype)
            signed = np.array([bounds.min, -1, bounds.max], dtype=dtype)
            np.savez(path, format=np.array(b"csr"), shape=np.array([1, 3]),
                     data=signed, indices=np.arange(3), indptr=np.array([0, 3]))
            invoke("convert", "--input", path, "--output", output)
            widened = sparse.load_npz(output)
            assert widened.dtype == np.int32
            np.testing.assert_array_equal(widened.toarray(), signed.reshape(1, 3))

        duplicate = sparse.coo_matrix(
            (np.array([count, 3, 0], dtype=np.uint64), ([0, 0, 1], [1, 1, 2])),
            shape=(3, 3),
        )
        sparse.save_npz(path, duplicate)
        invoke("convert", "--input", path, "--output", output)
        observed = sparse.load_npz(output)
        assert observed.nnz == 2
        assert int(observed[0, 1]) == count + 3
        rejected = subprocess.run(
            [binary, "validate", "--input", path], capture_output=True, text=True
        )
        assert rejected.returncode != 0
        assert "duplicate coordinate" in rejected.stderr

        floating = sparse.csc_array(
            (np.array([0.1, -0.25], dtype=np.float32), ([0, 2], [0, 4])),
            shape=(3, 5),
        )
        sparse.save_npz(path, floating)
        invoke("transpose", "--input", path, "--output", output)
        observed = sparse.load_npz(output)
        assert observed.dtype == floating.dtype
        np.testing.assert_array_equal(observed.toarray(), floating.T.toarray())

    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}: 36 format round trips, narrow signed values, duplicate handling and f32 transpose passed")


if __name__ == "__main__":
    main()
