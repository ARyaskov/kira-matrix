"""Measure and verify eager and streaming Matrix Market sums on Linux."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--records", type=int, default=1_000_000)
    parser.add_argument("--scipy", action="store_true")
    args = parser.parse_args()
    if args.records <= 0:
        parser.error("--records must be positive")
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        matrix = directory / "source.mtx"
        expected = 0
        with matrix.open("w", encoding="ascii", newline="\n") as output:
            output.write(
                f"%%MatrixMarket matrix coordinate integer general\n"
                f"{args.records} 64 {args.records}\n"
            )
            for row in range(args.records):
                value = row % 17 + 1
                expected += value
                output.write(f"{row + 1} {row % 64 + 1} {value}\n")
        print(f"rows\t{args.records}\ncolumns\t64\nentries\t{args.records}")
        print(f"input_bytes\t{matrix.stat().st_size}\nsum\t{expected}")
        print("mode\twall_seconds\tpeak_rss_kib")

        def run(name, command):
            evidence = directory / f"{name}.txt"
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            result = subprocess.run(
                ["/usr/bin/time", "-f", "%e\t%M", "-o", evidence, *command],
                check=True,
                text=True,
                capture_output=True,
                env=env,
            )
            if int(result.stdout) != expected:
                raise RuntimeError(f"{name} returned {result.stdout!r}, expected {expected}")
            print(f"{name}\t{evidence.read_text().strip()}")

        common = [binary, "sum", "--input", matrix, "--max-entries", str(args.records),
                  "--max-segments", str(args.records)]
        run("kira-eager", common)
        run("kira-streaming", [*common, "--stream-order", "csr"])
        if args.scipy:
            oracle = (
                "import scipy.io; import scipy.io._fast_matrix_market as market; import sys; "
                "market.PARALLELISM = 1; print(int(scipy.io.mmread(sys.argv[1]).tocsr().sum()))"
            )
            run("scipy", [sys.executable, "-c", oracle, matrix])


if __name__ == "__main__":
    main()
