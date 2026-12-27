"""Benchmark exact count-matrix operations in fresh processes on macOS and Linux."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import signal
import statistics
import stat
import subprocess
import sys
import tempfile
import threading
import time


SCIPY_WORKER = """
import sys
import numpy as np
from scipy.io import mmread, _fast_matrix_market
path, operation, panel, width, threads = sys.argv[1:]
_fast_matrix_market.PARALLELISM = int(threads)
matrix = mmread(path).tocsr()
if operation == "spmm":
    right = np.loadtxt(panel, dtype=np.int64, ndmin=1).reshape(matrix.shape[1], int(width))
    result = matrix @ right
elif operation == "total":
    result = matrix.sum()
else:
    result = matrix.sum(axis=1 if operation == "rows" else 0)
print("\\n".join(str(value) for value in np.asarray(result).ravel()))
"""

R_WORKER = """
args <- commandArgs(trailingOnly = TRUE)
if (args[1] == "bpcells") {
    mat <- BPCells::import_matrix_market(args[2], file.path(args[6], "matrix"),
        row_major = args[3] == "rows" || args[3] == "spmm", tmpdir = args[6])
} else {
    input <- if (endsWith(args[2], ".gz")) gzfile(args[2]) else args[2]
    mat <- methods::as(Matrix::readMM(input), "CsparseMatrix")
    if (inherits(input, "connection")) close(input)
}
result <- switch(args[3],
    spmm = as.vector(t(as.matrix(mat %*% matrix(
        scan(args[4], quiet = TRUE), ncol = as.integer(args[5]), byrow = TRUE)))),
    total = sum(Matrix::colSums(mat)),
    rows = Matrix::rowSums(mat),
    columns = Matrix::colSums(mat))
cat(sprintf("%.0f", result), sep = "\\n")
"""

SYNTHETIC_MODES = ("uniform", "zipf", "long-segment", "duplicates")
EXACT_F64_LIMIT = 1 << 53
SCRATCH_SAMPLE_SECONDS = 0.01


@dataclass
class Fixture:
    rows: int
    columns: int
    entries: int
    field: str
    order: str | None
    total: int
    result: list[int]


def nonnegative_integer(token):
    try:
        count = int(token)
    except ValueError:
        count = Decimal(token)
        if not count.is_finite() or count != count.to_integral_value():
            raise ValueError(f"expected an integer count, got {token!r}")
        count = int(count)
    if count < 0:
        raise ValueError(f"negative count {token!r}")
    return count


def generate(path, mode, rows, columns, width, seed):
    rng = random.Random(seed)
    entries = 0
    ranks = range(1, width + 1)
    cumulative = list(accumulate(rank ** -1.5 for rank in ranks)) if mode == "zipf" else []
    body = path.with_suffix(".entries")
    with body.open("w", encoding="ascii") as output:
        for row in range(1, rows + 1):
            if mode == "long-segment" and row == 1:
                indices = range(1, columns + 1)
            elif mode == "zipf":
                count = rng.choices(ranks, cum_weights=cumulative)[0]
                indices = sorted(rng.sample(range(1, columns + 1), count))
            else:
                indices = sorted(rng.sample(range(1, columns + 1), width))
            for col in indices:
                output.write(f"{row} {col} {rng.randrange(1, 18)}\n")
                entries += 1
                if mode == "duplicates" and (row + col) % 3 == 0:
                    output.write(f"{row} {col} 3\n")
                    entries += 1
    with path.open("wb") as output, body.open("rb") as source:
        output.write(f"%%MatrixMarket matrix coordinate integer general\n{rows} {columns} {entries}\n".encode("ascii"))
        shutil.copyfileobj(source, output)
    body.unlink()


def panel_row(column, width):
    return [(column + 3 * (j + 1)) % 5 for j in range(width)]


def inspect_input(path, operation, width):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as source:
        banner = source.readline().lower().split()
        if (len(banner) != 5 or banner[:3] != ["%%matrixmarket", "matrix", "coordinate"]
                or banner[3] not in ("integer", "real") or banner[4] != "general"):
            raise ValueError("benchmark requires a general integer or integral real coordinate matrix")
        field = banner[3]
        records = (line for line in source if line.strip() and not line.lstrip().startswith("%"))
        rows, columns, entries = map(int, next(records).split())
        if min(rows, columns) < 1 or entries < 0:
            raise ValueError("invalid benchmark matrix dimensions")
        result_length = {"total": 1, "rows": rows, "columns": columns, "spmm": rows * width}
        result = [0] * result_length.get(operation, 0)
        coordinates = {}
        right = [panel_row(col, width) for col in range(columns)] if operation == "spmm" else []
        previous = (0, 0)
        csr_order = csc_order = True
        observed = total = 0
        for line in records:
            row_str, col_str, value = line.split()
            row, col = int(row_str), int(col_str)
            if not 1 <= row <= rows or not 1 <= col <= columns:
                raise ValueError("coordinate outside matrix")
            csr_order &= (row, col) > previous
            csc_order &= (col, row) > previous[::-1]
            previous = (row, col)
            count = int(value) if field == "integer" else nonnegative_integer(value)
            if count < 0:
                raise ValueError(f"negative count {value!r}")
            total += count
            observed += 1
            if operation == "canonicalize":
                key = (row, col)
                coordinates[key] = coordinates.get(key, 0) + count
            elif operation == "rows":
                result[row - 1] += count
            elif operation == "columns":
                result[col - 1] += count
            elif operation == "spmm":
                offset = (row - 1) * width
                for j, factor in enumerate(right[col - 1]):
                    result[offset + j] += count * factor
        if observed != entries:
            raise ValueError(f"header declares {entries} records, found {observed}")
        if operation == "total":
            result[0] = total
        elif operation == "canonicalize":
            result = [rows, columns, len(coordinates)]
            for (row, col), count in sorted(coordinates.items()):
                result.extend((row, col, count))
        if (field == "real" or operation == "spmm") and max(total, max(result)) > EXACT_F64_LIMIT:
            raise ValueError("this workload exceeds the exact integer domain of f64")
        order = "csr" if csr_order else "csc" if csc_order else None
        return Fixture(rows, columns, entries, field, order, total, result)


def verify_output(output, reference):
    observed = output.split()
    if len(observed) != len(reference):
        raise ValueError(f"expected {len(reference)} output values, got {len(observed)}")
    for position, (actual, expected) in enumerate(zip(observed, reference), 1):
        if nonnegative_integer(actual) != expected:
            raise ValueError(f"output position {position} got {actual} instead of {expected}")
    return 0


def scratch_bytes(path):
    size = 0
    for file in path.rglob("*"):
        try:
            attributes = file.lstat()
        except FileNotFoundError:
            # A sort can remove a run while the sampler lists the directory.
            continue
        if stat.S_ISREG(attributes.st_mode):
            size += attributes.st_size
    return size


def timed_child(metrics, scratch, command):
    import resource

    scratch = Path(scratch)
    stopped = threading.Event()
    peak_scratch = 0

    def sample():
        nonlocal peak_scratch
        while not stopped.wait(SCRATCH_SAMPLE_SECONDS):
            peak_scratch = max(peak_scratch, scratch_bytes(scratch))

    peak_scratch = scratch_bytes(scratch)
    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        start = time.perf_counter_ns()
        child = subprocess.run(command, check=False)
        elapsed_ns = time.perf_counter_ns() - start
    finally:
        stopped.set()
        sampler.join()
    peak_scratch = max(peak_scratch, scratch_bytes(scratch))
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    Path(metrics).write_text(json.dumps({
        "wall_seconds": elapsed_ns / 1e9,
        "sampled_peak_scratch_bytes": peak_scratch,
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
    }), encoding="ascii")
    return child.returncode


def run_trial(command, metrics, env, timeout, result, scratch=None, canonical_output=None):
    scratch = metrics.parent if scratch is None else scratch
    with subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--measure", str(metrics), str(scratch), *map(str, command)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"command failed with status {process.returncode}: {stderr.strip()}")
    if canonical_output is not None:
        with canonical_output.open(encoding="ascii") as source:
            banner = source.readline().strip().lower().split()
            if (len(banner) != 5 or banner[:3] != ["%%matrixmarket", "matrix", "coordinate"]
                    or banner[3] not in ("integer", "real") or banner[4] != "general"):
                raise ValueError("expected canonical general Matrix Market output")
            stdout = source.read()
    error = verify_output(stdout, result)
    return {"max_absolute_error": error, **json.loads(metrics.read_text(encoding="ascii"))}


def summarize(samples, entries):
    times = sorted(sample["wall_seconds"] for sample in samples)
    rss = sorted(sample["peak_rss_bytes"] for sample in samples)
    median = statistics.median(times)
    return {
        "samples": samples,
        "median_wall_seconds": median,
        "mad_wall_seconds": statistics.median(abs(value - median) for value in times),
        "p95_wall_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "median_peak_rss_bytes": statistics.median(rss),
        "max_peak_rss_bytes": rss[-1],
        "max_sampled_scratch_bytes": max(sample["sampled_peak_scratch_bytes"] for sample in samples),
        "max_absolute_error": max(sample["max_absolute_error"] for sample in samples),
        "stored_entries_per_second": entries / median,
    }


def thread_environment(threads):
    return dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        VECLIB_MAXIMUM_THREADS=str(threads),
        BLIS_NUM_THREADS=str(threads),
    )


def host_profile():
    cpu = platform.processor()
    if sys.platform == "linux":
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        cpu = next((line.split(":", 1)[1].strip() for line in info.splitlines()
                    if line.startswith(("model name", "Hardware"))), cpu)
    elif sys.platform == "darwin":
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, check=False)
        if result.returncode == 0:
            cpu = result.stdout.strip()
    return {
        "os": platform.system(),
        "architecture": platform.machine(),
        "cpu_model": cpu,
        "logical_cpus": os.cpu_count(),
        "available_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "runner_image": os.environ.get("ImageOS"),
    }


def implementation_versions(compare):
    versions = {}
    if "scipy" in compare:
        result = subprocess.check_output(
            [sys.executable, "-c", "import scipy; print(scipy.__version__)"], text=True,
        )
        versions["scipy"] = result.strip()
    for name, package in (("r-matrix", "Matrix"), ("bpcells", "BPCells")):
        if name in compare:
            result = subprocess.check_output([
                "Rscript", "--vanilla", "-e",
                f'cat(as.character(packageVersion("{package}")), R.version.string, sep = " / ")',
            ], text=True)
            versions[name] = result.strip()
    return versions


def commands(args, path, fixture, panel, scratch, canonical_output, threads):
    if args.operation == "canonicalize":
        yield "kira-external", [
            args.binary, "canonicalize", "--input", path, "--output", canonical_output,
            "--external", "--storage", "csr", "--temp-dir", scratch,
            "--run-entries", str(args.run_entries), "--merge-fan-in", "8",
            "--max-segments", str(max(fixture.rows, fixture.columns)),
        ]
        return
    if args.operation == "spmm":
        output_entries = max(fixture.rows, fixture.columns) * args.right_columns
        operation = ["spmm", "--right", panel, "--right-columns", str(args.right_columns)]
    else:
        output_entries = 0
        operation = ["sum"]
        if args.operation != "total":
            operation.extend(("--axis", args.operation))
    common = [
        args.binary, *operation, "--input-format", "matrix-market", "--input", path,
        "--max-entries", str(max(fixture.entries, output_entries, 1)),
        "--max-segments", str(max(fixture.rows, fixture.columns)),
    ]
    if threads > 1:
        common.extend(("--threads", str(threads)))
    yield "kira-eager", common
    if threads == 1 and args.operation == "total" and fixture.order:
        yield "kira-streaming", [*common, "--stream-order", fixture.order]
    for name in args.compare:
        if name == "scipy":
            if max(fixture.total, max(fixture.result)) > (1 << 63) - 1:
                raise ValueError("SciPy integer accumulation exceeds the exact int64 domain")
            yield name, [sys.executable, "-c", SCIPY_WORKER, path, args.operation, panel, args.right_columns, threads]
        else:
            if max(fixture.total, max(fixture.result)) > EXACT_F64_LIMIT:
                raise ValueError(f"{name} comparison exceeds the exact integer domain of f64")
            yield name, ["Rscript", "--vanilla", "-e", R_WORKER,
                         name, path, args.operation, panel, args.right_columns, scratch]


def benchmark(args, path, fixture, directory):
    panel = directory / "panel.txt"
    if args.operation == "spmm":
        with panel.open("w", encoding="ascii") as output:
            for column in range(fixture.columns):
                for value in panel_row(column, args.right_columns):
                    output.write(f"{value}\n")
    reports = []
    for threads in dict.fromkeys(args.threads):
        env = thread_environment(threads)
        trial_dir = directory / "trial"
        trial_out = directory / "result.mtx"
        methods = list(commands(args, path, fixture, panel, trial_dir, trial_out, threads))
        samples = {name: [] for name, _ in methods}
        for repetition in range(args.warmups + args.repetitions):
            rotation = repetition % len(methods)
            for name, command in methods[rotation:] + methods[:rotation]:
                with tempfile.TemporaryDirectory(dir=directory) as temp:
                    workspace = Path(temp)
                    scratch = workspace / "scratch"
                    scratch.mkdir()
                    canonical = workspace / "result.mtx" if args.operation == "canonicalize" else None
                    actual = [scratch if part == trial_dir else canonical if part == trial_out else part
                              for part in command]
                    try:
                        sample = run_trial(actual, workspace / "metrics.json", env, args.timeout,
                                           fixture.result, scratch, canonical)
                    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                        raise RuntimeError(f"{path.name}, {name}, threads={threads}, trial={repetition + 1}: {exc}") from exc
                if repetition >= args.warmups:
                    samples[name].append(sample)
        for name in samples:
            reports.append({
                "implementation": name,
                "requested_threads": threads,
                **summarize(samples[name], fixture.entries),
            })
    return reports


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == "--measure":
        return timed_child(sys.argv[2], sys.argv[3], sys.argv[4:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--input", action="append", type=Path, default=[], help="general .mtx or .mtx.gz")
    parser.add_argument("--synthetic", action="append", choices=SYNTHETIC_MODES, default=[])
    parser.add_argument("--rows", type=positive_int, default=10_000)
    parser.add_argument("--columns", type=positive_int, default=100_000)
    parser.add_argument("--width", type=positive_int, default=8)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--axis", dest="operation", choices=("total", "rows", "columns", "spmm", "canonicalize"), default="total")
    parser.add_argument("--run-entries", type=positive_int, default=65536, help="records per external sort run")
    parser.add_argument("--right-columns", type=positive_int, default=8)
    parser.add_argument("--repetitions", type=positive_int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--threads", action="append", type=positive_int)
    parser.add_argument("--compare", action="append", choices=("scipy", "r-matrix", "bpcells"), default=[])
    parser.add_argument("--timeout", type=positive_int, default=900, help="seconds per trial")
    parser.add_argument("--output", type=Path, help="write the JSON report to this path")
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("peak process RSS is supported on macOS and Linux")
    if args.warmups < 0 or args.width > args.columns:
        parser.error("warmups must be nonnegative and width must fit the columns")
    args.binary = args.binary.resolve()
    args.threads = args.threads or [1]
    args.compare = list(dict.fromkeys(args.compare))
    if max(args.threads) > 1 and args.operation not in ("rows", "columns", "spmm"):
        parser.error("KIRA parallel benchmarking requires --axis rows, columns or spmm")
    if args.operation == "canonicalize" and args.compare:
        parser.error("external canonicalization uses the independent Python oracle")
    sources = [(path.resolve(), None) for path in args.input]
    modes = args.synthetic or (SYNTHETIC_MODES if not sources else [])
    with args.binary.open("rb") as binary:
        binary_hash = hashlib.file_digest(binary, "sha256").hexdigest()
    report = {
        "schema": 2,
        "host": platform.platform(),
        "host_profile": host_profile(),
        "build_profile": os.environ.get("KIRA_BENCH_BUILD_PROFILE"),
        "scratch_sample_seconds": SCRATCH_SAMPLE_SECONDS,
        "external_sort_run_entries": args.run_entries if args.operation == "canonicalize" else None,
        "host_cpu_count": os.cpu_count(),
        "binary_sha256": binary_hash,
        "comparison_versions": implementation_versions(args.compare),
        "operation": args.operation,
        "right_columns": args.right_columns if args.operation == "spmm" else None,
        "repetitions": args.repetitions,
        "warmups": args.warmups,
        "datasets": [],
    }
    with tempfile.TemporaryDirectory(prefix="kira-benchmark-") as temp:
        directory = Path(temp)
        for mode in dict.fromkeys(modes):
            matrix = directory / f"{mode}.mtx"
            generate(matrix, mode, args.rows, args.columns, args.width, args.seed)
            sources.append((matrix, {"kind": mode, "seed": args.seed, "width": args.width}))
        for index, (path, synthetic) in enumerate(sources):
            benchmark_input = path
            if path.suffix == ".gz":
                benchmark_input = directory / f"decoded-{index}.mtx"
                with gzip.open(path, "rb") as compressed, benchmark_input.open("wb") as decoded:
                    shutil.copyfileobj(compressed, decoded)
            fixture = inspect_input(benchmark_input, args.operation, args.right_columns)
            with benchmark_input.open("rb") as source:
                data_hash = hashlib.file_digest(source, "sha256").hexdigest()
            report["datasets"].append({
                "matrix_sha256": data_hash,
                "input": str(path) if synthetic is None else path.name,
                "synthetic": synthetic,
                "input_bytes": path.stat().st_size,
                "timed_input_bytes": benchmark_input.stat().st_size,
                "decoded_before_timing": benchmark_input != path,
                "shape": [fixture.rows, fixture.columns],
                "entries": fixture.entries,
                "field": fixture.field,
                "streaming_order": fixture.order,
                "exact_total": fixture.total,
                "verified_values_per_trial": len(fixture.result),
                "measurements": benchmark(args, benchmark_input, fixture, directory),
            })
    output = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        sys.stdout.write(output)
    else:
        args.output.write_text(output, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
