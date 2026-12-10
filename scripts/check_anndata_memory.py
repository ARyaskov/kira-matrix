"""Verify both transcoding directions on a file above the Linux address-space limit."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import anndata
import h5py
import numpy as np
import pandas as pd
import zarr

ROWS, COLS = 32_769, 1023
LIMIT = 192 * 1024 * 1024
BASE = 2**53 + 1


def payload(start, end):
    return BASE + np.arange(start * COLS, end * COLS, dtype=np.uint64).reshape(-1, COLS)


def build_source(path):
    adata = anndata.AnnData(
        obs=pd.DataFrame(index=[f"cell-{i}" for i in range(ROWS)]),
        var=pd.DataFrame(index=[f"gene-{i}" for i in range(COLS)]),
    )
    adata.write_h5ad(path)
    with h5py.File(path, "r+") as h5:
        if "X" in h5:
            del h5["X"]
        array = h5.create_dataset("X", shape=(ROWS, COLS), dtype="uint64", chunks=(64, COLS))
        array.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
        for start in range(0, ROWS, 64):
            end = min(start + 64, ROWS)
            array[start:end, :] = payload(start, end)
    assert path.stat().st_size > LIMIT


def bounded(binary, verb, source, target, *arguments):
    rss = target.with_suffix(".rss")
    result = subprocess.run(
        ["/usr/bin/time", "-f", "%M", "-o", rss, "prlimit", f"--as={LIMIT}", "--", binary, verb, "--input", source,
         "--output", target, "--block-entries", "65536", *arguments],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"{verb} failed under the memory limit: {result.stderr}")
    return int(rss.read_text(encoding="ascii"))


def compare(array):
    assert array.shape == (ROWS, COLS)
    assert array.dtype == np.dtype("uint64")
    for start in range(0, ROWS, 129):
        end = min(start + 129, ROWS)
        np.testing.assert_array_equal(array[start:end, :], payload(start, end))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve()
    with tempfile.TemporaryDirectory(prefix="kira-ann-memory-") as folder:
        folder = Path(folder)
        source, store, result = (folder / name for name in ("source.h5ad", "out.zarr", "roundtrip.h5ad"))
        build_source(source)
        forward_rss = bounded(binary, "convert", source, store)
        assert sum(item.stat().st_size for item in store.rglob("*") if item.is_file()) > LIMIT
        reverse_rss = bounded(binary, "convert", store, result)
        compare(zarr.open_group(store, mode="r")["X"])
        data = anndata.read_h5ad(result, backed="r")
        try:
            assert data.obs_names[-1] == f"cell-{ROWS - 1}"
            assert data.var_names[-1] == f"gene-{COLS - 1}"
            compare(data.X)
        finally:
            data.file.close()
        selected = folder / "selected.h5ad"
        slice_rss = bounded(
            binary, "slice", store, selected, "--rows", f"1:{ROWS}", "--cols", f"1:{COLS}",
            "--max-entries", str(ROWS * COLS),
        )
        data = anndata.read_h5ad(selected, backed="r")
        try:
            assert data.shape == (ROWS - 1, COLS - 1)
            assert data.obs_names[0] == "cell-1"
            assert data.var_names[0] == "gene-1"
            for start in range(0, ROWS - 1, 129):
                end = min(start + 129, ROWS - 1)
                np.testing.assert_array_equal(data.X[start:end, :], payload(start + 1, end + 1)[:, 1:])
        finally:
            data.file.close()
        assert selected.stat().st_size > LIMIT
        print(f"{source.stat().st_size:,} byte source, both directions and axis selection under {LIMIT // 2**20} MiB")
    print(f"Exact uint64 payload verified; peak RSS {forward_rss:,}, {reverse_rss:,}, and {slice_rss:,} KiB")


if __name__ == "__main__":
    main()
