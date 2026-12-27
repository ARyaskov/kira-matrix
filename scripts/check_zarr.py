"""Validate Zarr v2 and v3 sparse interchange against AnnData and Python Zarr."""

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile

import anndata
from scipy import sparse
import zarr

from check_anndata import assert_backed, assert_copied_slot, assert_metadata, assert_value, fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve()

    def invoke(*arguments):
        result = subprocess.run([binary, *arguments], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Command {arguments!r} failed: {result.stderr}")
        return result.stdout

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        for zarr_format in (2, 3):
            source = directory / f"source-{zarr_format}.zarr"
            clone = directory / f"clone-{zarr_format}.zarr"
            rewritten = directory / f"rewritten-{zarr_format}.zarr"
            changed = directory / f"changed-{zarr_format}.zarr"
            output = directory / "matrix.npz"
            with zarr.config.set({"default_zarr_format": zarr_format}):
                fixture().write_zarr(source, consolidate_metadata=True)
            expected = anndata.read_zarr(source)
            assert_backed(invoke, source, expected, directory)

            assert invoke("layers", "--input", source) == "counts\n"
            assert invoke("obs", "--input", source).splitlines() == ['"cell-A"', '"cell-B"']
            assert '"raw-d"' in invoke("var", "--input", source, "--layer", "raw/X")
            for slot, matrix in (("X", expected.X), ("counts", expected.layers["counts"]), ("raw/X", expected.raw.X)):
                assert invoke("shape", "--input", source, "--layer", slot) == f"{matrix.shape[0]}\t{matrix.shape[1]}\n"
                invoke("select-layer", "--input", source, "--layer", slot, "--output", output)
                assert_value(sparse.load_npz(output), matrix)

            invoke("convert", "--input", source, "--output", clone)
            for entry in source.rglob("*"):
                if entry.is_file():
                    assert entry.read_bytes() == (clone / entry.relative_to(source)).read_bytes()
            invoke("convert", "--input", source, "--output", rewritten, "--storage", "csc")
            updated = anndata.read_zarr(rewritten)
            assert sparse.isspmatrix_csc(updated.X)
            assert_value(updated.X, expected.X)
            assert_value(updated.layers, expected.layers)
            assert_metadata(updated, expected)

            invoke("eliminate-zeros", "--input", source, "--output", changed, "--output-layer", "nonzero")
            updated = anndata.read_zarr(changed)
            assert_copied_slot(updated, expected)
            assert_value(updated.X, expected.X)
            assert_value(updated.layers["counts"], expected.layers["counts"])
            nonzero = expected.X.copy()
            nonzero.eliminate_zeros()
            assert_value(updated.layers["nonzero"], nonzero)
            conflict = subprocess.run(
                [binary, "convert", "--input", source, "--output", clone],
                capture_output=True, text=True,
            )
            assert conflict.returncode != 0 and "destination already exists" in conflict.stderr

    print(f"AnnData {version('anndata')}, Zarr {version('zarr')}: v2/v3 typed sparse slots, backed operations and metadata-preserving writes passed")


if __name__ == "__main__":
    main()
