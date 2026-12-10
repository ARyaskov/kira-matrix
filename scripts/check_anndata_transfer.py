"""Verify native whole-dataset transfer and annotated selection with AnnData."""

import argparse
from decimal import Decimal
import json
from collections.abc import Mapping
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile
import warnings

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import zarr

from check_anndata import assert_value, fixture


SAMPLES = "cells-\u03b1-\u6771\u4eac"
LARGE_ID = 2**63 + 101


def annotated_fixture(compat):
    data = fixture()
    modern = compat == "0.14"
    if modern:
        data.X = np.array([[1.5, 0, np.nan], [-2, 4, 0.125]], dtype=np.float32)
    nullable_name = "note/code" if modern else "note"
    data.obs[nullable_name] = pd.array(["receptor-\u03b1", None], dtype="string")
    data.var["alias"] = pd.array(["a", "\u03b1", None], dtype="string")
    data.layers["dense"] = np.arange(6, dtype=np.int16).reshape(2, 3)
    data.layers["binary"] = sparse.csr_matrix(
        (np.array([True, False, True]), ([0, 0, 1], [0, 2, 1])), shape=(2, 3)
    )
    data.obsm["tensor"] = np.arange(12, dtype=np.int8).reshape(2, 2, 3)
    data.obsp["directed"] = np.array([[1, 3], [7, 9]], dtype=np.uint16)
    data.uns["sample_colors"] = np.array(["#112233", "#abcd21"])
    data.uns["records"] = np.array(
        [(7, 1.25, "\u03b1", True), (-2, -0.0625, "\u6771\u4eac", False),
         (0, -0.0, "", True), (41, 0.0, "third", False)],
        dtype=[("group", "i2"), ("score", "f4"), ("label", "U5"), ("active", "?")],
    )
    data.uns["nested"].update({
        "description": SAMPLES,
        "wide_id": np.uint64(LARGE_ID),
        "empty": np.empty((2, 0, 3), dtype=np.int8),
        "label/key" if modern else "label": np.array(["\u03b4", "\u6771\u4eac", ""], dtype=object),
        "optional": None,
    })
    return data


def read(path):
    if path.suffix == ".h5ad":
        return anndata.read_h5ad(path)
    return anndata.read_zarr(path)


def assert_uns(actual, expected):
    if isinstance(expected, Mapping):
        assert set(actual) == set(expected)
        for key, value in expected.items():
            assert_uns(actual[key], value)
    elif isinstance(expected, np.ndarray) and expected.dtype.fields is not None:
        assert actual.shape == expected.shape
        assert actual.dtype.names == expected.dtype.names
        for name in expected.dtype.names:
            assert_uns(actual[name], expected[name])
    elif isinstance(expected, np.ndarray) and expected.dtype.kind in {"O", "T", "U"}:
        # AnnData returns object strings from H5AD and native strings from Zarr.
        assert actual.dtype.kind in {"O", "T", "U"}
        np.testing.assert_array_equal(actual.astype(object), expected.astype(object))
    else:
        assert_value(actual, expected)


def assert_aligned_value(actual, expected):
    if isinstance(expected, pd.DataFrame) and len(expected.index) == 0:
        # AnnData's H5AD and Zarr readers infer an object index from empty
        # serialized strings. The index name and every column dtype still agree.
        pd.testing.assert_frame_equal(actual, expected, check_index_type=False)
    elif isinstance(expected, Mapping):
        assert set(actual) == set(expected)
        for key, value in expected.items():
            assert_aligned_value(actual[key], value)
    else:
        assert_value(actual, expected)


def assert_dataset(path, expected):
    observed = read(path)
    assert observed.shape == expected.shape
    assert_value(observed.X, expected.X)
    assert sparse.isspmatrix_csr(observed.X) == sparse.isspmatrix_csr(expected.X)
    observed_raw = observed.raw
    if observed_raw is None and expected.n_obs == 0 and path.suffix == ".zarr":
        # AnnData 0.14's legacy raw check tests truthiness and drops its own
        # zero-observation raw object in read_zarr. Verify the stored group.
        observed_raw = anndata.io.read_elem(zarr.open_group(path, mode="r")["raw"])
    assert observed_raw is not None
    assert list(observed_raw.var_names) == list(expected.raw.var_names)
    assert_value(observed.layers, expected.layers)
    assert sparse.isspmatrix_csc(observed.layers["counts"])
    assert sparse.isspmatrix_csr(observed.layers["binary"])
    for name in ("obs", "var", "obsm", "varm", "obsp", "varp"):
        assert_aligned_value(getattr(observed, name), getattr(expected, name))
    for name in ("X", "var", "varm"):
        assert_value(getattr(observed_raw, name), getattr(expected.raw, name))
    assert_uns(observed.uns, expected.uns)
    assert np.asarray(observed.uns["nested"]["wide_id"]).dtype == np.dtype(np.uint64)


def add_attrs(path):
    if path.suffix == ".h5ad":
        with h5py.File(path, "r+") as store:
            store.attrs["catalog-label"] = SAMPLES
            store.attrs["catalog-id"] = np.uint64(LARGE_ID)
            store["X"].attrs["matrix-info"] = "external metadata"
            store["obs"].attrs["display-order"] = np.array([2, 1], dtype=np.int16)
    else:
        store = zarr.open_group(path, mode="r+", use_consolidated=False)
        store.attrs.update({"catalog-label": SAMPLES, "catalog-id": LARGE_ID})
        store["X"].attrs["matrix-info"] = "external metadata"
        store["obs"].attrs["display-order"] = [2, 1]
        zarr.consolidate_metadata(path)


def assert_attrs(path):
    def check(store):
        assert store.attrs["catalog-label"] == SAMPLES
        assert store.attrs["catalog-id"] == LARGE_ID
        assert store["X"].attrs["matrix-info"] == "external metadata"
        assert list(store["obs"].attrs["display-order"]) == [2, 1]

    if path.suffix == ".h5ad":
        with h5py.File(path, "r") as store:
            check(store)
    else:
        check(zarr.open_group(path, mode="r"))


def snapshot(path):
    if path.is_file():
        return sha256(path.read_bytes()).digest()
    return {
        item.relative_to(path): sha256(item.read_bytes()).digest()
        for item in path.rglob("*")
        if item.is_file()
    }


def invoke(binary, *args, succeeds=True):
    command = [binary, *args]
    result = subprocess.run(command, capture_output=True, text=True)
    if succeeds and result.returncode:
        raise AssertionError(f"{command!r} failed with {result.stderr}")
    if not succeeds:
        assert result.returncode, f"{command!r} unexpectedly succeeded"
    return result.stderr


def write_fixtures(directory, compat):
    data = annotated_fixture(compat)
    h5ad = directory / "original.h5ad"
    h5ad_options = dict(convert_strings_to_categoricals=False, compat=compat, compression="gzip")
    with anndata.settings.override(allow_write_nullable_strings=True):
        data.write_h5ad(h5ad, **h5ad_options)
        sources = [h5ad]
        for zarr_version in (2, 3):
            path = directory / f"original-v{zarr_version}.zarr"
            with zarr.config.set({"default_zarr_format": zarr_version}):
                data.write_zarr(
                    path, convert_strings_to_categoricals=False,
                    compat=compat, consolidate_metadata=True,
                )
            sources.append(path)

    for source in sources:
        add_attrs(source)
    return sources


def verify_conversion(binary, source):
    expected = read(source)
    before = snapshot(source)
    out_suffix = ".zarr" if source.suffix == ".h5ad" else ".h5ad"
    converted = source.with_name(f"{source.stem}-converted{out_suffix}")
    invoke(binary, "convert", "--input", source, "--output", converted, "--block-entries", "2")
    assert_dataset(converted, expected)
    assert_attrs(converted)
    if converted.suffix == ".zarr":
        assert zarr.open_group(converted, mode="r").metadata.zarr_format == 3
    assert snapshot(source) == before


def verify_axes(binary, source):
    expected = read(source)
    before = snapshot(source)
    out_suffix = ".zarr" if source.suffix == ".h5ad" else ".h5ad"
    directory = source.parent
    with anndata.settings.override(remove_unused_categories=False):
        expected_slice = expected[0:1, 1:3].copy()
        expected_empty = expected[0:0, 1:3].copy()
        expected_select = expected[[1, 1], [2, 0, 2]].copy()
    sliced = directory / f"{source.stem}-sliced{source.suffix}"
    invoke(binary, "slice", "--input", source, "--output", sliced,
           "--rows", "0:1", "--cols", "1:3", "--block-entries", "2")
    assert_dataset(sliced, expected_slice)
    assert_attrs(sliced)
    empty = directory / f"{source.stem}-empty{source.suffix}"
    invoke(binary, "slice", "--input", source, "--output", empty,
           "--rows", "0:0", "--cols", "1:3", "--block-entries", "2")
    assert_dataset(empty, expected_empty)
    selected = directory / f"{source.stem}-selected{out_suffix}"
    invoke(binary, "select", "--input", source, "--output", selected,
           "--rows", "1,1", "--cols", "2,0,2", "--block-entries", "1")
    assert_dataset(selected, expected_select)
    assert_attrs(selected)
    assert snapshot(source) == before

    invalid = directory / f"{source.stem}-invalid{out_suffix}"
    invoke(binary, "select", "--input", source, "--output", invalid,
           "--rows", "2", "--cols", "0", succeeds=False)
    assert not invalid.exists()


def verify_failure(binary, directory):
    source = directory / "unsupported.h5ad"
    fixture().write_h5ad(source)
    with h5py.File(source, "r+") as store:
        store["uns"]["external"] = h5py.ExternalLink("other.h5ad", "/uns")
    out = directory / "never-created.zarr"
    error = invoke(binary, "convert", "--input", source, "--output", out, succeeds=False)
    assert "link" in error.lower(), error
    assert not out.exists()

    source = directory / "portable-attr.zarr"
    fixture().write_zarr(source, consolidate_metadata=False)
    group = zarr.open_group(source, mode="r+")
    attrs = {
        "json-object": {"name": "foreign metadata", "items": [1, [2, 3], None]},
        "mixed": [3, 2.0],
        "large-integer": 2**110 + 9,
        "empty-or-null": None,
        "embedded-nul": "a\0b",
    }
    group["obsp"].attrs.update({**attrs, "exact-decimal": "decimal-placeholder"})
    metadata = source / "obsp" / "zarr.json"
    metadata.write_text(metadata.read_text(encoding="utf-8").replace(
        '"decimal-placeholder"', "1.1234567890123456789012345"), encoding="utf-8")
    before = snapshot(source)
    carried = directory / "carried.h5ad"
    invoke(binary, "convert", "--input", source, "--output", carried)
    restored = directory / "restored.zarr"
    invoke(binary, "convert", "--input", carried, "--output", restored)
    observed = zarr.open_group(restored, mode="r")["obsp"].attrs
    assert all(observed[key] == value for key, value in attrs.items())
    assert type(observed["mixed"][0]) is int and type(observed["mixed"][1]) is float
    raw = json.loads((restored / "obsp" / "zarr.json").read_text(encoding="utf-8"),
                     parse_float=Decimal)
    assert raw["attributes"]["exact-decimal"] == Decimal("1.1234567890123456789012345")
    assert snapshot(source) == before

    h5_source = directory / "typed-attr.h5ad"
    fixture().write_h5ad(h5_source)
    bits = np.array([0x7FC00001, 0x7F800000, 0xFF800000], dtype=np.uint32)
    with h5py.File(h5_source, "r+") as h5:
        h5["X"].attrs["nonfinite"] = bits.view(np.float32)
        h5["X"].attrs["typed-empty"] = np.empty((0, 7), dtype=np.int16)
    typed_store = directory / "typed-attr.zarr"
    typed_result = directory / "typed-result.h5ad"
    invoke(binary, "convert", "--input", h5_source, "--output", typed_store)
    invoke(binary, "convert", "--input", typed_store, "--output", typed_result)
    with h5py.File(typed_result) as h5:
        restored_attrs = h5["X"].attrs
        np.testing.assert_array_equal(restored_attrs["nonfinite"].view(np.uint32), bits)
        assert restored_attrs["typed-empty"].shape == (0, 7)
        assert restored_attrs["typed-empty"].dtype == np.dtype(np.int16)

    out = directory / "existing.h5ad"
    fixture().write_h5ad(out)
    original = snapshot(out)
    zarr.open_group(source, mode="r+")["obsp"].attrs["kira-matrix:zarr-attrs:v1"] = "reserved"
    error = invoke(binary, "convert", "--input", source, "--output", out, succeeds=False)
    assert "kira-matrix:zarr-attrs:v1" in error, error
    assert snapshot(out) == original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--phase", choices=("transfer", "axes", "all"), default="all")
    args = parser.parse_args()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"(Observation|Variable) names are not unique\.")
        directory = Path(directory)
        sources = []
        for compat in ("0.13", "0.14"):
            path = directory / compat
            path.mkdir()
            sources.extend(write_fixtures(path, compat))
        if args.phase in ("transfer", "all"):
            for source in sources:
                verify_conversion(binary, source)
            verify_failure(binary, directory)
            print(f"AnnData {version('anndata')}: H5AD/Zarr transfer passed", flush=True)
        if args.phase in ("axes", "all"):
            for source in sources:
                verify_axes(binary, source)
            print(f"AnnData {version('anndata')}: annotated axis selection passed", flush=True)


if __name__ == "__main__":
    main()
