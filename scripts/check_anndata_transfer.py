"""Verify native whole-dataset transfer and annotated selection with AnnData."""

import argparse
from base64 import b64encode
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
    data.uns["pca"] = {"variance": np.array([2.5, 1.5])}
    data.uns["dendrogram_sample"] = {"method": "complete"}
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


def assert_dataset(path, expected, selected=False):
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
    actual_uns = dict(observed.uns)
    if selected:
        history, = actual_uns.pop("kira_axis_history").values()
        assert history["schema"] == "kira.axis-selection/1"
        assert history["dependent_results_may_be_stale"]
        assert history["policy"] == "mark"
        assert list(history["known_stale_entries"]) == ["dendrogram_sample", "pca"]
        assert history["obs"]["selected_len"] == expected.n_obs
        assert history["var"]["selected_len"] == expected.n_vars
    assert_uns(actual_uns, expected.uns)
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
    assert_dataset(sliced, expected_slice, selected=True)
    assert_attrs(sliced)
    empty = directory / f"{source.stem}-empty{source.suffix}"
    invoke(binary, "slice", "--input", source, "--output", empty,
           "--rows", "0:0", "--cols", "1:3", "--block-entries", "2")
    assert_dataset(empty, expected_empty, selected=True)
    selected = directory / f"{source.stem}-selected{out_suffix}"
    invoke(binary, "select", "--input", source, "--output", selected,
           "--rows", "1,1", "--cols", "2,0,2", "--block-entries", "1")
    assert_dataset(selected, expected_select, selected=True)
    assert_attrs(selected)
    select_history, = read(selected).uns["kira_axis_history"].values()
    np.testing.assert_array_equal(select_history["var"]["indices"], [2, 0, 2])

    preserved = directory / f"{source.stem}-preserved{out_suffix}"
    invoke(binary, "slice", "--input", source, "--output", preserved,
           "--rows", "0:1", "--uns-policy", "preserve")
    preserve_uns = dict(read(preserved).uns)
    preserve_history, = preserve_uns.pop("kira_axis_history").values()
    assert preserve_history["policy"] == "preserve" and len(preserve_history["known_stale_entries"]) == 0
    assert_uns(preserve_uns, expected.uns)

    dropped = directory / f"{source.stem}-drop-known{source.suffix}"
    invoke(binary, "slice", "--input", preserved, "--output", dropped,
           "--cols", "0:1", "--uns-policy", "drop-known")
    observed_uns = dict(read(dropped).uns)
    history = observed_uns.pop("kira_axis_history")
    events = [event for _, event in sorted(history.items())]
    assert len(events) == 2 and events[-1]["policy"] == "drop_known", events
    assert list(events[-1]["known_stale_entries"]) == ["dendrogram_sample", "pca"]
    assert "pca" not in observed_uns and "dendrogram_sample" not in observed_uns
    assert_uns(observed_uns, {key: val for key, val in expected.uns.items()
                             if key not in {"pca", "dendrogram_sample"}})

    identity = directory / f"{source.stem}-identity{out_suffix}"
    invoke(binary, "slice", "--input", source, "--output", identity,
           "--rows", f"0:{expected.n_obs}")
    assert_uns(read(identity).uns, expected.uns)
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


def compound_records(*, extended):
    fields = [
        ("group", ">i2"),
        ("nested", [("wide", ">u8"), ("flag", "?")]),
        ("ascii", "S5"),
        ("score", "<f4"),
    ]
    if extended:
        fields[1][1].append(("tensor", ">i4", (2, 3)))
        fields.append(("vector", "<u2", (3,)))
    records = np.zeros((2, 3), dtype=fields)
    records["group"] = np.arange(-3, 3, dtype=np.int16).reshape(2, 3)
    records["nested"]["wide"] = LARGE_ID + np.arange(6, dtype=np.uint64).reshape(2, 3)
    records["nested"]["flag"] = [[True, False, False], [False, True, True]]
    records["ascii"] = [[b"alpha", b"b", b""], [b"xy", b"12345", b"z"]]
    records["score"] = [[1.25, -0.0625, -0.0], [np.inf, -np.inf, np.nan]]
    if extended:
        records["nested"]["tensor"] = np.arange(-18, 18, dtype=np.int32).reshape(2, 3, 2, 3)
        records["vector"] = np.arange(18, dtype=np.uint16).reshape(2, 3, 3) * 101
    return records


def attach_records(records):
    data = anndata.AnnData(np.array([[7]], dtype=np.int16))
    data.uns["records"] = records
    data.uns["empty-records"] = np.empty((0, 2), dtype=records.dtype)
    return data


def assert_record_values(actual, expected, *, bridged=False):
    assert actual.shape == expected.shape
    assert actual.dtype.names == expected.dtype.names
    for name in expected.dtype.names:
        dtype = expected.dtype.fields[name][0]
        values = actual[name]
        reference = expected[name]
        if dtype.subdtype is not None:
            element, shape = dtype.subdtype
            if bridged:
                assert values.dtype.kind == "V"
                assert values.dtype.itemsize == dtype.itemsize
                values = np.frombuffer(values.tobytes(), dtype=element.newbyteorder("<")).reshape(
                    expected.shape + shape
                )
            else:
                base, extents = actual.dtype.fields[name][0].subdtype
                assert (base.kind, base.itemsize, extents) == (element.kind, element.itemsize, shape)
            np.testing.assert_array_equal(values, reference)
        elif dtype.names is not None:
            assert_record_values(values, reference, bridged=bridged)
        elif dtype.kind == "S" and h5py.check_string_dtype(dtype).encoding == "utf-8":
            assert values.dtype.kind == ("V" if bridged else "S")
            assert values.dtype.itemsize == dtype.itemsize
            assert values.tobytes() == reference.tobytes()
        elif dtype.kind == "S":
            assert values.dtype.kind in {"S", "U"}
            width = values.dtype.itemsize // (4 if values.dtype.kind == "U" else 1)
            assert width == dtype.itemsize
            np.testing.assert_array_equal(values.astype(str), reference.astype(str))
        else:
            assert (values.dtype.kind, values.dtype.itemsize) == (dtype.kind, dtype.itemsize)
            np.testing.assert_array_equal(values, reference)
            if dtype.kind == "f":
                np.testing.assert_array_equal(np.signbit(values), np.signbit(reference))


def assert_record_file(path, expected, *, bridged=False, hdf5_storage=False):
    if hdf5_storage:
        with h5py.File(path, "r") as store:
            for name in ("records", "empty-records"):
                actual = store["uns"][name][...]
                assert_record_values(actual, expected[name])
                for field in actual.dtype.names:
                    physical = h5py.check_string_dtype(actual.dtype.fields[field][0])
                    original = h5py.check_string_dtype(expected[name].dtype.fields[field][0])
                    assert physical == original
    else:
        actual = read(path)
        for name in ("records", "empty-records"):
            assert_record_values(actual.uns[name], expected[name], bridged=bridged)
        np.testing.assert_array_equal(actual.X, [[7]])


def write_legacy_subarrays(path, source):
    with zarr.config.set({"default_zarr_format": 2}):
        anndata.AnnData(source.X).write_zarr(path, consolidate_metadata=False)
    for name in ("records", "empty-records"):
        records = source.uns[name]
        array = path / "uns" / name
        array.mkdir()
        chunk = [max(1, length) for length in records.shape]
        metadata = {
            "zarr_format": 2,
            "dtype": records.dtype.descr,
            "shape": records.shape,
            "chunks": chunk,
            "order": "C",
            "compressor": None,
            "filters": None,
            "fill_value": b64encode(np.zeros((), dtype=records.dtype).tobytes()).decode("ascii"),
        }
        (array / ".zarray").write_text(json.dumps(metadata), encoding="utf-8")
        (array / ".zattrs").write_text(json.dumps({
            "encoding-type": "rec-array", "encoding-version": "0.2.0",
        }), encoding="utf-8")
        if records.size:
            (array / ".".join("0" for _ in chunk)).write_bytes(records.tobytes())


def verify_standalone_fixed(binary, directory):
    source = directory / "fixed-strings.h5ad"
    anndata.AnnData(np.array([[7]], dtype=np.int16)).write_h5ad(source)
    fixtures = {
        "ascii": (np.array([[b"alpha", b""], [b"12345", b"q"]]), "ascii", 5),
        "utf8": (np.array([[b"\xce\xb1", b"\xe6\x9d\xb1\xe4\xba\xac"], [b"", b"x"]]), "utf-8", 9),
        "empty": (np.empty((0, 2), dtype="S3"), "utf-8", 3),
    }
    with h5py.File(source, "r+") as store:
        for name, (values, encoding, width) in fixtures.items():
            dtype = h5py.string_dtype(encoding, width)
            array = store["uns"].create_dataset(name, data=values.astype(dtype), dtype=dtype)
            array.attrs.update({"encoding-type": "string-array", "encoding-version": "0.2.0"})
    expected = anndata.read_h5ad(source).uns

    target = directory / "fixed-strings.zarr"
    invoke(binary, "convert", "--input", source, "--output", target, "--block-entries", "1")
    actual = anndata.read_zarr(target).uns
    node = zarr.open_group(target, mode="r")["uns"]
    for name, (values, encoding, width) in fixtures.items():
        if encoding == "utf-8":
            assert node[name].attrs["kira-matrix:record-fields:v1"]["fields"] == [
                {"path": [], "type": {"name": "fixed-text", "width": width, "utf8": True}},
            ]
        observed = actual[name]
        if observed.dtype.kind in {"S", "V"}:
            assert observed.dtype.itemsize == width
            raw = observed.view(f"S{width}")
            assert raw.tobytes() == values.astype(f"S{width}").tobytes()
            observed = np.char.decode(raw, encoding)
        np.testing.assert_array_equal(observed, expected[name])

    restored = directory / "fixed-strings-restored.h5ad"
    invoke(binary, "convert", "--input", target, "--output", restored, "--block-entries", "2")
    actual = anndata.read_h5ad(restored).uns
    with h5py.File(restored, "r") as store:
        for name, (values, encoding, width) in fixtures.items():
            np.testing.assert_array_equal(actual[name], expected[name])
            array = store["uns"][name]
            info = h5py.check_string_dtype(array.dtype)
            assert (info.encoding, info.length) == (encoding, width)
            assert array.shape == values.shape
            assert array[...].tobytes() == values.astype(f"S{width}").tobytes()


def assert_anndata_compatible_h5ad(path, expected):
    actual = anndata.read_h5ad(path)
    np.testing.assert_array_equal(actual.X, [[7]])
    with h5py.File(path, "r") as store:
        for name in ("records", "empty-records"):
            values = actual.uns[name]
            reference = expected[name]
            assert values.shape == reference.shape
            assert values.dtype.names == reference.dtype.names
            labels = np.char.decode(reference["label"], "utf-8")
            np.testing.assert_array_equal(values["label"], labels)
            dtype = store["uns"][name].dtype
            info = h5py.check_string_dtype(dtype.fields["label"][0])
            assert (info.encoding, info.length) == ("utf-8", None)
            for field in values.dtype.names:
                if field == "label":
                    continue
                input_type = reference.dtype.fields[field][0]
                storage_type = dtype.fields[field][0]
                assert (storage_type.kind, storage_type.itemsize) == (input_type.kind, input_type.itemsize)
                if input_type.kind == "S":
                    np.testing.assert_array_equal(values[field].astype(str), reference[field].astype(str))
                    np.testing.assert_array_equal(store["uns"][name][field], reference[field])
                else:
                    assert (values[field].dtype.kind, values[field].dtype.itemsize) == (
                        input_type.kind, input_type.itemsize
                    )
                    np.testing.assert_array_equal(values[field], reference[field])


def verify_anndata_compatible_records(binary, h5ad_source, zarr_source, expected, directory):
    for source in (h5ad_source, zarr_source):
        before = snapshot(source)
        target = directory / f"compat-{source.suffix[1:]}.h5ad"
        invoke(binary, "convert", "--input", source, "--output", target,
               "--anndata-compatible", "--block-entries", "1")
        assert_anndata_compatible_h5ad(target, expected)
        assert snapshot(source) == before

    rejected = directory / "rejected.zarr"
    error = invoke(binary, "convert", "--input", h5ad_source, "--output", rejected,
                   "--anndata-compatible", succeeds=False)
    assert "--anndata-compatible" in error and "H5AD output" in error, error
    assert not rejected.exists()

    # Updating an existing target must remain atomic if a fixed field cannot
    # be promoted without changing its values or weakening AnnData readability.
    existing = directory / "compat-h5ad.h5ad"
    before = snapshot(existing)
    bad_cases = {
        "nested": np.array([
            ((b"\xce\xb1",), 17),
        ], dtype=[("nested", [("label", h5py.string_dtype("utf-8", 9))]), ("group", "i2")]),
        "embedded-nul": np.array([
            (b"valid", 16), (b"before\0x", 17),
        ], dtype=[("label", h5py.string_dtype("utf-8", 9)), ("group", "i2")]),
    }
    for reason, records in bad_cases.items():
        source = directory / f"incompatible-{reason}.h5ad"
        input_data = anndata.AnnData(np.array([[7]], dtype=np.int16))
        input_data.uns["records"] = records
        input_data.write_h5ad(source)
        if reason == "embedded-nul":
            with h5py.File(source, "r") as store:
                assert b"before\0x" in store["uns/records"]["label"].tobytes()
        error = invoke(binary, "convert", "--input", source, "--output", existing,
                       "--anndata-compatible", "--block-entries", "1", succeeds=False)
        assert "/uns/records" in error, error
        message = "nested fixed UTF-8" if reason == "nested" else "embedded NUL"
        assert message in error, error
        assert snapshot(existing) == before


def verify_anndata_compatible_subarray(binary, directory):
    records = np.zeros(2, dtype=[
        ("labels", h5py.string_dtype("utf-8", 9), (2, 3)),
        ("nested", [("group", "i2"), ("count", "u8")]),
    ])
    records["labels"] = [
        [[b"\xce\xb1", b"\xe6\x9d\xb1\xe4\xba\xac", b""], [b"A", b"B", b"C"]],
        [[b"D", b"E", b"F"], [b"\xc3\xa9", b"", b"\xce\xb2"]],
    ]
    records["nested"]["group"] = [-7, 31]
    records["nested"]["count"] = [LARGE_ID, LARGE_ID + 4]
    dataset = anndata.AnnData(np.array([[7], [9]], dtype=np.int16))
    dataset.obs_names = ["first", "second"]
    dataset.uns["records"] = records
    source = directory / "compat-subarray-source.h5ad"
    store = directory / "compat-subarray.zarr"
    output = directory / "compat-subarray.h5ad"
    dataset.write_h5ad(source)
    invoke(binary, "convert", "--input", source, "--output", store, "--block-entries", "1")
    invoke(binary, "slice", "--input", store, "--rows", "1:2", "--output", output,
           "--anndata-compatible", "--block-entries", "1")

    result = anndata.read_h5ad(output)
    np.testing.assert_array_equal(result.X, [[9]])
    assert result.obs_names.tolist() == ["second"]
    observed = result.uns["records"]
    assert observed.shape == records.shape
    assert observed.dtype.names == records.dtype.names
    assert observed["labels"].shape == records["labels"].shape
    labels = [
        value.decode("utf-8") if isinstance(value, bytes) else value
        for value in observed["labels"].flat
    ]
    np.testing.assert_array_equal(
        np.asarray(labels, dtype=str).reshape(observed["labels"].shape),
        np.char.decode(records["labels"], "utf-8"),
    )
    assert_record_values(observed["nested"], records["nested"])
    with h5py.File(output, "r") as h5:
        field_type = h5["uns/records"].dtype.fields["labels"][0]
        base, shape = field_type.subdtype
        assert shape == (2, 3)
        info = h5py.check_string_dtype(base)
        assert (info.encoding, info.length) == ("utf-8", None)


def verify_compound(binary, directory):
    directory.mkdir()
    native = attach_records(compound_records(extended=False))
    for zarr_version in (2, 3):
        source = directory / f"native-v{zarr_version}.zarr"
        with zarr.config.set({"default_zarr_format": zarr_version}):
            native.write_zarr(source, consolidate_metadata=False)
        before = snapshot(source)
        assert_record_file(source, native.uns)
        target = directory / f"native-v{zarr_version}.h5ad"
        invoke(binary, "convert", "--input", source, "--output", target, "--block-entries", "2")
        assert_record_file(target, native.uns)
        assert_record_file(target, native.uns, hdf5_storage=True)
        assert snapshot(source) == before

    extended = attach_records(compound_records(extended=True))
    source = directory / "extended.h5ad"
    extended.write_h5ad(source, compression="gzip")
    before = snapshot(source)
    assert_record_file(source, extended.uns)
    target = directory / "extended.zarr"
    invoke(binary, "convert", "--input", source, "--output", target, "--block-entries", "2")
    assert_record_file(target, extended.uns, bridged=True)
    attrs = zarr.open_group(target, mode="r")["uns/records"].attrs
    fields = attrs["kira-matrix:record-fields:v1"]["fields"]
    assert fields == [
        {"path": ["nested", "tensor"], "type": {
            "name": "subarray", "shape": [2, 3], "element": "int32"}},
        {"path": ["vector"], "type": {
            "name": "subarray", "shape": [3], "element": "uint16"}},
    ]
    restored = directory / "extended-restored.h5ad"
    invoke(binary, "convert", "--input", target, "--output", restored, "--block-entries", "2")
    assert_record_file(restored, extended.uns)
    assert_record_file(restored, extended.uns, hdf5_storage=True)
    assert snapshot(source) == before

    # A bridge shape must agree with the opaque field's physical width.
    writable = zarr.open_group(target, mode="r+")["uns/records"]
    marker = writable.attrs["kira-matrix:record-fields:v1"]
    marker["fields"][0]["type"]["shape"] = [2, 2]
    writable.attrs["kira-matrix:record-fields:v1"] = marker
    restored_before = snapshot(restored)
    error = invoke(binary, "convert", "--input", target, "--output", restored, succeeds=False)
    assert "/uns/records" in error, error
    assert snapshot(restored) == restored_before

    # The Zarr v2 specification permits field shape triples. The installed
    # Python reader rejects them, so create the independent reference bytes
    # directly and compare the resulting H5AD with AnnData.
    legacy = directory / "subarray-v2.zarr"
    write_legacy_subarrays(legacy, extended)
    restored_legacy = directory / "subarray-v2.h5ad"
    invoke(binary, "convert", "--input", legacy, "--output", restored_legacy, "--block-entries", "2")
    assert_record_file(restored_legacy, extended.uns)
    assert_record_file(restored_legacy, extended.uns, hdf5_storage=True)

    # AnnData's H5AD reader cannot decode non-ASCII fixed-width byte fields.
    # Corroborate the native HDF5 width and charset independently with h5py.
    text = attach_records(np.array([
        (b"\xce\xb1", 41, b"a", LARGE_ID),
        (b"\xe6\x9d\xb1\xe4\xba\xac  ", -7, b"b", LARGE_ID + 2),
        (b"", 0, b"", LARGE_ID + 3),
    ], dtype=[("label", h5py.string_dtype("utf-8", 9)), ("group", "i2"),
              ("ascii", "S3"), ("count", "u8")]))
    source = directory / "utf8.h5ad"
    text.write_h5ad(source)
    assert_record_file(source, text.uns, hdf5_storage=True)
    target = directory / "utf8.zarr"
    invoke(binary, "convert", "--input", source, "--output", target, "--block-entries", "1")
    assert_record_file(target, text.uns, bridged=True)
    attrs = zarr.open_group(target, mode="r")["uns/records"].attrs
    assert attrs["kira-matrix:record-fields:v1"]["fields"] == [
        {"path": ["label"], "type": {"name": "fixed-text", "width": 9, "utf8": True}},
    ]
    restored = directory / "utf8-restored.h5ad"
    invoke(binary, "convert", "--input", target, "--output", restored, "--block-entries", "2")
    assert_record_file(restored, text.uns, hdf5_storage=True)
    verify_anndata_compatible_records(binary, source, target, text.uns, directory)
    verify_anndata_compatible_subarray(binary, directory)

    verify_standalone_fixed(binary, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--phase", choices=("transfer", "axes", "compound", "all"), default="all")
    args = parser.parse_args()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"(Observation|Variable) names are not unique\.")
        directory = Path(directory)
        sources = []
        if args.phase != "compound":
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
        if args.phase in ("compound", "all"):
            warnings.filterwarnings("ignore", r"The data type .* does not have a Zarr V3 specification")
            verify_compound(binary, directory / "compound")
            print(f"AnnData {version('anndata')}: recursive compound records passed", flush=True)


if __name__ == "__main__":
    main()
