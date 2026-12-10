"""Smoke-test and package a target-native binary with a SHA-256 receipt."""

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notices", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / "smoke.mtx"
        fixture.write_text(
            "%%MatrixMarket matrix coordinate integer general\n2 3 1\n2 1 9007199254740993\n",
            encoding="ascii",
        )
        result = subprocess.run(
            [binary, "sum", "--input", fixture],
            check=True,
            text=True,
            capture_output=True,
        )
        if result.stdout != "9007199254740993\n":
            raise RuntimeError(f"Unexpected release smoke-test output {result.stdout!r}")
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"kira-matrix-{args.tag}-{args.target}"
    files = [binary, Path("LICENSE"), Path("README.md"), args.notices]
    if "windows" in args.target:
        archive = args.output / f"{name}.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for file in files:
                member = zipfile.ZipInfo(f"{name}/{file.name}")
                output.writestr(member, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    else:
        archive = args.output / f"{name}.tar.gz"
        with archive.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
            with tarfile.open(fileobj=stream, mode="w|") as output:
                for file in files:
                    data = file.read_bytes()
                    member = tarfile.TarInfo(f"{name}/{file.name}")
                    member.size = len(data)
                    member.mode = 0o755 if file == binary else 0o644
                    output.addfile(member, io.BytesIO(data))
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(archive.suffix + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    main()
