"""Plan or publish the four release crates in dependency order."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ORDER = ("kira-matrix-core", "kira-matrix-io", "kira-matrix-cli", "kira-matrix")
USER_AGENT = "kira-matrix release workflow (https://github.com/ARyaskov/kira-matrix)"


def versions():
    result = {}
    for name in ORDER:
        directory = Path(".") if name == "kira-matrix" else Path("crates", name)
        with (directory / "Cargo.toml").open("rb") as manifest:
            package = tomllib.load(manifest)["package"]
        if package["name"] != name:
            raise ValueError(f"Unexpected package in {directory}/Cargo.toml")
        result[name] = package["version"]
    return result


def index_entries(name):
    request = Request(f"https://index.crates.io/ki/ra/{name}", headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as response:
                entries = [json.loads(line) for line in response]
            if not entries or any(
                entry["name"] != name or not isinstance(entry["vers"], str)
                or not isinstance(entry["yanked"], bool) for entry in entries
            ):
                raise ValueError(f"Invalid crates.io index for {name}")
            return entries
        except HTTPError as error:
            error.close()
            if error.code == 404:
                print(f"No index entry for {name}. A new crate needs a first publication "
                      "by its owner before Trusted Publishing can be configured.", flush=True)
                return []
            if attempt == 2 or (error.code != 429 and error.code < 500):
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def published(name, version):
    for entry in index_entries(name):
        if entry["vers"] == version:
            if entry["yanked"]:
                raise RuntimeError(f"{name} {version} is yanked. Resolve the yank or bump the version.")
            return True
    return False


def plan(packages):
    pending = []
    for name, version in packages.items():
        if published(name, version):
            print(f"Skipping existing {name} {version}", flush=True)
        else:
            print(f"Pending {name} {version}", flush=True)
            pending.append(name)
    return pending


def publish(packages, pending):
    if not os.environ.get("CARGO_REGISTRY_TOKEN"):
        raise RuntimeError("Trusted Publishing did not provide a crates.io token")
    if not pending or set(pending).difference(packages):
        raise ValueError("Invalid release plan")
    for name, version in packages.items():
        if name not in pending or published(name, version):
            continue
        print(f"Publishing {name} {version}", flush=True)
        subprocess.run(["cargo", "publish", "--locked", "--registry", "crates-io", "-p", name],
                       check=True)
        # Cargo can return success after timing out while waiting for indexing.
        for attempt in range(13):
            if published(name, version):
                break
            if attempt == 12:
                raise RuntimeError(f"{name} {version} not visible in the index. Check before rerunning.")
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="publish the release job's pending crates")
    args = parser.parse_args()
    packages = versions()
    if args.publish:
        publish(packages, os.environ["PENDING_CRATES"].split())
    else:
        pending = plan(packages)
        if output := os.environ.get("GITHUB_OUTPUT"):
            with open(output, "a", encoding="utf-8") as stream:
                print("pending=" + " ".join(pending), file=stream)


if __name__ == "__main__":
    main()
