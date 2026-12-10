"""Generate a CycloneDX SBOM from Cargo's pinned default-feature resolution."""

import argparse
import json
from pathlib import Path
import subprocess
import tomllib
from urllib.parse import quote


def purl(package):
    name = quote(package["name"], safe="")
    version = quote(package["version"], safe="")
    return f"pkg:cargo/{name}@{version}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--notices", type=Path)
    args = parser.parse_args()
    command = ["cargo", "metadata", "--locked", "--format-version", "1"]
    if args.target:
        command.extend(["--filter-platform", args.target])
    metadata = json.loads(subprocess.check_output(command, text=True))
    with Path("Cargo.lock").open("rb") as source:
        locked = tomllib.load(source)["package"]
    checksums = {
        (package["name"], package["version"], package.get("source")): package["checksum"]
        for package in locked if "checksum" in package
    }
    packages = {package["id"]: package for package in metadata["packages"]}
    graph = {
        node["id"]: {
            dependency["pkg"]
            for dependency in node["deps"]
            if any(kind["kind"] != "dev" for kind in dependency["dep_kinds"])
        }
        for node in metadata["resolve"]["nodes"]
    }
    root = metadata["resolve"]["root"]
    reachable = set()
    pending = [root]
    while pending:
        current = pending.pop()
        if current not in reachable:
            reachable.add(current)
            pending.extend(graph[current])

    def component(package_id):
        package = packages[package_id]
        reference = purl(package)
        result = {
            "type": "application" if package_id == root else "library",
            "name": package["name"],
            "version": package["version"],
            "purl": reference,
            "bom-ref": reference,
        }
        checksum = checksums.get((package["name"], package["version"], package["source"]))
        if package["source"] and not checksum:
            raise ValueError(f"Missing Cargo.lock checksum for {reference}")
        if checksum:
            result["hashes"] = [{"alg": "SHA-256", "content": checksum}]
        if package["license"]:
            result["licenses"] = [{"expression": package["license"].replace("/", " OR ")}]
        return result

    ordered = sorted(reachable, key=lambda package_id: purl(packages[package_id]))
    bom = {
        "$schema": "https://cyclonedx.org/schema/bom-1.7.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.7",
        "version": 1,
        "metadata": {"component": component(root)},
        "components": [component(package_id) for package_id in ordered if package_id != root],
        "dependencies": [
            {
                "ref": purl(packages[package_id]),
                "dependsOn": sorted(purl(packages[dependency]) for dependency in graph[package_id]),
            }
            for package_id in ordered
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")
    if args.notices:
        args.notices.parent.mkdir(parents=True, exist_ok=True)
        with args.notices.open("w", encoding="utf-8", newline="\n") as output:
            for package_id in ordered:
                if package_id != root:
                    write_notices(output, packages[package_id])


def write_notices(output, package):
    base = Path(package["manifest_path"]).parent
    paths = {
        path for path in base.iterdir()
        if path.is_file() and path.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING"))
    }
    if package["license_file"]:
        paths.add(base / package["license_file"])
    output.write(f"\n{package['name']} {package['version']}\n")
    output.write(f"License designation: {package['license'] or 'see bundled notices'}\n")
    for path in sorted(paths):
        output.write(f"\n--- {path.name} ---\n")
        output.write(path.read_text(encoding="utf-8", errors="replace"))
        output.write("\n")



if __name__ == "__main__":
    main()
