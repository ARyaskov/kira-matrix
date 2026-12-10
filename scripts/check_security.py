"""Run RustSec and dependency policy checks with the reviewed Zarr exceptions."""

import datetime as dt
from pathlib import Path
import subprocess
import tempfile
import tomllib

ADVISORIES = ("RUSTSEC-2024-0436", "RUSTSEC-2026-0253")
EXPIRES = dt.date(2027, 1, 10)
REVIEWED_PASTE_PARENTS = {
    ("zarrs", "0.23.14"),
    ("zarrs_data_type", "0.9.0"),
    ("zarrs_plugin", "0.4.1"),
}


def scoped_exception():
    with Path("Cargo.lock").open("rb") as source:
        packages = tomllib.load(source)["package"]
    def graph(name):
        versions = [item["version"] for item in packages if item["name"] == name]
        parents = {
            (item["name"], item["version"])
            for item in packages
            if any(dep.split()[0] == name for dep in item.get("dependencies", []))
        }
        return versions, parents

    return (
        dt.datetime.now(dt.timezone.utc).date() < EXPIRES
        and graph("paste") == (["1.0.15"], REVIEWED_PASTE_PARENTS)
        and graph("lru") == (["0.16.4"], {("zarrs", "0.23.14"), ("zarrs_filesystem", "0.3.14")})
    )


def main():
    audit = ["cargo", "audit", "--deny", "warnings"]
    deny = ["cargo", "deny", "--all-features", "check"]
    if not scoped_exception():
        subprocess.run(audit, check=True)
        subprocess.run(deny, check=True)
        return

    print(f"Applying reviewed Zarr exceptions {', '.join(ADVISORIES)} until {EXPIRES}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "deny.toml"
        policy = Path("deny.toml").read_text(encoding="utf-8")
        ignores = ", ".join(
            f'{{ id = "{advisory}", reason = "See SECURITY.md" }}'
            for advisory in ADVISORIES
        )
        config.write_text(policy.replace(
            "[advisories]\n",
            f"[advisories]\nignore = [{ignores}]\n",
            1,
        ), encoding="utf-8")
        for advisory in ADVISORIES:
            audit.extend(("--ignore", advisory))
        subprocess.run(audit, check=True)
        subprocess.run([*deny[:-1], "--config", config, deny[-1]], check=True)


if __name__ == "__main__":
    main()
