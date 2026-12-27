"""Exercise release planning and retries without contacting a live registry."""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import publish_crates as release


CORE, IO, CLI, ROOT = "kira-matrix-core", "kira-matrix-io", "kira-matrix-cli", "kira-matrix"
PACKAGES = {CORE: "0.2.1", IO: "0.1.3", CLI: "0.1.0", ROOT: "1.0.0"}


def entry(name, version=None, yanked=False):
    return {"name": name, "vers": version or PACKAGES[name], "yanked": yanked}


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.cargo = self.enterContext(patch.object(release.subprocess, "run"))
        self.fetch = self.enterContext(patch.object(release, "urlopen"))
        self.sleep = self.enterContext(patch.object(release.time, "sleep"))
        self.enterContext(patch.dict(os.environ, {"CARGO_REGISTRY_TOKEN": "test-only"}))
        self.index = {name: [entry(name, "0.0.1")] for name in PACKAGES}

        def get(request, timeout):
            name = request.full_url.rsplit("/", 1)[-1]
            self.assertEqual(request.full_url, f"https://index.crates.io/ki/ra/{name}")
            self.assertNotIn("Authorization", request.headers)
            return io.BytesIO(b"".join(json.dumps(row).encode() + b"\n" for row in self.index[name]))

        def upload(command, check):
            name = command[-1]
            self.assertTrue(check)
            self.assertEqual(command, ["cargo", "publish", "--locked", "--registry", "crates-io", "-p", name])
            self.index[name].append(entry(name))

        self.fetch.side_effect = get
        self.cargo.side_effect = upload

    def uploads(self):
        return [call.args[0][-1] for call in self.cargo.call_args_list]

    def test_workspace_matches_release_order(self):
        self.assertEqual(list(release.versions()), [CORE, IO, CLI, ROOT])

    def test_new_versions_wait_for_index_and_publish_root_last(self):
        pending = release.plan(PACKAGES)
        self.assertEqual(pending, [CORE, IO, CLI, ROOT])
        upload = self.cargo.side_effect

        def delayed(command, check):
            if command[-1] == CORE:
                self.sleep.side_effect = lambda seconds: upload(command, check)
            else:
                self.assertIn(entry(CORE), self.index[CORE])
                upload(command, check)

        self.cargo.side_effect = delayed
        release.publish(PACKAGES, list(reversed(pending)))
        self.assertEqual(self.uploads(), [CORE, IO, CLI, ROOT])
        self.sleep.assert_called_once_with(5)

    def test_partial_release_and_concurrent_upload(self):
        self.index[IO].append(entry(IO))
        self.index[CORE].append(entry(CORE))
        pending = release.plan(PACKAGES)
        self.assertEqual(pending, [CLI, ROOT])
        self.index[CLI].append(entry(CLI))
        release.publish(PACKAGES, pending)
        self.assertEqual(self.uploads(), [ROOT])

    def test_existing_root_does_not_skip_missing_dependencies(self):
        self.index[ROOT].append(entry(ROOT))
        release.publish(PACKAGES, release.plan(PACKAGES))
        self.assertEqual(self.uploads(), [CORE, IO, CLI])

    def test_workflow_output_drives_only_pending_uploads(self):
        self.index[CORE].append(entry(CORE))
        self.index[CLI].append(entry(CLI))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "output")
            with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}), \
                    patch.object(release, "versions", return_value=PACKAGES), \
                    patch.object(sys, "argv", ["publish_crates.py"]):
                release.main()
                self.cargo.assert_not_called()
                self.assertEqual(output.read_text(), f"pending={IO} {ROOT}\n")
                os.environ["PENDING_CRATES"] = output.read_text().split("=", 1)[1].strip()
                sys.argv.append("--publish")
                release.main()
        self.assertEqual(self.uploads(), [IO, ROOT])

    def test_all_present_requires_no_authentication(self):
        for name in PACKAGES:
            self.index[name].append(entry(name))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "output")
            with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}, clear=True), \
                    patch.object(release, "versions", return_value=PACKAGES), \
                    patch.object(sys, "argv", ["publish_crates.py"]):
                release.main()
            self.assertEqual(output.read_text(), "pending=\n")
        self.cargo.assert_not_called()

    def test_failed_upload_stops_dependents_and_rerun_resumes(self):
        upload = self.cargo.side_effect

        def fail_once(command, check):
            if command[-1] == IO:
                raise subprocess.CalledProcessError(1, command)
            upload(command, check)

        self.cargo.side_effect = fail_once
        with self.assertRaises(subprocess.CalledProcessError):
            release.publish(PACKAGES, release.plan(PACKAGES))
        self.assertEqual(self.uploads(), [CORE, IO])
        self.cargo.side_effect = upload
        release.publish(PACKAGES, release.plan(PACKAGES))
        self.assertEqual(self.uploads(), [CORE, IO, IO, CLI, ROOT])

    def test_not_indexed_stops_without_reuploading(self):
        self.cargo.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "not visible"):
            release.publish(PACKAGES, list(PACKAGES))
        self.assertEqual(self.uploads(), [CORE])

    def test_only_404_is_treated_as_absent(self):
        self.fetch.side_effect = HTTPError("index", 404, "missing", {}, None)
        self.assertFalse(release.published(CORE, "0.1.0"))
        self.fetch.side_effect = HTTPError("index", 503, "unavailable", {}, None)
        with self.assertRaises(HTTPError):
            release.plan(PACKAGES)
        self.assertEqual(self.sleep.call_count, 2)
        self.cargo.assert_not_called()

    def test_corrupt_or_yanked_index_blocks_the_release(self):
        self.index[ROOT].append(entry(ROOT, yanked=True))
        with self.assertRaisesRegex(RuntimeError, "yanked"):
            release.plan(PACKAGES)
        for malformed in [[], [entry(IO)], [entry(ROOT, yanked="false")]]:
            self.index[ROOT] = malformed
            with self.assertRaises(ValueError):
                release.plan(PACKAGES)
        self.cargo.assert_not_called()

    def test_upload_requires_token_and_known_packages(self):
        with self.assertRaises(ValueError):
            release.publish(PACKAGES, ["unrelated"])
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            release.publish(PACKAGES, list(PACKAGES))
        self.cargo.assert_not_called()
