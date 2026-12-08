#!/usr/bin/env python3
# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for update_ml_drift_version.py."""

import hashlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error

import update_ml_drift_version as updater

_OLD_COMMIT = "1b18771f44c0be3d972847b31a80f6dc3d6964b5"
_OLD_SHA256 = "0a7384901754a4ee84220561bcf5447fde4363cbc8a42c94743f183d178feb30"
_NEW_COMMIT = "d42a09e9b5fb5375eb4d2f833c631e50ed25992b"
_NEW_SHA256 = "fa4d0eae339697709e27f505a250e0af90d8f54aca592f84fa94db4d154eceec"

_SAMPLE_WORKSPACE = f"""# ML Drift
ML_DRIFT_COMMIT = "{_OLD_COMMIT}"

ML_DRIFT_SHA256 = "{_OLD_SHA256}"

http_archive(
    name = "ml_drift",
    sha256 = ML_DRIFT_SHA256,
)
"""

_SAMPLE_CMAKE = f"""# Other dep
OverridableFetchContent_Declare(
  safeint
  GIT_REPOSITORY https://example.com/safeint.git
  GIT_TAG aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
)

# Add ML Drift headers include directory
OverridableFetchContent_Declare(
  ml_drift
  GIT_REPOSITORY https://github.com/google-ai-edge/ml-drift.git
  GIT_TAG {_OLD_COMMIT}
  GIT_PROGRESS TRUE
)
"""


class _MockResponse(io.BytesIO):
  """Minimal context-manager response for mocking urllib.request.urlopen."""

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc, tb):
    self.close()
    return False


class UpdateMlDriftVersionTest(unittest.TestCase):

  def test_resolve_default_paths_internal_and_oss(self):
    g3_script = pathlib.Path(
        "/tmp/src/third_party/odml/litert/opensource_only/ci/tools/"
        "update_ml_drift_version.py"
    )
    ws, cmake = updater.resolve_default_paths(g3_script)
    self.assertEqual(
        ws,
        pathlib.Path(
            "/tmp/src/third_party/odml/litert/opensource_only/WORKSPACE"
        ),
    )
    self.assertEqual(
        cmake,
        pathlib.Path(
            "/tmp/src/third_party/odml/litert/litert/CMakeLists.txt"
        ),
    )

    oss_script = pathlib.Path("/tmp/LiteRT/ci/tools/update_ml_drift_version.py")
    ws, cmake = updater.resolve_default_paths(oss_script)
    self.assertEqual(ws, pathlib.Path("/tmp/LiteRT/WORKSPACE"))
    self.assertEqual(cmake, pathlib.Path("/tmp/LiteRT/litert/CMakeLists.txt"))

  def test_validate_commit_sha_and_sha256(self):
    self.assertEqual(
        updater.validate_commit_sha(_NEW_COMMIT.upper()), _NEW_COMMIT
    )
    self.assertEqual(
        updater.validate_sha256(_NEW_SHA256.upper()), _NEW_SHA256
    )
    with self.assertRaises(ValueError):
      updater.validate_commit_sha("not-a-sha")
    with self.assertRaises(ValueError):
      updater.validate_sha256("not-a-sha256")

  def test_validate_branch_name(self):
    for valid in ("main", "release/v2.0", "feature_1-test"):
      with self.subTest(branch=valid):
        self.assertEqual(updater.validate_branch_name(valid), valid)
    for invalid in (
        "",
        "../../../attacker/fork/commits/main",
        "/leading-slash",
        "trailing-slash/",
        "double//slash",
        "-leading-dash",
        "branch?query=1",
        "branch#frag",
        "with space",
    ):
      with self.subTest(branch=invalid):
        with self.assertRaises(ValueError):
          updater.validate_branch_name(invalid)

  def test_extract_and_update_workspace(self):
    self.assertEqual(
        updater.extract_workspace_pin(_SAMPLE_WORKSPACE),
        (_OLD_COMMIT, _OLD_SHA256),
    )
    updated = updater.update_workspace_text(
        _SAMPLE_WORKSPACE, _NEW_COMMIT, _NEW_SHA256
    )
    self.assertEqual(
        updater.extract_workspace_pin(updated),
        (_NEW_COMMIT, _NEW_SHA256),
    )
    with self.assertRaises(ValueError):
      updater.update_workspace_text(_SAMPLE_WORKSPACE, "bad", _NEW_SHA256)
    with self.assertRaises(ValueError):
      updater.update_workspace_text(_SAMPLE_WORKSPACE, _NEW_COMMIT, "bad")

  def test_extract_and_update_cmake(self):
    self.assertEqual(updater.extract_cmake_pin(_SAMPLE_CMAKE), _OLD_COMMIT)
    updated = updater.update_cmake_text(_SAMPLE_CMAKE, _NEW_COMMIT)
    self.assertEqual(updater.extract_cmake_pin(updated), _NEW_COMMIT)
    # Ensure unrelated FetchContent GIT_TAG was untouched.
    self.assertIn("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", updated)
    with self.assertRaises(ValueError):
      updater.update_cmake_text(_SAMPLE_CMAKE, "bad")

  @mock.patch.object(updater.subprocess, "run")
  @mock.patch.object(updater.urllib.request, "urlopen")
  def test_fetch_latest_commit_git_ls_remote(self, mock_urlopen, mock_run):
    mock_run.return_value = subprocess.CompletedProcess(
        args=["git", "ls-remote"],
        returncode=0,
        stdout=f"{_NEW_COMMIT}\trefs/heads/main\n",
        stderr="",
    )
    self.assertEqual(updater.fetch_latest_commit("main"), _NEW_COMMIT)
    mock_urlopen.assert_not_called()

  @mock.patch.object(updater.subprocess, "run")
  @mock.patch.object(updater.urllib.request, "urlopen")
  def test_fetch_latest_commit_missing_branch_does_not_fallback(
      self, mock_urlopen, mock_run
  ):
    mock_run.return_value = subprocess.CompletedProcess(
        args=["git", "ls-remote"],
        returncode=0,
        stdout="",
        stderr="",
    )
    with self.assertRaisesRegex(RuntimeError, "not found"):
      updater.fetch_latest_commit("nonexistent")
    mock_urlopen.assert_not_called()

  @mock.patch.object(updater.subprocess, "run", side_effect=FileNotFoundError)
  @mock.patch.object(updater.urllib.request, "urlopen")
  def test_fetch_latest_commit_github_api_fallback(
      self, mock_urlopen, unused_mock_run
  ):
    payload = json.dumps({"object": {"sha": _NEW_COMMIT}}).encode("utf-8")
    mock_urlopen.return_value = _MockResponse(payload)
    self.assertEqual(updater.fetch_latest_commit("release/v2"), _NEW_COMMIT)
    requested_url = mock_urlopen.call_args.args[0].full_url
    self.assertEqual(
        requested_url,
        "https://api.github.com/repos/google-ai-edge/ml-drift/git/ref/heads/"
        "release%2Fv2",
    )

  @mock.patch.object(updater.subprocess, "run", side_effect=FileNotFoundError)
  @mock.patch.object(updater.urllib.request, "urlopen")
  def test_fetch_latest_commit_github_api_invalid_payload(
      self, mock_urlopen, unused_mock_run
  ):
    mock_urlopen.return_value = _MockResponse(b"[]")
    with self.assertRaisesRegex(RuntimeError, "Unexpected GitHub API response"):
      updater.fetch_latest_commit("main")

  @mock.patch.object(updater.urllib.request, "urlopen")
  def test_compute_archive_sha256(self, mock_urlopen):
    archive_bytes = b"mock-ml-drift-tarball-content"
    expected_sha = hashlib.sha256(archive_bytes).hexdigest()
    mock_urlopen.return_value = _MockResponse(archive_bytes)
    self.assertEqual(updater.compute_archive_sha256(_NEW_COMMIT), expected_sha)
    with self.assertRaises(ValueError):
      updater.compute_archive_sha256("../traversal")

  @mock.patch.object(
      updater.urllib.request,
      "urlopen",
      side_effect=urllib.error.URLError("network down"),
  )
  def test_compute_archive_sha256_network_error(self, unused_mock_urlopen):
    with self.assertRaisesRegex(RuntimeError, "Failed to download"):
      updater.compute_archive_sha256(_NEW_COMMIT)

  def test_check_mode(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      ws_path = pathlib.Path(tmpdir) / "WORKSPACE"
      cmake_path = pathlib.Path(tmpdir) / "CMakeLists.txt"
      ws_path.write_text(_SAMPLE_WORKSPACE, encoding="utf-8")
      cmake_path.write_text(_SAMPLE_CMAKE, encoding="utf-8")

      self.assertEqual(
          updater.main([
              "--check",
              "--workspace",
              str(ws_path),
              "--cmake",
              str(cmake_path),
          ]),
          0,
      )

      cmake_path.write_text(
          updater.update_cmake_text(_SAMPLE_CMAKE, _NEW_COMMIT),
          encoding="utf-8",
      )
      self.assertEqual(
          updater.main([
              "--check",
              "--workspace",
              str(ws_path),
              "--cmake",
              str(cmake_path),
          ]),
          1,
      )

  @mock.patch.object(
      updater, "compute_archive_sha256", return_value=_NEW_SHA256
  )
  @mock.patch.object(updater, "fetch_latest_commit", return_value=_NEW_COMMIT)
  def test_update_ml_drift_pin_and_dry_run(
      self, mock_fetch, mock_compute_sha256
  ):
    with tempfile.TemporaryDirectory() as tmpdir:
      ws_path = pathlib.Path(tmpdir) / "WORKSPACE"
      cmake_path = pathlib.Path(tmpdir) / "CMakeLists.txt"
      ws_path.write_text(_SAMPLE_WORKSPACE, encoding="utf-8")
      cmake_path.write_text(_SAMPLE_CMAKE, encoding="utf-8")

      # Dry run should not modify files.
      self.assertEqual(
          updater.main([
              "--dry-run",
              "--workspace",
              str(ws_path),
              "--cmake",
              str(cmake_path),
          ]),
          0,
      )
      self.assertEqual(
          updater.extract_workspace_pin(ws_path.read_text(encoding="utf-8")),
          (_OLD_COMMIT, _OLD_SHA256),
      )

      # Real update writes both files.
      self.assertEqual(
          updater.main([
              "--workspace",
              str(ws_path),
              "--cmake",
              str(cmake_path),
          ]),
          0,
      )
      self.assertEqual(
          updater.extract_workspace_pin(ws_path.read_text(encoding="utf-8")),
          (_NEW_COMMIT, _NEW_SHA256),
      )
      self.assertEqual(
          updater.extract_cmake_pin(cmake_path.read_text(encoding="utf-8")),
          _NEW_COMMIT,
      )
      mock_fetch.assert_called()
      mock_compute_sha256.assert_called_with(_NEW_COMMIT)

      # Second run is a no-op and does not re-download the archive.
      mock_compute_sha256.reset_mock()
      self.assertEqual(
          updater.update_ml_drift_pin(ws_path, cmake_path, commit=_NEW_COMMIT),
          0,
      )
      mock_compute_sha256.assert_not_called()


if __name__ == "__main__":
  unittest.main()
