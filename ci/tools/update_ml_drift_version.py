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
r"""Updates the pinned ML Drift commit and SHA-256 in LiteRT build files.

Updates both:
  - Bazel WORKSPACE (`ML_DRIFT_COMMIT` and `ML_DRIFT_SHA256`)
  - CMake `litert/CMakeLists.txt` (`GIT_TAG` for `ml_drift`)

Works in both the internal source tree
(`third_party/odml/litert/opensource_only/ci/tools/`) and the open-source
LiteRT repository (`ci/tools/`).

Usage:
  # Update to the latest commit on google-ai-edge/ml-drift main branch:
  python3 third_party/odml/litert/opensource_only/ci/tools/update_ml_drift_version.py

  # Update to a specific commit SHA:
  python3 third_party/odml/litert/opensource_only/ci/tools/update_ml_drift_version.py \
      --commit <40-char-sha>

  # Preview changes without modifying files:
  python3 third_party/odml/litert/opensource_only/ci/tools/update_ml_drift_version.py --dry-run

  # Verify WORKSPACE and `litert/CMakeLists.txt` are pinned to the same commit:
  python3 third_party/odml/litert/opensource_only/ci/tools/update_ml_drift_version.py --check
"""

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

_ML_DRIFT_REPO_URL = "https://github.com/google-ai-edge/ml-drift.git"
_ML_DRIFT_ARCHIVE_URL_TEMPLATE = (
    "https://github.com/google-ai-edge/ml-drift/archive/{commit}.tar.gz"
)
_ML_DRIFT_GITHUB_REF_API_TEMPLATE = (
    "https://api.github.com/repos/google-ai-edge/ml-drift/git/ref/heads/"
    "{encoded_branch}"
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_WORKSPACE_COMMIT_RE = re.compile(
    r'^(ML_DRIFT_COMMIT\s*=\s*")([0-9a-f]{40})(")', re.MULTILINE
)
_WORKSPACE_SHA256_RE = re.compile(
    r'^(ML_DRIFT_SHA256\s*=\s*")([0-9a-f]{64})(")', re.MULTILINE
)
_CMAKE_ML_DRIFT_BLOCK_RE = re.compile(
    r"(OverridableFetchContent_Declare\(\s*\n\s*ml_drift\b[\s\S]*?"
    r"GIT_TAG\s+)([0-9a-f]{40})(\s*\n)",
)


def resolve_default_paths(
    script_path: pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
  """Resolves (WORKSPACE, CMakeLists.txt) paths for internal or OSS checkouts.

  Args:
    script_path: Optional path to this script used to locate the repository
      root. When None, defaults to the current script path (`__file__`).

  Returns:
    A `(workspace_path, cmake_path)` tuple.
  """
  path = (script_path or pathlib.Path(__file__)).resolve()
  # Script lives at <root>/ci/tools/update_ml_drift_version.py where <root> is
  # either `third_party/odml/litert/opensource_only` (internal) or the OSS repo
  # root.
  oss_root = path.parent.parent.parent
  if oss_root.name == "opensource_only":
    litert_root = oss_root.parent
    return oss_root / "WORKSPACE", litert_root / "litert" / "CMakeLists.txt"
  return oss_root / "WORKSPACE", oss_root / "litert" / "CMakeLists.txt"


def validate_commit_sha(commit: str) -> str:
  """Validates and normalizes a 40-character hexadecimal Git commit SHA."""
  normalized = commit.strip().lower()
  if not _COMMIT_SHA_RE.match(normalized):
    raise ValueError(
        f"Invalid commit SHA {commit!r}: expected 40 hexadecimal characters."
    )
  return normalized


def validate_sha256(sha256: str) -> str:
  """Validates and normalizes a 64-character hexadecimal SHA-256 digest."""
  normalized = sha256.strip().lower()
  if not _SHA256_RE.match(normalized):
    raise ValueError(
        f"Invalid SHA-256 {sha256!r}: expected 64 hexadecimal characters."
    )
  return normalized


def validate_branch_name(branch: str) -> str:
  """Validates a Git branch name for safe use in ref queries and URLs."""
  if (
      not branch
      or not _BRANCH_NAME_RE.match(branch)
      or ".." in branch
      or "//" in branch
      or branch.startswith(("/", "-", "."))
      or branch.endswith(("/", "."))
  ):
    raise ValueError(f"Invalid branch name: {branch!r}")
  return branch


def _fetch_commit_from_github_api(branch: str) -> str:
  """Fetches the branch head commit SHA via the GitHub Git Refs REST API."""
  encoded_branch = urllib.parse.quote(branch, safe="")
  api_url = _ML_DRIFT_GITHUB_REF_API_TEMPLATE.format(
      encoded_branch=encoded_branch
  )
  request = urllib.request.Request(
      api_url,
      headers={
          "Accept": "application/vnd.github+json",
          "User-Agent": "litert-update-ml-drift-version",
      },
  )
  try:
    with urllib.request.urlopen(request, timeout=30) as resp:
      payload = json.loads(resp.read().decode("utf-8"))
  except (urllib.error.URLError, json.JSONDecodeError) as exc:
    raise RuntimeError(
        f"Failed to resolve latest commit for branch {branch!r} from"
        f" {_ML_DRIFT_REPO_URL} or {api_url}: {exc}"
    ) from exc

  obj = payload.get("object") if isinstance(payload, dict) else None
  sha = obj.get("sha") if isinstance(obj, dict) else None
  if not isinstance(sha, str):
    raise RuntimeError(f"Unexpected GitHub API response from {api_url}")
  return validate_commit_sha(sha)


def fetch_latest_commit(branch: str = "main") -> str:
  """Fetches the latest commit SHA on the given ML Drift branch."""
  branch = validate_branch_name(branch)
  ref = f"refs/heads/{branch}"
  try:
    result = subprocess.run(
        ["git", "ls-remote", _ML_DRIFT_REPO_URL, ref],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
  except (FileNotFoundError, subprocess.SubprocessError):
    return _fetch_commit_from_github_api(branch)

  for line in result.stdout.splitlines():
    parts = line.split()
    if len(parts) >= 2 and parts[1] == ref:
      return validate_commit_sha(parts[0])
  raise RuntimeError(
      f"Branch {branch!r} ({ref}) not found in {_ML_DRIFT_REPO_URL}."
  )


def compute_archive_sha256(commit: str) -> str:
  """Downloads the GitHub tarball for `commit` and returns its SHA-256 hex."""
  commit = validate_commit_sha(commit)
  url = _ML_DRIFT_ARCHIVE_URL_TEMPLATE.format(commit=commit)
  request = urllib.request.Request(
      url, headers={"User-Agent": "litert-update-ml-drift-version"}
  )
  hasher = hashlib.sha256()
  try:
    with urllib.request.urlopen(request, timeout=120) as resp:
      while chunk := resp.read(1024 * 1024):
        hasher.update(chunk)
  except urllib.error.URLError as exc:
    raise RuntimeError(f"Failed to download {url}: {exc}") from exc
  return hasher.hexdigest()


def extract_workspace_pin(workspace_text: str) -> tuple[str, str]:
  """Extracts (commit, sha256) from WORKSPACE."""
  commit_match = _WORKSPACE_COMMIT_RE.search(workspace_text)
  if not commit_match:
    raise ValueError("Could not find ML_DRIFT_COMMIT in WORKSPACE.")
  sha256_match = _WORKSPACE_SHA256_RE.search(workspace_text)
  if not sha256_match:
    raise ValueError("Could not find ML_DRIFT_SHA256 in WORKSPACE.")
  return commit_match.group(2), sha256_match.group(2)


def extract_cmake_pin(cmake_text: str) -> str:
  """Extracts the pinned ml_drift GIT_TAG commit in `litert/CMakeLists.txt`."""
  match = _CMAKE_ML_DRIFT_BLOCK_RE.search(cmake_text)
  if not match:
    raise ValueError(
        "Could not find OverridableFetchContent_Declare(ml_drift ... GIT_TAG)"
        " in CMakeLists.txt."
    )
  return match.group(2)


def update_workspace_text(
    workspace_text: str, commit: str, sha256: str
) -> str:
  """Returns updated WORKSPACE text with the new ML Drift commit and SHA-256."""
  commit = validate_commit_sha(commit)
  sha256 = validate_sha256(sha256)
  updated, commit_count = _WORKSPACE_COMMIT_RE.subn(
      rf"\g<1>{commit}\g<3>", workspace_text, count=1
  )
  if commit_count != 1:
    raise ValueError("Could not find ML_DRIFT_COMMIT in WORKSPACE.")
  updated, sha256_count = _WORKSPACE_SHA256_RE.subn(
      rf"\g<1>{sha256}\g<3>", updated, count=1
  )
  if sha256_count != 1:
    raise ValueError("Could not find ML_DRIFT_SHA256 in WORKSPACE.")
  return updated


def update_cmake_text(cmake_text: str, commit: str) -> str:
  """Returns updated CMakeLists.txt text with the new ml_drift GIT_TAG."""
  commit = validate_commit_sha(commit)
  updated, count = _CMAKE_ML_DRIFT_BLOCK_RE.subn(
      rf"\g<1>{commit}\g<3>", cmake_text, count=1
  )
  if count != 1:
    raise ValueError(
        "Could not find OverridableFetchContent_Declare(ml_drift ... GIT_TAG)"
        " in CMakeLists.txt."
    )
  return updated


def check_pin_consistency(
    workspace_path: pathlib.Path, cmake_path: pathlib.Path
) -> int:
  """Verifies WORKSPACE and CMakeLists.txt pin the same ML Drift commit."""
  workspace_text = workspace_path.read_text(encoding="utf-8")
  cmake_text = cmake_path.read_text(encoding="utf-8")
  current_ws_commit, _ = extract_workspace_pin(workspace_text)
  current_cmake_commit = extract_cmake_pin(cmake_text)
  if current_ws_commit != current_cmake_commit:
    print(
        "ERROR: ML Drift commit pin mismatch:\n"
        f"  {workspace_path}: {current_ws_commit}\n"
        f"  {cmake_path}: {current_cmake_commit}",
        file=sys.stderr,
    )
    return 1
  print(f"OK: ML Drift pin is consistent ({current_ws_commit}).")
  return 0


def update_ml_drift_pin(
    workspace_path: pathlib.Path,
    cmake_path: pathlib.Path,
    commit: str | None = None,
    branch: str = "main",
    dry_run: bool = False,
) -> int:
  """Updates the pinned ML Drift commit and SHA-256 in both build files.

  Args:
    workspace_path: Path to Bazel `WORKSPACE`.
    cmake_path: Path to `litert/CMakeLists.txt`.
    commit: Optional 40-char commit SHA to pin. When None, fetches the latest
      commit on `branch`.
    branch: ML Drift branch to query when `commit` is None.
    dry_run: When True, prints planned changes without writing files.

  Returns:
    Exit status code (0 on success).
  """
  workspace_text = workspace_path.read_text(encoding="utf-8")
  cmake_text = cmake_path.read_text(encoding="utf-8")
  current_ws_commit, current_ws_sha256 = extract_workspace_pin(workspace_text)
  current_cmake_commit = extract_cmake_pin(cmake_text)

  target_commit = (
      validate_commit_sha(commit)
      if commit is not None
      else fetch_latest_commit(branch)
  )
  print(f"Target ML Drift commit: {target_commit}")

  if (
      target_commit == current_ws_commit
      and target_commit == current_cmake_commit
  ):
    print(f"Already up to date at {target_commit}.")
    return 0

  print(
      "Downloading archive to compute SHA-256:"
      f" {_ML_DRIFT_ARCHIVE_URL_TEMPLATE.format(commit=target_commit)}"
  )
  target_sha256 = compute_archive_sha256(target_commit)

  print(f"WORKSPACE commit : {current_ws_commit} -> {target_commit}")
  print(f"WORKSPACE sha256 : {current_ws_sha256} -> {target_sha256}")
  print(f"CMakeLists commit: {current_cmake_commit} -> {target_commit}")

  if dry_run:
    print("Dry run: no files modified.")
    return 0

  workspace_path.write_text(
      update_workspace_text(workspace_text, target_commit, target_sha256),
      encoding="utf-8",
  )
  cmake_path.write_text(
      update_cmake_text(cmake_text, target_commit),
      encoding="utf-8",
  )
  print(f"Updated {workspace_path}")
  print(f"Updated {cmake_path}")
  return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  """Parses command-line arguments."""
  default_workspace, default_cmake = resolve_default_paths()
  parser = argparse.ArgumentParser(
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument(
      "--commit",
      help=(
          "Specific 40-char ML Drift commit SHA (default: latest on --branch)."
      ),
  )
  parser.add_argument(
      "--branch",
      default="main",
      help="ML Drift branch to track when --commit is omitted (default: main).",
  )
  parser.add_argument(
      "--workspace",
      type=pathlib.Path,
      default=default_workspace,
      help=f"Path to WORKSPACE (default: {default_workspace}).",
  )
  parser.add_argument(
      "--cmake",
      type=pathlib.Path,
      default=default_cmake,
      help=f"Path to `litert/CMakeLists.txt` (default: {default_cmake}).",
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Print what would change without modifying files.",
  )
  parser.add_argument(
      "--check",
      action="store_true",
      help=(
          "Verify WORKSPACE and `litert/CMakeLists.txt` are pinned to the same"
          " ML Drift commit."
      ),
  )
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  """CLI entry point."""
  args = _parse_args(argv)
  if args.check:
    return check_pin_consistency(args.workspace, args.cmake)
  return update_ml_drift_pin(
      workspace_path=args.workspace,
      cmake_path=args.cmake,
      commit=args.commit,
      branch=args.branch,
      dry_run=args.dry_run,
  )


if __name__ == "__main__":
  sys.exit(main())
