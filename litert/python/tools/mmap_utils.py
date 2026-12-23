# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A collection of utility functions for reading/writing memory-mapped data."""

import collections.abc
import contextlib
import ctypes
import errno
import io
import logging
import mmap
import os
import pathlib
import secrets
import stat
from typing import Any

import os # import gfile


Path = str | pathlib.Path
BufferType = bytes | bytearray | memoryview | mmap.mmap


def get_mapped_buffer(path: Path, size: int) -> mmap.mmap:
  """Creates an `mmap.mmap` of a file of the given `size` at `path`.

  Any data written to the resulting buffer will also be stored at the given
  path.

  Args:
    path: The path of the underlying file. If the file already exists, it will
      be overwritten.
    size: The size, in bytes, of the file to create.

  Returns:
    A `mmap.mmap` of the mutable contents of the file.

  Raises:
    An `OSError` if creating/opening the file fails, or if `mmap.mmap` fails.
  """
  fd = os.open(path, flags=os.O_RDWR | os.O_CREAT)
  try:
    os.truncate(fd, size)
    return mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
  finally:
    os.close(fd)


def get_mapped_buffer_or_none(
    path: Path, size: int
) -> mmap.mmap | None:
  """Creates an `mmap.mmap` of a file of the given `size` at `path`.

  Same as `get_mapped_buffer`, but returns `None` if `size == 0` or if
  creating/mapping the file fails with `OSError`.

  Args:
    path: The path of the underlying file. If the file already exists, it will
      be overwritten.
    size: The size, in bytes, of the file to create.

  Returns:
    A `mmap.mmap` of the mutable contents of the file, or `None` if it could not
    be created.
  """
  if size == 0:
    return None
  try:
    return get_mapped_buffer(path, size)
  except OSError as e:
    logging.info(
        'Failed to create/open an `mmap` of size %i for the file "%s": %s',
        size,
        path,
        e,
    )
  return None


def get_file_contents(
    path: Path, *, offset: int = 0, size: int = 0
) -> memoryview:
  """Creates a `mmap.mmap` or `bytearray` of the contents of the given file.

  If the file is memory mapped, then it will be mapped as `mmap.MAP_PRIVATE`
  which does copy-on-write, i.e. without altering the underlying file.

  Args:
    path: The path of the new file.
    offset: Optional offset in bytes within the file.
    size: Optional number of bytes to read (until EOF if `0`).

  Returns:
    A `memoryview` wrapping either an `mmap.mmap` or `bytearray` of the contents
    of the file.
  """
  # Try to mmap the file first if it is local.
  try:
    fd = os.open(path, os.O_RDONLY)
  except OSError as e:
    logging.info('Failed to open the file "%s": %s', path, e)
  else:
    try:
      offset_lo = offset & (mmap.ALLOCATIONGRANULARITY - 1)
      offset_hi = offset - offset_lo
      data = mmap.mmap(
          fd,
          size + offset_lo if size > 0 else 0,
          access=mmap.ACCESS_COPY,
          offset=offset_hi,
      )
      return memoryview(data)[offset_lo:]
    except OSError as e:
      logging.info(
          'Failed to create an `mmap` of the file "%s": %s',
          path,
          e,
      )
    finally:
      os.close(fd)

  # If mapping failed (path might refer to a special file that either `os.open`
  # or `mmap.mmap` can't handle, go at it conventionally.
  size = size or (os.stat(path).st_size - offset)
  data = bytearray(size)
  with open(path, 'rb') as f:
    if offset:
      f.seek(offset)
    assert f.readinto(data) == size

  return memoryview(data)


def set_file_contents(path: Path, data: BufferType, *, offset: int = 0):
  """Write the `data` to the given `path`.

  Args:
    path: The path of the new file.
    data: The binary data to write.
    offset: Optional offset in bytes within the file.

  Raises:
    An `OSError` if creating/opening the file fails, or if `mmap.mmap` fails.
  """
  # Try to mmap the file first if it is local.
  if (
      output_map := get_mapped_buffer_or_none(path, offset + len(data))
  ) is not None:
    output_map[offset:] = data
    output_map.close()

  else:
    # If mapping failed (path might refer to a special file that either
    # `os.open` or `mmap.mmap` can't handle, go at it conventionally.
    with open(path, 'wb') as f:
      if offset:
        f.seek(offset)
      # Write the file in chunks to avoid creating large internal buffers.
      finger = 0
      chunk_size = max(len(data) // 10, 10 * 1024 * 1024)
      while finger < len(data):
        f.write(data[finger : finger + chunk_size])
        finger += chunk_size


def _unlink_quietly(path: pathlib.Path) -> None:
  """Unlinks `path` if it exists, logging any `OSError` instead of raising."""
  try:
    path.unlink(missing_ok=True)
  except OSError as e:
    logging.warning('Failed to remove temporary file "%s": %s', path, e)


def _map_fd_or_none(fd: int, size: int) -> mmap.mmap | None:
  """Truncates an open descriptor to `size` and returns a writable mmap.

  Args:
    fd: Open writable file descriptor.
    size: Target size in bytes.

  Returns:
    A writable `mmap.mmap`, or `None` when `os.truncate` / `mmap.mmap` fails
    with `OSError`.
  """
  try:
    os.truncate(fd, size)
    return mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
  except OSError as e:
    logging.info(
        'Failed to create an `mmap` of size %i on fd %i: %s', size, fd, e
    )
    return None


def _write_data_to_fd(fd: int, data: BufferType) -> None:
  """Writes `data` into an already-open descriptor without reopening by path."""
  with io.BufferedWriter(io.FileIO(fd, 'wb', closefd=False)) as f:
    f.write(data)


def _apply_mode_and_close(
    fd: int, temp_path: pathlib.Path, existing_mode: int | None
) -> None:
  """Applies `existing_mode` to `fd` (when set) and always closes `fd`."""
  try:
    if existing_mode is not None:
      if hasattr(os, 'fchmod'):
        os.fchmod(fd, existing_mode)
      else:
        os.close(fd)
        fd = -1
        os.chmod(temp_path, existing_mode)
  finally:
    if fd >= 0:
      os.close(fd)


def _create_sibling_temp_file(
    path: Path,
) -> tuple[int, pathlib.Path, int | None] | None:
  """Creates and returns an open sibling temporary file next to `path`.

  The temporary file is created in the same directory as `path` using a short
  `.tmp_<hex>` name so `Path.replace()` performs an atomic same-filesystem
  rename without exceeding filename length limits. Keeping the
  `O_CREAT | O_EXCL` descriptor open avoids path-based reopen/chmod TOCTOU
  races in shared writable directories. If `path` itself (without following
  symlinks) is an existing regular file, the temporary file starts as
  owner-only (`0o600`) and its original permission bits (`0o777` mask) are
  returned so the caller can apply them via `fchmod` right before closing and
  renaming; otherwise the file inherits the process umask (`0o666 & ~umask`).

  Args:
    path: Destination file path.

  Returns:
    A `(fd, temp_path, existing_mode)` tuple, or `None` if `path`'s parent is
    not an existing local directory (for example, on non-local filesystems).

  Raises:
    OSError: If creating the sibling temporary file in an existing local
      directory fails (e.g., `EACCES`, `ENOSPC`, `EROFS`).
  """
  target = pathlib.Path(path)
  parent = target.parent
  existing_mode: int | None = None
  try:
    # Use lstat so replacing a symlink does not copy the symlink target's mode.
    target_stat = os.lstat(target)
    if stat.S_ISREG(target_stat.st_mode):
      existing_mode = stat.S_IMODE(target_stat.st_mode) & 0o777
  except OSError:
    pass

  # Start with owner-only permissions when overwriting an existing regular file
  # so local users cannot read partial writes and read-only targets (e.g. 0o444)
  # remain writable until `existing_mode` is applied just before rename.
  initial_mode = 0o600 if existing_mode is not None else 0o666
  candidate = parent / f'.tmp_{secrets.token_hex(8)}'
  try:
    fd = os.open(candidate, os.O_RDWR | os.O_CREAT | os.O_EXCL, initial_mode)
  except OSError as e:
    if e.errno in (errno.ENOENT, errno.ENOTDIR, errno.EINVAL):
      logging.info('Failed to create sibling temp file for "%s": %s', path, e)
      return None
    raise

  return fd, candidate, existing_mode


def write_file_atomically(path: Path, data: BufferType) -> None:
  """Writes `data` to `path`, using a temp file and atomic rename when local.

  When `path` resides in an existing local directory, `data` is written to an
  open sibling temporary file (preserving existing regular-file permissions or
  the process umask) and atomically renamed over `path`. If `path`'s parent is
  not a local directory (for example, on non-local filesystems), this falls
  back to `set_file_contents(path, data)`.

  Any Python exception cleans up the temporary file without modifying `path`.
  Note that an abrupt process termination (such as SIGKILL or an OOM kill) may
  leave an in-progress sibling `.tmp_*` file behind.

  Args:
    path: Destination file path.
    data: Binary data to write.

  Raises:
    OSError: If creating, writing, updating permissions, or renaming the file
      fails.
  """
  temp_info = _create_sibling_temp_file(path)
  if temp_info is None:
    set_file_contents(path, data)
    return

  fd, temp_path, existing_mode = temp_info
  try:
    _write_data_to_fd(fd, data)
    fd_to_close, fd = fd, -1
    _apply_mode_and_close(fd_to_close, temp_path, existing_mode)
    temp_path.replace(pathlib.Path(path))
  except BaseException:
    if fd >= 0:
      os.close(fd)
    _unlink_quietly(temp_path)
    raise


@contextlib.contextmanager
def atomic_mapped_buffer(
    path: Path | None, size: int
) -> collections.abc.Iterator[mmap.mmap | bytearray]:
  """Yields a writable buffer of `size` bytes, persisted atomically to `path`.

  When `path` is provided, `size > 0`, and `path` resides in an existing local
  directory that supports `mmap`, this creates an open sibling temporary file,
  maps it for writing, and yields the `mmap.mmap`. On normal exit the mapping
  is flushed and closed, existing regular-file permissions are restored via
  `fchmod` if applicable, and the temporary file is atomically renamed over
  `path`. On any exception the mapping and descriptor are closed and the
  temporary file is unlinked without modifying `path`.

  When `path` is `None`, `size == 0`, `path`'s parent is not a local directory,
  or memory-mapping the sibling temporary file fails, this yields an in-memory
  `bytearray(size)`. If `path` was provided, the buffer is persisted to `path`
  on normal exit via `write_file_atomically`.

  Note that an abrupt process termination (such as SIGKILL or an OOM kill) may
  leave an in-progress sibling `.tmp_*` file behind.

  Args:
    path: Optional destination file path.
    size: Size of the writable buffer in bytes.

  Yields:
    A writable `mmap.mmap` (if local mmap succeeded) or `bytearray` of length
    `size`. A yielded `mmap.mmap` is closed on context exit.

  Raises:
    OSError: If creating, flushing, updating permissions, or renaming the file
      fails.
  """
  fd = -1
  temp_path: pathlib.Path | None = None
  existing_mode: int | None = None
  mapped_buffer: mmap.mmap | None = None

  if path is not None and size > 0:
    temp_info = _create_sibling_temp_file(path)
    if temp_info is not None:
      fd, temp_path, existing_mode = temp_info
      mapped_buffer = _map_fd_or_none(fd, size)
      if mapped_buffer is None:
        # Close and remove the empty temp file before allocating
        # `bytearray(size)` so a subsequent MemoryError cannot leak it.
        os.close(fd)
        _unlink_quietly(temp_path)

  if mapped_buffer is not None:
    assert path is not None and temp_path is not None
    try:
      yield mapped_buffer
      mapped_buffer.flush()
      mapped_buffer.close()
      fd_to_close, fd = fd, -1
      _apply_mode_and_close(fd_to_close, temp_path, existing_mode)
      temp_path.replace(pathlib.Path(path))
    except BaseException:
      try:
        if not mapped_buffer.closed:
          mapped_buffer.close()
      except BufferError as e:
        logging.warning(
            'Failed to close mmap for "%s" while unwinding exception: %s',
            temp_path,
            e,
        )
      finally:
        if fd >= 0:
          os.close(fd)
        _unlink_quietly(temp_path)
      raise
  else:
    buffer = bytearray(size)
    yield buffer
    if path is not None:
      write_file_atomically(path, buffer)


def _get_mmap_offset_and_length(
    buffer: Any,
) -> tuple[mmap.mmap | None, int, int]:
  """Returns the underlying mmap, offset, and length for a buffer."""
  if isinstance(buffer, mmap.mmap):
    return buffer, 0, buffer.size()

  # Find the root mmap object if it exists.
  try:
    mv = memoryview(buffer)
  except TypeError:
    return None, 0, 0

  root = mv
  while isinstance(root, memoryview):
    root = root.obj

  if not isinstance(root, mmap.mmap):
    return None, 0, 0

  try:
    # We use ctypes to get the memory address of the buffers.
    root_addr = ctypes.addressof(ctypes.c_char.from_buffer(root))
    slice_addr = ctypes.addressof(ctypes.c_char.from_buffer(mv))
    return root, slice_addr - root_addr, mv.nbytes
  except (TypeError, ValueError):
    return None, 0, 0


def advise_sequential(buffer: Any, offset: int = 0, length: int = 0):
  """Advises the kernel that the `buffer` will be read sequentially.

  Args:
    buffer: The buffer to set `MADV_SEQUENTIAL` on.
    offset: The offset into the buffer to start from.
    length: The length of the chunk to advise on. If 0, the entire buffer from
      `offset` is used.
  """
  m, m_offset, m_length = _get_mmap_offset_and_length(buffer)
  if m is not None and hasattr(m, 'madvise'):
    if length == 0:
      length = m_length - offset

    # Linux requires page alignment for madvise.
    # For MADV_SEQUENTIAL, we can be more liberal and include partial pages.
    start = m_offset + offset
    end = start + length
    aligned_start = start & ~(mmap.PAGESIZE - 1)
    aligned_end = (end + mmap.PAGESIZE - 1) & ~(mmap.PAGESIZE - 1)

    try:
      m.madvise(
          mmap.MADV_SEQUENTIAL, aligned_start, aligned_end - aligned_start
      )
    except (OSError, ValueError) as e:
      logging.warning('Failed to set MADV_SEQUENTIAL: %s', e)


def advise_dont_need(buffer: Any, offset: int = 0, length: int = 0):
  """Advises the kernel that the `buffer` is no longer needed.

  Args:
    buffer: The buffer to set `MADV_DONTNEED` on.
    offset: The offset into the buffer to start from.
    length: The length of the chunk to advise on. If 0, the entire buffer from
      `offset` is used.
  """
  m, m_offset, m_length = _get_mmap_offset_and_length(buffer)
  if m is not None and hasattr(m, 'madvise'):
    if length == 0:
      length = m_length - offset

    # Linux requires page alignment for madvise.
    # For MADV_DONTNEED, we MUST stay within the requested range to avoid
    # reclaiming memory that might still be needed by adjacent tensors sharing
    # pages.
    start = m_offset + offset
    end = start + length
    aligned_start = (start + mmap.PAGESIZE - 1) & ~(mmap.PAGESIZE - 1)
    aligned_end = end & ~(mmap.PAGESIZE - 1)

    if aligned_end > aligned_start:
      try:
        m.madvise(
            mmap.MADV_DONTNEED, aligned_start, aligned_end - aligned_start
        )
      except (OSError, ValueError) as e:
        logging.warning('Failed to set MADV_DONTNEED: %s', e)
