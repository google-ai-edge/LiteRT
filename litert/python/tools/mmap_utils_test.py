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
"""Test mmap_utils with both local and non-local filesystems."""

import logging
import mmap
import os
import pathlib
import stat
import sys
import tempfile
from unittest import mock

import os # import gfile
from absl.testing import absltest as googletest
from litert.python.tools import mmap_utils


# A `tuple[event: str, exception: Exception]` that will be used by
# `_sys_audit_hook` to raise the given `exception` the next time an `event` is
# detected.
_SYS_AUDIT_HOOK_RAISE_ON_NEXT = None


def _sys_audit_hook(event: str, *_):
  global _SYS_AUDIT_HOOK_RAISE_ON_NEXT
  if (
      _SYS_AUDIT_HOOK_RAISE_ON_NEXT is not None
      and event == _SYS_AUDIT_HOOK_RAISE_ON_NEXT[0]
  ):
    exception = _SYS_AUDIT_HOOK_RAISE_ON_NEXT[1]
    _SYS_AUDIT_HOOK_RAISE_ON_NEXT = None
    raise exception

sys.addaudithook(_sys_audit_hook)


class MmapUtilsTest(googletest.TestCase):

  _temp_dir: str
  _mappable_path: str
  _test_data: bytes = (
      b'Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod'
      b' tempor incididunt ut labore et dolore magna aliqua.'
  )

  def _raise_on_next_event(self, event: str, exception: Exception):
    global _SYS_AUDIT_HOOK_RAISE_ON_NEXT
    _SYS_AUDIT_HOOK_RAISE_ON_NEXT = (event, exception)

  def setUp(self):
    super().setUp()
    self._temp_dir = tempfile.mkdtemp()
    logging.info('Created test directory "%s".', self._temp_dir)

    # Create a regular binary file containing the test data.
    self._mappable_path = os.path.join(self._temp_dir, 'mappable_file')
    with open(self._mappable_path, 'wb') as f:
      f.write(self._test_data)

  def test_get_mapped_buffer_new_mappable_file(self):
    path = os.path.join(self._temp_dir, 'new_mappable_file')
    buffer = mmap_utils.get_mapped_buffer(path, len(self._test_data))
    self.assertLen(buffer, len(self._test_data))
    buffer[:] = self._test_data
    buffer.flush()

    with open(path, 'rb') as f:
      self.assertEqual(self._test_data, f.read())

  def test_get_mapped_buffer_existing_mappable_file(self):
    data_reversed = bytes(reversed(self._test_data))
    buffer = mmap_utils.get_mapped_buffer(
        self._mappable_path, len(self._test_data)
    )
    self.assertEqual(self._test_data, buffer[:])
    buffer[:] = data_reversed
    buffer.flush()

    with open(self._mappable_path, 'rb') as f:
      self.assertEqual(data_reversed, f.read())

  def test_get_mapped_buffer_existing_non_mappable_file(self):
    # Make the next call to `mmap.mmap` fails.
    self._raise_on_next_event('mmap.__new__', OSError())

    with self.assertRaises(OSError):
      mmap_utils.get_mapped_buffer(
          self._mappable_path, len(self._test_data)
      )

  def test_get_mapped_buffer_or_none_new_mappable_file(self):
    path = os.path.join(self._temp_dir, 'new_mappable_file')
    buffer = mmap_utils.get_mapped_buffer_or_none(path, len(self._test_data))
    self.assertIsNotNone((buffer))
    self.assertLen(buffer, len(self._test_data))
    buffer[:] = self._test_data
    buffer.flush()

    with open(path, 'rb') as f:
      self.assertEqual(self._test_data, f.read())

  def test_get_mapped_buffer_or_none_existing_mappable_file(self):
    data_reversed = bytes(reversed(self._test_data))
    buffer = mmap_utils.get_mapped_buffer_or_none(
        self._mappable_path, len(self._test_data)
    )
    self.assertIsNotNone((buffer))
    self.assertEqual(self._test_data, buffer[:])
    buffer[:] = data_reversed
    buffer.flush()

    with open(self._mappable_path, 'rb') as f:
      self.assertEqual(data_reversed, f.read())

  def test_get_mapped_buffer_or_none_existing_non_mappable_file(self):
    # Make the next call to `mmap.mmap` fails.
    self._raise_on_next_event('mmap.__new__', OSError())

    self.assertIsNone(
        mmap_utils.get_mapped_buffer_or_none(
            self._mappable_path, len(self._test_data)
        )
    )

  def test_get_file_contents_mappable_file(self):
    # Get whole file.
    self.assertEqual(
        self._test_data, mmap_utils.get_file_contents(self._mappable_path)
    )

    # Get with an offset.
    self.assertEqual(
        self._test_data[10:],
        mmap_utils.get_file_contents(self._mappable_path, offset=10),
    )

    # Get with offset and size.
    self.assertEqual(
        self._test_data[10:20],
        mmap_utils.get_file_contents(self._mappable_path, offset=10, size=10),
    )

  def test_get_file_contents_non_mappable_file(self):
    # Make the next call to `mmap.mmap` fails.
    self._raise_on_next_event('mmap.__new__', OSError())

    self.assertEqual(
        self._test_data, mmap_utils.get_file_contents(self._mappable_path)
    )

    # Get with an offset.
    self._raise_on_next_event('mmap.__new__', OSError())
    self.assertEqual(
        self._test_data[10:],
        mmap_utils.get_file_contents(self._mappable_path, offset=10),
    )

    # Get with offset and size.
    self._raise_on_next_event('mmap.__new__', OSError())
    self.assertEqual(
        self._test_data[10:20],
        mmap_utils.get_file_contents(self._mappable_path, offset=10, size=10),
    )

  def test_get_file_contents_os_open_fails_once(self):
    # Make the next call to `os.open` fail.
    self._raise_on_next_event('open', OSError())

    self.assertEqual(
        self._test_data, mmap_utils.get_file_contents(self._mappable_path)
    )

    # Get with an offset.
    self._raise_on_next_event('open', OSError())
    self.assertEqual(
        self._test_data[10:],
        mmap_utils.get_file_contents(self._mappable_path, offset=10),
    )

    # Get with offset and size.
    self._raise_on_next_event('open', OSError())
    self.assertEqual(
        self._test_data[10:20],
        mmap_utils.get_file_contents(self._mappable_path, offset=10, size=10),
    )

  def test_set_file_contents_mappable_file(self):
    mmap_utils.set_file_contents(self._mappable_path, self._test_data)
    with open(self._mappable_path, 'rb') as f:
      self.assertEqual(self._test_data, f.read())

    # Set with an offset.
    mmap_utils.set_file_contents(
        self._mappable_path, self._test_data, offset=10
    )
    with open(self._mappable_path, 'rb') as f:
      f.seek(10)
      self.assertEqual(self._test_data, f.read())

  def test_set_file_contents_non_mappable_file(self):
    # Make the next call to `mmap.mmap` fails.
    self._raise_on_next_event('mmap.__new__', OSError())

    mmap_utils.set_file_contents(self._mappable_path, self._test_data)
    with open(self._mappable_path, 'rb') as f:
      self.assertEqual(self._test_data, f.read())

    # Set with an offset.
    self._raise_on_next_event('mmap.__new__', OSError())
    mmap_utils.set_file_contents(
        self._mappable_path, self._test_data, offset=10
    )
    with open(self._mappable_path, 'rb') as f:
      f.seek(10)
      self.assertEqual(self._test_data, f.read())

  def test_advise_sequential_mmap(self):
    buffer = mmap_utils.get_mapped_buffer(
        self._mappable_path, len(self._test_data)
    )
    # This should not raise any exception.
    mmap_utils.advise_sequential(buffer)

  def test_advise_sequential_memoryview_mmap(self):
    buffer = mmap_utils.get_file_contents(self._mappable_path)
    self.assertIsInstance(buffer, memoryview)
    # This should not raise any exception.
    mmap_utils.advise_sequential(buffer)

  def test_advise_sequential_non_mmap(self):
    buffer = bytearray(self._test_data)
    # This should not raise any exception and should just return.
    mmap_utils.advise_sequential(buffer)

  def test_advise_sequential_bytearray(self):
    # bytearray supports the buffer protocol but is not a memoryview.
    buffer = bytearray(self._test_data)
    # This should not raise any exception.
    mmap_utils.advise_sequential(buffer)

  def test_advise_sequential_nested_memoryview(self):
    buffer = mmap_utils.get_file_contents(self._mappable_path)
    nested_buffer = memoryview(buffer)
    # This should not raise any exception.
    mmap_utils.advise_sequential(nested_buffer)

  def test_advise_dont_need_mmap(self):
    buffer = mmap_utils.get_mapped_buffer(
        self._mappable_path, len(self._test_data)
    )
    # This should not raise any exception.
    mmap_utils.advise_dont_need(buffer, 0, len(self._test_data))

  def test_advise_dont_need_memoryview_mmap(self):
    buffer = mmap_utils.get_file_contents(self._mappable_path)
    self.assertIsInstance(buffer, memoryview)
    # This should not raise any exception.
    mmap_utils.advise_dont_need(buffer, 0, len(self._test_data))

  def test_advise_dont_need_memoryview_slice(self):
    content = b'0123456789' * 10
    path = self.create_tempfile(content=content).full_path
    mv = mmap_utils.get_file_contents(path)
    # Create a slice
    slice_offset = 25
    slice_length = 10
    mv_slice = mv[slice_offset : slice_offset + slice_length]

    try:
      # This should not raise any exceptions and should correctly call
      # m.madvise with inferred offset=25 and length=10.
      mmap_utils.advise_dont_need(mv_slice)

      # Test with explicit offset relative to slice
      # This should result in m.madvise(MADV_DONTNEED, 25 + 2, 5)
      mmap_utils.advise_dont_need(mv_slice, offset=2, length=5)
    finally:
      mv_slice.release()
      mv.release()

  def test_advise_sequential_memoryview_slice(self):
    content = b'0123456789' * 10
    path = self.create_tempfile(content=content).full_path
    mv = mmap_utils.get_file_contents(path)
    slice_offset = 25
    mv_slice = mv[slice_offset:]
    try:
      # This should not raise any exceptions.
      mmap_utils.advise_sequential(mv_slice)
    finally:
      mv_slice.release()
      mv.release()

  def test_advise_dont_need_non_mmap(self):
    buffer = bytearray(self._test_data)
    # This should not raise any exception and should just return.
    mmap_utils.advise_dont_need(buffer)

  def _list_temp_files(self, directory: str) -> list[str]:
    return [
        name for name in os.listdir(directory) if '.tmp_' in name
    ]

  def _default_file_mode(self) -> int:
    return stat.S_IMODE(os.stat(self._mappable_path).st_mode)

  def test_write_file_atomically_new_file_uses_default_permissions(self):
    path = os.path.join(self._temp_dir, 'atomic_new_file')

    mmap_utils.write_file_atomically(path, self._test_data)

    with open(path, 'rb') as f:
      self.assertEqual(self._test_data, f.read())
    self.assertEqual(
        stat.S_IMODE(os.stat(path).st_mode), self._default_file_mode()
    )
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_write_file_atomically_preserves_existing_permissions(self):
    for mode in (0o640, 0o444):
      with self.subTest(mode=oct(mode)):
        path = os.path.join(self._temp_dir, f'atomic_existing_{mode:o}')
        with open(path, 'wb') as f:
          f.write(b'old')
        os.chmod(path, mode)

        mmap_utils.write_file_atomically(path, self._test_data)

        with open(path, 'rb') as f:
          self.assertEqual(self._test_data, f.read())
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), mode)
        self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_get_file_contents_closes_fd(self):
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    orig_open_fn = os.open
    real_close = os.close

    def _record_open_fd(*args, **kwargs):
      fd = orig_open_fn(*args, **kwargs)
      opened_fds.append(fd)
      return fd

    def _recording_close(fd):
      closed_fds.append(fd)
      return real_close(fd)

    with (
        mock.patch.object(os, 'open', side_effect=_record_open_fd),
        mock.patch.object(os, 'close', side_effect=_recording_close),
    ):
      mv = mmap_utils.get_file_contents(self._mappable_path)
      try:
        self.assertEqual(mv, self._test_data)
      finally:
        mv.release()

    self.assertLen(opened_fds, 1)
    self.assertEqual(closed_fds, opened_fds)

  def test_write_file_atomically_falls_back_when_sibling_temp_unavailable(self):
    path = os.path.join(self._temp_dir, 'atomic_fallback_file')
    with mock.patch.object(
        mmap_utils,
        '_create_sibling_temp_file',
        return_value=None,
        autospec=True,
    ):
      mmap_utils.write_file_atomically(path, self._test_data)

    with open(path, 'rb') as f:
      self.assertEqual(self._test_data, f.read())
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_write_file_atomically_cleans_up_temp_and_preserves_file_on_error(
      self,
  ):
    sentinel = b'original_sentinel_bytes'
    path = os.path.join(self._temp_dir, 'atomic_error_file')
    with open(path, 'wb') as f:
      f.write(sentinel)

    with mock.patch.object(
        mmap_utils,
        '_write_data_to_fd',
        side_effect=OSError('disk full'),
        autospec=True,
    ):
      with self.assertRaisesRegex(OSError, 'disk full'):
        mmap_utils.write_file_atomically(path, self._test_data)

    with open(path, 'rb') as f:
      self.assertEqual(f.read(), sentinel)
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_writers_no_double_close_on_fchmod_error(self):
    def _write_via_buffer(path: str) -> None:
      with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
        buf[:] = self._test_data

    writers = (
        (
            'write_file_atomically',
            lambda p: mmap_utils.write_file_atomically(p, self._test_data),
        ),
        ('atomic_mapped_buffer', _write_via_buffer),
    )
    for name, writer in writers:
      with self.subTest(writer=name):
        path = os.path.join(self._temp_dir, f'{name}_fchmod_error')
        with open(path, 'wb') as f:
          f.write(b'sentinel')
        os.chmod(path, 0o640)

        with mock.patch.object(
            os, 'fchmod', side_effect=OSError('fchmod failed'), autospec=True
        ):
          with self.assertRaisesRegex(OSError, 'fchmod failed'):
            writer(path)

        with open(path, 'rb') as f:
          self.assertEqual(f.read(), b'sentinel')
        self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_none_path_yields_bytearray(self):
    with mmap_utils.atomic_mapped_buffer(None, len(self._test_data)) as buf:
      self.assertIsInstance(buf, bytearray)
      buf[:] = self._test_data
    self.assertEqual(bytes(buf), self._test_data)

  def test_atomic_mapped_buffer_local_mmap_persists_atomically(self):
    sentinel = b'sentinel_before_commit'
    for mode in (0o640, 0o444):
      with self.subTest(mode=oct(mode)):
        path = os.path.join(self._temp_dir, f'atomic_mmap_{mode:o}')
        with open(path, 'wb') as f:
          f.write(sentinel)
        os.chmod(path, mode)

        with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
          self.assertIsInstance(buf, mmap.mmap)
          buf[:] = self._test_data
          # Destination must remain untouched until the context exits cleanly.
          with open(path, 'rb') as f:
            self.assertEqual(f.read(), sentinel)

        self.assertTrue(buf.closed)
        with open(path, 'rb') as f:
          self.assertEqual(f.read(), self._test_data)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), mode)
        self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_new_file_uses_default_permissions(self):
    path = os.path.join(self._temp_dir, 'atomic_mmap_new_file')

    with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
      self.assertIsInstance(buf, mmap.mmap)
      buf[:] = self._test_data

    self.assertEqual(
        stat.S_IMODE(os.stat(path).st_mode), self._default_file_mode()
    )
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_cleans_up_on_body_error(self):
    sentinel = b'keep_me_intact'
    path = os.path.join(self._temp_dir, 'atomic_mmap_body_error')
    with open(path, 'wb') as f:
      f.write(sentinel)

    with self.assertRaisesRegex(RuntimeError, 'boom'):
      with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
        buf[:4] = b'abcd'
        raise RuntimeError('boom')

    with open(path, 'rb') as f:
      self.assertEqual(f.read(), sentinel)
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_body_error_not_masked_by_live_memoryview(self):
    sentinel = b'keep_me_with_mv'
    path = os.path.join(self._temp_dir, 'atomic_mmap_mv_error')
    with open(path, 'wb') as f:
      f.write(sentinel)

    mv = None
    try:
      with self.assertRaisesRegex(RuntimeError, 'original error'):
        with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
          mv = memoryview(buf)
          raise RuntimeError('original error')
    finally:
      if mv is not None:
        mv.release()

    with open(path, 'rb') as f:
      self.assertEqual(f.read(), sentinel)
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_cleans_up_on_replace_error(self):
    sentinel = b'keep_me_on_replace_err'
    path = os.path.join(self._temp_dir, 'atomic_mmap_replace_error')
    with open(path, 'wb') as f:
      f.write(sentinel)

    with mock.patch.object(
        pathlib.Path,
        'replace',
        side_effect=OSError('rename failed'),
        autospec=True,
    ):
      with self.assertRaisesRegex(OSError, 'rename failed'):
        with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
          buf[:] = self._test_data

    with open(path, 'rb') as f:
      self.assertEqual(f.read(), sentinel)
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_falls_back_when_mmap_returns_none(self):
    path = os.path.join(self._temp_dir, 'atomic_mmap_fallback')
    self._raise_on_next_event('mmap.__new__', OSError())
    with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
      self.assertIsInstance(buf, bytearray)
      # The empty temp file must already be cleaned up before yielding so a
      # subsequent allocation or body error cannot leak it.
      self.assertEmpty(self._list_temp_files(self._temp_dir))
      buf[:] = self._test_data

    with open(path, 'rb') as f:
      self.assertEqual(f.read(), self._test_data)
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_falls_back_when_sibling_temp_unavailable(self):
    path = os.path.join(self._temp_dir, 'atomic_no_temp_fallback')
    with mock.patch.object(
        mmap_utils,
        '_create_sibling_temp_file',
        return_value=None,
        autospec=True,
    ):
      with mmap_utils.atomic_mapped_buffer(path, len(self._test_data)) as buf:
        self.assertIsInstance(buf, bytearray)
        buf[:] = self._test_data

    with open(path, 'rb') as f:
      self.assertEqual(f.read(), self._test_data)
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_get_mapped_buffer_or_none_zero_size_returns_none(self):
    path = os.path.join(self._temp_dir, 'empty_mapped_file')
    self.assertIsNone(mmap_utils.get_mapped_buffer_or_none(path, 0))

  def test_write_file_atomically_empty_data_succeeds(self):
    path = os.path.join(self._temp_dir, 'atomic_empty_file')
    mmap_utils.write_file_atomically(path, b'')
    with open(path, 'rb') as f:
      self.assertEqual(f.read(), b'')
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_atomic_mapped_buffer_zero_size_succeeds(self):
    path = os.path.join(self._temp_dir, 'atomic_zero_size_buffer')
    with mmap_utils.atomic_mapped_buffer(path, 0) as buf:
      self.assertIsInstance(buf, bytearray)
      self.assertEmpty(buf)
    with open(path, 'rb') as f:
      self.assertEqual(f.read(), b'')
    self.assertEmpty(self._list_temp_files(self._temp_dir))

  def test_create_sibling_temp_file_existing_file_uses_0600_initially(self):
    path = os.path.join(self._temp_dir, 'restricted_existing_file')
    with open(path, 'wb') as f:
      f.write(b'secret')
    os.chmod(path, 0o640)

    orig_open_fn = os.open
    observed_modes: list[int] = []

    def _record_open_mode(file_path, flags, mode=0o777, *args, **kwargs):
      observed_modes.append(mode)
      return orig_open_fn(file_path, flags, mode, *args, **kwargs)

    with mock.patch.object(os, 'open', side_effect=_record_open_mode):
      temp_info = mmap_utils._create_sibling_temp_file(path)

    self.assertIsNotNone(temp_info)
    fd, temp_path, existing_mode = temp_info
    try:
      self.assertEqual(observed_modes, [0o600])
      self.assertEqual(stat.S_IMODE(os.fstat(fd).st_mode), 0o600)
      self.assertEqual(existing_mode, 0o640)
    finally:
      os.close(fd)
      temp_path.unlink(missing_ok=True)

  def test_create_sibling_temp_file_returns_none_for_missing_dir(self):
    missing_path = os.path.join(self._temp_dir, 'missing_dir', 'file')
    self.assertIsNone(mmap_utils._create_sibling_temp_file(missing_path))

  def test_write_file_atomically_replacing_symlink_does_not_copy_target_mode(
      self,
  ):
    target_path = os.path.join(self._temp_dir, 'symlink_target')
    with open(target_path, 'wb') as f:
      f.write(b'target')
    os.chmod(target_path, 0o444)

    link_path = os.path.join(self._temp_dir, 'link_to_replace')
    os.symlink(target_path, link_path)

    mmap_utils.write_file_atomically(link_path, self._test_data)

    self.assertFalse(os.path.islink(link_path))
    self.assertEqual(
        stat.S_IMODE(os.stat(link_path).st_mode), self._default_file_mode()
    )
    # Original symlink target must remain unmodified.
    with open(target_path, 'rb') as f:
      self.assertEqual(f.read(), b'target')

  def test_write_file_atomically_raises_on_readonly_local_dir(self):
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
      self.skipTest('Root bypasses 0o555 directory permissions.')
    ro_dir = os.path.join(self._temp_dir, 'ro_dir')
    os.mkdir(ro_dir)
    path = os.path.join(ro_dir, 'existing_file')
    with open(path, 'wb') as f:
      f.write(b'sentinel')
    os.chmod(ro_dir, 0o555)
    try:
      with self.assertRaises(PermissionError):
        mmap_utils.write_file_atomically(path, self._test_data)
      with open(path, 'rb') as f:
        self.assertEqual(f.read(), b'sentinel')
    finally:
      os.chmod(ro_dir, 0o755)


if __name__ == '__main__':
  googletest.main()
