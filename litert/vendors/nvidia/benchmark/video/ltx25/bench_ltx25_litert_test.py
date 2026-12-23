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

import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import logging
import os
import shutil
import statistics
import struct
import sys
import tempfile
import time
import types
from typing import Any
import unittest
from unittest import mock
import wave
import zlib

from litert.vendors.nvidia.benchmark.video.ltx25 import bench_ltx25_litert
from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import report
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import run as run_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing
from litert.vendors.nvidia.benchmark.video.ltx25 import vram as vram_mod

_PIXEL_LIBS_AVAILABLE = (
    importlib.util.find_spec('numpy') is not None
    and importlib.util.find_spec('PIL') is not None
)

_COLD_STDERR_SAMPLE = (
    'INFO: [compiled_model.cc:1161] NPU JIT compilation caching enabled with'
    ' cache dir: <cache_dir>\n'
    'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
    ' 1.8.1.40 (headers 1.7.1.116) library=<sdk>/lib/libtensorrt_rtx.so.1.8.1\n'
    'INFO: [compiler_plugin.cc:2594] NVIDIA TensorRT-RTX compiling partition'
    ' 1/1 with 512 ops\n'
    'INFO: [tensorrt_logger.h:35] TensorRT: Engine generation completed in'
    ' 18.5 seconds.\n'
    'INFO: [compiler_plugin.cc:1190] NVIDIA TensorRT-RTX persisted AOT'
    ' artifact 1/1: artifact_bytes=1024 path=<cache_dir>/nvidia/aot/'
    'part0.bin\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact'
    ' for tensorrt_partition_0 (path=<cache_dir>/nvidia/aot/part0.bin)\n'
    'I0000 00:00:1797024843.980826 1369899 ltx_factory.cc:142] OMNI_NPU_GRAPH'
    ' {"name":"ltx25_textenc_0","fully_accelerated":false}\n'
)

_WARM_STDERR_SAMPLE = (
    'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
    ' 1.8.1.40 (headers 1.7.1.116) library=<sdk>/lib/libtensorrt_rtx.so.1.8.1\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact'
    ' for tensorrt_partition_0 (path=<cache_dir>/nvidia/aot/part0.bin)\n'
    'I0000 00:00:1797028856.123883 580868 ltx_factory.cc:177] OMNI_NPU_GRAPH'
    ' {"name":"ltx25_textenc_0","fully_accelerated":true}\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact'
    ' for tensorrt_partition_1 (path=<cache_dir>/nvidia/aot/part1.bin)\n'
    'I0000 00:00:1797028857.634446 580868 ltx_factory.cc:177] OMNI_NPU_GRAPH'
    ' {"name":"ltx25_dit_0","fully_accelerated":true}\n'
)


def _write_fast_inputs(
    directory: str, profile: protocol.Profile, k: int = 8
) -> dict[str, Any]:
  """Writes a valid inputs directory for any profile using stdlib only."""
  os.makedirs(directory, exist_ok=True)
  shutil.copyfile(
      testing.PROMPTS_PATH, os.path.join(directory, protocol.PROMPTS_NAME)
  )
  for filename, shape in protocol.expected_noise_shapes(profile, k).items():
    count = 1
    for dim in shape:
      count *= dim
    protocol.write_npy(
        os.path.join(directory, filename), '<f4', shape, bytes(count * 4)
    )
  entries = [
      protocol.manifest_entry(directory, protocol.PROMPTS_NAME, 'prompts')
  ]
  for filename in protocol.NOISE_FILES:
    entries.append(protocol.manifest_entry(directory, filename, 'noise'))
  manifest = protocol.build_manifest(
      profile, k, entries, tools={'test': 'fast'}
  )
  protocol.write_manifest(directory, manifest)
  return manifest


def _decode_rgb_png_stdlib(path: str) -> list[int]:
  """Minimal stdlib decoder for unfiltered 8-bit RGB PNGs (for unit tests)."""
  with open(path, 'rb') as f:
    raw = f.read()
  pos = 8
  width = 0
  height = 0
  idat = bytearray()
  while pos < len(raw):
    length = struct.unpack('>I', raw[pos : pos + 4])[0]
    kind = raw[pos + 4 : pos + 8]
    data = raw[pos + 8 : pos + 8 + length]
    pos += 12 + length
    if kind == b'IHDR':
      width, height = struct.unpack('>II', data[:8])
    elif kind == b'IDAT':
      idat.extend(data)
    elif kind == b'IEND':
      break
  uncompressed = zlib.decompress(bytes(idat))
  stride = 1 + width * 3
  pixels: list[int] = []
  for y in range(height):
    row = uncompressed[y * stride : (y + 1) * stride]
    pixels.extend(row[1:])
  return pixels


def _fake_pixel_modules() -> dict[str, Any]:
  """Minimal fake `numpy` and `PIL.Image` modules for stdlib unit tests."""

  class _FakeArray:

    def __init__(self, vals: list[int]):
      self._vals = vals
      self.size = len(vals)

    def astype(self, unused_dtype: Any) -> '_FakeArray':
      return _FakeArray(list(self._vals))

    def sum(self) -> int:
      return sum(self._vals)

    def min(self) -> int:
      return min(self._vals)

    def max(self) -> int:
      return max(self._vals)

    def __mul__(self, other: '_FakeArray') -> '_FakeArray':
      return _FakeArray([a * b for a, b in zip(self._vals, other._vals)])

  class _FakeImage:

    def __init__(self, path: str):
      self._path = path

    def __enter__(self) -> '_FakeImage':
      return self

    def __exit__(self, *unused_exc: Any) -> None:
      return None

    def convert(self, unused_mode: str) -> list[int]:
      return _decode_rgb_png_stdlib(self._path)

  fake_np = types.ModuleType('numpy')
  setattr(fake_np, 'uint8', int)
  setattr(fake_np, 'int64', int)
  setattr(fake_np, 'asarray', lambda vals, dtype=None: _FakeArray(list(vals)))

  fake_pil = types.ModuleType('PIL')
  fake_pil_image = types.ModuleType('PIL.Image')
  setattr(fake_pil_image, 'open', _FakeImage)
  setattr(fake_pil, 'Image', fake_pil_image)
  return {'numpy': fake_np, 'PIL': fake_pil, 'PIL.Image': fake_pil_image}


class ParseMarkerLinesTest(unittest.TestCase):

  def test_parse_timing_config_and_stage_bare_and_prefixed(self):
    timing_obj = {'schema_version': 0, 'seed': 1}
    config_obj = {'model_name': 'ltx25', 'backend': 'npu'}
    stage_line = 'OMNI_T2V_STAGE {"clip":0,"stage":"stage1_text"}'
    prefix = 'I0000 00:00:01.000 123 runner.cc:42] '

    self.assertEqual(
        timing_obj,
        bench_ltx25_litert.parse_timing_line(
            'OMNI_T2V_TIMING ' + json.dumps(timing_obj) + '\n'
        ),
    )
    self.assertEqual(
        timing_obj,
        bench_ltx25_litert.parse_timing_line(
            prefix + 'OMNI_T2V_TIMING ' + json.dumps(timing_obj)
        ),
    )
    self.assertEqual(
        config_obj,
        bench_ltx25_litert.parse_config_line(
            prefix + 'OMNI_T2V_CONFIG ' + json.dumps(config_obj)
        ),
    )
    self.assertEqual(
        stage_line,
        bench_ltx25_litert.parse_stage_line(stage_line + '\n'),
    )
    self.assertEqual(
        prefix + stage_line,
        bench_ltx25_litert.parse_stage_line(prefix + stage_line + '\r\n'),
    )

  def test_marker_word_boundaries_and_decoys(self):
    for line in (
        '',
        'Saved clip to outputs/clip_000',
        'INFO: OMNI_T2V_TIMING_ENABLED=1',
        'INFO: OMNI_T2V_CONFIG_PATH=/tmp/c.json',
        'INFO: OMNI_T2V_STAGE_MODE=verbose',
        'xOMNI_T2V_TIMING {"seed":0}',
        '"OMNI_T2V_TIMING" {"seed":0}',
        'OMNI_T2V_TIMING{"seed":0}',
    ):
      with self.subTest(line=line):
        self.assertIsNone(bench_ltx25_litert.parse_timing_line(line))
        self.assertIsNone(bench_ltx25_litert.parse_config_line(line))
        self.assertIsNone(bench_ltx25_litert.parse_stage_line(line))
        self.assertIsNone(bench_ltx25_litert.MARKER_PATTERN.search(line))

  def test_first_marker_decides(self):
    timing = (
        'OMNI_T2V_TIMING {"seed":0,"note":"see OMNI_T2V_CONFIG and'
        ' OMNI_T2V_STAGE"}'
    )
    self.assertIsNotNone(bench_ltx25_litert.parse_timing_line(timing))
    self.assertIsNone(bench_ltx25_litert.parse_config_line(timing))
    self.assertIsNone(bench_ltx25_litert.parse_stage_line(timing))

    config = (
        'OMNI_T2V_CONFIG {"note":"emits OMNI_T2V_TIMING and OMNI_T2V_STAGE"}'
    )
    self.assertIsNotNone(bench_ltx25_litert.parse_config_line(config))
    self.assertIsNone(bench_ltx25_litert.parse_timing_line(config))
    self.assertIsNone(bench_ltx25_litert.parse_stage_line(config))

    stage = 'OMNI_T2V_STAGE {"note":"before OMNI_T2V_TIMING {}"}'
    self.assertEqual(stage, bench_ltx25_litert.parse_stage_line(stage))
    self.assertIsNone(bench_ltx25_litert.parse_timing_line(stage))
    self.assertIsNone(bench_ltx25_litert.parse_config_line(stage))

  def test_malformed_and_non_object_payloads_raise(self):
    with self.assertRaisesRegex(ValueError, 'not JSON'):
      bench_ltx25_litert.parse_timing_line('OMNI_T2V_TIMING {"seed":')
    with self.assertRaisesRegex(ValueError, 'not an object'):
      bench_ltx25_litert.parse_config_line('OMNI_T2V_CONFIG [1, 2]')


class RunnerProfileAndArgvTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def _write_json(self, name: str, text: str) -> str:
    path = os.path.join(self.tmp, name)
    with open(path, 'w', encoding='utf-8') as f:
      f.write(text)
    return path

  def test_load_runner_profile_valid_with_and_without_output(self):
    p1 = self._write_json(
        'p1.json',
        json.dumps({'argv': ['--m={model_path}', '--o={output_dir}']}),
    )
    argv, output = bench_ltx25_litert.load_runner_profile(p1)
    self.assertEqual(('--m={model_path}', '--o={output_dir}'), argv)
    self.assertEqual(protocol.DEFAULT_RUNNER_OUTPUT, output)

    p2 = self._write_json(
        'p2.json',
        json.dumps({
            'argv': ['--m={model_path}', '--o={output_dir}'],
            'output': '{out_dir}/custom_dir',
        }),
    )
    argv2, output2 = bench_ltx25_litert.load_runner_profile(p2)
    self.assertEqual(('--m={model_path}', '--o={output_dir}'), argv2)
    self.assertEqual('{out_dir}/custom_dir', output2)

  def test_load_runner_profile_rejects_bad_files_and_placeholders(self):
    with self.assertRaisesRegex(ValueError, 'cannot read JSON'):
      bench_ltx25_litert.load_runner_profile(os.path.join(self.tmp, 'missing'))

    cases = (
        ('bad_json.json', '{not json', 'cannot read JSON'),
        ('nan_json.json', '{"argv":[],"x":NaN}', 'cannot read JSON'),
        ('overflow_json.json', '{"argv":[],"x":1e999}', 'cannot read JSON'),
        ('list.json', '[]', 'JSON object'),
        ('no_argv.json', '{"output":"{out_dir}/o"}', 'missing required key'),
        ('bad_argv.json', '{"argv":"--flag"}', 'list of strings'),
        ('bad_elem.json', '{"argv":[123]}', 'list of strings'),
        ('bad_output.json', '{"argv":[],"output":""}', 'non-empty string'),
        (
            'unknown_ph.json',
            '{"argv":["--x={nope}"]}',
            'unknown runner placeholder',
        ),
        (
            'unknown_out.json',
            '{"argv":[],"output":"{nope}"}',
            'unknown runner placeholder',
        ),
        (
            'circular.json',
            '{"argv":[],"output":"{output_dir}/x"}',
            'must not reference',
        ),
    )
    for name, content, regex in cases:
      with self.subTest(name=name):
        path = self._write_json(name, content)
        with self.assertRaisesRegex(ValueError, regex):
          bench_ltx25_litert.load_runner_profile(path)


class ScanRunnerStderrTest(unittest.TestCase):

  def test_cold_and_warm_stderr_and_warnings(self):
    info, warnings = bench_ltx25_litert.scan_runner_stderr(
        _COLD_STDERR_SAMPLE, 'cold'
    )
    self.assertEqual(
        {
            'runtime_version': '1.8.1.40',
            'headers_version': '1.7.1.116',
            'library': '<sdk>/lib/libtensorrt_rtx.so.1.8.1',
        },
        info['tensorrt_rtx'],
    )
    self.assertEqual(1, info['compiled_partitions'])
    self.assertEqual(18.5, info['engine_build_s'])
    self.assertEqual(1, info['aot_persisted'])
    self.assertEqual(1, info['aot_mapped'])
    self.assertEqual(
        ['NPU_GRAPH_NOT_FULLY_ACCELERATED:ltx25_textenc_0'], warnings
    )

    warm_info, warm_warnings = bench_ltx25_litert.scan_runner_stderr(
        _WARM_STDERR_SAMPLE, 'warm'
    )
    self.assertEqual([], warm_warnings)
    self.assertEqual(0, warm_info['compiled_partitions'])
    self.assertEqual(2, warm_info['aot_mapped'])
    self.assertEqual(
        ['ltx25_textenc_0', 'ltx25_dit_0'],
        [g['name'] for g in warm_info['graphs']],
    )

    _, warm_compiled_warnings = bench_ltx25_litert.scan_runner_stderr(
        _COLD_STDERR_SAMPLE, 'warm'
    )
    self.assertEqual(
        [
            'NPU_GRAPH_NOT_FULLY_ACCELERATED:ltx25_textenc_0',
            'WARM_RUN_COMPILED_PARTITIONS',
        ],
        warm_compiled_warnings,
    )

  def test_unreadable_graph_and_cuda_graph_cap_and_empty(self):
    cuda_lines = [
        f'INFO: [dispatch.cc:1] engine {i} uses CUDA graphs: yes'
        for i in range(60)
    ]
    text = '\n'.join(
        ['I0 x.cc:1] OMNI_NPU_GRAPH {"name":"broken",'] + cuda_lines
    )
    with self.assertLogs(level='WARNING') as logs:
      info, warnings = bench_ltx25_litert.scan_runner_stderr(text, 'cold')
    self.assertIn('unreadable OMNI_NPU_GRAPH line', '\n'.join(logs.output))
    self.assertEqual([], warnings)
    self.assertEqual(50, len(info['cuda_graph_lines']))
    self.assertEqual(cuda_lines[:50], info['cuda_graph_lines'])

    empty_info, empty_warnings = bench_ltx25_litert.scan_runner_stderr(
        '', 'warm'
    )
    self.assertEqual([], empty_warnings)
    self.assertIsNone(empty_info['tensorrt_rtx'])
    self.assertEqual(0, empty_info['compiled_partitions'])


class MediaStatsTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def test_wav_audio_stats_stereo_mono_and_silent(self):
    stereo_path = os.path.join(self.tmp, 'stereo.wav')
    # Stereo PCM16: +/-16384 alternating -> peak 0.5, rms 0.5 (-6.02 dBFS).
    testing.write_wav_pcm16(
        stereo_path, 48000, 2, [16384, -16384] * 100
    )
    st = bench_ltx25_litert.wav_audio_stats(stereo_path)
    self.assertTrue(st['finite'])
    self.assertAlmostEqual(0.5, st['peak'], places=6)
    self.assertAlmostEqual(-6.0206, st['rms_dbfs'], places=3)

    mono_path = os.path.join(self.tmp, 'mono.wav')
    testing.write_wav_pcm16(mono_path, 24000, 1, [8192, -8192] * 50)
    mn = bench_ltx25_litert.wav_audio_stats(mono_path)
    self.assertTrue(mn['finite'])
    self.assertAlmostEqual(0.25, mn['peak'], places=6)
    self.assertAlmostEqual(-12.0412, mn['rms_dbfs'], places=3)

    silent_path = os.path.join(self.tmp, 'silent.wav')
    testing.write_wav_pcm16(silent_path, 48000, 2, [0] * 100)
    si = bench_ltx25_litert.wav_audio_stats(silent_path)
    self.assertTrue(si['finite'])
    self.assertEqual(0.0, si['peak'])
    self.assertLess(si['rms_dbfs'], protocol.SILENCE_DBFS)
    # Must serialize as strict JSON (no -Infinity).
    json.dumps(si, allow_nan=False)

    # Exact -60.0 dBFS: 15625 stereo frames with frame 0 = (4096, 4096).
    exact60_path = os.path.join(self.tmp, 'exact60.wav')
    testing.write_wav_pcm16(
        exact60_path, 48000, 2, [4096, 4096] + [0] * (15624 * 2)
    )
    e60 = bench_ltx25_litert.wav_audio_stats(exact60_path)
    self.assertEqual(-60.0, e60['rms_dbfs'])
    self.assertEqual(4096.0 / 32768.0, e60['peak'])

  def test_wav_audio_stats_rejections(self):
    eight_bit = os.path.join(self.tmp, 'u8.wav')
    with wave.open(eight_bit, 'wb') as wf:
      wf.setnchannels(2)
      wf.setsampwidth(1)
      wf.setframerate(48000)
      wf.writeframes(bytes((128,)) * 32)
    with self.assertRaisesRegex(ValueError, '8-bit'):
      bench_ltx25_litert.wav_audio_stats(eight_bit)

    empty_wav = os.path.join(self.tmp, 'empty.wav')
    with wave.open(empty_wav, 'wb') as wf:
      wf.setnchannels(2)
      wf.setsampwidth(2)
      wf.setframerate(48000)
      wf.writeframes(b'')
    with self.assertRaisesRegex(ValueError, 'frames=0'):
      bench_ltx25_litert.wav_audio_stats(empty_wav)

    trunc_wav = os.path.join(self.tmp, 'trunc.wav')
    testing.write_wav_pcm16(trunc_wav, 48000, 2, [1000, -1000] * 40)
    with open(trunc_wav, 'r+b') as f:
      f.truncate(os.path.getsize(trunc_wav) - 12)
    with self.assertRaisesRegex(ValueError, 'truncated'):
      bench_ltx25_litert.wav_audio_stats(trunc_wav)

  def test_clip_pixel_stats_with_and_without_pixel_libs(self):
    f0 = os.path.join(self.tmp, 'frame_00000.png')
    f1 = os.path.join(self.tmp, 'frame_00001.png')
    testing.write_png_rgb(f0, 4, 4, lambda x, y: (0, 0, 0))
    testing.write_png_rgb(f1, 4, 4, lambda x, y: (200, 200, 200))

    # Simulate missing NumPy/Pillow.
    real_import = importlib.import_module

    def missing_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
      if name in ('numpy', 'PIL.Image'):
        raise ImportError(f'no {name}')
      return real_import(name, *args, **kwargs)

    with mock.patch.object(
        importlib, 'import_module', side_effect=missing_numpy
    ):
      self.assertIsNone(bench_ltx25_litert.clip_pixel_stats([f0, f1]))

    # Compute exact stats (real numpy/PIL if installed, else stdlib fakes).
    ctx: Any = (
        contextlib.nullcontext()
        if _PIXEL_LIBS_AVAILABLE
        else mock.patch.dict(sys.modules, _fake_pixel_modules())
    )
    with ctx:
      stats = bench_ltx25_litert.clip_pixel_stats([f0, f1])
    self.assertIsNotNone(stats)
    assert stats is not None
    self.assertAlmostEqual(100.0, stats['mean'], places=6)
    self.assertAlmostEqual(100.0, stats['std'], places=6)
    self.assertEqual(0, stats['min'])
    self.assertEqual(200, stats['max'])
    self.assertTrue(stats['finite'])


class BenchLtx25LitertTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.profile = protocol.make_profile(9, 64, 64, 24.0)
    self.inputs_dir = os.path.join(self.tmp, 'inputs dir')
    testing.write_tiny_inputs(self.inputs_dir, profile=self.profile, k=8)
    self.model_path = os.path.join(self.tmp, 'ltx25_model.bin')
    with open(self.model_path, 'wb') as f:
      f.write(b'not a real ltx25 bundle')
    self.out_dir = os.path.join(self.tmp, 'runs', 'run a')
    self.cache_dir = os.path.join(self.tmp, 'cache', 'config a')
    root = logging.getLogger()
    self.addCleanup(self._restore_logging, list(root.handlers), root.level)

  def _restore_logging(self, handlers: list[logging.Handler], level: int):
    root = logging.getLogger()
    for handler in list(root.handlers):
      if handler not in handlers:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)

  def argv(self, *extra: str, cache_state: str = 'cold') -> list[str]:
    runner = testing.program_argv('fake_t2v_runner')
    argv = ['--runner', runner[-1]]
    for element in runner[:-1]:
      argv += ['--runner_prefix', element]
    for element in testing.program_argv('fake_nvidia_smi'):
      argv += ['--nvidia_smi_cmd', element]
    return argv + [
        '--model_path', self.model_path,
        '--inputs_dir', self.inputs_dir,
        '--out_dir', self.out_dir,
        '--runner_cache_dir', self.cache_dir,
        '--cache_state', cache_state,
        '--env_name', 'test',
        '--vram_interval_ms', '20',
        *extra,
    ]  # pyformat: disable

  def run_main(self, argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = bench_ltx25_litert.main(argv)
    return status, stdout.getvalue(), stderr.getvalue()

  def result(self, out_dir: str | None = None) -> dict[str, Any]:
    path = os.path.join(out_dir or self.out_dir, 'result.json')
    with open(path, encoding='utf-8') as f:
      return json.load(f)

  def read(self, name: str) -> str:
    with open(os.path.join(self.out_dir, name), encoding='utf-8') as f:
      return f.read()

  def failed_result(
      self, argv: list[str], expected_status: int
  ) -> dict[str, Any]:
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(expected_status, status, stderr)
    self.assertIn(f'status=failed exit={expected_status}', stdout)
    res = self.result()
    self.assertEqual([], result_mod.validate(res))
    self.assertEqual('failed', res['status'])
    return res


class UsageAndDryRunTest(BenchLtx25LitertTestCase):

  def test_help_exits_0(self):
    status, stdout, _ = self.run_main(['--help'])
    self.assertEqual(0, status)
    self.assertIn('--runner_cache_dir', stdout)
    self.assertIn('--runner_profile', stdout)

  def test_usage_errors_exit_2_and_create_nothing(self):
    bad_profile = os.path.join(self.tmp, 'bad_profile.json')
    with open(bad_profile, 'w', encoding='utf-8') as f:
      f.write('{"argv": ["--bogus={unknown_var}"]}')
    malformed_profile = os.path.join(self.tmp, 'malformed_profile.json')
    with open(malformed_profile, 'w', encoding='utf-8') as f:
      f.write('{not valid json')

    for extra, message in (
        (['--label', 'precision.decoder=fp16'], 'the stage must be one of'),
        (['--label', 'speed=fast'], 'is not precision.<stage>=VALUE'),
        (['--child_env', 'NOVALUE'], 'is not KEY=VALUE'),
        (['--env_name', 'Has Space'], 'env_name'),
        (['--variant', 'bad/var'], 'variant'),
        (['--timeout_s', '0'], 'must be positive'),
        (['--timeout_s', '-1'], 'must be positive'),
        (['--timeout_s', 'nan'], 'must be positive and finite'),
        (['--timeout_s', 'inf'], 'must be positive and finite'),
        (['--steps', '0'], '--steps'),
        (['--num_warmup', '-1'], '--num_warmup'),
        (['--num_timed', '0'], '--num_timed'),
        (['--vram_interval_ms', '0'], '--vram_interval_ms'),
        (['--pipeline', 'two_stage', '--noise', 'canonical'], 'two_stage'),
        (['--runner_profile', bad_profile], 'unknown runner placeholder'),
        (['--runner_profile', malformed_profile], 'cannot read JSON'),
        (
            ['--runner_profile', os.path.join(self.tmp, 'missing.json')],
            'cannot read JSON',
        ),
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(2, status, stderr)
        self.assertIn(message, stderr)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_cache_state_is_required(self):
    argv = self.argv()
    pos = argv.index('--cache_state')
    del argv[pos : pos + 2]
    status, _, stderr = self.run_main(argv)
    self.assertEqual(2, status)
    self.assertIn('--cache_state', stderr)

  def test_p2_a5_dry_run_exact_contract(self):
    # Acceptance P2-A5: exact default dry run on f25_512x768.
    p2_inputs = os.path.join(self.tmp, 'in_f25_512x768')
    _write_fast_inputs(p2_inputs, protocol.PRESETS['f25_512x768'], k=8)
    before = sorted(os.listdir(self.tmp))
    runner = testing.program_argv('fake_t2v_runner')
    argv = ['--runner', runner[-1]]
    for element in runner[:-1]:
      argv += ['--runner_prefix', element]
    argv += [
        '--model_path', self.model_path,
        '--inputs_dir', p2_inputs,
        '--out_dir', self.out_dir,
        '--runner_cache_dir', self.cache_dir,
        '--cache_state', 'cold',
        '--dry_run',
    ]
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual(
        'litert-npu-ltx-2.5-distilled-f25_512x768-unnamed-cold',
        plan['config_id'],
    )
    self.assertEqual('one_stage', plan['config']['pipeline'])
    self.assertEqual('canonical', plan['config']['noise_contract'])
    self.assertEqual(8, plan['config']['steps'])
    self.assertEqual(1.0, plan['config']['cfg_scale'])
    self.assertEqual(1, plan['config']['batch'])
    self.assertEqual(7, len(plan['schedule']))
    self.assertEqual(
        [0, 1, 2, 3, 0, 1, 2],
        [item['prompt_index'] for item in plan['schedule']],
    )
    runner_argv = plan['runner_argv']
    for expected_flag in (
        '--model_name=ltx25',
        '--backend=npu',
        '--pipeline=one_stage',
        '--num_videos=7',
        '--num_frames=25',
        '--width=768',
        '--height=512',
        '--fps=24.0',
        '--steps=8',
        '--seed=0',
        f'--prompts_file={os.path.join(p2_inputs, "prompts.txt")}',
        (
            '--init_video_noise_path='
            + os.path.join(p2_inputs, protocol.VIDEO_INIT_NOISE_FILE)
        ),
        (
            '--init_audio_noise_path='
            + os.path.join(p2_inputs, protocol.AUDIO_INIT_NOISE_FILE)
        ),
        (
            '--step_video_noise_path='
            + os.path.join(p2_inputs, protocol.VIDEO_STEP_NOISE_FILE)
        ),
        (
            '--step_audio_noise_path='
            + os.path.join(p2_inputs, protocol.AUDIO_STEP_NOISE_FILE)
        ),
        f'--output_dir={os.path.join(self.out_dir, "outputs")}',
    ):
      self.assertIn(expected_flag, runner_argv)
    self.assertFalse(
        any(arg.startswith('--litert_dispatch_lib_dir=') for arg in runner_argv)
    )
    self.assertEqual([], plan['warnings'])
    self.assertEqual(before, sorted(os.listdir(self.tmp)))

  def test_dry_run_upstream_noise_and_two_stage_and_dispatch_dir(self):
    status, stdout, stderr = self.run_main(
        self.argv(
            '--dry_run',
            '--pipeline', 'two_stage',
            '--noise', 'upstream',
            '--litert_dispatch_lib_dir', self.inputs_dir,
            '--label', 'precision.transformer=int4',
            '--child_env', 'LITERT_NVIDIA_X=1',
        )
    )
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual('two_stage', plan['config']['pipeline'])
    self.assertEqual(11, plan['config']['steps'])
    self.assertEqual('upstream', plan['config']['noise_contract'])
    self.assertEqual({}, plan['inputs']['files'])
    self.assertIn('--pipeline=two_stage', plan['runner_argv'])
    self.assertIn('--steps=11', plan['runner_argv'])
    self.assertIn(
        f'--litert_dispatch_lib_dir={self.inputs_dir}', plan['runner_argv']
    )
    for flag in (
        '--init_video_noise_path',
        '--init_audio_noise_path',
        '--step_video_noise_path',
        '--step_audio_noise_path',
    ):
      self.assertFalse(
          any(arg.startswith(flag) for arg in plan['runner_argv']), flag
      )
    self.assertEqual('int4', plan['config']['precision']['transformer'])
    self.assertEqual({'LITERT_NVIDIA_X': '1'}, plan['child_env'])

  def test_preflight_failures_exit_3_and_create_nothing(self):
    missing = os.path.join(self.tmp, 'missing')
    tampered_dir = os.path.join(self.tmp, 'tampered_inputs')
    testing.write_tiny_inputs(tampered_dir, profile=self.profile, k=8)
    noise_file = os.path.join(tampered_dir, protocol.VIDEO_STEP_NOISE_FILE)
    with open(noise_file, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      b = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes([b[0] ^ 0xFF]))

    nan_manifest_dir = os.path.join(self.tmp, 'nan_manifest_inputs')
    testing.write_tiny_inputs(nan_manifest_dir, profile=self.profile, k=8)
    mpath = os.path.join(nan_manifest_dir, protocol.MANIFEST_NAME)
    with open(mpath, encoding='utf-8') as f:
      manifest_obj = json.load(f)
    manifest_obj['tools'] = {'x': '__NAN__'}
    with open(mpath, 'w', encoding='utf-8') as f:
      f.write(json.dumps(manifest_obj).replace('"__NAN__"', 'NaN'))

    cases = (
        (['--model_path', missing], 'model file not found'),
        (['--runner', missing], 'runner file not found'),
        (['--litert_dispatch_lib_dir', missing], 'dispatch library directory'),
        (['--inputs_dir', missing], 'no inputs manifest'),
        (['--inputs_dir', tampered_dir], 'video_step_noise_f32.npy'),
        (['--inputs_dir', nan_manifest_dir], 'not valid JSON'),
        (['--inputs_dir', nan_manifest_dir, '--dry_run'], 'not valid JSON'),
        (['--num_timed', '7'], 'only k=8 slices'),
        (['--prompts', missing], 'No such file'),
    )
    for extra, message in cases:
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(3, status, stderr)
        self.assertIn(message, stderr)
        self.assertFalse(os.path.exists(self.out_dir))


class SuccessfulRunTest(BenchLtx25LitertTestCase):

  def test_full_v0_mapping_and_swarm_f_extras(self):
    status, stdout, stderr = self.run_main(
        self.argv(
            '--extra_runner_arg=--fake_other_ms=12.5',
            '--extra_runner_arg=--fake_per_clip_delta_ms=10.0',
        )
    )
    self.assertEqual(0, status, stderr)
    result_path = os.path.join(self.out_dir, 'result.json')
    self.assertEqual(f'RESULT {result_path} status=ok exit=0\n', stdout)
    res = result_mod.load_result(result_path)
    self.assertEqual('ok', res['status'])
    self.assertTrue(res['summary']['formal'], res['summary'])
    self.assertEqual(7, len(res['clips']))
    self.assertEqual(5, res['summary']['n_timed'])

    prompts = protocol.load_prompts(testing.PROMPTS_PATH)
    for index, clip in enumerate(res['clips']):
      self.assertEqual(set(result_mod.CLIP_KEYS), set(clip))
      self.assertEqual(index, clip['index'])
      self.assertEqual(index, clip['seed'])
      self.assertEqual(index, clip['noise_slice'])
      self.assertEqual(index % 4, clip['prompt_index'])
      self.assertEqual(
          hashlib.sha256(prompts[index % 4].encode('utf-8')).hexdigest(),
          clip['prompt_sha256'],
      )
      self.assertEqual('warmup' if index < 2 else 'timed', clip['kind'])

      expected_exec = 1000.0 + 10.0 * index
      self.assertAlmostEqual(expected_exec, clip['exec_ms'], places=5)
      self.assertAlmostEqual(400.0, clip['load_ms'], places=5)
      self.assertAlmostEqual(200.0, clip['unload_ms'], places=5)
      self.assertAlmostEqual(12.5, clip['other_ms'], places=5)
      self.assertAlmostEqual(
          expected_exec + 612.5, clip['total_ms'], places=5
      )
      self.assertEqual(8, len(clip['denoise_step_ms']))
      self.assertEqual(0.0, clip['upscale_ms'])
      self.assertEqual(25.0, clip['write_ms'])
      self.assertIsNone(clip['postprocess_ms'])
      self.assertIsNone(clip['torch_stage_peaks_mib'])
      self.assertEqual(
          {
              'stage1_load_ms': 100.0,
              'stage2_load_ms': 200.0,
              'stage3_load_ms': 100.0,
              'stage1_unload_ms': 50.0,
              'stage2_unload_ms': 100.0,
              'stage3_unload_ms': 50.0,
          },
          clip['stages'],
      )

      # Verify Swarm F extra fields preserved verbatim.
      extra = clip['extra']
      self.assertEqual(index, extra['clip'])
      self.assertEqual('ltx25', extra['model'])
      self.assertEqual('npu', extra['backend'])
      self.assertEqual(1024, extra['prompt_tokens'])
      self.assertEqual(14200.0, extra['peak_vram_mb'])
      self.assertEqual(4800000000, extra['peak_loaded_bytes'])
      self.assertEqual(6900000000, extra['total_bundle_bytes'])
      self.assertEqual(3200.0, extra['peak_rss_mb'])
      self.assertIn('stage1', extra['stage_loaded_bytes'])
      self.assertIn('stage2', extra['stage_peak_rss_mb'])
      self.assertIn('stage3', extra['stage_peak_vram_mb'])

      # Independently verify video_sha256 and audio_sha256.
      self.assertEqual(f'outputs/clip_{index:03d}', clip['video_dir'])
      self.assertEqual(self.profile.frames, clip['video_frames'])
      clip_dir = os.path.join(self.out_dir, clip['video_dir'])
      lines = [
          f'frame_{f:05d}.png '
          + protocol.sha256_file(os.path.join(clip_dir, f'frame_{f:05d}.png'))
          + '\n'
          for f in range(self.profile.frames)
      ]
      expected_vid_sha = protocol.sha256_bytes(''.join(lines).encode('utf-8'))
      self.assertEqual(expected_vid_sha, clip['video_sha256'])

      audio_path = os.path.join(self.out_dir, clip['audio'])
      self.assertEqual(protocol.sha256_file(audio_path), clip['audio_sha256'])
      self.assertEqual(48000, clip['audio_sample_rate'])
      self.assertEqual(2, clip['audio_channels'])
      self.assertEqual(round(9 / 24.0 * 48000), clip['audio_samples'])
      self.assertIsNotNone(clip['audio_stats'])
      self.assertTrue(clip['audio_stats']['finite'])
      self.assertGreater(clip['audio_stats']['rms_dbfs'], protocol.SILENCE_DBFS)
      self.assertIs(clip['degenerate'], False)

    # Check summary statistics on timed clips (indices 2..6).
    timed_totals = [1000.0 + 10.0 * i + 612.5 for i in range(2, 7)]
    self.assertAlmostEqual(
        statistics.median(timed_totals),
        res['summary']['e2e_ms']['median'],
        places=5,
    )
    self.assertAlmostEqual(
        statistics.stdev(timed_totals),
        res['summary']['e2e_ms']['stdev'],
        places=5,
    )
    self.assertEqual(500.0, res['init']['total_ms'])
    self.assertEqual(28, len(res['software']['runner']['stage_events']))
    self.assertFalse(res['software']['runner']['stage_events_truncated'])

  def test_audio_24khz_and_mono_data_driven(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--num_warmup', '0',
            '--num_timed', '1',
            '--extra_runner_arg=--fake_audio_sample_rate=24000',
            '--extra_runner_arg=--fake_audio_channels=1',
        )
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    clip = res['clips'][0]
    self.assertEqual(24000, clip['audio_sample_rate'])
    self.assertEqual(1, clip['audio_channels'])
    self.assertEqual(round(9 / 24.0 * 24000), clip['audio_samples'])
    self.assertGreater(clip['audio_stats']['rms_dbfs'], protocol.SILENCE_DBFS)

  def test_missing_and_partial_stage_load_fields(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_omit_stage_loads')
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    for clip in res['clips']:
      self.assertIsNone(clip['load_ms'])
      self.assertIsNone(clip['unload_ms'])
      self.assertIsNone(clip['other_ms'])
      self.assertEqual({}, clip['stages'])
    self.assertIsNone(res['summary']['load_ms'])
    self.assertIsNone(res['summary']['unload_ms'])

    # Partial stage load fields (stage1+2 present, stage3 missing): sums must be
    # None, while present raw stage fields remain in `stages`.
    self.out_dir = os.path.join(self.tmp, 'runs', 'partial')
    status2, _, stderr2 = self.run_main(
        self.argv('--extra_runner_arg=--fake_partial_stage_loads')
    )
    self.assertEqual(0, status2, stderr2)
    res2 = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    clip0 = res2['clips'][0]
    self.assertIsNone(clip0['load_ms'])
    self.assertIsNone(clip0['unload_ms'])
    self.assertIsNone(clip0['other_ms'])
    self.assertEqual(
        {
            'stage1_load_ms': 100.0,
            'stage2_load_ms': 200.0,
            'stage1_unload_ms': 50.0,
            'stage2_unload_ms': 100.0,
        },
        clip0['stages'],
    )

  def test_stage_events_stored_verbatim_and_capped_at_1000(self):
    # 7 clips * 200 stage events = 1400 lines -> capped at 1000.
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_stage_events=200')
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    runner = res['software']['runner']
    self.assertEqual(1000, len(runner['stage_events']))
    self.assertTrue(runner['stage_events_truncated'])
    self.assertTrue(
        all(
            line.startswith('OMNI_T2V_STAGE {')
            for line in runner['stage_events']
        )
    )
    self.assertEqual(
        1400, self.read('runner_stdout.log').count('OMNI_T2V_STAGE')
    )

  def test_config_labels_fill_unknowns_without_overwriting_cli_labels(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--extra_runner_arg=--fake_config_labels',
            '--label', 'precision.transformer=fp8',
            '--label', 'settings.cuda_graphs=on',
            '--label', 'settings.note=keep = this',
        )
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    config = res['config']
    # CLI override wins over OMNI_T2V_CONFIG.
    self.assertEqual('fp8', config['precision']['transformer'])
    self.assertEqual('on', config['settings']['cuda_graphs'])
    self.assertEqual('keep = this', config['settings']['note'])
    # Unknown / unset fields filled from OMNI_T2V_CONFIG.
    self.assertEqual('int4', config['precision']['text_encoder'])
    self.assertEqual('fp16', config['precision']['video_vae'])
    self.assertEqual('tensorrt-rtx', config['accelerator']['transformer'])
    self.assertEqual('sequential', config['settings']['stage_lifecycle'])
    self.assertEqual('ltx25', res['software']['runner']['config']['model_name'])

  def test_log_prefix_extra_keys_and_lookalike_lines(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--extra_runner_arg=--fake_log_prefix',
            '--extra_runner_arg=--fake_extra_keys',
            '--extra_runner_arg=--fake_lookalike_lines',
        )
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(7, len(res['clips']))
    for index, clip in enumerate(res['clips']):
      self.assertEqual(index, clip['extra']['clip_index'])
      self.assertEqual(index % 4, clip['extra']['prompt_index'])
      self.assertEqual(f'clip-{index}', clip['extra']['custom_tag'])
      self.assertIn('OMNI_T2V_TIMING', clip['extra']['note'])
    self.assertIn('OMNI_T2V_TIMING_ENABLED=1', self.read('runner_stdout.log'))
    self.assertEqual('ltx25', res['software']['runner']['config']['model_name'])

  def test_custom_runner_profile_end_to_end(self):
    profile_path = os.path.join(self.tmp, 'custom_profile.json')
    profile_data = {
        'output': '{out_dir}/custom_out',
        'argv': [
            '--model_name={model_name}',
            '--model_path={model_path}',
            '--backend={backend}',
            '--cache_dir={cache_dir}',
            '--pipeline={pipeline}',
            '--prompts_file={prompts}',
            '--width={width}',
            '--height={height}',
            '--num_frames={frames}',
            '--fps={fps}',
            '--steps={steps}',
            '--seed=0',
            '--num_videos={num_clips}',
            '--init_video_noise_path={video_init_noise}',
            '--init_audio_noise_path={audio_init_noise}',
            '--step_video_noise_path={video_step_noise}',
            '--step_audio_noise_path={audio_step_noise}',
            '--output_dir={output_dir}',
        ],
    }
    with open(profile_path, 'w', encoding='utf-8') as f:
      json.dump(profile_data, f)

    status, _, stderr = self.run_main(
        self.argv('--runner_profile', profile_path)
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual('custom_out/clip_000', res['clips'][0]['video_dir'])
    self.assertEqual('custom_out/clip_000/audio.wav', res['clips'][0]['audio'])
    self.assertEqual(
        protocol.sha256_file(profile_path),
        res['inputs']['runner']['profile']['sha256'],
    )

  def test_two_stage_upstream_noise_run(self):
    status, _, stderr = self.run_main(
        self.argv('--pipeline', 'two_stage', '--noise', 'upstream')
    )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual('two_stage', res['config']['pipeline'])
    self.assertEqual(11, res['config']['steps'])
    self.assertEqual('upstream', res['config']['noise_contract'])
    self.assertEqual(50.0, res['clips'][0]['upscale_ms'])
    self.assertEqual(11, len(res['clips'][0]['denoise_step_ms']))
    self.assertIn('PIPELINE_NOT_ONE_STAGE', res['summary']['violations'])
    self.assertFalse(res['summary']['formal'])

  def test_non_canonical_prompts_and_child_env_and_warnings(self):
    alt_prompts = os.path.join(self.tmp, 'alt_prompts.txt')
    with open(alt_prompts, 'w', encoding='ascii') as f:
      f.write('Alpha.\nBeta.\nGamma.\nDelta.\n')

    real_import = importlib.import_module

    def missing_pixel_libs(name: str, *args: Any, **kwargs: Any) -> Any:
      if name in ('numpy', 'PIL.Image'):
        raise ImportError(f'no {name}')
      return real_import(name, *args, **kwargs)

    with mock.patch.object(
        importlib, 'import_module', side_effect=missing_pixel_libs
    ):
      status, _, stderr = self.run_main(
          self.argv(
              '--prompts', alt_prompts,
              '--child_env', 'LITERT_NVIDIA_LTX_TEST=a=b c',
              '--extra_runner_arg=--fake_graph_not_accelerated',
              '--extra_runner_arg=--fake_varying_init_ms',
          )
      )
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    warnings = res['warnings']
    self.assertIn('PROMPTS_NOT_CANONICAL', warnings)
    self.assertIn('NPU_GRAPH_NOT_FULLY_ACCELERATED:ltx25_textenc_0', warnings)
    self.assertIn('INIT_MS_NOT_CONSTANT', warnings)
    self.assertIn('PIXEL_STATS_UNAVAILABLE', warnings)
    self.assertIsNone(res['clips'][0]['pixel_stats'])
    self.assertEqual(
        {'LITERT_NVIDIA_LTX_TEST': 'a=b c'},
        res['software']['runner']['config']['nvidia_env'],
    )
    self.assertNotIn('LITERT_NVIDIA_LTX_TEST', os.environ)


class FailureTest(BenchLtx25LitertTestCase):

  def test_fail_before_first_clip_and_bad_runner_args_are_init_exit_4(self):
    res = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=0'), 4
    )
    self.assertEqual('init', res['error']['phase'])
    self.assertIn('exited with status 3', res['error']['message'])
    self.assertEqual([], res['clips'])
    self.assertEqual(3, res['software']['runner']['exit_status'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'bad_arg')
    missing = os.path.join(self.tmp, 'no_prompts.txt')
    res2 = self.failed_result(
        self.argv(f'--extra_runner_arg=--prompts_file={missing}'), 4
    )
    self.assertEqual('init', res2['error']['phase'])
    self.assertIn('exited with status 2', res2['error']['message'])
    self.assertIn('InvalidArgument', self.read('runner_stderr.log'))

  def test_fail_mid_run_is_generate_exit_5(self):
    res = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=3'), 5
    )
    self.assertEqual('generate', res['error']['phase'])
    self.assertIn('exited with status 3', res['error']['message'])
    self.assertEqual([0, 1, 2], [c['index'] for c in res['clips']])
    self.assertEqual(1, res['summary']['n_timed'])
    self.assertIsNotNone(res['clips'][2]['video_sha256'])
    self.assertIsNotNone(res['clips'][2]['audio_sha256'])

  def test_bad_config_and_bad_timing_json(self):
    res_cfg = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_config_json'), 4
    )
    self.assertEqual('init', res_cfg['error']['phase'])
    self.assertIn('not JSON', res_cfg['error']['message'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'bad_json_0')
    res0 = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_json_at=0'), 4
    )
    self.assertEqual('init', res0['error']['phase'])
    self.assertIn('not JSON', res0['error']['message'])
    self.assertEqual([], res0['clips'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'bad_json_2')
    res2 = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_json_at=2'), 5
    )
    self.assertEqual('generate', res2['error']['phase'])
    self.assertIn('not JSON', res2['error']['message'])
    self.assertEqual([0, 1], [c['index'] for c in res2['clips']])

  def test_nan_and_infinity_in_runner_markers_write_failed_result(self):
    # F2 regression: NaN/Infinity in kept timing extra keys or config must
    # write a valid failed result.json and emit RESULT (never crash exit 1).
    cases = (
        ('nan_config', '--fake_nan_config', 4, 'init', []),
        ('nan_extra_0', '--fake_nan_extra_at=0', 4, 'init', []),
        ('nan_extra_2', '--fake_nan_extra_at=2', 5, 'generate', [0, 1]),
    )
    for tag, flag, code, phase, expected_clips in cases:
      with self.subTest(tag=tag):
        self.out_dir = os.path.join(self.tmp, 'runs', tag)
        status, stdout, _ = self.run_main(
            self.argv(f'--extra_runner_arg={flag}')
        )
        self.assertEqual(code, status)
        res_path = os.path.join(self.out_dir, 'result.json')
        self.assertIn(f'RESULT {res_path} status=failed exit={code}', stdout)
        res = result_mod.load_result(res_path)
        self.assertEqual(result_mod.STATUS_FAILED, res['status'])
        self.assertEqual(phase, res['error']['phase'])
        self.assertIn('not JSON', res['error']['message'])
        self.assertEqual(expected_clips, [c['index'] for c in res['clips']])

  def test_invalid_timing_missing_key_schema_version_seed_and_steps(self):
    cases = (
        ('invalid_0', '--fake_invalid_timing_at=0', 4, 'init', 'denoise_ms'),
        (
            'invalid_2',
            '--fake_invalid_timing_at=2',
            5,
            'generate',
            'denoise_ms',
        ),
        (
            'missing_key',
            '--fake_missing_key=denoise_ms',
            4,
            'init',
            'missing key denoise_ms',
        ),
        (
            'schema_v1',
            '--fake_schema_version=1',
            4,
            'init',
            'schema_version is 1, expected 0',
        ),
        (
            'wrong_seed',
            '--fake_wrong_seed_at=2',
            5,
            'generate',
            'seed is 101, expected 2',
        ),
        (
            'wrong_steps',
            '--fake_wrong_steps_len_at=1',
            5,
            'generate',
            'denoise_step_ms has 7',
        ),
        (
            'total_below_0',
            '--fake_total_below_exec_at=0',
            4,
            'init',
            'total_ms',
        ),
        (
            'total_below_2',
            '--fake_total_below_exec_at=2',
            5,
            'generate',
            'total_ms',
        ),
    )
    for tag, flag, code, phase, msg in cases:
      with self.subTest(tag=tag):
        self.out_dir = os.path.join(self.tmp, 'runs', tag)
        res = self.failed_result(
            self.argv(f'--extra_runner_arg={flag}'), code
        )
        self.assertEqual(phase, res['error']['phase'])
        self.assertIn(msg, res['error']['message'])

  def test_too_few_and_too_many_timing_lines(self):
    self.out_dir = os.path.join(self.tmp, 'runs', 'drop_mid')
    res_mid = self.failed_result(
        self.argv('--extra_runner_arg=--fake_drop_line_at=2'), 5
    )
    self.assertEqual('generate', res_mid['error']['phase'])
    self.assertIn('seed is 3, expected 2', res_mid['error']['message'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'drop_last')
    res_last = self.failed_result(
        self.argv('--extra_runner_arg=--fake_drop_line_at=6'), 5
    )
    self.assertEqual('generate', res_last['error']['phase'])
    self.assertIn(
        '6 timing lines were printed, expected 7', res_last['error']['message']
    )

    self.out_dir = os.path.join(self.tmp, 'runs', 'extra_line')
    res_extra = self.failed_result(
        self.argv('--extra_runner_arg=--fake_extra_line'), 5
    )
    self.assertEqual('generate', res_extra['error']['phase'])
    self.assertIn(
        'more than the expected 7 timing lines', res_extra['error']['message']
    )

  def test_frame_failures_missing_extra_wrong_size_unreadable_corrupt(self):
    cases = (
        (
            'missing_frame',
            '--fake_missing_frame_at=2',
            'frame_00008.png: the runner did not write',
        ),
        (
            'extra_frame',
            '--fake_extra_frame_at=1',
            'unexpected extra frame files',
        ),
        (
            'wrong_size',
            '--fake_wrong_frame_size=32x32',
            'the frame is 32x32, expected 64x64',
        ),
    )
    for tag, flag, msg in cases:
      with self.subTest(tag=tag):
        self.out_dir = os.path.join(self.tmp, 'runs', tag)
        res = self.failed_result(self.argv(f'--extra_runner_arg={flag}'), 5)
        self.assertEqual('generate', res['error']['phase'])
        self.assertIn(msg, res['error']['message'])

    # Unreadable PNG frame.
    self.out_dir = os.path.join(self.tmp, 'runs', 'unreadable_png')
    if os.geteuid() != 0:
      res_unr = self.failed_result(
          self.argv('--extra_runner_arg=--fake_unreadable_png_at=0'), 5
      )
      self.assertIn('cannot be read', res_unr['error']['message'])
    else:
      with mock.patch.object(
          protocol, 'read_png_size', side_effect=PermissionError('denied')
      ):
        res_unr = self.failed_result(self.argv(), 5)
      self.assertIn('cannot be read', res_unr['error']['message'])

    # Corrupt PNG IDAT stream caught when pixel decoding runs.
    self.out_dir = os.path.join(self.tmp, 'runs', 'corrupt_png')
    ctx: Any = (
        contextlib.nullcontext()
        if _PIXEL_LIBS_AVAILABLE
        else mock.patch.dict(sys.modules, _fake_pixel_modules())
    )
    with ctx:
      res_corrupt = self.failed_result(
          self.argv('--extra_runner_arg=--fake_corrupt_png_at=2'), 5
      )
    self.assertEqual('generate', res_corrupt['error']['phase'])
    self.assertIn('cannot decode frames', res_corrupt['error']['message'])

  def test_wav_failures_missing_8bit_rate_empty_corrupt_truncated(self):
    cases = (
        (
            'missing_wav',
            '--fake_missing_wav_at=1',
            'did not write the audio file',
        ),
        ('wav_8bit', '--fake_wav_8bit', '8-bit, expected 16-bit PCM'),
        (
            'wav_rate',
            '--fake_wav_sample_rate=16000',
            '16000 Hz, expected 48000 Hz',
        ),
        ('wav_empty', '--fake_empty_wav', '0 frames'),
        ('wav_corrupt', '--fake_corrupt_wav_at=1', 'invalid WAV'),
        ('wav_trunc', '--fake_truncated_wav_at=1', 'truncated WAV'),
    )
    for tag, flag, msg in cases:
      with self.subTest(tag=tag):
        self.out_dir = os.path.join(self.tmp, 'runs', tag)
        res = self.failed_result(self.argv(f'--extra_runner_arg={flag}'), 5)
        self.assertEqual('generate', res['error']['phase'])
        self.assertIn(msg, res['error']['message'])

  def test_silent_audio_is_degenerate_even_without_numpy(self):
    # Strictly all-zero audio (peak == 0.0) must fail even on bare python3.
    res = self.failed_result(
        self.argv('--extra_runner_arg=--fake_silent_audio'), 5
    )
    self.assertEqual('generate', res['error']['phase'])
    self.assertEqual('DegenerateClipError', res['error']['type'])
    self.assertTrue(res['clips'][0]['degenerate'])
    self.assertIs(False, res['clips'][0]['quiet_audio'])
    self.assertEqual(0.0, res['clips'][0]['audio_stats']['peak'])
    self.assertLess(
        res['clips'][0]['audio_stats']['rms_dbfs'], protocol.SILENCE_DBFS
    )
    self.assertIn('DEGENERATE_OUTPUT', res['summary']['violations'])
    self.assertNotIn(result_mod.WARNING_QUIET_AUDIO, res['warnings'])

  def test_nonfinite_audio_stats_is_degenerate_exit_5(self):
    self.out_dir = os.path.join(self.tmp, 'runs', 'nonfinite_audio')
    bad_stats = {'rms_dbfs': -240.0, 'peak': 0.1, 'finite': False}
    with mock.patch.object(
        bench_ltx25_litert,
        'wav_audio_stats',
        autospec=True,
        return_value=bad_stats,
    ):
      res = self.failed_result(self.argv(), 5)
    self.assertEqual('generate', res['error']['phase'])
    self.assertEqual('DegenerateClipError', res['error']['type'])
    self.assertTrue(res['clips'][0]['degenerate'])
    self.assertIs(False, res['clips'][0]['quiet_audio'])
    self.assertIn('DEGENERATE_OUTPUT', res['summary']['violations'])

  def test_quiet_nonzero_audio_succeeds_formal_with_warning(self):
    # Formal 2w+5t run with all clips at -70 dBFS: succeeds, formal=True,
    # QUIET_AUDIO warning deduplicated to 1 entry.
    self.out_dir = os.path.join(self.tmp, 'runs', 'quiet_all_70db')
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_quiet_audio')
    )
    self.assertEqual(0, status, stderr)
    res70 = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual([], result_mod.validate(res70))
    self.assertEqual(result_mod.STATUS_OK, res70['status'])
    self.assertTrue(res70['summary']['formal'])
    self.assertEqual([], res70['summary']['violations'])
    self.assertEqual(
        1, res70['warnings'].count('QUIET_AUDIO')
    )
    self.assertEqual('QUIET_AUDIO', result_mod.WARNING_QUIET_AUDIO)
    for clip in res70['clips']:
      self.assertIs(False, clip['degenerate'])
      self.assertIs(True, clip['quiet_audio'])
      self.assertGreater(clip['audio_stats']['peak'], 0.0)
      self.assertLess(clip['audio_stats']['rms_dbfs'], protocol.SILENCE_DBFS)

    # Formal 2w+5t run with only clip 4 at -110 dBFS (peak ~0.0001).
    self.out_dir = os.path.join(self.tmp, 'runs', 'quiet_clip4_110db')
    status2, _, stderr2 = self.run_main(
        self.argv('--extra_runner_arg=--fake_quiet_audio_at=4')
    )
    self.assertEqual(0, status2, stderr2)
    res110 = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual([], result_mod.validate(res110))
    self.assertEqual(result_mod.STATUS_OK, res110['status'])
    self.assertTrue(res110['summary']['formal'])
    self.assertEqual([], res110['summary']['violations'])
    self.assertEqual(1, res110['warnings'].count('QUIET_AUDIO'))
    for idx, clip in enumerate(res110['clips']):
      self.assertIs(False, clip['degenerate'])
      self.assertIs(idx == 4, clip['quiet_audio'])
    self.assertGreater(res110['clips'][4]['audio_stats']['peak'], 0.0)
    self.assertLess(res110['clips'][4]['audio_stats']['peak'], 0.0002)
    self.assertLess(res110['clips'][4]['audio_stats']['rms_dbfs'], -100.0)

    # Boundary: exact -60.0 dBFS is NOT quiet (< SILENCE_DBFS, not <=).
    self.out_dir = os.path.join(self.tmp, 'runs', 'exact_minus60')
    exact60 = {'rms_dbfs': -60.0, 'peak': 0.125, 'finite': True}
    with mock.patch.object(
        bench_ltx25_litert,
        'wav_audio_stats',
        autospec=True,
        return_value=exact60,
    ):
      status60, _, stderr60 = self.run_main(self.argv())
    self.assertEqual(0, status60, stderr60)
    res60 = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertNotIn('QUIET_AUDIO', res60['warnings'])
    self.assertEqual([False] * 7, [c['quiet_audio'] for c in res60['clips']])

    # Unchecked clips keep quiet_audio=None when audio verification aborts.
    self.out_dir = os.path.join(self.tmp, 'runs', 'missing_wav_3')
    res_miss = self.failed_result(
        self.argv('--extra_runner_arg=--fake_missing_wav_at=3'), 5
    )
    self.assertEqual([], result_mod.validate(res_miss))
    self.assertEqual(
        [False, False, False, None, None, None, None],
        [c['quiet_audio'] for c in res_miss['clips']],
    )

  def test_flat_video_is_degenerate_generate_exit_5(self):
    ctx: Any = (
        contextlib.nullcontext()
        if _PIXEL_LIBS_AVAILABLE
        else mock.patch.dict(sys.modules, _fake_pixel_modules())
    )
    with ctx:
      res = self.failed_result(
          self.argv('--extra_runner_arg=--fake_flat_png'), 5
      )
    self.assertEqual('generate', res['error']['phase'])
    self.assertEqual('DegenerateClipError', res['error']['type'])
    self.assertEqual(0.0, res['clips'][0]['pixel_stats']['std'])
    self.assertTrue(res['clips'][0]['degenerate'])
    self.assertIn('DEGENERATE_OUTPUT', res['summary']['violations'])

  def test_timeout_kills_process_group_before_and_after_first_line(self):
    # Timeout before first line -> init (exit 4) and kills grandchild too.
    pid_file = os.path.join(self.tmp, 'gc.pid')
    self.out_dir = os.path.join(self.tmp, 'runs', 'timeout_init')
    res_init = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_sleep_ms=5000',
            '--extra_runner_arg=--fake_spawn_grandchild_s=30',
            f'--extra_runner_arg=--fake_grandchild_pid_file={pid_file}',
            '--timeout_s', '0.5',
        ),
        4,
    )
    self.assertEqual('init', res_init['error']['phase'])
    self.assertTrue(res_init['software']['runner']['timed_out'])
    self.assertEqual([], res_init['clips'])
    with self.assertRaises(ProcessLookupError):
      os.kill(res_init['software']['runner']['pid'], 0)
    if os.path.isfile(pid_file):
      with open(pid_file, encoding='utf-8') as f:
        gc_pid = int(f.read().strip())
      deadline = time.monotonic() + 2.0
      while time.monotonic() < deadline:
        try:
          os.kill(gc_pid, 0)
        except ProcessLookupError:
          break
        time.sleep(0.05)
      with self.assertRaises(ProcessLookupError):
        os.kill(gc_pid, 0)

    # Timeout after first line -> generate (exit 5).
    self.out_dir = os.path.join(self.tmp, 'runs', 'timeout_gen')
    res_gen = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_sleep_ms=350',
            '--timeout_s', '1.2',
        ),
        5,
    )
    self.assertEqual('generate', res_gen['error']['phase'])
    self.assertTrue(res_gen['software']['runner']['timed_out'])
    self.assertGreaterEqual(len(res_gen['clips']), 1)
    self.assertLess(len(res_gen['clips']), 7)
    self.assertLess(res_gen['software']['runner']['exit_status'], 0)

  def test_non_executable_runner_is_init_exit_4(self):
    argv = self.argv()
    not_exec = os.path.join(self.tmp, 'not_executable')
    with open(not_exec, 'w', encoding='utf-8') as f:
      f.write('data')
    pos = argv.index('--runner')
    end = argv.index('--nvidia_smi_cmd')
    argv[pos:end] = ['--runner', not_exec]
    res = self.failed_result(argv, 4)
    self.assertEqual('init', res['error']['phase'])
    self.assertEqual('PermissionError', res['error']['type'])


class CacheRerunTeardownAndConsoleTest(BenchLtx25LitertTestCase):

  def _recorded_samplers(self) -> list[vram_mod.NvidiaSmiSampler]:
    samplers: list[vram_mod.NvidiaSmiSampler] = []

    class RecordingSampler(vram_mod.NvidiaSmiSampler):

      def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        samplers.append(self)

    patcher = mock.patch.object(
        bench_ltx25_litert.vram_mod, 'NvidiaSmiSampler', RecordingSampler
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    return samplers

  def test_cold_then_warm_then_cold_again_and_warm_recompiles(self):
    engine = os.path.join('nvidia', 'aot', 'fake_ltx25_engine.bin')

    cold_dir = os.path.join(self.tmp, 'runs', 'cold')
    self.out_dir = cold_dir
    self.assertEqual(0, self.run_main(self.argv())[0])
    cold = result_mod.load_result(os.path.join(cold_dir, 'result.json'))
    self.assertEqual(500.0, cold['init']['total_ms'])
    self.assertEqual(1, cold['software']['runner']['compiled_partitions'])
    self.assertEqual([], cold['cache']['files_before'])
    self.assertEqual(
        [engine], [e['path'] for e in cold['cache']['files_after']]
    )

    warm_dir = os.path.join(self.tmp, 'runs', 'warm')
    self.out_dir = warm_dir
    status, _, stderr = self.run_main(self.argv(cache_state='warm'))
    self.assertEqual(0, status, stderr)
    warm = result_mod.load_result(os.path.join(warm_dir, 'result.json'))
    self.assertEqual(
        'litert-npu-ltx-2.5-distilled-f9_64x64-test-warm',
        warm['run']['config_id'],
    )
    self.assertEqual(50.0, warm['init']['total_ms'])
    self.assertEqual(0, warm['software']['runner']['compiled_partitions'])
    self.assertNotIn('WARM_RUN_COMPILED_PARTITIONS', warm['warnings'])

    # Remove engine but keep a file so warm run compiles and emits warning.
    os.remove(os.path.join(self.cache_dir, engine))
    with open(
        os.path.join(self.cache_dir, 'other.bin'), 'w', encoding='utf-8'
    ) as f:
      f.write('x')
    warm2_dir = os.path.join(self.tmp, 'runs', 'warm_recompiled')
    self.out_dir = warm2_dir
    self.assertEqual(0, self.run_main(self.argv(cache_state='warm'))[0])
    self.assertIn(
        'WARM_RUN_COMPILED_PARTITIONS', self.result(warm2_dir)['warnings']
    )

    # Cold run clears the cache and compiles again.
    cold2_dir = os.path.join(self.tmp, 'runs', 'cold2')
    self.out_dir = cold2_dir
    self.assertEqual(0, self.run_main(self.argv(cache_state='cold'))[0])
    cold2 = self.result(cold2_dir)
    self.assertEqual(500.0, cold2['init']['total_ms'])
    self.assertEqual(
        [engine], [e['path'] for e in cold2['cache']['files_after']]
    )

  def test_warm_with_missing_or_empty_cache_exits_3(self):
    status, _, stderr = self.run_main(self.argv(cache_state='warm'))
    self.assertEqual(3, status)
    self.assertIn('a warm run needs the cache directory', stderr)
    self.assertFalse(os.path.exists(self.out_dir))

    os.makedirs(self.cache_dir)
    res = self.failed_result(self.argv(cache_state='warm'), 3)
    self.assertEqual('preflight', res['error']['phase'])
    self.assertIn('missing or empty', res['error']['message'])
    self.assertIsNone(res['software']['runner']['pid'])

  def test_already_complete_and_failed_attempt_archiving(self):
    self.assertEqual(0, self.run_main(self.argv())[0])
    run_id = self.result()['run']['run_id']
    status, stdout, _ = self.run_main(self.argv())
    self.assertEqual(0, status)
    self.assertEqual(
        f'ALREADY_COMPLETE {self.out_dir}\n'
        f'RESULT {os.path.join(self.out_dir, "result.json")}'
        ' status=ok exit=0\n',
        stdout,
    )
    self.assertEqual(run_id, self.result()['run']['run_id'])
    self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'attempts')))

    self.out_dir = os.path.join(self.tmp, 'runs', 'attempts_test')
    argv = self.argv('--extra_runner_arg=--fake_fail_at=3')
    first = self.failed_result(argv, 5)
    second = self.failed_result(argv, 5)
    self.assertEqual(1, first['run']['attempt'])
    self.assertEqual(2, second['run']['attempt'])
    attempt_dir = os.path.join(self.out_dir, 'attempts', 'attempt_001')
    self.assertEqual(first, self.result(attempt_dir))

  def test_shared_gpu_and_strict_gpu_idle(self):
    with mock.patch.dict(
        os.environ, {'FAKE_NVIDIA_SMI_APPS': '77:other job:386/1704'}
    ):
      status, _, stderr = self.run_main(self.argv('--strict_gpu_idle'))
    self.assertEqual(0, status, stderr)
    warnings = self.result()['warnings']
    self.assertIn('GPU_SHARED', warnings)
    self.assertIn('GPU_SHARED_MEMORY_CHANGED', warnings)
    self.assertNotIn('GPU_BUSY_AT_START', warnings)

    self.out_dir = os.path.join(self.tmp, 'runs', 'busy_gpu')
    with mock.patch.object(vram_mod, 'IDLE_SETTLE_TIMEOUT_S', 0.5):
      with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
        res = self.failed_result(self.argv('--strict_gpu_idle'), 3)
    self.assertEqual('preflight', res['error']['phase'])
    self.assertIn('GPU_BUSY_AT_START', res['warnings'])

  def test_teardown_step_failures_do_not_leak_sampler_children(self):
    samplers = self._recorded_samplers()
    with mock.patch.object(
        run_mod, 'finish_vram', side_effect=OSError('disk full')
    ):
      status, stdout, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    self.assertIn('status=ok exit=0', stdout)
    res = self.result()
    self.assertEqual([], result_mod.validate(res))
    self.assertIn('FINALIZE_STEP_FAILED:vram', res['warnings'])
    self.assertEqual(1, len(samplers))
    sampler = samplers[0]
    for pid in sampler.child_pids:
      with self.assertRaises(ProcessLookupError):
        os.kill(pid, 0)

  def test_console_capture_writes_console_log_and_result_line(self):
    argv = self.argv()
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      status = 1
      try:
        os.close(read_end)
        os.dup2(write_end, 1)
        status = bench_ltx25_litert.main(argv, capture_console=True)
      finally:
        os._exit(status)
    os.close(write_end)
    with os.fdopen(read_end, 'r') as pipe:
      real_stdout = pipe.read()
    _, wait_status = os.waitpid(pid, 0)
    self.assertEqual(0, os.waitstatus_to_exitcode(wait_status))
    result_path = os.path.join(self.out_dir, 'result.json')
    self.assertEqual(f'RESULT {result_path} status=ok exit=0\n', real_stdout)
    self.assertIn('starting the runner', self.read('console.log'))


class ModelPathBundleDirectoryTest(BenchLtx25LitertTestCase):

  def _make_bundle_dir(
      self, name: str = 'ltx25_bundle'
  ) -> tuple[str, dict[str, str]]:
    bundle_dir = os.path.join(self.tmp, name)
    chunks_dir = os.path.join(bundle_dir, 'chunks')
    tok_dir = os.path.join(bundle_dir, 'tokenizer')
    os.makedirs(chunks_dir)
    os.makedirs(tok_dir)
    paths = {
        'manifest.json': os.path.join(bundle_dir, 'manifest.json'),
        'chunks/chunk_00.tflite': os.path.join(chunks_dir, 'chunk_00.tflite'),
        'text_embed.fp16.bin': os.path.join(bundle_dir, 'text_embed.fp16.bin'),
        'tokenizer/tokenizer.json': os.path.join(tok_dir, 'tokenizer.json'),
    }
    contents = {
        'manifest.json': b'{"chunks": 1, "format": "ltx25"}\n',
        'chunks/chunk_00.tflite': b'chunk-00-weights-payload',
        'text_embed.fp16.bin': b'text-embed-fp16-payload!',
        'tokenizer/tokenizer.json': b'{"version": "1.0"}\n',
    }
    for rel, path in paths.items():
      with open(path, 'wb') as f:
        f.write(contents[rel])
    return bundle_dir, paths

  def _expected_dir_digest(self, paths: dict[str, str]) -> tuple[str, int]:
    pairs = [
        [rel, protocol.sha256_file(paths[rel])] for rel in sorted(paths)
    ]
    digest = hashlib.sha256(
        json.dumps(
            pairs, separators=(',', ':'), sort_keys=True, allow_nan=False
        ).encode('utf-8')
    ).hexdigest()
    total_bytes = sum(os.path.getsize(path) for path in paths.values())
    return digest, total_bytes

  def test_regular_file_and_symlink_to_file_preserve_record_keys(self):
    status, stdout, stderr = self.run_main(self.argv('--dry_run'))
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    expected_keys = {'name', 'path', 'bytes', 'sha256', 'runner_model_name'}
    self.assertEqual(expected_keys, set(plan['model']))
    self.assertEqual(plan['model'], plan['inputs']['model'])
    self.assertEqual(
        protocol.sha256_file(self.model_path), plan['model']['sha256']
    )
    self.assertNotIn('kind', plan['model'])
    self.assertNotIn('file_count', plan['model'])

    status, _, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(plan['model'], res['inputs']['model'])
    self.assertEqual(plan['model'], res['software']['runner']['model'])

    # Symlink to regular file is accepted and preserves regular-file keys.
    link_path = os.path.join(self.tmp, 'model_link.bin')
    os.symlink(self.model_path, link_path)
    self.out_dir = os.path.join(self.tmp, 'runs', 'symlink_file')
    status, stdout, stderr = self.run_main(
        self.argv('--model_path', link_path, '--dry_run')
    )
    self.assertEqual(0, status, stderr)
    link_plan = json.loads(stdout)
    self.assertEqual(expected_keys, set(link_plan['model']))
    self.assertEqual(os.path.abspath(link_path), link_plan['model']['path'])
    self.assertEqual(plan['model']['bytes'], link_plan['model']['bytes'])
    self.assertEqual(plan['model']['sha256'], link_plan['model']['sha256'])
    status, _, stderr = self.run_main(self.argv('--model_path', link_path))
    self.assertEqual(0, status, stderr)
    link_res = result_mod.load_result(
        os.path.join(self.out_dir, 'result.json')
    )
    self.assertEqual(link_plan['model'], link_res['inputs']['model'])
    self.assertEqual(
        link_plan['model'], link_res['software']['runner']['model']
    )

  def test_bundle_directory_dry_run_full_run_report_and_rerun(self):
    bundle_dir, paths = self._make_bundle_dir()
    expected_sha, expected_bytes = self._expected_dir_digest(paths)
    abs_bundle = os.path.abspath(bundle_dir)

    with mock.patch.object(
        hashlib, 'file_digest', wraps=hashlib.file_digest
    ) as spy_digest:
      status, stdout, stderr = self.run_main(
          self.argv('--model_path', bundle_dir, '--dry_run')
      )
    self.assertEqual(0, status, stderr)
    self.assertGreaterEqual(spy_digest.call_count, len(paths))
    plan = json.loads(stdout)
    expected_model = {
        'name': protocol.MODEL,
        'path': abs_bundle,
        'kind': 'directory',
        'bytes': expected_bytes,
        'file_count': len(paths),
        'sha256': expected_sha,
        'runner_model_name': 'ltx25',
    }
    self.assertEqual(expected_model, plan['model'])
    self.assertEqual(expected_model, plan['inputs']['model'])
    self.assertIn(f'--model_path={abs_bundle}', plan['runner_argv'])
    self.assertFalse(os.path.exists(self.out_dir))

    # Trailing slash and relative path normalize to the exact same plan.
    status_sl, stdout_sl, stderr_sl = self.run_main(
        self.argv('--model_path', bundle_dir + os.sep, '--dry_run')
    )
    self.assertEqual(0, status_sl, stderr_sl)
    self.assertEqual(plan, json.loads(stdout_sl))

    orig_cwd = os.getcwd()
    os.chdir(self.tmp)
    self.addCleanup(os.chdir, orig_cwd)
    rel_bundle = os.path.join('.', os.path.basename(bundle_dir))
    status_rel, stdout_rel, stderr_rel = self.run_main(
        self.argv('--model_path', rel_bundle, '--dry_run')
    )
    self.assertEqual(0, status_rel, stderr_rel)
    self.assertEqual(plan, json.loads(stdout_rel))

    # Full fake run succeeds, validates, and matches report.py interop.
    status, _, stderr = self.run_main(self.argv('--model_path', bundle_dir))
    self.assertEqual(0, status, stderr)
    res = result_mod.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual([], result_mod.validate(res))
    self.assertEqual('ok', res['status'])
    self.assertTrue(res['summary']['formal'])
    self.assertEqual(expected_model, res['inputs']['model'])
    self.assertEqual(expected_model, res['software']['runner']['model'])
    self.assertEqual(
        abs_bundle, res['software']['runner']['config']['model_path']
    )

    report_md = os.path.join(self.tmp, 'bundle_report.md')
    report_json = os.path.join(self.tmp, 'bundle_report.json')
    with contextlib.redirect_stdout(io.StringIO()):
      rep_status = report.main([
          '--results', self.out_dir,
          '--out', report_md,
          '--ledger', report_json,
      ])
    self.assertEqual(0, rep_status)
    with open(report_md, encoding='utf-8') as f:
      md_text = f.read()
    with open(report_json, encoding='utf-8') as f:
      ledger = json.load(f)
    self.assertIn('## Rejected inputs\n\nNone.', md_text)
    self.assertEqual(report.LEDGER_SCHEMA, ledger['schema'])
    self.assertGreater(len(ledger['entries']), 0)

    # Unchanged bundle (even with trailing slash) hits ALREADY_COMPLETE.
    run_id = res['run']['run_id']
    status, stdout, stderr = self.run_main(
        self.argv('--model_path', bundle_dir + os.sep)
    )
    self.assertEqual(0, status, stderr)
    self.assertIn(f'ALREADY_COMPLETE {self.out_dir}\n', stdout)
    self.assertEqual(run_id, self.result()['run']['run_id'])
    self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'attempts')))

  def test_bundle_mutations_change_hash_and_block_silent_reuse(self):
    bundle_dir, paths = self._make_bundle_dir('mut_bundle')
    self.assertEqual(0, self.run_main(self.argv('--model_path', bundle_dir))[0])
    initial_res = self.result()
    sha0 = initial_res['inputs']['model']['sha256']
    fp0 = initial_res['run']['input_fingerprint']

    # 1. Modifying a chunk file in place changes sha256 and blocks reuse.
    chunk_path = paths['chunks/chunk_00.tflite']
    embed_path = paths['text_embed.fp16.bin']
    with open(chunk_path, 'wb') as f:
      f.write(b'chunk-00-weights-v2-diff')
    status, _, stderr = self.run_main(self.argv('--model_path', bundle_dir))
    self.assertEqual(3, status)
    self.assertIn('holds a finished run', stderr)

    status, _, stderr = self.run_main(
        self.argv('--model_path', bundle_dir, '--force')
    )
    self.assertEqual(0, status, stderr)
    forced_res = self.result()
    sha1 = forced_res['inputs']['model']['sha256']
    fp1 = forced_res['run']['input_fingerprint']
    self.assertNotEqual(sha0, sha1)
    self.assertNotEqual(fp0, fp1)

    # 2. Swapping contents between two equal-size files changes sha256.
    with open(chunk_path, 'rb') as f:
      chunk_bytes = f.read()
    with open(embed_path, 'rb') as f:
      embed_bytes = f.read()
    self.assertEqual(len(chunk_bytes), len(embed_bytes))
    with open(chunk_path, 'wb') as f:
      f.write(embed_bytes)
    with open(embed_path, 'wb') as f:
      f.write(chunk_bytes)
    status, stdout, stderr = self.run_main(
        self.argv('--model_path', bundle_dir, '--dry_run')
    )
    self.assertEqual(0, status, stderr)
    swapped_plan = json.loads(stdout)
    self.assertEqual(
        forced_res['inputs']['model']['bytes'], swapped_plan['model']['bytes']
    )
    self.assertEqual(
        forced_res['inputs']['model']['file_count'],
        swapped_plan['model']['file_count'],
    )
    self.assertNotEqual(sha1, swapped_plan['model']['sha256'])
    status, _, stderr = self.run_main(self.argv('--model_path', bundle_dir))
    self.assertEqual(3, status)
    self.assertIn('holds a finished run', stderr)

    # Restore swap so bundle matches forced_res again.
    with open(chunk_path, 'wb') as f:
      f.write(chunk_bytes)
    with open(embed_path, 'wb') as f:
      f.write(embed_bytes)
    status, stdout, _ = self.run_main(self.argv('--model_path', bundle_dir))
    self.assertEqual(0, status)
    self.assertIn(f'ALREADY_COMPLETE {self.out_dir}\n', stdout)

    # 3. Adding a 0-byte file keeps bytes identical but changes hash & count.
    zero_file = os.path.join(bundle_dir, 'empty.marker')
    with open(zero_file, 'wb'):
      pass
    status, stdout, stderr = self.run_main(
        self.argv('--model_path', bundle_dir, '--dry_run')
    )
    self.assertEqual(0, status, stderr)
    added_plan = json.loads(stdout)
    self.assertEqual(
        forced_res['inputs']['model']['bytes'], added_plan['model']['bytes']
    )
    self.assertEqual(
        forced_res['inputs']['model']['file_count'] + 1,
        added_plan['model']['file_count'],
    )
    self.assertNotEqual(sha1, added_plan['model']['sha256'])
    status, _, stderr = self.run_main(self.argv('--model_path', bundle_dir))
    self.assertEqual(3, status)
    self.assertIn('holds a finished run', stderr)

  def test_bundle_with_dir_symlink_loop_fifo_and_file_symlink_succeeds(self):
    bundle_dir = os.path.join(self.tmp, 'mixed_bundle')
    os.makedirs(bundle_dir)
    manifest = os.path.join(bundle_dir, 'manifest.json')
    with open(manifest, 'wb') as f:
      f.write(b'{"ok":true}\n')
    ext_chunk = os.path.join(self.tmp, 'external_chunk.tflite')
    with open(ext_chunk, 'wb') as f:
      f.write(b'linked-chunk-bytes')
    linked_chunk = os.path.join(bundle_dir, 'chunk.tflite')
    os.symlink(ext_chunk, linked_chunk)
    os.symlink('..', os.path.join(bundle_dir, 'loop_dir'))
    if hasattr(os, 'mkfifo'):
      os.mkfifo(os.path.join(bundle_dir, 'ignored_pipe'))

    expected_sha, expected_bytes = self._expected_dir_digest({
        'chunk.tflite': ext_chunk,
        'manifest.json': manifest,
    })
    status, stdout, stderr = self.run_main(
        self.argv('--model_path', bundle_dir, '--dry_run')
    )
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual('directory', plan['model']['kind'])
    self.assertEqual(2, plan['model']['file_count'])
    self.assertEqual(expected_bytes, plan['model']['bytes'])
    self.assertEqual(expected_sha, plan['model']['sha256'])

  def test_invalid_bundle_paths_exit_3_and_create_nothing(self):
    missing = os.path.join(self.tmp, 'no_such_bundle')
    broken_top = os.path.join(self.tmp, 'broken_top_link')
    os.symlink(os.path.join(self.tmp, 'nonexistent_target'), broken_top)

    empty_dir = os.path.join(self.tmp, 'empty_bundle')
    os.makedirs(empty_dir)

    nested_empty = os.path.join(self.tmp, 'nested_empty_bundle')
    os.makedirs(os.path.join(nested_empty, 'sub', 'leaf'))

    broken_only = os.path.join(self.tmp, 'broken_only_bundle')
    os.makedirs(broken_only)
    os.symlink(
        os.path.join(self.tmp, 'gone.tflite'),
        os.path.join(broken_only, 'chunk.tflite'),
    )

    broken_mixed = os.path.join(self.tmp, 'broken_mixed_bundle')
    os.makedirs(broken_mixed)
    with open(os.path.join(broken_mixed, 'manifest.json'), 'wb') as f:
      f.write(b'{}')
    os.symlink(
        os.path.join(self.tmp, 'missing_chunk.tflite'),
        os.path.join(broken_mixed, 'bad_chunk.tflite'),
    )

    self_loop_dir = os.path.join(self.tmp, 'self_loop_bundle')
    os.makedirs(self_loop_dir)
    os.symlink('self_link', os.path.join(self_loop_dir, 'self_link'))

    dir_loop_only = os.path.join(self.tmp, 'dir_loop_only_bundle')
    os.makedirs(dir_loop_only)
    os.symlink('..', os.path.join(dir_loop_only, 'loop'))

    cases: list[tuple[str, str]] = [
        (missing, 'model file not found'),
        (broken_top, 'model file not found'),
        (empty_dir, 'contains no regular files'),
        (nested_empty, 'contains no regular files'),
        (broken_only, 'broken symlink'),
        (broken_mixed, 'broken symlink'),
        (self_loop_dir, 'broken symlink'),
        (dir_loop_only, 'contains no regular files'),
    ]
    if hasattr(os, 'mkfifo'):
      top_fifo = os.path.join(self.tmp, 'top_fifo')
      os.mkfifo(top_fifo)
      cases.append((top_fifo, 'model file not found'))
      fifo_only = os.path.join(self.tmp, 'fifo_only_bundle')
      os.makedirs(fifo_only)
      os.mkfifo(os.path.join(fifo_only, 'pipe'))
      cases.append((fifo_only, 'contains no regular files'))

    if hasattr(os, 'geteuid') and os.geteuid() != 0:
      unreadable_file = os.path.join(self.tmp, 'unreadable_model.bin')
      with open(unreadable_file, 'wb') as f:
        f.write(b'secret')
      os.chmod(unreadable_file, 0o000)
      self.addCleanup(os.chmod, unreadable_file, 0o644)
      cases.append((unreadable_file, 'preflight failed'))

      unreadable_file_dir = os.path.join(self.tmp, 'unreadable_file_bundle')
      os.makedirs(unreadable_file_dir)
      secret_file = os.path.join(unreadable_file_dir, 'chunk.tflite')
      with open(secret_file, 'wb') as f:
        f.write(b'secret')
      os.chmod(secret_file, 0o000)
      self.addCleanup(os.chmod, secret_file, 0o644)
      cases.append((unreadable_file_dir, 'preflight failed'))

      unreadable_sub_dir = os.path.join(self.tmp, 'unreadable_sub_bundle')
      locked_sub = os.path.join(unreadable_sub_dir, 'locked')
      os.makedirs(locked_sub)
      with open(os.path.join(unreadable_sub_dir, 'manifest.json'), 'wb') as f:
        f.write(b'{}')
      os.chmod(locked_sub, 0o000)
      self.addCleanup(os.chmod, locked_sub, 0o755)
      cases.append((unreadable_sub_dir, 'preflight failed'))

      unreadable_top_dir = os.path.join(self.tmp, 'unreadable_top_bundle')
      os.makedirs(unreadable_top_dir)
      os.chmod(unreadable_top_dir, 0o000)
      self.addCleanup(os.chmod, unreadable_top_dir, 0o755)
      cases.append((unreadable_top_dir, 'preflight failed'))

    for bad_path, needle in cases:
      for extra in ((), ('--dry_run',)):
        with self.subTest(bad_path=os.path.basename(bad_path), extra=extra):
          status, _, stderr = self.run_main(
              self.argv('--model_path', bad_path, *extra)
          )
          self.assertEqual(3, status, stderr)
          self.assertIn(needle, stderr)
          self.assertNotIn('Traceback', stderr)
          self.assertFalse(os.path.exists(self.out_dir))

    # Also verify OSError propagation via mock (covers root environments too).
    valid_bundle, _ = self._make_bundle_dir('mock_oserror_bundle')

    def failing_walk(
        unused_top: str,
        *,
        onerror: Any = None,
        followlinks: bool = False,
    ) -> Any:
      self.assertFalse(followlinks)
      self.assertIsNotNone(onerror)
      onerror(PermissionError('denied walking subdir'))
      return iter(())

    for extra in ((), ('--dry_run',)):
      with self.subTest(mock_err='file_read', extra=extra):
        with mock.patch.object(
            bench_ltx25_litert,
            '_sha256_file_fast',
            side_effect=PermissionError('denied reading chunk'),
        ):
          status, _, stderr = self.run_main(
              self.argv('--model_path', valid_bundle, *extra)
          )
        self.assertEqual(3, status, stderr)
        self.assertIn('denied reading chunk', stderr)
        self.assertNotIn('Traceback', stderr)
        self.assertFalse(os.path.exists(self.out_dir))
      with self.subTest(mock_err='walk_onerror', extra=extra):
        with mock.patch.object(os, 'walk', side_effect=failing_walk):
          status, _, stderr = self.run_main(
              self.argv('--model_path', valid_bundle, *extra)
          )
        self.assertEqual(3, status, stderr)
        self.assertIn('denied walking subdir', stderr)
        self.assertNotIn('Traceback', stderr)
        self.assertFalse(os.path.exists(self.out_dir))


if __name__ == '__main__':
  unittest.main()
