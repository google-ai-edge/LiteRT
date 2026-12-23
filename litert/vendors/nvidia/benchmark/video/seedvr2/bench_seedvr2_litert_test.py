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
import statistics
import tempfile
import time
from typing import Any
import unittest
from unittest import mock

from litert.vendors.nvidia.benchmark.video.seedvr2 import bench_seedvr2_litert
from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import run as run_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing
from litert.vendors.nvidia.benchmark.video.seedvr2 import vram as vram_lib

_PROFILE = testing.TINY_PROFILE
_STEPS = protocol.FORMAL_STEPS
_NUMPY_AVAILABLE = importlib.util.find_spec('numpy') is not None

_VALID_TIMING: dict[str, Any] = {
    'frames': _PROFILE.frames,
    'height': _PROFILE.height,
    'width': _PROFILE.width,
    'steps': _STEPS,
    'seed': 3,
    'init_ms': 1234.5,
    'vae_encode_ms': 40.0,
    'dit_ms': 60.0,
    'vae_decode_ms': 20.0,
    'total_ms': 120.0,
}

_SAMPLE_CONFIG_LINE = (
    'OMNI_V2V_CONFIG {"model_name":"seedvr2","model_path":'
    '"/models/seedvr2_bundle.bin","backend":"npu","cache_dir":'
    '"/scratch/cache","litert_dispatch_lib_dir":"/scratch/libs",'
    '"vae_posterior":"mode","num_frames":5,"height":32,"width":32,'
    '"steps":1,"seed":0,"num_videos":7,"npu_allow_cpu_fallback":false,'
    '"nvidia_env":{}}'
)

_COLD_STDERR = (
    'INFO: [compiled_model.cc:1161] NPU JIT compilation caching enabled'
    ' with cache dir: <cache_dir>\n'
    'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
    ' 1.8.1.40 (headers 1.7.1.116)'
    ' library=<sdk>/lib/libtensorrt_rtx.so.1.8.1\n'
    'INFO: [compiler_plugin.cc:1825] Applying plugin with SDK version:'
    ' TensorRT-RTX via NvInfer headers 1.7.1 cache-schema=51\n'
    'INFO: [compiler_plugin.cc:2594] NVIDIA TensorRT-RTX compiling'
    ' partition 1/1 with 468 ops\n'
    'INFO: [tensorrt_logger.h:35] TensorRT: Engine generation completed in'
    ' 18.9871 seconds.\n'
    'INFO: [compiler_plugin.cc:2770] NVIDIA TensorRT-RTX compiled'
    ' partition 1/1: engine_bytes=472030532\n'
    'INFO: [compiler_plugin.cc:1190] NVIDIA TensorRT-RTX persisted AOT'
    ' artifact 1/1: artifact_bytes=472030683'
    ' path=<cache_dir>/nvidia/aot/tensorrt_aot.bin\n'
    'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
    ' 1.8.1.40 (headers 1.7.1.116)'
    ' library=<sdk>/lib/libtensorrt_rtx.so.1.8.1\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT'
    ' artifact for tensorrt_partition_0'
    ' (path=<cache_dir>/nvidia/aot/tensorrt_aot.bin)\n'
    'I0000 00:00:1797024843.980826 1369899 seedvr2_factory.cc:142]'
    ' OMNI_NPU_GRAPH'
    ' {"name":"seedvr2_vae_enc_0","fully_accelerated":false}\n'
)

_WARM_STDERR = (
    'INFO: [compiled_model.cc:1161] NPU JIT compilation caching enabled'
    ' with cache dir: /lab/out/cache\n'
    'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
    ' 1.8.1.40 (headers 1.7.1.116)'
    ' library=/lab/sdk/lib/libtensorrt_rtx.so.1.8.1\n'
    'INFO: [compiled_model.cc:2187] Flatbuffer model initialized from'
    ' cached model.\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT'
    ' artifact for tensorrt_partition_0'
    ' (path=/lab/out/cache/nvidia/aot/enc.bin)\n'
    'I0000 00:00:1797028856.123883  580868 seedvr2_factory.cc:177]'
    ' OMNI_NPU_GRAPH {"name":"seedvr2_vae_enc_0","fully_accelerated":true}\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT'
    ' artifact for tensorrt_partition_0'
    ' (path=/lab/out/cache/nvidia/aot/dit.bin)\n'
    'INFO: [dispatch_api.cc:8016] NVIDIA dispatch tensorrt_partition_0'
    ' provides 2 auxiliary CUDA streams\n'
    'I0000 00:00:1797028857.634446  580868 seedvr2_factory.cc:177]'
    ' OMNI_NPU_GRAPH {"name":"seedvr2_dit_0","fully_accelerated":true}\n'
    'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT'
    ' artifact for tensorrt_partition_0'
    ' (path=/lab/out/cache/nvidia/aot/dec.bin)\n'
    'I0000 00:00:1797028863.257103  580868 seedvr2_factory.cc:177]'
    ' OMNI_NPU_GRAPH {"name":"seedvr2_vae_dec_0","fully_accelerated":true}\n'
)

_SAMPLE_STDOUT = (
    'OMNI_V2V_CONFIG'
    ' {"model_name":"seedvr2","backend":"npu","num_videos":7,"nvidia_env":{'
    '"LITERT_NVIDIA_DISPATCH_CUDA_GRAPH":"0"}}\n'
    'Saved 5x32x32 clip to /lab/out/outputs/clip_000.npy\n'
    'OMNI_V2V_TIMING'
    ' {"frames":5,"height":32,"width":32,"steps":1,"seed":0,"init_ms":8881.'
    '493,"vae_encode_ms":42.0,"dit_ms":65.0,"vae_decode_ms":21.0,"total_ms"'
    ':131.5}\n'
    'Saved 5x32x32 clip to /lab/out/outputs/clip_001.npy\n'
    'OMNI_V2V_TIMING'
    ' {"frames":5,"height":32,"width":32,"steps":1,"seed":1,"init_ms":8881.'
    '493,"vae_encode_ms":40.0,"dit_ms":60.0,"vae_decode_ms":20.0,"total_ms"'
    ':122.0}\n'
    'Saved 5x32x32 clip to /lab/out/outputs/clip_006.npy\n'
    'OMNI_V2V_TIMING'
    ' {"frames":5,"height":32,"width":32,"steps":1,"seed":6,"init_ms":8881.'
    '493,"vae_encode_ms":40.0,"dit_ms":60.0,"vae_decode_ms":20.0,"total_ms"'
    ':121.0}\n'
)


def _timing_line(**changes: Any) -> str:
  return 'OMNI_V2V_TIMING ' + json.dumps({**_VALID_TIMING, **changes})


class ParseTimingLineTest(unittest.TestCase):

  def test_bare_line(self):
    self.assertEqual(
        _VALID_TIMING,
        bench_seedvr2_litert.parse_timing_line(_timing_line() + '\n'),
    )

  def test_line_behind_a_log_prefix(self):
    line = (
        'I0000 00:00:1797024843.980826 1369899 seedvr2_runner.cc:123] '
        + _timing_line()
    )
    self.assertEqual(
        _VALID_TIMING, bench_seedvr2_litert.parse_timing_line(line)
    )

  def test_extra_keys_are_kept(self):
    parsed = bench_seedvr2_litert.parse_timing_line(
        _timing_line(clip_index=3, note='ok')
    )
    self.assertEqual({**_VALID_TIMING, 'clip_index': 3, 'note': 'ok'}, parsed)

  def test_no_marker_gives_none(self):
    for line in (
        '',
        'Loading the model...',
        'OMNI_V2V_CONFIG {}',
        '{"seed":1}',
    ):
      with self.subTest(line=line):
        self.assertIsNone(bench_seedvr2_litert.parse_timing_line(line))

  def test_marker_text_inside_another_word_is_not_a_marker(self):
    for line in (
        'INFO: OMNI_V2V_TIMING_ENABLED=1',
        'INFO: OMNI_V2V_TIMING=on {"seed":1}',
        'xOMNI_V2V_TIMING {"seed":1}',
        '--noOMNI_V2V_TIMING {"seed":1}',
        '"OMNI_V2V_TIMING" {"seed":1}',
        'OMNI_V2V_TIMING{"seed":1}',
        'OMNI_V2V_CONFIG_PATH=/x',
    ):
      with self.subTest(line=line):
        self.assertIsNone(bench_seedvr2_litert.parse_timing_line(line))
        self.assertIsNone(bench_seedvr2_litert.parse_config_line(line))
        self.assertIsNone(protocol.MARKER_PATTERN.search(line))

  def test_marker_after_white_space_or_at_the_start(self):
    for line in (
        _timing_line(),
        '\t' + _timing_line(),
        'prefix: ' + _timing_line() + '\n',
        'OMNI_V2V_TIMING\t' + json.dumps(_VALID_TIMING),
    ):
      with self.subTest(line=line):
        self.assertEqual(
            _VALID_TIMING, bench_seedvr2_litert.parse_timing_line(line)
        )

  def test_first_marker_of_a_line_decides(self):
    timing = _timing_line(note='see OMNI_V2V_CONFIG')
    spaced = _timing_line(note='see OMNI_V2V_CONFIG {"a":1} for details')
    for line in (timing, spaced):
      with self.subTest(line=line):
        self.assertIsNone(bench_seedvr2_litert.parse_config_line(line))
        parsed = bench_seedvr2_litert.parse_timing_line(line)
        self.assertIsNotNone(parsed)
        self.assertEqual(3, parsed['seed'])
    config = 'OMNI_V2V_CONFIG {"note":"prints OMNI_V2V_TIMING {} per clip"}'
    self.assertIsNone(bench_seedvr2_litert.parse_timing_line(config))
    self.assertEqual(
        {'note': 'prints OMNI_V2V_TIMING {} per clip'},
        bench_seedvr2_litert.parse_config_line(config),
    )

  def test_stdout_stream_with_config_announcements_and_timings(self):
    lines = _SAMPLE_STDOUT.splitlines()
    kinds: list[str] = []
    timings: list[dict[str, Any]] = []
    for line in lines:
      config = bench_seedvr2_litert.parse_config_line(line)
      timing = bench_seedvr2_litert.parse_timing_line(line)
      self.assertEqual(
          config is not None or timing is not None,
          protocol.MARKER_PATTERN.search(line) is not None,
      )
      if config is not None:
        kinds.append('config')
        self.assertEqual(
            {'LITERT_NVIDIA_DISPATCH_CUDA_GRAPH': '0'}, config['nvidia_env']
        )
        self.assertEqual(7, config['num_videos'])
      elif timing is not None:
        kinds.append('timing')
        timings.append(timing)
      else:
        kinds.append('other')
        self.assertRegex(line, r'^Saved 5x32x32 clip to ')
    self.assertEqual(
        ['config', 'other', 'timing', 'other', 'timing', 'other', 'timing'],
        kinds,
    )
    for timing, seed in zip(timings, (0, 1, 6)):
      self.assertEqual(set(protocol.TIMING_REQUIRED_KEYS), set(timing))
      _, _, findings = bench_seedvr2_litert.validate_timing_line(
          timing, _PROFILE, _STEPS, seed
      )
      self.assertEqual([], findings)
      self.assertEqual(8881.493, timing['init_ms'])
    first = timings[0]
    self.assertGreater(
        first['total_ms'],
        first['vae_encode_ms'] + first['dit_ms'] + first['vae_decode_ms'],
    )

  def test_malformed_json_raises(self):
    for line in (
        'OMNI_V2V_TIMING {"frames":5,"steps":',
        'OMNI_V2V_TIMING',
        'OMNI_V2V_TIMING not json at all',
    ):
      with self.subTest(line=line):
        with self.assertRaisesRegex(ValueError, 'not JSON'):
          bench_seedvr2_litert.parse_timing_line(line)

  def test_non_object_payload_raises(self):
    for payload in ('[1, 2, 3]', '12', '"text"', 'null'):
      with self.subTest(payload=payload):
        with self.assertRaisesRegex(ValueError, 'not an object'):
          bench_seedvr2_litert.parse_timing_line('OMNI_V2V_TIMING ' + payload)

  def test_config_line(self):
    config = bench_seedvr2_litert.parse_config_line(_SAMPLE_CONFIG_LINE)
    self.assertIsNotNone(config)
    self.assertEqual('seedvr2', config['model_name'])
    self.assertEqual('mode', config['vae_posterior'])
    self.assertIs(config['npu_allow_cpu_fallback'], False)
    self.assertEqual({}, config['nvidia_env'])
    self.assertIsNone(
        bench_seedvr2_litert.parse_timing_line(_SAMPLE_CONFIG_LINE)
    )


class ValidateTimingTest(unittest.TestCase):

  def findings(self, **changes: Any) -> list[str]:
    _, _, findings = bench_seedvr2_litert.validate_timing_line(
        {**_VALID_TIMING, **changes}, _PROFILE, steps=_STEPS, expected_seed=3
    )
    return findings

  def test_valid_object_with_unknown_keys(self):
    self.assertEqual([], self.findings())
    self.assertEqual([], self.findings(clip_index=3, note='x'))
    self.assertEqual([], self.findings(vae_encode_ms=0, total_ms=300))
    self.assertEqual([], self.findings(postprocess_ms=1.5, write_ms=2.0))
    self.assertEqual([], self.findings(postprocess_ms=None, write_ms=None))

  def test_missing_key(self):
    for key in protocol.TIMING_REQUIRED_KEYS:
      with self.subTest(key=key):
        timing = dict(_VALID_TIMING)
        del timing[key]
        _, _, findings = bench_seedvr2_litert.validate_timing_line(
            timing, _PROFILE, _STEPS, 3
        )
        self.assertEqual([f'missing key {key}'], findings)

  def test_alias_keys_and_denoise_step_ms(self):
    aliased = dict(_VALID_TIMING)
    aliased['num_frames'] = aliased.pop('frames')
    aliased['denoise_ms'] = aliased.pop('dit_ms')
    canonical, extra, findings = bench_seedvr2_litert.validate_timing_line(
        aliased, _PROFILE, _STEPS, 3
    )
    self.assertEqual([], findings)
    self.assertEqual(_PROFILE.frames, canonical['frames'])
    self.assertEqual(60.0, canonical['dit_ms'])
    self.assertEqual({}, extra)

    stepped = dict(_VALID_TIMING)
    del stepped['dit_ms']
    stepped['denoise_step_ms'] = [60.0]
    canonical, extra, findings = bench_seedvr2_litert.validate_timing_line(
        stepped, _PROFILE, _STEPS, 3
    )
    self.assertEqual([], findings)
    self.assertEqual(60.0, canonical['dit_ms'])
    self.assertEqual({'denoise_step_ms': [60.0]}, extra)

  def test_wrong_step_count(self):
    self.assertEqual(
        ['denoise_step_ms has 2 entries, expected 1'],
        self.findings(denoise_step_ms=[30.0, 30.0]),
    )

  def test_negative_value(self):
    self.assertEqual(
        ['vae_decode_ms is -1.0, expected a finite number >= 0'],
        self.findings(vae_decode_ms=-1.0),
    )
    self.assertEqual(
        ['postprocess_ms is -0.5, expected a finite number >= 0 or null'],
        self.findings(postprocess_ms=-0.5),
    )
    self.assertEqual(
        ['write_ms is -2, expected a finite number >= 0 or null'],
        self.findings(write_ms=-2),
    )

  def test_nan_and_infinity(self):
    self.assertEqual(
        ['total_ms is nan, expected a finite number >= 0'],
        self.findings(total_ms=float('nan')),
    )
    self.assertEqual(
        ['init_ms is inf, expected a finite number >= 0'],
        self.findings(init_ms=float('inf')),
    )
    # A line that spells such a number is not JSON and is rejected whole.
    for literal in ('NaN', 'Infinity', '-Infinity', '1e999'):
      with self.subTest(literal=literal):
        with self.assertRaisesRegex(ValueError, 'payload that is not JSON'):
          bench_seedvr2_litert.parse_timing_line(
              _timing_line().replace('120.0', literal)
          )

  def test_wrong_clip_dimensions(self):
    self.assertEqual(['frames is 9, expected 5'], self.findings(frames=9))
    self.assertEqual(['height is 64, expected 32'], self.findings(height=64))
    self.assertEqual(['width is 64, expected 32'], self.findings(width=64))

  def test_wrong_steps(self):
    self.assertEqual(['steps is 4, expected 1'], self.findings(steps=4))

  def test_wrong_seed(self):
    self.assertEqual(['seed is 4, expected 3'], self.findings(seed=4))
    _, _, findings = bench_seedvr2_litert.validate_timing_line(
        {**_VALID_TIMING, 'seed': 42}, _PROFILE, _STEPS, 0
    )
    self.assertEqual(['seed is 42, expected 0'], findings)

  def test_wrong_types(self):
    self.assertEqual(
        ["seed is '3', expected an integer"], self.findings(seed='3')
    )
    self.assertEqual(
        ['steps is True, expected an integer'], self.findings(steps=True)
    )
    self.assertEqual(
        ['denoise_step_ms is not a list'], self.findings(denoise_step_ms=60.0)
    )
    self.assertEqual(
        ["vae_encode_ms is '40', expected a finite number >= 0"],
        self.findings(vae_encode_ms='40'),
    )
    self.assertEqual(
        ['postprocess_ms is True, expected a finite number >= 0 or null'],
        self.findings(postprocess_ms=True),
    )


class BuildRunnerArgvTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.inputs_dir = os.path.join(temporary.name, 'inputs')
    testing.write_inputs(self.inputs_dir, profile=_PROFILE, k=8)

  def test_default_profile_seven_clips(self):
    plan = run_lib.plan_inputs(self.inputs_dir, num_warmup=2, num_timed=5)
    argv, output_path = bench_seedvr2_litert.build_runner_argv(
        runner='/bin/seedvr2_runner',
        runner_profile=protocol.DEFAULT_RUNNER_PROFILE,
        input_plan=plan,
        out_dir='/runs/a',
        runner_cache_dir='/cache/config a',
        model_name='seedvr2',
        model_path='/models/seedvr2.bin',
        backend='npu',
        litert_dispatch_lib_dir='/libs dir',
        vae_posterior='mode',
        steps=1,
        num_warmup=2,
        num_timed=5,
    )
    self.assertEqual('/runs/a/outputs/clip.npy', output_path)
    self.assertEqual(
        [
            '/bin/seedvr2_runner',
            '--model_name=seedvr2',
            '--model_path=/models/seedvr2.bin',
            '--backend=npu',
            '--litert_dispatch_lib_dir=/libs dir',
            '--cache_dir=/cache/config a',
            f'--input_video_path={plan.input_f32}',
            f'--init_noise_path={plan.dit_noise}',
            '--vae_posterior=mode',
            '--num_frames=5',
            '--height=32',
            '--width=32',
            '--steps=1',
            '--seed=0',
            '--num_videos=7',
            '--output_path=/runs/a/outputs/clip.npy',
        ],
        argv,
    )
    self.assertEqual(
        [f'/runs/a/outputs/clip_{index:03d}.npy' for index in range(7)],
        protocol.clip_output_paths(output_path, 7),
    )

    sample_argv, _ = bench_seedvr2_litert.build_runner_argv(
        runner='/bin/seedvr2_runner',
        runner_profile=protocol.DEFAULT_RUNNER_PROFILE,
        input_plan=plan,
        out_dir='/runs/a',
        runner_cache_dir='/cache/config a',
        model_name='seedvr2',
        model_path='/models/seedvr2.bin',
        backend='npu',
        litert_dispatch_lib_dir='/libs dir',
        vae_posterior='sample',
        steps=1,
        num_warmup=2,
        num_timed=5,
    )
    self.assertIn('--vae_posterior=sample', sample_argv)
    self.assertIn(f'--vae_eps_path={plan.vae_eps}', sample_argv)

  def test_one_clip_with_prefix_and_extra_and_no_dispatch_dir(self):
    plan = run_lib.plan_inputs(self.inputs_dir, num_warmup=0, num_timed=1)
    argv, output_path = bench_seedvr2_litert.build_runner_argv(
        runner='/t/fake_v2v_runner.py',
        runner_profile=protocol.DEFAULT_RUNNER_PROFILE,
        input_plan=plan,
        out_dir='/o',
        runner_cache_dir='/c',
        model_name='seedvr2',
        model_path='/m',
        backend='cpu',
        litert_dispatch_lib_dir=None,
        vae_posterior='mode',
        steps=2,
        num_warmup=0,
        num_timed=1,
        prefix=['/usr/bin/python3', '-B'],
        extra=['--fake_fail_at=0'],
    )
    self.assertEqual('/o/outputs/clip.npy', output_path)
    self.assertEqual(
        [
            '/usr/bin/python3',
            '-B',
            '/t/fake_v2v_runner.py',
            '--model_name=seedvr2',
            '--model_path=/m',
            '--backend=cpu',
            '--cache_dir=/c',
            f'--input_video_path={plan.input_f32}',
            f'--init_noise_path={plan.dit_noise}',
            '--vae_posterior=mode',
            '--num_frames=5',
            '--height=32',
            '--width=32',
            '--steps=2',
            '--seed=0',
            '--num_videos=1',
            '--output_path=/o/outputs/clip.npy',
            '--fake_fail_at=0',
        ],
        argv,
    )
    self.assertEqual(
        ['/o/outputs/clip.npy'], protocol.clip_output_paths(output_path, 1)
    )

  def test_custom_runner_profile(self):
    plan = run_lib.plan_inputs(self.inputs_dir, num_warmup=1, num_timed=2)
    profile = protocol.RunnerProfile(
        argv=(
            '--bundle={model_path}',
            '--in={input_u8}',
            '--eps={vae_eps}',
            '--out={output}',
            '--count={num_clips}',
        ),
        output='{out_dir}/outputs/custom.npy',
    )
    argv, output_path = bench_seedvr2_litert.build_runner_argv(
        runner='/bin/runner',
        runner_profile=profile,
        input_plan=plan,
        out_dir='/o',
        runner_cache_dir='/c',
        model_name='seedvr2',
        model_path='/m',
        backend='npu',
        litert_dispatch_lib_dir=None,
        vae_posterior='mode',
        steps=1,
        num_warmup=1,
        num_timed=2,
    )
    self.assertEqual('/o/outputs/custom.npy', output_path)
    self.assertEqual(
        [
            '/bin/runner',
            '--bundle=/m',
            f'--in={plan.input_u8}',
            '--out=/o/outputs/custom.npy',
            '--count=3',
        ],
        argv,
    )


class ScanRunnerStderrTest(unittest.TestCase):

  def test_cold_run_stderr(self):
    info, warnings = bench_seedvr2_litert.scan_runner_stderr(
        _COLD_STDERR, 'cold'
    )
    self.assertEqual(
        {
            'runtime_version': '1.8.1.40',
            'headers_version': '1.7.1.116',
            'library': '<sdk>/lib/libtensorrt_rtx.so.1.8.1',
        },
        info['tensorrt_rtx'],
    )
    self.assertEqual(
        [{'name': 'seedvr2_vae_enc_0', 'fully_accelerated': False}],
        info['graphs'],
    )
    # "compiled partition 1/1" is not a second compilation.
    self.assertEqual(1, info['compiled_partitions'])
    self.assertEqual(18.9871, info['engine_build_s'])
    self.assertEqual(1, info['aot_persisted'])
    self.assertEqual(1, info['aot_mapped'])
    self.assertEqual([], info['cuda_graph_lines'])
    self.assertEqual(
        ['NPU_GRAPH_NOT_FULLY_ACCELERATED:seedvr2_vae_enc_0'], warnings
    )

  def test_warm_run_stderr(self):
    info, warnings = bench_seedvr2_litert.scan_runner_stderr(
        _WARM_STDERR, 'warm'
    )
    self.assertEqual([], warnings)
    self.assertEqual(
        {
            'runtime_version': '1.8.1.40',
            'headers_version': '1.7.1.116',
            'library': '/lab/sdk/lib/libtensorrt_rtx.so.1.8.1',
        },
        info['tensorrt_rtx'],
    )
    self.assertEqual(
        [
            {'name': 'seedvr2_vae_enc_0', 'fully_accelerated': True},
            {'name': 'seedvr2_dit_0', 'fully_accelerated': True},
            {'name': 'seedvr2_vae_dec_0', 'fully_accelerated': True},
        ],
        info['graphs'],
    )
    self.assertEqual(0, info['compiled_partitions'])
    self.assertEqual(0, info['aot_persisted'])
    self.assertEqual(3, info['aot_mapped'])
    # "auxiliary CUDA streams" says nothing about CUDA graphs.
    self.assertEqual([], info['cuda_graph_lines'])

  def test_warm_run_that_compiled(self):
    _, warnings = bench_seedvr2_litert.scan_runner_stderr(_COLD_STDERR, 'warm')
    self.assertEqual(
        [
            'NPU_GRAPH_NOT_FULLY_ACCELERATED:seedvr2_vae_enc_0',
            'WARM_RUN_COMPILED_PARTITIONS',
        ],
        warnings,
    )

  def test_graphs_partitions_and_cuda_graph_lines(self):
    cuda_lines = [
        f'INFO: [dispatch_api.cc:9] engine {index} uses CUDA graphs: yes'
        for index in range(60)
    ]
    text = '\n'.join(
        [
            'I0 x.cc:1] OMNI_NPU_GRAPH {"name":"a","fully_accelerated":true}',
            'I0 x.cc:1] OMNI_NPU_GRAPH {"name":"b","fully_accelerated":false}',
            'I0 x.cc:1] OMNI_NPU_GRAPH {"name":"c","fully_accelerated":false}',
            'I0 x.cc:1] OMNI_NPU_GRAPH {"name":"broken",',
            (
                'INFO: [p.cc:1] NVIDIA TensorRT-RTX compiling partition 1/2'
                ' with 9 ops'
            ),
            (
                'INFO: [p.cc:1] NVIDIA TensorRT-RTX compiling partition 2/2'
                ' with 8 ops'
            ),
            'INFO: [d.cc:2] Cuda Graph capture enabled',
            (
                'INFO: [t.h:35] TensorRT: Engine generation completed in 2.5'
                ' seconds.'
            ),
            (
                'INFO: [t.h:35] TensorRT: Engine generation completed in 4'
                ' seconds.'
            ),
        ]
        + cuda_lines
    )
    with self.assertLogs(level='WARNING') as logs:
      info, warnings = bench_seedvr2_litert.scan_runner_stderr(text, 'cold')
    self.assertIn('unreadable OMNI_NPU_GRAPH line', '\n'.join(logs.output))
    self.assertEqual(
        ['a', 'b', 'c'], [graph['name'] for graph in info['graphs']]
    )
    self.assertEqual(2, info['compiled_partitions'])
    self.assertEqual(6.5, info['engine_build_s'])
    self.assertEqual(0, info['aot_persisted'])
    self.assertEqual(0, info['aot_mapped'])
    self.assertEqual(50, len(info['cuda_graph_lines']))
    self.assertEqual(
        'INFO: [d.cc:2] Cuda Graph capture enabled', info['cuda_graph_lines'][0]
    )
    self.assertEqual(cuda_lines[:49], info['cuda_graph_lines'][1:])
    self.assertIsNone(info['tensorrt_rtx'])
    self.assertEqual(
        [
            'NPU_GRAPH_NOT_FULLY_ACCELERATED:b',
            'NPU_GRAPH_NOT_FULLY_ACCELERATED:c',
        ],
        warnings,
    )

  def test_stderr_with_none_of_the_lines(self):
    for text in ('', 'Loading...\nDone.\n'):
      with self.subTest(text=text):
        for state in ('cold', 'warm'):
          self.assertEqual(
              (
                  {
                      'tensorrt_rtx': None,
                      'graphs': [],
                      'compiled_partitions': 0,
                      'engine_build_s': 0.0,
                      'aot_persisted': 0,
                      'aot_mapped': 0,
                      'cuda_graph_lines': [],
                  },
                  [],
              ),
              bench_seedvr2_litert.scan_runner_stderr(text, state),
          )


class BenchSeedvr2LitertTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.inputs_dir = os.path.join(self.tmp, 'inputs dir')
    testing.write_inputs(self.inputs_dir, profile=_PROFILE, k=8)
    self.model_path = os.path.join(self.tmp, 'seedvr2_bundle.bin')
    with open(self.model_path, 'w', encoding='utf-8') as f:
      f.write('not a real bundle')
    self.out_dir = os.path.join(self.tmp, 'runs', 'run a')
    self.cache_dir = os.path.join(self.tmp, 'cache', 'config a')
    root = logging.getLogger()
    self.addCleanup(self._restore_logging, list(root.handlers), root.level)

  def _restore_logging(
      self, handlers: list[logging.Handler], level: int
  ) -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
      if handler not in handlers:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)

  def argv(
      self,
      *extra: str,
      cache_state: str = 'cold',
      env_name: str | None = 'test',
  ) -> list[str]:
    runner = testing.program_argv('fake_v2v_runner')
    argv = ['--runner', runner[-1]]
    for element in runner[:-1]:
      argv += ['--runner_prefix', element]
    for element in testing.program_argv('fake_nvidia_smi'):
      argv += ['--nvidia_smi_cmd', element]
    argv += [
        '--model_path',
        self.model_path,
        '--inputs_dir',
        self.inputs_dir,
        '--out_dir',
        self.out_dir,
        '--runner_cache_dir',
        self.cache_dir,
        '--cache_state',
        cache_state,
        '--vram_interval_ms',
        '20',
    ]
    if env_name is not None:
      argv += ['--env_name', env_name]
    return argv + list(extra)

  def run_main(self, argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = bench_seedvr2_litert.main(argv)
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
    result = self.result()
    self.assertEqual([], result_lib.validate(result))
    self.assertEqual('failed', result['status'])
    return result

  def write_profile(self, name: str, content: Any) -> str:
    path = os.path.join(self.tmp, name)
    with open(path, 'w', encoding='utf-8') as f:
      if isinstance(content, str):
        f.write(content)
      else:
        json.dump(content, f)
    return path


class UsageAndDryRunTest(BenchSeedvr2LitertTestCase):

  def test_help_exits_0(self):
    status, stdout, _ = self.run_main(['--help'])
    self.assertEqual(0, status)
    for flag in ('--runner_cache_dir', '--runner_profile', '--vae_posterior'):
      self.assertIn(flag, stdout)

  def test_usage_errors(self):
    bad_json = self.write_profile('bad.json', '{broken')
    nan_profile = self.write_profile(
        'nan.json', '{"argv": ["--steps={steps}"], "extra": NaN}'
    )
    inf_profile = self.write_profile(
        'inf.json', '{"argv": ["--steps={steps}"], "extra": Infinity}'
    )
    unknown_placeholder = self.write_profile(
        'unknown_ph.json', {'argv': ['--x={not_a_placeholder}']}
    )
    unknown_key = self.write_profile(
        'unknown_key.json', {'argv': ['--steps={steps}'], 'extra': 1}
    )
    empty_argv = self.write_profile('empty_argv.json', {'argv': []})
    self_output = self.write_profile(
        'self_output.json',
        {'argv': ['--o={output}'], 'output': '{output}/a.npy'},
    )
    optional_in_output = self.write_profile(
        'optional_out.json',
        {'argv': ['--o={output}'], 'output': '{out_dir}/{vae_eps}.npy'},
    )
    missing_profile = os.path.join(self.tmp, 'missing_profile.json')
    for extra, message in (
        (['--label', 'precision.decoder=fp16'], 'the stage must be one of'),
        (['--label', 'speed=fast'], 'is not precision.<stage>=VALUE'),
        (['--child_env', 'NOVALUE'], 'is not KEY=VALUE'),
        (['--env_name', 'Has Space'], 'env_name'),
        (['--steps', '0'], '--steps and --num_timed must be >= 1'),
        (['--num_warmup', '-1'], '--num_warmup >= 0'),
        (['--num_timed', '0'], '--steps and --num_timed must be >= 1'),
        (['--vram_interval_ms', '0'], 'must be positive'),
        (['--timeout_s', '0'], 'must be positive'),
        (['--timeout_s', '-1'], 'must be positive'),
        (['--timeout_s', 'nan'], 'must be positive and finite'),
        (['--timeout_s', 'inf'], 'must be positive and finite'),
        (['--timeout_s', 'nan', '--dry_run'], 'must be positive and finite'),
        (['--timeout_s', 'inf', '--dry_run'], 'must be positive and finite'),
        (['--vae_posterior', 'bogus'], 'invalid choice'),
        (['--runner_profile', missing_profile], 'cannot be read'),
        (['--runner_profile', bad_json], 'not valid JSON'),
        (['--runner_profile', nan_profile], 'not valid JSON'),
        (['--runner_profile', inf_profile], 'not valid JSON'),
        (['--runner_profile', unknown_placeholder], 'unknown placeholder'),
        (['--runner_profile', unknown_key], 'unknown keys'),
        (['--runner_profile', empty_argv], 'empty'),
        (['--runner_profile', self_output], 'refers to {output}'),
        (['--runner_profile', optional_in_output], 'not given'),
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(2, status, stderr)
        self.assertIn(message, stderr)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_cache_state_is_required(self):
    argv = self.argv()
    position = argv.index('--cache_state')
    del argv[position : position + 2]
    status, _, stderr = self.run_main(argv)
    self.assertEqual(2, status)
    self.assertIn('--cache_state', stderr)

  def test_dry_run_prints_the_plan_and_creates_nothing(self):
    # Named 't5_512' with tiny dimensions so dry run matches acceptance P1-A4.
    named_dir = os.path.join(self.tmp, 'inputs_t5_512')
    t5_512_tiny = protocol.make_profile(5, 16, 16, 32, 32, name='t5_512')
    testing.write_inputs(named_dir, profile=t5_512_tiny, k=8)
    before = sorted(os.listdir(self.tmp))

    argv = self.argv(
        '--dry_run',
        '--label',
        'precision.dit=fp16',
        '--child_env',
        'LITERT_NVIDIA_X=1',
        '--litert_dispatch_lib_dir',
        self.inputs_dir,
        env_name=None,
    )
    argv[argv.index('--inputs_dir') + 1] = named_dir

    # --dry_run must never import NumPy.
    with mock.patch.object(
        bench_seedvr2_litert,
        '_import_numpy',
        side_effect=AssertionError('dry_run must not import numpy'),
    ):
      status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual(
        'litert-npu-seedvr2-3b-t5_512-unnamed-cold', plan['config_id']
    )
    self.assertEqual(7, len(plan['schedule']))
    self.assertIn('--num_videos=7', plan['runner_argv'])
    self.assertIn('--vae_posterior=mode', plan['runner_argv'])
    expected_in = os.path.join(named_dir, protocol.INPUT_F32_NAME)
    self.assertIn(f'--input_video_path={expected_in}', plan['runner_argv'])
    self.assertIn(
        f'--init_noise_path={os.path.join(named_dir, protocol.DIT_NOISE_NAME)}',
        plan['runner_argv'],
    )
    self.assertFalse(
        any(arg.startswith('--vae_eps_path=') for arg in plan['runner_argv'])
    )
    self.assertEqual({'LITERT_NVIDIA_X': '1'}, plan['child_env'])
    self.assertEqual('fp16', plan['config']['precision']['dit'])
    self.assertEqual('unknown', plan['config']['precision']['vae_decoder'])
    self.assertEqual('mode', plan['config']['settings']['vae_posterior'])
    self.assertEqual([], plan['warnings'])
    runner = testing.program_argv('fake_v2v_runner')
    self.assertEqual(
        protocol.sha256_file(self.model_path), plan['model']['sha256']
    )
    self.assertEqual(protocol.sha256_file(runner[-1]), plan['runner']['sha256'])
    self.assertEqual(before, sorted(os.listdir(self.tmp)))

    # With --vae_posterior sample, --vae_eps_path is passed.
    sample_status, sample_stdout, sample_stderr = self.run_main(
        argv + ['--vae_posterior', 'sample']
    )
    self.assertEqual(0, sample_status, sample_stderr)
    sample_plan = json.loads(sample_stdout)
    self.assertIn('--vae_posterior=sample', sample_plan['runner_argv'])
    self.assertIn(
        f'--vae_eps_path={os.path.join(named_dir, protocol.VAE_EPS_NAME)}',
        sample_plan['runner_argv'],
    )
    self.assertEqual(
        'sample', sample_plan['config']['settings']['vae_posterior']
    )
    self.assertEqual(before, sorted(os.listdir(self.tmp)))

  def test_preflight_failures_exit_3_and_create_nothing(self):
    missing = os.path.join(self.tmp, 'missing')
    tampered_dir = os.path.join(self.tmp, 'tampered_inputs')
    testing.write_inputs(tampered_dir, profile=_PROFILE, k=8)
    target = os.path.join(tampered_dir, protocol.INPUT_F32_NAME)
    with open(target, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      byte = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes((byte[0] ^ 1,)))

    cases = (
        (['--model_path', missing], 'model file not found'),
        (['--runner', missing], 'runner file not found'),
        (['--litert_dispatch_lib_dir', missing], 'dispatch library directory'),
        (['--inputs_dir', missing], 'inputs directory not found'),
        (['--inputs_dir', tampered_dir], 'sha256'),
        (['--num_timed', '7'], 'k=8 noise slices, but num_warmup + num_timed'),
    )
    for extra, message in cases:
      with self.subTest(extra=extra):
        argv = self.argv()
        if extra[0] == '--inputs_dir':
          argv[argv.index('--inputs_dir') + 1] = extra[1]
        elif extra[0] == '--model_path':
          argv[argv.index('--model_path') + 1] = extra[1]
        elif extra[0] == '--runner':
          argv[argv.index('--runner') + 1] = extra[1]
        else:
          argv += list(extra)
        status, _, stderr = self.run_main(argv)
        self.assertEqual(3, status, stderr)
        self.assertIn(message, stderr)
        self.assertFalse(os.path.exists(self.out_dir))

  def test_nan_in_inputs_manifest_exits_3_for_run_and_dry_run(self):
    bad_dir = os.path.join(self.tmp, 'nan_manifest_inputs')
    testing.write_inputs(bad_dir, profile=_PROFILE, k=8)
    manifest_path = os.path.join(bad_dir, protocol.MANIFEST_NAME)
    with open(manifest_path, encoding='utf-8') as f:
      text = f.read()
    tampered = text.replace('"content_seed": 0', '"content_seed": NaN')
    self.assertNotEqual(text, tampered)
    with open(manifest_path, 'w', encoding='utf-8') as f:
      f.write(tampered)
    for extra in ((), ('--dry_run',)):
      with self.subTest(extra=extra):
        argv = self.argv(*extra)
        argv[argv.index('--inputs_dir') + 1] = bad_dir
        status, _, stderr = self.run_main(argv)
        self.assertEqual(3, status, stderr)
        self.assertIn('not valid JSON', stderr)
        self.assertNotIn('Traceback', stderr)
    self.assertFalse(os.path.exists(self.out_dir))


class SuccessfulRunTest(BenchSeedvr2LitertTestCase):

  def test_every_timing_equals_the_runner_line(self):
    status, stdout, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    result_path = os.path.join(self.out_dir, 'result.json')
    self.assertEqual(f'RESULT {result_path} status=ok exit=0\n', stdout)
    result = result_lib.load_result(result_path)
    self.assertEqual('ok', result['status'])
    self.assertTrue(result['summary']['formal'], result['summary'])

    # Parse the runner's own lines without the code under test.
    lines: list[dict[str, Any]] = []
    announcements = 0
    config_lines = 0
    for line in self.read('runner_stdout.log').splitlines():
      marker, _, payload = line.partition(' ')
      if marker == 'Saved':
        announcements += 1
        continue
      if marker == 'OMNI_V2V_CONFIG':
        config_lines += 1
        continue
      self.assertEqual('OMNI_V2V_TIMING', marker)
      lines.append(json.loads(payload))
    self.assertEqual(1, config_lines)
    self.assertEqual(7, announcements)
    self.assertEqual(7, len(lines))
    self.assertEqual(7, len(result['clips']))
    for index, (line, clip) in enumerate(zip(lines, result['clips'])):
      self.assertEqual(index, line['seed'])
      self.assertEqual(index, clip['index'])
      self.assertEqual(index, clip['seed'])
      self.assertEqual(index, clip['noise_slice'])
      self.assertEqual('warmup' if index < 2 else 'timed', clip['kind'])
      self.assertEqual(40.0, clip['vae_encode_ms'])
      self.assertEqual(60.0, clip['dit_ms'])
      self.assertEqual(20.0, clip['vae_decode_ms'])
      self.assertEqual(120.0, clip['total_ms'])
      self.assertEqual(120.0, clip['wall_ms'])
      self.assertEqual(line['vae_encode_ms'], clip['vae_encode_ms'])
      self.assertEqual(line['dit_ms'], clip['dit_ms'])
      self.assertEqual(line['vae_decode_ms'], clip['vae_decode_ms'])
      self.assertEqual(line['total_ms'], clip['total_ms'])
      self.assertEqual({}, clip['extra'])
      self.assertIsNone(clip['offload_ms'])
      self.assertIsNone(clip['postprocess_ms'])
      self.assertIsNone(clip['write_ms'])
      self.assertIsNone(clip['torch_stage_peaks_mib'])
      self.assertEqual(f'outputs/clip_{index:03d}.npy', clip['output'])
      clip_path = os.path.join(self.out_dir, clip['output'])
      protocol.check_npy_file(
          clip_path,
          protocol.DESCR_U8,
          (_PROFILE.frames, _PROFILE.height, _PROFILE.width, 3),
      )
      self.assertEqual(protocol.sha256_file(clip_path), clip['output_sha256'])
      self.assertIs(clip['degenerate'], False)
      self.assertIsNotNone(clip['pixel_stats'])
    self.assertEqual(lines[0]['init_ms'], result['init']['total_ms'])
    self.assertEqual(500.0, result['init']['total_ms'])
    self.assertIsNone(result['init']['load_ms'])
    timed_totals = [line['total_ms'] for line in lines[2:]]
    self.assertEqual(
        statistics.median(timed_totals), result['summary']['e2e_ms']['median']
    )

    config = result['config']
    self.assertEqual('litert', config['backend'])
    self.assertEqual('npu', config['mode'])
    self.assertEqual(protocol.MODEL, config['model'])
    self.assertEqual(_PROFILE.name, config['profile'])
    self.assertEqual({'vae_posterior': 'mode'}, config['settings'])
    for section in ('precision', 'accelerator'):
      self.assertEqual({'unknown'}, set(config[section].values()), section)

    runner = result['software']['runner']
    self.assertEqual(0, runner['exit_status'])
    self.assertFalse(runner['timed_out'])
    self.assertEqual('seedvr2', runner['config']['model_name'])
    self.assertEqual(protocol.MODEL, runner['model']['name'])
    self.assertEqual('seedvr2', runner['model']['runner_model_name'])
    self.assertIn('--model_name=seedvr2', runner['argv'])
    self.assertGreater(runner['spawn_to_first_timing_ms'], 0.0)
    self.assertGreaterEqual(
        runner['wall_ms'], runner['spawn_to_first_timing_ms']
    )
    self.assertEqual(
        {
            'runtime_version': '9.9.9.9',
            'headers_version': '9.9.9.1',
            'library': '/fake/sdk/lib/libtensorrt_rtx.so.9',
        },
        runner['tensorrt_rtx'],
    )
    self.assertEqual(1, runner['compiled_partitions'])
    self.assertEqual(
        ['seedvr2_vae_enc_0', 'seedvr2_dit_0', 'seedvr2_vae_dec_0'],
        [graph['name'] for graph in runner['graphs']],
    )
    self.assertEqual(1, len(runner['cuda_graph_lines']))
    with open(os.path.join(self.out_dir, 'runner_argv.json')) as f:
      self.assertEqual(runner['argv'], json.load(f)['argv'])
    self.assertIn('compiling partition', self.read('runner_stderr.log'))

    self.assertEqual('cold', result['cache']['state'])
    self.assertEqual([], result['cache']['files_before'])
    self.assertEqual(
        [os.path.join('nvidia', 'aot', 'fake_engine.bin')],
        [entry['path'] for entry in result['cache']['files_after']],
    )
    vram = result['vram']
    self.assertEqual('nvidia-smi', vram['method'])
    self.assertTrue(vram['rate_ok'])
    self.assertEqual([runner['pid']], vram['tracked_pids'])
    self.assertIsNone(vram['torch_max_memory_allocated_mib'])
    for name in ('vram_samples.csv', 'vram_process_samples.csv', 'run.log'):
      self.assertTrue(os.path.isfile(os.path.join(self.out_dir, name)), name)
    # Standard-library u8 stats work without NumPy, so no warning.
    self.assertEqual([], result['warnings'])

  def test_log_prefix_extra_keys_config_labels_and_optional_timings(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--extra_runner_arg=--fake_log_prefix',
            '--extra_runner_arg=--fake_extra_keys',
            '--extra_runner_arg=--fake_config_labels',
            '--extra_runner_arg=--fake_report_postprocess_ms=1.5',
            '--extra_runner_arg=--fake_report_write_ms=2.5',
            '--extra_runner_arg=--fake_total_ms=125.0',
            '--label',
            'precision.dit=fp8',
            '--label',
            'accelerator.vae_decoder=gpu-custom',
            '--label',
            'settings.cuda_graphs=off',
            '--label',
            'settings.note=free text = kept',
        )
    )
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(7, len(result['clips']))
    for index, clip in enumerate(result['clips']):
      self.assertEqual(125.0, clip['total_ms'])
      self.assertEqual(1.5, clip['postprocess_ms'])
      self.assertEqual(2.5, clip['write_ms'])
      self.assertEqual(
          {'clip_index': index, 'runner_note': f'clip-{index}'}, clip['extra']
      )
    config = result['config']
    # CLI labels win over OMNI_V2V_CONFIG; unknown labels are filled from it.
    self.assertEqual('fp8', config['precision']['dit'])
    self.assertEqual('bf16', config['precision']['vae_encoder'])
    self.assertEqual('bf16', config['precision']['vae_decoder'])
    self.assertNotIn('ignored_stage', config['precision'])
    self.assertEqual('tensorrt-rtx', config['accelerator']['vae_encoder'])
    self.assertEqual('tensorrt-rtx', config['accelerator']['dit'])
    self.assertEqual('gpu-custom', config['accelerator']['vae_decoder'])
    self.assertEqual('off', config['settings']['cuda_graphs'])
    self.assertEqual('free text = kept', config['settings']['note'])
    self.assertEqual('from_config', config['settings']['runner_setting'])
    # --vae_posterior is never overwritten by OMNI_V2V_CONFIG.
    self.assertEqual('mode', config['settings']['vae_posterior'])

    runner_config = result['software']['runner']['config']
    self.assertEqual('seedvr2', runner_config['model_name'])
    self.assertEqual(self.cache_dir, runner_config['cache_dir'])
    self.assertEqual(7, runner_config['num_videos'])
    self.assertEqual(0, runner_config['seed'])

  def test_no_config_line_leaves_runner_config_none(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_no_config')
    )
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertIsNone(result['software']['runner']['config'])

  def test_lookalike_lines_and_marker_words_in_the_payload(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_lookalike_lines')
    )
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(7, len(result['clips']))
    for clip in result['clips']:
      self.assertEqual(
          {'note': 'see OMNI_V2V_CONFIG and OMNI_V2V_TIMING {"x":1}'},
          clip['extra'],
      )
    self.assertEqual(
        'seedvr2', result['software']['runner']['config']['model_name']
    )
    self.assertIn('OMNI_V2V_TIMING_ENABLED=1', self.read('runner_stdout.log'))

  def test_alias_keys_and_denoise_step_ms(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_alias_keys')
    )
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(7, len(result['clips']))
    for clip in result['clips']:
      self.assertEqual(60.0, clip['dit_ms'])
      self.assertEqual({}, clip['extra'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'step_list')
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_denoise_step_ms')
    )
    self.assertEqual(0, status, stderr)
    stepped = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    for clip in stepped['clips']:
      self.assertEqual(60.0, clip['dit_ms'])
      self.assertEqual({'denoise_step_ms': [60.0]}, clip['extra'])

  def test_custom_runner_profile_end_to_end(self):
    profile_path = self.write_profile(
        'custom_profile.json',
        {
            'argv': [
                '--model_name={model_name}',
                '--model_path={model_path}',
                '--backend={backend}',
                '--cache_dir={cache_dir}',
                '--input_video_path={input_f32}',
                '--init_noise_path={dit_noise}',
                '--vae_posterior={vae_posterior}',
                '--vae_eps_path={vae_eps}',
                '--num_frames={frames}',
                '--height={height}',
                '--width={width}',
                '--steps={steps}',
                '--seed=0',
                '--num_videos={num_clips}',
                '--output_path={output}',
            ],
            'output': '{out_dir}/outputs/custom_vid.npy',
        },
    )
    status, _, stderr = self.run_main(
        self.argv(
            '--runner_profile',
            profile_path,
            '--vae_posterior',
            'sample',
        )
    )
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(
        [f'outputs/custom_vid_{index:03d}.npy' for index in range(7)],
        [clip['output'] for clip in result['clips']],
    )
    self.assertEqual(
        os.path.abspath(profile_path),
        result['software']['runner']['runner_profile'],
    )
    self.assertEqual('sample', result['config']['settings']['vae_posterior'])

  def test_single_clip_uses_the_plain_output_path(self):
    status, _, stderr = self.run_main(
        self.argv('--num_warmup', '0', '--num_timed', '1')
    )
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual(
        ['outputs/clip.npy'], [c['output'] for c in result['clips']]
    )
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_5'], result['summary']['violations']
    )

  def test_child_env_reaches_the_runner_and_not_this_process(self):
    status, _, stderr = self.run_main(
        self.argv('--child_env', 'LITERT_NVIDIA_V2V_TEST=a=b c')
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(
        {'LITERT_NVIDIA_V2V_TEST': 'a=b c'},
        self.result()['software']['runner']['config']['nvidia_env'],
    )
    self.assertNotIn('LITERT_NVIDIA_V2V_TEST', os.environ)

  def test_not_fully_accelerated_graph_is_a_warning(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_graph_not_accelerated')
    )
    self.assertEqual(0, status, stderr)
    self.assertIn(
        'NPU_GRAPH_NOT_FULLY_ACCELERATED:seedvr2_vae_enc_0',
        self.result()['warnings'],
    )

  def test_init_ms_not_constant_is_a_warning(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_vary_init_ms')
    )
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(500.0, result['init']['total_ms'])
    self.assertEqual(1, result['warnings'].count('INIT_MS_NOT_CONSTANT'))

  def test_pixel_statistics_of_the_clips(self):
    status, _, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    for clip in self.result()['clips']:
      self.assertIs(clip['degenerate'], False)
      self.assertGreater(clip['pixel_stats']['std'], 20.0)
      self.assertTrue(clip['pixel_stats']['finite'])

  def test_flat_clips_fail_the_run(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_flat_output'), 5
    )
    self.assertEqual('DegenerateClipError', result['error']['type'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual(7, len(result['clips']))
    self.assertEqual(0.0, result['clips'][0]['pixel_stats']['std'])
    self.assertIn('DEGENERATE_OUTPUT', result['summary']['violations'])

  def test_f32_output_without_numpy_records_raw_and_warns(self):
    for layout in ('ncthw', 'cthw'):
      with self.subTest(layout=layout):
        self.out_dir = os.path.join(self.tmp, 'runs', f'f32_no_np_{layout}')
        with mock.patch.object(
            bench_seedvr2_litert, '_import_numpy', return_value=None
        ):
          status, _, stderr = self.run_main(
              self.argv(
                  '--extra_runner_arg=--fake_f32_output',
                  f'--extra_runner_arg=--fake_f32_layout={layout}',
              )
          )
        self.assertEqual(0, status, stderr)
        result = result_lib.load_result(
            os.path.join(self.out_dir, 'result.json')
        )
        self.assertEqual(1, result['warnings'].count('PIXEL_STATS_UNAVAILABLE'))
        for index, clip in enumerate(result['clips']):
          self.assertEqual(f'outputs/clip_{index:03d}.npy', clip['output'])
          raw_path = os.path.join(self.out_dir, clip['output'])
          self.assertEqual(
              protocol.sha256_file(raw_path), clip['output_sha256']
          )
          self.assertIsNone(clip['pixel_stats'])
          self.assertIsNone(clip['degenerate'])

  @unittest.skipUnless(_NUMPY_AVAILABLE, 'NumPy not installed')
  def test_f32_output_conversion_with_numpy(self):
    np = importlib.import_module('numpy')
    for layout in ('ncthw', 'cthw'):
      with self.subTest(layout=layout):
        self.out_dir = os.path.join(self.tmp, 'runs', f'f32_np_{layout}')
        status, _, stderr = self.run_main(
            self.argv(
                '--extra_runner_arg=--fake_f32_output',
                f'--extra_runner_arg=--fake_f32_layout={layout}',
            )
        )
        self.assertEqual(0, status, stderr)
        result = result_lib.load_result(
            os.path.join(self.out_dir, 'result.json')
        )
        self.assertNotIn('PIXEL_STATS_UNAVAILABLE', result['warnings'])
        for index, clip in enumerate(result['clips']):
          self.assertEqual(f'outputs/clip_{index:03d}_u8.npy', clip['output'])
          u8_path = os.path.join(self.out_dir, clip['output'])
          protocol.check_npy_file(
              u8_path,
              protocol.DESCR_U8,
              (_PROFILE.frames, _PROFILE.height, _PROFILE.width, 3),
          )
          self.assertEqual(protocol.sha256_file(u8_path), clip['output_sha256'])
          self.assertIs(clip['degenerate'], False)
          self.assertGreater(clip['pixel_stats']['std'], 20.0)

          raw_path = os.path.join(
              self.out_dir, 'outputs', f'clip_{index:03d}.npy'
          )
          raw = np.load(raw_path, allow_pickle=False)
          if raw.ndim == 5:
            raw = raw[0]
          expected = np.rint(
              (
                  np.clip(
                      np.transpose(raw, (1, 2, 3, 0)),
                      np.float32(-1.0),
                      np.float32(1.0),
                  )
                  * np.float32(0.5)
                  + np.float32(0.5)
              )
              * np.float32(255.0)
          ).astype(np.uint8)
          actual = np.load(u8_path, allow_pickle=False)
          self.assertTrue(bool(np.array_equal(expected, actual)))

    # Boundary and clipping check on convert_f32_to_u8 directly.
    tiny = protocol.make_profile(1, 16, 16, 16, 16)
    src = os.path.join(self.tmp, 'edge_f32.npy')
    dst = os.path.join(self.tmp, 'edge_u8.npy')
    data = np.zeros((1, 3, 1, 16, 16), dtype='<f4')
    data[0, 0, 0, 0, 0] = -2.0  # clips to -1 -> 0
    data[0, 1, 0, 0, 0] = 0.0  # 127.5 -> rint -> 128
    data[0, 2, 0, 0, 0] = 2.0  # clips to 1 -> 255
    protocol.write_npy(src, protocol.DESCR_F32, data.shape, data.tobytes())
    self.assertTrue(bench_seedvr2_litert.convert_f32_to_u8(src, dst, tiny))
    converted = np.load(dst, allow_pickle=False)
    self.assertEqual([0, 128, 255], converted[0, 0, 0].tolist())

    # Flat f32 output becomes degenerate after conversion.
    self.out_dir = os.path.join(self.tmp, 'runs', 'f32_flat')
    flat = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_f32_output',
            '--extra_runner_arg=--fake_flat_output',
        ),
        5,
    )
    self.assertEqual('DegenerateClipError', flat['error']['type'])
    self.assertIn('DEGENERATE_OUTPUT', flat['summary']['violations'])

    # NaN in f32 output fails cleanly in generate phase.
    self.out_dir = os.path.join(self.tmp, 'runs', 'f32_nan')
    nan_res = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_f32_output',
            '--extra_runner_arg=--fake_nan_output',
        ),
        5,
    )
    self.assertEqual('generate', nan_res['error']['phase'])
    self.assertIn('non-finite', nan_res['error']['message'])


class FailureTest(BenchSeedvr2LitertTestCase):

  def test_runner_fails_before_the_first_clip(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=0'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('exited with status 3', result['error']['message'])
    self.assertEqual([], result['clips'])
    self.assertEqual(3, result['software']['runner']['exit_status'])
    self.assertIn('failing before clip 0', self.read('runner_stderr.log'))

  def test_runner_that_rejects_its_arguments(self):
    missing = os.path.join(self.tmp, 'no_video.npy')
    result = self.failed_result(
        self.argv(f'--extra_runner_arg=--input_video_path={missing}'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('exited with status 2', result['error']['message'])
    self.assertIn('InvalidArgument', self.read('runner_stderr.log'))

  def test_runner_fails_at_clip_3(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=3'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn('exited with status 3', result['error']['message'])
    self.assertEqual([0, 1, 2], [c['index'] for c in result['clips']])
    self.assertEqual(1, result['summary']['n_timed'])
    self.assertFalse(result['summary']['formal'])
    self.assertIsNotNone(result['clips'][2]['output_sha256'])

  def test_bad_json_line(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_json_at=3'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn('not JSON', result['error']['message'])
    self.assertEqual([0, 1, 2], [c['index'] for c in result['clips']])
    self.assertEqual(7, self.read('runner_stdout.log').count('OMNI_V2V_TIMING'))

  def test_bad_json_in_the_first_line_is_an_init_failure(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_json_at=0'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual([], result['clips'])

  def test_nan_in_a_timing_line_fails_the_run_and_leaves_a_result(self):
    first = self.failed_result(
        self.argv('--extra_runner_arg=--fake_nan_extra_at=0'), 4
    )
    self.assertEqual('init', first['error']['phase'])
    self.assertIn('not JSON', first['error']['message'])
    self.assertIn('NaN', first['error']['message'])
    self.assertEqual([], first['clips'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'nan_later')
    later = self.failed_result(
        self.argv('--extra_runner_arg=--fake_nan_extra_at=3'), 5
    )
    self.assertEqual('generate', later['error']['phase'])
    self.assertIn('not JSON', later['error']['message'])
    self.assertEqual([0, 1, 2], [c['index'] for c in later['clips']])

  def test_infinity_in_the_config_line_is_an_init_failure(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_infinity_config'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('not JSON', result['error']['message'])
    self.assertIn('Infinity', result['error']['message'])
    self.assertEqual([], result['clips'])

  def test_total_below_the_sum_of_the_stages_is_an_invalid_line(self):
    # The fake's stages are 40 + 60 + 20 = 120 ms.
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_total_ms=119.9'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn(
        'total_ms is 119.9, less than the sum of its stages 120.0',
        result['error']['message'],
    )
    self.assertEqual([], result['clips'])

  def test_bad_config_json_is_an_init_failure(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_config_json'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('not JSON', result['error']['message'])
    self.assertEqual([], result['clips'])

  def test_invalid_timing_line_at_0_and_later(self):
    first = self.failed_result(
        self.argv('--extra_runner_arg=--fake_invalid_timing_at=0'), 4
    )
    self.assertEqual('init', first['error']['phase'])
    self.assertIn('dit_ms is -1.0', first['error']['message'])
    self.assertEqual([], first['clips'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'invalid_later')
    later = self.failed_result(
        self.argv('--extra_runner_arg=--fake_invalid_timing_at=2'), 5
    )
    self.assertEqual('generate', later['error']['phase'])
    self.assertIn('timing line 2 is invalid', later['error']['message'])
    self.assertEqual([0, 1], [c['index'] for c in later['clips']])

  def test_wrong_seed_reported_by_runner(self):
    first = self.failed_result(
        self.argv('--extra_runner_arg=--fake_wrong_seed_at=0'), 4
    )
    self.assertEqual('init', first['error']['phase'])
    self.assertIn('seed is 100, expected 0', first['error']['message'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'wrong_seed_later')
    later = self.failed_result(
        self.argv('--extra_runner_arg=--fake_wrong_seed_at=2'), 5
    )
    self.assertEqual('generate', later['error']['phase'])
    self.assertIn('seed is 102, expected 2', later['error']['message'])

  def test_too_many_timing_lines(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_extra_line'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn(
        'more than the expected 7 timing lines were printed',
        result['error']['message'],
    )
    self.assertEqual(7, len(result['clips']))

  def test_missing_output(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_missing_output_at=4'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn(
        'outputs/clip_004.npy: the runner did not write the clip',
        result['error']['message'],
    )
    self.assertEqual(7, len(result['clips']))
    self.assertIsNone(result['clips'][4]['output_sha256'])

  def test_wrong_output_shape(self):
    u8_res = self.failed_result(
        self.argv('--extra_runner_arg=--fake_wrong_shape_at=0'), 5
    )
    self.assertEqual('generate', u8_res['error']['phase'])
    self.assertIn('shape is [5, 16, 16, 3]', u8_res['error']['message'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'wrong_f32_shape')
    f32_res = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_f32_output',
            '--extra_runner_arg=--fake_wrong_shape_at=0',
        ),
        5,
    )
    self.assertEqual('generate', f32_res['error']['phase'])
    self.assertIn('shape is [1, 3, 5, 16, 16]', f32_res['error']['message'])

  def test_wrong_output_dtype(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_wrong_dtype_at=1'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn("dtype is '<i4'", result['error']['message'])

  def test_truncated_output_payload(self):
    u8_res = self.failed_result(
        self.argv('--extra_runner_arg=--fake_truncate_output_at=2'), 5
    )
    self.assertEqual('generate', u8_res['error']['phase'])
    self.assertIn('payload size is', u8_res['error']['message'])

    self.out_dir = os.path.join(self.tmp, 'runs', 'truncated_f32')
    f32_res = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_f32_output',
            '--extra_runner_arg=--fake_truncate_output_at=1',
        ),
        5,
    )
    self.assertEqual('generate', f32_res['error']['phase'])
    self.assertIn('payload size is', f32_res['error']['message'])

  def test_corrupt_non_npy_output(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_corrupt_output_at=2'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('RunnerError', result['error']['type'])
    self.assertIn('not a .npy file', result['error']['message'])
    self.assertEqual(7, len(result['clips']))
    self.assertIsNotNone(result['clips'][1]['pixel_stats'])
    self.assertIsNone(result['clips'][2]['pixel_stats'])

  def test_output_that_cannot_be_read_is_a_generate_failure(self):
    if os.geteuid() == 0:
      self.skipTest('root reads files without permissions')
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_unreadable_output_at=0'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('RunnerError', result['error']['type'])
    self.assertIn(
        'outputs/clip_000.npy: cannot be read', result['error']['message']
    )
    self.assertEqual(7, len(result['clips']))
    self.assertIsNone(result['clips'][0]['output_sha256'])

  def test_unexpected_error_while_checking_outputs_is_a_generate_failure(self):
    real_read = protocol.read_npy_header

    def read_header(path: str) -> protocol.NpyHeader:
      if os.path.abspath(path).startswith(os.path.abspath(self.out_dir)):
        raise RuntimeError('unexpected')
      return real_read(path)

    with mock.patch.object(protocol, 'read_npy_header', read_header):
      result = self.failed_result(self.argv(), 5)
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('unexpected', result['error']['message'])
    self.assertEqual(7, len(result['clips']))

  def test_dropped_line(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_drop_line_at=4'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn(
        'timing line 4 is invalid: seed is 5, expected 4',
        result['error']['message'],
    )
    self.assertEqual([0, 1, 2, 3], [c['index'] for c in result['clips']])

  def test_dropped_last_line(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_drop_line_at=6'), 5
    )
    self.assertIn(
        '6 timing lines were printed, expected 7', result['error']['message']
    )
    self.assertEqual(6, len(result['clips']))

  def test_wrong_frame_size_reported_by_the_runner(self):
    result = self.failed_result(self.argv('--extra_runner_arg=--height=64'), 4)
    self.assertIn(
        'timing line 0 is invalid: height is 64, expected 32',
        result['error']['message'],
    )

  def test_timeout_kills_the_runner_and_its_process_group(self):
    pid_file = os.path.join(self.tmp, 'sleeper.pid')
    result = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_sleep_ms=400',
            f'--extra_runner_arg=--fake_spawn_sleeper_file={pid_file}',
            '--timeout_s',
            '1.5',
        ),
        5,
    )
    runner = result['software']['runner']
    self.assertTrue(runner['timed_out'])
    self.assertIn('did not finish within 1.5 s', result['error']['message'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertGreaterEqual(len(result['clips']), 1)
    self.assertLess(len(result['clips']), 7)
    self.assertLess(runner['exit_status'], 0)
    with self.assertRaises(ProcessLookupError):
      os.kill(runner['pid'], 0)
    with open(pid_file, encoding='utf-8') as f:
      child_pid = int(f.read().strip())
    # Give init a brief moment to reap the killed orphan in the process group.
    deadline = time.monotonic() + 2.0
    child_gone = False
    while time.monotonic() < deadline:
      try:
        os.kill(child_pid, 0)
      except ProcessLookupError:
        child_gone = True
        break
      time.sleep(0.02)
    self.assertTrue(child_gone, f'process-group child {child_pid} still alive')

  def test_timeout_before_the_first_line_is_an_init_failure(self):
    result = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_sleep_ms=5000', '--timeout_s', '0.5'
        ),
        4,
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertTrue(result['software']['runner']['timed_out'])
    self.assertEqual([], result['clips'])

  def test_runner_that_cannot_be_started(self):
    argv = self.argv()
    not_executable = os.path.join(self.tmp, 'not_executable')
    with open(not_executable, 'w', encoding='utf-8') as f:
      f.write('data')
    position = argv.index('--runner')
    end = argv.index('--nvidia_smi_cmd')
    argv[position:end] = ['--runner', not_executable]
    result = self.failed_result(argv, 4)
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual('PermissionError', result['error']['type'])


class TeardownTest(BenchSeedvr2LitertTestCase):
  """A teardown step that raises must not leak children or spoil the result."""

  def _recorded_samplers(self) -> list[vram_lib.NvidiaSmiSampler]:
    """Makes bench_seedvr2_litert record the samplers it creates."""
    samplers: list[vram_lib.NvidiaSmiSampler] = []

    class RecordingSampler(vram_lib.NvidiaSmiSampler):

      def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        samplers.append(self)

    patcher = mock.patch.object(
        bench_seedvr2_litert.vram_lib, 'NvidiaSmiSampler', RecordingSampler
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    return samplers

  def assert_sampler_children_are_gone(
      self, samplers: list[vram_lib.NvidiaSmiSampler]
  ) -> None:
    (sampler,) = samplers
    self.assertEqual(2, len(sampler.child_pids))
    for pid in sampler.child_pids:
      with self.assertRaises(ProcessLookupError):
        os.kill(pid, 0)

  def _fail_second_gpu_snapshot(self) -> list[Any]:
    real_snapshot = run_lib.gpu_snapshot
    calls: list[Any] = []

    def snapshot(*args: Any, **kwargs: Any) -> dict[str, Any]:
      calls.append(args)
      if len(calls) == 2:
        raise RuntimeError('nvidia-smi went away')
      return real_snapshot(*args, **kwargs)

    patcher = mock.patch.object(run_lib, 'gpu_snapshot', snapshot)
    patcher.start()
    self.addCleanup(patcher.stop)
    return calls

  def test_failing_gpu_snapshot_at_the_end_of_a_successful_run(self):
    samplers = self._recorded_samplers()
    calls = self._fail_second_gpu_snapshot()

    status, stdout, stderr = self.run_main(self.argv())

    self.assertEqual(0, status, stderr)
    self.assertEqual(2, len(calls))
    self.assertIn('status=ok exit=0', stdout)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertIn('FINALIZE_STEP_FAILED:gpu_snapshot', result['warnings'])
    self.assertIsNone(result['gpu']['end'])
    self.assertTrue(result['summary']['formal'])
    self.assertEqual(7, len(result['clips']))
    self.assertRegex(
        result['run']['finished_utc'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$'
    )
    self.assertEqual('nvidia-smi', result['vram']['method'])
    self.assertNotEqual([], result['cache']['files_after'])
    self.assert_sampler_children_are_gone(samplers)

  def test_failing_gpu_snapshot_at_the_end_of_a_failed_run(self):
    samplers = self._recorded_samplers()
    self._fail_second_gpu_snapshot()

    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=4'), 5
    )

    self.assertEqual('generate', result['error']['phase'])
    self.assertIn('FINALIZE_STEP_FAILED:gpu_snapshot', result['warnings'])
    self.assertEqual(4, len(result['clips']))
    self.assertEqual(2, result['summary']['n_timed'])
    self.assert_sampler_children_are_gone(samplers)

  def test_failing_vram_and_cache_steps(self):
    samplers = self._recorded_samplers()
    real_list_files = result_lib.list_files

    def list_files(directory: str) -> list[dict[str, Any]]:
      if os.path.exists(os.path.join(self.out_dir, 'runner_stdout.log')):
        raise OSError('the cache went away')
      return real_list_files(directory)

    with mock.patch.object(
        run_lib, 'finish_vram', side_effect=OSError('disk full')
    ):
      with mock.patch.object(result_lib, 'list_files', list_files):
        status, stdout, stderr = self.run_main(self.argv())

    self.assertEqual(0, status, stderr)
    self.assertIn('status=ok exit=0', stdout)
    result = self.result()
    self.assertEqual([], result_lib.validate(result))
    self.assertEqual(
        ['FINALIZE_STEP_FAILED:vram', 'FINALIZE_STEP_FAILED:cache'],
        [w for w in result['warnings'] if w.startswith('FINALIZE_STEP_FAILED')],
    )
    self.assertIsNotNone(result['gpu']['end'])
    self.assertIsNotNone(result['run']['finished_utc'])
    self.assert_sampler_children_are_gone(samplers)


class CacheAndRerunTest(BenchSeedvr2LitertTestCase):

  def test_cold_then_warm_then_cold_again(self):
    cold_dir = os.path.join(self.tmp, 'runs', 'cold')
    warm_dir = os.path.join(self.tmp, 'runs', 'warm')
    engine = os.path.join('nvidia', 'aot', 'fake_engine.bin')

    self.out_dir = cold_dir
    self.assertEqual(0, self.run_main(self.argv())[0])
    cold = self.result()
    self.assertEqual(500.0, cold['init']['total_ms'])
    self.assertEqual(1, cold['software']['runner']['compiled_partitions'])

    self.out_dir = warm_dir
    status, _, stderr = self.run_main(self.argv(cache_state='warm'))
    self.assertEqual(0, status, stderr)
    warm = result_lib.load_result(os.path.join(warm_dir, 'result.json'))
    self.assertEqual(
        f'litert-npu-seedvr2-3b-{_PROFILE.name}-test-warm',
        warm['run']['config_id'],
    )
    self.assertEqual(50.0, warm['init']['total_ms'])
    self.assertEqual(0, warm['software']['runner']['compiled_partitions'])
    self.assertEqual(
        [engine], [entry['path'] for entry in warm['cache']['files_before']]
    )
    self.assertNotIn('WARM_RUN_COMPILED_PARTITIONS', warm['warnings'])

    # A cold run empties the cache, so the runner compiles again.
    with open(os.path.join(self.cache_dir, 'stale.bin'), 'w') as f:
      f.write('stale')
    self.out_dir = os.path.join(self.tmp, 'runs', 'cold again')
    self.assertEqual(0, self.run_main(self.argv())[0])
    again = self.result()
    self.assertEqual(
        [engine, 'stale.bin'],
        [entry['path'] for entry in again['cache']['files_before']],
    )
    self.assertEqual(
        [engine], [entry['path'] for entry in again['cache']['files_after']]
    )
    self.assertEqual(500.0, again['init']['total_ms'])

  def test_warm_with_a_missing_cache_exits_3_before_anything_is_created(self):
    status, _, stderr = self.run_main(self.argv(cache_state='warm'))
    self.assertEqual(3, status)
    self.assertIn('a warm run needs the cache directory', stderr)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_warm_with_an_empty_cache_exits_3(self):
    os.makedirs(self.cache_dir)
    result = self.failed_result(self.argv(cache_state='warm'), 3)
    self.assertEqual('preflight', result['error']['phase'])
    self.assertIn('missing or empty', result['error']['message'])
    self.assertFalse(
        os.path.exists(os.path.join(self.out_dir, 'runner_stdout.log'))
    )
    self.assertIsNone(result['software']['runner']['pid'])

  def test_warm_run_that_compiles_gets_a_warning(self):
    self.out_dir = os.path.join(self.tmp, 'runs', 'cold')
    self.assertEqual(0, self.run_main(self.argv())[0])
    os.remove(os.path.join(self.cache_dir, 'nvidia', 'aot', 'fake_engine.bin'))
    with open(os.path.join(self.cache_dir, 'other.bin'), 'w') as f:
      f.write('x')
    self.out_dir = os.path.join(self.tmp, 'runs', 'warm')
    status, _, stderr = self.run_main(self.argv(cache_state='warm'))
    self.assertEqual(0, status, stderr)
    self.assertIn('WARM_RUN_COMPILED_PARTITIONS', self.result()['warnings'])

  def test_rerun_of_a_finished_configuration_does_not_start_the_runner(self):
    self.assertEqual(0, self.run_main(self.argv())[0])
    before = {
        name: self.read(name)
        for name in ('result.json', 'runner_stdout.log', 'runner_stderr.log')
    }
    run_id = self.result()['run']['run_id']
    status, stdout, _ = self.run_main(self.argv())
    self.assertEqual(0, status)
    self.assertEqual(f'ALREADY_COMPLETE {self.out_dir}\n', stdout)
    for name, content in before.items():
      self.assertEqual(content, self.read(name), name)
    self.assertEqual(run_id, self.result()['run']['run_id'])
    self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'attempts')))

    # Changing the model bundle file refuses silent reuse without --force.
    other_model = os.path.join(self.tmp, 'other_bundle.bin')
    with open(other_model, 'w', encoding='utf-8') as f:
      f.write('different bundle bytes')
    argv = self.argv()
    argv[argv.index('--model_path') + 1] = other_model
    status, _, stderr = self.run_main(argv)
    self.assertEqual(3, status)
    self.assertIn('holds a finished run', stderr)

  def test_bundle_directory_accepted_and_hashed_deterministically(self):
    bundle_dir = os.path.join(self.tmp, 'seedvr2_bundle')
    graphs_dir = os.path.join(bundle_dir, 'graphs')
    os.makedirs(graphs_dir)
    manifest_path = os.path.join(bundle_dir, 'manifest.json')
    dit_path = os.path.join(graphs_dir, 'dit.tflite')
    vae_path = os.path.join(graphs_dir, 'vae.tflite')
    with open(manifest_path, 'w', encoding='utf-8') as f:
      f.write('{"graphs": 2}\n')
    with open(dit_path, 'wb') as f:
      f.write(b'dit-graph-bytes')
    with open(vae_path, 'wb') as f:
      f.write(b'vae-graph-bytes')

    expected_pairs = [
        ['graphs/dit.tflite', protocol.sha256_file(dit_path)],
        ['graphs/vae.tflite', protocol.sha256_file(vae_path)],
        ['manifest.json', protocol.sha256_file(manifest_path)],
    ]
    expected_sha = hashlib.sha256(
        json.dumps(expected_pairs, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    expected_bytes = (
        os.path.getsize(manifest_path)
        + os.path.getsize(dit_path)
        + os.path.getsize(vae_path)
    )

    argv = self.argv('--dry_run')
    argv[argv.index('--model_path') + 1] = bundle_dir
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual(os.path.abspath(bundle_dir), plan['model']['path'])
    self.assertEqual('directory', plan['model']['kind'])
    self.assertEqual(3, plan['model']['file_count'])
    self.assertEqual(expected_bytes, plan['model']['bytes'])
    self.assertEqual(expected_sha, plan['model']['sha256'])
    self.assertIn(
        f'--model_path={os.path.abspath(bundle_dir)}', plan['runner_argv']
    )
    self.assertFalse(os.path.exists(self.out_dir))

    # Full fake run succeeds, validates, and records identical model metadata.
    run_argv = self.argv()
    run_argv[run_argv.index('--model_path') + 1] = bundle_dir
    status, _, stderr = self.run_main(run_argv)
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual([], result_lib.validate(result))
    self.assertEqual(plan['model'], result['software']['runner']['model'])
    fingerprint_before = result['run']['input_fingerprint']

    # Unchanged bundle directory hits ALREADY_COMPLETE on rerun.
    status, stdout, _ = self.run_main(run_argv)
    self.assertEqual(0, status)
    self.assertEqual(f'ALREADY_COMPLETE {self.out_dir}\n', stdout)

    # Modifying a file inside the bundle changes the hash & input_fingerprint.
    with open(dit_path, 'wb') as f:
      f.write(b'dit-graph-bytes-v2')
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    updated_plan = json.loads(stdout)
    self.assertNotEqual(expected_sha, updated_plan['model']['sha256'])
    status, _, stderr = self.run_main(run_argv)
    self.assertEqual(3, status)
    self.assertIn('holds a finished run', stderr)
    force_argv = self.argv('--force')
    force_argv[force_argv.index('--model_path') + 1] = bundle_dir
    status, _, stderr = self.run_main(force_argv)
    self.assertEqual(0, status, stderr)
    self.assertNotEqual(
        fingerprint_before, self.result()['run']['input_fingerprint']
    )

  def test_empty_or_broken_bundle_directory_exits_3(self):
    empty_dir = os.path.join(self.tmp, 'empty_bundle')
    os.makedirs(empty_dir)
    nested_empty = os.path.join(self.tmp, 'nested_empty_bundle')
    os.makedirs(os.path.join(nested_empty, 'sub', 'leaf'))
    broken_dir = os.path.join(self.tmp, 'broken_link_bundle')
    os.makedirs(broken_dir)
    os.symlink(
        os.path.join(self.tmp, 'does_not_exist.tflite'),
        os.path.join(broken_dir, 'dit.tflite'),
    )
    for bad_dir, needle in (
        (empty_dir, 'contains no regular files'),
        (nested_empty, 'contains no regular files'),
        (broken_dir, 'broken symlink'),
    ):
      for extra in ((), ('--dry_run',)):
        with self.subTest(bad_dir=os.path.basename(bad_dir), extra=extra):
          argv = self.argv(*extra)
          argv[argv.index('--model_path') + 1] = bad_dir
          status, _, stderr = self.run_main(argv)
          self.assertEqual(3, status, stderr)
          self.assertIn(needle, stderr)
          self.assertFalse(os.path.exists(self.out_dir))

  def test_failed_attempt_is_archived_by_the_next_run(self):
    argv = self.argv('--extra_runner_arg=--fake_fail_at=4')
    first = self.failed_result(argv, 5)
    second = self.failed_result(argv, 5)
    self.assertEqual(1, first['run']['attempt'])
    self.assertEqual(2, second['run']['attempt'])
    attempt_dir = os.path.join(self.out_dir, 'attempts', 'attempt_001')
    self.assertEqual(first, self.result(attempt_dir))
    for name in ('runner_stdout.log', 'runner_stderr.log', 'runner_argv.json'):
      self.assertTrue(os.path.isfile(os.path.join(attempt_dir, name)), name)
    self.assertEqual(4, len(os.listdir(os.path.join(attempt_dir, 'outputs'))))


class SharedGpuTest(BenchSeedvr2LitertTestCase):

  def test_shared_gpu_is_a_note_and_busy_gpu_fails_under_strict(self):
    with mock.patch.dict(
        os.environ, {'FAKE_NVIDIA_SMI_APPS': '77:other job:386/1704'}
    ):
      status, _, stderr = self.run_main(self.argv('--strict_gpu_idle'))
    self.assertEqual(0, status, stderr)
    warnings = self.result()['warnings']
    self.assertIn('GPU_SHARED', warnings)
    self.assertIn('GPU_SHARED_MEMORY_CHANGED', warnings)
    self.assertNotIn('GPU_BUSY_AT_START', warnings)

    self.out_dir = os.path.join(self.tmp, 'runs', 'busy')
    with mock.patch.object(vram_lib, 'IDLE_SETTLE_TIMEOUT_S', 0.5):
      with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
        result = self.failed_result(self.argv('--strict_gpu_idle'), 3)
    self.assertEqual('preflight', result['error']['phase'])
    self.assertIn('GPU_BUSY_AT_START', result['warnings'])
    self.assertIsNone(result['software']['runner']['pid'])


class ConsoleCaptureTest(BenchSeedvr2LitertTestCase):

  def test_program_entry_captures_the_console(self):
    argv = self.argv()
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      status = 1
      try:
        os.close(read_end)
        os.dup2(write_end, 1)
        status = bench_seedvr2_litert.main(argv, capture_console=True)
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


if __name__ == '__main__':
  unittest.main()
