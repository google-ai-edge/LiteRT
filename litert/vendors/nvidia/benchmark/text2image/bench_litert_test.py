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

from collections.abc import Sequence
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import os
import statistics
import tempfile
import textwrap
from typing import Any
import unittest
from unittest import mock

from litert.vendors.nvidia.benchmark.text2image import bench_litert
from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_run
from litert.vendors.nvidia.benchmark.text2image import t2i_testing
from litert.vendors.nvidia.benchmark.text2image import t2i_vram

_SIZE = 32
_STEPS = 4
_PIXEL_LIBRARIES_MISSING = (
    importlib.util.find_spec('numpy') is None
    or importlib.util.find_spec('PIL') is None
)
_VALID_TIMING = {
    'img_size': 256,
    'steps': 4,
    'seed': 3,
    'init_ms': 1234.5,
    'text_encode_ms': 30.25,
    'denoise_step_ms': [50.0, 51.5, 52.0, 53.0],
    'vae_decode_ms': 20.0,
    'total_ms': 260.0,
}
# The stdout line of a real omni_runner dry run, with its paths shortened.
_REAL_CONFIG_LINE = (
    'OMNI_T2I_CONFIG {"model_name":"flux2-klein","model_path":'
    '"/models/flux2-klein-4b.litertlm","backend":"npu","cache_dir":'
    '"/scratch/o6_dry_cache","litert_dispatch_lib_dir":"/scratch/tip/libs",'
    '"img_size":0,"steps":4,"seed":42,"num_images":1,"prompts_file":"",'
    '"init_latent_path":"","npu_allow_cpu_fallback":false,"nvidia_env":{}}'
)
# Stderr lines of the same real run, verbatim.
_REAL_STDERR = textwrap.dedent("""\
    INFO: [compiled_model.cc:1161] NPU JIT compilation caching enabled with cache dir: <cache_dir>
    INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version 1.8.1.40 (headers 1.7.1.116) library=<sdk>/lib/libtensorrt_rtx.so.1.8.1
    INFO: [compiler_plugin.cc:1825] Applying plugin with SDK version: TensorRT-RTX via NvInfer headers 1.7.1 cache-schema=51 config=ae1e3f57eb404e1da63e94e18914367d
    INFO: [compiler_plugin.cc:2264] NVIDIA TensorRT-RTX partition scan: soc=(null) total_ops=468 selected_ops=468 unsupported_kinds=0 policy=diffusion policy_rejected_ops=0 policy_rejected_kinds=0 cap_rejected_ops=0 cap_rejected_kinds=0 max_selected_ops=0
    INFO: [compiler_plugin.cc:2564] NVIDIA TensorRT-RTX AOT direct lookup is disabled under the diffusion partition policy (it does not tell apart graphs that differ only in their weights); the locator remains compatible with LiteRT's compilation cache
    INFO: [compiler_plugin.cc:2594] NVIDIA TensorRT-RTX compiling partition 1/1 with 468 ops
    INFO: [tensorrt_logger.h:35] TensorRT: Engine generation completed in 18.9871 seconds.
    INFO: [compiler_plugin.cc:2770] NVIDIA TensorRT-RTX compiled partition 1/1: engine_bytes=472030532 bytecode_bytes=472030683 cumulative_bytecode_bytes=472030683
    INFO: [compiler_plugin.cc:1190] NVIDIA TensorRT-RTX persisted AOT artifact 1/1: artifact_bytes=472030683 locator_bytes=263 path=<cache_dir>/nvidia/aot/tensorrt_aot_v2_472030683_3bb5e296a5ea9e927f3ced3f6f545e71.bin
    INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version 1.8.1.40 (headers 1.7.1.116) library=<sdk>/lib/libtensorrt_rtx.so.1.8.1
    INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact for tensorrt_partition_0 (bytes=472030683 validation=trusted_file_identity path=<cache_dir>/nvidia/aot/tensorrt_aot_v2_472030683_3bb5e296a5ea9e927f3ced3f6f545e71.bin)
    I0000 00:00:1797024843.980826 1369899 flux2_factory.cc:142] OMNI_NPU_GRAPH {"name":"flux2_textenc_0","fully_accelerated":false}
    """)
# Stdout of a real omni_runner run of 12 images on an RTX 4090 (its first
# two images and its last), verbatim but for the directories.
_REAL_4090_STDOUT = textwrap.dedent("""\
    OMNI_T2I_CONFIG {"model_name":"flux2-klein","model_path":"/lab/flux/models/flux2-klein-4b.litertlm","backend":"npu","cache_dir":"/lab/out/cache","litert_dispatch_lib_dir":"/lab/flux/libs","img_size":0,"steps":4,"seed":0,"num_images":12,"prompts_file":"/lab/flux/prompts.txt","init_latent_path":"/lab/flux/flux_latents/init_latents_h256_w256_k16.npy","npu_allow_cpu_fallback":false,"nvidia_env":{"LITERT_NVIDIA_DISPATCH_CUDA_GRAPH":"0","LITERT_NVIDIA_TENSORRT_RTX_LIBRARY":"/lab/flux/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1"}}
    Saved 256x256 image to /lab/out/s_000.png
    OMNI_T2I_TIMING {"img_size":256,"steps":4,"seed":0,"init_ms":8881.493,"text_encode_ms":56.970,"denoise_step_ms":[106.949,39.386,39.497,39.478],"vae_decode_ms":16.303,"total_ms":305.817}
    Saved 256x256 image to /lab/out/s_001.png
    OMNI_T2I_TIMING {"img_size":256,"steps":4,"seed":1,"init_ms":8881.493,"text_encode_ms":21.956,"denoise_step_ms":[39.863,38.017,38.040,38.069],"vae_decode_ms":12.730,"total_ms":190.073}
    Saved 256x256 image to /lab/out/s_011.png
    OMNI_T2I_TIMING {"img_size":256,"steps":4,"seed":11,"init_ms":8881.493,"text_encode_ms":21.067,"denoise_step_ms":[38.858,38.305,38.366,38.308],"vae_decode_ms":12.751,"total_ms":189.091}
    """)
# Stderr lines of the same run (warm: every engine comes from the cache),
# verbatim but for the directories; three of its twelve graphs.
_REAL_4090_WARM_STDERR = textwrap.dedent("""\
    INFO: [compiled_model.cc:1161] NPU JIT compilation caching enabled with cache dir: /lab/out/cache
    INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version 1.8.1.40 (headers 1.7.1.116) library=/lab/flux/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1.8.1
    INFO: [compiled_model.cc:2187] Flatbuffer model initialized from cached model.
    INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version 1.8.1.40 (headers 1.7.1.116) library=/lab/flux/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1.8.1
    INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact for tensorrt_partition_0 (bytes=472030683 validation=trusted_file_identity path=/lab/out/cache/nvidia/aot/tensorrt_aot_v2_472030683_3bb5e296a5ea9e927f3ced3f6f545e71.bin)
    INFO: [dispatch_api.cc:5318] NVIDIA dispatch creating TensorRT runtime for function tensorrt_partition_0 (inputs=4 outputs=1 engine_bytes=472030532)
    INFO: [tensorrt_logger.h:35] TensorRT: Loaded engine size: 450 MiB
    INFO: [dispatch_api.cc:685] NVIDIA dispatch released file-backed bytecode pages (bytes=4096)
    WARNING: Logging before InitGoogle() is written to STDERR
    I0000 00:00:1797028856.123883  580868 flux2_factory.cc:177] OMNI_NPU_GRAPH {"name":"flux2_textenc_0","fully_accelerated":true}
    INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact for tensorrt_partition_0 (bytes=176719236 validation=trusted_file_identity path=/lab/out/cache/nvidia/aot/tensorrt_aot_v2_176719236_2fd11fd9a5491ee2bf448c12c09d51b4.bin)
    INFO: [dispatch_api.cc:8016] NVIDIA dispatch tensorrt_partition_0 provides 2 auxiliary CUDA streams
    I0000 00:00:1797028857.634446  580868 flux2_factory.cc:177] OMNI_NPU_GRAPH {"name":"flux2_dit_initial","fully_accelerated":true}
    INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT artifact for tensorrt_partition_0 (bytes=208935287 validation=trusted_file_identity path=/lab/out/cache/nvidia/aot/tensorrt_aot_v2_208935287_73a18ade26ca9fac2f745cf00d5a1646.bin)
    I0000 00:00:1797028863.257103  580868 flux2_factory.cc:177] OMNI_NPU_GRAPH {"name":"flux2_vae","fully_accelerated":true}
    I0000 00:00:1797028863.257132  580868 omni_runner_lib.cc:922] Loaded OmniEngine 'flux2-klein' in 8.675 s.
    I0000 00:00:1797028865.971730  580868 omni_runner_lib.cc:789] Completed in 2.508 s.
    """)


def _timing_line(**changes: Any) -> str:
  return 'OMNI_T2I_TIMING ' + json.dumps({**_VALID_TIMING, **changes})


class ParseTimingLineTest(unittest.TestCase):

  def test_bare_line(self):
    self.assertEqual(
        _VALID_TIMING, bench_litert.parse_timing_line(_timing_line() + '\n')
    )

  def test_line_behind_a_log_prefix(self):
    line = (
        'I0000 00:00:1797024843.980826 1369899 omni_runner.cc:123] '
        + _timing_line()
    )
    self.assertEqual(_VALID_TIMING, bench_litert.parse_timing_line(line))

  def test_extra_keys_are_kept(self):
    parsed = bench_litert.parse_timing_line(
        _timing_line(image_index=3, prompt_index=3)
    )
    self.assertEqual(
        {**_VALID_TIMING, 'image_index': 3, 'prompt_index': 3}, parsed
    )

  def test_no_marker_gives_none(self):
    for line in (
        '',
        'Loading the model...',
        'OMNI_T2I_CONFIG {}',
        '{"seed":1}',
    ):
      with self.subTest(line=line):
        self.assertIsNone(bench_litert.parse_timing_line(line))

  def test_marker_text_inside_another_word_is_not_a_marker(self):
    for line in (
        'INFO: OMNI_T2I_TIMING_ENABLED=1',
        'INFO: OMNI_T2I_TIMING=on {"seed":1}',
        'xOMNI_T2I_TIMING {"seed":1}',
        '--noOMNI_T2I_TIMING {"seed":1}',
        '"OMNI_T2I_TIMING" {"seed":1}',
        'OMNI_T2I_TIMING{"seed":1}',
        'OMNI_T2I_CONFIG_PATH=/x',
    ):
      with self.subTest(line=line):
        self.assertIsNone(bench_litert.parse_timing_line(line))
        self.assertIsNone(bench_litert.parse_config_line(line))
        self.assertIsNone(bench_litert.MARKER_PATTERN.search(line))

  def test_marker_after_white_space_or_at_the_start(self):
    for line in (
        _timing_line(),
        '\t' + _timing_line(),
        'prefix: ' + _timing_line() + '\n',
        'OMNI_T2I_TIMING\t' + json.dumps(_VALID_TIMING),
    ):
      with self.subTest(line=line):
        self.assertEqual(_VALID_TIMING, bench_litert.parse_timing_line(line))

  def test_first_marker_of_a_line_decides(self):
    # A marker word inside the payload of the other marker changes nothing.
    timing = _timing_line(note='see OMNI_T2I_CONFIG')
    spaced = _timing_line(note='see OMNI_T2I_CONFIG {"a":1} for details')
    for line in (timing, spaced):
      with self.subTest(line=line):
        self.assertIsNone(bench_litert.parse_config_line(line))
        parsed = bench_litert.parse_timing_line(line)
        self.assertIsNotNone(parsed)
        self.assertEqual(3, parsed['seed'])
    config = 'OMNI_T2I_CONFIG {"note":"prints OMNI_T2I_TIMING {} per image"}'
    self.assertIsNone(bench_litert.parse_timing_line(config))
    self.assertEqual(
        {'note': 'prints OMNI_T2I_TIMING {} per image'},
        bench_litert.parse_config_line(config),
    )

  def test_real_stdout_of_a_4090_run(self):
    lines = _REAL_4090_STDOUT.splitlines()
    kinds = []
    timings = []
    for line in lines:
      config = bench_litert.parse_config_line(line)
      timing = bench_litert.parse_timing_line(line)
      self.assertEqual(
          config is not None or timing is not None,
          bench_litert.MARKER_PATTERN.search(line) is not None,
      )
      if config is not None:
        kinds.append('config')
        self.assertEqual(
            {
                'LITERT_NVIDIA_DISPATCH_CUDA_GRAPH': '0',
                'LITERT_NVIDIA_TENSORRT_RTX_LIBRARY': (
                    '/lab/flux/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1'
                ),
            },
            config['nvidia_env'],
        )
        self.assertEqual(12, config['num_images'])
      elif timing is not None:
        kinds.append('timing')
        timings.append(timing)
      else:
        kinds.append('other')
        self.assertRegex(line, r'^Saved 256x256 image to ')
    self.assertEqual(
        ['config', 'other', 'timing', 'other', 'timing', 'other', 'timing'],
        kinds,
    )
    for timing, seed in zip(timings, (0, 1, 11)):
      self.assertEqual(set(bench_litert.TIMING_KEYS), set(timing))
      self.assertEqual([], bench_litert.validate_timing(timing, 256, 4, seed))
      self.assertEqual(8881.493, timing['init_ms'])
    self.assertEqual(
        [106.949, 39.386, 39.497, 39.478], timings[0]['denoise_step_ms']
    )
    # The runner's own total is above the sum of the phases it reports.
    first = timings[0]
    self.assertGreater(
        first['total_ms'],
        first['text_encode_ms']
        + sum(first['denoise_step_ms'])
        + first['vae_decode_ms'],
    )

  def test_malformed_json_raises(self):
    for line in (
        'OMNI_T2I_TIMING {"img_size":256,"steps":',
        'OMNI_T2I_TIMING',
        'OMNI_T2I_TIMING not json at all',
    ):
      with self.subTest(line=line):
        with self.assertRaisesRegex(ValueError, 'not JSON'):
          bench_litert.parse_timing_line(line)

  def test_non_object_payload_raises(self):
    for payload in ('[1, 2, 3]', '12', '"text"', 'null'):
      with self.subTest(payload=payload):
        with self.assertRaisesRegex(ValueError, 'not an object'):
          bench_litert.parse_timing_line('OMNI_T2I_TIMING ' + payload)

  def test_real_config_line(self):
    config = bench_litert.parse_config_line(_REAL_CONFIG_LINE)
    self.assertIsNotNone(config)
    self.assertEqual('flux2-klein', config['model_name'])
    self.assertEqual(0, config['img_size'])
    self.assertIs(config['npu_allow_cpu_fallback'], False)
    self.assertEqual({}, config['nvidia_env'])
    self.assertIsNone(bench_litert.parse_timing_line(_REAL_CONFIG_LINE))


class ValidateTimingTest(unittest.TestCase):

  def findings(self, **changes: Any) -> Sequence[str]:
    return bench_litert.validate_timing(
        {**_VALID_TIMING, **changes}, img_size=256, steps=4, expected_seed=3
    )

  def test_valid_object_with_unknown_keys(self):
    self.assertEqual([], self.findings())
    self.assertEqual([], self.findings(image_index=3, note='x'))
    self.assertEqual([], self.findings(text_encode_ms=0, total_ms=300))

  def test_missing_key(self):
    for key in bench_litert.TIMING_KEYS:
      with self.subTest(key=key):
        timing = dict(_VALID_TIMING)
        del timing[key]
        self.assertEqual(
            [f'missing key {key}'],
            bench_litert.validate_timing(timing, 256, 4, 3),
        )

  def test_wrong_step_count(self):
    self.assertEqual(
        ['denoise_step_ms has 3 entries, expected 4'],
        self.findings(denoise_step_ms=[50.0, 51.5, 52.0]),
    )

  def test_negative_value(self):
    self.assertEqual(
        ['vae_decode_ms is -1.0, expected a finite number >= 0'],
        self.findings(vae_decode_ms=-1.0),
    )
    self.assertEqual(
        ['denoise_step_ms[2] is -0.5, expected a finite number >= 0'],
        self.findings(denoise_step_ms=[50.0, 51.5, -0.5, 53.0]),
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
    # As the runner would print it.
    parsed = bench_litert.parse_timing_line(
        _timing_line().replace('260.0', 'NaN')
    )
    self.assertIsNotNone(parsed)
    self.assertEqual(
        ['total_ms is nan, expected a finite number >= 0'],
        bench_litert.validate_timing(parsed, 256, 4, 3),
    )

  def test_wrong_img_size(self):
    self.assertEqual(
        ['img_size is 512, expected 256'], self.findings(img_size=512)
    )

  def test_wrong_steps(self):
    self.assertEqual(['steps is 8, expected 4'], self.findings(steps=8))

  def test_wrong_seed(self):
    self.assertEqual(['seed is 4, expected 3'], self.findings(seed=4))
    # The runtime's default seed must not replace a requested seed 0.
    self.assertEqual(
        ['seed is 42, expected 0'],
        bench_litert.validate_timing({**_VALID_TIMING, 'seed': 42}, 256, 4, 0),
    )

  def test_wrong_types(self):
    self.assertEqual(
        ["seed is '3', expected an integer"], self.findings(seed='3')
    )
    self.assertEqual(
        ['steps is True, expected an integer'], self.findings(steps=True)
    )
    self.assertEqual(
        ['denoise_step_ms is not a list'], self.findings(denoise_step_ms=50.0)
    )
    self.assertEqual(
        ["text_encode_ms is '30', expected a finite number >= 0"],
        self.findings(text_encode_ms='30'),
    )


class BuildRunnerArgvTest(unittest.TestCase):

  def test_twelve_images(self):
    argv = bench_litert.build_runner_argv(
        runner='/bin/omni_runner',
        model_name='flux2-klein',
        model_path='/models/b.litertlm',
        backend='npu',
        litert_dispatch_lib_dir='/libs dir',
        runner_cache_dir='/cache/config a',
        img_size=512,
        steps=4,
        num_images=12,
        prompts='/in/prompts.txt',
        latents_file='/in/init_latents_h512_w512_k16.npy',
        output_path='/runs/a/images/img.png',
    )
    self.assertEqual(
        [
            '/bin/omni_runner',
            '--model_name=flux2-klein',
            '--model_path=/models/b.litertlm',
            '--backend=npu',
            '--litert_dispatch_lib_dir=/libs dir',
            '--cache_dir=/cache/config a',
            '--img_size=512',
            '--steps=4',
            '--seed=0',
            '--num_images=12',
            '--prompts_file=/in/prompts.txt',
            '--init_latent_path=/in/init_latents_h512_w512_k16.npy',
            '--output_path=/runs/a/images/img.png',
        ],
        argv,
    )
    self.assertEqual(
        [f'/runs/a/images/img_{index:03d}.png' for index in range(12)],
        bench_litert.expected_png_paths('/runs/a/images/img.png', 12),
    )

  def test_one_image_with_prefix_and_extra_and_no_dispatch_dir(self):
    argv = bench_litert.build_runner_argv(
        runner='/t/fake_omni_runner.py',
        model_name='flux2-klein',
        model_path='/m',
        backend='cpu',
        litert_dispatch_lib_dir=None,
        runner_cache_dir='/c',
        img_size=256,
        steps=2,
        num_images=1,
        prompts='/p',
        latents_file='/l',
        output_path='/o/images/img.png',
        prefix=['/usr/bin/python3', '-B'],
        extra=['--fake_fail_at=5'],
    )
    self.assertEqual(
        [
            '/usr/bin/python3',
            '-B',
            '/t/fake_omni_runner.py',
            '--model_name=flux2-klein',
            '--model_path=/m',
            '--backend=cpu',
            '--cache_dir=/c',
            '--img_size=256',
            '--steps=2',
            '--seed=0',
            '--num_images=1',
            '--prompts_file=/p',
            '--init_latent_path=/l',
            '--output_path=/o/images/img.png',
            '--fake_fail_at=5',
        ],
        argv,
    )
    self.assertEqual(
        ['/o/images/img.png'],
        bench_litert.expected_png_paths('/o/images/img.png', 1),
    )


class ScanRunnerStderrTest(unittest.TestCase):

  def test_real_stderr_of_a_cold_run(self):
    info, warnings = bench_litert.scan_runner_stderr(_REAL_STDERR, 'cold')
    self.assertEqual(
        {
            'runtime_version': '1.8.1.40',
            'headers_version': '1.7.1.116',
            'library': '<sdk>/lib/libtensorrt_rtx.so.1.8.1',
        },
        info['tensorrt_rtx'],
    )
    self.assertEqual(
        [{'name': 'flux2_textenc_0', 'fully_accelerated': False}],
        info['graphs'],
    )
    # "compiled partition 1/1" is not a second compilation.
    self.assertEqual(1, info['compiled_partitions'])
    self.assertEqual(18.9871, info['engine_build_s'])
    self.assertEqual(1, info['aot_persisted'])
    self.assertEqual(1, info['aot_mapped'])
    self.assertEqual([], info['cuda_graph_lines'])
    self.assertEqual(
        ['NPU_GRAPH_NOT_FULLY_ACCELERATED:flux2_textenc_0'], warnings
    )

  def test_real_stderr_of_a_warm_4090_run(self):
    info, warnings = bench_litert.scan_runner_stderr(
        _REAL_4090_WARM_STDERR, 'warm'
    )
    self.assertEqual([], warnings)
    self.assertEqual(
        {
            'runtime_version': '1.8.1.40',
            'headers_version': '1.7.1.116',
            'library': (
                '/lab/flux/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1.8.1'
            ),
        },
        info['tensorrt_rtx'],
    )
    self.assertEqual(
        [
            {'name': 'flux2_textenc_0', 'fully_accelerated': True},
            {'name': 'flux2_dit_initial', 'fully_accelerated': True},
            {'name': 'flux2_vae', 'fully_accelerated': True},
        ],
        info['graphs'],
    )
    self.assertEqual(0, info['compiled_partitions'])
    self.assertEqual(0, info['aot_persisted'])
    self.assertEqual(3, info['aot_mapped'])
    # "auxiliary CUDA streams" says nothing about CUDA graphs.
    self.assertEqual([], info['cuda_graph_lines'])

  def test_warm_run_that_compiled(self):
    _, warnings = bench_litert.scan_runner_stderr(_REAL_STDERR, 'warm')
    self.assertEqual(
        [
            'NPU_GRAPH_NOT_FULLY_ACCELERATED:flux2_textenc_0',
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
      info, warnings = bench_litert.scan_runner_stderr(text, 'cold')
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
              bench_litert.scan_runner_stderr(text, state),
          )


class BenchLitertTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.latents_dir = os.path.join(self.tmp, 'latents dir')
    self.latents_path = t2i_testing.write_latents(
        self.latents_dir, _SIZE, _SIZE, 16
    )
    self.model_path = os.path.join(self.tmp, 'bundle.litertlm')
    with open(self.model_path, 'w') as f:
      f.write('not a real bundle')
    self.out_dir = os.path.join(self.tmp, 'runs', 'run a')
    self.cache_dir = os.path.join(self.tmp, 'cache', 'config a')
    root = logging.getLogger()
    self.addCleanup(self._restore_logging, list(root.handlers), root.level)

  def _restore_logging(self, handlers, level):
    root = logging.getLogger()
    for handler in list(root.handlers):
      if handler not in handlers:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)

  def argv(self, *extra: str, cache_state: str = 'cold') -> list[str]:
    runner = t2i_testing.program_argv('fake_omni_runner')
    argv = ['--runner', runner[-1]]
    for element in runner[:-1]:
      argv += ['--runner_prefix', element]
    for element in t2i_testing.program_argv('fake_nvidia_smi'):
      argv += ['--nvidia_smi_cmd', element]
    return argv + [
        '--model_path', self.model_path,
        '--latents_dir', self.latents_dir,
        '--out_dir', self.out_dir,
        '--runner_cache_dir', self.cache_dir,
        '--cache_state', cache_state,
        '--height', str(_SIZE),
        '--width', str(_SIZE),
        '--max_sequence_length', '256',
        '--env_name', 'test',
        '--vram_interval_ms', '20',
        *extra,
    ]  # pyformat: disable

  def run_main(self, argv) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = bench_litert.main(argv)
    return status, stdout.getvalue(), stderr.getvalue()

  def result(self, out_dir: str | None = None) -> dict[str, Any]:
    path = os.path.join(out_dir or self.out_dir, 'result.json')
    with open(path, encoding='utf-8') as f:
      return json.load(f)

  def read(self, name: str) -> str:
    with open(os.path.join(self.out_dir, name), encoding='utf-8') as f:
      return f.read()

  def failed_result(self, argv, expected_status: int) -> dict[str, Any]:
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(expected_status, status, stderr)
    self.assertIn(f'status=failed exit={expected_status}', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('failed', result['status'])
    return result


class UsageAndDryRunTest(BenchLitertTestCase):

  def test_help_exits_0(self):
    status, stdout, _ = self.run_main(['--help'])
    self.assertEqual(0, status)
    self.assertIn('--runner_cache_dir', stdout)

  def test_usage_errors(self):
    for extra, message in (
        (['--width', '64'], 'must be equal'),
        (['--label', 'precision.decoder=fp16'], 'the stage must be one of'),
        (['--label', 'speed=fast'], 'is not precision.<stage>=VALUE'),
        (['--child_env', 'NOVALUE'], 'is not KEY=VALUE'),
        (['--env_name', 'Has Space'], 'env_name'),
        (['--timeout_s', '0'], 'must be positive'),
        (['--timeout_s', '-1'], 'must be positive'),
        (['--timeout_s', 'nan'], 'must be positive and finite'),
        (['--timeout_s', 'inf'], 'must be positive and finite'),
        (['--timeout_s', 'nan', '--dry_run'], 'must be positive and finite'),
        (['--timeout_s', 'inf', '--dry_run'], 'must be positive and finite'),
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(2, status)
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
    before = sorted(os.listdir(self.tmp))
    status, stdout, _ = self.run_main(
        self.argv(
            '--dry_run',
            '--label',
            'precision.transformer=fp16',
            '--child_env',
            'LITERT_NVIDIA_X=1',
            '--litert_dispatch_lib_dir',
            self.latents_dir,
        )  # pyformat: disable
    )
    self.assertEqual(0, status)
    plan = json.loads(stdout)
    self.assertEqual(
        f'litert-npu-flux2-klein-4b-{_SIZE}x{_SIZE}-t256-test-cold',
        plan['config_id'],
    )
    self.assertEqual(12, len(plan['schedule']))
    runner = t2i_testing.program_argv('fake_omni_runner')
    self.assertEqual(
        bench_litert.build_runner_argv(
            runner=runner[-1],
            model_name='flux2-klein',
            model_path=self.model_path,
            backend='npu',
            litert_dispatch_lib_dir=self.latents_dir,
            runner_cache_dir=self.cache_dir,
            img_size=_SIZE,
            steps=_STEPS,
            num_images=12,
            prompts=t2i_testing.PROMPTS_PATH,
            latents_file=self.latents_path,
            output_path=os.path.join(self.out_dir, 'images', 'img.png'),
            prefix=runner[:-1],
        ),
        plan['runner_argv'],
    )
    self.assertEqual({'LITERT_NVIDIA_X': '1'}, plan['child_env'])
    self.assertEqual('fp16', plan['config']['precision']['transformer'])
    self.assertEqual('unknown', plan['config']['precision']['vae'])
    self.assertEqual(
        t2i_protocol.sha256_file(self.model_path),
        plan['inputs']['model']['sha256'],
    )
    self.assertEqual(
        t2i_protocol.sha256_file(runner[-1]), plan['inputs']['runner']['sha256']
    )
    self.assertEqual(before, sorted(os.listdir(self.tmp)))

  def test_model_name_defaults_from_model_and_explicit_override_wins(self):
    self.assertEqual(
        {
            'flux2-klein-4b': 'flux2-klein',
            'flux3-image-klein': 'flux3-klein',
            'bonsai-flux2': 'bonsai-flux2',
        },
        dict(bench_litert.RUNNER_MODEL_NAMES),
    )
    cases = (
        (None, 'flux2-klein'),
        ('flux3-image-klein', 'flux3-klein'),
        ('bonsai-flux2', 'bonsai-flux2'),
        ('foo-bar', 'foo-bar'),
    )
    for model, expected_name in cases:
      with self.subTest(model=model):
        extra = ['--dry_run']
        if model is not None:
          extra += ['--model', model]
        status, stdout, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(0, status, stderr)
        plan = json.loads(stdout)
        self.assertIn(f'--model_name={expected_name}', plan['runner_argv'])
        self.assertEqual(
            expected_name, plan['inputs']['model']['runner_model_name']
        )

        # An explicit --model_name always wins.
        status, stdout, stderr = self.run_main(
            self.argv(*extra, '--model_name', 'x')
        )
        self.assertEqual(0, status, stderr)
        override = json.loads(stdout)
        self.assertIn('--model_name=x', override['runner_argv'])
        self.assertEqual('x', override['inputs']['model']['runner_model_name'])

  def test_bonsai_flux2_dry_run(self):
    latents_256 = os.path.join(self.tmp, 'latents_256')
    t2i_testing.write_latents(latents_256, 256, 256, 16)
    before = sorted(os.listdir(self.tmp))
    argv = self.argv('--dry_run', '--model', 'bonsai-flux2')
    argv[argv.index('--latents_dir') + 1] = latents_256
    argv[argv.index('--height') + 1] = '256'
    argv[argv.index('--width') + 1] = '256'
    argv[argv.index('--max_sequence_length') + 1] = '256'
    env_pos = argv.index('--env_name')
    del argv[env_pos : env_pos + 2]

    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual(
        'litert-npu-bonsai-flux2-256x256-t256-unnamed-cold', plan['config_id']
    )
    self.assertEqual('bonsai-flux2', plan['config']['model'])
    self.assertEqual(4, plan['config']['steps'])
    self.assertEqual(1.0, plan['config']['guidance_scale'])
    self.assertEqual(
        'bonsai-flux2', plan['inputs']['model']['runner_model_name']
    )
    for flag in (
        '--model_name=bonsai-flux2',
        '--img_size=256',
        '--steps=4',
        '--num_images=12',
    ):
      self.assertIn(flag, plan['runner_argv'])
    self.assertEqual(before, sorted(os.listdir(self.tmp)))

  def test_preflight_failures_exit_3_and_create_nothing(self):
    missing = os.path.join(self.tmp, 'missing')
    cases = (
        (['--model_path', missing], 'model file not found'),
        (['--runner', missing], 'runner file not found'),
        (['--litert_dispatch_lib_dir', missing], 'dispatch library directory'),
        (['--num_timed', '15'], 'K is 16 slices, but 17 are needed'),
        (['--prompts', missing], 'missing'),
    )
    for extra, message in cases:
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(3, status)
        self.assertIn(message, stderr)
        self.assertFalse(os.path.exists(self.out_dir))


class SuccessfulRunTest(BenchLitertTestCase):

  def test_every_timing_equals_the_runner_line(self):
    status, stdout, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    result_path = os.path.join(self.out_dir, 'result.json')
    self.assertEqual(f'RESULT {result_path} status=ok exit=0\n', stdout)
    result = t2i_result.load_result(result_path)
    self.assertEqual('ok', result['status'])
    self.assertTrue(result['summary']['formal'], result['summary'])

    # The runner's own lines, parsed here without the code under test.
    lines = []
    announcements = 0
    for line in self.read('runner_stdout.log').splitlines():
      marker, _, payload = line.partition(' ')
      if marker == 'Saved':
        # Like the real runner, the fake announces every image it wrote.
        announcements += 1
        continue
      self.assertEqual('OMNI_T2I_TIMING', marker)
      lines.append(json.loads(payload))
    self.assertEqual(12, announcements)
    self.assertEqual(12, len(lines))
    self.assertEqual(12, len(result['images']))
    prompts = t2i_protocol.load_prompts(t2i_testing.PROMPTS_PATH)
    for index, (line, image) in enumerate(zip(lines, result['images'])):
      self.assertEqual(index, line['seed'])
      self.assertEqual(index, image['index'])
      self.assertEqual(index, image['seed'])
      self.assertEqual(index, image['latent_slice'])
      self.assertEqual(index % 8, image['prompt_index'])
      self.assertEqual('warmup' if index < 2 else 'timed', image['kind'])
      self.assertEqual(line['text_encode_ms'], image['text_encode_ms'])
      self.assertEqual(line['denoise_step_ms'], image['denoise_step_ms'])
      self.assertEqual(line['vae_decode_ms'], image['vae_decode_ms'])
      self.assertEqual(line['total_ms'], image['total_ms'])
      self.assertEqual({}, image['extra'])
      self.assertIsNone(image['postprocess_ms'])
      self.assertEqual(f'images/img_{index:03d}.png', image['png'])
      png_path = os.path.join(self.out_dir, image['png'])
      self.assertEqual((_SIZE, _SIZE), bench_litert.read_png_size(png_path))
      self.assertEqual(t2i_protocol.sha256_file(png_path), image['png_sha256'])
      self.assertEqual(
          hashlib.sha256(prompts[index % 8].encode('utf-8')).hexdigest(),
          image['prompt_sha256'],
      )
    self.assertEqual(lines[0]['init_ms'], result['init']['total_ms'])
    self.assertEqual(500.0, result['init']['total_ms'])  # A cold fake run.
    self.assertIsNone(result['init']['load_ms'])
    timed_totals = [line['total_ms'] for line in lines[2:]]
    self.assertEqual(
        statistics.median(timed_totals), result['summary']['e2e_ms']['median']
    )

    config = result['config']
    self.assertEqual('litert', config['backend'])
    self.assertEqual('npu', config['mode'])
    self.assertEqual('flux2-klein-4b', config['model'])
    self.assertEqual('flux2-klein-4b', result['inputs']['model']['name'])
    self.assertEqual(
        'flux2-klein', result['inputs']['model']['runner_model_name']
    )
    self.assertIn(
        '--model_name=flux2-klein', result['software']['runner']['argv']
    )
    self.assertEqual(256, config['max_sequence_length'])
    for section in ('precision', 'accelerator'):
      self.assertEqual({'unknown'}, set(config[section].values()), section)
    self.assertEqual({'unknown'}, set(config['settings'].values()))

    runner = result['software']['runner']
    self.assertEqual(0, runner['exit_status'])
    self.assertFalse(runner['timed_out'])
    self.assertIsNone(runner['config'])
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
        ['flux2_textenc_0', 'flux2_dit_0'],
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
    pixel_warning = (
        ['PIXEL_STATS_UNAVAILABLE'] if _PIXEL_LIBRARIES_MISSING else []
    )
    self.assertEqual(pixel_warning, result['warnings'])

  def test_log_prefix_extra_keys_and_config(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--extra_runner_arg=--fake_log_prefix',
            '--extra_runner_arg=--fake_extra_keys',
            '--extra_runner_arg=--fake_emit_config',
            '--label',
            'precision.transformer=fp16',
            '--label',
            'accelerator.transformer=tensorrt-rtx',
            '--label',
            'settings.cuda_graphs=off',
            '--label',
            'settings.note=free text = kept',
        )  # pyformat: disable
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(12, len(result['images']))
    for index, image in enumerate(result['images']):
      self.assertEqual(
          {'image_index': index, 'prompt_index': index % 8}, image['extra']
      )
    config = result['config']
    self.assertEqual('fp16', config['precision']['transformer'])
    self.assertEqual('unknown', config['precision']['text_encoder'])
    self.assertEqual('unknown', config['precision']['vae'])
    self.assertEqual('tensorrt-rtx', config['accelerator']['transformer'])
    self.assertEqual('unknown', config['accelerator']['vae'])
    self.assertEqual('off', config['settings']['cuda_graphs'])
    self.assertEqual('free text = kept', config['settings']['note'])
    self.assertEqual('unknown', config['settings']['engine_cache'])
    runner_config = result['software']['runner']['config']
    self.assertEqual('flux2-klein', runner_config['model_name'])
    self.assertEqual(self.cache_dir, runner_config['cache_dir'])
    self.assertEqual(12, runner_config['num_images'])
    self.assertEqual(self.latents_path, runner_config['init_latent_path'])
    self.assertEqual(0, runner_config['seed'])

  def test_lookalike_lines_and_marker_words_in_the_payload(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--extra_runner_arg=--fake_lookalike_lines',
            '--extra_runner_arg=--fake_emit_config',
        )
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(12, len(result['images']))
    for image in result['images']:
      self.assertEqual(
          {'note': 'see OMNI_T2I_CONFIG and OMNI_T2I_TIMING {"x":1}'},
          image['extra'],
      )
    # The config is the one the runner printed, not a timing payload.
    self.assertEqual(
        'flux2-klein', result['software']['runner']['config']['model_name']
    )
    self.assertIn('OMNI_T2I_TIMING_ENABLED=1', self.read('runner_stdout.log'))

  def test_single_image_uses_the_plain_output_path(self):
    status, _, stderr = self.run_main(
        self.argv('--num_warmup', '0', '--num_timed', '1')
    )
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual(['images/img.png'], [i['png'] for i in result['images']])
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_10'], result['summary']['violations']
    )

  def test_child_env_reaches_the_runner_and_not_this_process(self):
    status, _, stderr = self.run_main(
        self.argv(
            '--child_env',
            'LITERT_NVIDIA_T2I_TEST=a=b c',
            '--extra_runner_arg=--fake_emit_config',
        )  # pyformat: disable
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(
        {'LITERT_NVIDIA_T2I_TEST': 'a=b c'},
        self.result()['software']['runner']['config']['nvidia_env'],
    )
    self.assertNotIn('LITERT_NVIDIA_T2I_TEST', os.environ)

  def test_not_fully_accelerated_graph_is_a_warning(self):
    status, _, stderr = self.run_main(
        self.argv('--extra_runner_arg=--fake_graph_not_accelerated')
    )
    self.assertEqual(0, status, stderr)
    self.assertIn(
        'NPU_GRAPH_NOT_FULLY_ACCELERATED:flux2_textenc_0',
        self.result()['warnings'],
    )

  @unittest.skipIf(_PIXEL_LIBRARIES_MISSING, 'NumPy/Pillow not installed')
  def test_pixel_statistics_of_the_images(self):
    status, _, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    for image in self.result()['images']:
      self.assertIs(image['degenerate'], False)
      self.assertGreater(image['pixel_stats']['std'], 50.0)
      self.assertTrue(image['pixel_stats']['finite'])

  @unittest.skipIf(_PIXEL_LIBRARIES_MISSING, 'NumPy/Pillow not installed')
  def test_flat_images_fail_the_run(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_flat_png'), 5
    )
    self.assertEqual('DegenerateImageError', result['error']['type'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual(12, len(result['images']))
    self.assertEqual(0.0, result['images'][0]['pixel_stats']['std'])
    self.assertIn('DEGENERATE_IMAGE', result['summary']['violations'])


class FailureTest(BenchLitertTestCase):

  def test_runner_fails_before_the_first_image(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=0'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('exited with status 3', result['error']['message'])
    self.assertEqual([], result['images'])
    self.assertEqual(3, result['software']['runner']['exit_status'])
    self.assertIn('failing before image 0', self.read('runner_stderr.log'))

  def test_runner_that_rejects_its_arguments(self):
    missing = os.path.join(self.tmp, 'no prompts.txt')
    result = self.failed_result(
        self.argv(f'--extra_runner_arg=--prompts_file={missing}'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('exited with status 2', result['error']['message'])
    self.assertIn('InvalidArgument', self.read('runner_stderr.log'))

  def test_runner_fails_at_image_5(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_fail_at=5'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn('exited with status 3', result['error']['message'])
    self.assertEqual([0, 1, 2, 3, 4], [i['index'] for i in result['images']])
    self.assertEqual(3, result['summary']['n_timed'])
    self.assertFalse(result['summary']['formal'])
    self.assertIsNotNone(result['images'][4]['png_sha256'])

  def test_bad_json_line(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_json_at=3'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn('not JSON', result['error']['message'])
    self.assertEqual([0, 1, 2], [i['index'] for i in result['images']])
    # The broken line is still in the verbatim log.
    self.assertEqual(
        12, self.read('runner_stdout.log').count('OMNI_T2I_TIMING')
    )

  def test_bad_json_in_the_first_line_is_an_init_failure(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_bad_json_at=0'), 4
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual([], result['images'])

  def test_missing_png(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_missing_png_at=7'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn(
        'images/img_007.png: the runner did not write the image',
        result['error']['message'],
    )
    self.assertEqual(12, len(result['images']))
    self.assertIsNone(result['images'][7]['png_sha256'])

  def test_png_of_the_wrong_size_and_empty_png(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_png_size=16'), 5
    )
    self.assertIn(
        'images/img_000.png: the image is 16x16, expected 32x32',
        result['error']['message'],
    )
    empty = os.path.join(self.tmp, 'empty.png')
    with open(empty, 'wb'):
      pass
    with self.assertRaisesRegex(
        ValueError, r'not a PNG file \(0 header bytes\)'
    ):
      bench_litert.read_png_size(empty)

  def test_png_that_cannot_be_decoded_is_a_generate_failure(self):
    if _PIXEL_LIBRARIES_MISSING:
      self.skipTest('needs NumPy and Pillow to decode the images')
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_corrupt_png_at=2'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('RunnerError', result['error']['type'])
    self.assertIn(
        'images/img_002.png: cannot be decoded as an image',
        result['error']['message'],
    )
    self.assertEqual(12, len(result['images']))
    self.assertIsNotNone(result['images'][1]['pixel_stats'])
    self.assertIsNone(result['images'][2]['pixel_stats'])

  def test_png_that_cannot_be_read_is_a_generate_failure(self):
    if os.geteuid() == 0:
      self.skipTest('root reads files without permissions')
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_unreadable_png_at=0'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('RunnerError', result['error']['type'])
    self.assertIn(
        'images/img_000.png: cannot be read', result['error']['message']
    )
    self.assertEqual(12, len(result['images']))
    self.assertIsNone(result['images'][0]['png_sha256'])

  def test_unexpected_error_while_checking_images_is_a_generate_failure(self):
    # Whatever goes wrong after valid timing lines is not an init failure.
    with mock.patch.object(
        bench_litert, 'read_png_size', side_effect=RuntimeError('unexpected')
    ):
      result = self.failed_result(self.argv(), 5)
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('unexpected', result['error']['message'])
    self.assertEqual(12, len(result['images']))

  def test_dropped_line(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_drop_line_at=4'), 5
    )
    self.assertEqual('generate', result['error']['phase'])
    self.assertIn(
        'timing line 4 is invalid: seed is 5, expected 4',
        result['error']['message'],
    )
    self.assertEqual([0, 1, 2, 3], [i['index'] for i in result['images']])

  def test_dropped_last_line(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--fake_drop_line_at=11'), 5
    )
    self.assertIn(
        '11 timing lines were printed, expected 12', result['error']['message']
    )
    self.assertEqual(11, len(result['images']))

  def test_wrong_image_size_reported_by_the_runner(self):
    result = self.failed_result(
        self.argv('--extra_runner_arg=--img_size=64'), 4
    )
    self.assertIn(
        'timing line 0 is invalid: img_size is 64, expected 32',
        result['error']['message'],
    )

  def test_timeout_kills_the_runner(self):
    result = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_sleep_ms=400', '--timeout_s', '1.5'
        ),
        5,
    )
    runner = result['software']['runner']
    self.assertTrue(runner['timed_out'])
    self.assertIn('did not finish within 1.5 s', result['error']['message'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertGreaterEqual(len(result['images']), 1)
    self.assertLess(len(result['images']), 12)
    self.assertLess(runner['exit_status'], 0)
    with self.assertRaises(ProcessLookupError):
      os.kill(runner['pid'], 0)

  def test_timeout_before_the_first_line_is_an_init_failure(self):
    result = self.failed_result(
        self.argv(
            '--extra_runner_arg=--fake_sleep_ms=5000', '--timeout_s', '0.5'
        ),
        4,
    )
    self.assertEqual('init', result['error']['phase'])
    self.assertTrue(result['software']['runner']['timed_out'])
    self.assertEqual([], result['images'])

  def test_runner_that_cannot_be_started(self):
    argv = self.argv()
    not_executable = os.path.join(self.tmp, 'not_executable')
    with open(not_executable, 'w') as f:
      f.write('data')
    position = argv.index('--runner')
    end = argv.index('--nvidia_smi_cmd')
    argv[position:end] = ['--runner', not_executable]
    result = self.failed_result(argv, 4)
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual('PermissionError', result['error']['type'])


class TeardownTest(BenchLitertTestCase):
  """A teardown step that raises must not leak children or spoil the result."""

  def _recorded_samplers(self) -> list[t2i_vram.NvidiaSmiSampler]:
    """Makes bench_litert record the samplers it creates."""
    samplers = []

    class RecordingSampler(t2i_vram.NvidiaSmiSampler):

      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        samplers.append(self)

    patcher = mock.patch.object(
        bench_litert.t2i_vram, 'NvidiaSmiSampler', RecordingSampler
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    return samplers

  def assert_sampler_children_are_gone(self, samplers):
    (sampler,) = samplers
    self.assertEqual(2, len(sampler.child_pids))
    for pid in sampler.child_pids:
      with self.assertRaises(ProcessLookupError):
        os.kill(pid, 0)

  def _fail_second_gpu_snapshot(self):
    real_snapshot = t2i_run.gpu_snapshot
    calls = []

    def snapshot(*args, **kwargs):
      calls.append(args)
      if len(calls) == 2:
        raise RuntimeError('nvidia-smi went away')
      return real_snapshot(*args, **kwargs)

    patcher = mock.patch.object(t2i_run, 'gpu_snapshot', snapshot)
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
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertIn('FINALIZE_STEP_FAILED:gpu_snapshot', result['warnings'])
    self.assertIsNone(result['gpu']['end'])
    self.assertTrue(result['summary']['formal'])
    self.assertEqual(12, len(result['images']))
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
        self.argv('--extra_runner_arg=--fake_fail_at=5'), 5
    )

    self.assertEqual('generate', result['error']['phase'])
    self.assertIn('FINALIZE_STEP_FAILED:gpu_snapshot', result['warnings'])
    self.assertEqual(5, len(result['images']))
    self.assertEqual(3, result['summary']['n_timed'])
    self.assert_sampler_children_are_gone(samplers)

  def test_failing_vram_and_cache_steps(self):
    samplers = self._recorded_samplers()
    real_list_files = t2i_result.list_files

    def list_files(directory):
      # The listing before the run works; the one after it does not.
      if os.path.exists(os.path.join(self.out_dir, 'runner_stdout.log')):
        raise OSError('the cache went away')
      return real_list_files(directory)

    with mock.patch.object(
        t2i_run, 'finish_vram', side_effect=OSError('disk full')
    ):
      with mock.patch.object(t2i_result, 'list_files', list_files):
        status, stdout, stderr = self.run_main(self.argv())

    self.assertEqual(0, status, stderr)
    self.assertIn('status=ok exit=0', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual(
        ['FINALIZE_STEP_FAILED:vram', 'FINALIZE_STEP_FAILED:cache'],
        [w for w in result['warnings'] if w.startswith('FINALIZE_STEP_FAILED')],
    )
    self.assertIsNotNone(result['gpu']['end'])
    self.assertIsNotNone(result['run']['finished_utc'])
    self.assert_sampler_children_are_gone(samplers)


class CacheAndRerunTest(BenchLitertTestCase):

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
    warm = t2i_result.load_result(os.path.join(warm_dir, 'result.json'))
    self.assertEqual(
        f'litert-npu-flux2-klein-4b-{_SIZE}x{_SIZE}-t256-test-warm',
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
    # The cache keeps a file but loses the engine, so the runner recompiles.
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

  def test_failed_attempt_is_archived_by_the_next_run(self):
    argv = self.argv('--extra_runner_arg=--fake_fail_at=5')
    first = self.failed_result(argv, 5)
    second = self.failed_result(argv, 5)
    self.assertEqual(1, first['run']['attempt'])
    self.assertEqual(2, second['run']['attempt'])
    attempt_dir = os.path.join(self.out_dir, 'attempts', 'attempt_001')
    self.assertEqual(first, self.result(attempt_dir))
    for name in ('runner_stdout.log', 'runner_stderr.log', 'runner_argv.json'):
      self.assertTrue(os.path.isfile(os.path.join(attempt_dir, name)), name)
    self.assertEqual(5, len(os.listdir(os.path.join(attempt_dir, 'images'))))

  def test_flux3_defaults_to_16_steps_and_no_guidance_scale(self):
    # X22
    flux3_dir = os.path.join(self.tmp, 'runs', 'flux3')
    flux3_cache = os.path.join(self.tmp, 'cache', 'flux3')
    argv = self.argv('--model', 'flux3-image-klein')
    argv[argv.index('--max_sequence_length') + 1] = '80'
    argv[argv.index('--out_dir') + 1] = flux3_dir
    argv[argv.index('--runner_cache_dir') + 1] = flux3_cache
    status, _, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(flux3_dir, 'result.json'))
    self.assertEqual(16, result['config']['steps'])
    self.assertIsNone(result['config']['guidance_scale'])
    self.assertTrue(result['summary']['formal'], result['summary'])
    with open(
        os.path.join(flux3_dir, 'runner_argv.json'), encoding='utf-8'
    ) as f:
      runner_argv = json.load(f)['argv']
    self.assertIn('--steps=16', runner_argv)
    for image in result['images']:
      self.assertEqual(16, len(image['denoise_step_ms']))

    # FLUX.2 default is still 4 steps and guidance_scale == 1.0.
    flux2_dir = os.path.join(self.tmp, 'runs', 'flux2')
    flux2_cache = os.path.join(self.tmp, 'cache', 'flux2')
    argv = self.argv()
    argv[argv.index('--out_dir') + 1] = flux2_dir
    argv[argv.index('--runner_cache_dir') + 1] = flux2_cache
    status, _, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    flux2 = t2i_result.load_result(os.path.join(flux2_dir, 'result.json'))
    self.assertEqual(4, flux2['config']['steps'])
    self.assertEqual(1.0, flux2['config']['guidance_scale'])
    self.assertTrue(flux2['summary']['formal'])
    with open(
        os.path.join(flux2_dir, 'runner_argv.json'), encoding='utf-8'
    ) as f:
      self.assertIn('--steps=4', json.load(f)['argv'])

  def test_bonsai_flux2_run(self):
    latents_256 = os.path.join(self.tmp, 'latents_256')
    t2i_testing.write_latents(latents_256, 256, 256, 16)
    bonsai_dir = os.path.join(self.tmp, 'runs', 'bonsai')
    bonsai_cache = os.path.join(self.tmp, 'cache', 'bonsai')
    argv = self.argv('--model', 'bonsai-flux2')
    argv[argv.index('--latents_dir') + 1] = latents_256
    argv[argv.index('--out_dir') + 1] = bonsai_dir
    argv[argv.index('--runner_cache_dir') + 1] = bonsai_cache
    argv[argv.index('--height') + 1] = '256'
    argv[argv.index('--width') + 1] = '256'
    argv[argv.index('--max_sequence_length') + 1] = '256'

    status, _, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(bonsai_dir, 'result.json'))
    self.assertEqual('bonsai-flux2', result['config']['model'])
    self.assertEqual(1.0, result['config']['guidance_scale'])
    self.assertEqual(4, result['config']['steps'])
    self.assertEqual(
        'bonsai-flux2', result['inputs']['model']['runner_model_name']
    )
    self.assertTrue(result['summary']['formal'], result['summary'])
    self.assertEqual(
        'litert-npu-bonsai-flux2-256x256-t256-test-cold',
        result['run']['config_id'],
    )
    with open(
        os.path.join(bonsai_dir, 'runner_argv.json'), encoding='utf-8'
    ) as f:
      runner_argv = json.load(f)['argv']
    for flag in ('--model_name=bonsai-flux2', '--img_size=256', '--steps=4'):
      self.assertIn(flag, runner_argv)
      self.assertIn(flag, result['software']['runner']['argv'])


class SharedGpuTest(BenchLitertTestCase):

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
    # A GPU that stays busy is waited for; not for 30 s in a test.
    with mock.patch.object(t2i_vram, 'IDLE_SETTLE_TIMEOUT_S', 0.5):
      with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
        result = self.failed_result(self.argv('--strict_gpu_idle'), 3)
    self.assertEqual('preflight', result['error']['phase'])
    self.assertIn('GPU_BUSY_AT_START', result['warnings'])
    self.assertIsNone(result['software']['runner']['pid'])


class ConsoleCaptureTest(BenchLitertTestCase):

  def test_program_entry_captures_the_console(self):
    argv = self.argv()
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      status = 1
      try:
        os.close(read_end)
        os.dup2(write_end, 1)
        status = bench_litert.main(argv, capture_console=True)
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
