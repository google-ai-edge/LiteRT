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
"""Stand-in for nvidia-smi in tests of the LTX-2.5 video benchmark.

Emulates the invocations the benchmark makes:

  --query-gpu=FIELDS --format=csv,noheader,nounits -i N -lms MS
      Device stream: one line with the fields every MS milliseconds, until
      killed.
  --query-compute-apps=FIELDS --format=... -i N -lms MS
      Process stream: every MS milliseconds one line per fake compute
      process, all with the same timestamp.
  --query-gpu=FIELDS --format=... -i N
  --query-compute-apps=FIELDS --format=... -i N
      One-shot queries.

Environment variables change what it reports:

  FAKE_NVIDIA_SMI_MEMORY_MIB  comma-separated memory.used values of
                              successive device samples; the last one
                              repeats (default 1000)
  FAKE_NVIDIA_SMI_UTILIZATION comma-separated utilization.gpu values in
                              percent of successive device samples; the last
                              one repeats (default 0)
  FAKE_NVIDIA_SMI_BAD_EVERY   device stream: print a non-sample line before
                              every Nth sample
  FAKE_NVIDIA_SMI_APPS        fake compute processes 'pid:name:MiB', joined
                              by ';' (default none). MiB may be a
                              '/'-separated list of successive values of the
                              process stream; the last one repeats, and
                              one-shot queries report the first
  FAKE_NVIDIA_SMI_NO_PROCESS_STREAM
                              the process stream fails at once, as a driver
                              would that does not support it
  FAKE_NVIDIA_SMI_EXIT        every invocation exits with this status

Standard library only; imports nothing from the benchmark.
"""

import os
import sys
import time

_GPU_FIELDS = {
    'name': 'Fake GPU 9000',
    'driver_version': '000.00.00',
    'memory.total': '24564',
    'temperature.gpu': '41',
}


def _option_value(argv: list[str], name: str) -> str | None:
  """Returns the value of '-x VALUE' or '--name=VALUE', or None."""
  for position, argument in enumerate(argv):
    if argument == name and position + 1 < len(argv):
      return argv[position + 1]
    if argument.startswith(name + '='):
      return argument[len(name) + 1 :]
  return None


def _nth(values: list[str], index: int) -> str:
  """Returns values[index], repeating the last value past the end."""
  return values[min(index, len(values) - 1)]


def _memory_values() -> list[str]:
  return os.environ.get('FAKE_NVIDIA_SMI_MEMORY_MIB', '1000').split(',')


def _apps() -> list[tuple[str, str, list[str]]]:
  """Returns (pid, name, successive MiB values) per fake compute process."""
  apps = []
  for text in filter(
      None, os.environ.get('FAKE_NVIDIA_SMI_APPS', '').split(';')
  ):
    pid, name, memory = text.split(':')
    apps.append((pid, name, memory.split('/')))
  return apps


def _timestamp() -> str:
  now = time.time()
  whole = time.strftime('%Y/%m/%d %H:%M:%S', time.localtime(now))
  return f'{whole}.{int(now * 1000) % 1000:03d}'


def _gpu_line(fields: list[str], sample_index: int) -> str:
  values = dict(_GPU_FIELDS)
  values['timestamp'] = _timestamp()
  values['memory.used'] = _nth(_memory_values(), sample_index)
  utilization = os.environ.get('FAKE_NVIDIA_SMI_UTILIZATION', '0').split(',')
  values['utilization.gpu'] = _nth(utilization, sample_index)
  return ', '.join(values.get(field, '[N/A]') for field in fields)


def _app_lines(fields: list[str], sample_index: int) -> list[str]:
  timestamp = _timestamp()
  lines = []
  for pid, name, memory in _apps():
    values = {
        'timestamp': timestamp,
        'pid': pid,
        'process_name': name,
        'used_memory': _nth(memory, sample_index),
    }
    lines.append(', '.join(values.get(field, '[N/A]') for field in fields))
  return lines


def _device_stream(fields: list[str], interval_ms: int) -> None:
  bad_every = int(os.environ.get('FAKE_NVIDIA_SMI_BAD_EVERY', '0'))
  sample_index = 0
  while True:
    if bad_every and sample_index % bad_every == bad_every - 1:
      print('Unable to determine the device handle: Unknown Error', flush=True)
    print(_gpu_line(fields, sample_index), flush=True)
    sample_index += 1
    time.sleep(interval_ms / 1000.0)


def _process_stream(fields: list[str], interval_ms: int) -> None:
  sample_index = 0
  while True:
    for line in _app_lines(fields, sample_index):
      print(line)
    sys.stdout.flush()
    sample_index += 1
    time.sleep(interval_ms / 1000.0)


def main(argv: list[str]) -> int:
  """Emulates one nvidia-smi invocation and returns its exit status."""
  exit_status = os.environ.get('FAKE_NVIDIA_SMI_EXIT')
  if exit_status is not None:
    print('fake nvidia-smi: failing as requested', file=sys.stderr)
    return int(exit_status)
  gpu_query = _option_value(argv, '--query-gpu')
  apps_query = _option_value(argv, '--query-compute-apps')
  interval_ms = _option_value(argv, '-lms')
  if gpu_query is not None and interval_ms is not None:
    _device_stream(gpu_query.split(','), int(interval_ms))
  elif gpu_query is not None:
    print(_gpu_line(gpu_query.split(','), 0))
  elif apps_query is not None and interval_ms is not None:
    if os.environ.get('FAKE_NVIDIA_SMI_NO_PROCESS_STREAM'):
      print('fake nvidia-smi: -lms is not supported here', file=sys.stderr)
      return 2
    _process_stream(apps_query.split(','), int(interval_ms))
  elif apps_query is not None:
    for line in _app_lines(apps_query.split(','), 0):
      print(line)
  else:
    print(f'fake nvidia-smi: unsupported arguments {argv}', file=sys.stderr)
    return 2
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
