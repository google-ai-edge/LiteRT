#!/usr/bin/env python3
# Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.
"""The data points of the record on native Windows: matrix.sh's counterpart, each one
bench.tool run (and, with --llama, each llama.cpp counterpart one llama/bench.tool run).

usage: matrix.tool OUT_DIR [MODEL...]          (default models: e2b e4b 12b 26b)
  BENCH_GROUPS="context mtp init verify" selects the groups (environment)
  BENCH_WORKLOADS="4k 64k" keeps only these of a model's workloads (environment)
  --llama        also run the llama.cpp counterparts (llama/matrix.tool) into OUT_DIR_llama
  --cooldown C   each run starts with the GPU at most C degrees
OUT_DIR under the state root's measured/ directory is what report/tables.tool reads.

  context  plain decoding on synthetic prefill tokens (latency, memory) at the model's workloads
  mtp      plain and speculative decoding on the real prompts of those lengths, and speculative
           decoding at the long-context workloads where platforms.json says the platform holds it
  init     a cold start on an empty cache
  verify   the Paris answer on the NPU and on the CPU
"""
import argparse
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
  loader = importlib.machinery.SourceFileLoader(name, str(HERE / f'{name}.tool'))
  module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
  loader.exec_module(module)
  return module


common = load('common')


def prefetch(path):
  """The model file into the OS file cache before its group (the CLI's embedder reads it per
  token; a file another model's group evicted costs the 26B a third of its decode speed)."""
  with open(path, 'rb') as stream:
    while stream.read(64 << 20):
      pass


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('out')
  parser.add_argument('models', nargs='*')
  parser.add_argument('--llama', action='store_true')
  parser.add_argument('--cooldown', type=int)
  parser.add_argument('--config')
  args = parser.parse_args()
  config = common.load_config(args.config)
  registry = common.registry('models.json')
  workloads = common.registry('workloads.json')
  models = args.models or ['e2b', 'e4b', '12b', '26b']
  groups = os.environ.get('BENCH_GROUPS', 'context mtp init verify').split()
  only = os.environ.get('BENCH_WORKLOADS', '').split()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  snapshot = common.check(config)
  (out / 'host-ready.json').write_text(json.dumps(snapshot, indent=1) + '\n')
  if snapshot['problems']:
    raise SystemExit('The host is not ready: ' + '; '.join(snapshot['problems']))
  cooldown = ['--cooldown', str(args.cooldown)] if args.cooldown else []
  prompts = common.prompts_dir(config)
  failed = []

  def bench(*extra):
    command = [sys.executable, str(HERE / 'bench.tool'), '--out', str(out), *cooldown, *extra]
    if args.config:
      command += ['--config', args.config]
    if subprocess.run(command).returncode:
      failed.append(' '.join(extra))

  def long_context(spec, workload):
    """A long-context run's real text, context expansion and host-placed experts. The device
    reserve that decides how many layers of experts stay on the GPU is models.json's, unless the
    machine's config.json names its own ("long_context_args": {"128k": [...]}): what the device
    holds beside the context depends on its memory."""
    prompt = prompts / (workloads['text']['prompts'].get(workload, 'prompt_' + workload) + '.txt')
    extra = config.get('long_context_args', {}).get(workload) or spec.get('long_context_args', {}).get(workload, [])
    # --cli-arg=VALUE: argparse reads a separate value that starts with -- as another option.
    return ['--prompt-file', str(prompt), '--cli-arg=--allow_context_length_expansion=true', *extra]

  for model in models:
    spec = registry[model]
    if only:  # BENCH_WORKLOADS: these of the model's workloads only
      spec = dict(spec, workloads=[w for w in spec['workloads'] if w in only],
                  long_context=[w for w in spec['long_context'] if w in only])
    path = common.model_file(config, model)
    prefetch(path)
    for group in groups:
      if group == 'verify':
        bench('--model', model, '--metric', 'verify')
      elif group == 'init':
        bench('--model', model, '--metric', 'cold')
      elif group == 'context':
        for workload in spec['workloads']:
          extra = spec.get('workload_args', {}).get(workload, [])
          bench('--model', model, '--workload', workload, '--metric', 'latency', *extra)
          bench('--model', model, '--workload', workload, '--metric', 'memory', *extra)
        for workload in spec['long_context']:
          bench('--model', model, '--workload', workload, '--metric', 'latency', *long_context(spec, workload))
          bench('--model', model, '--workload', workload, '--metric', 'memory', *long_context(spec, workload))
      elif group == 'mtp':
        drafter = spec.get('mtp') and common.has_mtp_drafter(path)
        if spec.get('mtp') and not drafter:  # the CLI would fail on it (the 26B's vision export)
          print(f'{model}: {path} has no MTP drafter; its MTP cells are skipped', flush=True)
        for workload in spec['workloads']:
          prompt = prompts / (workloads['text']['prompts'][workload] + '.txt')
          extra = spec.get('workload_args', {}).get(workload, [])
          bench('--model', model, '--workload', workload, '--metric', 'latency', '--prompt-file', str(prompt),
                '--iterations', str(workloads['text']['plain_iterations']), '--label', f'{model}_{workload}_plain_text',
                *extra)
          if drafter:
            bench('--model', model, '--workload', workload, '--metric', 'latency', '--prompt-file', str(prompt),
                  '--iterations', str(workloads['text']['mtp_iterations']), '--mtp', '--label', f'{model}_{workload}_mtp_text',
                  *extra)
        # Where the platform's memory holds them (platforms.json), MTP at the long-context workloads too;
        # their plain real-text cell is the context group's long-context run.
        for workload in spec['long_context'] if drafter and common.long_context_mtp(config) else []:
          bench('--model', model, '--workload', workload, '--metric', 'latency', *long_context(spec, workload),
                '--iterations', str(workloads['text']['mtp_iterations']), '--mtp', '--label', f'{model}_{workload}_mtp_text')
  if args.llama:
    command = [sys.executable, str(HERE.parent / 'llama' / 'matrix.tool'), str(out) + '_llama', *models, *cooldown]
    if args.config:
      command += ['--config', args.config]
    if subprocess.run(command).returncode:
      failed.append('llama matrix')
  if failed:
    print('Failed runs:\n  ' + '\n  '.join(failed))
    sys.exit(1)
  print(f'Matrix complete: {out}')


if __name__ == '__main__':
  main()
