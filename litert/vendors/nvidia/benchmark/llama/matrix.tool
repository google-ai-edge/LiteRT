#!/usr/bin/env python3
# Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.
"""The llama.cpp data points of the record on native Windows: llama/matrix.sh's counterpart,
each one llama/bench.tool run.

usage: matrix.tool OUT_DIR [MODEL...] [--cooldown C] [--config FILE]   (default models: e2b e4b 12b 26b)
  LLAMA_GROUPS="context mtp init" selects the groups (environment)
  BENCH_WORKLOADS="4k 64k" keeps only these of a model's workloads (environment)
  LLAMA_PLACEMENT=fit: llama.cpp's --fit places the weights; every cell is a real-text llama-server
           run, and the long-context workloads' plain cells run on every platform (environment)
  context  llama-bench at the model's workloads: prefill of the whole prompt, decode at that
           depth (latency), one prefill+decode pass under GPU sampling (memory: with the model
           mapped, and without mmap for the host-memory column)
  mtp      llama-server completions of the real prompts, plain and with the MTP drafter (at the
           long-context workloads too where platforms.json says the platform holds them)
  init     the server's start to ready, twice
"""
import argparse
import importlib.machinery
import importlib.util
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def load(name, directory):
  loader = importlib.machinery.SourceFileLoader(name, str(directory / f'{name}.tool'))
  module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
  loader.exec_module(module)
  return module


common = load('common', ROOT / 'windows')


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('out')
  parser.add_argument('models', nargs='*')
  parser.add_argument('--cooldown', type=int)
  parser.add_argument('--config')
  args = parser.parse_args()
  config = common.load_config(args.config)
  registry = common.registry('models.json')
  workloads = common.registry('workloads.json')
  prompts = common.prompts_dir(config)
  models = args.models or ['e2b', 'e4b', '12b', '26b']
  groups = os.environ.get('LLAMA_GROUPS', 'context mtp init').split()
  only = os.environ.get('BENCH_WORKLOADS', '').split()
  # LLAMA_PLACEMENT=fit (bench.tool): llama.cpp's --fit places the weights, in llama-server only. Every
  # cell is then a real-text server run: the memory cells too, and the long-context workloads' plain
  # cells on every platform (the fitting keeps them out of shared memory on a 16 GB device).
  fit = os.environ.get('LLAMA_PLACEMENT') == 'fit'
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  failed = []

  def bench(*extra, env=None):
    command = [sys.executable, str(HERE / 'bench.tool'), '--out', str(out), *extra]
    if args.cooldown:
      command += ['--cooldown', str(args.cooldown)]
    if args.config:
      command += ['--config', args.config]
    if subprocess.run(command, env=dict(os.environ, **(env or {}))).returncode:
      failed.append(' '.join(extra))

  for model in models:
    spec = registry[model]
    if only:  # BENCH_WORKLOADS: these of the model's workloads only
      spec = dict(spec, workloads=[w for w in spec['workloads'] if w in only],
                  long_context=[w for w in spec['long_context'] if w in only])
    for group in groups:
      if group == 'init':
        bench('--model', model, '--metric', 'cold')
      elif group == 'context' and fit:
        for workload in spec['workloads'] + spec['long_context']:
          prompt = prompts / (workloads['text']['prompts'].get(workload, 'prompt_' + workload) + '.txt')
          bench('--model', model, '--workload', workload, '--metric', 'memory', '--prompt-file', str(prompt))
      elif group == 'context':
        for workload in spec['workloads']:
          bench('--model', model, '--workload', workload, '--metric', 'latency')
          bench('--model', model, '--workload', workload, '--metric', 'memory')
          if model != '26b':  # the 26B already runs without mmap
            bench('--model', model, '--workload', workload, '--metric', 'memory', '--label', f'{model}_{workload}_plain_memory_none',
                  env={'LLAMA_LOAD_MODE': 'none'})
        # The long-context workloads are real text only: their memory is one sampled completion.
        for workload in spec['long_context'] if common.long_context_mtp(config) else []:
          prompt = prompts / (workloads['text']['prompts'].get(workload, 'prompt_' + workload) + '.txt')
          bench('--model', model, '--workload', workload, '--metric', 'memory', '--prompt-file', str(prompt),
                env={'LLAMA_NCMOE': 'auto'})
      elif group == 'mtp':
        # Where the platform's memory holds them (platforms.json), the long-context workloads too.
        long_mtp = common.long_context_mtp(config)
        for workload in spec['workloads'] + (spec['long_context'] if long_mtp or fit else []):
          prompt = prompts / (workloads['text']['prompts'].get(workload, 'prompt_' + workload) + '.txt')
          # At the long-context workloads llama.cpp places the MoE experts itself (no -ncmoe flag).
          env = {'LLAMA_NCMOE': 'auto'} if workload in spec['long_context'] else None
          bench('--model', model, '--workload', workload, '--metric', 'latency', '--prompt-file', str(prompt),
                '--iterations', str(workloads['text']['plain_iterations'] + 1), '--label', f'{model}_{workload}_plain_text',
                env=env)
          if workload in spec['long_context'] and not long_mtp:
            continue  # no MTP at the long-context workloads on this platform (platforms.json)
          if spec.get('mtp') and config['llama']['models'][model].get('draft'):
            bench('--model', model, '--workload', workload, '--metric', 'latency', '--prompt-file', str(prompt),
                  '--iterations', str(workloads['text']['plain_iterations'] + 1), '--mtp', '--label', f'{model}_{workload}_mtp_text',
                  env=env)
  if failed:
    print('Failed runs:\n  ' + '\n  '.join(failed))
    sys.exit(1)
  print(f'llama.cpp matrix complete: {out}')


if __name__ == '__main__':
  main()
