#!/usr/bin/env python3
"""Measure the supported y-cruncher comparison sizes on the eight-GPU host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from benchmark_mgpu import REFERENCES, run

SMALL = (25, 50, 100, 250, 500, 1000, 2500, 5000)
LARGE = (10000, 25000, 50000, 100000)
MILLION = 10**6


def configuration(millions, gpus, reserve=False):
    if gpus == 1:
        return ['./pi_bs_gpu', str(millions * MILLION)], {}
    # Allow at least one full wave of power-of-two subtrees per job.
    cap = 8
    while cap < 2**23 and 2 * cap * gpus * 241 <= millions * MILLION:
        cap *= 2
    settings = dict(GPUPI_GPUS=str(gpus), GPUPI_MGPU_TREE_BLOCKS=str(cap))
    if reserve:
        settings['GPUPI_MGPU_RESERVE'] = str(6 * millions * MILLION)
    return ['./pi_mgpu', str(millions * MILLION)], settings


def options(m):
    for g in (1, 2, 4, 8):
        yield str(g), g, False
    # Concurrent workers can request several new pinned arenas at once.
    # Compare an up-front reservation at the sizes near the crossover.
    if m >= 500:
        for g in (4, 8):
            yield f'{g}-reserved', g, True


def sweep(directory, reuse=False):
    for m in SMALL:
        for label, gpus, reserve in options(m):
            path = directory / f'{m}-{label}.log'
            if reuse and path.exists():
                continue
            cmd, settings = configuration(m, gpus, reserve)
            with path.open('w') as log:
                subprocess.run(cmd + ['--benchmark'], env=dict(os.environ, **settings),
                               stdout=log, stderr=log, check=True)


def timings(directory):
    rows = {}
    for m in SMALL:
        trials = {}
        choices = {}
        for label, g, reserve in options(m):
            log = (directory / f'{m}-{label}.log').read_text()
            match = re.search(r'elapsed_ms=([\d.]+)', log)
            if not match or f'digits={m * MILLION} ' not in log:
                raise ValueError(f'incomplete timing for {m}M on {g} GPUs')
            trials[label] = float(match[1])
            choices[label] = (g, reserve)
        winner = min(trials, key=trials.get)
        g, reserve = choices[winner]
        cmd, settings = configuration(m, g, reserve)
        rows[m] = dict(digits=m * MILLION, gpus=g, elapsed_ms=trials[winner],
                       trials_ms=trials, command=cmd + ['--benchmark'], settings=settings)
    return rows


def verify(rows):
    # First check a complete 1B run. Its incremental hashes then serve as
    # independent checks of the separately computed short requests.
    expected = dict(REFERENCES)
    for m in (1000, *[n for n in SMALL if n != 1000]):
        row = rows[m]
        cmd, settings = row['command'][:-1], row['settings']
        digest = hashlib.sha256()
        offset = 0
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, env=dict(os.environ, **settings)) as proc:
            if proc.stdout.read(1) != b'3':
                raise ValueError('missing leading 3')
            for end in ([n * MILLION for n in SMALL if n <= m] if m == 1000 else [m * MILLION]):
                while offset < end:
                    chunk = proc.stdout.read(min(end - offset, 4 << 20))
                    if not chunk:
                        raise ValueError('short output')
                    digest.update(chunk)
                    offset += len(chunk)
                if m == 1000 and end < row['digits']:
                    expected[end] = digest.hexdigest()
            if proc.stdout.read() != b'\n' or proc.wait() != 0:
                raise ValueError('invalid output or command failure')
        if digest.hexdigest() != expected[row['digits']]:
            raise ValueError(f'hash mismatch for {m}M')
        row.update(sha256=digest.hexdigest(), verified_digits=offset)
        print(f'{m}M verified on {row["gpus"]} GPU(s)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--reuse-small-logs', action='store_true',
                        help='read existing 1/2/4/8 GPU timing logs and recheck the winners')
    parser.add_argument('--small-only', action='store_true', help='stop after 5B')
    args = parser.parse_args()
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=True)
    sweep(dest, args.reuse_small_logs)
    rows = timings(dest)
    verify(rows)
    (dest / 'small.json').write_text(json.dumps(list(rows.values()), indent=2) + '\n')
    if not args.small_only:
        os.environ.update(GPUPI_GPUS='8')
        for m in LARGE:
            os.environ['GPUPI_MGPU_SERIAL_PRODUCTS'] = str(int(m == 100000))
            row = run(m * MILLION, dest / f'{m}-8.json.log')
            (dest / f'{m}-8.json').write_text(json.dumps(row, indent=2) + '\n')


if __name__ == '__main__':
    main()
