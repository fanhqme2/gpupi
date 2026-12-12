#!/usr/bin/env python3
"""Run pi_mgpu, check a known fractional prefix and record memory peaks."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

# y-cruncher fractional digits, excluding the leading 3, point and newline.
# Sources are benchmark_results.json and the batchmp-multi-gpu results manifest.
REFERENCES = {
    1_000_000_000: 'ef0a513ee398d5dbe1ed6994c222e03a16fcfe91f5de685691953d35961798e5',
    2_500_000_000: "5753752acbbf07c3414331c3b9121b16dd910e426a5eb014d0b8f31a78da4059",
    5_000_000_000: '435c9b2f0794ae48141c831500c2aa7f4464e68823916012e7128df27cfe0a72',
    10_000_000_000: '1dabc86199e9f5e065fc2c839ebf77ba1546afaeb25aadbbccd82ffe522f5541',
    25_000_000_000: '164af5c396b3b87755a99ab07cd6141f8811401d4ccf33b54001f3124f9b54bb',
    50_000_000_000: '76312744aa02ead5482ed3e65c3969f39657d6b221d5dcb22e5d2bb65d786e49',
    100_000_000_000: '78d8a7b1d47170bd95749cc4f4a5f1d047cda93d021fb7790c290433b869fe3a',
}


def summarize(log):
    match = re.search(r'elapsed_ms=([\d.]+) digits=(\d+) gpus=(\d+)', log)
    if not match:
        raise ValueError('missing computation timing')
    elapsed, digits, gpus = match.groups()
    record = dict(elapsed_ms=float(elapsed), digits=int(digits), gpus=int(gpus))
    for name in ('leaves_s', 'binary_split_s', 'sqrt_s', 'division_s', 'decimal_s'):
        record[name] = float(re.search(rf'\b{name}=([\d.]+)', log)[1])
    prefix = re.search(r'hash_prefix_digits=(\d+)', log)
    count = int(prefix[1]) if prefix else int(digits)
    digest = re.search(r'fractional_sha256=([0-9a-f]{64})', log)
    if not digest or (count in REFERENCES and digest[1] != REFERENCES[count]):
        raise ValueError(f'missing or incorrect hash for {count} digits')
    record.update(hash_digits=count, sha256=digest[1],
                  verified_digits=count if count in REFERENCES else 0)
    return record


def run(digits, path):
    prefix = max((n for n in REFERENCES if n <= digits), default=digits)
    env = dict(os.environ, GPUPI_MGPU_SHA256='1', GPUPI_MGPU_PROFILE='1',
               GPUPI_MGPU_HASH_DIGITS=str(prefix))
    if digits > 100_000_000_000:
        env.setdefault('GPUPI_MGPU_SERIAL_PRODUCTS', '1')
    cmd = ['./pi_mgpu', str(digits), '--benchmark']
    start = time.monotonic()
    peaks = []
    hwm = 0
    with path.open('w') as log, subprocess.Popen(cmd, stdout=log, stderr=log, env=env) as proc:
        while proc.poll() is None:
            try:
                status = Path(f'/proc/{proc.pid}/status').read_text()
            except FileNotFoundError:
                break
            sample = re.search(r'VmHWM:\s+(\d+)', status)
            if sample:
                hwm = max(hwm, int(sample[1]) * 1024)
            values = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                text=True)
            current = list(map(int, values.split()))
            peaks = list(map(max, peaks or current, current))
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        if proc.wait():
            raise RuntimeError(f'benchmark failed, see {path}')
    result = summarize(path.read_text())
    if result['digits'] != digits or result['hash_digits'] != prefix:
        raise ValueError('unexpected output length or hash prefix')
    result.update(process_wall_s=time.monotonic() - start, max_host_hwm_bytes=hwm,
                  sampled_gpu_peak_mib=peaks,
                  settings={k: v for k, v in env.items() if k.startswith('GPUPI_')})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('digits', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    log = Path(str(args.output) + '.log')
    result = run(args.digits, log)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
