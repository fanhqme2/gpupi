# Computing pi on eight GPUs

`pi_mgpu` computes fractional decimal digits on one Linux host. It shares the current
CUDA binary splitting, multiplication, Pell exponent selection and decimal kernels
with `pi_bs_gpu`. The worker pool, wide host integers, pinned allocator and six-step
distributed NTT were adapted from `batchmp-multi-gpu`. No sibling checkout is needed.

## Build and run

Use CUDA 13, a C++17 compiler, GNU Make, GMP with 64-bit limbs and the GMP C++ headers.
The server used CUDA 13.2.86 and driver 580.159.04. Build native SM120 code there.
Use a fresh build directory when changing architecture or compiler flags.

```bash
make -j16 NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_120 \
  pi_mgpu pi_bs_gpu distributed_ntt_test wide_int_test
./wide_int_test
./pi_mgpu --test
./distributed_ntt_test 20
./distributed_ntt_test --wrap-random 20
./pi_mgpu 1000000 > pi.txt
./pi_mgpu 10000000000 --benchmark
python3 benchmark_mgpu.py 25000000000 --output run25.json
python3 benchmark_chart.py chart
```

Output is an ASCII `3`, the requested fractional digits and a newline. Diagnostics
go to stderr. Benchmark mode computes the decimal output and prints a preview.
The Python runner uses OpenSSL 3 (`libcrypto.so.3`) to hash the longest available
reference prefix after timing. It records the length checked, the hash, per-stage
timings, process wall time, sampled host high-water mark and per-card memory peaks.
It needs `nvidia-smi` and Linux procfs. A missing reference below 1B results in
a recorded hash with zero verified digits. Use `check_pi.py` for a custom reference.
The 1B, 2.5B and 5B hashes come from this repository's `benchmark_results.json`.
The 10B, 25B, 50B and 100B hashes come from the sibling project's y-cruncher
comparisons in `results/manifest.json`.

## Work distribution and capacity

* Each worker owns a GPU context and takes contiguous power-of-two subtrees of
  17-term blocks. The scheduler batches full waves across eight GPUs and folds
  short remainders from the right before the final merges. Global term indices
  use 64 bits. Late leaves use 128/160/192-bit storage for P, Q and R.
* Subtrees use the current 8,704-term common factor reduction and shared P/Q/R
  merge where applicable. Products through 2^26 limbs can use the three-prime CRT
  kernels. Longer products use the 96-bit field. The host keeps a separate binary
  exponent for each mantissa. A subtree at term k enters the sum with weight
  below 10^(-14.18 k) for k > 0, so its mantissas keep the remaining digits plus
  512 guard bits, rounded to whole limbs. The same Q scales both subtree ratios.
* Independent products run on individual cards. Larger products distribute a
  transform across peer-accessible devices, with peer transposes and a carry
  scan across partitions. The field supports transforms through 2^32. A short
  cyclic overlap is corrected by a reversed tail product. Karatsuba breaks
  larger products into supported pieces. The reciprocal, square root and upper
  decimal conversion levels all use this multiplier. Each GPU finishes separate
  decimal ranges and returns them to their final positions in host memory.
* The scheduler budgets for a 2^31-point local transform on a 96 GB card.
  Two 12-byte arrays need 48 GiB. Doubling the length would require 96 GiB
  for those arrays alone. Distributed scratch at order 2^32 adds 18 GiB per
  card on eight GPUs. Inputs, outputs, tables and the CUDA context also need
  space. Workers retain allocations for reuse.
* GPU memory bounds the working set of each product. Host memory holds the
  tree, recursive products, pinned transfer buffers and decimal output. There
  is no single VRAM-only digit ceiling. The supported term bound is 2^33.
  Rounding down to a multiple of 136 terms and allowing 64 guard digits gives
  `floor(floor(2^33 / 136) * 136 * 14.18) - 64 = 121805270975`.
  The program rejects larger requests before scheduling the tree. Large runs
  require substantial free host RAM. The test machine has 1.8 TiB and no swap.

## Tuning and diagnostics

| Setting | Effect |
| --- | --- |
| `GPUPI_GPUS` | Use the first N visible GPUs, default up to eight. Use `CUDA_VISIBLE_DEVICES` to choose them. |
| `GPUPI_MGPU_TREE_BLOCKS` | Maximum blocks per subtree, a power of two from 8 through 8388608. |
| `GPUPI_MGPU_TRIM=0` | Keep full target precision at later offsets for comparison. |
| `GPUPI_MGPU_SERIAL_PRODUCTS=1` | Collect sibling products sequentially to reduce retained host buffers. Default above 100B. |
| `GPUPI_MGPU_SERIAL_MERGES` | Number of remaining nodes at which to serialize parent merges. Default 32 at 75B and above on eight GPUs, otherwise zero. |
| `GPUPI_DISTRIBUTED=0` | Disable peer transforms and split large products recursively. |
| `GPUPI_MGPU_RESERVE` | Initial pinned host allocation in bytes. Zero disables preallocation. This is not a memory cap. |
| `GPUPI_MGPU_PROFILE=1` | Emit per-level and pinned allocator statistics. |
| `GPUPI_MGPU_SHA256=1` | Hash fractional output after timing. Set `GPUPI_MGPU_HASH_DIGITS` to hash a shorter prefix. |

## Measurements

The sizes follow the [y-cruncher benchmark tables](https://www.numberworld.org/y-cruncher/#Benchmarks).
These are gpupi timings on one machine on December 12, 2026. The driver reported
eight NVIDIA RPBZZZ6 cards with 97,887 MiB each. The two Xeon Platinum 8558P
sockets connect to GPUs 0–3 and 4–7 respectively.

The chart runner measures the in-memory computation including decimal conversion.
The multi-GPU timer includes pinned arena reservation and decimal transfer to the
host. The single-GPU timer ends before the final host transfer. Both exclude
CUDA startup, verification and writing output. [Raw results](benchmark_mgpu_results.json)

| Fractional digits | GPUs | Compute (s) |
| ---: | ---: | ---: |
| 25,000,000 | 1 | 0.0566 |
| 50,000,000 | 1 | 0.1100 |
| 100,000,000 | 1 | 0.2452 |
| 250,000,000 | 1 | 0.4862 |
| 500,000,000 | 4 | 0.8693 |
| 1,000,000,000 | 4 | 1.6151 |
| 2,500,000,000 | 8 | 4.8791 |
| 5,000,000,000 | 8 | 9.9262 |
| 10,000,000,000 | 8 | 17.1426 |
| 25,000,000,000 | 8 | 58.9930 |
| 50,000,000,000 | 8 | 160.3011 |
| 100,000,000,000 | 8 | 512.3098 |

Each configuration was timed once. Through 5B, `benchmark_chart.py` compares
`pi_bs_gpu` on one device with `pi_mgpu` on two, four and eight. The subtree cap
is the largest power of two up to 2^23 that permits a full wave of work. At
500M through 5B, the runner also tries reserving six bytes of pinned host RAM
per digit on four and eight cards. The table shows the fastest measured choice.
Close results can vary. The JSON includes all trials and the winning settings.
For 2.5B, reserving 15 GB reduced the eight-GPU time from 18.734 s to
4.879 s. Without a reservation, concurrent requests for new pinned arenas
can cause the allocator to register more host memory than needed. At 5B,
reserving 30 GB reduced the eight-GPU time from 12.361 s to 9.926 s.
The winning configurations were rerun for full output checks. Requests
below 1B matched prefixes taken from the hash-verified 1B output. The other
sizes matched the reference SHA-256 for that many fractional digits.
Use `python3 benchmark_chart.py chart --small-only` to repeat the sweep through 5B.

At 10B, 25B, 50B and 100B the runner uses eight cards with profiling enabled.
The 100B run collects sibling products sequentially to control peak memory.
The 25B and 50B timings preceded the final change to handle unpadded tails at
the term ceiling. Both used complete waves and were unaffected by this change.
GPU samples cover all processes on each card at roughly one-second intervals
and may miss short peaks. Host peaks use the process high-water mark.

| Fractional digits | Highest GPU sample (MiB) | Host peak (GiB) |
| ---: | ---: | ---: |
| 10,000,000,000 | 71,081 | 51.2 |
| 25,000,000,000 | 83,533 | 157.0 |
| 50,000,000,000 | 87,787 | 320.6 |
| 100,000,000,000 | 87,417 | 640.6 |

The next listed sizes, 250B and 500B, exceed the 2^33-term implementation
limit. The GPU working set is bounded by splitting larger products and staging
intermediates in host RAM, so this cutoff does not establish a VRAM-only limit.

In early 10B trials before offset trimming, a subtree cap of 2^23 blocks took
17.177 s versus 20.306 s for 2^22. With the final build, pinned memory took
17.143 s versus 31.209 s with `GPUPI_MGPU_PINNED=0` at 10B. Both full hashes matched.
