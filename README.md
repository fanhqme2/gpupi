# gpupi — multi-GPU pi computation

This branch computes pi on one to eight NVIDIA GPUs using CUDA and Chudnovsky binary splitting. On **eight NVIDIA RTX PRO 6000 Blackwell GPUs (96 GB each)**, gpupi computed **100 billion fractional digits in 512.31 seconds**. The full output matched the independent reference hash.

## RTX PRO 6000 benchmarks

The fastest configuration we measured used **one GPU through 250M**, **four GPUs at 500M and 1B**, and **eight GPUs from 2.5B through 100B**. Each y-cruncher time links to the first entry in its official ranking for that size.

| Fractional digits | gpupi best (s) | GPUs used | y-cruncher record (s) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 25M | 0.056564 | 1 | [0.134](https://www.numberworld.org/y-cruncher/benchmarks/charts/25m.html) | 2.37× |
| 50M | 0.109997 | 1 | [0.279](https://www.numberworld.org/y-cruncher/benchmarks/charts/50m.html) | 2.54× |
| 100M | 0.245186 | 1 | [0.531](https://www.numberworld.org/y-cruncher/benchmarks/charts/100m.html) | 2.17× |
| 250M | 0.486190 | 1 | [1.288](https://www.numberworld.org/y-cruncher/benchmarks/charts/250m.html) | 2.65× |
| 500M | 0.869271 | 4 | [2.499](https://www.numberworld.org/y-cruncher/benchmarks/charts/500m.html) | 2.87× |
| 1B | 1.615076 | 4 | [5.149](https://www.numberworld.org/y-cruncher/benchmarks/charts/1b.html) | 3.19× |
| 2.5B | 4.879093 | 8 | [12.500](https://www.numberworld.org/y-cruncher/benchmarks/charts/2.5b.html) | 2.56× |
| 5B | 9.926166 | 8 | [22.377](https://www.numberworld.org/y-cruncher/benchmarks/charts/5b.html) | 2.25× |
| 10B | 17.142552 | 8 | [44.059](https://www.numberworld.org/y-cruncher/benchmarks/charts/10b.html) | 2.57× |
| 25B | 58.992964 | 8 | [120.282](https://www.numberworld.org/y-cruncher/benchmarks/charts/25b.html) | 2.04× |
| 50B | 160.301058 | 8 | [275.297](https://www.numberworld.org/y-cruncher/benchmarks/charts/50b.html) | 1.72× |
| 100B | 512.309764 | 8 | [672.558](https://www.numberworld.org/y-cruncher/benchmarks/charts/100b.html) | 1.31× |

**How to read the comparison.** Speedup is the listed y-cruncher time divided by the gpupi time. The [y-cruncher rankings](https://www.numberworld.org/y-cruncher/#FastestTimes) were checked on December 12, 2026. They cover different hardware and software versions. These ratios compare published times with our measurements and are not official y-cruncher submissions.

**Test setup.** The server had two Xeon Platinum 8558P CPUs, 1.8 TiB of RAM, CUDA 13.2.86 and driver 580.159.04. We timed each configuration once. Through 5B we tested one, two, four and eight GPUs and show the fastest run. From 10B through 100B we used all eight GPUs. The GPU counts in those four rows describe the tested setup.

**Timing and verification.** Times include decimal conversion and exclude CUDA startup, verification and file output. Multi-GPU times include host memory reservation and the final transfer to host RAM. Single-GPU times end before that transfer. We checked every fractional digit using SHA-256. Sizes below 1B matched prefixes of the verified 1B output.

[Raw timings, settings and hashes](benchmark_mgpu_results.json) · [Memory usage and tuning](MULTI_GPU.md#measurements) · [Single-GPU history](benchmark_results.json) · [Earlier PRO 6000 results](benchmark_results_legacy.json)

## Build and run

Use 64-bit Linux, CUDA 13, a C++17 compiler and GMP with its C++ development headers. Build native SM120 code for the RTX PRO 6000 Blackwell.

```bash
make -j16 CUDA_ARCH=sm_120 pi_mgpu pi_bs_gpu
./pi_bs_gpu 250000000 --benchmark
GPUPI_GPUS=4 GPUPI_MGPU_TREE_BLOCKS=524288 GPUPI_MGPU_RESERVE=6000000000 ./pi_mgpu 1000000000 --benchmark
GPUPI_GPUS=8 GPUPI_MGPU_SERIAL_PRODUCTS=1 ./pi_mgpu 100000000000 --benchmark
```

`pi_mgpu` uses up to eight visible GPUs by default. Set `GPUPI_GPUS` to choose the count. Omit `--benchmark` to write the leading 3, fractional digits and a newline to standard output. Large runs require substantial host RAM. The 100B run used **640.6 GiB of host RAM** and reached **87,417 MiB** on the busiest GPU.

To repeat the chart, run `python3 benchmark_chart.py chart`. The runner selects and verifies the fastest measured configuration through 5B, then runs the four larger sizes on eight GPUs. See [multi-GPU instructions](MULTI_GPU.md) for dependencies and the smaller sweep.

## How the GPUs share the work

Each GPU computes independent subtrees of the Chudnovsky series. The host keeps intermediate values in pinned memory and schedules merges. Large products use a distributed number-theoretic transform (NTT) with peer transfers. Each GPU converts a separate range of the final result to decimal.

## How the optimizations work

- For products up to `2^26` limbs, the three-prime CRT path uses 469,762,049, 1,811,939,329 and 2,013,265,921. Their product exceeds `2^90`, enough to recover every coefficient before carry propagation. Larger transforms use the 96-bit fallback.
- The local NTT kernels combine adjacent butterfly stages in registers. On devices with 96 KiB of shared memory per block, the final radix-256 kernel also reconstructs coefficients and starts the carry scan. Set `GPUPI_NO_CRT=1` or `GPUPI_NO_FINISH256=1` to benchmark the fallback paths.
- Binary splitting cancels common factors in 8,704-term blocks and reuses transforms during merges for trees with at least 2^20 blocks of 17 terms.
- The square-root calculation chooses a small initial power of `4001 + 40√10005` based on the requested precision. Repeated squaring then reaches the required accuracy with less excess precision. At 5B, this reduces the final numerator from 435,071,628 to 260,023,278 limbs.

## Tests

Each CUDA component has a small standalone test and compile script, for example:

```bash
./batch_arith_test_compile.sh && ./batch_arith_test
./mod96_test_compile.sh && ./mod96_test
./shared_mul_test_compile.sh && ./shared_mul_test
./exactdiv_chain_test_compile.sh && ./exactdiv_chain_test
python3 generate_common_factors.py --check
./batch_mul_ntt_test_compile.sh && ./batch_mul_ntt_test --skip-benchmark
./batch_decimal_naive_test_compile.sh && ./batch_decimal_naive_test
./convert_decimal_test_compile.sh && ./convert_decimal_test --skip-full
```

## Single-GPU implementation

`pi_bs_gpu` supports up to 5 billion fractional digits on a 32 GB RTX 5090. It also supports `--profile-stages` for per-stage timings and `--full-print` for hexadecimal and decimal output.

The 2.5b and 5b runs evaluate the Chudnovsky series in batches of up to 71,303,168 terms. Each batch retains only the limbs needed at its position in the series. Later batches need fewer limbs because each preceding term attenuates their contribution by at least 14.18 decimal digits. During a merge, two products can share a forward transform, and the sum of two products can use a single inverse transform.

For requests above one billion digits on GPUs with at most 40 GiB, products exceeding the 6,209 MiB scratch budget use smaller exact products. This budget fits two 2^28-point transforms and their aligned carry summaries. Consecutive full-size products reuse one tile’s transform. Each result is added at the appropriate offset with carry propagation. The reported `workspace_max` includes reserved scratch. Operands, roots and decimal digits use additional memory.

To repeat the 5b benchmark and verify the entire output without storing a multi-gigabyte file, run

```bash
python3 benchmark_pi.py --digits 5000000000 --warmups 1 --runs 3
python3 check_pi.py --sha256 \
  435c9b2f0794ae48141c831500c2aa7f4464e68823916012e7128df27cfe0a72 \
  5000000000
```

## Limitations

The reciprocal and decimal conversion routines are specialized for pi. The single-GPU 96-bit fallback supports products of up to `2^31` 32-bit limbs. At that limit the maximum coefficient is `2^30 * (2^32 - 1)^2 < 2^94`, within the modulus `2^96 - 2^32 + 1`.
