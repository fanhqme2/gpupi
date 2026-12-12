# gpupi

gpupi computes up to **5,000,000,000 fractional decimal digits of pi on a 32 GB RTX 5090** using CUDA, Chudnovsky binary splitting and three-prime CRT multiplication. The GPU runs number-theoretic transforms (NTTs) modulo three primes and reconstructs exact coefficients with the Chinese remainder theorem (CRT).

## RTX 5090 performance

The December 12, 2026 build computes **1 billion digits in 2.300 seconds** and **5 billion digits in 15.312 seconds** on the RTX 5090. Time saved compares median runtimes against the November 22 build.

| Fractional digits | Median (ms) | Best (ms) | November median (ms) | Time saved |
|---:|---:|---:|---:|---:|
| 250,000,000 | 521.929 | 520.607 | 620.085 | 15.8% |
| 500,000,000 | 1,085.162 | 1,082.033 | 1,304.498 | 16.8% |
| 1,000,000,000 | 2,299.678 | 2,289.167 | 2,643.161 | 13.0% |
| 2,500,000,000 | 6,545.089 | 6,536.976 | 8,245.625 | 20.6% |
| 5,000,000,000 | 15,311.773 | 15,298.851 | 20,777.980 | 26.3% |

Each size had one warmup and three measured runs in separate processes using `./pi_bs_gpu <digits> --benchmark`, CUDA 13.1, driver 610.88 and the default `-O3` build. The timer includes computation and decimal conversion. CUDA startup, final host transfers and printing occur outside it. [Raw measurements](benchmark_results.json)

A December 12 rerun of the original build (`de4c172`) took a median of 2,621.139 ms at 1B. The current build saved 321.461 ms (12.3%) against that baseline.

The full 1B, 2.5B and 5B fractional outputs matched the independent SHA-256 references. The 250M and 500M runs matched the corresponding prefixes of the verified 1B output. Additional 750M and 1.2B runs matched prefixes of a verified 2.5B run.

## How the optimizations work

- For products up to `2^26` limbs, the three-prime CRT path uses 469,762,049, 1,811,939,329 and 2,013,265,921. Their product exceeds `2^90`, enough to recover every coefficient before carry propagation. Larger transforms use the 96-bit fallback.
- The local NTT kernels combine adjacent butterfly stages in registers. On devices with 96 KiB of shared memory per block, the final radix-256 kernel also reconstructs coefficients and starts the carry scan. Set `GPUPI_NO_CRT=1` or `GPUPI_NO_FINISH256=1` to benchmark the fallback paths.
- Binary splitting cancels common factors in 8,704-term blocks and reuses transforms during merges for trees with at least 2^20 blocks of 17 terms.
- The square-root calculation chooses a small initial power of `4001 + 40√10005` based on the requested precision. Repeated squaring then reaches the required accuracy with less excess precision. At 5B, this reduces the final numerator from 435,071,628 to 260,023,278 limbs.

## Build

This repo needs CUDA 13

Compile the main binary:

```bash
make pi_bs_gpu
```

This produces `./pi_bs_gpu`.

## Usage

Default mode writes only the decimal digits of pi to `stdout` and writes the timing/stat line to `stderr`.

```bash
./pi_bs_gpu <digits>
```

Example:

```bash
./pi_bs_gpu 1000 > pi_1000.txt
```

Other modes:

```bash
./pi_bs_gpu <digits> --benchmark
./pi_bs_gpu <digits> --profile-stages
./pi_bs_gpu <digits> --full-print
```

- `--benchmark`: prints a short benchmark summary plus `RET`/`DEC` previews.
- `--profile-stages`: prints per-stage timings.
- `--full-print`: prints both hexadecimal and decimal representation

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

## Large computations

The 2.5b and 5b runs evaluate the Chudnovsky series in batches of up to 71,303,168 terms. Each batch retains only the limbs needed at its position in the series. Later batches need fewer limbs because each preceding term attenuates their contribution by at least 14.18 decimal digits. During a merge, two products can share a forward transform, and the sum of two products can use a single inverse transform.

For requests above one billion digits on GPUs with at most 40 GiB, products exceeding the 6,209 MiB scratch budget use smaller exact products. This budget fits two 2^28-point transforms and their aligned carry summaries. Consecutive full-size products reuse one tile’s transform. Each result is added at the appropriate offset with carry propagation. The reported `workspace_max` includes reserved scratch. Operands, roots and decimal digits use additional memory.

To repeat the 5b benchmark and verify the entire output without storing a multi-gigabyte file, run

```bash
python3 benchmark_pi.py --digits 5000000000 --warmups 1 --runs 3
python3 check_pi.py --sha256 \
  435c9b2f0794ae48141c831500c2aa7f4464e68823916012e7128df27cfe0a72 \
  5000000000
```

## Earlier measurements

The September 2026 build on the 96 GB RTX Pro 6000 with CUDA 13.0 recorded medians of 3,213.666 ms for 1b, 9,600.286 ms for 2.5b and 20,297.523 ms for 5b. The September RTX 5090 build took 3,509.724 ms for 1b. Earlier y-cruncher comparison times were 1,288 ms for 250m, 2,499 ms for 500m and 5,149 ms for 1b. The GPU trials and the November optimization profiles are in the [benchmark history](benchmark_results.json).

## Limitations

The reciprocal and decimal conversion routines are specialized for pi. The 96-bit fallback supports products of up to `2^31` 32-bit limbs. At that limit the maximum coefficient is `2^30 * (2^32 - 1)^2 < 2^94`, within the modulus `2^96 - 2^32 + 1`.
